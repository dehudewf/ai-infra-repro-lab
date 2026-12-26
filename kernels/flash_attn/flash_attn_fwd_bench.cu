// Clean-room Causal FlashAttention-2-style Forward (FP16 I/O, FP32 online softmax accumulators).
// Compares:
//   v0_naive_2pass : standard 2-pass softmax attention (no shared-memory tiling)
//   v1_tiled_fa2   : shared-memory KV tiling (Bc=32) + online softmax (zero O(N^2) HBM matrix)
// Handles arbitrary seq_len (including seq_len=1 and non-multiple-of-32 prime shapes like 137).

#include "../common/cuda_utils.cuh"

#include <cstring>
#include <limits>
#include <random>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int KV_TILE = 32;
constexpr int Q_PER_BLOCK = 4;  // 4 warps = 128 threads/block

#ifdef ENGINE_WAVE64
constexpr int kWave = 64;
__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffffffffffULL, v, off);
    return v;
}
#else
constexpr int kWave = 32;
__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
#endif

// V0: 1 warp per (bh, q_row), 2-pass direct global memory softmax
__global__ void attn_v0_naive_2pass_f16(const __half* __restrict__ Q,
                                        const __half* __restrict__ K,
                                        const __half* __restrict__ V,
                                        __half* __restrict__ O,
                                        int seq_len, float scale) {
    const int q_idx = blockIdx.x;  // 0..seq_len-1
    const int bh = blockIdx.y;     // 0..batch*heads-1
    const int lane = threadIdx.x;  // 0..kWave-1
    const size_t base = static_cast<size_t>(bh) * seq_len * HEAD_DIM;
    const __half* q_ptr = Q + base + static_cast<size_t>(q_idx) * HEAD_DIM;
    __half* o_ptr = O + base + static_cast<size_t>(q_idx) * HEAD_DIM;

    constexpr int PER_LANE = HEAD_DIM / kWave;
    float q_r[PER_LANE];
    #pragma unroll
    for (int k = 0; k < PER_LANE; ++k) q_r[k] = __half2float(q_ptr[lane + k * kWave]);

    float m_val = -3.402823466e+38f;
    for (int j = 0; j <= q_idx; ++j) {
        const __half* k_ptr = K + base + static_cast<size_t>(j) * HEAD_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < PER_LANE; ++k) dot += q_r[k] * __half2float(k_ptr[lane + k * kWave]);
        float s = warp_sum_all(dot) * scale;
        if (s > m_val) m_val = s;
    }

    float l_val = 0.0f;
    float o_acc[PER_LANE];
    #pragma unroll
    for (int k = 0; k < PER_LANE; ++k) o_acc[k] = 0.0f;
    for (int j = 0; j <= q_idx; ++j) {
        const __half* k_ptr = K + base + static_cast<size_t>(j) * HEAD_DIM;
        const __half* v_ptr = V + base + static_cast<size_t>(j) * HEAD_DIM;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < PER_LANE; ++k) dot += q_r[k] * __half2float(k_ptr[lane + k * kWave]);
        float p = expf(warp_sum_all(dot) * scale - m_val);
        l_val += p;
        #pragma unroll
        for (int k = 0; k < PER_LANE; ++k) o_acc[k] += p * __half2float(v_ptr[lane + k * kWave]);
    }
    const float inv_l = 1.0f / l_val;
    #pragma unroll
    for (int k = 0; k < PER_LANE; ++k) o_ptr[lane + k * kWave] = __float2half_rn(o_acc[k] * inv_l);
}

// V1: Tiled KV in shared memory + single-pass online softmax (FlashAttention-2 style)
__global__ void attn_v1_tiled_online_f16(const __half* __restrict__ Q,
                                         const __half* __restrict__ K,
                                         const __half* __restrict__ V,
                                         __half* __restrict__ O,
                                         int seq_len, float scale) {
    __shared__ __half Ks[KV_TILE][HEAD_DIM];
    __shared__ __half Vs[KV_TILE][HEAD_DIM];

    const int tid = threadIdx.x;        // 0..(Q_PER_BLOCK*kWave-1)
    const int warp_id = tid / kWave;    // 0..Q_PER_BLOCK-1
    const int lane = tid & (kWave - 1); // 0..kWave-1
    const int bh = blockIdx.y;
    const int q_block_start = blockIdx.x * Q_PER_BLOCK;
    const int q_idx = q_block_start + warp_id;
    const int q_max = min(seq_len - 1, q_block_start + Q_PER_BLOCK - 1);

    const size_t base = static_cast<size_t>(bh) * seq_len * HEAD_DIM;
    constexpr int PER_LANE = HEAD_DIM / kWave;
    float q_r[PER_LANE];
    float o_acc[PER_LANE];
    #pragma unroll
    for (int k = 0; k < PER_LANE; ++k) { q_r[k] = 0.0f; o_acc[k] = 0.0f; }
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    if (q_idx < seq_len) {
        const __half* q_ptr = Q + base + static_cast<size_t>(q_idx) * HEAD_DIM;
        #pragma unroll
        for (int k = 0; k < PER_LANE; ++k) q_r[k] = __half2float(q_ptr[lane + k * kWave]);
    }

    const int total_elems = KV_TILE * HEAD_DIM;  // 4096 halves
    for (int kv_start = 0; kv_start <= q_max; kv_start += KV_TILE) {
        for (int e = tid; e < total_elems; e += blockDim.x) {
            int r = e / HEAD_DIM;
            int c = e % HEAD_DIM;
            int gpos = kv_start + r;
            if (gpos < seq_len) {
                Ks[r][c] = K[base + static_cast<size_t>(gpos) * HEAD_DIM + c];
                Vs[r][c] = V[base + static_cast<size_t>(gpos) * HEAD_DIM + c];
            }
        }
        __syncthreads();

        if (q_idx < seq_len) {
            const int valid = min(KV_TILE, seq_len - kv_start);
            const int limit = min(valid, q_idx - kv_start + 1);
            for (int j = 0; j < limit; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < PER_LANE; ++k) dot += q_r[k] * __half2float(Ks[j][lane + k * kWave]);
                float s_ij = warp_sum_all(dot) * scale;
                float m_new = fmaxf(m_i, s_ij);
                float alpha = expf(m_i - m_new);
                float p = expf(s_ij - m_new);
                l_i = l_i * alpha + p;
                #pragma unroll
                for (int k = 0; k < PER_LANE; ++k) {
                    o_acc[k] = o_acc[k] * alpha + p * __half2float(Vs[j][lane + k * kWave]);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < seq_len) {
        __half* o_ptr = O + base + static_cast<size_t>(q_idx) * HEAD_DIM;
        const float inv_l = 1.0f / l_i;
        #pragma unroll
        for (int k = 0; k < PER_LANE; ++k) o_ptr[lane + k * kWave] = __float2half_rn(o_acc[k] * inv_l);
    }
}

// V1b: Tiled KV with +8 SMEM padding to compare against +0 padding bank conflicts
template <int SMEM_PAD>
__global__ void attn_v1_tiled_online_padded_f16(const __half* __restrict__ Q,
                                                const __half* __restrict__ K,
                                                const __half* __restrict__ V,
                                                __half* __restrict__ O,
                                                int seq_len, float scale) {
    __shared__ __half Ks[KV_TILE][HEAD_DIM + SMEM_PAD];
    __shared__ __half Vs[KV_TILE][HEAD_DIM + SMEM_PAD];

    const int tid = threadIdx.x;
    const int warp_id = tid / kWave;
    const int lane = tid & (kWave - 1);
    const int bh = blockIdx.y;
    const int q_block_start = blockIdx.x * Q_PER_BLOCK;
    const int q_idx = q_block_start + warp_id;
    const int q_max = min(seq_len - 1, q_block_start + Q_PER_BLOCK - 1);

    const size_t base = static_cast<size_t>(bh) * seq_len * HEAD_DIM;
    constexpr int PER_LANE = HEAD_DIM / kWave;
    float q_r[PER_LANE];
    float o_acc[PER_LANE];
    #pragma unroll
    for (int k = 0; k < PER_LANE; ++k) { q_r[k] = 0.0f; o_acc[k] = 0.0f; }
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    if (q_idx < seq_len) {
        const __half* q_ptr = Q + base + static_cast<size_t>(q_idx) * HEAD_DIM;
        #pragma unroll
        for (int k = 0; k < PER_LANE; ++k) q_r[k] = __half2float(q_ptr[lane + k * kWave]);
    }

    const int total_elems = KV_TILE * HEAD_DIM;
    for (int kv_start = 0; kv_start <= q_max; kv_start += KV_TILE) {
        for (int e = tid; e < total_elems; e += blockDim.x) {
            int r = e / HEAD_DIM;
            int c = e % HEAD_DIM;
            int gpos = kv_start + r;
            if (gpos < seq_len) {
                Ks[r][c] = K[base + static_cast<size_t>(gpos) * HEAD_DIM + c];
                Vs[r][c] = V[base + static_cast<size_t>(gpos) * HEAD_DIM + c];
            }
        }
        __syncthreads();

        if (q_idx < seq_len) {
            const int valid = min(KV_TILE, seq_len - kv_start);
            const int limit = min(valid, q_idx - kv_start + 1);
            for (int j = 0; j < limit; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < PER_LANE; ++k) dot += q_r[k] * __half2float(Ks[j][lane + k * kWave]);
                float s_ij = warp_sum_all(dot) * scale;
                float m_new = fmaxf(m_i, s_ij);
                float alpha = expf(m_i - m_new);
                float p = expf(s_ij - m_new);
                l_i = l_i * alpha + p;
                #pragma unroll
                for (int k = 0; k < PER_LANE; ++k) {
                    o_acc[k] = o_acc[k] * alpha + p * __half2float(Vs[j][lane + k * kWave]);
                }
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_idx < seq_len) {
        __half* o_ptr = O + base + static_cast<size_t>(q_idx) * HEAD_DIM;
        const float inv_l = 1.0f / l_i;
        #pragma unroll
        for (int k = 0; k < PER_LANE; ++k) o_ptr[lane + k * kWave] = __float2half_rn(o_acc[k] * inv_l);
    }
}

void cpu_ref_causal_attn(const std::vector<__half>& Q, const std::vector<__half>& K,
                         const std::vector<__half>& V, std::vector<float>& O,
                         int seq_len, int q_check) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    std::vector<float> scores(seq_len);
    for (int i = 0; i < q_check; ++i) {
        float m = -std::numeric_limits<float>::infinity();
        for (int j = 0; j <= i; ++j) {
            double dot = 0.0;
            for (int d = 0; d < HEAD_DIM; ++d) {
                dot += double(__half2float(Q[i * HEAD_DIM + d])) *
                       double(__half2float(K[j * HEAD_DIM + d]));
            }
            scores[j] = static_cast<float>(dot * scale);
            if (scores[j] > m) m = scores[j];
        }
        double l = 0.0;
        for (int j = 0; j <= i; ++j) { scores[j] = std::exp(scores[j] - m); l += scores[j]; }
        for (int d = 0; d < HEAD_DIM; ++d) {
            double acc = 0.0;
            for (int j = 0; j <= i; ++j) acc += (scores[j] / l) * __half2float(V[j * HEAD_DIM + d]);
            O[i * HEAD_DIM + d] = static_cast<float>(acc);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int bh = 32, seq_len = 512, warmup = 5, repeats = 20;
    bool flush_l2 = false, include_pad8 = false;
    std::string summary_csv, ext_csv;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bh") && i + 1 < argc) bh = parse_pos_int(argv[++i], 1, 4096, "--bh");
        else if (!std::strcmp(argv[i], "--seq") && i + 1 < argc) seq_len = parse_pos_int(argv[++i], 1, 32768, "--seq");
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = parse_pos_int(argv[++i], 0, 10000, "--warmup");
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = parse_pos_int(argv[++i], 1, 100000, "--repeats");
        else if (!std::strcmp(argv[i], "--include-pad8")) include_pad8 = true;
        else if (!std::strcmp(argv[i], "--flush-l2")) {
            if (i + 1 < argc && argv[i + 1][0] != '-') flush_l2 = (parse_pos_int(argv[++i], 0, 1, "--flush-l2") != 0);
            else flush_l2 = true;
        }
        else if (!std::strcmp(argv[i], "--summary-csv") && i + 1 < argc) summary_csv = argv[++i];
        else if (!std::strcmp(argv[i], "--ext-csv") && i + 1 < argc) ext_csv = argv[++i];
    }

#ifndef ENGINE_WAVE64
    require_warp32("flash_attn_fwd");
#endif
    const size_t total = static_cast<size_t>(bh) * seq_len * HEAD_DIM;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<__half> hQ(total), hK(total), hV(total), hO(total);
    for (size_t i = 0; i < total; ++i) {
        hQ[i] = __float2half_rn(dist(rng));
        hK[i] = __float2half_rn(dist(rng));
        hV[i] = __float2half_rn(dist(rng));
    }

    const int q_check = std::min(seq_len, 16);
    std::vector<float> ref(static_cast<size_t>(q_check) * HEAD_DIM, 0.0f);
    cpu_ref_causal_attn(hQ, hK, hV, ref, seq_len, q_check);

    __half *dQ, *dK, *dV, *dO;
    CUDA_CHECK(cudaMalloc(&dQ, total * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dK, total * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dV, total * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dO, total * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), total * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, hK.data(), total * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, hV.data(), total * sizeof(__half), cudaMemcpyHostToDevice));

    // Causal FLOPs ~= 2 * bh * seq^2 * d (QK + PV summed over lower triangle)
    const double flops = 2.0 * bh * double(seq_len) * double(seq_len) * HEAD_DIM;
    const std::string shape_str = "bh" + std::to_string(bh) + "_s" + std::to_string(seq_len) + "_d128";

    auto check = [&]() {
        CUDA_CHECK(cudaMemcpy(hO.data(), dO, static_cast<size_t>(q_check) * HEAD_DIM * sizeof(__half),
                              cudaMemcpyDeviceToHost));
        std::vector<float> got(ref.size());
        for (size_t i = 0; i < ref.size(); ++i) got[i] = __half2float(hO[i]);
        return compute_err(ref, got);
    };

    auto launch_v0 = [&] {
        dim3 g(seq_len, bh), b(kWave);
        attn_v0_naive_2pass_f16<<<g, b>>>(dQ, dK, dV, dO, seq_len, scale);
    };
    auto launch_v1 = [&] {
        dim3 g((seq_len + Q_PER_BLOCK - 1) / Q_PER_BLOCK, bh), b(Q_PER_BLOCK * kWave);
        attn_v1_tiled_online_f16<<<g, b>>>(dQ, dK, dV, dO, seq_len, scale);
    };

    launch_v0(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    ErrMetrics e0 = check();
    assert_finite_metrics(e0, "fa2_v0_naive_2pass");
    float ms0 = 0.0f;
    {
        ScopedNvtxRange r("fa2_v0_naive_2pass");
        ms0 = time_kernel_ms_ex(launch_v0, warmup, repeats, flush_l2);
    }
    double tflops0 = (flops / 1e12) / (ms0 / 1e3);

    launch_v1(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    ErrMetrics e1 = check();
    assert_finite_metrics(e1, "fa2_v1_tiled_online");
    float ms1 = 0.0f;
    {
        ScopedNvtxRange r("fa2_v1_tiled_online");
        ms1 = time_kernel_ms_ex(launch_v1, warmup, repeats, flush_l2);
    }
    double tflops1 = (flops / 1e12) / (ms1 / 1e3);
    double sp = ms0 / ms1;

    std::printf("[FlashAttn2 fp16%s] v0_naive_2pass   %-18s %8.4f ms %6.2f TFLOPS 1.00x max_abs=%.2e\n",
                flush_l2 ? " COLD" : "", shape_str.c_str(), ms0, tflops0, e0.max_abs);
    std::printf("[FlashAttn2 fp16%s] v1_tiled_online  %-18s %8.4f ms %6.2f TFLOPS %.2fx max_abs=%.2e\n",
                flush_l2 ? " COLD" : "", shape_str.c_str(), ms1, tflops1, sp, e1.max_abs);

    char bbuf[64], c0[64], c1[64], nb[160];
    std::snprintf(bbuf, sizeof(bbuf), "%.4fms", ms0);
    std::snprintf(c0, sizeof(c0), "%.4fms/%.2fTF", ms0, tflops0);
    std::snprintf(c1, sizeof(c1), "%.4fms/%.2fTF", ms1, tflops1);
    std::snprintf(nb, sizeof(nb), "speedup=%.2fx;max_abs=%.2e;causal=1;l2=%s",
                  sp, e1.max_abs, flush_l2 ? "cold" : "hot");
    log_benchmark_row(summary_csv, ext_csv, "flash_attn", "fa2_v0_naive_2pass", "fp16",
                      shape_str, bbuf, c0, "baseline_2pass", ms0, 0.0, tflops0, e0.max_abs, e0.max_rel, 1.0);
    log_benchmark_row(summary_csv, ext_csv, "flash_attn", "fa2_v1_tiled_online", "fp16",
                      shape_str, bbuf, c1, nb, ms1, 0.0, tflops1, e1.max_abs, e1.max_rel, sp);

    if (include_pad8) {
        auto launch_pad8 = [&] {
            dim3 g((seq_len + Q_PER_BLOCK - 1) / Q_PER_BLOCK, bh), b(Q_PER_BLOCK * kWave);
            attn_v1_tiled_online_padded_f16<8><<<g, b>>>(dQ, dK, dV, dO, seq_len, scale);
        };
        launch_pad8(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
        ErrMetrics e2 = check();
        assert_finite_metrics(e2, "fa2_v1_tiled_online_pad8");
        float ms2 = 0.0f;
        {
            ScopedNvtxRange r("fa2_v1_tiled_online_pad8");
            ms2 = time_kernel_ms_ex(launch_pad8, warmup, repeats, flush_l2);
        }
        double tflops2 = (flops / 1e12) / (ms2 / 1e3);
        double sp2 = ms0 / ms2;
        std::printf("[FlashAttn2 fp16%s] v1_pad8          %-18s %8.4f ms %6.2f TFLOPS %.2fx max_abs=%.2e\n",
                    flush_l2 ? " COLD" : "", shape_str.c_str(), ms2, tflops2, sp2, e2.max_abs);
        char c2[64], nb2[160];
        std::snprintf(c2, sizeof(c2), "%.4fms/%.2fTF", ms2, tflops2);
        std::snprintf(nb2, sizeof(nb2), "speedup=%.2fx;max_abs=%.2e;smem_pad=8;l2=%s",
                      sp2, e2.max_abs, flush_l2 ? "cold" : "hot");
        log_benchmark_row(summary_csv, ext_csv, "flash_attn", "fa2_v1_tiled_online_pad8", "fp16",
                          shape_str, bbuf, c2, nb2, ms2, 0.0, tflops2, e2.max_abs, e2.max_rel, sp2);
    }

    CUDA_CHECK(cudaFree(dQ)); CUDA_CHECK(cudaFree(dK));
    CUDA_CHECK(cudaFree(dV)); CUDA_CHECK(cudaFree(dO));
    return 0;
}
