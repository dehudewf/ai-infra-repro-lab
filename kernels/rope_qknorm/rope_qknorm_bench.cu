// Clean-room Qwen3-style per-head QK-Norm + GPT-NeoX/Qwen rotate_half RoPE.
// Compares:
//   v0_unfused : separate per-head RMSNorm kernel (writes back to HBM) + separate RoPE kernel
//   v1_fused   : single-pass fused QK-Norm + RoPE (keeps normalized head in registers, saves 1 HBM round-trip)

#include "../common/cuda_utils.cuh"

#include <cstring>
#include <random>

namespace {

constexpr float RMS_EPS = 1e-6f;

#ifdef ENGINE_WAVE64
constexpr int kWave = 64;
__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffffffffffULL, v, off);
    return v;
}
__device__ __forceinline__ float wave_bcast0(float v) {
    return __shfl_sync(0xffffffffffffffffULL, v, 0);
}
#else
constexpr int kWave = 32;
__device__ __forceinline__ float wave_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float wave_bcast0(float v) {
    return __shfl_sync(0xffffffffu, v, 0);
}
#endif

// Q/K layout: [batch_seq, num_heads, head_dim]
// cos/sin layout: [batch_seq, half_d] where half_d = head_dim / 2 (rotate_half convention)
__global__ void qk_rmsnorm_only_f16(const __half* __restrict__ x, const __half* __restrict__ w,
                                    __half* __restrict__ out, int num_heads, int head_dim) {
    const int head_global = blockIdx.x;
    const int h = head_global % num_heads;
    const __half* xr = x + static_cast<size_t>(head_global) * head_dim;
    __half* yr = out + static_cast<size_t>(head_global) * head_dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += kWave) {
        float v = __half2float(xr[d]);
        sq += v * v;
    }
    const float total = wave_bcast0(wave_sum(sq));
    const float inv = rsqrtf(total / static_cast<float>(head_dim) + RMS_EPS);
    for (int d = threadIdx.x; d < head_dim; d += kWave) {
        yr[d] = __float2half_rn(__half2float(xr[d]) * inv * __half2float(w[d]));
    }
    (void)h;
}

__global__ void rope_only_f16(const __half* __restrict__ x, const float* __restrict__ cos_tab,
                              const float* __restrict__ sin_tab, __half* __restrict__ out,
                              int num_heads, int head_dim) {
    const int half_d = head_dim >> 1;
    const int head_global = blockIdx.x;
    const int seq_idx = head_global / num_heads;
    const __half* xr = x + static_cast<size_t>(head_global) * head_dim;
    __half* yr = out + static_cast<size_t>(head_global) * head_dim;
    const float* c_ptr = cos_tab + static_cast<size_t>(seq_idx) * half_d;
    const float* s_ptr = sin_tab + static_cast<size_t>(seq_idx) * half_d;

    for (int d = threadIdx.x; d < half_d; d += kWave) {
        float x1 = __half2float(xr[d]);
        float x2 = __half2float(xr[d + half_d]);
        float c = c_ptr[d];
        float s = s_ptr[d];
        yr[d] = __float2half_rn(x1 * c - x2 * s);
        yr[d + half_d] = __float2half_rn(x2 * c + x1 * s);
    }
}

// Fast fused path for head_dim == 128:
//   wave=32: lane t owns (t, t+32, t+64, t+96)
//   wave=64: lane t owns (t, t+64)
// rotate_half pairs stay purely in registers in both cases!
__global__ void fused_qknorm_rope_hd128_f16(const __half* __restrict__ q_in,
                                            const __half* __restrict__ k_in,
                                            const __half* __restrict__ q_w,
                                            const __half* __restrict__ k_w,
                                            const float* __restrict__ cos_tab,
                                            const float* __restrict__ sin_tab,
                                            __half* __restrict__ q_out,
                                            __half* __restrict__ k_out,
                                            int num_q_heads, int num_kv_heads) {
    const int heads_per_tok = num_q_heads + num_kv_heads;
    const int idx = blockIdx.x;
    const int seq_idx = idx / heads_per_tok;
    const int local_h = idx % heads_per_tok;
    const bool is_q = (local_h < num_q_heads);

    const __half* in_ptr = is_q
        ? (q_in + (static_cast<size_t>(seq_idx) * num_q_heads + local_h) * 128)
        : (k_in + (static_cast<size_t>(seq_idx) * num_kv_heads + (local_h - num_q_heads)) * 128);
    __half* out_ptr = is_q
        ? (q_out + (static_cast<size_t>(seq_idx) * num_q_heads + local_h) * 128)
        : (k_out + (static_cast<size_t>(seq_idx) * num_kv_heads + (local_h - num_q_heads)) * 128);
    const __half* w_ptr = is_q ? q_w : k_w;

    const int t = threadIdx.x;
    const float* c_ptr = cos_tab + static_cast<size_t>(seq_idx) * 64;
    const float* s_ptr = sin_tab + static_cast<size_t>(seq_idx) * 64;
#ifdef ENGINE_WAVE64
    const float v0 = __half2float(in_ptr[t]);
    const float v2 = __half2float(in_ptr[t + 64]);
    const float total = wave_bcast0(wave_sum(v0 * v0 + v2 * v2));
    const float inv = rsqrtf(total / 128.0f + RMS_EPS);
    const float n0 = v0 * inv * __half2float(w_ptr[t]);
    const float n2 = v2 * inv * __half2float(w_ptr[t + 64]);
    const float c0 = c_ptr[t], s0 = s_ptr[t];
    out_ptr[t]      = __float2half_rn(n0 * c0 - n2 * s0);
    out_ptr[t + 64] = __float2half_rn(n2 * c0 + n0 * s0);
#else
    const float v0 = __half2float(in_ptr[t]);
    const float v1 = __half2float(in_ptr[t + 32]);
    const float v2 = __half2float(in_ptr[t + 64]);
    const float v3 = __half2float(in_ptr[t + 96]);

    const float sq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    const float total = wave_bcast0(wave_sum(sq));
    const float inv = rsqrtf(total / 128.0f + RMS_EPS);

    const float n0 = v0 * inv * __half2float(w_ptr[t]);
    const float n1 = v1 * inv * __half2float(w_ptr[t + 32]);
    const float n2 = v2 * inv * __half2float(w_ptr[t + 64]);
    const float n3 = v3 * inv * __half2float(w_ptr[t + 96]);

    const float c0 = c_ptr[t], s0 = s_ptr[t];
    const float c1 = c_ptr[t + 32], s1 = s_ptr[t + 32];

    out_ptr[t]      = __float2half_rn(n0 * c0 - n2 * s0);
    out_ptr[t + 64] = __float2half_rn(n2 * c0 + n0 * s0);
    out_ptr[t + 32] = __float2half_rn(n1 * c1 - n3 * s1);
    out_ptr[t + 96] = __float2half_rn(n3 * c1 + n1 * s1);
#endif
}

void cpu_ref(const std::vector<float>& x, const std::vector<float>& w,
             const std::vector<float>& cos_tab, const std::vector<float>& sin_tab,
             std::vector<float>& out, int seq, int num_heads, int head_dim) {
    const int half_d = head_dim / 2;
    const size_t base = (static_cast<size_t>(seq) * num_heads) * head_dim;
    for (int h = 0; h < num_heads; ++h) {
        const size_t off = base + static_cast<size_t>(h) * head_dim;
        double sq = 0.0;
        for (int d = 0; d < head_dim; ++d) sq += double(x[off + d]) * double(x[off + d]);
        const double inv = 1.0 / std::sqrt(sq / head_dim + RMS_EPS);
        for (int d = 0; d < half_d; ++d) {
            double n1 = double(x[off + d]) * inv * double(w[d]);
            double n2 = double(x[off + d + half_d]) * inv * double(w[d + half_d]);
            double c = cos_tab[seq * half_d + d];
            double s = sin_tab[seq * half_d + d];
            out[off + d] = static_cast<float>(n1 * c - n2 * s);
            out[off + d + half_d] = static_cast<float>(n2 * c + n1 * s);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int bs = 512, nq = 32, nkv = 8, hd = 128, warmup = 20, repeats = 100;
    bool flush_l2 = false;
    std::string summary_csv, ext_csv;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--batch-seq") && i + 1 < argc) bs = parse_pos_int(argv[++i], 1, 131072, "--batch-seq");
        else if (!std::strcmp(argv[i], "--nq") && i + 1 < argc) nq = parse_pos_int(argv[++i], 1, 256, "--nq");
        else if (!std::strcmp(argv[i], "--nkv") && i + 1 < argc) nkv = parse_pos_int(argv[++i], 1, 256, "--nkv");
        else if (!std::strcmp(argv[i], "--head-dim") && i + 1 < argc) hd = parse_pos_int(argv[++i], 2, 512, "--head-dim");
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = parse_pos_int(argv[++i], 0, 10000, "--warmup");
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = parse_pos_int(argv[++i], 1, 100000, "--repeats");
        else if (!std::strcmp(argv[i], "--flush-l2")) {
            if (i + 1 < argc && argv[i + 1][0] != '-') flush_l2 = (parse_pos_int(argv[++i], 0, 1, "--flush-l2") != 0);
            else flush_l2 = true;
        }
        else if (!std::strcmp(argv[i], "--summary-csv") && i + 1 < argc) summary_csv = argv[++i];
        else if (!std::strcmp(argv[i], "--ext-csv") && i + 1 < argc) ext_csv = argv[++i];
    }
    if (hd != 128) {
        std::fprintf(stderr, "Fast fused path expects head_dim=128 (got %d).\n", hd);
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.warpSize != kWave) {
        std::fprintf(stderr, "[UNSUPPORTED] qknorm_rope_fused built for wave=%d (got warpSize=%d)\n",
                     kWave, prop.warpSize);
        return 6;
    }

    const size_t q_elems = static_cast<size_t>(bs) * nq * hd;
    const size_t k_elems = static_cast<size_t>(bs) * nkv * hd;
    const int half_d = hd / 2;

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<__half> hq(q_elems), hk(k_elems), hqw(hd), hkw(hd), hqo(q_elems), hko(k_elems);
    std::vector<float> hq_f(q_elems), hk_f(k_elems), hqw_f(hd), hkw_f(hd);
    std::vector<float> hcos(static_cast<size_t>(bs) * half_d), hsin(static_cast<size_t>(bs) * half_d);
    for (size_t i = 0; i < q_elems; ++i) { hq[i] = __float2half_rn(dist(rng)); hq_f[i] = __half2float(hq[i]); }
    for (size_t i = 0; i < k_elems; ++i) { hk[i] = __float2half_rn(dist(rng)); hk_f[i] = __half2float(hk[i]); }
    for (int d = 0; d < hd; ++d) {
        hqw[d] = __float2half_rn(0.8f + 0.2f * dist(rng)); hqw_f[d] = __half2float(hqw[d]);
        hkw[d] = __float2half_rn(0.8f + 0.2f * dist(rng)); hkw_f[d] = __half2float(hkw[d]);
    }
    for (int s = 0; s < bs; ++s) {
        for (int d = 0; d < half_d; ++d) {
            float freq = std::pow(10000.0f, -2.0f * d / static_cast<float>(hd));
            float ang = static_cast<float>(s) * freq;
            hcos[static_cast<size_t>(s) * half_d + d] = std::cos(ang);
            hsin[static_cast<size_t>(s) * half_d + d] = std::sin(ang);
        }
    }

    // Check first 8 tokens + last token
    std::vector<int> check_s;
    for (int s = 0; s < std::min(bs, 8); ++s) check_s.push_back(s);
    if (bs - 1 >= 8) check_s.push_back(bs - 1);
    std::vector<float> hq_ref(q_elems, 0.0f), hk_ref(k_elems, 0.0f);
    for (int s : check_s) {
        cpu_ref(hq_f, hqw_f, hcos, hsin, hq_ref, s, nq, hd);
        cpu_ref(hk_f, hkw_f, hcos, hsin, hk_ref, s, nkv, hd);
    }

    __half *dq, *dk, *dqw, *dkw, *dq_mid, *dk_mid, *dq_out, *dk_out;
    float *dcos, *dsin;
    CUDA_CHECK(cudaMalloc(&dq, q_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dk, k_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dqw, hd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dkw, hd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dq_mid, q_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dk_mid, k_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dq_out, q_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dk_out, k_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&dcos, hcos.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dsin, hsin.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dq, hq.data(), q_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk, hk.data(), k_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dqw, hqw.data(), hd * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dkw, hkw.data(), hd * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dcos, hcos.data(), hcos.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dsin, hsin.data(), hsin.size() * sizeof(float), cudaMemcpyHostToDevice));

    const double logical_bytes = static_cast<double>(2ULL * (q_elems + k_elems)) * sizeof(__half) +
                                 static_cast<double>(2ULL * hcos.size()) * sizeof(float);
    const std::string shape_str = "s" + std::to_string(bs) + "_q" + std::to_string(nq) +
                                  "_kv" + std::to_string(nkv) + "_d" + std::to_string(hd);

    auto verify_q_k = [&]() {
        CUDA_CHECK(cudaMemcpy(hqo.data(), dq_out, q_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hko.data(), dk_out, k_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        std::vector<float> rq, gq, rk, gk;
        for (int s : check_s) {
            size_t qb = static_cast<size_t>(s) * nq * hd;
            size_t kb = static_cast<size_t>(s) * nkv * hd;
            for (int i = 0; i < nq * hd; ++i) { rq.push_back(hq_ref[qb + i]); gq.push_back(__half2float(hqo[qb + i])); }
            for (int i = 0; i < nkv * hd; ++i) { rk.push_back(hk_ref[kb + i]); gk.push_back(__half2float(hko[kb + i])); }
        }
        ErrMetrics eq = compute_err(rq, gq), ek = compute_err(rk, gk);
        return ErrMetrics{std::max(eq.max_abs, ek.max_abs), std::max(eq.max_rel, ek.max_rel)};
    };

    auto launch_unfused = [&] {
        qk_rmsnorm_only_f16<<<bs * nq, kWave>>>(dq, dqw, dq_mid, nq, hd);
        qk_rmsnorm_only_f16<<<bs * nkv, kWave>>>(dk, dkw, dk_mid, nkv, hd);
        rope_only_f16<<<bs * nq, kWave>>>(dq_mid, dcos, dsin, dq_out, nq, hd);
        rope_only_f16<<<bs * nkv, kWave>>>(dk_mid, dcos, dsin, dk_out, nkv, hd);
    };
    auto launch_fused = [&] {
        fused_qknorm_rope_hd128_f16<<<bs * (nq + nkv), kWave>>>(
            dq, dk, dqw, dkw, dcos, dsin, dq_out, dk_out, nq, nkv);
    };

    launch_unfused(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    ErrMetrics e0 = verify_q_k();
    assert_finite_metrics(e0, "qknorm_rope_v0_unfused");
    float ms0 = 0.0f;
    {
        ScopedNvtxRange r("qknorm_rope_v0_unfused_4launch");
        ms0 = time_kernel_ms_ex(launch_unfused, warmup, repeats, flush_l2);
    }
    double bw0 = (logical_bytes / 1e9) / (ms0 / 1e3);

    launch_fused(); CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    ErrMetrics e1 = verify_q_k();
    assert_finite_metrics(e1, "qknorm_rope_v1_fused");
    float ms1 = 0.0f;
    {
        ScopedNvtxRange r("qknorm_rope_v1_fused_1launch");
        ms1 = time_kernel_ms_ex(launch_fused, warmup, repeats, flush_l2);
    }
    double bw1 = (logical_bytes / 1e9) / (ms1 / 1e3);
    double speedup = ms0 / ms1;

    std::printf("[QK-Norm+RoPE fp16%s] v0_unfused  %-20s  %8.4f ms  %7.1f GB/s (eff)  1.00x  max_abs=%.2e\n",
                flush_l2 ? " COLD" : "", shape_str.c_str(), ms0, bw0, e0.max_abs);
    std::printf("[QK-Norm+RoPE fp16%s] v1_fused    %-20s  %8.4f ms  %7.1f GB/s (eff)  %.2fx  max_abs=%.2e\n",
                flush_l2 ? " COLD" : "", shape_str.c_str(), ms1, bw1, speedup, e1.max_abs);

    char bbuf[64], cbuf0[64], cbuf1[64], nbuf[160];
    std::snprintf(bbuf, sizeof(bbuf), "%.4fms", ms0);
    std::snprintf(cbuf0, sizeof(cbuf0), "%.4fms/%.1fGBs", ms0, bw0);
    std::snprintf(cbuf1, sizeof(cbuf1), "%.4fms/%.1fGBs", ms1, bw1);
    std::snprintf(nbuf, sizeof(nbuf), "speedup=%.2fx;max_abs=%.2e;logical_io;l2=%s",
                  speedup, e1.max_abs, flush_l2 ? "cold" : "hot");
    log_benchmark_row(summary_csv, ext_csv, "rope_qknorm", "qknorm_rope_v0_unfused", "fp16",
                      shape_str, bbuf, cbuf0, flush_l2 ? "baseline_4_launches;l2=cold" : "baseline_4_launches",
                      ms0, bw0, 0.0, e0.max_abs, e0.max_rel, 1.0);
    log_benchmark_row(summary_csv, ext_csv, "rope_qknorm", "qknorm_rope_v1_fused", "fp16",
                      shape_str, bbuf, cbuf1, nbuf, ms1, bw1, 0.0, e1.max_abs, e1.max_rel, speedup);

    CUDA_CHECK(cudaFree(dq)); CUDA_CHECK(cudaFree(dk));
    CUDA_CHECK(cudaFree(dqw)); CUDA_CHECK(cudaFree(dkw));
    CUDA_CHECK(cudaFree(dq_mid)); CUDA_CHECK(cudaFree(dk_mid));
    CUDA_CHECK(cudaFree(dq_out)); CUDA_CHECK(cudaFree(dk_out));
    CUDA_CHECK(cudaFree(dcos)); CUDA_CHECK(cudaFree(dsin));
    return 0;
}
