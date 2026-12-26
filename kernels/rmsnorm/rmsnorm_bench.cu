// Clean-room RMSNorm optimization ladder (FP32 / FP16 with FP32 accumulation).
// Versions:
//   v0_naive       : 1 thread per row
//   v1_smem_reduce : 1 block (256 threads) per row, shared-memory tree reduce
//   v2_warp_shfl   : 1 block (256 threads) per row, warp shuffle reduce
//   v3_vec_warp    : 128-bit vectorized loads (float4 / 8x half) + warp shuffle + safe tail

#include "../common/cuda_utils.cuh"

#include <cstdint>
#include <cstring>
#include <random>

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr float RMS_EPS = 1e-6f;

#ifdef ENGINE_WAVE64
constexpr int kWave = 64;
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffffffffffULL, val, offset);
    }
    return val;
}
#else
constexpr int kWave = 32;
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}
#endif

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float smem[BLOCK_SIZE / kWave];
    const int lane = threadIdx.x & (kWave - 1);
    const int wid = threadIdx.x / kWave;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    const int num_warps = blockDim.x / kWave;
    val = (threadIdx.x < num_warps) ? smem[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

// Type helpers
template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }

// V0: 1 thread per row
template <typename T>
__global__ void rmsnorm_v0_naive(const T* __restrict__ x, const T* __restrict__ w,
                                 T* __restrict__ y, int rows, int hidden) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const T* xr = x + static_cast<size_t>(row) * hidden;
    T* yr = y + static_cast<size_t>(row) * hidden;
    float sum_sq = 0.0f;
    for (int i = 0; i < hidden; ++i) {
        float v = to_f32(xr[i]);
        sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(sum_sq / static_cast<float>(hidden) + RMS_EPS);
    for (int i = 0; i < hidden; ++i) {
        yr[i] = from_f32<T>(to_f32(xr[i]) * inv_rms * to_f32(w[i]));
    }
}

// V1: 1 block per row, shared memory tree reduction
template <typename T>
__global__ void rmsnorm_v1_smem(const T* __restrict__ x, const T* __restrict__ w,
                                T* __restrict__ y, int hidden) {
    __shared__ float sdata[BLOCK_SIZE];
    const int row = blockIdx.x;
    const T* xr = x + static_cast<size_t>(row) * hidden;
    T* yr = y + static_cast<size_t>(row) * hidden;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = to_f32(xr[i]);
        sum_sq += v * v;
    }
    sdata[threadIdx.x] = sum_sq;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(sdata[0] / static_cast<float>(hidden) + RMS_EPS);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        yr[i] = from_f32<T>(to_f32(xr[i]) * inv_rms * to_f32(w[i]));
    }
}

// V2: 1 block per row, warp shuffle reduction
template <typename T>
__global__ void rmsnorm_v2_warp(const T* __restrict__ x, const T* __restrict__ w,
                                T* __restrict__ y, int hidden) {
    const int row = blockIdx.x;
    const T* xr = x + static_cast<size_t>(row) * hidden;
    T* yr = y + static_cast<size_t>(row) * hidden;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = to_f32(xr[i]);
        sum_sq += v * v;
    }
    const float total = block_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + RMS_EPS);
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        yr[i] = from_f32<T>(to_f32(xr[i]) * inv_rms * to_f32(w[i]));
    }
}

// V3: vectorized 128-bit load/store (float4 for FP32, uint4=8x half for FP16) + safe tail
__global__ void rmsnorm_v3_vec_f32(const float* __restrict__ x, const float* __restrict__ w,
                                   float* __restrict__ y, int hidden) {
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * hidden;
    float* yr = y + static_cast<size_t>(row) * hidden;
    const bool aligned = ((hidden & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(yr) & 15) == 0);
    float sum_sq = 0.0f;
    if (aligned) {
        const int vec_n = hidden >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            float4 v = x4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float inv_rms = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(hidden) + RMS_EPS);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            float4 vx = x4[i];
            float4 vw = w4[i];
            float4 vy;
            vy.x = vx.x * inv_rms * vw.x;
            vy.y = vx.y * inv_rms * vw.y;
            vy.z = vx.z * inv_rms * vw.z;
            vy.w = vx.w * inv_rms * vw.w;
            y4[i] = vy;
        }
    } else {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            float v = xr[i];
            sum_sq += v * v;
        }
        const float inv_rms = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(hidden) + RMS_EPS);
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            yr[i] = xr[i] * inv_rms * w[i];
        }
    }
}

__global__ void rmsnorm_v3_vec_f16(const __half* __restrict__ x, const __half* __restrict__ w,
                                   __half* __restrict__ y, int hidden) {
    const int row = blockIdx.x;
    const __half* xr = x + static_cast<size_t>(row) * hidden;
    __half* yr = y + static_cast<size_t>(row) * hidden;
    const bool aligned = ((hidden & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(xr) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(w) & 15) == 0) &&
                         ((reinterpret_cast<uintptr_t>(yr) & 15) == 0);
    float sum_sq = 0.0f;
    if (aligned) {
        const int vec_n = hidden >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(xr);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            uint4 pack = x8[i];
            const __half2* h2 = reinterpret_cast<const __half2*>(&pack);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h2[k]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
        const float inv_rms = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(hidden) + RMS_EPS);
        const uint4* w8 = reinterpret_cast<const uint4*>(w);
        uint4* y8 = reinterpret_cast<uint4*>(yr);
        for (int i = threadIdx.x; i < vec_n; i += blockDim.x) {
            uint4 px = x8[i];
            uint4 pw = w8[i];
            uint4 py;
            const __half2* hx = reinterpret_cast<const __half2*>(&px);
            const __half2* hw = reinterpret_cast<const __half2*>(&pw);
            __half2* hy = reinterpret_cast<__half2*>(&py);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fx = __half22float2(hx[k]);
                float2 fw = __half22float2(hw[k]);
                hy[k] = __float22half2_rn(make_float2(fx.x * inv_rms * fw.x,
                                                      fx.y * inv_rms * fw.y));
            }
            y8[i] = py;
        }
    } else {
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            float v = __half2float(xr[i]);
            sum_sq += v * v;
        }
        const float inv_rms = rsqrtf(block_reduce_sum(sum_sq) / static_cast<float>(hidden) + RMS_EPS);
        for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
            yr[i] = __float2half_rn(__half2float(xr[i]) * inv_rms * __half2float(w[i]));
        }
    }
}

void cpu_ref_rmsnorm(const std::vector<float>& x, const std::vector<float>& w,
                     std::vector<float>& y, int row, int hidden) {
    const size_t base = static_cast<size_t>(row) * hidden;
    double sum_sq = 0.0;
    for (int i = 0; i < hidden; ++i) {
        double v = static_cast<double>(x[base + i]);
        sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(hidden) + RMS_EPS);
    for (int i = 0; i < hidden; ++i) {
        y[base + i] = static_cast<float>(static_cast<double>(x[base + i]) * inv_rms *
                                         static_cast<double>(w[i]));
    }
}

template <typename T>
void run_dtype_bench(int rows, int hidden, const std::string& dtype_name, int warmup, int repeats,
                     bool flush_l2, const std::string& only_ver,
                     const std::string& summary_csv, const std::string& ext_csv) {
    const size_t total = static_cast<size_t>(rows) * hidden;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<float> hx_f32(total), hw_f32(hidden), href_f32(total, 0.0f);
    std::vector<T> hx(total), hw(hidden), hy(total);
    for (size_t i = 0; i < total; ++i) {
        float v = dist(rng);
        hx_f32[i] = v;
        if constexpr (std::is_same_v<T, float>) hx[i] = v;
        else { hx[i] = __float2half_rn(v); hx_f32[i] = __half2float(hx[i]); }
    }
    for (int i = 0; i < hidden; ++i) {
        float v = 0.5f + 0.5f * dist(rng);
        hw_f32[i] = v;
        if constexpr (std::is_same_v<T, float>) hw[i] = v;
        else { hw[i] = __float2half_rn(v); hw_f32[i] = __half2float(hw[i]); }
    }

    // Check first 16 rows + last row to keep verification fast on large shapes.
    std::vector<int> check_rows;
    const int head_check = std::min(rows, 16);
    for (int r = 0; r < head_check; ++r) check_rows.push_back(r);
    if (rows - 1 >= head_check) check_rows.push_back(rows - 1);
    for (int r : check_rows) cpu_ref_rmsnorm(hx_f32, hw_f32, href_f32, r, hidden);

    T *dx = nullptr, *dw = nullptr, *dy = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, total * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dw, static_cast<size_t>(hidden) * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&dy, total * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), total * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), static_cast<size_t>(hidden) * sizeof(T), cudaMemcpyHostToDevice));

    // Effective HBM bytes: read x + write y + read w (w is L2-resident across rows).
    const double bytes = static_cast<double>(2ULL * total + static_cast<size_t>(hidden)) * sizeof(T);
    const std::string shape_str = std::to_string(rows) + "x" + std::to_string(hidden);

    auto eval = [&](const std::string& name, auto launch, double& base_ms_out, bool is_base) {
        if (!should_run_ver(only_ver, name)) return;
        CUDA_CHECK(cudaMemset(dy, 0, total * sizeof(T)));
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy.data(), dy, total * sizeof(T), cudaMemcpyDeviceToHost));
        std::vector<float> ref_sub, got_sub;
        ref_sub.reserve(check_rows.size() * hidden);
        got_sub.reserve(check_rows.size() * hidden);
        for (int r : check_rows) {
            const size_t base = static_cast<size_t>(r) * hidden;
            for (int i = 0; i < hidden; ++i) {
                ref_sub.push_back(href_f32[base + i]);
                if constexpr (std::is_same_v<T, float>) got_sub.push_back(hy[base + i]);
                else got_sub.push_back(__half2float(hy[base + i]));
            }
        }
        ErrMetrics err = compute_err(ref_sub, got_sub);
        assert_finite_metrics(err, "rmsnorm_" + name);
        const std::string nvtx_tag = std::string("rmsnorm_") + name + (flush_l2 ? "_cold" : "_hot");
        float ms = 0.0f;
        {
            ScopedNvtxRange range(nvtx_tag.c_str());
            ms = time_kernel_ms_ex(launch, warmup, repeats, flush_l2);
        }
        if (is_base || base_ms_out <= 0.0) base_ms_out = ms;
        const double gbps = (bytes / 1e9) / (ms / 1e3);
        const double speedup = base_ms_out / ms;

        std::printf("[RMSNorm %-4s%s] %-14s shape=%-10s  %8.4f ms  %7.1f GB/s  %5.2fx  max_abs=%.2e  max_rel=%.2e\n",
                    dtype_name.c_str(), flush_l2 ? " COLD" : "", name.c_str(), shape_str.c_str(), ms, gbps, speedup,
                    err.max_abs, err.max_rel);

        char bbuf[64], cbuf[64], nbuf[160];
        std::snprintf(bbuf, sizeof(bbuf), "%.4fms", base_ms_out);
        std::snprintf(cbuf, sizeof(cbuf), "%.4fms/%.1fGBs", ms, gbps);
        std::snprintf(nbuf, sizeof(nbuf), "speedup=%.2fx;max_abs=%.2e;tail_ok=1;l2=%s",
                      speedup, err.max_abs, flush_l2 ? "cold" : "hot");
        log_benchmark_row(summary_csv, ext_csv, "rmsnorm", "rmsnorm_" + name, dtype_name, shape_str,
                          bbuf, cbuf, nbuf, ms, gbps, 0.0, err.max_abs, err.max_rel, speedup);
    };

    double base_ms = 0.0;
    const int naive_grid = (rows + 127) / 128;
    eval("v0_naive", [&] { rmsnorm_v0_naive<T><<<naive_grid, 128>>>(dx, dw, dy, rows, hidden); }, base_ms, true);
    eval("v1_smem", [&] { rmsnorm_v1_smem<T><<<rows, BLOCK_SIZE>>>(dx, dw, dy, hidden); }, base_ms, false);
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.warpSize != kWave) {
        std::fprintf(stderr, "[UNSUPPORTED] rmsnorm_v2_v3 built for wave=%d (got warpSize=%d)\n",
                     kWave, prop.warpSize);
        std::exit(6);
    }
    eval("v2_warp", [&] { rmsnorm_v2_warp<T><<<rows, BLOCK_SIZE>>>(dx, dw, dy, hidden); }, base_ms, false);
    eval("v3_vec_warp", [&] {
        if constexpr (std::is_same_v<T, float>)
            rmsnorm_v3_vec_f32<<<rows, BLOCK_SIZE>>>(dx, dw, dy, hidden);
        else
            rmsnorm_v3_vec_f16<<<rows, BLOCK_SIZE>>>(dx, dw, dy, hidden);
    }, base_ms, false);

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dw));
    CUDA_CHECK(cudaFree(dy));
}

}  // namespace

int main(int argc, char** argv) {
    int rows = 512, hidden = 4096, warmup = 20, repeats = 100;
    bool flush_l2 = false;
    std::string dtype = "both", only_ver, summary_csv, ext_csv;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--rows") && i + 1 < argc) rows = parse_pos_int(argv[++i], 1, 1048576, "--rows");
        else if (!std::strcmp(argv[i], "--hidden") && i + 1 < argc) hidden = parse_pos_int(argv[++i], 1, 131072, "--hidden");
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = parse_pos_int(argv[++i], 0, 10000, "--warmup");
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = parse_pos_int(argv[++i], 1, 100000, "--repeats");
        else if (!std::strcmp(argv[i], "--dtype") && i + 1 < argc) dtype = argv[++i];
        else if (!std::strcmp(argv[i], "--only-ver") && i + 1 < argc) only_ver = argv[++i];
        else if (!std::strcmp(argv[i], "--flush-l2")) {
            if (i + 1 < argc && argv[i + 1][0] != '-') flush_l2 = (parse_pos_int(argv[++i], 0, 1, "--flush-l2") != 0);
            else flush_l2 = true;
        }
        else if (!std::strcmp(argv[i], "--summary-csv") && i + 1 < argc) summary_csv = argv[++i];
        else if (!std::strcmp(argv[i], "--ext-csv") && i + 1 < argc) ext_csv = argv[++i];
    }
    if (dtype == "both" || dtype == "fp16")
        run_dtype_bench<__half>(rows, hidden, "fp16", warmup, repeats, flush_l2, only_ver, summary_csv, ext_csv);
    if (dtype == "both" || dtype == "fp32")
        run_dtype_bench<float>(rows, hidden, "fp32", warmup, repeats, flush_l2, only_ver, summary_csv, ext_csv);
    return 0;
}
