#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct ScopedNvtxRange {
#ifdef USE_NVTX
    explicit ScopedNvtxRange(const char* name) { nvtxRangePushA(name); }
    ~ScopedNvtxRange() { nvtxRangePop(); }
#else
    explicit ScopedNvtxRange(const char*) {}
#endif
};

inline bool should_run_ver(const std::string& only_csv, const std::string& ver) {
    if (only_csv.empty()) return true;
    std::stringstream ss(only_csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok == ver) return true;
    }
    return false;
}

#define CUDA_CHECK(expr)                                                              \
    do {                                                                              \
        cudaError_t _err = (expr);                                                    \
        if (_err != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%s)\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_err), #expr);                            \
            std::exit(EXIT_FAILURE);                                                  \
        }                                                                             \
    } while (0)

struct ErrMetrics {
    double max_abs = 0.0;
    double max_rel = 0.0;
    bool has_nonfinite = false;
};

inline ErrMetrics compute_err(const std::vector<float>& ref, const std::vector<float>& got,
                              size_t count = 0) {
    ErrMetrics m;
    const size_t n = (count == 0) ? ref.size() : std::min(count, ref.size());
    for (size_t i = 0; i < n; ++i) {
        double a = static_cast<double>(ref[i]);
        double b = static_cast<double>(got[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            m.has_nonfinite = true;
            return m;
        }
        double abs_e = std::fabs(a - b);
        double rel_e = abs_e / std::max(1e-6, std::fabs(a));
        if (abs_e > m.max_abs) m.max_abs = abs_e;
        if (rel_e > m.max_rel) m.max_rel = rel_e;
    }
    return m;
}

inline void assert_finite_metrics(const ErrMetrics& m, const std::string& tag) {
    if (m.has_nonfinite) {
        std::fprintf(stderr, "[NUMERICAL ERROR] Non-finite (NaN/Inf) detected in %s\n", tag.c_str());
        std::exit(4);
    }
}

inline int parse_pos_int(const char* s, int min_v, int max_v, const char* flag) {
    if (!s || !s[0]) {
        std::fprintf(stderr, "[ARG ERROR] empty value for %s\n", flag);
        std::exit(1);
    }
    errno = 0;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < min_v || v > max_v) {
        std::fprintf(stderr, "[ARG ERROR] %s=%s out of range [%d, %d]\n", flag, s, min_v, max_v);
        std::exit(1);
    }
    return static_cast<int>(v);
}

inline void require_warp32(const char* kernel_name) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.warpSize != 32) {
        std::fprintf(stderr, "[UNSUPPORTED] %s requires warpSize==32 (got %d)\n",
                     kernel_name, prop.warpSize);
        std::exit(6);
    }
}

inline std::string sanitize_csv_field(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 2);
    if (!raw.empty() && (raw[0] == '=' || raw[0] == '+' || raw[0] == '-' || raw[0] == '@')) {
        out.push_back('\'');
    }
    for (char ch : raw) {
        if (ch == ',' || ch == '"' || ch == '\n' || ch == '\r') out.push_back(';');
        else out.push_back(ch);
    }
    return out;
}

template <typename Fn>
inline float time_kernel_ms(Fn&& fn, int warmup, int repeats, cudaStream_t stream = 0) {
    if (repeats <= 0) {
        std::fprintf(stderr, "[ARG ERROR] repeats must be > 0\n");
        std::exit(1);
    }
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, stream));
    for (int i = 0; i < repeats; ++i) fn();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop, stream));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return total_ms / static_cast<float>(repeats);
}

// Cold-L2 timing: scrubs a buffer larger than GPU L2 (default 128 MB) BEFORE each repeat,
// and records per-repeat cudaEvents strictly around the kernel so memset time is excluded.
template <typename Fn>
inline float time_kernel_ms_ex(Fn&& fn, int warmup, int repeats, bool flush_l2 = false,
                               size_t flush_mb = 128, cudaStream_t stream = 0) {
    if (!flush_l2) return time_kernel_ms(std::forward<Fn>(fn), warmup, repeats, stream);
    if (repeats <= 0) {
        std::fprintf(stderr, "[ARG ERROR] repeats must be > 0\n");
        std::exit(1);
    }
    const size_t flush_bytes = flush_mb * 1024ULL * 1024ULL;
    uint8_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, flush_bytes));

    for (int i = 0; i < warmup; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_flush, i & 0xff, flush_bytes, stream));
        fn();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    float total_ms = 0.0f;
    for (int i = 0; i < repeats; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_flush, (i + 1) & 0xff, flush_bytes, stream));
        CUDA_CHECK(cudaEventRecord(start, stream));
        fn();
        CUDA_CHECK(cudaEventRecord(stop, stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float iter_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&iter_ms, start, stop));
        total_ms += iter_ms;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_flush));
    return total_ms / static_cast<float>(repeats);
}

inline std::string current_date_iso() {
    std::time_t t = std::time(nullptr);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", std::gmtime(&t));
    return std::string(buf);
}

inline std::string query_gpu_name() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        return sanitize_csv_field(prop.name);
    }
    return "unknown";
}

inline std::string query_cuda_version() {
    int v = 0;
    if (cudaRuntimeGetVersion(&v) == cudaSuccess) {
        return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
    }
    return "unknown";
}

inline void append_csv_row(const std::string& path, const std::string& header,
                           const std::string& row) {
    bool exists = false;
    {
        std::ifstream f(path);
        exists = f.good() && f.peek() != std::ifstream::traits_type::eof();
    }
    std::ofstream out(path, std::ios::app);
    if (!out) {
        std::fprintf(stderr, "[WARN] cannot open CSV path: %s\n", path.c_str());
        return;
    }
    if (!exists) out << header << "\n";
    out << row << "\n";
}

inline void log_benchmark_row(const std::string& summary_csv, const std::string& ext_csv,
                              const std::string& day, const std::string& kernel,
                              const std::string& dtype, const std::string& shape,
                              const std::string& baseline_str, const std::string& current_str,
                              const std::string& notes, double ms, double gbps, double tflops,
                              double max_abs, double max_rel, double speedup) {
    const std::string date = current_date_iso();
    const std::string gpu = query_gpu_name();
    const std::string cuda_ver = query_cuda_version();
    const char* env_drv = std::getenv("GPU_DRIVER_VERSION");
    const std::string driver = sanitize_csv_field((env_drv && env_drv[0]) ? env_drv : "see_env_json");
    const std::string safe_notes = sanitize_csv_field(notes);

    if (!summary_csv.empty()) {
        const std::string hdr =
            "date,day,kernel,gpu,cuda,driver,dtype,input_shape,baseline,current,timing_method,notes";
        char buf[1024];
        std::snprintf(buf, sizeof(buf), "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,cudaEvent,%s",
                      date.c_str(), day.c_str(), kernel.c_str(), gpu.c_str(), cuda_ver.c_str(),
                      driver.c_str(), dtype.c_str(), shape.c_str(), baseline_str.c_str(),
                      current_str.c_str(), safe_notes.c_str());
        append_csv_row(summary_csv, hdr, buf);
    }
    if (!ext_csv.empty()) {
        const std::string hdr =
            "date,gpu,cuda,kernel,dtype,input_shape,ms,gbps,tflops,max_abs_err,max_rel_err,speedup,notes";
        char buf[1024];
        std::snprintf(buf, sizeof(buf), "%s,%s,%s,%s,%s,%s,%.6f,%.2f,%.4f,%.3e,%.3e,%.3f,%s",
                      date.c_str(), gpu.c_str(), cuda_ver.c_str(), kernel.c_str(), dtype.c_str(),
                      shape.c_str(), ms, gbps, tflops, max_abs, max_rel, speedup, safe_notes.c_str());
        append_csv_row(ext_csv, hdr, buf);
    }
}
