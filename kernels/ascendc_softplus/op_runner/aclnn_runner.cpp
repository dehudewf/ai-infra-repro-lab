// Clean-room AclNN two-stage host benchmark runner for SoftplusCustom (Ascend 310B / 910B2C).
// Supports multi-shape sweep (1024..16M + odd tail 100003), FP16/FP32, aclrtEvent timing,
// effective bandwidth, max_abs/max_rel verification, and extreme-value overflow checks.
// Build requires Huawei CANN toolkit (-DASCENDC_RUNNER_BUILD).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef ASCENDC_RUNNER_BUILD
#include "acl/acl.h"
#include "aclnn_softplus_custom.h"
#endif

static inline double ref_softplus(double x) {
    return (x > 25.0) ? x : std::log1p(std::exp(x));
}

static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u | (mant ? 0x0200u : 0u));
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03ffu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

int main(int argc, char** argv) {
    std::string dtype = "fp32";
    int warmup = 20, repeats = 100;
    std::string label = "safe_b2";
    bool test_extreme = false;
    bool large_only = false;
    bool flush_l2 = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dtype") && i + 1 < argc) dtype = argv[++i];
        else if (!std::strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) repeats = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--label") && i + 1 < argc) label = argv[++i];
        else if (!std::strcmp(argv[i], "--test-extreme")) test_extreme = true;
        else if (!std::strcmp(argv[i], "--large-only")) large_only = true;
        else if (!std::strcmp(argv[i], "--flush-l2")) flush_l2 = true;
    }

#ifdef ASCENDC_RUNNER_BUILD
    const bool is_f16 = (dtype == "fp16");
    const size_t elem_bytes = is_f16 ? 2 : 4;
    const aclDataType acl_dt = is_f16 ? ACL_FLOAT16 : ACL_FLOAT;
    const std::vector<int64_t> shapes = large_only
        ? std::vector<int64_t>{67108864, 134217728}
        : std::vector<int64_t>{1024, 16384, 100003, 1048576, 4194304, 16777216};

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    aclrtEvent ev_start = nullptr, ev_stop = nullptr;
    aclrtCreateEvent(&ev_start);
    aclrtCreateEvent(&ev_stop);

    const size_t flush_bytes = 256ULL * 1024ULL * 1024ULL;
    void* d_flush = nullptr;
    if (flush_l2) aclrtMalloc(&d_flush, flush_bytes, ACL_MEM_MALLOC_HUGE_FIRST);

    std::printf("hardware,op,dtype,n,ms,gbps,max_abs_err,max_rel_err,nonfinite,notes\n");
    for (int64_t n : shapes) {
        std::vector<int64_t> dims = {n};
        std::vector<float> h_xf(n);
        for (int64_t i = 0; i < n; ++i) {
            if (test_extreme && i < 12) {
                static const float ext_vals[12] = {-100,-20,-5,-1,0,1,5,10,15,20,50,100};
                h_xf[i] = ext_vals[i];
            } else {
                h_xf[i] = -10.0f + 0.02f * static_cast<float>(i % 1000);
            }
        }
        std::vector<uint8_t> h_x_raw(static_cast<size_t>(n) * elem_bytes);
        std::vector<uint8_t> h_y_raw(static_cast<size_t>(n) * elem_bytes, 0);
        if (is_f16) {
            auto* dst = reinterpret_cast<uint16_t*>(h_x_raw.data());
            for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_f16_bits(h_xf[i]);
        } else {
            std::memcpy(h_x_raw.data(), h_xf.data(), static_cast<size_t>(n) * 4);
        }

        void *d_x = nullptr, *d_y = nullptr;
        aclrtMalloc(&d_x, h_x_raw.size(), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMalloc(&d_y, h_y_raw.size(), ACL_MEM_MALLOC_HUGE_FIRST);
        aclrtMemcpy(d_x, h_x_raw.size(), h_x_raw.data(), h_x_raw.size(), ACL_MEMCPY_HOST_TO_DEVICE);

        aclTensor* t_x = aclCreateTensor(dims.data(), 1, acl_dt, nullptr, 0, ACL_FORMAT_ND, dims.data(), 1, d_x);
        aclTensor* t_y = aclCreateTensor(dims.data(), 1, acl_dt, nullptr, 0, ACL_FORMAT_ND, dims.data(), 1, d_y);

        uint64_t ws_size = 0;
        aclOpExecutor* exec = nullptr;
        aclnnStatus st = aclnnSoftplusCustomGetWorkspaceSize(t_x, t_y, &ws_size, &exec);
        if (st != 0) {
            std::fprintf(stderr, "[ERR] GetWorkspaceSize n=%lld st=%d\n", static_cast<long long>(n), st);
            aclDestroyTensor(t_x); aclDestroyTensor(t_y);
            aclrtFree(d_x); aclrtFree(d_y);
            continue;
        }
        void* ws = nullptr;
        if (ws_size > 0) aclrtMalloc(&ws, ws_size, ACL_MEM_MALLOC_HUGE_FIRST);

        for (int w = 0; w < warmup; ++w) {
            exec = nullptr;
            aclnnSoftplusCustomGetWorkspaceSize(t_x, t_y, &ws_size, &exec);
            aclnnSoftplusCustom(ws, ws_size, exec, stream);
        }
        aclrtSynchronizeStream(stream);

        float total_ms = 0.0f;
        for (int r = 0; r < repeats; ++r) {
            if (flush_l2 && d_flush) {
                aclrtMemsetAsync(d_flush, flush_bytes, (r + 1) & 0xff, flush_bytes, stream);
            }
            exec = nullptr;
            aclnnSoftplusCustomGetWorkspaceSize(t_x, t_y, &ws_size, &exec);
            aclrtRecordEvent(ev_start, stream);
            aclnnSoftplusCustom(ws, ws_size, exec, stream);
            aclrtRecordEvent(ev_stop, stream);
            aclrtSynchronizeEvent(ev_stop);
            float iter_ms = 0.0f;
            aclrtEventElapsedTime(&iter_ms, ev_start, ev_stop);
            total_ms += iter_ms;
        }
        const double avg_ms = total_ms / std::max(1, repeats);
        const double gbps = (static_cast<double>(n) * elem_bytes * 2.0 / 1e9) / (avg_ms / 1e3);

        aclrtMemcpy(h_y_raw.data(), std::min<size_t>(h_y_raw.size(), 4096 * elem_bytes),
                    d_y, std::min<size_t>(h_y_raw.size(), 4096 * elem_bytes), ACL_MEMCPY_DEVICE_TO_HOST);
        double max_abs = 0.0, max_rel = 0.0;
        int nonfinite = 0;
        const int64_t check_n = std::min<int64_t>(n, 4096);
        for (int64_t i = 0; i < check_n; ++i) {
            double got = 0.0;
            if (is_f16) {
                uint16_t h = 0;
                std::memcpy(&h, h_y_raw.data() + i * 2, 2);
                got = static_cast<double>(f16_bits_to_f32(h));
            } else {
                float f;
                std::memcpy(&f, h_y_raw.data() + i * 4, 4);
                got = static_cast<double>(f);
            }
            if (!std::isfinite(got)) { nonfinite = 1; continue; }
            double ref = ref_softplus(static_cast<double>(h_xf[i]));
            double ae = std::fabs(got - ref);
            double re = ae / std::max(1e-6, std::fabs(ref));
            if (ae > max_abs) max_abs = ae;
            if (re > max_rel) max_rel = re;
        }
        std::printf("Ascend_910B2C,softplus_custom_%s,%s,%lld,%.6f,%.2f,%.3e,%.3e,%d,%s\n",
                    label.c_str(), dtype.c_str(), static_cast<long long>(n), avg_ms, gbps,
                    max_abs, max_rel, nonfinite, flush_l2 ? "aclnn_event_cold_l2_256mb" : "aclnn_event");

        if (ws) aclrtFree(ws);
        aclDestroyTensor(t_x); aclDestroyTensor(t_y);
        aclrtFree(d_x); aclrtFree(d_y);
    }

    if (d_flush) aclrtFree(d_flush);
    aclrtDestroyEvent(ev_start);
    aclrtDestroyEvent(ev_stop);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
#else
    (void)dtype; (void)warmup; (void)repeats; (void)label; (void)test_extreme; (void)large_only; (void)flush_l2;
    std::printf("[AclNN SoftplusCustom] Built without CANN SDK (-DASCENDC_RUNNER_BUILD); Pending Hardware.\n");
    (void)ref_softplus(0.0);
#endif
    return 0;
}