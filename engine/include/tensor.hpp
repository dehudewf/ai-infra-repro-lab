#pragma once

#include <cstddef>
#include <cstdint>

namespace engine {

enum class DType : uint8_t { FP32 = 0, FP16 = 1, BF16 = 2, INT32 = 3 };
enum class Device : uint8_t { CPU = 0, GPU = 1 };

inline bool is_aligned_bytes(const void* ptr, size_t alignment) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) == 0;
}

struct TensorView {
    void* data = nullptr;
    int64_t shape[4] = {0, 0, 0, 0};
    int ndim = 0;
    DType dtype = DType::FP32;
    Device device = Device::CPU;

    size_t numel() const noexcept {
        if (ndim <= 0) return 0;
        size_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= static_cast<size_t>(shape[i]);
        return n;
    }

    float* f32() noexcept { return static_cast<float*>(data); }
    const float* f32() const noexcept { return static_cast<const float*>(data); }

    static TensorView make_1d(float* p, int64_t n, Device dev = Device::CPU) {
        return TensorView{p, {n, 0, 0, 0}, 1, DType::FP32, dev};
    }
    static TensorView make_2d(float* p, int64_t r, int64_t c, Device dev = Device::CPU) {
        return TensorView{p, {r, c, 0, 0}, 2, DType::FP32, dev};
    }
    static TensorView make_3d(float* p, int64_t d0, int64_t d1, int64_t d2, Device dev = Device::CPU) {
        return TensorView{p, {d0, d1, d2, 0}, 3, DType::FP32, dev};
    }
};

}  // namespace engine
