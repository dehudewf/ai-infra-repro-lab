#if defined(ENGINE_USE_CUDA) || defined(ENGINE_USE_MACA)
#include "backend_compat.hpp"
#include "transformer_engine.hpp"
#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace engine {
namespace {

struct EngineNvtxScope {
#ifdef USE_NVTX
    explicit EngineNvtxScope(const char* name) { nvtxRangePushA(name); }
    ~EngineNvtxScope() { nvtxRangePop(); }
#else
    explicit EngineNvtxScope(const char*) {}
#endif
};

__global__ void k_add(const float* a, const float* b, float* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_rmsnorm(const float* x, const float* w, float* out, int n, float eps) {
    __shared__ float s[256];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i];
        sq += v * v;
    }
    s[threadIdx.x] = sq;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st];
        __syncthreads();
    }
    float inv = rsqrtf(s[0] / static_cast<float>(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

__global__ void k_rope(float* qk, int num_heads, int head_dim, int pos, float theta) {
    int h = blockIdx.x;
    int half = head_dim >> 1;
    if (h >= num_heads) return;
    float* head = qk + static_cast<size_t>(h) * head_dim;
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        float freq = powf(theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
        float ang = static_cast<float>(pos) * freq;
        float c = cosf(ang), s = sinf(ang);
        float x1 = head[d], x2 = head[d + half];
        head[d] = x1 * c - x2 * s;
        head[d + half] = x2 * c + x1 * s;
    }
}

__global__ void k_matvec(const float* w, const float* x, float* out, int rows, int cols) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float s[128];
    const float* wr = w + static_cast<size_t>(r) * cols;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) acc += wr[c] * x[c];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[r] = s[0];
}

__global__ void k_embedding(const float* table, int token_id, float* out, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) out[i] = table[static_cast<size_t>(token_id) * hidden + i];
}

__global__ void k_swiglu(const float* gate, const float* up, float* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_attention_decode(const float* q, const float* k_base, const float* v_base,
                                   int seq_len, int num_q_heads, int num_kv_heads,
                                   int head_dim, float* out) {
    int h = blockIdx.x;
    if (h >= num_q_heads) return;
    int group = num_q_heads / num_kv_heads;
    int kvh = h / group;
    int kv_dim = num_kv_heads * head_dim;
    float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q + static_cast<size_t>(h) * head_dim;
    float* oh = out + static_cast<size_t>(h) * head_dim;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) oh[d] = 0.0f;
    __syncthreads();

    __shared__ float m_shared;
    __shared__ float l_shared;
    if (threadIdx.x == 0) { m_shared = -3.402823466e+38f; l_shared = 0.0f; }
    __syncthreads();

    __shared__ float s_dot[128];
    for (int t = 0; t < seq_len; ++t) {
        const float* kt = k_base + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * head_dim;
        float partial = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) partial += qh[d] * kt[d];
        s_dot[threadIdx.x] = partial;
        __syncthreads();
        for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
            if (threadIdx.x < st) s_dot[threadIdx.x] += s_dot[threadIdx.x + st];
            __syncthreads();
        }
        float score = s_dot[0] * scale;
        float m_old = m_shared;
        float m_new = fmaxf(m_old, score);
        float alpha = expf(m_old - m_new);
        float p = expf(score - m_new);
        const float* vt = v_base + static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            oh[d] = oh[d] * alpha + p * vt[d];
        }
        if (threadIdx.x == 0) {
            l_shared = l_shared * alpha + p;
            m_shared = m_new;
        }
        __syncthreads();
    }
    float inv_l = 1.0f / l_shared;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) oh[d] *= inv_l;
}

__global__ void k_argmax(const float* logits, int* out_idx, int n) {
    __shared__ float sv[256];
    __shared__ int si[256];
    __shared__ int has_nan;
    if (threadIdx.x == 0) has_nan = 0;
    __syncthreads();

    float bv = -3.402823466e+38f;
    int bi = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = logits[i];
        if (!isfinite(v)) {
            atomicExch(&has_nan, 1);
            continue;
        }
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            float rv = sv[threadIdx.x + st];
            int ri = si[threadIdx.x + st];
            if (rv > sv[threadIdx.x] || (rv == sv[threadIdx.x] && ri < si[threadIdx.x])) {
                sv[threadIdx.x] = rv;
                si[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_idx = has_nan ? -1 : si[0];
}

__global__ void k_bump_logits(float* logits, const int* tok_buf, int n, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] += static_cast<float>((tok_buf[0] + step) & 3) * 1e-6f;
}

template <typename T>
struct CudaPtr {
    T* ptr = nullptr;
    Status alloc(size_t count) {
        reset();
        ENGINE_GPU_RETURN_IF_ERR(cudaMalloc(&ptr, count * sizeof(T)));
        return Status::Ok();
    }
    void reset() noexcept {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
    }
    ~CudaPtr() { reset(); }
};

struct CudaEvent {
    cudaEvent_t ev = nullptr;
    Status create() {
        reset();
        ENGINE_GPU_RETURN_IF_ERR(cudaEventCreate(&ev));
        return Status::Ok();
    }
    void reset() noexcept {
        if (ev) {
            cudaEventDestroy(ev);
            ev = nullptr;
        }
    }
    ~CudaEvent() { reset(); }
};

struct DevBuf {
    float* ptr = nullptr;
    size_t cap = 0;
    Status ensure(size_t floats) {
        if (floats == 0) return Status::Error(ErrorCode::INVALID_ARGUMENT, "zero-sized device buffer");
        if (floats <= cap && ptr != nullptr) return Status::Ok();
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
        float* next = nullptr;
        ENGINE_GPU_RETURN_IF_ERR(cudaMalloc(&next, floats * sizeof(float)));
        ptr = next;
        cap = floats;
        return Status::Ok();
    }
    ~DevBuf() { if (ptr) cudaFree(ptr); }
};

}  // namespace

class GpuBackend final : public IBackend {
public:
    const char* name() const noexcept override {
#if defined(ENGINE_USE_MACA)
        return "gpu_metax_maca";
#else
        return "gpu_nvidia_cuda";
#endif
    }

    Status add(const TensorView& a, const TensorView& b, TensorView& out) override {
        size_t n = a.numel();
        if (n == 0 || b.numel() != n || out.numel() != n) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "gpu add shape mismatch");
        }
        ENGINE_TRY(b0_.ensure(n)); ENGINE_TRY(b1_.ensure(n)); ENGINE_TRY(b2_.ensure(n));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b0_.ptr, a.f32(), n * sizeof(float), cudaMemcpyHostToDevice));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b1_.ptr, b.f32(), n * sizeof(float), cudaMemcpyHostToDevice));
        k_add<<<static_cast<unsigned>((n + 255) / 256), 256>>>(b0_.ptr, b1_.ptr, b2_.ptr, n);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(out.f32(), b2_.ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        return Status::Ok();
    }

    Status rmsnorm(const TensorView& x, const TensorView& w, float eps, TensorView& out) override {
        size_t n = x.numel();
        if (n == 0 || w.numel() != n || out.numel() != n) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "gpu rmsnorm shape mismatch");
        }
        ENGINE_TRY(b0_.ensure(n)); ENGINE_TRY(b1_.ensure(n)); ENGINE_TRY(b2_.ensure(n));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b0_.ptr, x.f32(), n * sizeof(float), cudaMemcpyHostToDevice));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b1_.ptr, w.f32(), n * sizeof(float), cudaMemcpyHostToDevice));
        k_rmsnorm<<<1, 256>>>(b0_.ptr, b1_.ptr, b2_.ptr, static_cast<int>(n), eps);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(out.f32(), b2_.ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        return Status::Ok();
    }

    Status rope_inplace(TensorView& qk, int num_heads, int head_dim, int pos, float theta) override {
        if (num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0 || pos < 0 ||
            qk.numel() != static_cast<size_t>(num_heads) * head_dim) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "gpu rope_inplace invalid args");
        }
        size_t n = qk.numel();
        ENGINE_TRY(b0_.ensure(n));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b0_.ptr, qk.f32(), n * sizeof(float), cudaMemcpyHostToDevice));
        k_rope<<<num_heads, 64>>>(b0_.ptr, num_heads, head_dim, pos, theta);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(qk.f32(), b0_.ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        return Status::Ok();
    }

    Status matvec(const TensorView& w, const TensorView& x, TensorView& out) override {
        if (w.ndim != 2 || w.shape[0] <= 0 || w.shape[1] <= 0 ||
            x.numel() != static_cast<size_t>(w.shape[1]) ||
            out.numel() != static_cast<size_t>(w.shape[0])) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "gpu matvec shape mismatch");
        }
        int rows = static_cast<int>(w.shape[0]), cols = static_cast<int>(w.shape[1]);
        size_t wn = static_cast<size_t>(rows) * cols;
        ENGINE_TRY(b0_.ensure(wn)); ENGINE_TRY(b1_.ensure(cols)); ENGINE_TRY(b2_.ensure(rows));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b0_.ptr, w.f32(), wn * sizeof(float), cudaMemcpyHostToDevice));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b1_.ptr, x.f32(), cols * sizeof(float), cudaMemcpyHostToDevice));
        k_matvec<<<rows, 128>>>(b0_.ptr, b1_.ptr, b2_.ptr, rows, cols);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(out.f32(), b2_.ptr, rows * sizeof(float), cudaMemcpyDeviceToHost));
        return Status::Ok();
    }

    Status embedding(const TensorView& table, int token_id, TensorView& out) override {
        if (table.ndim != 2 || token_id < 0 || token_id >= table.shape[0] ||
            table.shape[1] <= 0 || out.numel() != static_cast<size_t>(table.shape[1])) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "gpu embedding out of range");
        }
        size_t tn = table.numel();
        int hidden = static_cast<int>(table.shape[1]);
        ENGINE_TRY(b0_.ensure(tn)); ENGINE_TRY(b2_.ensure(hidden));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b0_.ptr, table.f32(), tn * sizeof(float), cudaMemcpyHostToDevice));
        k_embedding<<<(hidden + 255) / 256, 256>>>(b0_.ptr, token_id, b2_.ptr, hidden);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(out.f32(), b2_.ptr, hidden * sizeof(float), cudaMemcpyDeviceToHost));
        return Status::Ok();
    }

    Status swiglu(const TensorView& gate, const TensorView& up, TensorView& out) override {
        size_t n = gate.numel();
        if (n == 0 || up.numel() != n || out.numel() != n) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "gpu swiglu shape mismatch");
        }
        ENGINE_TRY(b0_.ensure(n)); ENGINE_TRY(b1_.ensure(n)); ENGINE_TRY(b2_.ensure(n));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b0_.ptr, gate.f32(), n * sizeof(float), cudaMemcpyHostToDevice));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b1_.ptr, up.f32(), n * sizeof(float), cudaMemcpyHostToDevice));
        k_swiglu<<<static_cast<unsigned>((n + 255) / 256), 256>>>(b0_.ptr, b1_.ptr, b2_.ptr, n);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(out.f32(), b2_.ptr, n * sizeof(float), cudaMemcpyDeviceToHost));
        return Status::Ok();
    }

    Status attention_decode(const TensorView& q, const float* k_base, const float* v_base,
                            int seq_len, int num_q_heads, int num_kv_heads, int head_dim,
                            TensorView& out) override {
        if (!k_base || !v_base || seq_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
            (num_q_heads % num_kv_heads) != 0 || head_dim <= 0 ||
            q.numel() != static_cast<size_t>(num_q_heads) * head_dim ||
            out.numel() != q.numel()) {
            return Status::Error(ErrorCode::INVALID_ARGUMENT, "gpu attention_decode invalid dims");
        }
        size_t qn = q.numel();
        size_t kvn = static_cast<size_t>(seq_len) * num_kv_heads * head_dim;
        ENGINE_TRY(b0_.ensure(qn)); ENGINE_TRY(b1_.ensure(kvn));
        ENGINE_TRY(b3_.ensure(kvn)); ENGINE_TRY(b2_.ensure(qn));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b0_.ptr, q.f32(), qn * sizeof(float), cudaMemcpyHostToDevice));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b1_.ptr, k_base, kvn * sizeof(float), cudaMemcpyHostToDevice));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b3_.ptr, v_base, kvn * sizeof(float), cudaMemcpyHostToDevice));
        k_attention_decode<<<num_q_heads, 128>>>(b0_.ptr, b1_.ptr, b3_.ptr, seq_len,
                                                 num_q_heads, num_kv_heads, head_dim, b2_.ptr);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(out.f32(), b2_.ptr, qn * sizeof(float), cudaMemcpyDeviceToHost));
        return Status::Ok();
    }

    Status argmax(const TensorView& logits, int& out_token, bool use_gpu_argmax,
                  bool reuse_token_buf) override {
        size_t n = logits.numel();
        if (n == 0) return Status::Error(ErrorCode::INVALID_ARGUMENT, "gpu argmax empty logits");
        if (!use_gpu_argmax) {
            const float* p = logits.f32();
            int best = 0; float bv = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < n; ++i) {
                if (!std::isfinite(p[i])) return Status::Error(ErrorCode::NUMERICAL_NAN, "NaN/Inf in logits");
                if (p[i] > bv) { bv = p[i]; best = static_cast<int>(i); }
            }
            out_token = best;
            return Status::Ok();
        }
        ENGINE_TRY(b0_.ensure(n));
        if (!d_idx_.ptr) ENGINE_TRY(d_idx_.alloc(1));
        CudaPtr<int> tmp_idx;
        int* target_idx = d_idx_.ptr;
        if (!reuse_token_buf) {
            ENGINE_TRY(tmp_idx.alloc(1));
            target_idx = tmp_idx.ptr;
        }
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(b0_.ptr, logits.f32(), n * sizeof(float), cudaMemcpyHostToDevice));
        k_argmax<<<1, 256>>>(b0_.ptr, target_idx, static_cast<int>(n));
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(&out_token, target_idx, sizeof(int), cudaMemcpyDeviceToHost));
        if (out_token < 0) return Status::Error(ErrorCode::NUMERICAL_NAN, "NaN/Inf in GPU logits");
        return Status::Ok();
    }

    Status sync() override {
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaDeviceSynchronize());
        return Status::Ok();
    }

private:
    DevBuf b0_, b1_, b2_, b3_;
    CudaPtr<int> d_idx_;
};

std::unique_ptr<IBackend> make_gpu_backend() { return std::make_unique<GpuBackend>(); }

Status run_gpu_argmax_ablation(int vocab_size, int steps, int warmup, ArgmaxAblationStats& stats) {
    if (vocab_size <= 0 || steps <= 0 || warmup < 0) {
        return Status::Error(ErrorCode::INVALID_ARGUMENT, "invalid ablation args");
    }
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> h_init(vocab_size), h_tmp(vocab_size);
    for (int i = 0; i < vocab_size; ++i) h_init[i] = dist(rng);
    h_init[12345 % vocab_size] = 12.5f;

    CudaPtr<float> d_logits;
    CudaPtr<int> d_tok, d_out;
    ENGINE_TRY(d_logits.alloc(static_cast<size_t>(vocab_size)));
    ENGINE_TRY(d_tok.alloc(1));
    ENGINE_TRY(d_out.alloc(1));
    CudaEvent st, ed;
    ENGINE_TRY(st.create());
    ENGINE_TRY(ed.create());
    const int blk = (vocab_size + 255) / 256;

    auto cpu_am = [](const float* p, int n, int& idx) {
        int bi = 0; float bv = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(p[i])) return false;
            if (p[i] > bv) { bv = p[i]; bi = i; }
        }
        idx = bi;
        return true;
    };

    int tok = 1;
    ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(d_logits.ptr, h_init.data(), vocab_size * sizeof(float), cudaMemcpyHostToDevice));
    for (int w = 0; w < warmup; ++w) {
        CudaPtr<int> dt;
        ENGINE_TRY(dt.alloc(1));
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(dt.ptr, &tok, sizeof(int), cudaMemcpyHostToDevice));
        k_bump_logits<<<blk, 256>>>(d_logits.ptr, dt.ptr, vocab_size, w);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(h_tmp.data(), d_logits.ptr, vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
        if (!cpu_am(h_tmp.data(), vocab_size, tok)) return Status::Error(ErrorCode::NUMERICAL_NAN, "NaN in naive warmup");
    }
    ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(d_logits.ptr, h_init.data(), vocab_size * sizeof(float), cudaMemcpyHostToDevice));
    ENGINE_GPU_RETURN_IF_ERR(cudaEventRecord(st.ev));
    {
        EngineNvtxScope nv("argmax_naive_malloc_128kb_d2h");
        for (int s = 0; s < steps; ++s) {
            CudaPtr<int> dt;
            ENGINE_TRY(dt.alloc(1));
            ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(dt.ptr, &tok, sizeof(int), cudaMemcpyHostToDevice));
            k_bump_logits<<<blk, 256>>>(d_logits.ptr, dt.ptr, vocab_size, s);
            ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
            ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(h_tmp.data(), d_logits.ptr, vocab_size * sizeof(float), cudaMemcpyDeviceToHost));
            if (!cpu_am(h_tmp.data(), vocab_size, tok)) return Status::Error(ErrorCode::NUMERICAL_NAN, "NaN in naive bench");
        }
    }
    ENGINE_GPU_RETURN_IF_ERR(cudaEventRecord(ed.ev));
    ENGINE_GPU_RETURN_IF_ERR(cudaEventSynchronize(ed.ev));
    float naive_ms = 0.0f;
    ENGINE_GPU_RETURN_IF_ERR(cudaEventElapsedTime(&naive_ms, st.ev, ed.ev));
    stats.token_naive = tok;
    stats.naive_ms_per_step = naive_ms / steps;

    tok = 1;
    ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(d_logits.ptr, h_init.data(), vocab_size * sizeof(float), cudaMemcpyHostToDevice));
    for (int w = 0; w < warmup; ++w) {
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(d_tok.ptr, &tok, sizeof(int), cudaMemcpyHostToDevice));
        k_bump_logits<<<blk, 256>>>(d_logits.ptr, d_tok.ptr, vocab_size, w);
        k_argmax<<<1, 256>>>(d_logits.ptr, d_out.ptr, vocab_size);
        ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(&tok, d_out.ptr, sizeof(int), cudaMemcpyDeviceToHost));
        if (tok < 0) return Status::Error(ErrorCode::NUMERICAL_NAN, "NaN in GPU argmax warmup");
    }
    ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(d_logits.ptr, h_init.data(), vocab_size * sizeof(float), cudaMemcpyHostToDevice));
    ENGINE_GPU_RETURN_IF_ERR(cudaEventRecord(st.ev));
    {
        EngineNvtxScope nv("argmax_opt_reuse_4b_d2h");
        for (int s = 0; s < steps; ++s) {
            ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(d_tok.ptr, &tok, sizeof(int), cudaMemcpyHostToDevice));
            k_bump_logits<<<blk, 256>>>(d_logits.ptr, d_tok.ptr, vocab_size, s);
            k_argmax<<<1, 256>>>(d_logits.ptr, d_out.ptr, vocab_size);
            ENGINE_GPU_RETURN_IF_ERR(cudaGetLastError());
            ENGINE_GPU_RETURN_IF_ERR(cudaMemcpy(&tok, d_out.ptr, sizeof(int), cudaMemcpyDeviceToHost));
            if (tok < 0) return Status::Error(ErrorCode::NUMERICAL_NAN, "NaN in GPU argmax bench");
        }
    }
    ENGINE_GPU_RETURN_IF_ERR(cudaEventRecord(ed.ev));
    ENGINE_GPU_RETURN_IF_ERR(cudaEventSynchronize(ed.ev));
    float opt_ms = 0.0f;
    ENGINE_GPU_RETURN_IF_ERR(cudaEventElapsedTime(&opt_ms, st.ev, ed.ev));
    stats.token_opt = tok;
    stats.opt_ms_per_step = opt_ms / steps;
    stats.speedup = stats.naive_ms_per_step / stats.opt_ms_per_step;

    // Tier-3 ablation: pinned host memory + cudaMemcpyAsync on a dedicated stream
    // (isolates pageable staging overhead; kept additive so ArgmaxAblationStats stays ABI-stable).
    int* h_pin_in = nullptr;
    int* h_pin_out = nullptr;
    cudaStream_t a_stream = nullptr;
    if (cudaHostAlloc(&h_pin_in, sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
        cudaHostAlloc(&h_pin_out, sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
        cudaStreamCreate(&a_stream) == cudaSuccess) {
        int tok_pin = 1;
        *h_pin_in = tok_pin;
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpyAsync(d_logits.ptr, h_init.data(),
                                                 vocab_size * sizeof(float),
                                                 cudaMemcpyHostToDevice, a_stream));
        ENGINE_GPU_RETURN_IF_ERR(cudaStreamSynchronize(a_stream));
        for (int w = 0; w < warmup; ++w) {
            *h_pin_in = tok_pin;
            ENGINE_GPU_RETURN_IF_ERR(cudaMemcpyAsync(d_tok.ptr, h_pin_in, sizeof(int), cudaMemcpyHostToDevice, a_stream));
            k_bump_logits<<<blk, 256, 0, a_stream>>>(d_logits.ptr, d_tok.ptr, vocab_size, w);
            k_argmax<<<1, 256, 0, a_stream>>>(d_logits.ptr, d_out.ptr, vocab_size);
            ENGINE_GPU_RETURN_IF_ERR(cudaMemcpyAsync(h_pin_out, d_out.ptr, sizeof(int), cudaMemcpyDeviceToHost, a_stream));
            ENGINE_GPU_RETURN_IF_ERR(cudaStreamSynchronize(a_stream));
            tok_pin = *h_pin_out;
        }
        tok_pin = 1;
        ENGINE_GPU_RETURN_IF_ERR(cudaMemcpyAsync(d_logits.ptr, h_init.data(),
                                                 vocab_size * sizeof(float),
                                                 cudaMemcpyHostToDevice, a_stream));
        ENGINE_GPU_RETURN_IF_ERR(cudaEventRecord(st.ev, a_stream));
        {
            EngineNvtxScope nv("argmax_opt_pinned_async");
            for (int s = 0; s < steps; ++s) {
                *h_pin_in = tok_pin;
                ENGINE_GPU_RETURN_IF_ERR(cudaMemcpyAsync(d_tok.ptr, h_pin_in, sizeof(int), cudaMemcpyHostToDevice, a_stream));
                k_bump_logits<<<blk, 256, 0, a_stream>>>(d_logits.ptr, d_tok.ptr, vocab_size, s);
                k_argmax<<<1, 256, 0, a_stream>>>(d_logits.ptr, d_out.ptr, vocab_size);
                ENGINE_GPU_RETURN_IF_ERR(cudaMemcpyAsync(h_pin_out, d_out.ptr, sizeof(int), cudaMemcpyDeviceToHost, a_stream));
                ENGINE_GPU_RETURN_IF_ERR(cudaStreamSynchronize(a_stream));
                tok_pin = *h_pin_out;
            }
        }
        ENGINE_GPU_RETURN_IF_ERR(cudaEventRecord(ed.ev, a_stream));
        ENGINE_GPU_RETURN_IF_ERR(cudaEventSynchronize(ed.ev));
        float pin_ms = 0.0f;
        ENGINE_GPU_RETURN_IF_ERR(cudaEventElapsedTime(&pin_ms, st.ev, ed.ev));
        const double pin_step = pin_ms / steps;
        std::printf("[ABLATION opt_pinned_async] vocab=%d steps=%d %.4f ms/step (vs naive %.2fx, vs pageable_opt %.2fx, tok_match=%s)\n",
                    vocab_size, steps, pin_step, stats.naive_ms_per_step / pin_step,
                    stats.opt_ms_per_step / pin_step, (tok_pin == stats.token_naive) ? "YES" : "NO");
    }
    if (a_stream) cudaStreamDestroy(a_stream);
    if (h_pin_in) cudaFreeHost(h_pin_in);
    if (h_pin_out) cudaFreeHost(h_pin_out);

    if (stats.token_naive != stats.token_opt) {
        return Status::Error(ErrorCode::VERIFY_MISMATCH, "GPU argmax ablation token mismatch");
    }
    return Status::Ok();
}

}  // namespace engine
#endif
