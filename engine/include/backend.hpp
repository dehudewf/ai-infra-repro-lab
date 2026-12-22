#pragma once

#include "kv_cache.hpp"
#include "status.hpp"
#include "tensor.hpp"

namespace engine {

// Unified compute backend contract for CPU Golden Ref, NVIDIA CUDA, and MetaX MXMACA.
class IBackend {
public:
    virtual ~IBackend() = default;
    virtual const char* name() const noexcept = 0;

    virtual Status add(const TensorView& a, const TensorView& b, TensorView& out) = 0;
    virtual Status rmsnorm(const TensorView& x, const TensorView& w, float eps, TensorView& out) = 0;
    virtual Status rope_inplace(TensorView& qk, int num_heads, int head_dim, int pos, float theta) = 0;
    // out[M,N] = a[M,K] @ b[K,N]^T when transpose_b=true (standard weight layout [out_dim, in_dim])
    virtual Status matvec(const TensorView& w, const TensorView& x, TensorView& out) = 0;
    virtual Status embedding(const TensorView& table, int token_id, TensorView& out) = 0;
    virtual Status swiglu(const TensorView& gate, const TensorView& up, TensorView& out) = 0;
    virtual Status attention_decode(const TensorView& q, const float* k_layer_base,
                                    const float* v_layer_base, int seq_len, int num_q_heads,
                                    int num_kv_heads, int head_dim, TensorView& out) = 0;
    virtual Status argmax(const TensorView& logits, int& out_token, bool use_gpu_argmax,
                          bool reuse_token_buf) = 0;
    virtual Status sync() = 0;
};

}  // namespace engine
