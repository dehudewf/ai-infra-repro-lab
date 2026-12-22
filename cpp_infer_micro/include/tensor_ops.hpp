#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace micro {

// CPU reference primitives modeling the LLaMA2 bring-up operator set:
// Add, RMSNorm, MatMul, Embedding, RoPE, Argmax.
void cpu_add(const float* a, const float* b, float* out, size_t n);
void cpu_rmsnorm(const float* x, const float* w, float* out, int hidden, float eps = 1e-6f);
void cpu_matvec(const float* w, const float* x, float* out, int rows, int cols);
void cpu_embedding(const float* table, int token_id, float* out, int hidden);
void cpu_rope_inplace(float* qk, int num_heads, int head_dim, int pos);
int cpu_argmax(const float* logits, int vocab_size);

struct ArgmaxBenchResult {
    int token_naive = -1;
    int token_opt = -1;
    double naive_ms_per_step = 0.0;
    double opt_ms_per_step = 0.0;
    double speedup = 1.0;
    bool gpu_used = false;
};

#ifdef USE_CUDA
ArgmaxBenchResult run_gpu_argmax_reuse_bench(int vocab_size, int hidden_dim, int steps, int warmup);
#endif

}  // namespace micro
