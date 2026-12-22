// Clean-room CUDA/MACA-portable micro-benchmark isolating:
//   Naive path     : cudaMalloc/cudaFree input token buffer every step + D2H full logits + CPU argmax
//   Optimized path : reused device token buffer + GPU warp/block argmax + D2H single int32 token id

#ifdef USE_CUDA
#include "tensor_ops.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

#define CHECK_CUDA(x)                                                               \
    do {                                                                            \
        cudaError_t _e = (x);                                                       \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "[CUDA] %s:%d %s\n", __FILE__, __LINE__,           \
                         cudaGetErrorString(_e));                                   \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

__global__ void touch_logits_kernel(float* logits, const int* token_buf, int vocab, int step) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) {
        // Lightweight deterministic update simulating step-varying output logits.
        logits[i] += static_cast<float>((token_buf[0] + step) & 3) * 1e-6f;
    }
}

__global__ void gpu_argmax_kernel(const float* __restrict__ logits, int* __restrict__ out_idx,
                                  int vocab) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    float best_v = -3.402823466e+38f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            float rv = s_val[threadIdx.x + s];
            int ri = s_idx[threadIdx.x + s];
            if (rv > s_val[threadIdx.x] ||
                (rv == s_val[threadIdx.x] && ri < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = rv;
                s_idx[threadIdx.x] = ri;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_idx = s_idx[0];
}

}  // namespace

namespace micro {

ArgmaxBenchResult run_gpu_argmax_reuse_bench(int vocab_size, int /*hidden_dim*/, int steps,
                                             int warmup) {
    ArgmaxBenchResult res;
    res.gpu_used = true;

    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<float> h_logits_init(vocab_size), h_logits_tmp(vocab_size);
    for (int i = 0; i < vocab_size; ++i) h_logits_init[i] = dist(rng);
    // Guarantee unique clear peak for deterministic cross-check.
    h_logits_init[12345 % vocab_size] = 12.5f;

    float* d_logits = nullptr;
    int* d_tok_reuse = nullptr;
    int* d_out_idx = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, static_cast<size_t>(vocab_size) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tok_reuse, sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_out_idx, sizeof(int)));

    const int blocks = (vocab_size + 255) / 256;
    cudaEvent_t st, ed;
    CHECK_CUDA(cudaEventCreate(&st));
    CHECK_CUDA(cudaEventCreate(&ed));

    // ---- Naive path: per-step cudaMalloc/Free + full logits D2H + CPU argmax ----
    int h_tok = 1;
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits_init.data(), vocab_size * sizeof(float),
                          cudaMemcpyHostToDevice));
    for (int w = 0; w < warmup; ++w) {
        int* d_tmp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tmp, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_tmp, &h_tok, sizeof(int), cudaMemcpyHostToDevice));
        touch_logits_kernel<<<blocks, 256>>>(d_logits, d_tmp, vocab_size, w);
        CHECK_CUDA(cudaMemcpy(h_logits_tmp.data(), d_logits, vocab_size * sizeof(float),
                              cudaMemcpyDeviceToHost));
        h_tok = cpu_argmax(h_logits_tmp.data(), vocab_size);
        CHECK_CUDA(cudaFree(d_tmp));
    }
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits_init.data(), vocab_size * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(st));
    for (int s = 0; s < steps; ++s) {
        int* d_tmp = nullptr;
        CHECK_CUDA(cudaMalloc(&d_tmp, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(d_tmp, &h_tok, sizeof(int), cudaMemcpyHostToDevice));
        touch_logits_kernel<<<blocks, 256>>>(d_logits, d_tmp, vocab_size, s);
        CHECK_CUDA(cudaMemcpy(h_logits_tmp.data(), d_logits, vocab_size * sizeof(float),
                              cudaMemcpyDeviceToHost));
        h_tok = cpu_argmax(h_logits_tmp.data(), vocab_size);
        CHECK_CUDA(cudaFree(d_tmp));
    }
    CHECK_CUDA(cudaEventRecord(ed));
    CHECK_CUDA(cudaEventSynchronize(ed));
    float naive_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&naive_ms, st, ed));
    res.token_naive = h_tok;
    res.naive_ms_per_step = naive_ms / static_cast<double>(steps);

    // ---- Optimized path: reused token buffer + GPU argmax + 4B D2H ----
    h_tok = 1;
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits_init.data(), vocab_size * sizeof(float),
                          cudaMemcpyHostToDevice));
    for (int w = 0; w < warmup; ++w) {
        CHECK_CUDA(cudaMemcpy(d_tok_reuse, &h_tok, sizeof(int), cudaMemcpyHostToDevice));
        touch_logits_kernel<<<blocks, 256>>>(d_logits, d_tok_reuse, vocab_size, w);
        gpu_argmax_kernel<<<1, 256>>>(d_logits, d_out_idx, vocab_size);
        CHECK_CUDA(cudaMemcpy(&h_tok, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));
    }
    CHECK_CUDA(cudaMemcpy(d_logits, h_logits_init.data(), vocab_size * sizeof(float),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(st));
    for (int s = 0; s < steps; ++s) {
        CHECK_CUDA(cudaMemcpy(d_tok_reuse, &h_tok, sizeof(int), cudaMemcpyHostToDevice));
        touch_logits_kernel<<<blocks, 256>>>(d_logits, d_tok_reuse, vocab_size, s);
        gpu_argmax_kernel<<<1, 256>>>(d_logits, d_out_idx, vocab_size);
        CHECK_CUDA(cudaMemcpy(&h_tok, d_out_idx, sizeof(int), cudaMemcpyDeviceToHost));
    }
    CHECK_CUDA(cudaEventRecord(ed));
    CHECK_CUDA(cudaEventSynchronize(ed));
    float opt_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&opt_ms, st, ed));
    res.token_opt = h_tok;
    res.opt_ms_per_step = opt_ms / static_cast<double>(steps);
    res.speedup = res.naive_ms_per_step / res.opt_ms_per_step;

    CHECK_CUDA(cudaEventDestroy(st));
    CHECK_CUDA(cudaEventDestroy(ed));
    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_tok_reuse));
    CHECK_CUDA(cudaFree(d_out_idx));
    return res;
}

}  // namespace micro
#endif
