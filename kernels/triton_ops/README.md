# `kernels/triton_ops/` · Triton vs PyTorch / CUDA Comparison

Implements `@triton.jit` **RMSNorm** and **Softmax** kernels (`FP16`, `FP32` accumulation) for apples-to-apples comparison against PyTorch eager and hand-written CUDA C++ (`kernels/rmsnorm/rmsnorm_bench.cu`) on the same GPU, dtype, and shape. Gracefully skips when CUDA/Triton are absent (e.g., Apple M5).
