# CUDA Kernel Ladders (`rmsnorm`, `rope_qknorm`, `hgemm`)

- **`kernels/rmsnorm/rmsnorm_bench.cu`**: `v0_naive` → `v1_smem` → `v2_warp` → `v3_vec_warp` (`float4` / `uint4` 128-bit load/store with safe alignment fallback for odd tail shapes like `hidden=3075`).
- **`kernels/rope_qknorm/rope_qknorm_bench.cu`**: `Qwen3-8B` GQA (`32Q/8KV, d=128`) & `LLaMA2-7B` MHA (`32Q/32KV, d=128`) fused register-resident `QK-Norm + rotate_half RoPE` vs 4-launch unfused baseline.
- **`kernels/hgemm/hgemm_bench.cu`**: Row-major FP16 `C = A×B` (`FP32` acc): `v0_naive` → `v1_smem_tile` → `v2_reg_block_2d` (`64×64×16, 4×4 reg`) → `v3_double_buf_vec` (ping-pong SMEM + `uint2`) → `v4_wmma_tc` (Tensor Core `16×16×16`) → `v5_cublas_tc` (`cublasGemmEx`).
