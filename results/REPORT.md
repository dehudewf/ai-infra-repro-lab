# Benchmark Report (Auto-Generated from Real Logs)

> Every row below comes directly from files in `benchmarks/`. Missing runs stay marked `Pending Hardware`.

## Roofline Sanity Warnings

- [SANITY WARN] rmsnorm_v3_vec_warp 512x3584 2366.3 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v1_smem 512x3584 2359.9 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v2_warp 512x3584 2448.8 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v3_vec_warp 512x3584 3130.2 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v3_vec_warp 512x4096 2588.5 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v1_smem 512x4096 2434.6 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v2_warp 512x4096 2530.9 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v3_vec_warp 512x4096 3465.6 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v1_smem 2048x4096 2294.7 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v2_warp 2048x4096 2491.1 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v3_vec_warp 2048x4096 4222.9 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v1_smem 2048x4096 3409.9 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v2_warp 2048x4096 3689.5 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v3_vec_warp 2048x4096 4463.5 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v1_smem 2048x8192 2235.9 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v2_warp 2048x8192 2363.9 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] rmsnorm_v3_vec_warp 2048x8192 4424.6 GB/s > peak 1792.0 GB/s (check L2 hit!)
- [SANITY WARN] hgemm_v5_cublas_tc 4096x4096x4096 221.38 TFLOPS > peak 209.5 TFLOPS
- [SANITY WARN] hgemm_v5_cublas_tc 8192x8192x8192 224.60 TFLOPS > peak 209.5 TFLOPS

## 1. CUDA / GPU Kernel Results

| GPU | Kernel | Dtype | Shape | Latency (ms) | BW (GB/s) | TFLOPS | Max Abs Err | Speedup |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp16 | `1x4096` | 0.1049 | 0.2 | 0.00 | 9.57e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp16 | `1x4096` | 0.0056 | 4.4 | 0.00 | 9.57e-04 | 18.71× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp16 | `1x4096` | 0.0054 | 4.5 | 0.00 | 9.57e-04 | 19.27× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp16 | `1x4096` | 0.0021 | 11.9 | 0.00 | 9.57e-04 | 50.89× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp32 | `1x4096` | 0.1227 | 0.4 | 0.00 | 1.43e-06 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp32 | `1x4096` | 0.0055 | 9.0 | 0.00 | 2.38e-07 | 22.43× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp32 | `1x4096` | 0.0053 | 9.3 | 0.00 | 2.38e-07 | 23.25× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp32 | `1x4096` | 0.0021 | 23.7 | 0.00 | 2.38e-07 | 59.10× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp16 | `16x4096` | 0.2183 | 1.2 | 0.00 | 9.78e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp16 | `16x4096` | 0.0058 | 46.4 | 0.00 | 9.76e-04 | 37.46× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp16 | `16x4096` | 0.0057 | 47.8 | 0.00 | 9.76e-04 | 38.56× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp16 | `16x4096` | 0.0020 | 132.9 | 0.00 | 9.76e-04 | 107.30× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp32 | `16x4096` | 0.2073 | 2.6 | 0.00 | 2.62e-06 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp32 | `16x4096` | 0.0057 | 94.5 | 0.00 | 2.38e-07 | 36.22× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp32 | `16x4096` | 0.0055 | 97.5 | 0.00 | 2.38e-07 | 37.37× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp32 | `16x4096` | 0.0022 | 249.7 | 0.00 | 2.38e-07 | 95.72× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp16 | `512x3584` | 0.7960 | 9.2 | 0.00 | 9.76e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp16 | `512x3584` | 0.0059 | 1246.3 | 0.00 | 9.76e-04 | 135.03× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp16 | `512x3584` | 0.0056 | 1303.1 | 0.00 | 9.76e-04 | 141.19× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp16 | `512x3584` | 0.0031 | 2366.3 | 0.00 | 9.76e-04 | 256.37× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp32 | `512x3584` | 0.5959 | 24.7 | 0.00 | 2.15e-06 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp32 | `512x3584` | 0.0062 | 2359.9 | 0.00 | 4.77e-07 | 95.70× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp32 | `512x3584` | 0.0060 | 2448.8 | 0.00 | 4.77e-07 | 99.31× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp32 | `512x3584` | 0.0047 | 3130.2 | 0.00 | 4.77e-07 | 126.94× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp16 | `512x4096` | 0.9079 | 9.2 | 0.00 | 9.78e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp16 | `512x4096` | 0.0064 | 1303.0 | 0.00 | 9.76e-04 | 140.90× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp16 | `512x4096` | 0.0062 | 1358.1 | 0.00 | 9.76e-04 | 146.85× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp16 | `512x4096` | 0.0032 | 2588.5 | 0.00 | 9.76e-04 | 279.90× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp32 | `512x4096` | 0.7224 | 23.2 | 0.00 | 2.62e-06 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp32 | `512x4096` | 0.0069 | 2434.6 | 0.00 | 2.38e-07 | 104.72× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp32 | `512x4096` | 0.0066 | 2530.9 | 0.00 | 2.38e-07 | 108.86× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp32 | `512x4096` | 0.0048 | 3465.6 | 0.00 | 2.38e-07 | 149.07× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp16 | `2048x4096` | 0.9089 | 36.9 | 0.00 | 9.77e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp16 | `2048x4096` | 0.0146 | 2294.7 | 0.00 | 9.76e-04 | 62.14× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp16 | `2048x4096` | 0.0135 | 2491.1 | 0.00 | 9.76e-04 | 67.46× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp16 | `2048x4096` | 0.0079 | 4222.9 | 0.00 | 9.76e-04 | 114.36× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp32 | `2048x4096` | 0.7417 | 90.5 | 0.00 | 2.62e-06 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp32 | `2048x4096` | 0.0197 | 3409.9 | 0.00 | 2.38e-07 | 37.68× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp32 | `2048x4096` | 0.0182 | 3689.5 | 0.00 | 2.38e-07 | 40.77× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp32 | `2048x4096` | 0.0150 | 4463.5 | 0.00 | 2.38e-07 | 49.32× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp16 | `2048x8192` | 1.8167 | 37.0 | 0.00 | 9.80e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp16 | `2048x8192` | 0.0300 | 2235.9 | 0.00 | 9.76e-04 | 60.51× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp16 | `2048x8192` | 0.0284 | 2363.9 | 0.00 | 9.76e-04 | 63.98× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp16 | `2048x8192` | 0.0152 | 4424.6 | 0.00 | 9.76e-04 | 119.75× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp32 | `2048x8192` | 1.4187 | 94.6 | 0.00 | 3.10e-06 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp32 | `2048x8192` | 0.0847 | 1585.7 | 0.00 | 4.77e-07 | 16.76× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp32 | `2048x8192` | 0.0867 | 1548.8 | 0.00 | 4.77e-07 | 16.37× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp32 | `2048x8192` | 0.0756 | 1774.6 | 0.00 | 2.38e-07 | 18.75× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp16 | `128x3075` | 0.3999 | 4.0 | 0.00 | 9.75e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp16 | `128x3075` | 0.0050 | 313.4 | 0.00 | 9.75e-04 | 79.31× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp16 | `128x3075` | 0.0049 | 325.4 | 0.00 | 9.75e-04 | 82.32× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp16 | `128x3075` | 0.0049 | 323.6 | 0.00 | 9.75e-04 | 81.89× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v0_naive` | fp32 | `128x3075` | 0.2568 | 12.3 | 0.00 | 1.91e-06 | 1.00× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v1_smem` | fp32 | `128x3075` | 0.0048 | 652.6 | 0.00 | 2.38e-07 | 53.01× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v2_warp` | fp32 | `128x3075` | 0.0047 | 676.8 | 0.00 | 2.38e-07 | 54.98× |
| NVIDIA GeForce RTX 5090 | `rmsnorm_v3_vec_warp` | fp32 | `128x3075` | 0.0047 | 674.9 | 0.00 | 2.38e-07 | 54.82× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v0_unfused` | fp16 | `s1_q32_kv8_d128` | 0.0084 | 2.5 | 0.00 | 4.88e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v1_fused` | fp16 | `s1_q32_kv8_d128` | 0.0021 | 10.2 | 0.00 | 4.88e-04 | 4.09× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v0_unfused` | fp16 | `s32_q32_kv8_d128` | 0.0083 | 80.8 | 0.00 | 1.28e-03 | 1.00× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v1_fused` | fp16 | `s32_q32_kv8_d128` | 0.0021 | 327.2 | 0.00 | 9.71e-04 | 4.05× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v0_unfused` | fp16 | `s512_q32_kv8_d128` | 0.0228 | 472.0 | 0.00 | 1.69e-03 | 1.00× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v1_fused` | fp16 | `s512_q32_kv8_d128` | 0.0104 | 1031.3 | 0.00 | 9.75e-04 | 2.19× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v0_unfused` | fp16 | `s2048_q32_kv8_d128` | 0.0805 | 534.2 | 0.00 | 1.28e-03 | 1.00× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v1_fused` | fp16 | `s2048_q32_kv8_d128` | 0.0393 | 1094.4 | 0.00 | 9.42e-04 | 2.05× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v0_unfused` | fp16 | `s512_q32_kv32_d128` | 0.0343 | 496.9 | 0.00 | 1.17e-03 | 1.00× |
| NVIDIA GeForce RTX 5090 | `qknorm_rope_v1_fused` | fp16 | `s512_q32_kv32_d128` | 0.0162 | 1054.7 | 0.00 | 9.61e-04 | 2.12× |
| NVIDIA GeForce RTX 5090 | `hgemm_v0_naive` | fp16 | `256x256x256` | 0.0082 | 0.0 | 4.09 | 1.95e-03 | 0.56× |
| NVIDIA GeForce RTX 5090 | `hgemm_v1_smem_tile` | fp16 | `256x256x256` | 0.0141 | 0.0 | 2.37 | 1.95e-03 | 0.33× |
| NVIDIA GeForce RTX 5090 | `hgemm_v2_reg_block_2d` | fp16 | `256x256x256` | 0.0128 | 0.0 | 2.63 | 1.95e-03 | 0.36× |
| NVIDIA GeForce RTX 5090 | `hgemm_v3_double_buf_vec` | fp16 | `256x256x256` | 0.0089 | 0.0 | 3.76 | 1.95e-03 | 0.52× |
| NVIDIA GeForce RTX 5090 | `hgemm_v4_wmma_tc` | fp16 | `256x256x256` | 0.0059 | 0.0 | 5.73 | 0.00e+00 | 0.79× |
| NVIDIA GeForce RTX 5090 | `hgemm_v5_cublas_tc` | fp16 | `256x256x256` | 0.0046 | 0.0 | 7.37 | 0.00e+00 | 1.01× |
| NVIDIA GeForce RTX 5090 | `hgemm_v0_naive` | fp16 | `512x4096x4096` | 2.2755 | 0.0 | 7.55 | 1.56e-02 | 0.04× |
| NVIDIA GeForce RTX 5090 | `hgemm_v1_smem_tile` | fp16 | `512x4096x4096` | 2.7295 | 0.0 | 6.29 | 1.56e-02 | 0.03× |
| NVIDIA GeForce RTX 5090 | `hgemm_v2_reg_block_2d` | fp16 | `512x4096x4096` | 0.5528 | 0.0 | 31.08 | 1.56e-02 | 0.17× |
| NVIDIA GeForce RTX 5090 | `hgemm_v3_double_buf_vec` | fp16 | `512x4096x4096` | 0.4944 | 0.0 | 34.75 | 1.56e-02 | 0.19× |
| NVIDIA GeForce RTX 5090 | `hgemm_v4_wmma_tc` | fp16 | `512x4096x4096` | 0.1305 | 0.0 | 131.61 | 0.00e+00 | 0.71× |
| NVIDIA GeForce RTX 5090 | `hgemm_v5_cublas_tc` | fp16 | `512x4096x4096` | 0.0947 | 0.0 | 181.47 | 0.00e+00 | 0.99× |
| NVIDIA GeForce RTX 5090 | `hgemm_v1_smem_tile` | fp16 | `1024x11008x4096` | 14.7709 | 0.0 | 6.25 | 1.56e-02 | 0.03× |
| NVIDIA GeForce RTX 5090 | `hgemm_v2_reg_block_2d` | fp16 | `1024x11008x4096` | 2.2978 | 0.0 | 40.19 | 1.56e-02 | 0.19× |
| NVIDIA GeForce RTX 5090 | `hgemm_v3_double_buf_vec` | fp16 | `1024x11008x4096` | 2.0955 | 0.0 | 44.07 | 1.56e-02 | 0.21× |
| NVIDIA GeForce RTX 5090 | `hgemm_v4_wmma_tc` | fp16 | `1024x11008x4096` | 0.6221 | 0.0 | 148.44 | 0.00e+00 | 0.70× |
| NVIDIA GeForce RTX 5090 | `hgemm_v5_cublas_tc` | fp16 | `1024x11008x4096` | 0.4372 | 0.0 | 211.23 | 0.00e+00 | 1.00× |
| NVIDIA GeForce RTX 5090 | `hgemm_v0_naive` | fp16 | `2048x2048x2048` | 2.2444 | 0.0 | 7.65 | 7.81e-03 | 0.04× |
| NVIDIA GeForce RTX 5090 | `hgemm_v1_smem_tile` | fp16 | `2048x2048x2048` | 2.6319 | 0.0 | 6.53 | 7.81e-03 | 0.04× |
| NVIDIA GeForce RTX 5090 | `hgemm_v2_reg_block_2d` | fp16 | `2048x2048x2048` | 0.4615 | 0.0 | 37.22 | 7.81e-03 | 0.21× |
| NVIDIA GeForce RTX 5090 | `hgemm_v3_double_buf_vec` | fp16 | `2048x2048x2048` | 0.4116 | 0.0 | 41.74 | 7.81e-03 | 0.23× |
| NVIDIA GeForce RTX 5090 | `hgemm_v4_wmma_tc` | fp16 | `2048x2048x2048` | 0.1265 | 0.0 | 135.83 | 0.00e+00 | 0.76× |
| NVIDIA GeForce RTX 5090 | `hgemm_v5_cublas_tc` | fp16 | `2048x2048x2048` | 0.0958 | 0.0 | 179.34 | 0.00e+00 | 1.00× |
| NVIDIA GeForce RTX 5090 | `hgemm_v1_smem_tile` | fp16 | `4096x4096x4096` | 21.0881 | 0.0 | 6.52 | 1.56e-02 | 0.03× |
| NVIDIA GeForce RTX 5090 | `hgemm_v2_reg_block_2d` | fp16 | `4096x4096x4096` | 3.7380 | 0.0 | 36.77 | 1.56e-02 | 0.17× |
| NVIDIA GeForce RTX 5090 | `hgemm_v3_double_buf_vec` | fp16 | `4096x4096x4096` | 3.1263 | 0.0 | 43.96 | 1.56e-02 | 0.20× |
| NVIDIA GeForce RTX 5090 | `hgemm_v4_wmma_tc` | fp16 | `4096x4096x4096` | 0.8580 | 0.0 | 160.18 | 0.00e+00 | 0.72× |
| NVIDIA GeForce RTX 5090 | `hgemm_v5_cublas_tc` | fp16 | `4096x4096x4096` | 0.6208 | 0.0 | 221.38 | 0.00e+00 | 1.00× |
| NVIDIA GeForce RTX 5090 | `hgemm_v1_smem_tile` | fp16 | `8192x8192x8192` | 186.5122 | 0.0 | 5.90 | 3.12e-02 | 0.03× |
| NVIDIA GeForce RTX 5090 | `hgemm_v2_reg_block_2d` | fp16 | `8192x8192x8192` | 29.5264 | 0.0 | 37.24 | 3.12e-02 | 0.17× |
| NVIDIA GeForce RTX 5090 | `hgemm_v3_double_buf_vec` | fp16 | `8192x8192x8192` | 26.5423 | 0.0 | 41.42 | 3.12e-02 | 0.18× |
| NVIDIA GeForce RTX 5090 | `hgemm_v4_wmma_tc` | fp16 | `8192x8192x8192` | 7.4276 | 0.0 | 148.03 | 0.00e+00 | 0.66× |
| NVIDIA GeForce RTX 5090 | `hgemm_v5_cublas_tc` | fp16 | `8192x8192x8192` | 4.8954 | 0.0 | 224.60 | 0.00e+00 | 1.00× |
| NVIDIA GeForce RTX 5090 | `fa2_v0_naive_2pass` | fp16 | `bh16_s137_d128` | 0.0423 | 0.0 | 1.82 | 1.22e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `fa2_v1_tiled_online` | fp16 | `bh16_s137_d128` | 0.0442 | 0.0 | 1.74 | 1.22e-04 | 0.96× |
| NVIDIA GeForce RTX 5090 | `fa2_v0_naive_2pass` | fp16 | `bh16_s512_d128` | 0.3114 | 0.0 | 3.45 | 1.22e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `fa2_v1_tiled_online` | fp16 | `bh16_s512_d128` | 0.3031 | 0.0 | 3.54 | 1.22e-04 | 1.03× |
| NVIDIA GeForce RTX 5090 | `fa2_v0_naive_2pass` | fp16 | `bh16_s1024_d128` | 1.0397 | 0.0 | 4.13 | 1.22e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `fa2_v1_tiled_online` | fp16 | `bh16_s1024_d128` | 0.9874 | 0.0 | 4.35 | 1.22e-04 | 1.05× |
| NVIDIA GeForce RTX 5090 | `fa2_v0_naive_2pass` | fp16 | `bh16_s2048_d128` | 3.7383 | 0.0 | 4.60 | 1.22e-04 | 1.00× |
| NVIDIA GeForce RTX 5090 | `fa2_v1_tiled_online` | fp16 | `bh16_s2048_d128` | 3.5464 | 0.0 | 4.84 | 1.22e-04 | 1.05× |
| NVIDIA GeForce RTX 5090 | `triton_rmsnorm` | fp16 | `2048x4096` | 0.0219 | 1529.2 | 0.00 | 3.91e-03 | 6.44× |
| NVIDIA GeForce RTX 5090 | `triton_softmax` | fp16 | `2048x4096` | 0.0204 | 1641.0 | 0.00 | 7.63e-06 | 1.68× |
| NVIDIA GeForce RTX 5090 | `argmax_naive_d2h` | fp32 | `vocab32000` | 0.0461 | 0.0 | 0.00 | 0.00e+00 | 1.00× |
| NVIDIA GeForce RTX 5090 | `argmax_gpu_reuse` | fp32 | `vocab32000` | 0.0363 | 0.0 | 0.00 | 0.00e+00 | 1.27× |

## 1b. GPU Argmax + Token Buffer Reuse Ablation

| GPU | Variant | Shape | ms/step | Speedup | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- |
| NVIDIA GeForce RTX 5090 | `argmax_naive_d2h` | `vocab32000` | 0.0461 | 1.00× | malloc_per_step+full_d2h+cpu_argmax |
| NVIDIA GeForce RTX 5090 | `argmax_gpu_reuse` | `vocab32000` | 0.0363 | 1.27× | reused_buf+gpu_argmax+4B_d2h |

## 2. vLLM Qwen2.5-7B Concurrency Sweep

| mode | model | dtype | load_format | gpu_name | concurrency | num_requests | succeeded_requests | failed_requests | prompt_len_target | output_len_target | elapsed_s | output_tok_s | req_s | goodput_req_s | sla_ttft_ms | sla_tpot_ms | ttft_p50_ms | ttft_p95_ms | ttft_p99_ms | tpot_mean_ms | itl_p95_ms | itl_p99_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| api_streaming | Qwen/Qwen2.5-7B-Instruct | bfloat16 | dummy | NVIDIA GeForce RTX 5090 | 1 | 16 | 16 | 0 | 512 | 128 | 19.995 | 102.42 | 0.8 | 0.8 | 500.0 | 50.0 | 46.14 | 47.81 | 48.95 | 9.47 | 9.65 | 9.75 |
| api_streaming | Qwen/Qwen2.5-7B-Instruct | bfloat16 | dummy | NVIDIA GeForce RTX 5090 | 2 | 16 | 16 | 0 | 512 | 128 | 10.567 | 193.82 | 1.514 | 1.514 | 500.0 | 50.0 | 64.46 | 79.56 | 82.3 | 9.89 | 9.98 | 10.15 |
| api_streaming | Qwen/Qwen2.5-7B-Instruct | bfloat16 | dummy | NVIDIA GeForce RTX 5090 | 4 | 16 | 16 | 0 | 512 | 128 | 5.548 | 369.17 | 2.884 | 2.884 | 500.0 | 50.0 | 142.88 | 151.06 | 151.43 | 9.96 | 9.88 | 10.25 |
| api_streaming | Qwen/Qwen2.5-7B-Instruct | bfloat16 | dummy | NVIDIA GeForce RTX 5090 | 8 | 16 | 16 | 0 | 512 | 128 | 3.054 | 670.68 | 5.24 | 5.24 | 500.0 | 50.0 | 215.04 | 280.4 | 280.77 | 10.37 | 9.96 | 10.68 |
| api_streaming | Qwen/Qwen2.5-7B-Instruct | bfloat16 | dummy | NVIDIA GeForce RTX 5090 | 16 | 32 | 32 | 0 | 512 | 128 | 3.793 | 1079.94 | 8.437 | 7.382 | 500.0 | 50.0 | 354.58 | 538.2 | 538.56 | 12.25 | 10.97 | 108.74 |
| api_streaming | Qwen/Qwen2.5-7B-Instruct | bfloat16 | dummy | NVIDIA GeForce RTX 5090 | 32 | 64 | 64 | 0 | 512 | 128 | 4.841 | 1692.17 | 13.22 | 8.263 | 500.0 | 50.0 | 389.05 | 1041.59 | 1060.24 | 14.99 | 11.63 | 128.73 |

## 3. vLLM Automatic Prefix Caching (APC)

| model | gpu_name | load_format | block_size | prompt_tokens_target | prompt_tokens_actual | block_aligned | shared_tokens_aligned | overlap_ratio | failed_requests | cold_ttft_ms | warm_ttft_median_ms | warm_ttft_all_ms | ttft_reduction_pct | prefill_speedup_x |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen2.5-7B-Instruct | NVIDIA GeForce RTX 5090 | dummy | 16 | 2048 | 2048 | True | 0 | 0.0 | 0 | 139.03 | 138.24 | [137.91, 137.8, 145.48, 139.45, 138.31, 138.17, 138.18, 138.3] | 0.6 | 1.01 |
| Qwen/Qwen2.5-7B-Instruct | NVIDIA GeForce RTX 5090 | dummy | 16 | 2048 | 2048 | True | 1024 | 0.5 | 0 | 138.31 | 77.56 | [77.63, 77.48, 77.43, 77.79, 77.85, 77.55, 77.57, 77.49] | 43.9 | 1.78 |
| Qwen/Qwen2.5-7B-Instruct | NVIDIA GeForce RTX 5090 | dummy | 16 | 2048 | 2048 | True | 1632 | 0.8 | 0 | 138.62 | 44.21 | [44.54, 44.19, 44.16, 44.19, 44.28, 45.18, 44.24, 44.19] | 68.1 | 3.14 |
| Qwen/Qwen2.5-7B-Instruct | NVIDIA GeForce RTX 5090 | dummy | 16 | 2048 | 2048 | True | 1840 | 0.9 | 0 | 138.88 | 30.27 | [30.5, 31.15, 30.25, 30.29, 30.21, 30.23, 31.27, 29.86] | 78.2 | 4.59 |

## 4. Qwen3-VL-8B Modality Breakdown

| model | gpu_name | dtype | load_format | case | num_images | image_size | prompt_tokens | output_len | prefill_plus_vit_ms | e2e_ms | decode_est_ms | prefill_share_pct | tpot_est_ms | peak_torch_mem_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-VL-8B-Instruct | NVIDIA GeForce RTX 5090 | bfloat16 | dummy | text_only | 0 | [0, 0] | 13 | 64 | 16.51 | 654.04 | 637.53 | 2.5 | 10.12 | 0.0 |
| Qwen/Qwen3-VL-8B-Instruct | NVIDIA GeForce RTX 5090 | bfloat16 | dummy | single_448 | 1 | [448, 448] | 211 | 64 | 19.28 | 656.28 | 637.0 | 2.9 | 10.11 | 0.0 |
| Qwen/Qwen3-VL-8B-Instruct | NVIDIA GeForce RTX 5090 | bfloat16 | dummy | multi_4x448 | 4 | [448, 448] | 805 | 64 | 22.95 | 663.03 | 640.08 | 3.5 | 10.16 | 0.0 |
| Qwen/Qwen3-VL-8B-Instruct | NVIDIA GeForce RTX 5090 | bfloat16 | dummy | single_896 | 1 | [896, 896] | 799 | 64 | 22.68 | 662.94 | 640.26 | 3.4 | 10.16 | 0.0 |

## Figures

![hgemm_ladder.png](figs/hgemm_ladder.png)
![rmsnorm_bw.png](figs/rmsnorm_bw.png)
![roofline_measured.png](figs/roofline_measured.png)
![vllm_concurrency.png](figs/vllm_concurrency.png)
![vllm_apc_ttft.png](figs/vllm_apc_ttft.png)
![vlm_breakdown.png](figs/vlm_breakdown.png)
