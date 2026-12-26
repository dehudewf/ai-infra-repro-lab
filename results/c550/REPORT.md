# Benchmark Report (Auto-Generated from Real Logs)

> Every row below comes directly from files in `benchmarks_c550/` (12/23 baseline). For the 12/26 follow-up profiling run (`mcTracer`, cold-L2, HGEMM negative controls, `FlashAttn2 wave64` + `pad8`, Tier-3 `opt_pinned_async`, `Triton 3.6.0` + `torch.profiler`), see [**`PROFILING_REPORT.md`**](PROFILING_REPORT.md). Missing runs stay marked `Pending Hardware`.

## 1. CUDA / GPU Kernel Results

| GPU | Kernel | Dtype | Shape | Latency (ms) | BW (GB/s) | TFLOPS | Max Abs Err | Speedup |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| MetaX C550 | `rmsnorm_v0_naive` | fp16 | `1x4096` | 0.8449 | 0.0 | 0.00 | 9.57e-04 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp16 | `1x4096` | 0.0112 | 2.2 | 0.00 | 9.57e-04 | 75.68× |
| MetaX C550 | `rmsnorm_v2_warp` | fp16 | `1x4096` | 0.0107 | 2.3 | 0.00 | 9.57e-04 | 79.21× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp16 | `1x4096` | 0.0061 | 4.0 | 0.00 | 9.57e-04 | 138.56× |
| MetaX C550 | `rmsnorm_v0_naive` | fp32 | `1x4096` | 0.2378 | 0.2 | 0.00 | 1.43e-06 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp32 | `1x4096` | 0.0106 | 4.6 | 0.00 | 2.38e-07 | 22.41× |
| MetaX C550 | `rmsnorm_v2_warp` | fp32 | `1x4096` | 0.0102 | 4.8 | 0.00 | 2.38e-07 | 23.21× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp32 | `1x4096` | 0.0064 | 7.7 | 0.00 | 2.38e-07 | 37.29× |
| MetaX C550 | `rmsnorm_v0_naive` | fp16 | `16x4096` | 1.1353 | 0.2 | 0.00 | 9.78e-04 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp16 | `16x4096` | 0.0121 | 22.4 | 0.00 | 9.76e-04 | 94.12× |
| MetaX C550 | `rmsnorm_v2_warp` | fp16 | `16x4096` | 0.0116 | 23.4 | 0.00 | 9.76e-04 | 98.27× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp16 | `16x4096` | 0.0067 | 40.1 | 0.00 | 9.76e-04 | 168.44× |
| MetaX C550 | `rmsnorm_v0_naive` | fp32 | `16x4096` | 0.3146 | 1.7 | 0.00 | 2.86e-06 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp32 | `16x4096` | 0.0114 | 47.4 | 0.00 | 2.38e-07 | 27.56× |
| MetaX C550 | `rmsnorm_v2_warp` | fp32 | `16x4096` | 0.0111 | 48.7 | 0.00 | 2.38e-07 | 28.31× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp32 | `16x4096` | 0.0071 | 75.9 | 0.00 | 2.38e-07 | 44.17× |
| MetaX C550 | `rmsnorm_v0_naive` | fp16 | `512x3584` | 3.6414 | 2.0 | 0.00 | 9.76e-04 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp16 | `512x3584` | 0.0219 | 336.0 | 0.00 | 9.76e-04 | 166.52× |
| MetaX C550 | `rmsnorm_v2_warp` | fp16 | `512x3584` | 0.0217 | 338.9 | 0.00 | 9.76e-04 | 167.96× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp16 | `512x3584` | 0.0142 | 516.5 | 0.00 | 9.76e-04 | 255.97× |
| MetaX C550 | `rmsnorm_v0_naive` | fp32 | `512x3584` | 0.8833 | 16.6 | 0.00 | 2.15e-06 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp32 | `512x3584` | 0.0287 | 512.4 | 0.00 | 2.38e-07 | 30.80× |
| MetaX C550 | `rmsnorm_v2_warp` | fp32 | `512x3584` | 0.0283 | 518.9 | 0.00 | 2.38e-07 | 31.20× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp32 | `512x3584` | 0.0230 | 638.4 | 0.00 | 2.38e-07 | 38.37× |
| MetaX C550 | `rmsnorm_v0_naive` | fp16 | `512x4096` | 4.1721 | 2.0 | 0.00 | 9.78e-04 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp16 | `512x4096` | 0.0250 | 335.3 | 0.00 | 9.76e-04 | 166.62× |
| MetaX C550 | `rmsnorm_v2_warp` | fp16 | `512x4096` | 0.0249 | 337.6 | 0.00 | 9.76e-04 | 167.74× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp16 | `512x4096` | 0.0146 | 573.7 | 0.00 | 9.76e-04 | 285.06× |
| MetaX C550 | `rmsnorm_v0_naive` | fp32 | `512x4096` | 1.0081 | 16.7 | 0.00 | 2.86e-06 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp32 | `512x4096` | 0.0314 | 535.7 | 0.00 | 2.38e-07 | 32.16× |
| MetaX C550 | `rmsnorm_v2_warp` | fp32 | `512x4096` | 0.0307 | 547.1 | 0.00 | 2.38e-07 | 32.84× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp32 | `512x4096` | 0.0251 | 670.1 | 0.00 | 2.38e-07 | 40.23× |
| MetaX C550 | `rmsnorm_v0_naive` | fp16 | `2048x4096` | 4.2335 | 7.9 | 0.00 | 9.77e-04 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp16 | `2048x4096` | 0.0684 | 490.4 | 0.00 | 9.76e-04 | 61.86× |
| MetaX C550 | `rmsnorm_v2_warp` | fp16 | `2048x4096` | 0.0672 | 499.5 | 0.00 | 9.76e-04 | 63.01× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp16 | `2048x4096` | 0.0419 | 801.7 | 0.00 | 9.76e-04 | 101.12× |
| MetaX C550 | `rmsnorm_v0_naive` | fp32 | `2048x4096` | 1.0347 | 64.9 | 0.00 | 2.86e-06 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp32 | `2048x4096` | 0.0878 | 764.4 | 0.00 | 4.77e-07 | 11.78× |
| MetaX C550 | `rmsnorm_v2_warp` | fp32 | `2048x4096` | 0.0868 | 773.2 | 0.00 | 2.38e-07 | 11.92× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp32 | `2048x4096` | 0.0767 | 874.8 | 0.00 | 2.38e-07 | 13.48× |
| MetaX C550 | `rmsnorm_v0_naive` | fp16 | `2048x8192` | 8.4866 | 7.9 | 0.00 | 9.80e-04 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp16 | `2048x8192` | 0.1251 | 536.4 | 0.00 | 9.76e-04 | 67.81× |
| MetaX C550 | `rmsnorm_v2_warp` | fp16 | `2048x8192` | 0.1241 | 541.0 | 0.00 | 9.76e-04 | 68.40× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp16 | `2048x8192` | 0.0771 | 870.2 | 0.00 | 9.76e-04 | 110.02× |
| MetaX C550 | `rmsnorm_v0_naive` | fp32 | `2048x8192` | 2.0863 | 64.3 | 0.00 | 3.10e-06 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp32 | `2048x8192` | 0.1638 | 819.5 | 0.00 | 4.77e-07 | 12.74× |
| MetaX C550 | `rmsnorm_v2_warp` | fp32 | `2048x8192` | 0.1630 | 823.8 | 0.00 | 4.77e-07 | 12.80× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp32 | `2048x8192` | 0.1457 | 921.6 | 0.00 | 4.77e-07 | 14.32× |
| MetaX C550 | `rmsnorm_v0_naive` | fp16 | `128x3075` | 1.7964 | 0.9 | 0.00 | 9.75e-04 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp16 | `128x3075` | 0.0147 | 107.8 | 0.00 | 9.75e-04 | 122.57× |
| MetaX C550 | `rmsnorm_v2_warp` | fp16 | `128x3075` | 0.0142 | 111.3 | 0.00 | 9.75e-04 | 126.50× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp16 | `128x3075` | 0.0145 | 109.0 | 0.00 | 9.75e-04 | 123.91× |
| MetaX C550 | `rmsnorm_v0_naive` | fp32 | `128x3075` | 0.4904 | 6.5 | 0.00 | 1.91e-06 | 1.00× |
| MetaX C550 | `rmsnorm_v1_smem` | fp32 | `128x3075` | 0.0144 | 218.9 | 0.00 | 2.38e-07 | 33.96× |
| MetaX C550 | `rmsnorm_v2_warp` | fp32 | `128x3075` | 0.0139 | 226.8 | 0.00 | 2.38e-07 | 35.19× |
| MetaX C550 | `rmsnorm_v3_vec_warp` | fp32 | `128x3075` | 0.0140 | 225.1 | 0.00 | 2.38e-07 | 34.92× |
| MetaX C550 | `qknorm_rope_v0_unfused` | fp16 | `s1_q32_kv8_d128` | 0.0195 | 1.1 | 0.00 | 4.88e-04 | 1.00× |
| MetaX C550 | `qknorm_rope_v1_fused` | fp16 | `s1_q32_kv8_d128` | 0.0044 | 4.8 | 0.00 | 4.88e-04 | 4.45× |
| MetaX C550 | `qknorm_rope_v0_unfused` | fp16 | `s32_q32_kv8_d128` | 0.0179 | 37.6 | 0.00 | 1.28e-03 | 1.00× |
| MetaX C550 | `qknorm_rope_v1_fused` | fp16 | `s32_q32_kv8_d128` | 0.0045 | 149.0 | 0.00 | 9.71e-04 | 3.96× |
| MetaX C550 | `qknorm_rope_v0_unfused` | fp16 | `s512_q32_kv8_d128` | 0.0650 | 165.4 | 0.00 | 1.69e-03 | 1.00× |
| MetaX C550 | `qknorm_rope_v1_fused` | fp16 | `s512_q32_kv8_d128` | 0.0319 | 336.9 | 0.00 | 9.75e-04 | 2.04× |
| MetaX C550 | `qknorm_rope_v0_unfused` | fp16 | `s2048_q32_kv8_d128` | 0.2254 | 190.8 | 0.00 | 1.28e-03 | 1.00× |
| MetaX C550 | `qknorm_rope_v1_fused` | fp16 | `s2048_q32_kv8_d128` | 0.1177 | 365.3 | 0.00 | 9.42e-04 | 1.92× |
| MetaX C550 | `qknorm_rope_v0_unfused` | fp16 | `s512_q32_kv32_d128` | 0.0973 | 175.1 | 0.00 | 1.17e-03 | 1.00× |
| MetaX C550 | `qknorm_rope_v1_fused` | fp16 | `s512_q32_kv32_d128` | 0.0405 | 420.6 | 0.00 | 9.61e-04 | 2.40× |
| MetaX_C550 | `argmax_naive_d2h` | fp32 | `vocab32000` | 0.1034 | 0.0 | 0.00 | 0.00e+00 | 1.00× |
| MetaX_C550 | `argmax_gpu_reuse` | fp32 | `vocab32000` | 0.0780 | 0.0 | 0.00 | 0.00e+00 | 1.33× |
| MetaX C550 | `hgemm_v0_naive` | fp16 | `256x256x256` | 0.0509 | 0.0 | 0.66 | 9.77e-04 | 0.13× |
| MetaX C550 | `hgemm_v1_smem_tile` | fp16 | `256x256x256` | 0.0234 | 0.0 | 1.43 | 9.77e-04 | 0.28× |
| MetaX C550 | `hgemm_v2_reg_block_2d` | fp16 | `256x256x256` | 0.0473 | 0.0 | 0.71 | 9.77e-04 | 0.14× |
| MetaX C550 | `hgemm_v3_double_buf_vec` | fp16 | `256x256x256` | 0.0314 | 0.0 | 1.07 | 9.77e-04 | 0.21× |
| MetaX C550 | `hgemm_v5_cublas_tc` | fp16 | `256x256x256` | 0.0066 | 0.0 | 5.11 | 0.00e+00 | 0.99× |
| MetaX C550 | `hgemm_v0_naive` | fp16 | `512x4096x4096` | 21.5093 | 0.0 | 0.80 | 1.56e-02 | 0.01× |
| MetaX C550 | `hgemm_v1_smem_tile` | fp16 | `512x4096x4096` | 7.1092 | 0.0 | 2.42 | 1.56e-02 | 0.01× |
| MetaX C550 | `hgemm_v2_reg_block_2d` | fp16 | `512x4096x4096` | 2.6419 | 0.0 | 6.50 | 1.56e-02 | 0.04× |
| MetaX C550 | `hgemm_v3_double_buf_vec` | fp16 | `512x4096x4096` | 1.7621 | 0.0 | 9.75 | 1.56e-02 | 0.06× |
| MetaX C550 | `hgemm_v5_cublas_tc` | fp16 | `512x4096x4096` | 0.1039 | 0.0 | 165.29 | 0.00e+00 | 1.00× |
| MetaX C550 | `hgemm_v1_smem_tile` | fp16 | `1024x11008x4096` | 38.2846 | 0.0 | 2.41 | 1.56e-02 | 0.01× |
| MetaX C550 | `hgemm_v2_reg_block_2d` | fp16 | `1024x11008x4096` | 13.7026 | 0.0 | 6.74 | 1.56e-02 | 0.03× |
| MetaX C550 | `hgemm_v3_double_buf_vec` | fp16 | `1024x11008x4096` | 9.0605 | 0.0 | 10.19 | 1.56e-02 | 0.04× |
| MetaX C550 | `hgemm_v5_cublas_tc` | fp16 | `1024x11008x4096` | 0.4037 | 0.0 | 228.72 | 0.00e+00 | 1.00× |
| MetaX C550 | `hgemm_v0_naive` | fp16 | `2048x2048x2048` | 21.6350 | 0.0 | 0.79 | 7.81e-03 | 0.00× |
| MetaX C550 | `hgemm_v1_smem_tile` | fp16 | `2048x2048x2048` | 7.0952 | 0.0 | 2.42 | 7.81e-03 | 0.01× |
| MetaX C550 | `hgemm_v2_reg_block_2d` | fp16 | `2048x2048x2048` | 2.5409 | 0.0 | 6.76 | 7.81e-03 | 0.04× |
| MetaX C550 | `hgemm_v3_double_buf_vec` | fp16 | `2048x2048x2048` | 1.7162 | 0.0 | 10.01 | 7.81e-03 | 0.06× |
| MetaX C550 | `hgemm_v5_cublas_tc` | fp16 | `2048x2048x2048` | 0.0945 | 0.0 | 181.82 | 0.00e+00 | 0.99× |
| MetaX C550 | `hgemm_v1_smem_tile` | fp16 | `4096x4096x4096` | 56.1251 | 0.0 | 2.45 | 1.56e-02 | 0.01× |
| MetaX C550 | `hgemm_v2_reg_block_2d` | fp16 | `4096x4096x4096` | 19.8690 | 0.0 | 6.92 | 1.56e-02 | 0.03× |
| MetaX C550 | `hgemm_v3_double_buf_vec` | fp16 | `4096x4096x4096` | 13.3703 | 0.0 | 10.28 | 1.56e-02 | 0.04× |
| MetaX C550 | `hgemm_v5_cublas_tc` | fp16 | `4096x4096x4096` | 0.5065 | 0.0 | 271.38 | 0.00e+00 | 1.00× |

## 1b. GPU Argmax + Token Buffer Reuse Ablation

| GPU | Variant | Shape | ms/step | Speedup | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- |
| MetaX_C550 | `argmax_naive_d2h` | `vocab32000` | 0.1034 | 1.00× | malloc_per_step+full_d2h+cpu_argmax |
| MetaX_C550 | `argmax_gpu_reuse` | `vocab32000` | 0.0780 | 1.33× | reused_buf+gpu_argmax+4B_d2h |

## 2. vLLM Qwen2.5-7B Concurrency Sweep

*Pending Hardware — `benchmarks_c550/serving/qwen25_7b_sweep.json` not found.*

## 3. vLLM Automatic Prefix Caching (APC)

*Pending Hardware — `benchmarks_c550/serving/qwen25_7b_apc.json` not found.*

## 4. Qwen3-VL-8B Modality Breakdown

*Pending Hardware — `benchmarks_c550/serving/qwen3_vl_8b_breakdown.json` not found.*

## Figures

![hgemm_ladder.png](figs/hgemm_ladder.png)
![rmsnorm_bw.png](figs/rmsnorm_bw.png)
![roofline_measured.png](figs/roofline_measured.png)
