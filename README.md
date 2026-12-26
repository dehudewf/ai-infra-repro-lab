# AI Infra Repro Lab

> **Clean-room, end-to-end reproducible AI Infra engineering suite** — spanning CUDA/Triton/AscendC/MetaX kernels, a C++17 dual-backend LLaMA2 decoder with paged KV-cache metadata, LLM/VLM serving benchmarks (`vLLM` APC + `Qwen3-VL-8B`), automated Roofline auditing, and a machine-verified **100-term AI Infra contract**.

> **Data Integrity & Clean-Room Statement**  
> Employer VMs and proprietary code remain strictly internal. Every file here is independently implemented from public docs and architectures so reviewers can audit real code and reproduce numbers directly.  
> - **Zero fabricated numbers**: devices not yet executed stay explicitly marked **`Pending Hardware`**.  
> - **Weight transparency**: vLLM runs using `--load-format dummy` are labeled `load_format=dummy` (systems/scheduling benchmarks, not quality eval).  
> - **Scope boundary**: Traditional medical image fusion work (ECNU, SCI under review) is intentionally excluded — this repository covers **AI Infra systems & kernel engineering only**.

---

## Start Here (30-Second Reviewer Map)

| Need | Link |
| :--- | :--- |
| **Step 1 · 调研与问题定义** | [`docs/01-problem-definition.md`](docs/01-problem-definition.md) |
| **Step 2 · 3 方案对比与选型（已选方案 A）** | [`docs/02-options.md`](docs/02-options.md) |
| **Step 3 · 完整架构 / API / 异常 / 边界** | [`docs/03-system-skeleton.md`](docs/03-system-skeleton.md) |
| **100 专业术语封口清单（自动校验）** | [`docs/research/terms-100.md`](docs/research/terms-100.md) · [`terms-100.json`](docs/research/terms-100.json) |
| **多硬件 GPU/NPU 实操手册（必读）** | [**`GPU_RUNBOOK.md`**](GPU_RUNBOOK.md) |
| **Benchmark 审计规则 & 硬件天花板** | [`ENVIRONMENT.md`](ENVIRONMENT.md) · [`kernels/common/roofline.py`](kernels/common/roofline.py) |
| **Companion 学习仓库 / 博客实验室** | [`My_CUDA_Journey`](https://github.com/dehudewf/My_CUDA_Journey) · [`grape.mobi`](https://grape.mobi) |

---

## Resume ↔ Source Code ↔ Verification Status

| Resume Experience / Skill | Module & Implementation | Verified Locally (Mac M5) | GPU / NPU Run |
| :--- | :--- | :--- | :--- |
| **CUDA 算子阶梯** (`RMSNorm`, `QK-Norm+RoPE`, `HGEMM` V0→V5 vs `cuBLAS`) | [`kernels/README.md`](kernels/README.md) | ✅ Roofline / config / schema | ✅ **RTX 5090** (`WMMA 160.18 TFLOPS` / `72% cuBLAS`) |
| **Attention & Triton 对照** (`FlashAttention-2 Online Softmax`, `Triton RMSNorm/Softmax`) | [`kernels/flash_attn/`](kernels/flash_attn/README.md) · [`kernels/triton_ops/`](kernels/triton_ops/README.md) | ✅ Python syntax & graceful fallback | ✅ **RTX 5090** (`Triton Softmax 1641.05 GB/s`, `91.6%` peak) |
| **Shanghai QiaTai · vLLM Serving & APC** (`Qwen2.5-7B`, 并发 `1–32`, `Goodput`, `ITL P99`) + **`KsanaLLM` 对比** | [`serving_bench/`](serving_bench/README.md) · [`docs/serving_vllm_vs_ksanallm.md`](docs/serving_vllm_vs_ksanallm.md) | ✅ `py_compile` & doc audit | ✅ **RTX 5090** (`load_format=dummy`: `1692.2 tok/s`, `APC 4.59×`) |
| **2026 VLM 拆解** (`Qwen3-VL-8B`: text vs 1/4/hi-res image, NVTX) | [`serving_bench/bench_vlm_breakdown.py`](serving_bench/bench_vlm_breakdown.py) | ✅ `py_compile` | ✅ **RTX 5090** (`load_format=dummy`: `13→805` tokens) |
| **MetaX C550 · 双后端 LLaMA2 推理框架** (`Add/RMSNorm/MatVec/RoPE/SwiGLU/MHA/KV Cache/Argmax 消融`) | [`engine/`](engine/README.md) · [`04_run_metax_c550.sh`](scripts/04_run_metax_c550.sh) | ✅ `test_engine_cpu` (MHA/GQA, KV OOM, NaN, RoPE pos=0) | ✅ **MetaX C550** (`CPU/GPU 4.17e-7`, `Argmax 1.37×`, `FA2 wave64`, `mcTracer` 5 traces, `Triton 11.68×`, `mcBLAS 271.38 TFLOPS`) |
| **AscendC `Softplus`** (`Host tiling`, `32B`, `Tail Block`, `TPipe/TQue` 双缓冲, `DataCopyPad`, `AclNN`) | [`kernels/ascendc_softplus/`](kernels/ascendc_softplus/README.md) | ✅ 36 tiling + 6 fail-closed + `naive_exp` overflow | ✅ **Ascend 910B2C** (`safe_b2` vs `torch_npu` **`11.4×`/`5.16×`**, `b1→b2` **`1.40×` L2 / `1.00×` HBM `1262 GB/s`**, full `msprof`) · 310B `Pending` |
| **100 专业词封口校验** | [`scripts/check_terms_contract.py`](scripts/check_terms_contract.py) | ✅ 100/100 unique & path-checked | N/A |

---

## Measured Highlights (`NVIDIA GeForce RTX 5090`, 32 GB GDDR7, CUDA 13.0, vLLM 0.32.0)

> Full deduplicated tables, Roofline sanity checks, and environment snapshot: [`results/REPORT.md`](results/REPORT.md) · [`benchmarks/env_nvidia_geforce_rtx_5090.json`](benchmarks/env_nvidia_geforce_rtx_5090.json)  
> **Transparency notes**:
> - vLLM runs use `--load-format dummy` (systems/scheduling/KV-pool/APC benchmarks; not generation quality).
> - In `qwen3_vl_8b_breakdown.json`, `peak_torch_mem_mb=0.0` because vLLM V1 isolates GPU memory inside the `EngineCore` subprocess (`17.1 + 2.62 + 0.18 + 8.53 = 28.43 GiB` per server log).
> - `flash_attn_fwd_bench` is a non-Tensor-Core educational Online Softmax baseline (validating elimination of `O(N²)` HBM score materialization, not production FlashAttention throughput).
> - `ncu` / `nsys` were not installed in this cloud container image.

| Benchmark | Config / Shape | Measured Result | Engineering Note |
| :--- | :--- | :--- | :--- |
| **`RMSNorm` (`v3_vec_warp`)** | `2048×8192` FP16 / FP32 | FP16: `0.0152 ms` (`4424.61 GB/s`) · FP32: `0.0757 ms` (**`1774.63 GB/s`**) | **96 MB L2 cache cliff**: 32 MB FP16 fits in L2 (`4.4 TB/s`); 64 MB FP32 spills to GDDR7 (`99.1%` of `1792 GB/s`) |
| **`QK-Norm + RoPE` fused** | `s2048_q32_kv8_d128` FP16 | `0.0805 → 0.0393 ms` (**`2.05×`**, `1094.44 GB/s`) | Decode `s1/s32` speedup: `4.09×` / `4.05×` |
| **`HGEMM` ladder vs `cuBLAS`** | `4096³` FP16→FP32 acc | `v1`: `6.52` → `v2`: `36.77` → `v3`: `43.96` → **`v4 WMMA`: `160.18 TFLOPS` (`0.723×`, err `0.00`)** → `v5`: `221.38 TFLOPS` | `8192³` `cuBLAS`: `224.60 TFLOPS` |
| **`FlashAttention-2` (teaching)** | `bh16, s2048, d128` FP16 | `3.7383 → 3.5464 ms` (**`1.05×`**, err `1.22e-4`) | Online Softmax, no `O(N²)` HBM score matrix |
| **`Triton` vs PyTorch** | `2048×4096` FP16 | `rmsnorm`: `1529.19 GB/s` (`6.44×`) · `softmax`: **`1641.05 GB/s`** (`91.6%` peak, `1.68×`) | Same-GPU PyTorch eager baseline |
| **GPU Argmax + buffer reuse** | `vocab=32000` | `0.0461 → 0.0363 ms/step` (**`1.27×`**) | Eliminates per-step `malloc` + full D2H |
| **`vLLM Qwen2.5-7B` (`dummy`)** | `conc 1→32`, `512/128`, `0` fail | `102.4 → 1692.2 tok/s` · `TTFT P50`: `46.1 → 389.1 ms` | `conc=1` MBU `~85.7%`; **`conc=16` tail-latency knee**: `ITL P99` jumps `10.68 → 108.74 ms` |
| **`vLLM APC` (`dummy`)** | `2048 tok`, `block=16`, `0` fail | `0%`: `-0.6%` (`1.01×`) · `50%`: **`-43.9%`** · `80%`: **`-68.1%`** · `90%`: **`-78.2%` (`4.59×`)** | Exact block-aligned token IDs & clean negative control |
| **`Qwen3-VL-8B` (`dummy`)** | `text` / `1×448` / `4×448` / `1×896` | `prompt_tokens`: `13 → 211 → 805 / 799` · `prefill+ViT`: `16.51 → 22.95 ms` | Deterministic local synthetic PNGs |

<p align="center">
  <img src="results/figs/roofline_measured.png" width="49%" alt="Measured Roofline (RTX 5090)" />
  <img src="results/figs/hgemm_ladder.png" width="49%" alt="HGEMM Optimization Ladder (RTX 5090)" />
</p>
<p align="center">
  <img src="results/figs/vllm_concurrency.png" width="49%" alt="vLLM Qwen2.5-7B Concurrency Sweep" />
  <img src="results/figs/vllm_apc_ttft.png" width="49%" alt="vLLM APC TTFT Reduction" />
</p>

---

## Standalone MetaX C550 Results (`64 GB HBM2e`, `450W`, `MACA 3.9.0.31`, `xcore1002`, `warp=64`)

> Kept **strictly separate** from RTX 5090 tables: [`results/c550/REPORT.md`](results/c550/REPORT.md) · [**`results/c550/PROFILING_REPORT.md`**](results/c550/PROFILING_REPORT.md) · [`benchmarks_c550_v2/`](benchmarks_c550_v2/) · [`benchmarks_c550/env_metax_c550.json`](benchmarks_c550/env_metax_c550.json)  
> Roofline sanity warnings: **`0`**. `hgemm_v4_wmma_tc` (32-lane CUDA intrinsics) is intentionally skipped on `warpSize=64`; **`flash_attn_c550`** is now fixed for native `wave64` (`max_abs=1.22e-04`). Full `mcTracer -t api,stream` (`3.9.0.31-38e0075`, 5 Chrome traces / `12,149` events), `cold-L2`, negative controls (`v2_nopad`, `v3_uint4`, `fa2 v1_pad8`), `opt_pinned_async`, and `Triton 3.6.0` + `torch.profiler` are all completed in `benchmarks_c550_v2/`. `vllm_metax 0.30.0` was detected cleanly in `/opt/conda/bin/python3` after locating `/opt/maca-3.9.0/ompi/lib` (serving sweep still `Pending Hardware`).

| Benchmark (MetaX C550 Only) | Config / Shape | Measured Result | Engineering Note |
| :--- | :--- | :--- | :--- |
| **Dual-Backend LLaMA2 (`CPU vs GPU`)** | `2L, h=128, q/kv=4/2` FP32 | `max_abs_logits = 4.172e-07`, **`tokens_match = YES`** | Pure `__shared__` tree reduction (no `warp=32` assumption) |
| **GPU Argmax 3-tier ablation** | `vocab=32000, steps=256` | `0.1122 → 0.0857 (1.31×) →` **`0.0818 ms/step` (`1.37×`)** | `naive` → `pageable_opt` → `opt_pinned_async` (`tok_match=YES`) |
| **`RMSNorm` (`wave64`, hot vs cold L2)** | `2048×4096` / `2048×8192` | `2048×4096 FP16`: hot `725.9` → cold `671.9 GB/s` (`-7.4%`) · `2048×8192 FP32`: hot `884.1` → cold `873.4 GB/s` (`-1.2%`) | Native 64-lane shuffle + 128-bit `uint4/float4`; `128×3075` tail OK |
| **`QK-Norm + RoPE` fused (`wave64`)** | `s1`..`s2048` FP16 | Hot `s1`: **`4.45×`** / Cold `s1`: **`2.17×`** · Cold `s2048`: **`1.84×`** (`345.7 GB/s`) | Register-resident `(t, t+64)` pair per lane |
| **`HGEMM` ladder + negative controls** | `4096³` FP16→FP32 acc | `v1`: `2.45` → `v2_nopad`: `6.64` (`-4.2%`) → `v2`: `6.92` → **`v3 uint2`: `10.28 TFLOPS`** (`v3_uint4`: `10.21`, `-0.6%`) → **`v5 mcBLAS`: `271.11–271.38 TFLOPS`** | `96.9%` of C550 `280 TFLOPS` nominal dense peak |
| **`FlashAttn2` (`wave64`) + `pad8` neg** | `bh16, s137..2048, d128` | `s137`: **`1.81×`** · `s1024`: **`1.13×`** (`pad8` **`-8.0%`**) · `s2048`: **`1.09×`** (`pad8` `-8.4%`) | `max_abs=1.22e-04`; `+8` padding regresses occupancy |
| **`Triton 3.6.0` & `mcTracer`** | `2048×4096 FP16` / 5 traces | `triton_rmsnorm`: **`1120.2 GB/s` (`11.68×`)** · `triton_softmax`: **`1108.1 GB/s` (`1.32×`)** · `mcTracer` `12,149` events | `torch.profiler` captured `mcblas__Mck_hgemm_nn_128x128x128_8m1n8k_256t_4stage_...` (`325.1 us`) |

<p align="center">
  <img src="results/c550/figs/roofline_measured.png" width="49%" alt="MetaX C550 Measured Roofline" />
  <img src="results/c550/figs/hgemm_ladder.png" width="49%" alt="MetaX C550 HGEMM Ladder" />
</p>

---

## Standalone Ascend 910B2C Results (`64 GB HBM2e`, `L2=192 MB`, `CANN 9.2.1`, `NOT Ascend 310B`)

> Kept **strictly separate** from RTX 5090 and MetaX C550: [**`results/ascend/REPORT.md`**](results/ascend/REPORT.md) · [`benchmarks_ascend_v2/`](benchmarks_ascend_v2/) · [`benchmarks_ascend/env_ascend_910b2c.json`](benchmarks_ascend/env_ascend_910b2c.json)  
> **Hardware honesty note**: Ascend 910B2C is a data-center HBM2e NPU (`vector_core_num=48`, `L2=192 MB`), **NOT** the edge `Ascend 310B (Atlas 200I DK A2, LPDDR4X 25.6–51.2 GB/s)` board (`Ascend 310B` remains **`Pending Hardware`**).  
>
> **Narrative flow (`故障排障 → 异常破案 → 双缓冲验证 → 溢出负例 → 冷 L2 真 HBM`)**:
> 1. **Historical bring-up failure → fix**: Old `AddConfig("ascend310b")` triggered `st=161001` on `910B2C`, and `CANN 9.2.1` `msopgen` emitted `"ascend910"` in `CMakePresets.json`. Fixed with dual-SoC config, `template` keywords, 32B POD tiling read, and portable IEEE-754 `fp16` conversion ([`scripts/06_profile_ascend_910b.sh`](scripts/06_profile_ascend_910b.sh)).
> 2. **Root cause of official `torch_npu` `16M FP16` being slower than `FP32`**: `msprof` + `torch_npu.profiler` confirm **zero separate `Cast` op** — single fused `SoftplusV2` is **86.7% Vector-bound** (`240.65 us` FP16 vs `232.70 us` FP32; `MTE2/3 = 6.6%–8.5%`).
> 3. **Double Buffer (`safe_b1 → safe_b2`) @ `16M` (L2-resident)**: FP16 `29.36 → 24.50 us` (**`1.20×`**, `aiv_vec_ratio 66.8%→85.3%`, `ub_read_bw 148.42→171.10 GB/s`); FP32 `45.28 → 32.24 us` (**`1.40×`**, `aiv_vec_ratio 59.4%→88.1%`). Negative control `naive_exp` (no clamp) runs faster (`20.54/24.86 us`) but overflows to `Inf/NaN` (**`nonfinite=1`** across all 6 shapes).
> 4. **Precision caveat**: `safe_b1`/`safe_b2` have **`nonfinite=0`** everywhere; FP32 `max_abs=4.925e-07`, FP16 **`max_abs=4.036e-03`** (< official `7.812e-03`), while FP16 `max_rel=1.000e+00` is solely due to underflow to `0.0` at `x=-10` (`softplus(-10)=4.54e-5`).
> 5. **Hot-L2 illusion → Cold-HBM wall (`64M/128M`, `256 MB` flush outside event window)**: `16M` (`64–128 MB < 192 MB L2`) yields inflated cache bandwidth (`2447/3804 GB/s` — **do NOT cite as HBM**). At `128M`, `safe_b1`/`safe_b2` both converge squarely onto real HBM (**`1247–1267 GB/s`**, `b2/b1 ≈ 1.00×`), while `torch_npu` stays pinned at `242 / 494 GB/s` across `16M→128M`.

| Variant (`Ascend 910B2C`, `CANN 9.2.1`) | Dtype | `16M` `msprof` (us) | `aiv_vec` ratio | `64M` Cold-L2 (ms / GB/s) | `128M` Cold-L2 (ms / GB/s) | `max_abs` / `nonfinite` |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `torch_npu` `SoftplusV2` (official) | FP16 | `279.31` | `86.7%` | `1.1112` / `241.58` | `2.2181` / `242.04` | `7.812e-03` / `0` |
| `SoftplusCustom` `safe_b1` (`BUFFER_NUM=1`) | FP16 | `29.36` | `66.8%` | `0.2090` / `1284.42` | `0.4305` / `1247.16` | `4.036e-03` / `0` |
| `SoftplusCustom` `safe_b2` (`BUFFER_NUM=2`) | FP16 | **`24.50`** | **`85.3%`** | **`0.1806`** / **`1486.54`** (`6.15×`) | **`0.4297`** / **`1249.27`** (`5.16×`) | `4.036e-03` / `0` |
| `SoftplusCustom` `naive_exp` (no clamp) | FP16 | `20.54` | `77.3%` | — | — | **`nonfinite=1` (overflow)** |
| `torch_npu` `SoftplusV2` (official) | FP32 | `270.91` | `86.4%` | `1.0915` / `491.86` | `2.1742` / `493.86` | `1.907e-06` / `0` |
| `SoftplusCustom` `safe_b1` (`BUFFER_NUM=1`) | FP32 | `45.28` | `59.4%` | `0.4282` / `1253.66` | `0.8478` / `1266.56` | `4.925e-07` / `0` |
| `SoftplusCustom` `safe_b2` (`BUFFER_NUM=2`) | FP32 | **`32.24`** | **`88.1%`** | **`0.4287`** / **`1252.42`** (`2.55×`) | **`0.8507`** / **`1262.15`** (`2.56×`) | `4.925e-07` / `0` |
| `SoftplusCustom` `naive_exp` (no clamp) | FP32 | `24.86` | `76.4%` | — | — | **`nonfinite=1` (overflow)** |

---

## One-Line Quick Start

- **Local Mac / CPU self-test**: `python3 tests/test_local_mac.py`
- **MetaX C550 (MoArk SSH)**: `bash scripts/04_run_metax_c550.sh`
- **NVIDIA A100 80GB (0-GB dummy mode)**: `bash scripts/run_all_a100.sh`
- **Generate report & Roofline plots from real logs**: `python3 scripts/05_plot_and_report.py`

See [**`GPU_RUNBOOK.md`**](GPU_RUNBOOK.md) for ModelScope no-GPU pre-download, `ncu` permission fallback (`ERR_NVGPUCTRPERM`), `rsync` pull-back, and troubleshooting.
