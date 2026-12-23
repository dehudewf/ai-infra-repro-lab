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
| **MetaX C550 · 双后端 LLaMA2 推理框架** (`Add/RMSNorm/MatVec/RoPE/SwiGLU/MHA/KV Cache/Argmax 消融`) | [`engine/`](engine/README.md) · [`04_run_metax_c550.sh`](scripts/04_run_metax_c550.sh) | ✅ `test_engine_cpu` (MHA/GQA, KV OOM, NaN, RoPE pos=0) | ✅ **MetaX C550** (`CPU/GPU 4.17e-7`, `Argmax 1.33×`, `mcBLAS 271.38 TFLOPS`) |
| **AscendC `Softplus`** (`Host tiling`, `32B`, `Tail Block`, `TPipe/TQue` 双缓冲, `DataCopyPad`, `AclNN`) | [`kernels/ascendc_softplus/`](kernels/ascendc_softplus/README.md) | ✅ 36 tiling cases + FP16/FP32 stability + Host C++ compile | 🟡 **Ascend 910B2C** (`torch_npu 491.64 GB/s` + `CANN 9.2.1` Host 编译 100%) · device `.o` & 310B `Pending` |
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

> Kept **strictly separate** from RTX 5090 tables: [`results/c550/REPORT.md`](results/c550/REPORT.md) · [`benchmarks_c550/env_metax_c550.json`](benchmarks_c550/env_metax_c550.json)  
> Roofline sanity warnings: **`0`**. `hgemm_v4_wmma_tc` and `flash_attn` (32-lane CUDA intrinsics) are intentionally skipped on `warpSize=64`. `vllm_metax 0.30.0` was detected cleanly in `/opt/conda/bin/python3` after locating `/opt/maca-3.9.0/ompi/lib`.

| Benchmark (MetaX C550 Only) | Config / Shape | Measured Result | Engineering Note |
| :--- | :--- | :--- | :--- |
| **Dual-Backend LLaMA2 (`CPU vs GPU`)** | `2L, h=128, q/kv=4/2` FP32 | `max_abs_logits = 4.172e-07`, **`tokens_match = YES`** | Pure `__shared__` tree reduction (no `warp=32` assumption) |
| **GPU Argmax + buffer reuse** | `vocab=32000, steps=256` | `0.1034 → 0.0780 ms/step` (**`1.33×`**) | Eliminates per-step `malloc` + full logits D2H |
| **`RMSNorm` (`wave64`, `v0→v3`)** | `2048×8192` FP16 / FP32 | FP16: `8.4866 → 0.0771 ms` (**`870.2 GB/s`, `110.02×`**)<br>FP32: `2.0863 → 0.1457 ms` (**`921.6 GB/s`, `14.32×`**) | Native 64-lane shuffle + 128-bit `uint4/float4`; `128×3075` tail OK |
| **`QK-Norm + RoPE` fused (`wave64`)** | `s1` / `s32` / `s512` / `s2048` / `kv32` FP16 | `s1`: **`4.45×`** · `s32`: **`3.96×`** · `s512`: **`2.04×`** · `s2048`: **`1.92×`** · `kv32`: **`2.40×`** (`420.6 GB/s`) | Register-resident `(t, t+64)` pair per lane |
| **`HGEMM` vs `mcBLAS` (`cu-bridge`)** | `4096³` FP16→FP32 acc | `v1`: `2.45` → `v2`: `6.92` → `v3`: **`10.28 TFLOPS`** (`4.2× vs v1`) → **`v5 mcBLAS`: `271.38 TFLOPS`** | `96.9%` of C550 `280 TFLOPS` nominal dense peak; `256³` CPU ref `max_abs=1.94e-3` |

<p align="center">
  <img src="results/c550/figs/roofline_measured.png" width="49%" alt="MetaX C550 Measured Roofline" />
  <img src="results/c550/figs/hgemm_ladder.png" width="49%" alt="MetaX C550 HGEMM Ladder" />
</p>

---

## Standalone Ascend 910B2C Verification (`64 GB HBM2e`, `CANN 9.2.1`, `NOT Ascend 310B`)

> Kept **strictly separate** from RTX 5090 and MetaX C550: [`benchmarks_ascend/env_ascend_910b2c.json`](benchmarks_ascend/env_ascend_910b2c.json) · [`benchmarks_ascend/ascend_raw/torch_npu_softplus.csv`](benchmarks_ascend/ascend_raw/torch_npu_softplus.csv)  
> **Hardware honesty note**: Ascend 910B2C is a data-center HBM2e NPU (`cube_core_num=24`, `vector_core_num=48`, `L2=192MB`), **NOT** the edge `Ascend 310B (Atlas 200I DK A2, LPDDR4X 25.6–51.2 GB/s)` board.  
> **Status transparency**:
> - ✅ `torch_npu 2.10.0.post7` `F.softplus` baseline (`FP16` + `FP32`, 6 shapes incl. `100003` odd tail) measured on real NPU via `torch.npu.Event`.
> - ✅ `msopgen` + `CANN 9.2.1` Host libraries (`libcust_opapi.so`, `libcust_opsproto_rt2.0.so`, `libcust_opmaster_rt2.0.so`, `aclnn_softplus_custom.h`) built cleanly to `100%`.
> - ⏳ Custom device kernel `.o` binary (`binary/ascend910b` target) was not yet built before session ended (`aclnnSoftplusCustomGetWorkspaceSize` returned `161001`); `Ascend 310B` remains `Pending Hardware`.

| `torch_npu` Softplus (`Ascend 910B2C`, `CANN 9.2.1`) | `n` | Latency (ms) | Effective BW (GB/s) | Max Abs Err |
| :--- | ---: | ---: | ---: | ---: |
| `fp16` | `1,048,576` | `0.0200` | `209.25` | `7.81e-03` |
| `fp16` | `4,194,304` | `0.0718` | `233.52` | `7.81e-03` |
| `fp16` | `16,777,216` | `0.2805` | `239.26` | `7.81e-03` |
| `fp16` (odd tail) | `100,003` | `0.0051` | `78.46` | `7.81e-03` |
| `fp32` | `1,048,576` | `0.0194` | `431.42` | `1.91e-06` |
| `fp32` | `4,194,304` | `0.0697` | `481.10` | `1.91e-06` |
| `fp32` | `16,777,216` | `0.2730` | **`491.64`** | `1.91e-06` |
| `fp32` (odd tail) | `100,003` | `0.0073` | `110.32` | `1.91e-06` |

---

## One-Line Quick Start

- **Local Mac / CPU self-test**: `python3 tests/test_local_mac.py`
- **MetaX C550 (MoArk SSH)**: `bash scripts/04_run_metax_c550.sh`
- **NVIDIA A100 80GB (0-GB dummy mode)**: `bash scripts/run_all_a100.sh`
- **Generate report & Roofline plots from real logs**: `python3 scripts/05_plot_and_report.py`

See [**`GPU_RUNBOOK.md`**](GPU_RUNBOOK.md) for ModelScope no-GPU pre-download, `ncu` permission fallback (`ERR_NVGPUCTRPERM`), `rsync` pull-back, and troubleshooting.
