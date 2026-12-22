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
| **MetaX C500 · 双后端 LLaMA2 推理框架** (`Add/RMSNorm/MatVec/RoPE/SwiGLU/MHA/KV Cache/Argmax 消融`) | [`engine/`](engine/README.md) · [`04_run_metax_c500.sh`](scripts/04_run_metax_c500.sh) | ✅ `test_engine_cpu` (MHA/GQA, KV OOM, NaN, RoPE pos=0) | `Pending Hardware` (C500 SSH / A100) |
| **CUDA 算子阶梯** (`RMSNorm`, `QK-Norm+RoPE`, `HGEMM` V0→V5 vs `cuBLAS`) | [`kernels/README.md`](kernels/README.md) | ✅ Roofline / config / schema | `Pending Hardware` (A100 80GB) |
| **Attention & Triton 对照** (`FlashAttention-2 Online Softmax`, `Triton RMSNorm/Softmax`) | [`kernels/flash_attn/`](kernels/flash_attn/README.md) · [`kernels/triton_ops/`](kernels/triton_ops/README.md) | ✅ Python syntax & graceful fallback | `Pending Hardware` (A100 80GB) |
| **Shanghai QiaTai · vLLM Serving & APC** (`Qwen2.5-7B`, 并发 `1–32`, `Goodput`, `ITL P99`) + **`KsanaLLM` 对比** | [`serving_bench/`](serving_bench/README.md) · [`docs/serving_vllm_vs_ksanallm.md`](docs/serving_vllm_vs_ksanallm.md) | ✅ `py_compile` & doc audit | `Pending Hardware` (A100 80GB) |
| **2026 VLM 拆解** (`Qwen3-VL-8B`: text vs 1/4/hi-res image, NVTX) | [`serving_bench/bench_vlm_breakdown.py`](serving_bench/bench_vlm_breakdown.py) | ✅ `py_compile` | `Pending Hardware` (A100 80GB) |
| **AscendC `Softplus`** (`Host tiling`, `32B`, `Tail Block`, `TPipe/TQue` 双缓冲, `DataCopyPad`, `AclNN`) | [`kernels/ascendc_softplus/`](kernels/ascendc_softplus/README.md) | ✅ 36 tiling cases + FP16/FP32 stability + Host C++ compile | `Pending Hardware` (Ascend 310B) |
| **100 专业词封口校验** | [`scripts/check_terms_contract.py`](scripts/check_terms_contract.py) | ✅ 100/100 unique & path-checked | N/A |

---

## One-Line Quick Start

- **Local Mac / CPU self-test**: `python3 tests/test_local_mac.py`
- **MetaX C500 (MoArk SSH)**: `bash scripts/04_run_metax_c500.sh`
- **NVIDIA A100 80GB (0-GB dummy mode)**: `bash scripts/run_all_a100.sh`
- **Generate report & Roofline plots from real logs**: `python3 scripts/05_plot_and_report.py`

See [**`GPU_RUNBOOK.md`**](GPU_RUNBOOK.md) for ModelScope no-GPU pre-download, `ncu` permission fallback (`ERR_NVGPUCTRPERM`), `rsync` pull-back, and troubleshooting.
