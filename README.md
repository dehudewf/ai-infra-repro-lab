# AI Infra Repro Lab

> **Clean-room, single-entry, one-click reproducible benchmark & profiling suite** covering GPU kernels (CUDA / MetaX C500), a C++ LLaMA2-style micro-engine, AscendC custom op tiling/kernel design, and LLM/VLM serving optimization (`vLLM` APC + `Qwen3-VL-8B` modality breakdown).

> **Clean-room & Data Integrity Notice**  
> Employer VMs and proprietary code remain strictly internal. Every file in this repository is independently written from public documentation, papers, and standard architectures so reviewers can inspect real code and reproduce numbers directly.  
> **Zero fabricated numbers**: any target hardware not yet executed is explicitly marked **`Pending Hardware`**. Serving runs using `--load-format dummy` are labeled `load_format=dummy` (systems/scheduling benchmark only, not quality eval).

---

## 30-Second Map: Resume ↔ Source Code ↔ Run Command

| Resume Experience / Project | What This Module Demonstrates | Code Entry | Hardware / Status |
| :--- | :--- | :--- | :--- |
| **CUDA Kernel Ladder** (companion to [`My_CUDA_Journey`](https://github.com/dehudewf/My_CUDA_Journey)) | `RMSNorm` (Naive → SMEM → Warp Shuffle → `float4`/`uint4` 128-bit vec + tail guard); `HGEMM` (Naive → SMEM → 2D Reg Block → Double Buffer Vec → WMMA Tensor Core vs `cuBLAS`) | [`kernels/rmsnorm/`](kernels/rmsnorm/rmsnorm_bench.cu) · [`kernels/hgemm/`](kernels/hgemm/hgemm_bench.cu) | A100 80GB (`Pending Hardware`) |
| **Modern 2025–2026 Fusion** (`Qwen3-8B` QK-Norm + RoPE) | Single-pass register-resident fused per-head QK-Norm + `rotate_half` RoPE vs 4-launch unfused baseline | [`kernels/rope_qknorm/`](kernels/rope_qknorm/rope_qknorm_bench.cu) | A100 80GB (`Pending Hardware`) |
| **MetaX C500 LLaMA2 Bring-up** | C++17 dual-backend op chain (`Add`/`RMSNorm`/`MatVec`/`Embedding`/`RoPE`/`Argmax`) + isolated benchmark for **GPU Argmax + Token Buffer Reuse** + decode cache | [`cpp_infer_micro/`](cpp_infer_micro/src/llama_micro_bench.cpp) · [`scripts/04_run_metax_c500.sh`](scripts/04_run_metax_c500.sh) | CPU Ref Verified on Mac M5; C500/A100 GPU (`Pending Hardware`) |
| **vLLM Serving & Prefix Caching** (`Qwen2.5-7B-Instruct`) | Concurrency `1..32` sweep (`TTFT P50/P95/P99`, `TPOT`, `tok/s`) + non-contaminated **APC** cold-vs-warm hit-rate curve (`0/50/80/90%`, `block_size=16`) | [`serving_bench/bench_offline_and_api.py`](serving_bench/bench_offline_and_api.py) · [`serving_bench/bench_prefix_cache.py`](serving_bench/bench_prefix_cache.py) | A100 80GB (`Pending Hardware`) |
| **2026 VLM Inference Breakdown** (`Qwen3-VL-8B-Instruct`) | Text-only vs 1 image vs 4 images vs hi-res (`896×896`): visual token expansion, Prefill+ViT share, peak memory, NVTX ranges for `nsys` | [`serving_bench/bench_vlm_breakdown.py`](serving_bench/bench_vlm_breakdown.py) | A100 80GB (`Pending Hardware`) |
| **AscendC `Softplus` Custom Op** (Ascend 310B / Atlas 200I DK A2) | Host OpDef/tiling (32B align, UB budget, multi-core tail block) + 3-stage `CopyIn`/`Compute`/`CopyOut` double-buffer kernel + CPU stability tests | [`kernels/ascendc_softplus/`](kernels/ascendc_softplus/op_kernel/softplus_custom.cpp) | Tiling & Numerical Tests Verified; 310B NPU (`Pending Hardware`) |

---

## Quick Start

### 1. Local Self-Test (Mac / CPU — zero GPU cost)
```bash
python3 tests/test_local_mac.py
```

### 2. MetaX C500 (MoArk SSH)
```bash
bash scripts/04_run_metax_c500.sh
```

### 3. NVIDIA A100 80GB (one-click, ~45–75 min)
**Fastest (0 GB weight download for vLLM via `--load-format dummy`):**
```bash
bash scripts/run_all_a100.sh
```

**With real weights (pre-download in NO-GPU mode via ModelScope to avoid burning GPU billing):**
```bash
# In NO-GPU mode:
bash scripts/03_run_vllm_bench.sh --download-only --model-dir /root/autodl-tmp/models
# Switch to A100 80GB:
bash scripts/run_all_a100.sh --real-weights --model-dir /root/autodl-tmp/models
```

---

## Benchmark Schema & Related Links

- CSV log schema inherits [`My_CUDA_Journey/benchmarks/summary.csv`](https://github.com/dehudewf/My_CUDA_Journey/blob/main/benchmarks/summary.csv) (12 columns) plus `benchmarks/summary_extended.csv` for auto-plotting.
- Environment & audit rules: [`ENVIRONMENT.md`](ENVIRONMENT.md)
- Verified Roofline ceilings: [`kernels/common/roofline.py`](kernels/common/roofline.py)
- Technical write-ups & interactive Roofline / Attention labs: [`grape.mobi`](https://grape.mobi)
