# `engine/` · C++17 Dual-Backend Mini LLaMA2 Decoder

Clean-room re-implementation mirroring the **MetaX C500 LLaMA/LLaMA2 bring-up internship** architecture.

## What It Implements
- Full **N-layer Transformer Decoder** (`Embedding → RMSNorm → QKV → RoPE → Causal MHA/GQA + KV Cache → O-Proj → Residual → RMSNorm → SwiGLU FFN → Residual → Final RMSNorm → LM Head → Argmax`).
- Unified **`IBackend` contract** (`include/backend.hpp`) with:
  - `src/cpu_backend.cpp` — Golden FP32 reference (runs on Mac M5 / Linux, tested by `tests/test_engine_cpu.cpp`).
  - `src/gpu_backend.cu` — Real GPU kernels for **all** operators above + CUDA/MXMACA shim (`include/backend_compat.hpp`).
- **KV Cache Pool** (`include/kv_cache.hpp`): tracks paged-block metadata (`block_size=16`, `free_blocks`/`allocated_blocks`, `utilization()`), returns `ErrorCode::OOM_DEVICE` on overflow.
- **Ablation benchmark** (`run_gpu_argmax_ablation`): isolates per-step `cudaMalloc/cudaFree + full logits D2H + CPU argmax` vs **reused device token buffer + GPU argmax + 4-byte D2H**.

## Honesty Note on Memory Residency
In `--backend verify` mode, `GpuBackend` mirrors per-op buffers across host pointers so every layer matches the CPU Golden reference line-by-line with zero ambiguity. Isolated decode-loop sync overhead is benchmarked separately via `run_gpu_argmax_ablation` (where logits stay GPU-resident).
