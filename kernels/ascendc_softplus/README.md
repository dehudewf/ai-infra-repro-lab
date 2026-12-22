# `kernels/ascendc_softplus/` · AscendC `Softplus` Custom Operator (Ascend 310B)

Clean-room full-stack AscendC operator matching the **Atlas 200I DK A2 (Ascend 310B)** project design:
- `op_host/softplus_tiling.h` & `softplus_custom.cpp` — OpDef registration, shape/dtype inference, UB budget (`80%` headroom), **32B alignment** (`16` FP16 / `8` FP32 elements), multi-core split & tail block sizing.
- `op_kernel/softplus_custom.cpp` — `TPipe`/`TQue` 3-stage pipeline (`CopyIn` / `Compute` / `CopyOut`) with `BUFFER_NUM=1|2` switch, `DataCopyPad` unaligned tail write, numerically stable `softplus(x) = max(x, ln(1 + exp(min(x, thresh))))`.
- `op_runner/aclnn_runner.cpp` — Two-stage **AclNN** host dispatch (`GetWorkspaceSize` → `Execute`).
- `tests/test_softplus_tiling_and_ref.py` — Runs on ANY CPU (Mac M5 included): validates **36 tiling invariant cases** + FP32/FP16 overflow stability across `[-100, +100]`.

> **Hardware Status**: CPU tiling & numerical tests verified. Physical NPU `msprof op` latency/bandwidth and double-buffer speedup are marked **`Pending Hardware`** (requires physical Atlas 200I DK A2 / Ascend 310B; theoretical LPDDR4X peak is `25.6–51.2 GB/s`, Double Buffer speedup is mathematically capped at `≤ 2.0×`).
