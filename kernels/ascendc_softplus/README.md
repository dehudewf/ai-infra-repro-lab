# `kernels/ascendc_softplus/` · AscendC `Softplus` Custom Operator (Ascend 310B)

Clean-room full-stack AscendC operator matching the **Atlas 200I DK A2 (Ascend 310B)** project design:
- `op_host/softplus_tiling.h` & `softplus_custom.cpp` — OpDef registration, shape/dtype inference, UB budget (`80%` headroom), **32B alignment** (`16` FP16 / `8` FP32 elements), multi-core split & tail block sizing.
- `op_kernel/softplus_custom.cpp` — `TPipe`/`TQue` 3-stage pipeline (`CopyIn` / `Compute` / `CopyOut`) with `BUFFER_NUM=1|2` switch, `DataCopyPad` unaligned tail write, numerically stable `softplus(x) = max(x, ln(1 + exp(min(x, thresh))))`.
- `op_runner/aclnn_runner.cpp` — Two-stage **AclNN** host dispatch (`GetWorkspaceSize` → `Execute`).
- `tests/test_softplus_tiling_and_ref.py` — Runs on ANY CPU (Mac M5 included): validates **36 tiling invariant cases** + FP32/FP16 overflow stability across `[-100, +100]`.

> **Hardware Status**:
> - **CPU** tiling & numerical tests verified (`36` valid + `6` fail-closed rejections + `naive_exp` FP16 overflow repro).
> - **Ascend 910B2C (`CANN 9.2.1`, `64 GB HBM2e`, `L2=192 MB`) — VERIFIED**: Full custom `SoftplusCustom` (`safe_b1`/`safe_b2`/`naive_exp`) compiled, installed, and profiled with `msprof` (`PipeUtilization`/`Memory`/`MemoryUB`) + `torch_npu.profiler` + `256 MB` cold-L2 (`64M`/`128M`). See [`results/ascend/REPORT.md`](../../results/ascend/REPORT.md).
> - **Ascend 310B (`Atlas 200I DK A2`)**: remains **`Pending Hardware`** (theoretical LPDDR4X peak `25.6–51.2 GB/s`, Double Buffer speedup capped at `≤ 2.0×`).
