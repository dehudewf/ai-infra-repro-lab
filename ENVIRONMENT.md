# Environment & Benchmark Audit Rules

> Inherited and extended from [`My_CUDA_Journey/ENVIRONMENT.md`](https://github.com/dehudewf/My_CUDA_Journey/blob/main/ENVIRONMENT.md).  
> Every benchmark published in `results/` MUST be accompanied by an auto-generated `benchmarks/env_<tag>.json` snapshot from `scripts/00_collect_env.py`.

## Snapshot Template

```text
Tag:            (e.g., a100_80gb_20261224 / metax_c500_20261223 / mac_m5_local)
OS / Kernel:
CPU / RAM:
Device:         (GPU/NPU model, memory, nominal HBM/LPDDR bandwidth)
Driver:
SDK:            (CUDA / MXMACA / CANN version)
Compiler:       (nvcc / mxcc / clang++)
Python / Torch:
vLLM / SGLang:
ncu Permission: (OK / ERR_NVGPUCTRPERM)
Git Commit:
```

## Non-Negotiable Benchmark Rules

1. **No orphan numbers**: Always record exact device model, dtype, input shape / prompt & output length, warmup/repeat count, and timing method (`cudaEvent`, `wall_clock`, `msprof`).
2. **Real vs Dummy weights**: vLLM runs using `--load-format dummy` MUST be tagged `load_format=dummy` in every CSV/JSON/README table. They measure systems behavior (memory, scheduling, TTFT/TPOT, APC hit rate), NOT generation quality.
3. **Clean-room attribution**: This repository contains independent open-source re-implementations built on public documentation and standard architectures. It contains **zero** proprietary employer code, weights, or internal metrics.
4. **Hardware honesty**: Modules without physical hardware access (e.g., Ascend 310B NPU when no dev board is attached) are marked **`Pending Hardware`** rather than filled with estimates.
5. **Roofline sanity check**: Every published FLOP/s and GB/s figure is cross-checked against `kernels/common/roofline.py` theoretical ceilings.
