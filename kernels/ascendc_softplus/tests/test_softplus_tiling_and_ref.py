"""CPU-runnable unit tests for AscendC Softplus tiling invariants & numerical stability.

Mirrors `op_host/softplus_custom.cpp::ComputeSoftplusTiling` and `op_kernel/softplus_custom.cpp`.
Does NOT claim NPU latency or bandwidth (physical Atlas 200I DK A2 / Ascend 310B required).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class SoftplusTilingData:
    total_length: int
    dtype_bytes: int
    used_core_num: int
    block_length: int
    last_core_length: int
    tile_length: int
    buffer_num: int
    ub_budget_bytes: int


def compute_softplus_tiling(
    total_elems: int,
    dtype_bytes: int,
    core_num: int = 8,
    ub_size_bytes: int = 192 * 1024,
    buffer_num: int = 2,
) -> SoftplusTilingData:
    if total_elems <= 0 or total_elems > 0xFFFFFFFF or dtype_bytes not in (2, 4) or core_num <= 0 or ub_size_bytes <= 0:
        return SoftplusTilingData(0, dtype_bytes, 0, 0, 0, 0, buffer_num, 0)
    align_bytes = 32
    align_elems = align_bytes // dtype_bytes
    buffer_num = 2 if buffer_num == 2 else 1
    usable_ub = (ub_size_bytes * 4) // 5
    slot_count = (2 * buffer_num) + 1
    if usable_ub < slot_count * align_bytes:
        return SoftplusTilingData(0, dtype_bytes, 0, 0, 0, 0, buffer_num, 0)
    raw_tile_elems = usable_ub // (slot_count * dtype_bytes)
    tile_elems = max(align_elems, (raw_tile_elems // align_elems) * align_elems)

    total_aligned_blocks = (total_elems + align_elems - 1) // align_elems
    active_cores = max(1, min(core_num, total_aligned_blocks))
    blocks_per_core = (total_aligned_blocks + active_cores - 1) // active_cores
    block_elems = blocks_per_core * align_elems

    used_core_num = (total_elems + block_elems - 1) // block_elems
    assigned_former = (used_core_num - 1) * block_elems if used_core_num > 1 else 0
    last_core_length = max(0, total_elems - assigned_former)
    aligned_block = ((block_elems + align_elems - 1) // align_elems) * align_elems
    return SoftplusTilingData(
        total_length=total_elems,
        dtype_bytes=dtype_bytes,
        used_core_num=used_core_num,
        block_length=block_elems,
        last_core_length=last_core_length,
        tile_length=min(tile_elems, aligned_block),
        buffer_num=buffer_num,
        ub_budget_bytes=usable_ub,
    )


def kernel_softplus_sim(x: torch.Tensor, thresh: float) -> torch.Tensor:
    clamped = torch.minimum(x, torch.tensor(thresh, dtype=x.dtype))
    approx = torch.log(torch.exp(clamped) + 1.0)
    return torch.maximum(x, approx)


def run_tests() -> None:
    shapes = [1, 7, 16, 31, 32, 1023, 4096, 1_000_000, 1_000_003]
    for dtype_bytes in (2, 4):
        align_elems = 32 // dtype_bytes
        for buf_num in (1, 2):
            for n in shapes:
                t = compute_softplus_tiling(n, dtype_bytes, core_num=8, ub_size_bytes=192 * 1024, buffer_num=buf_num)
                assert t.used_core_num >= 1
                assert t.block_length % align_elems == 0, f"Unaligned block_length: {t}"
                assert t.tile_length % align_elems == 0, f"Unaligned tile_length: {t}"
                total_covered = (t.used_core_num - 1) * t.block_length + t.last_core_length
                assert total_covered == n, f"Coverage mismatch: {total_covered} != {n} ({t})"
                ub_used = t.tile_length * dtype_bytes * (2 * buf_num + 1)
                assert ub_used <= t.ub_budget_bytes, f"UB overflow: {ub_used} > {t.ub_budget_bytes}"

    # Verify numerical stability across extreme boundaries (FP32 & FP16).
    vals = [-100.0, -20.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0, 15.0, 20.0, 50.0, 100.0]
    x_f32 = torch.tensor(vals, dtype=torch.float32)
    ref_f32 = torch.tensor([v if v > 30 else math.log1p(math.exp(v)) for v in vals], dtype=torch.float32)
    got_f32 = kernel_softplus_sim(x_f32, thresh=20.0)
    err_f32 = (got_f32 - ref_f32).abs().max().item()
    assert torch.isfinite(got_f32).all() and err_f32 < 1e-6, f"FP32 error too high: {err_f32}"

    x_f16 = x_f32.half()
    got_f16 = kernel_softplus_sim(x_f16, thresh=10.0)
    err_f16 = (got_f16.float() - ref_f32).abs().max().item()
    assert torch.isfinite(got_f16).all() and err_f16 < 2e-2, f"FP16 error too high: {err_f16}"

    # Negative control: unclamped naive exp(x) MUST overflow FP16 to Inf for x >= 15.
    naive_f16 = torch.log(torch.exp(x_f16) + 1.0)
    overflow_count = int((~torch.isfinite(naive_f16)).sum().item())
    assert overflow_count > 0, "Expected unclamped FP16 exp() to overflow on extreme inputs!"

    # Print 1M-element theoretical Ascend 310B LPDDR4X transfer times (sanity reference only)
    for bad in (
        compute_softplus_tiling(0, 2, 8, 192 * 1024, 2),
        compute_softplus_tiling(-1, 2, 8, 192 * 1024, 2),
        compute_softplus_tiling(2 ** 32, 2, 8, 192 * 1024, 2),
        compute_softplus_tiling(64, 3, 8, 192 * 1024, 2),
        compute_softplus_tiling(64, 2, 0, 192 * 1024, 2),
        compute_softplus_tiling(64, 2, 8, 64, 2),
    ):
        assert bad.used_core_num == 0 and bad.tile_length == 0, f"Expected fail-closed tiling: {bad}"

    print(f"[PASS] AscendC tiling invariants: {len(shapes) * 4} valid + 6 boundary rejections OK")
    print(f"[PASS] Softplus numerical stability: FP32 max_abs={err_f32:.2e}, FP16 max_abs={err_f16:.2e}")
    print(f"[PASS] Negative control (naive unclamped FP16 exp): {overflow_count}/12 extreme values overflowed to Inf/NaN")
    print("[INFO] NPU hardware execution: Pending Hardware (requires Atlas 200I DK A2 / Ascend 310B)")


if __name__ == "__main__":
    run_tests()
