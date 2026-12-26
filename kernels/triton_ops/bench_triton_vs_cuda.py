"""Triton vs PyTorch eager (and optional compiled CUDA baseline reference) for RMSNorm & Softmax.

Gracefully exits 0 on non-CUDA hosts (e.g., Apple M5 local verification) with clear message.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--only-once", action="store_true",
                    help="Launch each Triton kernel once (no do_bench/ref ops) for fast ncu profiling.")
    ap.add_argument("--ext-csv", default="")
    args = ap.parse_args()

    try:
        import torch
        import triton
        import triton.language as tl
    except Exception as exc:
        print(f"[INFO] Triton/Torch unavailable on this host ({exc}); skipping Triton benchmark.")
        return

    if not torch.cuda.is_available():
        print("[INFO] CUDA GPU not available; skipping Triton GPU benchmark.")
        return

    @triton.jit
    def rmsnorm_fwd_kernel(X, W, Y, stride, N: tl.constexpr, eps, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        inv = tl.rsqrt(var + eps)
        y = x * inv * w
        tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def softmax_fwd_kernel(X, Y, stride, N: tl.constexpr, BLOCK_N: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(X + row * stride + cols, mask=mask, other=-float("inf")).to(tl.float32)
        x = x - tl.max(x, axis=0)
        ex = tl.exp(x)
        y = ex / tl.sum(ex, axis=0)
        tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)

    rows, hidden = args.rows, args.hidden
    if not (1 <= rows <= 1048576 and 1 <= hidden <= 65536):
        print(f"[ARG ERROR] rows={rows}, hidden={hidden} out of safe bounds", file=sys.stderr)
        sys.exit(1)
    block_n = triton.next_power_of_2(hidden)
    if block_n > 65536:
        print(f"[ARG ERROR] BLOCK_N={block_n} exceeds 65536 cap", file=sys.stderr)
        sys.exit(1)
    x = torch.randn((rows, hidden), device="cuda", dtype=torch.float16)
    w = torch.randn((hidden,), device="cuda", dtype=torch.float16)
    y = torch.empty_like(x)

    if args.only_once:
        # Single launch per Triton kernel so Nsight Compute captures exact Roofline/stall metrics fast.
        rmsnorm_fwd_kernel[(rows,)](x, w, y, x.stride(0), N=hidden, eps=1e-6, BLOCK_N=block_n)
        softmax_fwd_kernel[(rows,)](x, y, x.stride(0), N=hidden, BLOCK_N=block_n)
        torch.cuda.synchronize()
        print(f"[Triton only-once] {rows}x{hidden} launched rmsnorm_fwd_kernel & softmax_fwd_kernel")
        return

    # Verify RMSNorm correctness against FP32 reference
    ref_rms = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).half()
    rmsnorm_fwd_kernel[(rows,)](x, w, y, x.stride(0), N=hidden, eps=1e-6, BLOCK_N=block_n)
    if not torch.isfinite(y).all():
        print("[NUMERICAL ERROR] Non-finite output in triton_rmsnorm", file=sys.stderr)
        sys.exit(4)
    max_abs_rms = (y.float() - ref_rms.float()).abs().max().item()

    ref_sm = torch.softmax(x.float(), dim=-1).half()
    softmax_fwd_kernel[(rows,)](x, y, x.stride(0), N=hidden, BLOCK_N=block_n)
    if not torch.isfinite(y).all():
        print("[NUMERICAL ERROR] Non-finite output in triton_softmax", file=sys.stderr)
        sys.exit(4)
    max_abs_sm = (y.float() - ref_sm.float()).abs().max().item()

    def bench_ms(fn) -> float:
        return float(triton.testing.do_bench(fn, warmup=25, rep=100))

    ms_eager_rms = bench_ms(lambda: (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).half())
    ms_triton_rms = bench_ms(lambda: rmsnorm_fwd_kernel[(rows,)](x, w, y, x.stride(0), N=hidden, eps=1e-6, BLOCK_N=block_n))
    bytes_rms = (2 * rows * hidden + hidden) * 2
    gbps_triton_rms = (bytes_rms / 1e9) / (ms_triton_rms / 1e3)

    ms_eager_sm = bench_ms(lambda: torch.softmax(x, dim=-1))
    ms_triton_sm = bench_ms(lambda: softmax_fwd_kernel[(rows,)](x, y, x.stride(0), N=hidden, BLOCK_N=block_n))
    bytes_sm = (2 * rows * hidden) * 2
    gbps_triton_sm = (bytes_sm / 1e9) / (ms_triton_sm / 1e3)

    def safe_cell(val: object) -> str:
        s = str(val)
        return ("'" + s) if s and s[0] in ("=", "+", "-", "@") else s

    gpu = safe_cell(torch.cuda.get_device_name(0).replace(",", ";"))
    print(f"[Triton RMSNorm fp16] {rows}x{hidden}: eager={ms_eager_rms:.4f}ms triton={ms_triton_rms:.4f}ms ({gbps_triton_rms:.1f} GB/s, {ms_eager_rms/ms_triton_rms:.2f}x, max_abs={max_abs_rms:.2e})")
    print(f"[Triton Softmax fp16] {rows}x{hidden}: torch={ms_eager_sm:.4f}ms triton={ms_triton_sm:.4f}ms ({gbps_triton_sm:.1f} GB/s, {ms_eager_sm/ms_triton_sm:.2f}x, max_abs={max_abs_sm:.2e})")

    if args.ext_csv:
        p = Path(args.ext_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_hdr = not p.exists() or p.stat().st_size == 0
        today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        shape = f"{rows}x{hidden}"
        with p.open("a", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            if write_hdr:
                wr.writerow(["date", "gpu", "cuda", "kernel", "dtype", "input_shape", "ms", "gbps", "tflops", "max_abs_err", "max_rel_err", "speedup", "notes"])
            wr.writerow([today, gpu, str(torch.version.cuda), "triton_rmsnorm", "fp16", shape, f"{ms_triton_rms:.6f}", f"{gbps_triton_rms:.2f}", "0", f"{max_abs_rms:.3e}", "0", f"{ms_eager_rms/ms_triton_rms:.3f}", f"vs_torch_eager={ms_eager_rms:.4f}ms"])
            wr.writerow([today, gpu, str(torch.version.cuda), "triton_softmax", "fp16", shape, f"{ms_triton_sm:.6f}", f"{gbps_triton_sm:.2f}", "0", f"{max_abs_sm:.3e}", "0", f"{ms_eager_sm/ms_triton_sm:.3f}", f"vs_torch_softmax={ms_eager_sm:.4f}ms"])


if __name__ == "__main__":
    main()
