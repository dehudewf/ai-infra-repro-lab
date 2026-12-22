"""Generates publication-ready figures & results/REPORT.md from REAL benchmark outputs only.

Never fabricates placeholder performance metrics. Missing sections are explicitly marked
`Pending Hardware` / `Not Yet Run`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels" / "common"))
from roofline import detect_spec  # noqa: E402


def safe_float(val: object, default: float = 0.0) -> tuple[float, bool]:
    if val is None or val == "":
        return default, True
    try:
        x = float(str(val))
    except ValueError:
        return default, False
    return (x, True) if math.isfinite(x) else (default, False)


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sanity_check(rows: list[dict[str, str]]) -> list[str]:
    warnings = []
    for r in rows:
        gpu = r.get("gpu", "")
        gbps, ok_b = safe_float(r.get("gbps"))
        tflops, ok_t = safe_float(r.get("tflops"))
        if not ok_b or not ok_t:
            warnings.append(f"[SANITY WARN] Non-finite/invalid metric in {r.get('kernel')} {r.get('input_shape')}")
            continue
        try:
            spec = detect_spec(gpu)
        except ValueError:
            continue
        if gbps > spec.hbm_gbps * 1.05:
            warnings.append(f"[SANITY WARN] {r['kernel']} {r['input_shape']} {gbps:.1f} GB/s > peak {spec.hbm_gbps:.1f} GB/s (check L2 hit!)")
        if tflops > spec.fp16_tflops * 1.05:
            warnings.append(f"[SANITY WARN] {r['kernel']} {r['input_shape']} {tflops:.2f} TFLOPS > peak {spec.fp16_tflops:.1f} TFLOPS")
    return warnings


def try_plot(ext_rows: list[dict[str, str]], serving_dir: Path, figs_dir: Path) -> list[str]:
    created = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("[INFO] matplotlib unavailable; skipping PNG generation (REPORT.md still generated).")
        return created

    figs_dir.mkdir(parents=True, exist_ok=True)

    # 1. HGEMM ladder on 4096x4096x4096 (or largest square shape)
    hgemm = [r for r in ext_rows if r.get("kernel", "").startswith("hgemm_")]
    if hgemm:
        shapes = sorted(set(r["input_shape"] for r in hgemm))
        pick = "4096x4096x4096" if "4096x4096x4096" in shapes else shapes[-1]
        sub = [r for r in hgemm if r["input_shape"] == pick and safe_float(r.get("tflops"))[1]]
        if sub:
            labels = [r["kernel"].replace("hgemm_", "") for r in sub]
            vals = [safe_float(r["tflops"])[0] for r in sub]
            fig, ax = plt.subplots(figsize=(8, 4.2))
            bars = ax.bar(labels, vals, color=["#64748b", "#3b82f6", "#0ea5e9", "#14b8a6", "#f59e0b", "#10b981"][:len(labels)])
            ax.set_ylabel("TFLOPS (FP16, FP32 acc)")
            ax.set_title(f"HGEMM Optimization Ladder ({pick} | {sub[0]['gpu']})")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
            plt.xticks(rotation=20, ha="right")
            fig.tight_layout()
            p = figs_dir / "hgemm_ladder.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            created.append(p.name)

    # 2. RMSNorm effective bandwidth comparison
    rms = [r for r in ext_rows if r.get("kernel", "").startswith("rmsnorm_") and r.get("dtype") == "fp16"]
    if rms:
        shapes = sorted(set(r["input_shape"] for r in rms))
        pick = "2048x4096" if "2048x4096" in shapes else shapes[-1]
        sub = [r for r in rms if r["input_shape"] == pick and safe_float(r.get("gbps"))[1]]
        if sub:
            labels = [r["kernel"].replace("rmsnorm_", "") for r in sub]
            vals = [safe_float(r["gbps"])[0] for r in sub]
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(labels, vals, color="#3b82f6")
            ax.set_ylabel("Effective HBM Bandwidth (GB/s)")
            ax.set_title(f"RMSNorm FP16 Effective Bandwidth ({pick} | {sub[0]['gpu']})")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
            fig.tight_layout()
            p = figs_dir / "rmsnorm_bw.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            created.append(p.name)

    # 2b. Measured Roofline plot (HGEMM + RMSNorm vs hardware ceiling)
    if ext_rows:
        gpu_name = ext_rows[0].get("gpu", "")
        try:
            spec = detect_spec(gpu_name)
        except ValueError:
            spec = None
        if spec is not None:
            xs_ai = [0.05 * (1.35 ** i) for i in range(38)]
            ys_cap = [spec.roofline_tflops(a, "fp16") for a in xs_ai]
            fig, ax = plt.subplots(figsize=(7.5, 4.4))
            ax.loglog(xs_ai, ys_cap, color="#0f172a", linewidth=2, label=f"{spec.name} FP16 Roofline")
            pts_ai, pts_tf, pts_lbl = [], [], []
            for r in ext_rows:
                k = r.get("kernel", "")
                if k.startswith("hgemm_") and r.get("input_shape") == "4096x4096x4096":
                    val, ok = safe_float(r.get("tflops"))
                    if ok and val > 0:
                        pts_ai.append(4096.0 / 3.0)
                        pts_tf.append(val)
                        pts_lbl.append(k.replace("hgemm_", ""))
                elif k.startswith("rmsnorm_") and r.get("dtype") == "fp16" and r.get("input_shape") == "2048x4096":
                    val, ok = safe_float(r.get("gbps"))
                    if ok and val > 0:
                        ai = 1.25
                        pts_ai.append(ai)
                        pts_tf.append(val * ai / 1000.0)
                        pts_lbl.append(k.replace("rmsnorm_", "rms_"))
            if pts_ai:
                ax.scatter(pts_ai, pts_tf, color="#f59e0b", zorder=5, s=45)
                for a, y, lbl in zip(pts_ai, pts_tf, pts_lbl):
                    ax.annotate(lbl, (a, y), textcoords="offset points", xytext=(5, 3), fontsize=7)
            ax.set_xlabel("Arithmetic Intensity (FLOP / Byte)")
            ax.set_ylabel("Throughput (TFLOP/s)")
            ax.set_title(f"Measured Roofline ({spec.name}, Ridge={spec.ridge_fp16:.1f} FLOP/B)")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend(fontsize=8)
            fig.tight_layout()
            p = figs_dir / "roofline_measured.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            created.append(p.name)

    # 3. vLLM concurrency sweep
    sweep_path = serving_dir / "qwen25_7b_sweep.json"
    if sweep_path.exists():
        data = json.loads(sweep_path.read_text(encoding="utf-8"))
        recs = data.get("records", [])
        if recs:
            xs = [r["concurrency"] for r in recs]
            ys = [r["output_tok_s"] for r in recs]
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(xs, ys, marker="o", linewidth=2, color="#10b981")
            ax.set_xlabel("Concurrency / Batch Size")
            ax.set_ylabel("Output Throughput (tok/s)")
            ax.set_title(f"vLLM Qwen2.5-7B Sweep (load={recs[0]['load_format']} | {recs[0]['gpu_name']})")
            ax.grid(alpha=0.3)
            fig.tight_layout()
            p = figs_dir / "vllm_concurrency.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            created.append(p.name)

    # 4. vLLM APC TTFT comparison
    apc_path = serving_dir / "qwen25_7b_apc.json"
    if apc_path.exists():
        data = json.loads(apc_path.read_text(encoding="utf-8"))
        recs = data.get("records", [])
        if recs:
            labels = [f"{int(r['overlap_ratio']*100)}%" for r in recs]
            cold = [r["cold_ttft_ms"] for r in recs]
            warm = [r["warm_ttft_median_ms"] for r in recs]
            idx = range(len(labels))
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar([i - 0.18 for i in idx], cold, width=0.36, label="Cold #1", color="#94a3b8")
            ax.bar([i + 0.18 for i in idx], warm, width=0.36, label="Warm median", color="#0ea5e9")
            ax.set_xticks(list(idx), labels)
            ax.set_xlabel("Aligned Shared Prefix Ratio")
            ax.set_ylabel("TTFT (ms)")
            ax.set_title(f"vLLM Prefix Caching (load={recs[0]['load_format']} | {recs[0]['gpu_name']})")
            ax.legend()
            fig.tight_layout()
            p = figs_dir / "vllm_apc_ttft.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            created.append(p.name)

    # 5. VLM breakdown
    vlm_path = serving_dir / "qwen3_vl_8b_breakdown.json"
    if vlm_path.exists():
        data = json.loads(vlm_path.read_text(encoding="utf-8"))
        recs = data.get("records", [])
        if recs:
            labels = [r["case"] for r in recs]
            pref = [r["prefill_plus_vit_ms"] for r in recs]
            dec = [r["decode_est_ms"] for r in recs]
            fig, ax = plt.subplots(figsize=(7.5, 4))
            ax.bar(labels, pref, label="Prefill + ViT (ms)", color="#f59e0b")
            ax.bar(labels, dec, bottom=pref, label="Decode est. (ms)", color="#6366f1")
            ax.set_ylabel("Latency (ms)")
            ax.set_title(f"Qwen3-VL-8B Modality Breakdown (load={recs[0]['load_format']} | {recs[0]['gpu_name']})")
            ax.legend()
            fig.tight_layout()
            p = figs_dir / "vlm_breakdown.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            created.append(p.name)

    return created


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks-dir", default="benchmarks")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    bdir = Path(args.benchmarks_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    ext_rows = load_csv_rows(bdir / "summary_extended.csv")
    warnings = sanity_check(ext_rows)
    figs = try_plot(ext_rows, bdir / "serving", odir / "figs")

    lines = [
        "# Benchmark Report (Auto-Generated from Real Logs)",
        "",
        "> Every row below comes directly from files in `benchmarks/`. Missing runs stay marked `Pending Hardware`.",
        "",
    ]
    if warnings:
        lines += ["## Roofline Sanity Warnings", ""] + [f"- {w}" for w in warnings] + [""]

    lines += ["## 1. CUDA / GPU Kernel Results", ""]
    if ext_rows:
        lines.append("| GPU | Kernel | Dtype | Shape | Latency (ms) | BW (GB/s) | TFLOPS | Max Abs Err | Speedup |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for r in ext_rows:
            ms, ok_ms = safe_float(r.get("ms"))
            gbps, ok_b = safe_float(r.get("gbps"))
            tf, ok_t = safe_float(r.get("tflops"))
            err, ok_e = safe_float(r.get("max_abs_err"))
            sp, ok_s = safe_float(r.get("speedup"))
            if not (ok_ms and ok_b and ok_t and ok_e and ok_s):
                lines.append(f"| {r.get('gpu','?')} | `{r.get('kernel','?')}` | {r.get('dtype','?')} | `{r.get('input_shape','?')}` | INVALID | INVALID | INVALID | INVALID | INVALID |")
                continue
            lines.append(
                f"| {r['gpu']} | `{r['kernel']}` | {r['dtype']} | `{r['input_shape']}` | "
                f"{ms:.4f} | {gbps:.1f} | {tf:.2f} | {err:.2e} | {sp:.2f}× |"
            )
    else:
        lines.append("*Pending Hardware — run `scripts/01_run_cuda_bench.sh` on A100 / GPU.*")

    ab_rows = [r for r in ext_rows if r.get("kernel", "").startswith("argmax_")]
    lines += ["", "## 1b. GPU Argmax + Token Buffer Reuse Ablation", ""]
    if ab_rows:
        lines.append("| GPU | Variant | Shape | ms/step | Speedup | Notes |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | :--- |")
        for r in ab_rows:
            ms, ok_m = safe_float(r.get("ms"))
            sp, ok_s = safe_float(r.get("speedup"))
            lines.append(
                f"| {r['gpu']} | `{r['kernel']}` | `{r['input_shape']}` | "
                f"{f'{ms:.4f}' if ok_m else 'INVALID'} | {f'{sp:.2f}×' if ok_s else 'INVALID'} | {r['notes']} |"
            )
    else:
        lines.append("*Pending Hardware — populated by `build/llama_engine --backend verify`.*")

    for title, rel in [
        ("2. vLLM Qwen2.5-7B Concurrency Sweep", "serving/qwen25_7b_sweep.json"),
        ("3. vLLM Automatic Prefix Caching (APC)", "serving/qwen25_7b_apc.json"),
        ("4. Qwen3-VL-8B Modality Breakdown", "serving/qwen3_vl_8b_breakdown.json"),
    ]:
        lines += ["", f"## {title}", ""]
        p = bdir / rel
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            recs = data.get("records", [])
            if recs:
                cols = list(recs[0].keys())
                lines.append("| " + " | ".join(cols) + " |")
                lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
                for rec in recs:
                    lines.append("| " + " | ".join(str(rec[c]) for c in cols) + " |")
            else:
                lines.append("*Empty output file.*")
        else:
            lines.append(f"*Pending Hardware — `{p}` not found.*")

    if figs:
        lines += ["", "## Figures", ""] + [f"![{f}](figs/{f})" for f in figs]

    report_path = odir / "REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[SAVED] {report_path} (figs={len(figs)}, warnings={len(warnings)})")


if __name__ == "__main__":
    main()
