"""Automatic Prefix Caching (APC) benchmark against a live vLLM OpenAI-compatible server.

Prevents cross-contamination between overlap ratios by assigning a unique salt prefix
for each ratio. Clearly distinguishes cold-start request #1 from warm cache-hit requests.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path


def stream_ttft(base_url: str, model: str, prompt: str, max_tokens: int,
                timeout: float = 180.0) -> dict:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            obj = json.loads(d)
            ch = obj.get("choices") or []
            if ch and ch[0].get("text", "") != "":
                if first_t is None:
                    first_t = time.perf_counter()
                chunks += 1
    t_end = time.perf_counter()
    return {
        "ttft_ms": ((first_t - t0) * 1000.0) if first_t else ((t_end - t0) * 1000.0),
        "e2e_ms": (t_end - t0) * 1000.0,
        "out_tokens": chunks,
    }


def make_words(prefix: str, count: int) -> str:
    return " ".join([f"{prefix}_{i}" for i in range(count)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/serving_qwen25_7b.json")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--load-format", default="dummy", choices=["dummy", "auto"])
    ap.add_argument("--gpu-name", default=os.environ.get("GPU_NAME", "unknown"))
    ap.add_argument("--out", default="benchmarks/serving/qwen25_7b_apc.json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    apc = cfg["prefix_cache"]
    model = args.model or cfg["model"]
    prompt_len = apc["prompt_len"]
    output_len = apc["output_len"]
    ratios = apc["overlap_ratios"]
    repeats = apc["repeats_per_ratio"]
    block_size = apc.get("block_size", 16)

    # Warmup (unrelated salt)
    stream_ttft(args.base_url, model, "warmup_salt " + make_words("w", 32), 8)

    # Use distinct words only (avoid collapsing repeated tokens inside tokenizer).
    results = []
    run_nonce = int(time.time())
    for r_idx, ratio in enumerate(ratios):
        shared_len = (int(prompt_len * ratio) // block_size) * block_size
        tail_len = max(block_size, prompt_len - shared_len)
        shared_part = f"salt_{run_nonce}_r{r_idx} " + make_words(f"p{r_idx}", max(0, shared_len - 1)) if shared_len > 0 else ""

        cold_prompt = (shared_part + " " + make_words(f"cold{r_idx}", tail_len)).strip()
        cold = stream_ttft(args.base_url, model, cold_prompt, output_len)

        warm_ttfts = []
        for k in range(repeats):
            p = (shared_part + " " + make_words(f"u{r_idx}k{k}", tail_len)).strip()
            res = stream_ttft(args.base_url, model, p, output_len)
            warm_ttfts.append(res["ttft_ms"])

        warm_med = statistics.median(warm_ttfts)
        reduction_pct = (1.0 - warm_med / cold["ttft_ms"]) * 100.0 if cold["ttft_ms"] > 0 else 0.0
        rec = {
            "model": model,
            "gpu_name": args.gpu_name,
            "load_format": args.load_format,
            "block_size": block_size,
            "prompt_words_approx": prompt_len,
            "shared_words_aligned": shared_len,
            "overlap_ratio": ratio,
            "cold_ttft_ms": round(cold["ttft_ms"], 2),
            "warm_ttft_median_ms": round(warm_med, 2),
            "warm_ttft_all_ms": [round(x, 2) for x in warm_ttfts],
            "ttft_reduction_pct": round(reduction_pct, 1),
            "prefill_speedup_x": round(cold["ttft_ms"] / max(1e-3, warm_med), 2),
        }
        print(
            f"[APC ratio={ratio:.0%} aligned={shared_len:4d} load={args.load_format}] "
            f"cold={rec['cold_ttft_ms']:6.1f}ms -> warm_med={rec['warm_ttft_median_ms']:6.1f}ms "
            f"({rec['ttft_reduction_pct']:+5.1f}%, {rec['prefill_speedup_x']:.2f}x)"
        )
        results.append(rec)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"config": apc, "records": results}, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
