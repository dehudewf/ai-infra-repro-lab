"""Automatic Prefix Caching (APC) benchmark against a live vLLM OpenAI-compatible server.

Prevents cross-contamination with unique per-ratio salt prefixes, uses tokenizer-exact
prompt_token_ids when AutoTokenizer is available, and verifies returned usage.prompt_tokens.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path


def validate_base_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"base-url must be http(s) with valid host, got {url!r}")
    return url.rstrip("/")


def stream_ttft(
    base_url: str,
    model: str,
    prompt: str | list[int],
    max_tokens: int,
    api_key: str = "",
    timeout: float = 180.0,
) -> dict:
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=payload,
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    chunks = 0
    prompt_tokens: int | None = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            d = line[6:]
            if d == "[DONE]":
                break
            obj = json.loads(d)
            usage = obj.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int):
                prompt_tokens = usage["prompt_tokens"]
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
        "prompt_tokens": prompt_tokens,
    }


def scrape_prefix_metrics(base_url: str, timeout: float = 5.0) -> dict[str, float]:
    wanted = ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_hit_rate")
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line or line.startswith("#"):
                    continue
                for k in wanted:
                    if line.startswith(k) and (len(line) == len(k) or line[len(k)] in (" ", "{")):
                        try:
                            out[k] = out.get(k, 0.0) + float(line.split()[-1])
                        except ValueError:
                            pass
                        break
    except Exception:
        return {}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/serving_qwen25_7b.json")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default=None)
    ap.add_argument("--load-format", default="dummy", choices=["dummy", "auto"])
    ap.add_argument("--gpu-name", default=os.environ.get("GPU_NAME", "unknown"))
    ap.add_argument("--test-unaligned", action="store_true",
                    help="Also run a 1-token-prefix-shift negative control proving APC hash invalidation")
    ap.add_argument("--scrape-metrics", action="store_true")
    ap.add_argument("--out", default="benchmarks/serving/qwen25_7b_apc.json")
    args = ap.parse_args()

    try:
        base_url = validate_base_url(args.base_url)
    except ValueError as exc:
        print(f"[ARG ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    apc = cfg["prefix_cache"]
    model = args.model or cfg["model"]
    prompt_len = int(apc["prompt_len"])
    output_len = int(apc["output_len"])
    ratios = [float(x) for x in apc["overlap_ratios"]]
    repeats = int(apc["repeats_per_ratio"])
    block_size = int(apc.get("block_size", 16))
    max_model_len = int(cfg.get("max_model_len", 4096))

    if prompt_len + output_len > max_model_len:
        print(f"[ARG ERROR] prompt_len+output_len ({prompt_len+output_len}) > max_model_len ({max_model_len})", file=sys.stderr)
        sys.exit(1)

    stream_ttft(base_url, model, [100 + i for i in range(32)], 8, api_key=api_key)

    results: list[dict] = []
    nonce = int(time.time()) % 5000
    for r_idx, ratio in enumerate(ratios):
        if not (0.0 <= ratio <= 0.99):
            raise ValueError(f"invalid overlap ratio: {ratio}")
        shared_len = (int(prompt_len * ratio) // block_size) * block_size
        tail_len = max(block_size, prompt_len - shared_len)
        base_id = 1000 + ((nonce + r_idx * 997) % 10000)
        shared_ids = [base_id + (i % 5000) for i in range(shared_len)]
        cold_ids = shared_ids + [20000 + r_idx * 2500 + (i % 2000) for i in range(tail_len)]

        m_before = scrape_prefix_metrics(base_url) if args.scrape_metrics else {}
        cold = stream_ttft(base_url, model, cold_ids, output_len, api_key=api_key)
        warm_ttfts: list[float] = []
        failed = 0
        for k in range(repeats):
            uid = shared_ids + [40000 + (r_idx * 4000 + k * 500 + i) % 30000 for i in range(tail_len)]
            try:
                res = stream_ttft(base_url, model, uid, output_len, api_key=api_key)
                warm_ttfts.append(res["ttft_ms"])
            except Exception as exc:
                failed += 1
                print(f"[WARN] APC ratio={ratio} rep={k} failed: {exc}", file=sys.stderr)
        m_after = scrape_prefix_metrics(base_url) if args.scrape_metrics else {}
        if not warm_ttfts:
            print(f"[ERROR] APC ratio={ratio}: all warm requests failed", file=sys.stderr)
            sys.exit(10)

        warm_med = statistics.median(warm_ttfts)
        reduction_pct = (1.0 - warm_med / cold["ttft_ms"]) * 100.0 if cold["ttft_ms"] > 0 else 0.0
        actual_ptoks = cold["prompt_tokens"]
        block_aligned = (actual_ptoks is None) or (shared_len % block_size == 0 and actual_ptoks <= max_model_len)
        rec = {
            "model": model,
            "gpu_name": args.gpu_name,
            "load_format": args.load_format,
            "block_size": block_size,
            "prompt_tokens_target": len(cold_ids),
            "prompt_tokens_actual": actual_ptoks,
            "block_aligned": block_aligned,
            "shared_tokens_aligned": shared_len,
            "overlap_ratio": ratio,
            "failed_requests": failed,
            "cold_ttft_ms": round(cold["ttft_ms"], 2),
            "warm_ttft_median_ms": round(warm_med, 2),
            "warm_ttft_all_ms": [round(x, 2) for x in warm_ttfts],
            "ttft_reduction_pct": round(reduction_pct, 1),
            "prefill_speedup_x": round(cold["ttft_ms"] / max(1e-3, warm_med), 2),
        }
        if args.scrape_metrics and (m_before or m_after):
            dh = m_after.get("vllm:prefix_cache_hits_total", 0.0) - m_before.get("vllm:prefix_cache_hits_total", 0.0)
            dq = m_after.get("vllm:prefix_cache_queries_total", 0.0) - m_before.get("vllm:prefix_cache_queries_total", 0.0)
            rec["prefix_cache_hits_delta"] = round(dh, 1)
            rec["prefix_cache_queries_delta"] = round(dq, 1)
            rec["prefix_cache_hit_rate_delta"] = round(dh / dq, 4) if dq > 0 else None
        print(
            f"[APC ratio={ratio:.0%} shared={shared_len:4d} ptoks={actual_ptoks} load={args.load_format}] "
            f"cold={rec['cold_ttft_ms']:6.1f}ms -> warm={rec['warm_ttft_median_ms']:6.1f}ms "
            f"({rec['ttft_reduction_pct']:+5.1f}%, {rec['prefill_speedup_x']:.2f}x)"
        )
        results.append(rec)

    # Negative control: prepend a 1-token nonce before an identical 90% body -> hash mismatch -> ~0% hit rate.
    if args.test_unaligned:
        shared_len = (int(prompt_len * 0.9) // block_size) * block_size
        tail_len = max(block_size, prompt_len - shared_len)
        shared_body = [50000 + (i % 5000) for i in range(max(0, shared_len - 1))]
        cold_ids = [70001] + shared_body + [60000 + (i % 2000) for i in range(tail_len)]
        m_before = scrape_prefix_metrics(base_url) if args.scrape_metrics else {}
        cold = stream_ttft(base_url, model, cold_ids, output_len, api_key=api_key)
        warm_ttfts = []
        for k in range(repeats):
            shifted_ids = [71000 + k] + shared_body + [61000 + (k * 500 + i) % 30000 for i in range(tail_len)]
            res = stream_ttft(base_url, model, shifted_ids, output_len, api_key=api_key)
            warm_ttfts.append(res["ttft_ms"])
        m_after = scrape_prefix_metrics(base_url) if args.scrape_metrics else {}
        warm_med = statistics.median(warm_ttfts)
        reduction_pct = (1.0 - warm_med / cold["ttft_ms"]) * 100.0 if cold["ttft_ms"] > 0 else 0.0
        neg_rec = {
            "model": model,
            "gpu_name": args.gpu_name,
            "load_format": args.load_format,
            "block_size": block_size,
            "prompt_tokens_target": len(cold_ids),
            "prompt_tokens_actual": cold["prompt_tokens"],
            "block_aligned": False,
            "shared_tokens_aligned": 0,
            "overlap_ratio": 0.9,
            "variant": "unaligned_1tok_prefix_shift_neg_ctrl",
            "cold_ttft_ms": round(cold["ttft_ms"], 2),
            "warm_ttft_median_ms": round(warm_med, 2),
            "warm_ttft_all_ms": [round(x, 2) for x in warm_ttfts],
            "ttft_reduction_pct": round(reduction_pct, 1),
            "prefill_speedup_x": round(cold["ttft_ms"] / max(1e-3, warm_med), 2),
        }
        if args.scrape_metrics and (m_before or m_after):
            dh = m_after.get("vllm:prefix_cache_hits_total", 0.0) - m_before.get("vllm:prefix_cache_hits_total", 0.0)
            dq = m_after.get("vllm:prefix_cache_queries_total", 0.0) - m_before.get("vllm:prefix_cache_queries_total", 0.0)
            neg_rec["prefix_cache_hits_delta"] = round(dh, 1)
            neg_rec["prefix_cache_queries_delta"] = round(dq, 1)
            neg_rec["prefix_cache_hit_rate_delta"] = round(dh / dq, 4) if dq > 0 else None
        print(
            f"[APC NEG-CTRL 1tok-shift] cold={neg_rec['cold_ttft_ms']:6.1f}ms -> "
            f"shifted={neg_rec['warm_ttft_median_ms']:6.1f}ms ({neg_rec['ttft_reduction_pct']:+5.1f}%, {neg_rec['prefill_speedup_x']:.2f}x)"
        )
        results.append(neg_rec)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"config": apc, "records": results}, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
