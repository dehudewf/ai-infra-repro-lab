"""vLLM offline & OpenAI-compatible API concurrency sweep (1..32).

Reports TTFT (P50/P95/P99), TPOT, ITL (P95/P99), Goodput, failed_requests,
and load_format (dummy|auto). Uses Python stdlib for the HTTP SSE client.
"""

from __future__ import annotations

import argparse
import concurrent.futures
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


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def stream_one_completion(
    base_url: str,
    model: str,
    prompt: str,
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
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    last_tok_t: float | None = None
    itls_ms: list[float] = []
    chunks = 0
    usage_out_tokens: int | None = None
    usage_prompt_tokens: int | None = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            usage = obj.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("completion_tokens"), int):
                    usage_out_tokens = usage["completion_tokens"]
                if isinstance(usage.get("prompt_tokens"), int):
                    usage_prompt_tokens = usage["prompt_tokens"]
            choices = obj.get("choices") or []
            if choices and choices[0].get("text", "") != "":
                now = time.perf_counter()
                if first_tok_t is None:
                    first_tok_t = now
                elif prev_tok_t is not None:
                    itls_ms.append((now - prev_tok_t) * 1000.0)
                prev_tok_t = now
                last_tok_t = now
                chunks += 1
    t_end = time.perf_counter()
    out_tokens = usage_out_tokens if usage_out_tokens is not None else chunks
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else ((t_end - t0) * 1000.0)
    decode_ms = ((last_tok_t - first_tok_t) * 1000.0) if (first_tok_t and last_tok_t and out_tokens > 1) else 0.0
    tpot_ms = decode_ms / max(1, out_tokens - 1) if out_tokens > 1 else 0.0
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "itls_ms": itls_ms,
        "e2e_ms": (t_end - t0) * 1000.0,
        "out_tokens": out_tokens,
        "prompt_tokens": usage_prompt_tokens,
    }


def scrape_vllm_metrics(base_url: str, timeout: float = 5.0) -> dict[str, float]:
    """Read key Prometheus counters/gauges from vLLM /metrics (best-effort)."""
    wanted = (
        "vllm:kv_cache_usage_perc",
        "vllm:gpu_cache_usage_perc",
        "vllm:num_requests_waiting",
        "vllm:num_preemptions_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
        "vllm:gpu_prefix_cache_hit_rate",
    )
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{base_url}/metrics", timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line or line.startswith("#"):
                    continue
                for key in wanted:
                    if line.startswith(key) and (len(line) == len(key) or line[len(key)] in (" ", "{")):
                        try:
                            val = float(line.split()[-1])
                            out[key] = out.get(key, 0.0) + val
                        except ValueError:
                            pass
                        break
    except Exception:
        return {}
    return out


def build_mixed_prompt_lengths(spec: str, n_req: int, default_len: int) -> list[int]:
    """Parse '512:80,3072:20' into a deterministic interleaved list of length n_req."""
    if not spec:
        return [default_len] * n_req
    pairs: list[tuple[int, float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        tok_s, wt_s = part.split(":")
        tok_len, wt = int(tok_s.strip()), float(wt_s.strip())
        if tok_len < 1 or tok_len > 131072 or wt <= 0:
            raise ValueError(f"invalid mixed-lengths entry: {part!r}")
        pairs.append((tok_len, wt))
    if not pairs:
        return [default_len] * n_req
    total_w = sum(w for _, w in pairs)
    # Build an interleaved pattern so long prompts land throughout the sweep.
    counts = [max(0, round(n_req * w / total_w)) for _, w in pairs]
    diff = n_req - sum(counts)
    if counts:
        counts[0] = max(0, counts[0] + diff)
    buckets = [[tok_len] * cnt for (tok_len, _), cnt in zip(pairs, counts)]
    lengths: list[int] = []
    while len(lengths) < n_req:
        progressed = False
        for b in buckets:
            if b:
                lengths.append(b.pop())
                progressed = True
                if len(lengths) == n_req:
                    break
        if not progressed:
            lengths.append(pairs[0][0])
    return lengths


def make_prompt_text(target_len: int, seed_id: int) -> str:
    return f"r{seed_id} " + " ".join(["a"] * max(1, target_len - 1))


def flush_json(out_path: Path, cfg: dict, records: list[dict]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"config": cfg, "records": records}, indent=2), encoding="utf-8")
    tmp.replace(out_path)


def run_api_sweep(args: argparse.Namespace, cfg: dict, out_path: Path) -> list[dict]:
    base_url = validate_base_url(args.base_url)
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    results: list[dict] = []

    try:
        stream_one_completion(base_url, args.model, make_prompt_text(64, 0), 16, api_key=api_key, timeout=60.0)
    except Exception as exc:
        print(f"[WARN] warmup failed: {exc}")

    prompt_len = args.prompt_len or cfg["prompt_len"]
    output_len = args.output_len or cfg["output_len"]
    concurrencies = [int(x) for x in args.concurrencies.split(",")] if args.concurrencies else cfg["concurrencies"]
    base_n = args.num_prompts or cfg["num_prompts_per_level"]

    if not (1 <= prompt_len <= 131072 and 1 <= output_len <= 32768 and 1 <= base_n <= 10000):
        raise ValueError("prompt_len/output_len/num_prompts out of safe bounds")
    if any(c < 1 or c > 256 for c in concurrencies):
        raise ValueError("each concurrency must be in [1, 256]")

    for conc in concurrencies:
        min_req = max(0, int(args.min_requests or 0))
        n_req = max(conc, min_req, min(base_n, max(conc * 2, 16)))
        prompt_lens = build_mixed_prompt_lengths(args.mixed_lengths or "", n_req, prompt_len)
        prompts = [make_prompt_text(plen, i + conc * 1000) for i, plen in enumerate(prompt_lens)]
        metrics_before = scrape_vllm_metrics(base_url) if args.scrape_metrics else {}
        t_start = time.perf_counter()
        rows: list[dict] = []
        failed = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [
                pool.submit(stream_one_completion, base_url, args.model, p, output_len, api_key)
                for p in prompts
            ]
            for f in concurrent.futures.as_completed(futs):
                try:
                    rows.append(f.result())
                except Exception as exc:
                    failed += 1
                    print(f"[WARN] conc={conc} request failed: {exc}", file=sys.stderr)
        elapsed = max(1e-6, time.perf_counter() - t_start)
        metrics_after = scrape_vllm_metrics(base_url) if args.scrape_metrics else {}
        if not rows:
            print(f"[ERROR] conc={conc}: all {failed} requests failed.", file=sys.stderr)
            flush_json(out_path, cfg, results)
            sys.exit(10)

        ttfts = [r["ttft_ms"] for r in rows]
        tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] > 0]
        ptoks = [r["prompt_tokens"] for r in rows if isinstance(r.get("prompt_tokens"), int)]
        all_itls = [x for r in rows for x in r["itls_ms"]]
        good_n = sum(1 for r in rows if r["ttft_ms"] <= args.sla_ttft_ms and r["tpot_ms"] <= args.sla_tpot_ms)
        total_out = sum(r["out_tokens"] for r in rows)
        rec = {
            "mode": "api_streaming",
            "model": args.model,
            "dtype": args.dtype or cfg["dtype"],
            "load_format": args.load_format,
            "gpu_name": args.gpu_name,
            "concurrency": conc,
            "num_requests": n_req,
            "succeeded_requests": len(rows),
            "failed_requests": failed,
            "prompt_len_target": prompt_len,
            "mixed_lengths": args.mixed_lengths or "",
            "prompt_tokens_actual_mean": round(statistics.mean(ptoks), 1) if ptoks else None,
            "output_len_target": output_len,
            "elapsed_s": round(elapsed, 3),
            "output_tok_s": round(total_out / elapsed, 2),
            "req_s": round(len(rows) / elapsed, 3),
            "goodput_req_s": round(good_n / elapsed, 3),
            "sla_ttft_ms": args.sla_ttft_ms,
            "sla_tpot_ms": args.sla_tpot_ms,
            "ttft_p50_ms": round(percentile(ttfts, 0.50), 2),
            "ttft_p95_ms": round(percentile(ttfts, 0.95), 2),
            "ttft_p99_ms": round(percentile(ttfts, 0.99), 2),
            "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
            "itl_p95_ms": round(percentile(all_itls, 0.95), 2),
            "itl_p99_ms": round(percentile(all_itls, 0.99), 2),
            "itl_max_ms": round(max(all_itls), 2) if all_itls else 0.0,
        }
        if args.scrape_metrics and (metrics_before or metrics_after):
            rec["metrics_delta"] = {
                "preemptions": round(
                    metrics_after.get("vllm:num_preemptions_total", 0.0)
                    - metrics_before.get("vllm:num_preemptions_total", 0.0),
                    1,
                ),
                "kv_cache_usage_end": round(
                    metrics_after.get("vllm:kv_cache_usage_perc", metrics_after.get("vllm:gpu_cache_usage_perc", 0.0)),
                    4,
                ),
                "waiting_end": round(metrics_after.get("vllm:num_requests_waiting", 0.0), 1),
                "prefix_hits_delta": round(
                    metrics_after.get("vllm:prefix_cache_hits_total", 0.0)
                    - metrics_before.get("vllm:prefix_cache_hits_total", 0.0),
                    1,
                ),
                "prefix_queries_delta": round(
                    metrics_after.get("vllm:prefix_cache_queries_total", 0.0)
                    - metrics_before.get("vllm:prefix_cache_queries_total", 0.0),
                    1,
                ),
            }
        print(
            f"[API conc={conc:2d} ok={len(rows)}/{n_req} load={args.load_format}] out={rec['output_tok_s']:7.1f} tok/s | "
            f"goodput={rec['goodput_req_s']:.2f} req/s | TTFT p50={rec['ttft_p50_ms']:6.1f}ms p99={rec['ttft_p99_ms']:6.1f}ms | "
            f"TPOT={rec['tpot_mean_ms']:5.2f}ms ITL p99={rec['itl_p99_ms']:5.2f}ms"
        )
        results.append(rec)
        flush_json(out_path, cfg, results)
    return results


def run_offline_sweep(args: argparse.Namespace, cfg: dict, out_path: Path) -> list[dict]:
    from vllm import LLM, SamplingParams
    import torch

    prompt_len = args.prompt_len or cfg["prompt_len"]
    output_len = args.output_len or cfg["output_len"]
    concurrencies = [int(x) for x in args.concurrencies.split(",")] if args.concurrencies else cfg["concurrencies"]
    if not (1 <= prompt_len <= 131072 and 1 <= output_len <= 32768) or any(c < 1 or c > 256 for c in concurrencies):
        raise ValueError("offline sweep params out of safe bounds")

    llm = LLM(
        model=args.model,
        dtype=args.dtype or cfg["dtype"],
        load_format=args.load_format,
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        trust_remote_code=args.trust_remote_code,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=output_len, ignore_eos=True)
    gpu_name = args.gpu_name if args.gpu_name != "unknown" else (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    )
    llm.generate([{"prompt_token_ids": [100] * 32}], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True), use_tqdm=False)

    results: list[dict] = []
    for bs in concurrencies:
        prompts = [{"prompt_token_ids": [(i * 131 + j) % 10000 + 10 for j in range(prompt_len)]} for i in range(bs)]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sp, use_tqdm=False)
        elapsed = max(1e-6, time.perf_counter() - t0)
        out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        rec = {
            "mode": "offline_batch",
            "model": args.model,
            "dtype": args.dtype or cfg["dtype"],
            "load_format": args.load_format,
            "gpu_name": gpu_name,
            "batch_size": bs,
            "concurrency": bs,
            "prompt_len": prompt_len,
            "output_len": output_len,
            "elapsed_s": round(elapsed, 3),
            "output_tok_s": round(out_tokens / elapsed, 2),
            "total_tok_s": round((bs * prompt_len + out_tokens) / elapsed, 2),
            "peak_torch_mem_mb": round(peak_mb, 1),
        }
        print(
            f"[OFFLINE bs={bs:2d} load={args.load_format}] out={rec['output_tok_s']:7.1f} tok/s | "
            f"total={rec['total_tok_s']:8.1f} tok/s | peak_mem={rec['peak_torch_mem_mb']:7.1f} MB"
        )
        results.append(rec)
        flush_json(out_path, cfg, results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/serving_qwen25_7b.json")
    ap.add_argument("--mode", choices=["offline", "api"], default="api")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--load-format", default="dummy", choices=["dummy", "auto"])
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--gpu-name", default=os.environ.get("GPU_NAME", "unknown"))
    ap.add_argument("--concurrencies", default=None)
    ap.add_argument("--prompt-len", type=int, default=None)
    ap.add_argument("--output-len", type=int, default=None)
    ap.add_argument("--num-prompts", type=int, default=None)
    ap.add_argument("--min-requests", type=int, default=0)
    ap.add_argument("--mixed-lengths", default="", help="e.g. 512:80,3072:20")
    ap.add_argument("--scrape-metrics", action="store_true")
    ap.add_argument("--sla-ttft-ms", type=float, default=500.0)
    ap.add_argument("--sla-tpot-ms", type=float, default=50.0)
    ap.add_argument("--out", default="benchmarks/serving/qwen25_7b_sweep.json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    args.model = args.model or cfg["model"]
    out_path = Path(args.out)

    try:
        if args.mode == "api":
            run_api_sweep(args, cfg, out_path)
        else:
            run_offline_sweep(args, cfg, out_path)
    except ValueError as exc:
        print(f"[ARG ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
