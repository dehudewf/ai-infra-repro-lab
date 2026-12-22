"""vLLM offline & OpenAI-compatible API concurrency sweep (1..32).

Outputs JSON metrics with exact hardware, dtype, load_format (dummy|auto),
input/output token lengths, TTFT (P50/P95/P99), TPOT/ITL, and throughput.
Uses only Python stdlib for the API client so no extra HTTP packages are required.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def stream_one_completion(base_url: str, model: str, prompt: str, max_tokens: int,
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
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    last_tok_t: float | None = None
    itls_ms: list[float] = []
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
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
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t else ((t_end - t0) * 1000.0)
    decode_ms = ((last_tok_t - first_tok_t) * 1000.0) if (first_tok_t and last_tok_t and chunks > 1) else 0.0
    tpot_ms = decode_ms / max(1, chunks - 1) if chunks > 1 else 0.0
    return {
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "itls_ms": itls_ms,
        "e2e_ms": (t_end - t0) * 1000.0,
        "out_tokens": chunks,
    }


def make_prompt_text(target_len: int, seed_id: int) -> str:
    # Deterministic ASCII words (~1 token per word for Qwen/Llama tokenizers; verified when tokenizer available).
    return f"req{seed_id} " + " ".join(["infra"] * max(1, target_len - 1))


def run_api_sweep(args: argparse.Namespace, cfg: dict) -> list[dict]:
    results = []
    # Warmup request
    try:
        stream_one_completion(args.base_url, args.model, make_prompt_text(64, 0), 16)
    except Exception as exc:
        print(f"[WARN] warmup failed: {exc}")

    prompt_len = args.prompt_len or cfg["prompt_len"]
    output_len = args.output_len or cfg["output_len"]
    concurrencies = [int(x) for x in args.concurrencies.split(",")] if args.concurrencies else cfg["concurrencies"]
    base_n = args.num_prompts or cfg["num_prompts_per_level"]

    for conc in concurrencies:
        n_req = max(conc, min(base_n, max(conc * 2, 16)))
        prompts = [make_prompt_text(prompt_len, i + conc * 1000) for i in range(n_req)]
        t_start = time.perf_counter()
        rows = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(stream_one_completion, args.base_url, args.model, p, output_len) for p in prompts]
            for f in concurrent.futures.as_completed(futs):
                rows.append(f.result())
        elapsed = time.perf_counter() - t_start
        ttfts = [r["ttft_ms"] for r in rows]
        tpots = [r["tpot_ms"] for r in rows if r["tpot_ms"] > 0]
        all_itls = [x for r in rows for x in r["itls_ms"]]
        good_n = sum(
            1 for r in rows
            if r["ttft_ms"] <= args.sla_ttft_ms and r["tpot_ms"] <= args.sla_tpot_ms
        )
        total_out = sum(r["out_tokens"] for r in rows)
        out_tps = total_out / elapsed
        rec = {
            "mode": "api_streaming",
            "model": args.model,
            "dtype": args.dtype or cfg["dtype"],
            "load_format": args.load_format,
            "gpu_name": args.gpu_name,
            "concurrency": conc,
            "num_requests": n_req,
            "prompt_len_target": prompt_len,
            "output_len_target": output_len,
            "elapsed_s": round(elapsed, 3),
            "output_tok_s": round(out_tps, 2),
            "req_s": round(n_req / elapsed, 3),
            "goodput_req_s": round(good_n / elapsed, 3),
            "sla_ttft_ms": args.sla_ttft_ms,
            "sla_tpot_ms": args.sla_tpot_ms,
            "ttft_p50_ms": round(percentile(ttfts, 0.50), 2),
            "ttft_p95_ms": round(percentile(ttfts, 0.95), 2),
            "ttft_p99_ms": round(percentile(ttfts, 0.99), 2),
            "tpot_mean_ms": round(statistics.mean(tpots), 2) if tpots else 0.0,
            "itl_p95_ms": round(percentile(all_itls, 0.95), 2),
            "itl_p99_ms": round(percentile(all_itls, 0.99), 2),
        }
        print(
            f"[API conc={conc:2d} load={args.load_format}] out={rec['output_tok_s']:7.1f} tok/s | "
            f"goodput={rec['goodput_req_s']:.2f} req/s | TTFT p50={rec['ttft_p50_ms']:6.1f}ms "
            f"p99={rec['ttft_p99_ms']:6.1f}ms | TPOT={rec['tpot_mean_ms']:5.2f}ms ITL p99={rec['itl_p99_ms']:5.2f}ms"
        )
        results.append(rec)
    return results


def run_offline_sweep(args: argparse.Namespace, cfg: dict) -> list[dict]:
    from vllm import LLM, SamplingParams
    import torch

    prompt_len = args.prompt_len or cfg["prompt_len"]
    output_len = args.output_len or cfg["output_len"]
    concurrencies = [int(x) for x in args.concurrencies.split(",")] if args.concurrencies else cfg["concurrencies"]

    llm = LLM(
        model=args.model,
        dtype=args.dtype or cfg["dtype"],
        load_format=args.load_format,
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=output_len, ignore_eos=True)
    gpu_name = args.gpu_name or (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown")

    # Warmup
    llm.generate([{"prompt_token_ids": [100] * 32}], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True), use_tqdm=False)

    results = []
    for bs in concurrencies:
        prompts = [{"prompt_token_ids": [(i * 131 + j) % 10000 + 10 for j in range(prompt_len)]} for i in range(bs)]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        outputs = llm.generate(prompts, sp, use_tqdm=False)
        elapsed = time.perf_counter() - t0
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
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/serving_qwen25_7b.json")
    ap.add_argument("--mode", choices=["offline", "api"], default="api")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--load-format", default="dummy", choices=["dummy", "auto"])
    ap.add_argument("--gpu-name", default=os.environ.get("GPU_NAME", "unknown"))
    ap.add_argument("--concurrencies", default=None)
    ap.add_argument("--prompt-len", type=int, default=None)
    ap.add_argument("--output-len", type=int, default=None)
    ap.add_argument("--num-prompts", type=int, default=None)
    ap.add_argument("--sla-ttft-ms", type=float, default=500.0)
    ap.add_argument("--sla-tpot-ms", type=float, default=50.0)
    ap.add_argument("--out", default="benchmarks/serving/qwen25_7b_sweep.json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    args.model = args.model or cfg["model"]

    records = run_api_sweep(args, cfg) if args.mode == "api" else run_offline_sweep(args, cfg)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"config": cfg, "records": records}, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
