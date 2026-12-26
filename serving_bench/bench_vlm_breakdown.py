"""VLM (Qwen3-VL-8B) modality breakdown benchmark: text-only vs 1 image vs 4 images vs hi-res.

Generates deterministic local PNG images (zero external downloads).
Measures prompt_tokens expansion (visual tokens!), e2e latency, TTFT/TPOT (when vLLM metrics expose them),
peak GPU memory, and wraps each case in NVTX ranges for Nsight Systems (`nsys`).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path


def make_synthetic_image(width: int, height: int, seed: int):
    from PIL import Image
    import numpy as np

    yy, xx = np.mgrid[0:height, 0:width]
    r = ((xx + seed * 37) % 256).astype("uint8")
    g = ((yy + seed * 53) % 256).astype("uint8")
    b = (((xx ^ yy) + seed * 19) % 256).astype("uint8")
    arr = np.stack([r, g, b], axis=-1)
    return Image.fromarray(arr, mode="RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/serving_qwen3_vl_8b.json")
    ap.add_argument("--model", default=None)
    ap.add_argument("--load-format", default="dummy", choices=["dummy", "auto"])
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="Disable CUDA Graphs to measure eager dispatch overhead vs default CUDA Graph")
    ap.add_argument("--profile-dir", default="",
                    help="Optional directory to export torch.profiler Chrome trace JSON")
    ap.add_argument("--gpu-name", default=os.environ.get("GPU_NAME", "unknown"))
    ap.add_argument("--out", default="benchmarks/serving/qwen3_vl_8b_breakdown.json")
    args = ap.parse_args()

    import torch
    from vllm import LLM, SamplingParams

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = args.model or cfg["model"]
    gpu_name = args.gpu_name if args.gpu_name != "unknown" else (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
    )

    llm = LLM(
        model=model,
        dtype=cfg["dtype"],
        load_format=args.load_format,
        max_model_len=cfg["max_model_len"],
        gpu_memory_utilization=cfg["gpu_memory_utilization"],
        limit_mm_per_prompt={"image": 4},
        enforce_eager=args.enforce_eager,
        trust_remote_code=args.trust_remote_code,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=cfg["output_len"], ignore_eos=True)
    sp_prefill_only = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    # Warmup
    llm.generate([{"prompt": "Describe this scene briefly."}], sp_prefill_only, use_tqdm=False)

    records = []
    for case in cfg["cases"]:
        name = case["name"]
        num_imgs = int(case["num_images"])
        w, h = int(case["image_size"][0]), int(case["image_size"][1])
        if not (0 <= num_imgs <= 8) or (num_imgs > 0 and not (1 <= w <= 4096 and 1 <= h <= 4096)):
            raise ValueError(f"invalid VLM case bounds: {case}")
        placeholders = "".join("<|vision_start|><|image_pad|><|vision_end|>" for _ in range(num_imgs))
        prompt = f"{placeholders}Summarize the visual layout and key details concisely."
        mm_imgs = [make_synthetic_image(w, h, i + 1) for i in range(num_imgs)]

        req = {"prompt": prompt}
        if mm_imgs:
            req["multi_modal_data"] = {"image": mm_imgs if len(mm_imgs) > 1 else mm_imgs[0]}

        # Warmup per modality shape
        for _ in range(cfg["warmup"]):
            llm.generate([req], sp_prefill_only, use_tqdm=False)

        if args.profile_dir:
            prof_dir = Path(args.profile_dir)
            prof_dir.mkdir(parents=True, exist_ok=True)
            acts = [torch.profiler.ProfilerActivity.CPU]
            if torch.cuda.is_available():
                acts.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(activities=acts, record_shapes=True) as prof:
                with torch.profiler.record_function(f"vlm_{name}_prefill_vit"):
                    llm.generate([req], sp_prefill_only, use_tqdm=False)
            trace_name = f"vlm_{name}_{'eager' if args.enforce_eager else 'cudagraph'}.json"
            prof.export_chrome_trace(str(prof_dir / trace_name))

        # Estimate Prefill (+ViT) time via max_tokens=1, then full e2e via output_len
        prefill_ms_list, e2e_ms_list, prompt_tok_counts = [], [], []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        for rep in range(cfg["repeats"]):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"{name}_prefill_rep{rep}")
            t0 = time.perf_counter()
            out_p = llm.generate([req], sp_prefill_only, use_tqdm=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
            prefill_ms_list.append((time.perf_counter() - t0) * 1000.0)
            prompt_tok_counts.append(len(out_p[0].prompt_token_ids or []))

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"{name}_e2e_rep{rep}")
            t1 = time.perf_counter()
            llm.generate([req], sp, use_tqdm=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
            e2e_ms_list.append((time.perf_counter() - t1) * 1000.0)

        prefill_med = statistics.median(prefill_ms_list)
        e2e_med = statistics.median(e2e_ms_list)
        decode_est_ms = max(0.0, e2e_med - prefill_med)
        peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        rec = {
            "model": model,
            "gpu_name": gpu_name,
            "dtype": cfg["dtype"],
            "load_format": args.load_format,
            "enforce_eager": args.enforce_eager,
            "case": name,
            "num_images": num_imgs,
            "image_size": [w, h],
            "prompt_tokens": prompt_tok_counts[-1] if prompt_tok_counts else 0,
            "output_len": cfg["output_len"],
            "prefill_plus_vit_ms": round(prefill_med, 2),
            "e2e_ms": round(e2e_med, 2),
            "decode_est_ms": round(decode_est_ms, 2),
            "prefill_share_pct": round(100.0 * prefill_med / max(1e-3, e2e_med), 1),
            "tpot_est_ms": round(decode_est_ms / max(1, cfg["output_len"] - 1), 2),
            "peak_torch_mem_mb": round(peak_mb, 1),
        }
        print(
            f"[VLM {name:12s} load={args.load_format}] ptoks={rec['prompt_tokens']:4d} | "
            f"prefill+ViT={rec['prefill_plus_vit_ms']:6.1f}ms ({rec['prefill_share_pct']:4.1f}%) | "
            f"decode_est={rec['decode_est_ms']:6.1f}ms | mem={rec['peak_torch_mem_mb']:7.1f} MB"
        )
        records.append(rec)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"config": cfg, "records": records}, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
