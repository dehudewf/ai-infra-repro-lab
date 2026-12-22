# `serving_bench/` · LLM & VLM Serving Harness

Mirrors the **Shanghai QiaTai vLLM internship** (`Qwen2.5-7B` offline + OpenAI API concurrency `1–32` + Prefix Caching) and adds a **2026 VLM breakdown** (`Qwen3-VL-8B` text vs single/multi-image/hi-res).

- **`bench_offline_and_api.py`**: Pure-stdlib SSE streaming client reporting `output_tok_s`, `req_s`, **`goodput_req_s`** (requests meeting both `TTFT` and `TPOT` SLOs), `TTFT P50/P95/P99`, `TPOT`, and **`ITL P95/P99`**.
- **`bench_prefix_cache.py`**: Non-contaminated **APC** benchmark (`run_nonce` + per-ratio salt) strictly separating `cold #1` from `warm median`, aligned to `block_size=16`.
- **`bench_vlm_breakdown.py`**: Generates deterministic synthetic PNGs (zero external download), logs `prompt_tokens` visual expansion, `prefill+ViT` share, `peak_torch_mem_mb`, and emits **NVTX ranges** for `nsys`.

> **Weight Mode Transparency**: Every JSON output explicitly records `load_format` (`dummy` for 0-GB instant infra benchmarks vs `auto` for pre-downloaded real weights via ModelScope).
