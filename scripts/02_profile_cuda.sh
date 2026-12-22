#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p benchmarks/ncu benchmarks/nsys

if [[ ! -x build/hgemm_bench ]]; then
  echo "[ERROR] Run scripts/01_run_cuda_bench.sh first to compile binaries."
  exit 1
fi

# 1. Nsight Compute (auto-skip gracefully if container blocks GPU performance counters)
if command -v ncu >/dev/null 2>&1; then
  echo "[INFO] Probing ncu counter permissions..."
  if ncu --set default -f --launch-skip 1 --launch-count 1 -o benchmarks/ncu/probe \
       ./build/rmsnorm_bench --rows 512 --hidden 4096 --warmup 0 --repeats 1 \
       > benchmarks/ncu/probe.log 2>&1; then
    echo "[INFO] ncu OK! Capturing HGEMM (4096) & RMSNorm (2048x4096) summaries..."
    ncu --set roofline --launch-count 10 -f -o benchmarks/ncu/hgemm_4096 \
      ./build/hgemm_bench --m 4096 --n 4096 --k 4096 --warmup 1 --repeats 1 \
      --summary-csv "" --ext-csv "" > benchmarks/ncu/hgemm_4096.log 2>&1 || true
    ncu --set roofline --launch-count 8 -f -o benchmarks/ncu/rmsnorm_2048x4096 \
      ./build/rmsnorm_bench --rows 2048 --hidden 4096 --warmup 1 --repeats 1 \
      --dtype fp16 --summary-csv "" --ext-csv "" > benchmarks/ncu/rmsnorm_2048x4096.log 2>&1 || true
    rm -f benchmarks/ncu/probe.ncu-rep benchmarks/ncu/probe.log
  else
    echo "[WARN] ncu blocked (likely ERR_NVGPUCTRPERM in cloud container). Saved log to benchmarks/ncu/probe.log; falling back to nsys + cudaEvent."
  fi
else
  echo "[INFO] ncu not found; skipping."
fi

# 2. Nsight Systems timeline (argmax+reuse H2D/D2H bubble check + HGEMM)
if command -v nsys >/dev/null 2>&1; then
  echo "[INFO] Capturing nsys timelines..."
  if [[ -x build/llama_engine ]]; then
    nsys profile -t cuda,nvtx,osrt --force-overwrite=true -o benchmarks/nsys/llama_engine_argmax \
      ./build/llama_engine --backend gpu --layers 2 --hidden 128 --ffn 352 --n-heads 4 --n-kv-heads 2 \
      --head-dim 32 --vocab 256 --max-seq 64 --prompt-len 8 --gen-steps 8 \
      --ablate-vocab 32000 --ablate-steps 64 \
      > benchmarks/nsys/llama_engine_argmax.log 2>&1 || true
    nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
      benchmarks/nsys/llama_engine_argmax.nsys-rep \
      > benchmarks/nsys/llama_engine_argmax_stats.txt 2>&1 || true
    echo "[DONE] nsys stats saved to benchmarks/nsys/llama_engine_argmax_stats.txt"
  else
    echo "[WARN] build/llama_engine not found; skipping nsys capture."
  fi
else
  echo "[INFO] nsys not found; skipping."
fi
