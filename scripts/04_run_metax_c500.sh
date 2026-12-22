#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build benchmarks/metax_raw

echo "[INFO] Collecting MetaX C500 environment snapshot..."
python3 scripts/00_collect_env.py --tag metax_c500

LOG="benchmarks/metax_raw/c500_probe_$(date -u +%Y%m%d_%H%M%S).log"
{
  echo "=== Tool Probe ==="
  for t in mx-smi mxcc htcc hipcc nvcc maca_info; do
    if command -v "$t" >/dev/null 2>&1; then echo "FOUND: $t -> $(command -v "$t")"; else echo "MISSING: $t"; fi
  done

  echo "=== CPU Reference Mini LLaMA2 Engine ==="
  g++ -O3 -std=c++17 -Icpp_infer_micro/include \
    cpp_infer_micro/src/llama_micro_bench.cpp \
    cpp_infer_micro/src/cpu_backend.cpp \
    -o build/llama_micro_bench_cpu
  ./build/llama_micro_bench_cpu --vocab 32000 --hidden 4096 --steps 256 --warmup 32

  echo "=== MetaX GPU Kernel Build (when cucc/mxcc/nvcc-compat present) ==="
  GPU_CC=""
  if command -v mxcc >/dev/null 2>&1; then GPU_CC="mxcc";
  elif command -v htcc >/dev/null 2>&1; then GPU_CC="htcc";
  elif command -v nvcc >/dev/null 2>&1; then GPU_CC="nvcc"; fi

  if [[ -n "$GPU_CC" ]]; then
    echo "[INFO] Trying $GPU_CC compile on portable kernels..."
    $GPU_CC -O3 -std=c++17 kernels/rmsnorm/rmsnorm_bench.cu -o build/rmsnorm_c500 || echo "[WARN] rmsnorm_c500 build failed; check MXMACA compat flags"
    if [[ -x build/rmsnorm_c500 ]]; then
      ./build/rmsnorm_c500 --rows 512 --hidden 4096 --warmup 20 --repeats 100 \
        --summary-csv benchmarks/summary.csv --ext-csv benchmarks/summary_extended.csv
      ./build/rmsnorm_c500 --rows 2048 --hidden 4096 --warmup 20 --repeats 100 \
        --summary-csv benchmarks/summary.csv --ext-csv benchmarks/summary_extended.csv
    fi
  else
    echo "[INFO] No MACA/CUDA compiler found in PATH (API/Python-only container)."
  fi

  echo "=== Python / PyTorch / vLLM-metax Check ==="
  python3 -c '
for mod in ("torch", "vllm", "vllm_metax"):
    try:
        m = __import__(mod)
        print(mod, getattr(m, "__version__", "installed"))
    except Exception as e:
        print(mod, "UNAVAILABLE:", e)
'
} | tee "$LOG"

echo "[DONE] MetaX C500 log saved -> $LOG"
