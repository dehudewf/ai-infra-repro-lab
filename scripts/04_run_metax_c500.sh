#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build benchmarks/metax_raw

if [[ -f /opt/maca/env.sh ]]; then
  set +u
  source /opt/maca/env.sh
  set -u
fi

echo "[INFO] Collecting MetaX C500 environment snapshot..."
python3 scripts/00_collect_env.py --tag metax_c500

LOG="benchmarks/metax_raw/c500_probe_$(date -u +%Y%m%d_%H%M%S).log"
{
  echo "=== Tool Probe ==="
  for t in mx-smi mxcc htcc cucc hipcc nvcc maca_info; do
    if command -v "$t" >/dev/null 2>&1; then echo "FOUND: $t -> $(command -v "$t")"; else echo "MISSING: $t"; fi
  done
  if command -v mx-smi >/dev/null 2>&1; then
    echo "=== mx-smi ==="
    mx-smi | head -n 40 || true
  fi

  echo "=== CPU Reference Dual-Backend LLaMA2 Engine ==="
  CXX="$(command -v g++ || command -v clang++ || true)"
  if [[ -n "$CXX" ]]; then
    "$CXX" -O3 -std=c++17 -Iengine/include \
      engine/src/main.cpp engine/src/cpu_backend.cpp engine/src/transformer_engine.cpp \
      -o build/llama_engine_cpu
    ./build/llama_engine_cpu --backend cpu --layers 2 --hidden 128 --ffn 352 --n-heads 4 --n-kv-heads 2 --head-dim 32
  else
    echo "[WARN] Neither g++ nor clang++ found."
  fi

  echo "=== MetaX GPU Build (mxcc / htcc / cucc / nvcc-compat) ==="
  GPU_CC=""
  for c in mxcc htcc cucc nvcc; do
    if command -v "$c" >/dev/null 2>&1; then GPU_CC="$c"; break; fi
  done

  if [[ -n "$GPU_CC" ]]; then
    echo "[INFO] Trying $GPU_CC compile on portable kernels & engine..."
    $GPU_CC -O3 -std=c++17 kernels/rmsnorm/rmsnorm_bench.cu -o build/rmsnorm_c500 || echo "[WARN] rmsnorm_c500 build failed"
    $GPU_CC -O3 -std=c++17 kernels/rope_qknorm/rope_qknorm_bench.cu -o build/rope_qknorm_c500 || echo "[WARN] rope_qknorm_c500 build failed"
    $GPU_CC -O3 -std=c++17 -DENGINE_USE_MACA -Iengine/include \
      engine/src/main.cpp engine/src/cpu_backend.cpp engine/src/transformer_engine.cpp engine/src/gpu_backend.cu \
      -o build/llama_engine_c500 || echo "[WARN] llama_engine_c500 build failed"

    if [[ -x build/rmsnorm_c500 ]]; then
      for spec in "512 4096" "2048 4096" "128 3075"; do
        read -r r h <<< "$spec"
        ./build/rmsnorm_c500 --rows "$r" --hidden "$h" --warmup 20 --repeats 100 \
          --summary-csv benchmarks/summary.csv --ext-csv benchmarks/summary_extended.csv || echo "[WARN] rmsnorm_c500 exited non-zero (check warpSize)"
      done
    fi
    if [[ -x build/rope_qknorm_c500 ]]; then
      ./build/rope_qknorm_c500 --batch-seq 512 --nq 32 --nkv 8 --head-dim 128 \
        --summary-csv benchmarks/summary.csv --ext-csv benchmarks/summary_extended.csv || echo "[WARN] rope_qknorm_c500 exited non-zero (check warpSize)"
    fi
    if [[ -x build/llama_engine_c500 ]]; then
      ./build/llama_engine_c500 --backend verify --layers 2 --hidden 128 --ffn 352 --n-heads 4 --n-kv-heads 2 \
        --head-dim 32 --vocab 256 --max-seq 64 --prompt-len 8 --gen-steps 8 \
        --ablate-vocab 32000 --ablate-steps 256 --gpu-label "MetaX_C500" \
        --ext-csv benchmarks/summary_extended.csv
    fi
  else
    echo "[INFO] No MACA/CUDA compiler found in PATH (Python/API-only container)."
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
