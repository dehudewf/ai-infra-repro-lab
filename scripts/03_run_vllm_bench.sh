#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Usage:
#   No-GPU pre-download (ModelScope, zero GPU billing):
#     bash scripts/03_run_vllm_bench.sh --download-only --model-dir /root/autodl-tmp/models
#   Instant 0-GB Infra benchmark (default: --load-format dummy):
#     bash scripts/03_run_vllm_bench.sh
#   Real-weight benchmark (after pre-download):
#     bash scripts/03_run_vllm_bench.sh --real-weights --model-dir /root/autodl-tmp/models

DOWNLOAD_ONLY=0
LOAD_FORMAT="dummy"
MODEL_DIR=""
SKIP_VLM=0
PORT=8000

while [[ $# -gt 0 ]]; do
  case "$1" in
    --download-only) DOWNLOAD_ONLY=1; shift ;;
    --real-weights) LOAD_FORMAT="auto"; shift ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --skip-vlm) SKIP_VLM=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    *) echo "[ERROR] unknown arg: $1"; exit 1 ;;
  esac
done

MODEL_Q25="Qwen/Qwen2.5-7B-Instruct"
MODEL_VLM="Qwen/Qwen3-VL-8B-Instruct"

if [[ "$DOWNLOAD_ONLY" -eq 1 ]]; then
  TARGET="${MODEL_DIR:-$ROOT/models}"
  mkdir -p "$TARGET"
  echo "[INFO] Pre-downloading weights via ModelScope into $TARGET (run in NO-GPU mode to save cost!)"
  python3 - "$TARGET" "$MODEL_Q25" "$MODEL_VLM" <<'PY'
import sys
from pathlib import Path
from modelscope import snapshot_download

target, m1, m2 = sys.argv[1], sys.argv[2], sys.argv[3]
for m in (m1, m2):
    out = snapshot_download(m, cache_dir=target)
    print(f"[OK] {m} -> {out}")
PY
  exit 0
fi

mkdir -p benchmarks/serving
export GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || echo unknown)"

if [[ "$LOAD_FORMAT" == "auto" && -n "$MODEL_DIR" ]]; then
  if [[ -d "$MODEL_DIR/Qwen/Qwen2___5-7B-Instruct" ]]; then
    MODEL_Q25="$MODEL_DIR/Qwen/Qwen2___5-7B-Instruct"
  elif [[ -d "$MODEL_DIR/Qwen/Qwen2.5-7B-Instruct" ]]; then
    MODEL_Q25="$MODEL_DIR/Qwen/Qwen2.5-7B-Instruct"
  fi
  if [[ -d "$MODEL_DIR/Qwen/Qwen3-VL-8B-Instruct" ]]; then
    MODEL_VLM="$MODEL_DIR/Qwen/Qwen3-VL-8B-Instruct"
  fi
fi

SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[INFO] Stopping vLLM server (pid=$SERVER_PID)..."
    kill "$SERVER_PID" || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[INFO] Starting vLLM server for ${MODEL_Q25} (load_format=${LOAD_FORMAT}, port=${PORT})..."
vllm serve "$MODEL_Q25" \
  --dtype bfloat16 \
  --load-format "$LOAD_FORMAT" \
  --enable-prefix-caching \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90 \
  --port "$PORT" \
  > benchmarks/serving/vllm_server.log 2>&1 &
SERVER_PID=$!

echo "[INFO] Waiting for /health..."
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[INFO] Server ready (${i}s)."
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] vLLM server exited early. Last 40 lines:"
    tail -n 40 benchmarks/serving/vllm_server.log
    exit 1
  fi
  sleep 1
done

python3 serving_bench/bench_offline_and_api.py \
  --mode api \
  --base-url "http://127.0.0.1:${PORT}" \
  --model "$MODEL_Q25" \
  --load-format "$LOAD_FORMAT" \
  --gpu-name "$GPU_NAME" \
  --out benchmarks/serving/qwen25_7b_sweep.json

python3 serving_bench/bench_prefix_cache.py \
  --base-url "http://127.0.0.1:${PORT}" \
  --model "$MODEL_Q25" \
  --load-format "$LOAD_FORMAT" \
  --gpu-name "$GPU_NAME" \
  --out benchmarks/serving/qwen25_7b_apc.json

# Release GPU memory cleanly before launching VLM offline process.
cleanup
SERVER_PID=""
sleep 3

if [[ "$SKIP_VLM" -eq 0 ]]; then
  echo "[INFO] Running Qwen3-VL-8B modality breakdown (load_format=${LOAD_FORMAT})..."
  python3 serving_bench/bench_vlm_breakdown.py \
    --model "$MODEL_VLM" \
    --load-format "$LOAD_FORMAT" \
    --gpu-name "$GPU_NAME" \
    --out benchmarks/serving/qwen3_vl_8b_breakdown.json
fi

echo "[DONE] Serving benchmarks complete -> benchmarks/serving/"
