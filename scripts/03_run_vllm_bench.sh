#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DOWNLOAD_ONLY=0
LOAD_FORMAT="dummy"
MODEL_DIR=""
MODEL_Q25="Qwen/Qwen2.5-7B-Instruct"
MODEL_VLM="Qwen/Qwen3-VL-8B-Instruct"
Q25_EXPLICIT=0
VLM_EXPLICIT=0
SKIP_VLM=0
TRUST_REMOTE_FLAG=()
PORT=8000

while [[ $# -gt 0 ]]; do
  case "$1" in
    --download-only) DOWNLOAD_ONLY=1; shift ;;
    --real-weights) LOAD_FORMAT="auto"; shift ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --model-q25) MODEL_Q25="$2"; Q25_EXPLICIT=1; shift 2 ;;
    --model-vlm) MODEL_VLM="$2"; VLM_EXPLICIT=1; shift 2 ;;
    --skip-vlm) SKIP_VLM=1; shift ;;
    --trust-remote-code) TRUST_REMOTE_FLAG=(--trust-remote-code); shift ;;
    --port) PORT="$2"; shift 2 ;;
    *) echo "[ERROR] unknown arg: $1"; exit 1 ;;
  esac
done

if [[ "$DOWNLOAD_ONLY" -eq 1 ]]; then
  TARGET="${MODEL_DIR:-$ROOT/models}"
  mkdir -p "$TARGET"
  MIN_MB=40960
  if [[ "$SKIP_VLM" -eq 1 ]]; then MIN_MB=20480; fi
  FREE_MB="$(df -Pm "$TARGET" | awk 'NR==2{print $4}' || echo 0)"
  if [[ "${FREE_MB:-0}" -lt "$MIN_MB" ]]; then
    echo "[ERROR] Less than $((MIN_MB / 1024)) GB free on $TARGET (${FREE_MB} MB); point --model-dir to data disk or add --skip-vlm."
    exit 2
  fi
  MODELS=("$MODEL_Q25")
  if [[ "$SKIP_VLM" -eq 0 ]]; then MODELS+=("$MODEL_VLM"); fi
  echo "[INFO] Pre-downloading weights via ModelScope into $TARGET (free=${FREE_MB} MB): ${MODELS[*]}"
  python3 - "$TARGET" "${MODELS[@]}" <<'PY'
import sys
from modelscope import snapshot_download

target, models = sys.argv[1], sys.argv[2:]
for m in models:
    out = snapshot_download(m, cache_dir=target)
    print(f"[OK] {m} -> {out}")
PY
  exit 0
fi

mkdir -p benchmarks/serving
export GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 || echo unknown)"

if [[ -n "$MODEL_DIR" ]]; then
  if [[ "$Q25_EXPLICIT" -eq 0 ]]; then
    for cand in \
      "$MODEL_DIR/Qwen/Qwen2___5-7B-Instruct" \
      "$MODEL_DIR/Qwen/Qwen2.5-7B-Instruct" \
      "$MODEL_DIR/Qwen2___5-7B-Instruct" \
      "$MODEL_DIR/Qwen2.5-7B-Instruct"; do
      if [[ -d "$cand" ]]; then MODEL_Q25="$cand"; break; fi
    done
  fi
  if [[ "$VLM_EXPLICIT" -eq 0 ]]; then
    for cand in \
      "$MODEL_DIR/Qwen/Qwen3-VL-8B-Instruct" \
      "$MODEL_DIR/Qwen3-VL-8B-Instruct"; do
      if [[ -d "$cand" ]]; then MODEL_VLM="$cand"; break; fi
    done
  fi
fi

SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    if kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "[INFO] Stopping vLLM server tree (pid=$SERVER_PID)..."
      kill -TERM -- "-${SERVER_PID}" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
      pkill -TERM -P "$SERVER_PID" 2>/dev/null || true
      sleep 2
      kill -KILL -- "-${SERVER_PID}" 2>/dev/null || kill -KILL "$SERVER_PID" 2>/dev/null || true
      pkill -KILL -P "$SERVER_PID" 2>/dev/null || true
      wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
  fi
}
trap cleanup EXIT INT TERM

echo "[INFO] Starting vLLM server on 127.0.0.1:${PORT} for ${MODEL_Q25} (load_format=${LOAD_FORMAT})..."
SERVE_CMD=(vllm serve "$MODEL_Q25"
  --host 127.0.0.1
  --port "$PORT"
  --dtype bfloat16
  --load-format "$LOAD_FORMAT"
  --enable-prefix-caching
  --max-model-len 4096
  --gpu-memory-utilization 0.90)
if [[ ${#TRUST_REMOTE_FLAG[@]} -gt 0 ]]; then SERVE_CMD+=(--trust-remote-code); fi

if command -v setsid >/dev/null 2>&1; then
  setsid "${SERVE_CMD[@]}" > benchmarks/serving/vllm_server.log 2>&1 &
else
  "${SERVE_CMD[@]}" > benchmarks/serving/vllm_server.log 2>&1 &
fi
SERVER_PID=$!

READY=0
for i in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "[INFO] Server ready (${i}s)."
    READY=1
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] vLLM server exited early. Last 40 lines:"
    tail -n 40 benchmarks/serving/vllm_server.log
    exit 10
  fi
  sleep 1
done
if [[ "$READY" -ne 1 ]]; then
  echo "[ERROR] vLLM server /health timed out after 180s. Last 40 lines:"
  tail -n 40 benchmarks/serving/vllm_server.log
  exit 10
fi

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

cleanup
sleep 3

if [[ "$SKIP_VLM" -eq 0 ]]; then
  echo "[INFO] Running Qwen3-VL-8B modality breakdown (load_format=${LOAD_FORMAT})..."
  python3 serving_bench/bench_vlm_breakdown.py \
    --model "$MODEL_VLM" \
    --load-format "$LOAD_FORMAT" \
    --gpu-name "$GPU_NAME" \
    "${TRUST_REMOTE_FLAG[@]}" \
    --out benchmarks/serving/qwen3_vl_8b_breakdown.json
fi

echo "[DONE] Serving benchmarks complete -> benchmarks/serving/"
