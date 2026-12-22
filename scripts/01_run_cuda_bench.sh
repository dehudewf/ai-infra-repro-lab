#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p build benchmarks/cuda_raw
SUMMARY_CSV="benchmarks/summary.csv"
EXT_CSV="benchmarks/summary_extended.csv"
RAW_LOG="benchmarks/cuda_raw/cuda_bench_$(date -u +%Y%m%d_%H%M%S).log"

if ! command -v nvcc >/dev/null 2>&1; then
  echo "[ERROR] nvcc not found. Run this script on an NVIDIA GPU machine (e.g., A100 80GB)."
  exit 1
fi

CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ' || true)"
ARCH="sm_${CC:-80}"
export GPU_DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 || echo unknown)"
echo "[INFO] Compiling CUDA targets with -arch=${ARCH} (driver=${GPU_DRIVER_VERSION})"

nvcc -O3 -std=c++17 -arch="$ARCH" kernels/rmsnorm/rmsnorm_bench.cu -o build/rmsnorm_bench
nvcc -O3 -std=c++17 -arch="$ARCH" kernels/rope_qknorm/rope_qknorm_bench.cu -o build/rope_qknorm_bench
nvcc -O3 -std=c++17 -arch="$ARCH" kernels/hgemm/hgemm_bench.cu -lcublas -o build/hgemm_bench
nvcc -O3 -std=c++17 -arch="$ARCH" -DUSE_CUDA -Icpp_infer_micro/include \
  cpp_infer_micro/src/llama_micro_bench.cpp \
  cpp_infer_micro/src/cpu_backend.cpp \
  cpp_infer_micro/src/gpu_argmax_reuse.cu \
  -o build/llama_micro_bench

echo "[INFO] Running benchmarks -> ${RAW_LOG}"
{
  echo "=== RMSNorm ==="
  python3 -c '
import json
cfg = json.load(open("configs/cuda_kernels.json"))
for s in cfg["rmsnorm_shapes"]:
    print(s["rows"], s["hidden_dim"], cfg["warmup"], cfg["repeats"])
' | while read -r rows hidden warmup repeats; do
    ./build/rmsnorm_bench --rows "$rows" --hidden "$hidden" --warmup "$warmup" --repeats "$repeats" \
      --summary-csv "$SUMMARY_CSV" --ext-csv "$EXT_CSV"
  done

  echo "=== QK-Norm + RoPE (Qwen3 / LLaMA2) ==="
  python3 -c '
import json
cfg = json.load(open("configs/cuda_kernels.json"))
for s in cfg["rope_qknorm_shapes"]:
    print(s["batch_seq"], s["num_q_heads"], s["num_kv_heads"], s["head_dim"], cfg["warmup"], cfg["repeats"])
' | while read -r bs nq nkv hd warmup repeats; do
    ./build/rope_qknorm_bench --batch-seq "$bs" --nq "$nq" --nkv "$nkv" --head-dim "$hd" \
      --warmup "$warmup" --repeats "$repeats" --summary-csv "$SUMMARY_CSV" --ext-csv "$EXT_CSV"
  done

  echo "=== HGEMM (FP16 -> FP32 acc vs cuBLAS) ==="
  python3 -c '
import json
cfg = json.load(open("configs/cuda_kernels.json"))
for s in cfg["hgemm_shapes"]:
    print(s["M"], s["N"], s["K"])
' | while read -r M N K; do
    ./build/hgemm_bench --m "$M" --n "$N" --k "$K" --warmup 10 --repeats 40 \
      --summary-csv "$SUMMARY_CSV" --ext-csv "$EXT_CSV"
  done

  echo "=== C++ Micro-Engine (GPU Argmax + Token Buffer Reuse) ==="
  ./build/llama_micro_bench --vocab 32000 --hidden 4096 --steps 256 --warmup 32
} | tee "$RAW_LOG"

echo "[DONE] Logs: $RAW_LOG | Summary: $SUMMARY_CSV | Extended: $EXT_CSV"
