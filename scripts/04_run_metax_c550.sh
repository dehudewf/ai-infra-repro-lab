#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p build benchmarks/metax_raw

for env_sh in /opt/maca/env.sh /opt/maca/tools/cu-bridge/env.sh; do
  if [[ -f "$env_sh" ]]; then
    set +u
    source "$env_sh"
    set -u
  fi
done
if [[ -d /opt/maca ]]; then
  export MACA_PATH="${MACA_PATH:-/opt/maca}"
  export LD_LIBRARY_PATH="/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/tools/cu-bridge/lib:${LD_LIBRARY_PATH:-}"
  export PATH="/opt/maca/tools/cu-bridge/bin:/opt/maca/bin:/opt/maca/mxgpu_llvm/bin:$PATH"
fi
if [[ -d /opt/maca/tools/cu-bridge ]]; then
  export CUCC_PATH="${CUCC_PATH:-/opt/maca/tools/cu-bridge}"
  export CUDA_PATH="${CUDA_PATH:-/opt/maca/tools/cu-bridge}"
fi

echo "[INFO] Collecting MetaX C550 environment snapshot..."
python3 scripts/00_collect_env.py --tag metax_c550

LOG="benchmarks/metax_raw/c550_probe_$(date -u +%Y%m%d_%H%M%S).log"
{
  echo "=== Tool Probe ==="
  for t in mx-smi cucc nvcc htcc mxcc hipcc maca_info mcTracer mctracer mcprof maca_prof; do
    if command -v "$t" >/dev/null 2>&1; then echo "FOUND: $t -> $(command -v "$t")"; else echo "MISSING: $t"; fi
  done
  if command -v mx-smi >/dev/null 2>&1; then
    echo "=== mx-smi ==="
    mx-smi | head -n 40 || true
  fi
  echo "MACA_PATH=${MACA_PATH:-unset} CUCC_PATH=${CUCC_PATH:-unset} CUDA_PATH=${CUDA_PATH:-unset}"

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

  echo "=== MetaX GPU Build (prefer cu-bridge cucc/nvcc over raw mxcc) ==="
  GPU_CC=""
  for c in cucc nvcc htcc mxcc; do
    if command -v "$c" >/dev/null 2>&1; then GPU_CC="$c"; break; fi
  done

  if [[ -n "$GPU_CC" ]]; then
    echo "[INFO] Selected compiler: $GPU_CC ($(command -v "$GPU_CC"))"
    $GPU_CC --version 2>&1 | head -n 5 || true
    $GPU_CC -O3 -std=c++17 -DENGINE_WAVE64 kernels/rmsnorm/rmsnorm_bench.cu -o build/rmsnorm_c550 || echo "[WARN] rmsnorm_c550 build failed"
    $GPU_CC -O3 -std=c++17 -DENGINE_WAVE64 kernels/rope_qknorm/rope_qknorm_bench.cu -o build/rope_qknorm_c550 || echo "[WARN] rope_qknorm_c550 build failed"
    $GPU_CC -O3 -std=c++17 -DENGINE_WAVE64 kernels/hgemm/hgemm_bench.cu -lcublas -o build/hgemm_c550 || echo "[WARN] hgemm_c550 build failed"
    $GPU_CC -O3 -std=c++17 -DENGINE_WAVE64 kernels/flash_attn/flash_attn_fwd_bench.cu -o build/flash_attn_c550 || echo "[WARN] flash_attn_c550 build failed"
    $GPU_CC -O3 -std=c++17 -DENGINE_USE_MACA -Iengine/include \
      engine/src/main.cpp engine/src/cpu_backend.cpp engine/src/transformer_engine.cpp engine/src/gpu_backend.cu \
      -o build/llama_engine_c550 || echo "[WARN] llama_engine_c550 build failed"

    if [[ -x build/rmsnorm_c550 ]]; then
      for spec in "1 4096" "16 4096" "512 3584" "512 4096" "2048 4096" "2048 8192" "128 3075"; do
        read -r r h <<< "$spec"
        ./build/rmsnorm_c550 --rows "$r" --hidden "$h" --warmup 20 --repeats 100 \
          --summary-csv benchmarks/summary.csv --ext-csv benchmarks/summary_extended.csv || echo "[WARN] rmsnorm_c550 exited $?"
      done
    fi
    if [[ -x build/rope_qknorm_c550 ]]; then
      for spec in "1 32 8 128" "32 32 8 128" "512 32 8 128" "2048 32 8 128" "512 32 32 128"; do
        read -r bs nq nkv hd <<< "$spec"
        ./build/rope_qknorm_c550 --batch-seq "$bs" --nq "$nq" --nkv "$nkv" --head-dim "$hd" \
          --summary-csv benchmarks/summary.csv --ext-csv benchmarks/summary_extended.csv || echo "[WARN] rope_qknorm_c550 exited $?"
      done
    fi
    if [[ -x build/hgemm_c550 ]]; then
      for spec in "256 256 256" "512 4096 4096" "1024 11008 4096" "2048 2048 2048" "4096 4096 4096"; do
        read -r m n k <<< "$spec"
        ./build/hgemm_c550 --m "$m" --n "$n" --k "$k" --warmup 10 --repeats 30 \
          --summary-csv benchmarks/summary.csv --ext-csv benchmarks/summary_extended.csv || echo "[WARN] hgemm_c550 exited $?"
      done
    fi
    if [[ -x build/llama_engine_c550 ]]; then
      ./build/llama_engine_c550 --backend verify --layers 2 --hidden 128 --ffn 352 --n-heads 4 --n-kv-heads 2 \
        --head-dim 32 --vocab 256 --max-seq 64 --prompt-len 8 --gen-steps 8 \
        --ablate-vocab 32000 --ablate-steps 256 --gpu-label "MetaX_C550" \
        --ext-csv benchmarks/summary_extended.csv
    fi

    # Additive cold-L2 & HGEMM negative-control checks (separate log; does not alter baseline CSV)
    {
      echo "=== C550 Cold-L2 vs Hot-L2 & Bank-Conflict Negative Control ==="
      if [[ -x build/rmsnorm_c550 ]]; then
        ./build/rmsnorm_c550 --rows 2048 --hidden 8192 --warmup 5 --repeats 30 --flush-l2 1
      fi
      if [[ -x build/hgemm_c550 ]]; then
        ./build/hgemm_c550 --m 4096 --n 4096 --k 4096 --only-ver v2_nopad,v2_pad1,v2_reg_block_2d,v3_double_buf_vec,v3_uint4 --warmup 5 --repeats 20
      fi
      MCTRACER_BIN="$(command -v mcTracer || command -v mctracer || true)"
      if [[ -n "$MCTRACER_BIN" ]]; then
        mkdir -p benchmarks/metax_raw/mctracer
        echo "=== ${MCTRACER_BIN} capture (-t api,stream: rmsnorm / rope / hgemm / flash_attn / llama_engine) ==="
        if [[ -x build/rmsnorm_c550 ]]; then
          "$MCTRACER_BIN" -t api,stream --odname benchmarks/metax_raw/mctracer --name rmsnorm_cold ./build/rmsnorm_c550 --rows 2048 --hidden 4096 --dtype fp16 --flush-l2 1 --warmup 1 --repeats 5 || echo "[WARN] mcTracer rmsnorm exited $?"
        fi
        if [[ -x build/rope_qknorm_c550 ]]; then
          "$MCTRACER_BIN" -t api,stream --odname benchmarks/metax_raw/mctracer --name rope_s1 ./build/rope_qknorm_c550 --batch-seq 1 --nq 32 --nkv 8 --head-dim 128 --warmup 1 --repeats 5 || echo "[WARN] mcTracer rope exited $?"
        fi
        if [[ -x build/hgemm_c550 ]]; then
          "$MCTRACER_BIN" -t api,stream --odname benchmarks/metax_raw/mctracer --name hgemm_4096 ./build/hgemm_c550 --m 4096 --n 4096 --k 4096 --only-ver v1_smem_tile,v2_nopad,v2_pad1,v2_reg_block_2d,v3_double_buf_vec,v3_uint4,v5_cublas_tc --warmup 1 --repeats 3 || echo "[WARN] mcTracer hgemm exited $?"
        fi
        if [[ -x build/flash_attn_c550 ]]; then
          "$MCTRACER_BIN" -t api,stream --odname benchmarks/metax_raw/mctracer --name fa2_s1024 ./build/flash_attn_c550 --bh 16 --seq 1024 --include-pad8 --warmup 1 --repeats 3 || echo "[WARN] mcTracer flash_attn exited $?"
        fi
        if [[ -x build/llama_engine_c550 ]]; then
          "$MCTRACER_BIN" -t api,stream --odname benchmarks/metax_raw/mctracer --name llama_engine ./build/llama_engine_c550 --backend gpu --layers 2 --hidden 128 --ffn 352 \
            --n-heads 4 --n-kv-heads 2 --head-dim 32 --vocab 256 --max-seq 64 --prompt-len 8 --gen-steps 8 \
            --ablate-vocab 32000 --ablate-steps 32 || echo "[WARN] mcTracer engine exited $?"
        fi
      else
        echo "[INFO] mcTracer unavailable; trying torch.profiler fallback on MetaX GPU..."
      fi
      if python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        echo "=== MetaX torch.profiler Chrome trace ==="
        python3 - <<'PY' || true
import torch
from pathlib import Path
out = Path("benchmarks/metax_raw/torch_profiler")
out.mkdir(parents=True, exist_ok=True)
x = torch.randn(2048, 4096, device="cuda", dtype=torch.float16)
w = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
for _ in range(5):
    _ = torch.matmul(x, w)
torch.cuda.synchronize()
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
) as prof:
    with torch.profiler.record_function("c550_hgemm_2048x4096x4096"):
        _ = torch.matmul(x, w)
    with torch.profiler.record_function("c550_rmsnorm_ref"):
        _ = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).half()
    torch.cuda.synchronize()
prof.export_chrome_trace(str(out / "c550_torch_trace.json"))
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=15))
PY
      fi
    } > benchmarks/metax_raw/cold_l2_and_trace.log 2>&1 || true
  else
    echo "[INFO] No MACA/CUDA compiler found in PATH (Python/API-only container)."
  fi

  echo "=== Python / PyTorch / vLLM-metax Check (with OpenMPI lib probe) ==="
  MPI_LIB="$(find /usr /opt -name 'libmpi.so.40' -printf '%h\n' 2>/dev/null | head -n1 || true)"
  if [[ -n "$MPI_LIB" ]]; then
    echo "[INFO] Adding OpenMPI lib dir: $MPI_LIB"
    export LD_LIBRARY_PATH="${MPI_LIB}:${LD_LIBRARY_PATH:-}"
  fi
  for py in python3 /opt/conda/bin/python3 /opt/conda/envs/*/bin/python /opt/venv/bin/python /usr/local/bin/python3; do
    if [[ -x "$py" ]] || command -v "$py" >/dev/null 2>&1; then
      echo "-- Checking: $py"
      "$py" -c '
for mod in ("torch", "vllm", "vllm_metax"):
    try:
        m = __import__(mod)
        print(" ", mod, getattr(m, "__version__", "installed"))
    except Exception as e:
        print(" ", mod, "UNAVAILABLE:", e)
' 2>/dev/null || true
    fi
  done
} | tee "$LOG"

echo "[DONE] MetaX C550 log saved -> $LOG"
