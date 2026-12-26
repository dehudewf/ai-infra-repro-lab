#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p benchmarks/ncu benchmarks/nsys benchmarks/torch_profiler benchmarks/cuda_raw

if [[ ! -x build/hgemm_bench ]]; then
  echo "[ERROR] Run scripts/01_run_cuda_bench.sh first to compile binaries."
  exit 1
fi

# Auto-discover Nsight binaries even when /opt/nvidia/* is not on PATH.
if ! command -v nsys >/dev/null 2>&1; then
  NSYS_CAND="$(find /opt/nvidia /usr/local -maxdepth 4 -name nsys -type f 2>/dev/null | head -n1 || true)"
  if [[ -n "$NSYS_CAND" ]]; then export PATH="$(dirname "$NSYS_CAND"):$PATH"; fi
fi
if ! command -v ncu >/dev/null 2>&1; then
  NCU_CAND="$(find /opt/nvidia /usr/local -maxdepth 4 -name ncu -type f 2>/dev/null | head -n1 || true)"
  if [[ -n "$NCU_CAND" ]]; then export PATH="$(dirname "$NCU_CAND"):$PATH"; fi
fi

# Compile-time resource report (-Xptxas -v) + -lineinfo (ZERO PMU/root needed!).
# Captures exact registers/thread, register spills (lmem), and static SMEM for every step.
NVTX_FLAG=""
if command -v nvcc >/dev/null 2>&1; then
  CUDA_INC="$(dirname "$(command -v nvcc)")/../include"
  if [[ -f "${CUDA_INC}/nvtx3/nvToolsExt.h" || -f /usr/include/nvtx3/nvToolsExt.h ]]; then
    NVTX_FLAG="-DUSE_NVTX"
  fi
  CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '. ' || true)"
  ARCH="sm_${CC:-89}"
  echo "[INFO] Rebuilding profiling binaries (-lineinfo -Xptxas=-v ${NVTX_FLAG}, -arch=${ARCH})..."
  EXTRA_FLAGS=(-O3 -std=c++17 -arch="$ARCH" -lineinfo -Xptxas=-v)
  if [[ -n "$NVTX_FLAG" ]]; then EXTRA_FLAGS+=("$NVTX_FLAG"); fi
  {
    echo "=== ptxas resource usage (regs/thread, spills, SMEM bytes) ==="
    echo "--- rmsnorm ---"
    nvcc "${EXTRA_FLAGS[@]}" kernels/rmsnorm/rmsnorm_bench.cu -o build/rmsnorm_bench_prof 2>&1 || true
    echo "--- rope_qknorm ---"
    nvcc "${EXTRA_FLAGS[@]}" kernels/rope_qknorm/rope_qknorm_bench.cu -o build/rope_qknorm_bench_prof 2>&1 || true
    echo "--- hgemm ---"
    nvcc "${EXTRA_FLAGS[@]}" kernels/hgemm/hgemm_bench.cu -lcublas -o build/hgemm_bench_prof 2>&1 || true
    echo "--- flash_attn ---"
    nvcc "${EXTRA_FLAGS[@]}" kernels/flash_attn/flash_attn_fwd_bench.cu -o build/flash_attn_fwd_bench_prof 2>&1 || true
    echo "--- llama_engine ---"
    nvcc "${EXTRA_FLAGS[@]}" -DENGINE_USE_CUDA -Iengine/include \
      engine/src/main.cpp engine/src/cpu_backend.cpp engine/src/transformer_engine.cpp engine/src/gpu_backend.cu \
      -o build/llama_engine_prof 2>&1 || true
  } > benchmarks/cuda_raw/ptxas_resource_usage.log
  echo "[DONE] Compile-time register/spill/SMEM report -> benchmarks/cuda_raw/ptxas_resource_usage.log"
fi

BIN_RMS="${ROOT}/build/rmsnorm_bench"; [[ -x build/rmsnorm_bench_prof ]] && BIN_RMS="${ROOT}/build/rmsnorm_bench_prof"
BIN_ROPE="${ROOT}/build/rope_qknorm_bench"; [[ -x build/rope_qknorm_bench_prof ]] && BIN_ROPE="${ROOT}/build/rope_qknorm_bench_prof"
BIN_HGEMM="${ROOT}/build/hgemm_bench"; [[ -x build/hgemm_bench_prof ]] && BIN_HGEMM="${ROOT}/build/hgemm_bench_prof"
BIN_FA2="${ROOT}/build/flash_attn_fwd_bench"; [[ -x build/flash_attn_fwd_bench_prof ]] && BIN_FA2="${ROOT}/build/flash_attn_fwd_bench_prof"
BIN_ENG="${ROOT}/build/llama_engine"; [[ -x build/llama_engine_prof ]] && BIN_ENG="${ROOT}/build/llama_engine_prof"

# 1. Cold-L2 vs Hot-L2 comparison (reproduces & fixes L2-hit > HBM-peak artifact!)
echo "[INFO] Running Hot-L2 vs Cold-L2 comparison -> benchmarks/cuda_raw/cold_vs_hot_l2.log"
{
  echo "=== RMSNorm 2048x4096 (HOT L2) ==="
  "$BIN_RMS" --rows 2048 --hidden 4096 --warmup 20 --repeats 100 --flush-l2 0
  echo "=== RMSNorm 2048x4096 (COLD L2, 128MB flush outside event window) ==="
  "$BIN_RMS" --rows 2048 --hidden 4096 --warmup 5 --repeats 30 --flush-l2 1
  echo "=== RMSNorm 2048x8192 (HOT vs COLD L2) ==="
  "$BIN_RMS" --rows 2048 --hidden 8192 --warmup 20 --repeats 100 --flush-l2 0
  "$BIN_RMS" --rows 2048 --hidden 8192 --warmup 5 --repeats 30 --flush-l2 1
  echo "=== HGEMM Negative Controls: v0 vs v1_smem (512x4096x4096), padding +0/+1/+8, uint2 vs uint4, 256^3 wave quantization ==="
  "$BIN_HGEMM" --m 512 --n 4096 --k 4096 --only-ver v0_naive,v1_smem_tile,v2_nopad,v2_pad1,v2_reg_block_2d,v3_double_buf_vec,v3_uint4,v4_wmma_tc,v5_cublas_tc
  "$BIN_HGEMM" --m 256 --n 256 --k 256 --only-ver v0_naive,v1_smem_tile,v2_nopad,v2_pad1,v2_reg_block_2d,v3_double_buf_vec,v3_uint4,v4_wmma_tc,v5_cublas_tc
  "$BIN_HGEMM" --m 4096 --n 4096 --k 4096 --only-ver v2_nopad,v2_pad1,v2_reg_block_2d,v3_double_buf_vec,v3_uint4,v4_wmma_tc,v5_cublas_tc --warmup 5 --repeats 20
  echo "=== FlashAttn2 SMEM padding +0 vs +8 (seq=1024, COLD L2) ==="
  "$BIN_FA2" --bh 16 --seq 1024 --include-pad8 --flush-l2 1 --warmup 3 --repeats 10
} | tee benchmarks/cuda_raw/cold_vs_hot_l2.log

# 2. Nsight Compute (auto-fallback to Plan 2 checklist if cloud container blocks PMU counters)
if command -v ncu >/dev/null 2>&1; then
  echo "[INFO] Probing ncu counter permissions..."
  if ncu --set default -f --launch-skip 1 --launch-count 1 -o benchmarks/ncu/probe \
       "$BIN_RMS" --rows 512 --hidden 4096 --warmup 0 --repeats 1 --only-ver v3_vec_warp \
       > benchmarks/ncu/probe.log 2>&1; then
    echo "[INFO] ncu OK! Capturing full-ladder Roofline + bank conflict + stall CSVs..."
    NCU_METRICS="sm__throughput.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes.sum,lts__t_sector_hit_rate.pct,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,launch__occupancy_limit_registers,launch__occupancy_limit_shared_mem,smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct"
    ncu --csv --metrics "$NCU_METRICS" --launch-count 32 -f -o benchmarks/ncu/hgemm_4096_full_ladder \
      "$BIN_HGEMM" --m 4096 --n 4096 --k 4096 --only-ver v1_smem_tile,v2_nopad,v2_pad1,v2_reg_block_2d,v3_double_buf_vec,v3_uint4,v4_wmma_tc,v5_cublas_tc --warmup 0 --repeats 1 \
      > benchmarks/ncu/hgemm_4096_full_ladder.csv 2> benchmarks/ncu/hgemm_4096_full_ladder.err || true
    ncu --set roofline --section SpeedOfLight --section MemoryWorkloadAnalysis --section WarpStateStats \
      --launch-count 12 -f -o benchmarks/ncu/hgemm_512_v0_vs_v1 \
      "$BIN_HGEMM" --m 512 --n 4096 --k 4096 --only-ver v0_naive,v1_smem_tile --warmup 0 --repeats 1 \
      > benchmarks/ncu/hgemm_512_v0_vs_v1.log 2>&1 || true
    # ncu flushes L2 by default (--cache-control all); omit --flush-l2 1 so memset kernels don't consume --launch-count.
    ncu --csv --metrics "$NCU_METRICS" --launch-count 12 -f -o benchmarks/ncu/rmsnorm_2048x4096_ladder \
      "$BIN_RMS" --rows 2048 --hidden 4096 --dtype fp16 --warmup 0 --repeats 1 \
      > benchmarks/ncu/rmsnorm_2048x4096_ladder.csv 2> benchmarks/ncu/rmsnorm_2048x4096_ladder.err || true
    ncu --csv --metrics "$NCU_METRICS" --launch-count 12 -f -o benchmarks/ncu/rope_qknorm_s1 \
      "$BIN_ROPE" --batch-seq 1 --nq 32 --nkv 8 --head-dim 128 --warmup 0 --repeats 1 \
      > benchmarks/ncu/rope_qknorm_s1.csv 2> benchmarks/ncu/rope_qknorm_s1.err || true
    ncu --csv --metrics "$NCU_METRICS" --launch-count 12 -f -o benchmarks/ncu/rope_qknorm_s2048 \
      "$BIN_ROPE" --batch-seq 2048 --nq 32 --nkv 8 --head-dim 128 --warmup 0 --repeats 1 \
      > benchmarks/ncu/rope_qknorm_s2048.csv 2> benchmarks/ncu/rope_qknorm_s2048.err || true
    ncu --csv --metrics "$NCU_METRICS" --launch-count 8 -f -o benchmarks/ncu/fa2_s1024_pad_ablation \
      "$BIN_FA2" --bh 16 --seq 1024 --include-pad8 --warmup 0 --repeats 1 \
      > benchmarks/ncu/fa2_s1024_pad_ablation.csv 2> benchmarks/ncu/fa2_s1024_pad_ablation.err || true
    if [[ -f kernels/triton_ops/bench_triton_vs_cuda.py ]] && python3 -c "import torch, triton; assert torch.cuda.is_available()" >/dev/null 2>&1; then
      ncu --csv --metrics "$NCU_METRICS" --kernel-name "regex:rmsnorm_fwd_kernel|softmax_fwd_kernel" \
        --launch-count 4 -f -o benchmarks/ncu/triton_rmsnorm_softmax \
        python3 kernels/triton_ops/bench_triton_vs_cuda.py --rows 2048 --hidden 4096 --only-once \
        > benchmarks/ncu/triton_rmsnorm_softmax.csv 2> benchmarks/ncu/triton_rmsnorm_softmax.err || true
    fi
    rm -f benchmarks/ncu/probe.ncu-rep benchmarks/ncu/probe.log
  else
    echo "[WARN] ncu blocked (likely ERR_NVGPUCTRPERM in shared cloud container). Keeping probe.log & running nsys + torch.profiler."
    cat > benchmarks/ncu/PLAN2_COUNTERS.md <<'MD'
# ncu Blocked (PMU Restricted) — Target Bare-Metal Counters
- Throughput wall: `sm__throughput.avg.pct_of_peak_sustained_elapsed` vs `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`
- Real HBM vs L2: `dram__bytes.sum`, `lts__t_sector_hit_rate.pct`
- Bank conflicts: `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`, `..._st.sum`
- Warp stalls: `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`, `..._barrier_per_warp_active.pct`
- Occupancy limiters: `launch__occupancy_limit_registers`, `launch__occupancy_limit_shared_mem`, `launch__occupancy_limit_warps`
- Global coalescing: `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct`
MD
  fi
else
  echo "[INFO] ncu not found (tip: install nsight-compute or run on bare-metal VM); skipping."
fi

# 3. Nsight Systems timelines (works in most unprivileged cloud containers!)
if command -v nsys >/dev/null 2>&1; then
  echo "[INFO] Capturing nsys timelines (llama_engine / rope_qknorm / hgemm / flash_attn)..."
  run_nsys() {
    local tag="$1"; shift
    nsys profile -t cuda,nvtx,osrt --force-overwrite=true -o "benchmarks/nsys/${tag}" "$@" \
      > "benchmarks/nsys/${tag}.log" 2>&1 || true
    if [[ -f "benchmarks/nsys/${tag}.nsys-rep" ]]; then
      nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
        "benchmarks/nsys/${tag}.nsys-rep" \
        > "benchmarks/nsys/${tag}_stats.txt" 2>&1 || true
      echo "[DONE] nsys stats -> benchmarks/nsys/${tag}_stats.txt"
    fi
  }
  run_nsys llama_engine_argmax "$BIN_ENG" --backend gpu --layers 2 --hidden 128 --ffn 352 \
    --n-heads 4 --n-kv-heads 2 --head-dim 32 --vocab 256 --max-seq 64 --prompt-len 8 --gen-steps 8 \
    --ablate-vocab 32000 --ablate-steps 64
  run_nsys rope_qknorm_s1 "$BIN_ROPE" --batch-seq 1 --nq 32 --nkv 8 --head-dim 128 --warmup 5 --repeats 30
  run_nsys hgemm_512_neg "$BIN_HGEMM" --m 512 --n 4096 --k 4096 --only-ver v0_naive,v1_smem_tile,v2_nopad,v2_pad1,v2_reg_block_2d,v3_double_buf_vec,v3_uint4,v4_wmma_tc,v5_cublas_tc --warmup 2 --repeats 5
  run_nsys fa2_s1024 "$BIN_FA2" --bh 16 --seq 1024 --include-pad8 --warmup 2 --repeats 5
  run_nsys rmsnorm_hot_vs_cold "$BIN_RMS" --rows 2048 --hidden 4096 --dtype fp16 --flush-l2 1 --warmup 2 --repeats 10
else
  echo "[INFO] nsys not found (tip: install nsight-systems-cli); skipping."
fi

# 4. Privilege-free torch.profiler Chrome trace (works even without ncu/nsys!)
if python3 -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  echo "[INFO] Capturing torch.profiler Chrome trace -> benchmarks/torch_profiler/"
  python3 - <<'PY' | tee benchmarks/torch_profiler/summary.txt || true
import torch, json
from pathlib import Path
out = Path("benchmarks/torch_profiler")
out.mkdir(parents=True, exist_ok=True)
x = torch.randn(2048, 4096, device="cuda", dtype=torch.float16)
w = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
q = torch.randn(16, 1024, 128, device="cuda", dtype=torch.float16)
k = torch.randn(16, 1024, 128, device="cuda", dtype=torch.float16)
v = torch.randn(16, 1024, 128, device="cuda", dtype=torch.float16)
for _ in range(5):
    _ = torch.matmul(x, w)
    _ = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
torch.cuda.synchronize()
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    profile_memory=True,
) as prof:
    with torch.profiler.record_function("hgemm_2048x4096x4096"):
        _ = torch.matmul(x, w)
    with torch.profiler.record_function("sdpa_causal_16x1024x128"):
        _ = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    with torch.profiler.record_function("rmsnorm_ref"):
        _ = x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).half()
    torch.cuda.synchronize()
prof.export_chrome_trace(str(out / "cuda_ops_trace.json"))
print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
PY
  if [[ -f kernels/triton_ops/bench_triton_vs_cuda.py ]] && python3 -c "import triton" >/dev/null 2>&1; then
    echo "[INFO] Profiling Triton RMSNorm & Softmax (kernels/triton_ops/bench_triton_vs_cuda.py)..."
    python3 kernels/triton_ops/bench_triton_vs_cuda.py --rows 2048 --hidden 4096 \
      --ext-csv benchmarks/torch_profiler/triton_2048x4096.csv \
      > benchmarks/torch_profiler/triton_summary.txt 2>&1 || true
    if command -v nsys >/dev/null 2>&1; then
      nsys profile -t cuda,nvtx,osrt --force-overwrite=true -o benchmarks/nsys/triton_rmsnorm_softmax \
        python3 kernels/triton_ops/bench_triton_vs_cuda.py --rows 2048 --hidden 4096 \
        > benchmarks/nsys/triton_rmsnorm_softmax.log 2>&1 || true
      if [[ -f benchmarks/nsys/triton_rmsnorm_softmax.nsys-rep ]]; then
        nsys stats --report cuda_gpu_kern_sum benchmarks/nsys/triton_rmsnorm_softmax.nsys-rep \
          > benchmarks/nsys/triton_rmsnorm_softmax_stats.txt 2>&1 || true
      fi
    fi
  fi
fi

echo "[DONE] Profiling artifacts saved under benchmarks/{cuda_raw,ncu,nsys,torch_profiler}/"