#!/usr/bin/env bash
set -euo pipefail

# One-click master runner for NVIDIA A100 80GB.
# Forward optional args (e.g., --real-weights --model-dir /root/autodl-tmp/models) to step 03.

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

python3 scripts/00_collect_env.py --tag a100_80gb
bash scripts/01_run_cuda_bench.sh
bash scripts/02_profile_cuda.sh
bash scripts/03_run_vllm_bench.sh "$@"
python3 scripts/05_plot_and_report.py --benchmarks-dir benchmarks --out-dir results

echo "============================================================"
echo "[ALL DONE] Pull back benchmarks/ and results/ to your Mac!"
echo "============================================================"
