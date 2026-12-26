#!/usr/bin/env bash
set -euo pipefail

# Ascend 910B2C (CANN 9.x) end-to-end profiling script for SoftplusCustom + torch_npu anomaly investigation.
# Steps:
#   1) Probe npu-smi, CANN version, msopgen, msprof
#   2) Optionally reproduce st=161001 using SOFTPLUS_ONLY_310B=1 (--repro-161001)
#   3) Build & profile BUFFER_NUM=1 (single buffer) vs BUFFER_NUM=2 (double buffer) across 1024..16M + 100003
#   4) Profile naive unclamped Exp overflow negative control (FP16 x>11.09 -> Inf/NaN)
#   5) Profile official torch_npu.nn.functional.softplus (16M FP16 vs FP32) with msprof PipeUtilization

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${ROOT}/benchmarks_ascend/ascend_raw"
WORK_DIR="/tmp/ascend_softplus_prof"
mkdir -p "$OUT_DIR" "$WORK_DIR"

REPRO_161001=0
if [[ "${1:-}" == "--repro-161001" ]]; then REPRO_161001=1; fi

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
fi

{
  echo "=== [1] Environment Probe ==="
  date -u
  npu-smi info || true
  which msopgen msprof cmake g++ || true
  cat /usr/local/Ascend/ascend-toolkit/latest/version.cfg 2>/dev/null || true
} | tee "${OUT_DIR}/prof_env_probe.log"

build_and_run_variant() {
  local tag="$1"
  local extra_cxx="$2"
  local extra_runner="$3"
  local proj="${WORK_DIR}/proj_${tag}"
  rm -rf "$proj"
  mkdir -p "$proj"

  cat > "${proj}/softplus_custom.json" <<'JSON'
[
  {
    "op": "SoftplusCustom",
    "input_desc": [{"name": "x", "param_type": "required", "format": ["ND"], "type": ["fp16", "fp32"]}],
    "output_desc": [{"name": "y", "param_type": "required", "format": ["ND"], "type": ["fp16", "fp32"]}]
  }
]
JSON
  msopgen gen -i "${proj}/softplus_custom.json" -c ai_core-ascend910b -lan cpp -out "${proj}/op"
  # CANN 9.2.1 msopgen bug: -c ai_core-ascend910b writes ASCEND_COMPUTE_UNIT="ascend910" in CMakePresets.json.
  sed -i 's/"value": "ascend910"/"value": "ascend910b"/g' "${proj}/op/CMakePresets.json"
  cp "${ROOT}/kernels/ascendc_softplus/op_host/softplus_tiling.h" "${proj}/op/op_host/"
  cp "${ROOT}/kernels/ascendc_softplus/op_host/softplus_tiling.h" "${proj}/op/op_kernel/"
  cp "${ROOT}/kernels/ascendc_softplus/op_host/softplus_custom.cpp" "${proj}/op/op_host/"
  cp "${ROOT}/kernels/ascendc_softplus/op_kernel/softplus_custom.cpp" "${proj}/op/op_kernel/"
  sed -i '1i #define ASCENDC_HOST_BUILD 1' "${proj}/op/op_host/softplus_custom.cpp"
  sed -i '1i #define ASCENDC_DEVICE_BUILD 1' "${proj}/op/op_kernel/softplus_custom.cpp"
  sed -i 's|#include "../op_host/softplus_tiling.h"|#include "softplus_tiling.h"|' "${proj}/op/op_kernel/softplus_custom.cpp"
  if [[ -n "$extra_cxx" ]]; then
    sed -i "1i ${extra_cxx}" "${proj}/op/op_host/softplus_custom.cpp"
    sed -i "1i ${extra_cxx}" "${proj}/op/op_kernel/softplus_custom.cpp"
  fi
  (cd "${proj}/op" && bash build.sh && ./build_out/custom_opp_*.run --install-path="${proj}/installed") || {
    echo "[WARN] variant=${tag} build/install failed (expected for repro_161001)."
    return 0
  }

  local OPP="${proj}/installed/vendors/customize"
  local INC="${ASCEND_HOME_PATH}/include"
  if [[ -f "${OPP}/bin/set_env.bash" ]]; then
    set +u; source "${OPP}/bin/set_env.bash"; set -u
  fi
  g++ -O3 -std=c++17 -DASCENDC_RUNNER_BUILD \
    -I"$INC" -I"${OPP}/op_api/include" \
    "${ROOT}/kernels/ascendc_softplus/op_runner/aclnn_runner.cpp" \
    -L"${ASCEND_HOME_PATH}/lib64" -L"${OPP}/op_api/lib" \
    -Wl,-rpath,"${OPP}/op_api/lib:${ASCEND_HOME_PATH}/lib64" \
    -lascendcl -lcust_opapi -lnnopbase -o "${proj}/aclnn_runner"

  export ASCEND_CUSTOM_OPP_PATH="$OPP"
  if command -v msprof >/dev/null 2>&1; then
    msprof --output="${OUT_DIR}/msprof_${tag}" --aic-metrics=PipeUtilization \
      --application="${proj}/aclnn_runner --dtype fp16 --label ${tag} ${extra_runner}" \
      > "${OUT_DIR}/run_${tag}_fp16.csv" 2>&1 || true
    msprof --output="${OUT_DIR}/msprof_${tag}_mem" --aic-metrics=Memory \
      --application="${proj}/aclnn_runner --dtype fp16 --label ${tag} ${extra_runner}" \
      > "${OUT_DIR}/run_${tag}_fp16_mem.log" 2>&1 || true
    msprof --output="${OUT_DIR}/msprof_${tag}_memub" --aic-metrics=MemoryUB \
      --application="${proj}/aclnn_runner --dtype fp16 --label ${tag} ${extra_runner}" \
      > "${OUT_DIR}/run_${tag}_fp16_memub.log" 2>&1 || true
    msprof --output="${OUT_DIR}/msprof_${tag}_fp32" --aic-metrics=PipeUtilization \
      --application="${proj}/aclnn_runner --dtype fp32 --label ${tag} ${extra_runner}" \
      > "${OUT_DIR}/run_${tag}_fp32.csv" 2>&1 || true
    find "${OUT_DIR}/msprof_${tag}" -name "op_summary_*.csv" -exec sh -c 'echo "=== $1 ==="; head -n 40 "$1"' _ {} \; \
      > "${OUT_DIR}/op_summary_${tag}_fp16.txt" 2>/dev/null || true
    find "${OUT_DIR}/msprof_${tag}_mem" -name "op_summary_*.csv" -exec sh -c 'echo "=== $1 ==="; head -n 40 "$1"' _ {} \; \
      > "${OUT_DIR}/op_summary_${tag}_fp16_mem.txt" 2>/dev/null || true
    find "${OUT_DIR}/msprof_${tag}_memub" -name "op_summary_*.csv" -exec sh -c 'echo "=== $1 ==="; head -n 40 "$1"' _ {} \; \
      > "${OUT_DIR}/op_summary_${tag}_fp16_memub.txt" 2>/dev/null || true
    find "${OUT_DIR}/msprof_${tag}_fp32" -name "op_summary_*.csv" -exec sh -c 'echo "=== $1 ==="; head -n 40 "$1"' _ {} \; \
      > "${OUT_DIR}/op_summary_${tag}_fp32.txt" 2>/dev/null || true
  else
    "${proj}/aclnn_runner" --dtype fp16 --label "$tag" $extra_runner > "${OUT_DIR}/run_${tag}_fp16.csv" 2>&1 || true
    "${proj}/aclnn_runner" --dtype fp32 --label "$tag" $extra_runner > "${OUT_DIR}/run_${tag}_fp32.csv" 2>&1 || true
  fi
}

if [[ "$REPRO_161001" -eq 1 ]]; then
  echo "=== [2] Reproduce st=161001 (ascend310b-only binary mismatch) ==="
  build_and_run_variant "repro_161001" "#define SOFTPLUS_ONLY_310B 1" "--warmup 1 --repeats 1"
fi

echo "=== [3] Dual-SoC SoftplusCustom: BUFFER_NUM=1 vs BUFFER_NUM=2 vs NAIVE_EXP ==="
build_and_run_variant "safe_b1" "#define SOFTPLUS_BUFFER_NUM 1u" ""
build_and_run_variant "safe_b2" "#define SOFTPLUS_BUFFER_NUM 2u" ""
build_and_run_variant "naive_exp" "#define SOFTPLUS_NAIVE_EXP 1" "--test-extreme --warmup 2 --repeats 5"

echo "=== [4] Official torch_npu softplus 16M FP16 vs FP32 under msprof PipeUtilization ==="
cat > "${WORK_DIR}/bench_torch_npu_prof.py" <<'PY'
import torch, torch_npu
for dt, name in [(torch.float16, "fp16"), (torch.float32, "fp32")]:
    x = torch.linspace(-10, 10, 16 * 1024 * 1024, device="npu", dtype=dt)
    for _ in range(10):
        _ = torch.nn.functional.softplus(x)
    torch.npu.synchronize()
    for _ in range(5):
        _ = torch.nn.functional.softplus(x)
    torch.npu.synchronize()
    print(f"[DONE] torch_npu softplus 16M {name}")
PY
if command -v msprof >/dev/null 2>&1; then
  msprof --output="${OUT_DIR}/msprof_torch_npu_softplus_16m" --aic-metrics=PipeUtilization \
    --application="python3 ${WORK_DIR}/bench_torch_npu_prof.py" \
    > "${OUT_DIR}/torch_npu_softplus_16m_msprof.log" 2>&1 || true
  find "${OUT_DIR}/msprof_torch_npu_softplus_16m" -name "op_summary_*.csv" -exec sh -c 'echo "=== $1 ==="; cat "$1"' _ {} \; \
    > "${OUT_DIR}/op_summary_torch_npu_16m.txt" 2>/dev/null || true
fi

echo "=== [5] torch_npu.profiler Chrome Trace (checks for implicit Cast ops on 16M FP16) ==="
python3 - <<PY | tee "${OUT_DIR}/torch_npu_profiler_16m.txt" || true
import torch, torch_npu
from pathlib import Path
out = Path("${OUT_DIR}/torch_npu_profiler")
out.mkdir(parents=True, exist_ok=True)
for dt, name in [(torch.float16, "fp16"), (torch.float32, "fp32")]:
    x = torch.linspace(-10, 10, 16 * 1024 * 1024, device="npu", dtype=dt)
    for _ in range(5):
        _ = torch.nn.functional.softplus(x)
    torch.npu.synchronize()
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=True,
        schedule=torch_npu.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        ),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out / name)),
    ) as prof:
        for _ in range(2):
            _ = torch.nn.functional.softplus(x)
            torch.npu.synchronize()
            prof.step()
    print(f"--- torch_npu.profiler 16M {name} ---")
    for fn in ("op_statistic.csv", "kernel_details.csv", "operator_details.csv"):
        matches = sorted((out / name).glob(f"*/ASCEND_PROFILER_OUTPUT/{fn}"))
        if matches:
            print(f"[{fn}]")
            print(matches[-1].read_text(encoding="utf-8", errors="ignore")[:3000])
PY

echo "[DONE] Ascend 910B2C profiling artifacts saved -> ${OUT_DIR}/"
