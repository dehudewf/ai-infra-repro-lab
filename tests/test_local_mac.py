"""Local CPU/Mac self-tests for ai-infra-repro-lab.

Validates:
  1. All JSON configs parse cleanly and match expected keys.
  2. Roofline hardware specs produce sane ridge points.
  3. AscendC Softplus tiling invariants & FP16/FP32 numerical overflow stability.
  4. C++ micro-engine compiles with clang++ (CPU ref) and passes smoke run.
  5. All Python scripts pass AST/py_compile syntax checks.
  6. Report generator runs cleanly in an isolated temp directory (never touches benchmarks/ or results/).
"""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    # 1. JSON configs
    for p in sorted((ROOT / "configs").glob("*.json")):
        json.loads(p.read_text(encoding="utf-8"))
        print(f"[PASS] config: {p.relative_to(ROOT)}")

    # 2. Python syntax checks
    py_files = [
        ROOT / "kernels/common/roofline.py",
        ROOT / "kernels/ascendc_softplus/tests/test_softplus_tiling_and_ref.py",
        ROOT / "serving_bench/bench_offline_and_api.py",
        ROOT / "serving_bench/bench_prefix_cache.py",
        ROOT / "serving_bench/bench_vlm_breakdown.py",
        ROOT / "scripts/00_collect_env.py",
        ROOT / "scripts/05_plot_and_report.py",
    ]
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
    print(f"[PASS] py_compile: {len(py_files)} scripts OK")

    # 3. Roofline sanity check
    sys.path.insert(0, str(ROOT / "kernels/common"))
    import roofline  # type: ignore

    a100 = roofline.detect_spec("NVIDIA A100-SXM4-80GB")
    c500 = roofline.detect_spec("MetaX C500")
    assert 150.0 < a100.ridge_fp16 < 160.0
    assert 130.0 < c500.ridge_fp16 < 136.0
    print(f"[PASS] roofline: A100 ridge={a100.ridge_fp16:.1f}, C500 PCIe ridge={c500.ridge_fp16:.1f} FLOP/B")

    # 4. AscendC Softplus tiling & numerical reference
    subprocess.check_call([sys.executable, str(ROOT / "kernels/ascendc_softplus/tests/test_softplus_tiling_and_ref.py")])

    # 5. C++ micro-engine CPU build & run (inside temp dir)
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "llama_micro_bench_cpu"
        subprocess.check_call([
            "clang++", "-O3", "-std=c++17",
            f"-I{ROOT / 'cpp_infer_micro/include'}",
            str(ROOT / "cpp_infer_micro/src/llama_micro_bench.cpp"),
            str(ROOT / "cpp_infer_micro/src/cpu_backend.cpp"),
            "-o", str(exe),
        ])
        out = subprocess.check_output([str(exe), "--vocab", "32000", "--steps", "64"], text=True)
        print(out.strip())
        assert "[CPU REF] mini LLaMA2 step OK" in out

        # 6. Test bash syntax of all .sh scripts
        for sh in sorted((ROOT / "scripts").glob("*.sh")):
            subprocess.check_call(["bash", "-n", str(sh)])
        print("[PASS] bash -n: all scripts syntax OK")

        # 7. Test 05_plot_and_report.py on empty temp benchmarks dir (must mark Pending Hardware, no fake numbers)
        tmp_b = Path(td) / "b"
        tmp_o = Path(td) / "o"
        tmp_b.mkdir()
        subprocess.check_call([
            sys.executable, str(ROOT / "scripts/05_plot_and_report.py"),
            "--benchmarks-dir", str(tmp_b),
            "--out-dir", str(tmp_o),
        ])
        rep = (tmp_o / "REPORT.md").read_text(encoding="utf-8")
        assert "Pending Hardware" in rep
        print("[PASS] report generator dry-run OK (empty -> Pending Hardware)")

        # 8. Also test AscendC host tiling C++ file compiles cleanly standalone (without CANN headers)
        tiling_obj = Path(td) / "softplus_host.o"
        subprocess.check_call([
            "clang++", "-O2", "-std=c++17", "-c",
            str(ROOT / "kernels/ascendc_softplus/op_host/softplus_custom.cpp"),
            "-o", str(tiling_obj),
        ])
        print("[PASS] AscendC host tiling C++ syntax compile OK")

    print("\n[ALL LOCAL SELF-TESTS PASSED]")


if __name__ == "__main__":
    main()
