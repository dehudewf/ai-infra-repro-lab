"""Local CPU/Mac self-tests for ai-infra-repro-lab (Option A complete layout).

Validates:
  1. JSON configs + 100-term contract (`check_terms_contract.py`).
  2. Python syntax (`py_compile`) across all serving/kernel/script modules.
  3. Bash syntax (`bash -n`) across all scripts.
  4. Roofline specs sanity checks.
  5. AscendC Softplus 36 tiling invariants + FP16/FP32 numerical overflow stability + Host & Runner C++ compile.
  6. Dual-backend C++17 LLaMA2 engine unit tests (MHA/GQA, KV OOM, NaN guard, RoPE pos=0) & CLI smoke run.
  7. Report generator dry-run in isolated temp dir (never pollutes benchmarks/ or results/).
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
    # 1. JSON configs & 100-term sealed contract
    for p in sorted((ROOT / "configs").glob("*.json")):
        json.loads(p.read_text(encoding="utf-8"))
        print(f"[PASS] config: {p.relative_to(ROOT)}")
    subprocess.check_call([sys.executable, str(ROOT / "scripts/check_terms_contract.py")])

    # 2. Python syntax
    py_files = [
        ROOT / "kernels/common/roofline.py",
        ROOT / "kernels/triton_ops/bench_triton_vs_cuda.py",
        ROOT / "kernels/ascendc_softplus/tests/test_softplus_tiling_and_ref.py",
        ROOT / "serving_bench/bench_offline_and_api.py",
        ROOT / "serving_bench/bench_prefix_cache.py",
        ROOT / "serving_bench/bench_vlm_breakdown.py",
        ROOT / "scripts/00_collect_env.py",
        ROOT / "scripts/05_plot_and_report.py",
        ROOT / "scripts/check_terms_contract.py",
    ]
    for pf in py_files:
        py_compile.compile(str(pf), doraise=True)
    print(f"[PASS] py_compile: {len(py_files)} scripts OK")

    # 3. Bash syntax
    for sh in sorted((ROOT / "scripts").glob("*.sh")):
        subprocess.check_call(["bash", "-n", str(sh)])
    print("[PASS] bash -n: all scripts syntax OK")

    # 4. Roofline sanity check
    sys.path.insert(0, str(ROOT / "kernels/common"))
    import roofline  # type: ignore

    a100 = roofline.detect_spec("NVIDIA A100-SXM4-80GB")
    c500 = roofline.detect_spec("MetaX C500")
    assert 150.0 < a100.ridge_fp16 < 160.0
    assert 130.0 < c500.ridge_fp16 < 136.0
    print(f"[PASS] roofline: A100 ridge={a100.ridge_fp16:.1f}, C500 PCIe ridge={c500.ridge_fp16:.1f} FLOP/B")

    # 5. AscendC Softplus tiling & numerical reference
    subprocess.check_call([sys.executable, str(ROOT / "kernels/ascendc_softplus/tests/test_softplus_tiling_and_ref.py")])

    # 6. Build & run engine CPU tests + CLI + AscendC host/runner compile in temp dir
    with tempfile.TemporaryDirectory() as td:
        eng_test = Path(td) / "test_engine_cpu"
        subprocess.check_call([
            "clang++", "-O2", "-std=c++17", f"-I{ROOT / 'engine/include'}",
            str(ROOT / "engine/src/cpu_backend.cpp"),
            str(ROOT / "engine/src/transformer_engine.cpp"),
            str(ROOT / "engine/tests/test_engine_cpu.cpp"),
            "-o", str(eng_test),
        ])
        subprocess.check_call([str(eng_test)])

        eng_cli = Path(td) / "llama_engine"
        subprocess.check_call([
            "clang++", "-O2", "-std=c++17", f"-I{ROOT / 'engine/include'}",
            str(ROOT / "engine/src/main.cpp"),
            str(ROOT / "engine/src/cpu_backend.cpp"),
            str(ROOT / "engine/src/transformer_engine.cpp"),
            "-o", str(eng_cli),
        ])
        out = subprocess.check_output([str(eng_cli), "--backend", "cpu"], text=True)
        print(out.strip())
        assert "[ENGINE cpu]" in out

        subprocess.check_call([
            "clang++", "-O2", "-std=c++17", "-c",
            str(ROOT / "kernels/ascendc_softplus/op_host/softplus_custom.cpp"),
            "-o", str(Path(td) / "softplus_host.o"),
        ])
        subprocess.check_call([
            "clang++", "-O2", "-std=c++17", "-c",
            str(ROOT / "kernels/ascendc_softplus/op_runner/aclnn_runner.cpp"),
            "-o", str(Path(td) / "aclnn_runner.o"),
        ])
        print("[PASS] AscendC host tiling + AclNN runner C++ compile OK")

        # 7. Graceful Triton fallback on Mac
        subprocess.check_call([sys.executable, str(ROOT / "kernels/triton_ops/bench_triton_vs_cuda.py")])

        # 8. Report dry-run (empty dir -> Pending Hardware)
        tmp_b = Path(td) / "b"
        tmp_o = Path(td) / "o"
        tmp_b.mkdir()
        subprocess.check_call([
            sys.executable, str(ROOT / "scripts/05_plot_and_report.py"),
            "--benchmarks-dir", str(tmp_b), "--out-dir", str(tmp_o),
        ])
        rep = (tmp_o / "REPORT.md").read_text(encoding="utf-8")
        assert "Pending Hardware" in rep and "Argmax" in rep
        print("[PASS] report generator dry-run OK")

    print("\n[ALL LOCAL SELF-TESTS PASSED]")


if __name__ == "__main__":
    main()
