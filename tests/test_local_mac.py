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
    rtx5090 = roofline.detect_spec("NVIDIA GeForce RTX 5090")
    asc910b2 = roofline.detect_spec("Ascend 910B2C")
    assert 150.0 < a100.ridge_fp16 < 160.0
    assert 130.0 < c500.ridge_fp16 < 136.0
    assert 115.0 < rtx5090.ridge_fp16 < 120.0
    assert asc910b2.hbm_gbps >= 1500.0
    print(
        f"[PASS] roofline: A100 ridge={a100.ridge_fp16:.1f}, C500 PCIe ridge={c500.ridge_fp16:.1f}, "
        f"5090 ridge={rtx5090.ridge_fp16:.1f}, 910B2 BW={asc910b2.hbm_gbps:.0f} GB/s"
    )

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

        # Boundary tests: invalid CLI args rejected; bad CSV NaN/corrupt rows handled; SSRF scheme blocked
        bad_cli = subprocess.run([str(eng_cli), "--layers", "abc"], capture_output=True, text=True)
        assert bad_cli.returncode == 1, f"expected exit 1 on --layers abc, got {bad_cli.returncode}"
        bad_seq = subprocess.run([str(eng_cli), "--prompt-len", "60", "--gen-steps", "10", "--max-seq", "64"], capture_output=True, text=True)
        assert bad_seq.returncode == 1, f"expected exit 1 on prompt+gen>max_seq, got {bad_seq.returncode}"

        (tmp_b / "summary_extended.csv").write_text(
            "date,gpu,cuda,kernel,dtype,input_shape,ms,gbps,tflops,max_abs_err,max_rel_err,speedup,notes\n"
            "2026-12-22,NVIDIA A100-SXM4-80GB,12.4,rmsnorm_v3,fp16,2048x4096,nan,abc,0,0,0,1.0,corrupt_fixture\n",
            encoding="utf-8",
        )
        subprocess.check_call([
            sys.executable, str(ROOT / "scripts/05_plot_and_report.py"),
            "--benchmarks-dir", str(tmp_b), "--out-dir", str(tmp_o),
        ])
        rep_bad = (tmp_o / "REPORT.md").read_text(encoding="utf-8")
        assert "SANITY WARN" in rep_bad and "INVALID" in rep_bad

        sys.path.insert(0, str(ROOT / "serving_bench"))
        import bench_offline_and_api as boa  # type: ignore
        import bench_prefix_cache as bpc  # type: ignore
        assert boa.validate_base_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
        for bad_url in ("file:///etc/passwd", "ftp://example.com", "http://"):
            try:
                boa.validate_base_url(bad_url)
                raise AssertionError(f"should reject {bad_url}")
            except ValueError:
                pass
            try:
                bpc.validate_base_url(bad_url)
                raise AssertionError(f"should reject {bad_url}")
            except ValueError:
                pass

        # Verify 00_collect_env runs cleanly without shell=True
        env_tmp = Path(td) / "env.json"
        subprocess.check_call([sys.executable, str(ROOT / "scripts/00_collect_env.py"), "--out", str(env_tmp)])
        assert env_tmp.exists() and "shell=True" not in (ROOT / "scripts/00_collect_env.py").read_text(encoding="utf-8")
        for sh in sorted((ROOT / "scripts").glob("*.sh")):
            txt = sh.read_text(encoding="utf-8")
            assert "llama_micro_bench" not in txt and "cpp_infer_micro" not in txt, f"stale ref in {sh.name}"
        print("[PASS] Step-5 boundary tests: CLI guards, NaN CSV resilience, URL validation, no shell=True, no stale script refs OK")

    print("\n[ALL LOCAL SELF-TESTS PASSED]")


if __name__ == "__main__":
    main()
