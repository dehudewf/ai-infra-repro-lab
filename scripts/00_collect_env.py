"""Collects reproducible hardware/software environment metadata and ncu permission status."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import shutil
import subprocess
from pathlib import Path


def run(argv: list[str]) -> str:
    try:
        out = subprocess.check_output(argv, stderr=subprocess.STDOUT, timeout=10)
        return out.decode("utf-8", errors="replace").strip()
    except Exception as exc:
        return f"UNAVAILABLE ({exc.__class__.__name__})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="local")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    info: dict[str, object] = {
        "tag": args.tag,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "git_commit": run(["git", "rev-parse", "--short", "HEAD"]),
        "tools": {
            "nvcc": run(["nvcc", "--version"]).splitlines()[-1] if shutil.which("nvcc") else None,
            "ncu": bool(shutil.which("ncu")),
            "nsys": bool(shutil.which("nsys")),
            "mx_smi": bool(shutil.which("mx-smi")),
            "mxcc": bool(shutil.which("mxcc") or shutil.which("htcc")),
            "cucc": bool(shutil.which("cucc")),
            "npu_smi": bool(shutil.which("npu-smi")),
            "cmake": bool(shutil.which("cmake")),
            "clangpp": bool(shutil.which("clang++")),
        },
        "nvidia_smi": run([
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,compute_cap",
            "--format=csv,noheader",
        ]) if shutil.which("nvidia-smi") else None,
        "mx_smi_summary": "\n".join(run(["mx-smi"]).splitlines()[:30]) if shutil.which("mx-smi") else None,
        "mac_cpu": run(["sysctl", "-n", "machdep.cpu.brand_string"]) if platform.system() == "Darwin" else None,
    }

    try:
        import torch  # type: ignore

        info["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": getattr(torch.version, "cuda", None),
            "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception:
        info["torch"] = None

    try:
        import vllm  # type: ignore

        info["vllm_version"] = vllm.__version__
    except Exception:
        info["vllm_version"] = None

    if shutil.which("ncu") and shutil.which("nvidia-smi"):
        ncu_probe = "\n".join(run(["ncu", "--query-metrics"]).splitlines()[:5])
        info["ncu_permission"] = "ERR_NVGPUCTRPERM" if "ERR_NVGPUCTRPERM" in ncu_probe else "OK_OR_CHECK_AT_RUN"
    else:
        info["ncu_permission"] = "UNAVAILABLE"

    out_path = Path(args.out or f"benchmarks/env_{args.tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
