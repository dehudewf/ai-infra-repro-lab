"""Verified hardware Roofline specifications (dense, non-sparse, FP32-acc where applicable).

Used strictly for sanity-checking measured FLOP/s and effective HBM/LPDDR bandwidth.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    hbm_gbps: float          # Nominal peak memory bandwidth (GB/s, decimal 1e9 B/s)
    fp16_tflops: float       # Dense FP16/BF16 Tensor/Matrix peak (TFLOP/s, FP32 acc if noted)
    fp32_tflops: float       # Dense FP32 vector/CUDA core peak (TFLOP/s)
    mem_gb: float
    note: str = ""

    @property
    def ridge_fp16(self) -> float:
        return (self.fp16_tflops * 1e12) / (self.hbm_gbps * 1e9)

    @property
    def ridge_fp32(self) -> float:
        return (self.fp32_tflops * 1e12) / (self.hbm_gbps * 1e9)

    def roofline_tflops(self, arithmetic_intensity: float, dtype: str = "fp16") -> float:
        peak = self.fp16_tflops if dtype.lower() in ("fp16", "bf16", "half") else self.fp32_tflops
        bw_cap_tflops = (self.hbm_gbps * arithmetic_intensity) / 1000.0
        return min(peak, bw_cap_tflops)


SPECS: dict[str, HardwareSpec] = {
    "a100_sxm4_80gb": HardwareSpec(
        name="NVIDIA A100-SXM4-80GB",
        hbm_gbps=2039.0,
        fp16_tflops=312.0,
        fp32_tflops=19.5,
        mem_gb=80.0,
        note="Dense non-sparse; TF32=156 TFLOPS",
    ),
    "a100_pcie_80gb": HardwareSpec(
        name="NVIDIA A100-PCIE-80GB",
        hbm_gbps=1935.0,
        fp16_tflops=312.0,
        fp32_tflops=19.5,
        mem_gb=80.0,
        note="Dense non-sparse; verify SXM vs PCIe via nvidia-smi",
    ),
    "rtx_4090": HardwareSpec(
        name="NVIDIA GeForce RTX 4090",
        hbm_gbps=1008.0,
        fp16_tflops=165.2,
        fp32_tflops=82.6,
        mem_gb=24.0,
        note="FP16 Tensor Core w/ FP32 accumulate (FP16 acc = 330.3 TFLOPS)",
    ),
    "rtx_5090": HardwareSpec(
        name="NVIDIA GeForce RTX 5090",
        hbm_gbps=1792.0,
        fp16_tflops=209.5,
        fp32_tflops=104.8,
        mem_gb=32.0,
        note="32GB GDDR7 (512-bit); dense FP16 Tensor Core w/ FP32 accumulate (FP16 acc = 419.1 TFLOPS)",
    ),
    "l20": HardwareSpec(
        name="NVIDIA L20",
        hbm_gbps=864.0,
        fp16_tflops=119.5,
        fp32_tflops=59.8,
        mem_gb=48.0,
        note="FP16 Tensor Core w/ FP32 accumulate",
    ),
    "metax_c500_pcie": HardwareSpec(
        name="MetaX C500 (PCIe 350W)",
        hbm_gbps=1800.0,
        fp16_tflops=240.0,
        fp32_tflops=15.0,
        mem_gb=64.0,
        note="Nominal 1.8 TB/s (3rd-party measured ~1.67-1.68 TB/s); FP32 matrix=30 TFLOPS",
    ),
    "metax_c500_oam": HardwareSpec(
        name="MetaX C500 (OAM)",
        hbm_gbps=1800.0,
        fp16_tflops=280.0,
        fp32_tflops=18.0,
        mem_gb=64.0,
        note="Nominal 1.8 TB/s; FP32 matrix=36 TFLOPS",
    ),
    "ascend_910b2": HardwareSpec(
        name="Ascend 910B2/910B2C (64GB HBM2e)",
        hbm_gbps=1600.0,
        fp16_tflops=376.0,
        fp32_tflops=0.0,
        mem_gb=64.0,
        note="Approx ~370-400 TFLOPS FP16 / ~1.6 TB/s HBM2e; CANN toolchain verification only (NOT Ascend 310B LPDDR4X)",
    ),
    "ascend_310b_std": HardwareSpec(
        name="Ascend 310B (Atlas 200I DK A2, 4GB/25.6GB/s)",
        hbm_gbps=25.6,
        fp16_tflops=4.0,
        fp32_tflops=0.0,
        mem_gb=4.0,
        note="LPDDR4X total bandwidth; verify actual board SKU (4/8/12GB)",
    ),
    "ascend_310b_hi": HardwareSpec(
        name="Ascend 310B (Atlas 200I DK A2, 51.2GB/s)",
        hbm_gbps=51.2,
        fp16_tflops=10.0,
        fp32_tflops=0.0,
        mem_gb=12.0,
        note="Enhanced 10 TFLOPS FP16 / 51.2 GB/s LPDDR4X",
    ),
}


def detect_spec(device_name: str) -> HardwareSpec:
    low = (device_name or "").lower()
    if "a100" in low and "sxm" in low:
        return SPECS["a100_sxm4_80gb"]
    if "a100" in low:
        return SPECS["a100_pcie_80gb"]
    if "5090" in low:
        return SPECS["rtx_5090"]
    if "4090" in low:
        return SPECS["rtx_4090"]
    if "l20" in low:
        return SPECS["l20"]
    if "c500" in low and "oam" in low:
        return SPECS["metax_c500_oam"]
    if "c500" in low or "metax" in low:
        return SPECS["metax_c500_pcie"]
    if "910b" in low:
        return SPECS["ascend_910b2"]
    if "310b" in low or "ascend" in low:
        return SPECS["ascend_310b_std"]
    raise ValueError(f"Unknown hardware spec for device_name={device_name!r}")


if __name__ == "__main__":
    for key, spec in SPECS.items():
        print(
            f"{key:18s} | {spec.name:42s} | BW={spec.hbm_gbps:6.1f} GB/s | "
            f"FP16={spec.fp16_tflops:5.1f} TFLOPS | Ridge16={spec.ridge_fp16:5.1f} FLOP/B"
        )
