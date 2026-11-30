"""Reusable hardware CAD and OpenUSD asset generators."""

from faultbench_assets.hardware.gpu_pcb import (
    GPU_PCB_SPEC,
    GpuPcbLayoutSpec,
    VramBankGeometry,
    build_gpu_pcb_usd,
)

__all__ = [
    "GPU_PCB_SPEC",
    "GpuPcbLayoutSpec",
    "VramBankGeometry",
    "build_gpu_pcb_usd",
]
