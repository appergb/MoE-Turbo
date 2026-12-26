"""Backend choices shared by first-run setup and the in-process loader."""

from __future__ import annotations

CUDA_ARCHITECTURES = frozenset({"7.5", "8.0", "8.6", "8.9", "9.0", "12.0", "12.1"})
VULKAN_NAMES = ("RADEON", "INTEL", "GEFORCE", "NVIDIA")


def supports_cuda(vram_mib: int, architecture: str) -> bool:
    return vram_mib > 0 and architecture in CUDA_ARCHITECTURES


def choose(gpu: str, vram_mib: int, architecture: str, vulkan_available: bool) -> str:
    if supports_cuda(vram_mib, architecture):
        return "poly"
    if vulkan_available and any(name in gpu.upper() for name in VULKAN_NAMES):
        return "llama-vulkan"
    return "llama-cpu"
