"""Shared CUDA VRAM budgeting and CPU offload strategy helpers.

Used by :mod:`tempest_agents.genai.image_models` and
:mod:`tempest_agents.genai.video_models` so both diffusion catalogs apply
identical device resolution and ``none`` / ``model`` / ``sequential``
offload rules without duplicating code.
"""

from __future__ import annotations

from typing import Literal

from tempest_agents.genai.schemas import HardwareInfo

ResolvedOffloadMode = Literal["none", "model", "sequential"]
"""Concrete placement strategy chosen for loading a diffusion pipeline."""


def pick_device_and_vram(
    hardware: HardwareInfo,
    reserve_vram_bytes: int,
) -> tuple[str, int | None]:
    """Resolve device and effective free CUDA VRAM after desktop margin.

    Args:
        hardware (HardwareInfo): Probed or injected hardware snapshot.
        reserve_vram_bytes (int): Margin reserved on CUDA.

    Returns:
        tuple[str, int | None]: ``(device, effective_free_vram)``.
    """
    if hardware.has_cuda and hardware.gpus:
        strongest = max(hardware.gpus, key=lambda gpu: gpu.vram_free_bytes)
        effective = max(0, strongest.vram_free_bytes - reserve_vram_bytes)
        return "cuda", effective
    if hardware.has_mps:
        return "mps", None
    return "cpu", None


def offload_mode_for_budget(
    *,
    weights_bytes: int,
    largest_component_bytes: int | None,
    overhead_multiplier: float,
    effective_vram_bytes: int,
) -> ResolvedOffloadMode:
    """Choose ``none``, ``model`` or ``sequential`` for a CUDA VRAM budget.

    Args:
        weights_bytes (int): Runtime weight footprint in bytes.
        largest_component_bytes (int | None): Largest single submodule in
            bytes, when measured from Hub blobs.
        overhead_multiplier (float): Activation and decode safety factor
            applied to weight sizes.
        effective_vram_bytes (int): Free CUDA VRAM after subtracting the
            desktop/OS margin.

    Returns:
        ResolvedOffloadMode: ``"none"`` when the full pipeline fits,
        ``"sequential"`` when even the largest measured submodule exceeds
        effective VRAM, and ``"model"`` otherwise.
    """
    full_required = int(weights_bytes * overhead_multiplier)
    if effective_vram_bytes >= full_required:
        return "none"
    if largest_component_bytes is not None:
        comp_required = int(largest_component_bytes * overhead_multiplier)
        if effective_vram_bytes < comp_required:
            return "sequential"
    return "model"


__all__: list[str] = [
    "ResolvedOffloadMode",
    "offload_mode_for_budget",
    "pick_device_and_vram",
]
