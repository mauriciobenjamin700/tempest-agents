"""Shared CUDA VRAM budgeting and CPU offload strategy helpers.

Used by :mod:`tempest_agents.genai.image_models` and
:mod:`tempest_agents.genai.video_models` so both diffusion catalogs apply
identical device resolution and ``none`` / ``model`` / ``sequential``
offload rules without duplicating code.
"""

from __future__ import annotations

from collections.abc import Mapping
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


def diffusers_dtype_kwarg[DtypeT](
    dtype: DtypeT,
    *,
    overrides: Mapping[str, object] | None = None,
) -> dict[str, DtypeT]:
    """Return ``dtype`` or ``torch_dtype`` for ``diffusers.from_pretrained``.

    When ``overrides`` already specifies ``"dtype"`` or ``"torch_dtype"``,
    returns ``{}`` so caller overrides win without raising ``ValueError`` in
    ``diffusers`` for passing both keywords simultaneously. Uses feature
    detection on ``diffusers.utils.deprecation_utils._resolve_dtype`` so
    modern releases emit no deprecation warning while older ones keep
    receiving ``torch_dtype``.

    Args:
        dtype (DtypeT): Resolved torch dtype instance.
        overrides (Mapping[str, object] | None): Caller-supplied
            ``pipeline_kwargs``.

    Returns:
        dict[str, DtypeT]: Single-entry keyword mapping, or ``{}`` when
        overridden by the caller.
    """
    if overrides is not None and ("dtype" in overrides or "torch_dtype" in overrides):
        return {}
    try:
        from diffusers.utils import deprecation_utils

        key = "dtype" if hasattr(deprecation_utils, "_resolve_dtype") else "torch_dtype"
    except ImportError:
        key = "torch_dtype"
    return {key: dtype}


__all__: list[str] = [
    "ResolvedOffloadMode",
    "diffusers_dtype_kwarg",
    "offload_mode_for_budget",
    "pick_device_and_vram",
]
