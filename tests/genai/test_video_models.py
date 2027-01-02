"""Unit tests for Image-to-Video model catalog, offload rules and recommendations."""

from __future__ import annotations

import subprocess
import sys

import pytest

from tempest_agents.genai import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    VIDEO_MODEL_PROFILES,
    VIDEO_VRAM_OVERHEAD_MULTIPLIER,
    GPUInfo,
    HardwareInfo,
    VideoGenerationConfig,
    VideoLicenseKindEnum,
    VideoModelEnum,
    VideoModelProfile,
    VideoModelRecommendation,
    VideoUsageEnum,
    get_video_model_profile,
    list_video_models,
    recommend_video_model,
    resolve_video_cpu_offload_mode,
    should_use_video_cpu_offload,
)
from tempest_agents.genai._diffusion import offload_mode_for_budget

_GIB = 1024**3


def _cuda_hw(vram_free_gib: float, vram_total_gib: float | None = None) -> HardwareInfo:
    """Build a synthetic CUDA host snapshot."""
    total = vram_total_gib if vram_total_gib is not None else vram_free_gib
    return HardwareInfo(
        cpu_cores=16,
        ram_total_bytes=64 * _GIB,
        ram_available_bytes=48 * _GIB,
        has_cuda=True,
        gpus=[
            GPUInfo(
                index=0,
                name="Synthetic CUDA GPU",
                vram_total_bytes=int(total * _GIB),
                vram_free_bytes=int(vram_free_gib * _GIB),
            )
        ],
    )


def _cpu_hw() -> HardwareInfo:
    """Build a synthetic CPU-only host snapshot."""
    return HardwareInfo(
        cpu_cores=8,
        ram_total_bytes=32 * _GIB,
        ram_available_bytes=24 * _GIB,
    )


def _mps_hw() -> HardwareInfo:
    """Build a synthetic Apple Silicon host snapshot."""
    return HardwareInfo(
        cpu_cores=12,
        ram_total_bytes=36 * _GIB,
        ram_available_bytes=24 * _GIB,
        has_mps=True,
    )


def test_every_enum_member_has_a_valid_profile() -> None:
    """Every ``VideoModelEnum`` member maps to an exact matching profile."""
    assert set(VIDEO_MODEL_PROFILES) == set(VideoModelEnum)
    for model_id, profile in VIDEO_MODEL_PROFILES.items():
        assert isinstance(profile, VideoModelProfile)
        assert profile.model_id == model_id.value
        assert profile.largest_component_bytes is not None
        assert profile.largest_component_bytes <= profile.weights_bytes
        assert profile.recommended_vram_bytes >= profile.weights_bytes
        assert profile.supports_image_to_video is True
        assert profile.diffusers_pipeline_class
        if profile.license_kind == VideoLicenseKindEnum.PERMISSIVE:
            assert profile.commercial_allowed is True
        elif profile.license_kind == VideoLicenseKindEnum.NON_COMMERCIAL:
            assert profile.commercial_allowed is False


def test_profile_defaults_roundtrip_into_config_and_loader_kwargs() -> None:
    """``to_default_config`` and ``to_pipeline_kwargs`` match profile fields."""
    svd = get_video_model_profile(VideoModelEnum.SVD_XT)
    assert svd is not None
    svd_cfg = svd.to_default_config()
    assert svd_cfg == VideoGenerationConfig(
        steps=25,
        guidance_scale=3.0,
        width=1024,
        height=576,
        num_frames=25,
        fps=7,
    )
    assert svd.to_pipeline_kwargs() == {"variant": "fp16"}
    assert svd.supports_prompt is False
    assert svd.supports_negative_prompt is False
    assert svd.supports_text_to_video is False

    wan = get_video_model_profile(VideoModelEnum.WAN_2_1_I2V_14B_480P)
    assert wan is not None
    assert wan.to_pipeline_kwargs() == {}
    assert wan.to_default_config().to_pipeline_kwargs() == {
        "width": 832,
        "height": 480,
        "num_frames": 81,
        "fps": 16,
        "num_inference_steps": 50,
        "guidance_scale": 5.0,
    }


def test_get_video_model_profile_returns_none_for_custom_id() -> None:
    """Custom Hub ids outside the catalog return ``None``."""
    assert get_video_model_profile("example/custom-i2v") is None


def test_list_video_models_filters_by_usage_license_and_gated() -> None:
    """Usage, commercial, conditional and gated filters behave consistently."""
    permissive_commercial = list_video_models(
        usage=VideoUsageEnum.COMMERCIAL,
        commercial_only=True,
        allow_conditional_license=False,
        include_gated=False,
    )
    assert permissive_commercial
    assert all(
        item.license_kind == VideoLicenseKindEnum.PERMISSIVE
        for item in permissive_commercial
    )
    assert all(
        not item.gated and not item.components_gated for item in permissive_commercial
    )

    with_conditional = list_video_models(
        usage=VideoUsageEnum.COMMERCIAL,
        commercial_only=True,
        allow_conditional_license=True,
        include_gated=False,
    )
    assert len(with_conditional) > len(permissive_commercial)
    ids = {item.model_id for item in with_conditional}
    assert VideoModelEnum.SVD_XT.value in ids
    assert VideoModelEnum.SVD_XT_1_1.value not in ids

    with_gated = list_video_models(
        usage=VideoUsageEnum.STUDY,
        include_gated=True,
    )
    without_gated = list_video_models(
        usage=VideoUsageEnum.STUDY,
        include_gated=False,
    )
    assert VideoModelEnum.SVD_XT_1_1.value in {item.model_id for item in with_gated}
    assert VideoModelEnum.SVD_XT_1_1.value not in {
        item.model_id for item in without_gated
    }


def test_list_video_models_returns_sorted_and_empty_when_unmatched() -> None:
    """Results sort by quality desc then size asc, and empty is a list."""
    models = list_video_models()
    keys = [(-item.quality_rank, item.weights_bytes) for item in models]
    assert keys == sorted(keys)
    empty = list_video_models(
        usage=VideoUsageEnum.STUDY,
        commercial_only=True,
        allow_conditional_license=False,
    )
    assert empty == []


@pytest.mark.parametrize(
    ("model_id", "vram_free_gib", "reserve_gib", "expected"),
    [
        (VideoModelEnum.SVD_XT, 6.0, 0.0, "none"),
        (VideoModelEnum.SVD_XT, 6.0, 1.0, "model"),
        (VideoModelEnum.SVD_XT, 6.0, 3.0, "sequential"),
        (VideoModelEnum.LTX_VIDEO_0_9_5, 8.0, 1.0, "sequential"),
        (VideoModelEnum.LTX_VIDEO_0_9_5, 16.0, 1.0, "model"),
        (VideoModelEnum.LTX_VIDEO_0_9_5, 24.0, 1.0, "none"),
        (VideoModelEnum.COGVIDEOX_5B_I2V, 8.0, 1.0, "sequential"),
        (VideoModelEnum.COGVIDEOX_5B_I2V, 16.0, 1.0, "model"),
        (VideoModelEnum.COGVIDEOX_5B_I2V, 24.0, 1.0, "model"),
        (VideoModelEnum.COGVIDEOX_5B_I2V, 32.0, 1.0, "none"),
        (VideoModelEnum.WAN_2_1_I2V_14B_480P, 24.0, 1.0, "sequential"),
        (VideoModelEnum.WAN_2_1_I2V_14B_480P, 48.0, 1.0, "model"),
        (VideoModelEnum.WAN_2_1_I2V_14B_480P, 64.0, 1.0, "none"),
        (VideoModelEnum.WAN_2_2_I2V_A14B, 24.0, 1.0, "sequential"),
        (VideoModelEnum.WAN_2_2_I2V_A14B, 80.0, 1.0, "model"),
        (VideoModelEnum.WAN_2_2_I2V_A14B, 96.0, 1.0, "none"),
    ],
)
def test_offload_mode_matrix_across_gpu_sizes(
    model_id: VideoModelEnum,
    vram_free_gib: float,
    reserve_gib: float,
    expected: str,
) -> None:
    """Offload resolves across 6 GB, 8 GB, 16 GB, 24 GB and datacenter GPUs."""
    hw = _cuda_hw(vram_free_gib)
    mode = resolve_video_cpu_offload_mode(
        model_id,
        device="cuda",
        hardware=hw,
        reserve_vram_bytes=int(reserve_gib * _GIB),
    )
    assert mode == expected
    assert should_use_video_cpu_offload(
        model_id,
        device="cuda",
        hardware=hw,
        reserve_vram_bytes=int(reserve_gib * _GIB),
    ) is (expected != "none")


def test_offload_returns_none_for_cpu_mps_and_unknown_model() -> None:
    """Non-CUDA hosts and uncatalogued model ids never request offload."""
    assert (
        resolve_video_cpu_offload_mode(
            VideoModelEnum.WAN_2_2_I2V_A14B,
            device="cpu",
            hardware=_cpu_hw(),
        )
        == "none"
    )
    assert (
        resolve_video_cpu_offload_mode(
            VideoModelEnum.WAN_2_2_I2V_A14B,
            device="mps",
            hardware=_mps_hw(),
        )
        == "none"
    )
    assert (
        resolve_video_cpu_offload_mode(
            "example/unknown-video",
            device="cuda",
            hardware=_cuda_hw(6.0),
        )
        == "none"
    )


def test_shared_offload_helper_matches_video_multiplier() -> None:
    """Shared helper applies the configured overhead multiplier cleanly."""
    assert VIDEO_VRAM_OVERHEAD_MULTIPLIER == 1.35
    assert (
        offload_mode_for_budget(
            weights_bytes=10 * _GIB,
            largest_component_bytes=6 * _GIB,
            overhead_multiplier=1.35,
            effective_vram_bytes=14 * _GIB,
        )
        == "none"
    )
    assert (
        offload_mode_for_budget(
            weights_bytes=10 * _GIB,
            largest_component_bytes=6 * _GIB,
            overhead_multiplier=1.35,
            effective_vram_bytes=10 * _GIB,
        )
        == "model"
    )
    assert (
        offload_mode_for_budget(
            weights_bytes=10 * _GIB,
            largest_component_bytes=6 * _GIB,
            overhead_multiplier=1.35,
            effective_vram_bytes=7 * _GIB,
        )
        == "sequential"
    )


def test_recommend_video_model_across_tiers_and_hosts() -> None:
    """Recommendations respect usage tier, license flags and hardware limits."""
    hw_16 = _cuda_hw(16.0)
    study_16 = recommend_video_model(
        VideoUsageEnum.STUDY,
        hardware=hw_16,
        reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    )
    assert isinstance(study_16, VideoModelRecommendation)
    assert study_16.model_id == VideoModelEnum.SVD_XT.value
    assert study_16.device == "cuda"
    assert study_16.fits_full_vram is True
    assert study_16.use_cpu_offload is False
    assert study_16.cpu_offload_mode == "none"

    study_quality = recommend_video_model(
        VideoUsageEnum.STUDY,
        hardware=hw_16,
        prefer_quality=True,
        reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    )
    assert study_quality.model_id == VideoModelEnum.LTX_VIDEO_0_9_5.value
    assert study_quality.cpu_offload_mode == "model"
    assert study_quality.use_cpu_offload is True

    commercial_16 = recommend_video_model(
        VideoUsageEnum.COMMERCIAL,
        hardware=hw_16,
        reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    )
    assert commercial_16.profile.license_kind == VideoLicenseKindEnum.PERMISSIVE
    assert commercial_16.model_id == VideoModelEnum.WAN_2_1_I2V_14B_480P.value
    assert commercial_16.cpu_offload_mode == "sequential"

    commercial_cond = recommend_video_model(
        VideoUsageEnum.COMMERCIAL,
        hardware=hw_16,
        allow_conditional_license=True,
        reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    )
    assert commercial_cond.model_id == VideoModelEnum.SVD_XT.value
    assert commercial_cond.fits_full_vram is True

    cpu_rec = recommend_video_model(VideoUsageEnum.STUDY, hardware=_cpu_hw())
    assert cpu_rec.device == "cpu"
    assert cpu_rec.model_id == VideoModelEnum.SVD_XT.value
    assert cpu_rec.reserved_vram_bytes == 0
    assert cpu_rec.fits_full_vram is False

    mps_rec = recommend_video_model(VideoUsageEnum.STUDY, hardware=_mps_hw())
    assert mps_rec.device == "mps"
    assert mps_rec.model_id == VideoModelEnum.SVD_XT.value
    assert mps_rec.reserved_vram_bytes == 0


def test_recommend_video_model_validates_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Negative reserve or impossible filters raise ``ValueError``."""
    with pytest.raises(ValueError, match="non-negative"):
        recommend_video_model(
            VideoUsageEnum.STUDY,
            hardware=_cpu_hw(),
            reserve_vram_bytes=-1,
        )
    monkeypatch.setattr(
        "tempest_agents.genai.video_models.list_video_models",
        lambda **_: [],
    )
    with pytest.raises(ValueError, match="no video model matches"):
        recommend_video_model(VideoUsageEnum.STUDY, hardware=_cpu_hw())


def test_video_generation_config_validation() -> None:
    """Invalid bounds fail validation and unset fields stay omitted."""
    cfg = VideoGenerationConfig(num_frames=49, fps=8, seed=42)
    assert cfg.to_pipeline_kwargs() == {"num_frames": 49, "fps": 8}
    with pytest.raises(ValueError):
        VideoGenerationConfig(num_frames=0)
    with pytest.raises(ValueError):
        VideoGenerationConfig(fps=0)
    with pytest.raises(ValueError):
        VideoGenerationConfig(width=4096)


def test_video_models_imports_without_heavy_extras() -> None:
    """Importing ``video_models`` must not touch ``diffusers``, ``torch`` or ``PIL``."""
    script = (
        "import importlib.abc, sys\n"
        "BLOCKED = ('diffusers', 'torch', 'PIL')\n"
        "class Refuse(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.', 1)[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked: {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Refuse())\n"
        "import tempest_agents.genai.video_models as vm\n"
        "assert vm.VIDEO_MODEL_PROFILES\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
