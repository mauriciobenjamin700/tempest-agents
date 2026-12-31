"""Tests for image-generation model profiles, recommendations and offload."""

from __future__ import annotations

import io
from typing import Any

import pytest
from PIL import Image

from tempest_agents.genai import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    IMAGE_MODEL_PROFILES,
    GPUInfo,
    HardwareInfo,
    ImageGenerationConfig,
    ImageGenerator,
    ImageLicenseKindEnum,
    ImageModelEnum,
    ImageUsageEnum,
    ModelDtypeEnum,
    get_image_model_profile,
    list_image_models,
    recommend_image_model,
    resolve_cpu_offload_mode,
    should_use_cpu_offload,
)
from tempest_agents.genai import image as image_module


def _cuda_hw(free_gb: float, total_gb: float | None = None) -> HardwareInfo:
    total = total_gb if total_gb is not None else free_gb + 2.0
    return HardwareInfo(
        cpu_cores=16,
        ram_total_bytes=32 * 1024**3,
        ram_available_bytes=20 * 1024**3,
        has_cuda=True,
        gpus=[
            GPUInfo(
                index=0,
                name="Test GPU",
                vram_total_bytes=int(total * 1024**3),
                vram_free_bytes=int(free_gb * 1024**3),
            )
        ],
    )


def _cpu_hw() -> HardwareInfo:
    return HardwareInfo(
        cpu_cores=8,
        ram_total_bytes=16 * 1024**3,
        ram_available_bytes=12 * 1024**3,
    )


def _mps_hw() -> HardwareInfo:
    return HardwareInfo(
        cpu_cores=10,
        ram_total_bytes=24 * 1024**3,
        ram_available_bytes=16 * 1024**3,
        has_mps=True,
    )


class _FakePILImage:
    def __init__(self, width: int = 64, height: int = 64) -> None:
        self.width = width
        self.height = height

    def save(self, buffer: Any, format: str) -> None:
        Image.new("RGB", (self.width, self.height), (20, 40, 80)).save(
            buffer,
            format=format,
        )


class _FakeResult:
    def __init__(self, images: list[_FakePILImage]) -> None:
        self.images = images


class _FakePipeline:
    def __init__(self) -> None:
        self.moved_to: str | None = None
        self.offloaded: bool = False
        self.sequential_offloaded: bool = False
        self.calls: list[dict[str, Any]] = []

    def to(self, device: str) -> _FakePipeline:
        self.moved_to = device
        return self

    def enable_model_cpu_offload(self) -> None:
        self.offloaded = True

    def enable_sequential_cpu_offload(self) -> None:
        self.sequential_offloaded = True

    def __call__(self, **kwargs: Any) -> _FakeResult:
        self.calls.append(kwargs)
        return _FakeResult([_FakePILImage()])


class _FakeGenerator:
    def __init__(self, device: str) -> None:
        self.device = device
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> _FakeGenerator:
        self.seed = seed
        return self


class _FakeTorch:
    float32 = "float32"
    float16 = "float16"
    bfloat16 = "bfloat16"

    @staticmethod
    def Generator(device: str) -> _FakeGenerator:  # noqa: N802
        return _FakeGenerator(device)


class _FakeLoader:
    def __init__(self, pipeline: _FakePipeline) -> None:
        self._pipeline = pipeline
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def from_pretrained(self, model_id: str, **kwargs: Any) -> _FakePipeline:
        self.calls.append((model_id, kwargs))
        return self._pipeline


class _FakeImage2Image:
    def __init__(self, pipeline: _FakePipeline) -> None:
        self._pipeline = pipeline

    def from_pipe(self, source: Any) -> _FakePipeline:
        return self._pipeline


class _FakeDiffusers:
    def __init__(self) -> None:
        self.pipeline = _FakePipeline()
        self.edit_pipeline = _FakePipeline()
        self.AutoPipelineForText2Image = _FakeLoader(self.pipeline)
        self.AutoPipelineForImage2Image = _FakeImage2Image(self.edit_pipeline)
        self.HiDreamImagePipeline = _FakeLoader(self.pipeline)


def _install_fake(monkeypatch: pytest.MonkeyPatch) -> _FakeDiffusers:
    fake = _FakeDiffusers()
    monkeypatch.setattr(
        image_module,
        "_require_diffusers",
        lambda: (_FakeTorch(), fake),
    )
    return fake


def _png_bytes(width: int = 32, height: int = 24) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (100, 120, 140)).save(buf, format="PNG")
    return buf.getvalue()


class TestCatalogAndProfiles:
    def test_every_enum_member_has_a_matching_profile(self) -> None:
        assert set(IMAGE_MODEL_PROFILES) == set(ImageModelEnum)
        for member, profile in IMAGE_MODEL_PROFILES.items():
            assert profile.model_id == member.value
            assert profile.usages

    def test_non_commercial_models_never_mark_commercial_allowed(self) -> None:
        for profile in IMAGE_MODEL_PROFILES.values():
            if profile.license_kind == ImageLicenseKindEnum.NON_COMMERCIAL:
                assert profile.commercial_allowed is False
                assert ImageUsageEnum.COMMERCIAL not in profile.usages
            else:
                assert profile.commercial_allowed is True

    def test_get_image_model_profile_returns_none_for_custom_id(self) -> None:
        assert get_image_model_profile("custom/my-diffusion") is None
        profile = get_image_model_profile(ImageModelEnum.FLUX_2_KLEIN_4B)
        assert profile is not None
        assert profile.license_spdx == "Apache-2.0"

    def test_pipeline_keys_and_classes_exist_in_installed_diffusers(self) -> None:
        diffusers = pytest.importorskip("diffusers")
        from diffusers.pipelines.auto_pipeline import AUTO_TEXT2IMAGE_PIPELINES_MAPPING

        for profile in IMAGE_MODEL_PROFILES.values():
            assert (
                profile.diffusers_pipeline_key is not None
                or profile.diffusers_pipeline_class is not None
            )
            if profile.diffusers_pipeline_key is not None:
                assert (
                    profile.diffusers_pipeline_key in AUTO_TEXT2IMAGE_PIPELINES_MAPPING
                )
            if profile.diffusers_pipeline_class is not None:
                assert hasattr(diffusers, profile.diffusers_pipeline_class)


class TestListImageModels:
    def test_commercial_only_defaults_to_permissive_licenses(self) -> None:
        models = list_image_models(
            usage=ImageUsageEnum.COMMERCIAL,
            commercial_only=True,
            include_gated=False,
        )
        assert models
        for profile in models:
            assert profile.license_kind == ImageLicenseKindEnum.PERMISSIVE
            assert profile.gated is False
            assert profile.components_gated is False

    def test_commercial_with_conditional_includes_openrail_and_sd35(self) -> None:
        models = list_image_models(
            usage=ImageUsageEnum.COMMERCIAL,
            commercial_only=True,
            allow_conditional_license=True,
            include_gated=True,
        )
        ids = {profile.model_id for profile in models}
        assert ImageModelEnum.SD_1_5 in ids
        assert ImageModelEnum.SDXL_BASE_1_0 in ids
        assert ImageModelEnum.SD_3_5_MEDIUM in ids
        assert ImageModelEnum.SD_3_5_LARGE in ids
        assert ImageModelEnum.SDXL_TURBO not in ids
        assert ImageModelEnum.FLUX_1_DEV not in ids

    def test_every_usage_tier_has_non_gated_options(self) -> None:
        for usage in ImageUsageEnum:
            models = list_image_models(
                usage=usage,
                commercial_only=usage == ImageUsageEnum.COMMERCIAL,
                include_gated=False,
            )
            assert models, f"no non-gated model for {usage}"


class TestRecommendImageModel:
    def test_study_cpu_picks_lightest_model(self) -> None:
        rec = recommend_image_model(ImageUsageEnum.STUDY, hardware=_cpu_hw())
        assert rec.device == "cpu"
        assert rec.model_id == ImageModelEnum.SD_TURBO
        assert rec.fits_full_vram is False
        assert rec.use_cpu_offload is False
        assert rec.config.steps == 1
        assert rec.config.guidance_scale == 0.0
        assert rec.pipeline_kwargs == {"variant": "fp16"}

    def test_commercial_cpu_default_picks_permissive_model(self) -> None:
        rec = recommend_image_model(ImageUsageEnum.COMMERCIAL, hardware=_cpu_hw())
        assert rec.profile.license_kind == ImageLicenseKindEnum.PERMISSIVE
        assert rec.model_id == ImageModelEnum.SANA_1600M_1024PX

    def test_commercial_cpu_conditional_picks_sd_1_5(self) -> None:
        rec = recommend_image_model(
            ImageUsageEnum.COMMERCIAL,
            hardware=_cpu_hw(),
            allow_conditional_license=True,
        )
        assert rec.model_id == ImageModelEnum.SD_1_5
        assert rec.profile.license_kind == ImageLicenseKindEnum.CONDITIONAL_COMMERCIAL

    def test_commercial_16gb_prefers_full_fit_without_offload(self) -> None:
        rec = recommend_image_model(
            ImageUsageEnum.COMMERCIAL,
            hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
            reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
        )
        assert rec.device == "cuda"
        assert rec.model_id == ImageModelEnum.SANA_1600M_1024PX
        assert rec.fits_full_vram is True
        assert rec.use_cpu_offload is False

    def test_commercial_16gb_prefer_quality_picks_z_image_with_offload(self) -> None:
        rec = recommend_image_model(
            ImageUsageEnum.COMMERCIAL,
            hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
            prefer_quality=True,
        )
        assert rec.model_id == ImageModelEnum.Z_IMAGE_TURBO
        assert rec.fits_full_vram is False
        assert rec.use_cpu_offload is True
        assert rec.cpu_offload_mode == "sequential"
        assert "enable_sequential_cpu_offload" in rec.reason

    def test_commercial_48gb_fits_z_image_without_offload(self) -> None:
        rec = recommend_image_model(
            ImageUsageEnum.COMMERCIAL,
            hardware=_cuda_hw(free_gb=48.0, total_gb=48.0),
        )
        assert rec.model_id == ImageModelEnum.Z_IMAGE_TURBO
        assert rec.fits_full_vram is True
        assert rec.use_cpu_offload is False

    def test_research_16gb_prefer_quality_picks_non_gated_flagship(self) -> None:
        rec = recommend_image_model(
            ImageUsageEnum.RESEARCH,
            hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
            prefer_quality=True,
        )
        assert rec.model_id in {
            ImageModelEnum.QWEN_IMAGE_2_1,
            ImageModelEnum.Z_IMAGE_TURBO,
        }
        assert rec.profile.gated is False
        assert rec.use_cpu_offload is True

    def test_research_allow_gated_includes_flux_dev_in_alternatives(self) -> None:
        rec = recommend_image_model(
            ImageUsageEnum.RESEARCH,
            hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
            allow_gated=True,
            prefer_quality=True,
        )
        all_ids = {rec.model_id, *rec.alternatives}
        assert ImageModelEnum.FLUX_1_DEV in all_ids
        assert ImageModelEnum.FLUX_2_KLEIN_9B in all_ids

    def test_mps_selection(self) -> None:
        rec = recommend_image_model(ImageUsageEnum.STUDY, hardware=_mps_hw())
        assert rec.device == "mps"
        assert rec.use_cpu_offload is False
        assert rec.reserved_vram_bytes == 0

    def test_rejects_negative_reserve_vram(self) -> None:
        with pytest.raises(ValueError, match="reserve_vram_bytes"):
            recommend_image_model(
                ImageUsageEnum.STUDY,
                hardware=_cpu_hw(),
                reserve_vram_bytes=-1,
            )


class TestCpuOffloadDecision:
    def test_unknown_model_never_auto_offloads(self) -> None:
        assert (
            should_use_cpu_offload(
                "org/unknown-model",
                device="cuda",
                hardware=_cuda_hw(free_gb=4.0),
            )
            is False
        )

    def test_known_model_offloads_only_when_vram_is_tight(self) -> None:
        assert (
            should_use_cpu_offload(
                ImageModelEnum.FLUX_2_KLEIN_4B,
                device="cuda",
                hardware=_cuda_hw(free_gb=12.0),
            )
            is True
        )
        assert (
            should_use_cpu_offload(
                ImageModelEnum.SD_TURBO,
                device="cuda",
                hardware=_cuda_hw(free_gb=12.0),
            )
            is False
        )

    def test_resolve_cpu_offload_mode_picks_sequential_when_submodule_exceeds_vram(
        self,
    ) -> None:
        assert (
            resolve_cpu_offload_mode(
                ImageModelEnum.SD_TURBO,
                device="cuda",
                hardware=_cuda_hw(free_gb=12.0),
            )
            == "none"
        )
        assert (
            resolve_cpu_offload_mode(
                ImageModelEnum.FLUX_2_KLEIN_4B,
                device="cuda",
                hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
            )
            == "model"
        )
        assert (
            resolve_cpu_offload_mode(
                ImageModelEnum.Z_IMAGE_TURBO,
                device="cuda",
                hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
            )
            == "sequential"
        )
        assert (
            resolve_cpu_offload_mode(
                ImageModelEnum.QWEN_IMAGE_2_1,
                device="cuda",
                hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
            )
            == "sequential"
        )
        assert (
            resolve_cpu_offload_mode(
                ImageModelEnum.FLUX_2_KLEIN_9B,
                device="cuda",
                hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
            )
            == "sequential"
        )
        assert (
            resolve_cpu_offload_mode(
                ImageModelEnum.Z_IMAGE_TURBO,
                device="cuda",
                hardware=_cuda_hw(free_gb=48.0, total_gb=48.0),
            )
            == "none"
        )


class TestImageGeneratorProfilesAndOffload:
    def test_from_profile_applies_dtype_variant_and_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.SD_TURBO,
            hardware=_cuda_hw(free_gb=12.0),
        )
        assert gen.dtype == ModelDtypeEnum.FLOAT16
        assert gen.pipeline_kwargs == {"variant": "fp16"}
        assert gen.default_config is not None
        assert gen.default_config.steps == 1
        assert gen.default_config.guidance_scale == 0.0
        gen.load()
        _, kwargs = fake.AutoPipelineForText2Image.calls[0]
        assert kwargs["variant"] == "fp16"
        assert kwargs["torch_dtype"] == "float16"
        assert fake.pipeline.moved_to == "cuda"
        assert gen.cpu_offload_active is False

    def test_from_profile_rejects_unknown_model(self) -> None:
        with pytest.raises(ValueError, match="unknown image model"):
            ImageGenerator.from_profile("org/unknown-model")

    def test_auto_offload_enables_cpu_offload_when_tight(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.FLUX_2_KLEIN_4B,
            hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
        )
        gen.load()
        assert fake.pipeline.offloaded is True
        assert fake.pipeline.sequential_offloaded is False
        assert fake.pipeline.moved_to is None
        assert gen.cpu_offload_active is True
        assert gen.cpu_offload_mode_active == "model"
        gen.unload()
        assert gen.cpu_offload_active is False
        assert gen.cpu_offload_mode_active == "none"

    def test_auto_offload_picks_sequential_when_largest_submodule_exceeds_vram(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.Z_IMAGE_TURBO,
            hardware=_cuda_hw(free_gb=16.0, total_gb=16.0),
        )
        gen.load()
        assert fake.pipeline.sequential_offloaded is True
        assert fake.pipeline.offloaded is False
        assert fake.pipeline.moved_to is None
        assert gen.cpu_offload_active is True
        assert gen.cpu_offload_mode_active == "sequential"
        gen.unload()
        assert gen.cpu_offload_mode_active == "none"

    def test_explicit_sequential_offload_mode(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.SD_TURBO,
            cpu_offload="sequential",
            hardware=_cuda_hw(free_gb=12.0),
        )
        gen.load()
        assert fake.pipeline.sequential_offloaded is True
        assert fake.pipeline.offloaded is False
        assert gen.cpu_offload_mode_active == "sequential"

    def test_cpu_offload_none_forces_direct_placement(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.FLUX_2_KLEIN_4B,
            cpu_offload="none",
            hardware=_cuda_hw(free_gb=12.0),
        )
        gen.load()
        assert fake.pipeline.offloaded is False
        assert fake.pipeline.moved_to == "cuda"
        assert gen.cpu_offload_active is False

    def test_explicit_pipeline_class_is_used_for_hidream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.HIDREAM_I1_FAST,
            hardware=_cuda_hw(free_gb=12.0),
        )
        gen.load()
        assert len(fake.HiDreamImagePipeline.calls) == 1
        assert fake.AutoPipelineForText2Image.calls == []
        assert gen.cpu_offload_active is True

    @pytest.mark.asyncio
    async def test_generate_layers_call_config_over_default_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.SD_TURBO,
            device="cpu",
        )
        await gen.generate(
            "a sunset",
            config=ImageGenerationConfig(steps=2, seed=7),
        )
        call = fake.pipeline.calls[0]
        assert call["num_inference_steps"] == 2
        assert call["guidance_scale"] == 0.0
        assert call["width"] == 512
        assert call["height"] == 512

    @pytest.mark.asyncio
    async def test_edit_does_not_inherit_size_from_default_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.SD_TURBO,
            device="cpu",
        )
        await gen.edit("at night", _png_bytes(), strength=0.5)
        call = fake.edit_pipeline.calls[0]
        assert call["num_inference_steps"] == 1
        assert call["guidance_scale"] == 0.0
        assert "width" not in call
        assert "height" not in call

    def test_invalid_cpu_offload_or_negative_reserve_raises(self) -> None:
        with pytest.raises(ValueError, match="cpu_offload"):
            ImageGenerator(ImageModelEnum.SD_TURBO, cpu_offload="invalid")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reserve_vram_bytes"):
            ImageGenerator(ImageModelEnum.SD_TURBO, reserve_vram_bytes=-1)

    @pytest.mark.asyncio
    async def test_offloaded_generator_uses_cpu_rng_device(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _install_fake(monkeypatch)
        gen = ImageGenerator.from_profile(
            ImageModelEnum.FLUX_2_KLEIN_4B,
            hardware=_cuda_hw(free_gb=12.0),
        )
        await gen.generate("a lighthouse", config=ImageGenerationConfig(seed=42))
        call = fake.pipeline.calls[0]
        assert call["generator"].device == "cpu"
        assert call["generator"].seed == 42


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.asyncio
async def test_real_sd_turbo_generates_png_on_gpu() -> None:
    """Smoke test downloading and running ``stabilityai/sd-turbo`` on CUDA."""
    gen = ImageGenerator.from_profile(ImageModelEnum.SD_TURBO, device="cuda")
    try:
        images = await gen.generate(
            "a red lighthouse at dawn, minimalist illustration",
            config=ImageGenerationConfig(seed=123),
        )
        assert len(images) == 1
        img = images[0]
        assert img.data.startswith(b"\x89PNG")
        assert img.width == 512
        assert img.height == 512
        assert img.seed == 123
        assert img.image_format == "png"
    finally:
        gen.unload()
