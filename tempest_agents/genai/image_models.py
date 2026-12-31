"""Image-generation model profiles, licensing metadata and recommendations.

While :class:`~tempest_agents.genai.catalog.ImageModelEnum` names the
Hugging Face checkpoints, this module records the facts needed to pick one
safely and run it without running out of VRAM:

* **Licensing and intended use** — separating study, research and commercial
  deployments, with permissive licenses (Apache-2.0 / MIT) kept distinct from
  conditional community licenses (OpenRAIL / Stability AI Community) and
  non-commercial research licenses.
* **Runtime footprint** — measured Hub blob sizes where public (2026-12-31),
  so :func:`should_use_cpu_offload` and :func:`recommend_image_model` can
  decide between full GPU placement and ``enable_model_cpu_offload()``.
* **Verified inference defaults** — step count, guidance scale, native
  resolution, dtype and optional weight ``variant`` (such as ``"fp16"``).

Everything here imports without ``diffusers`` or ``torch``.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Final, Literal

from pydantic import Field
from tempest_common.enums import BaseStrEnum
from tempest_common.schemas import BaseSchema

from tempest_agents.genai.catalog import ImageModelEnum
from tempest_agents.genai.hardware import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    probe_hardware,
)
from tempest_agents.genai.schemas import (
    HardwareInfo,
    ImageGenerationConfig,
    ModelDtypeEnum,
)

_GIB: Final[int] = 1024**3

IMAGE_VRAM_OVERHEAD_MULTIPLIER: Final[float] = 1.25
"""Safety multiplier applied to weight bytes for activations and VAE decode."""

ResolvedOffloadMode = Literal["none", "model", "sequential"]
"""Concrete placement strategy chosen for loading a diffusion pipeline."""


class ImageUsageEnum(BaseStrEnum):
    """Intended usage tier for picking an image-generation model.

    * ``STUDY`` — learning, prototyping, CI and small GPUs or CPU.
    * ``RESEARCH`` — academic or exploratory work where non-commercial
      licenses are acceptable to reach higher quality.
    * ``COMMERCIAL`` — production or revenue-generating use. Defaults to
      permissive licenses (Apache-2.0 / MIT) unless conditional community
      licenses are opted into explicitly.
    """

    STUDY = "study"
    RESEARCH = "research"
    COMMERCIAL = "commercial"


class ImageLicenseKindEnum(BaseStrEnum):
    """Broad license category governing commercial deployment.

    * ``PERMISSIVE`` — Apache-2.0 or MIT on the model weights.
    * ``CONDITIONAL_COMMERCIAL`` — commercial use is allowed subject to
      acceptable-use clauses or revenue thresholds (OpenRAIL, Stability AI
      Community License).
    * ``NON_COMMERCIAL`` — study, evaluation and research only.
    """

    PERMISSIVE = "permissive"
    CONDITIONAL_COMMERCIAL = "conditional_commercial"
    NON_COMMERCIAL = "non_commercial"


class ImageModelProfile(BaseSchema):
    """Static metadata and defaults for one local diffusion checkpoint.

    Attributes:
        model_id (str): Hugging Face repository id.
        license_spdx (str): License identifier from the repository card.
        license_kind (ImageLicenseKindEnum): Permissive, conditional or
            non-commercial classification.
        commercial_allowed (bool): Whether commercial use is permitted (with
            or without license conditions).
        license_notes (str): Important clauses such as revenue caps,
            acceptable-use rules or third-party text-encoder licenses.
        usages (list[ImageUsageEnum]): Usage tiers this model fits well.
        gated (bool): Whether downloading the repository requires accepting
            terms and passing an HF token.
        components_gated (bool): Whether a referenced sub-component (such
            as a Llama text encoder) may require an HF token even when the
            main repository is public.
        weights_bytes (int): Approximate runtime weight size in bytes for the
            recommended dtype/variant (excluding unused alternative shards).
        largest_component_bytes (int | None): Size in bytes of the single
            largest runtime submodule (such as ``unet``, ``transformer`` or
            ``text_encoder``) when measured from Hub blobs. Used to pick
            ``sequential`` offload when even one whole submodule would exceed
            effective CUDA VRAM.
        recommended_vram_bytes (int): Free VRAM suggested for full GPU
            placement without CPU offload.
        default_dtype (ModelDtypeEnum): Preferred weight precision on GPU.
        default_steps (int): Recommended ``num_inference_steps``.
        default_guidance_scale (float): Recommended CFG guidance scale.
        default_width (int): Native output width in pixels.
        default_height (int): Native output height in pixels.
        variant (str | None): Optional diffusers weight variant (e.g.
            ``"fp16"``).
        supports_negative_prompt (bool): Whether the checkpoint responds to
            negative prompts (usually ``False`` for distilled CFG=0 models).
        supports_edit (bool): Whether ``AutoPipelineForImage2Image.from_pipe``
            is expected to work for image-to-image editing.
        diffusers_pipeline_key (str | None): Key in diffusers'
            ``AUTO_TEXT2IMAGE_PIPELINES_MAPPING``, when registered.
        diffusers_pipeline_class (str | None): Explicit diffusers pipeline
            class name for checkpoints absent from auto-pipeline mapping.
        quality_rank (int): Relative ordering used by
            :func:`recommend_image_model` (higher is better).
        notes (str): Practical operational guidance.
    """

    model_id: str
    license_spdx: str
    license_kind: ImageLicenseKindEnum
    commercial_allowed: bool
    license_notes: str = ""
    usages: list[ImageUsageEnum] = Field(default_factory=list)
    gated: bool = False
    components_gated: bool = False
    weights_bytes: int = Field(gt=0)
    largest_component_bytes: int | None = Field(default=None, gt=0)
    recommended_vram_bytes: int = Field(gt=0)
    default_dtype: ModelDtypeEnum = ModelDtypeEnum.BFLOAT16
    default_steps: int = Field(gt=0)
    default_guidance_scale: float = Field(ge=0.0)
    default_width: int = Field(gt=0)
    default_height: int = Field(gt=0)
    variant: str | None = None
    supports_negative_prompt: bool = True
    supports_edit: bool = True
    diffusers_pipeline_key: str | None = None
    diffusers_pipeline_class: str | None = None
    quality_rank: int = Field(default=1, ge=1)
    notes: str = ""

    def to_default_config(self) -> ImageGenerationConfig:
        """Build an :class:`ImageGenerationConfig` with this model's defaults.

        Returns:
            ImageGenerationConfig: Config carrying ``steps``,
            ``guidance_scale``, ``width`` and ``height``.
        """
        return ImageGenerationConfig(
            steps=self.default_steps,
            guidance_scale=self.default_guidance_scale,
            width=self.default_width,
            height=self.default_height,
        )

    def to_pipeline_kwargs(self) -> dict[str, Any]:
        """Return loader keyword args implied by this profile.

        Returns:
            dict[str, Any]: ``{"variant": ...}`` when the profile names a
            weight variant, otherwise an empty dict.
        """
        if self.variant is not None:
            return {"variant": self.variant}
        return {}


def _gib(value: float) -> int:
    """Convert gibibytes to integer bytes."""
    return int(value * _GIB)


IMAGE_MODEL_PROFILES: Final[MappingProxyType[ImageModelEnum, ImageModelProfile]] = (
    MappingProxyType(
        {
            ImageModelEnum.SD_TURBO: ImageModelProfile(
                model_id=ImageModelEnum.SD_TURBO,
                license_spdx="sai-nc-community",
                license_kind=ImageLicenseKindEnum.NON_COMMERCIAL,
                commercial_allowed=False,
                license_notes=(
                    "Stability AI non-commercial research community terms; "
                    "not cleared for commercial production."
                ),
                usages=[ImageUsageEnum.STUDY, ImageUsageEnum.RESEARCH],
                gated=False,
                weights_bytes=_gib(2.4),
                largest_component_bytes=_gib(1.61),
                recommended_vram_bytes=_gib(4.0),
                default_dtype=ModelDtypeEnum.FLOAT16,
                default_steps=1,
                default_guidance_scale=0.0,
                default_width=512,
                default_height=512,
                variant="fp16",
                supports_negative_prompt=False,
                supports_edit=True,
                diffusers_pipeline_key="stable-diffusion",
                quality_rank=2,
                notes=(
                    "Measured Hub fp16 blobs: 2.4 GiB total. Fastest local "
                    "model for studying diffusion loops and smoke tests; "
                    "1-4 steps with guidance_scale=0.0."
                ),
            ),
            ImageModelEnum.SDXL_TURBO: ImageModelProfile(
                model_id=ImageModelEnum.SDXL_TURBO,
                license_spdx="sai-nc-community",
                license_kind=ImageLicenseKindEnum.NON_COMMERCIAL,
                commercial_allowed=False,
                license_notes=(
                    "Hugging Face card lists sai-nc-community "
                    "(non-commercial); obtain a Stability AI commercial "
                    "license before production use."
                ),
                usages=[ImageUsageEnum.STUDY, ImageUsageEnum.RESEARCH],
                gated=False,
                weights_bytes=_gib(6.5),
                largest_component_bytes=_gib(4.78),
                recommended_vram_bytes=_gib(9.0),
                default_dtype=ModelDtypeEnum.FLOAT16,
                default_steps=4,
                default_guidance_scale=0.0,
                default_width=512,
                default_height=512,
                variant="fp16",
                supports_negative_prompt=False,
                supports_edit=True,
                diffusers_pipeline_key="stable-diffusion-xl",
                quality_rank=4,
                notes=(
                    "Measured Hub fp16 blobs: 6.5 GiB total. Great balance "
                    "of speed and quality for study and agent prototypes; "
                    "distilled for 1-4 steps with guidance_scale=0.0."
                ),
            ),
            ImageModelEnum.SD_1_5: ImageModelProfile(
                model_id=ImageModelEnum.SD_1_5,
                license_spdx="CreativeML-OpenRAIL-M",
                license_kind=ImageLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "Permits commercial use subject to OpenRAIL-M "
                    "acceptable-use restrictions and downstream flow-down "
                    "terms."
                ),
                usages=[ImageUsageEnum.STUDY, ImageUsageEnum.COMMERCIAL],
                gated=False,
                weights_bytes=_gib(2.6),
                largest_component_bytes=_gib(1.60),
                recommended_vram_bytes=_gib(4.0),
                default_dtype=ModelDtypeEnum.FLOAT16,
                default_steps=30,
                default_guidance_scale=7.5,
                default_width=512,
                default_height=512,
                variant="fp16",
                supports_negative_prompt=True,
                supports_edit=True,
                diffusers_pipeline_key="stable-diffusion",
                quality_rank=1,
                notes=(
                    "Measured Hub fp16 blobs: ~2.0 GiB without safety_checker, "
                    "~2.6 GiB with it. Classic checkpoint for learning CFG "
                    "and negative prompts on modest hardware."
                ),
            ),
            ImageModelEnum.SDXL_BASE_1_0: ImageModelProfile(
                model_id=ImageModelEnum.SDXL_BASE_1_0,
                license_spdx="CreativeML-OpenRAIL++-M",
                license_kind=ImageLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "Permits commercial use subject to OpenRAIL++-M "
                    "acceptable-use restrictions and downstream flow-down "
                    "terms."
                ),
                usages=[
                    ImageUsageEnum.STUDY,
                    ImageUsageEnum.RESEARCH,
                    ImageUsageEnum.COMMERCIAL,
                ],
                gated=False,
                weights_bytes=_gib(6.5),
                largest_component_bytes=_gib(4.78),
                recommended_vram_bytes=_gib(10.0),
                default_dtype=ModelDtypeEnum.FLOAT16,
                default_steps=30,
                default_guidance_scale=7.5,
                default_width=1024,
                default_height=1024,
                variant="fp16",
                supports_negative_prompt=True,
                supports_edit=True,
                diffusers_pipeline_key="stable-diffusion-xl",
                quality_rank=5,
                notes=(
                    "Measured Hub fp16 blobs: 6.5 GiB total (excluding "
                    "redundant vae_1_0). Reliable 1024x1024 baseline with "
                    "broad ecosystem support."
                ),
            ),
            ImageModelEnum.SANA_1600M_1024PX: ImageModelProfile(
                model_id=ImageModelEnum.SANA_1600M_1024PX,
                license_spdx="Apache-2.0",
                license_kind=ImageLicenseKindEnum.PERMISSIVE,
                commercial_allowed=True,
                license_notes=(
                    "Weights are Apache-2.0; verify compliance with the "
                    "bundled Gemma text-encoder terms for your deployment."
                ),
                usages=[
                    ImageUsageEnum.STUDY,
                    ImageUsageEnum.RESEARCH,
                    ImageUsageEnum.COMMERCIAL,
                ],
                gated=False,
                weights_bytes=_gib(9.0),
                largest_component_bytes=_gib(4.87),
                recommended_vram_bytes=_gib(12.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=20,
                default_guidance_scale=4.5,
                default_width=1024,
                default_height=1024,
                variant="fp16",
                supports_negative_prompt=True,
                supports_edit=False,
                diffusers_pipeline_key="sana",
                quality_rank=6,
                notes=(
                    "Measured Hub fp16 blobs: ~9.0 GiB total (Gemma encoder "
                    "4.87 GiB + transformer 2.99 GiB + VAE 1.16 GiB). Fits "
                    "comfortably on a 16 GB GPU without offload."
                ),
            ),
            ImageModelEnum.FLUX_2_KLEIN_4B: ImageModelProfile(
                model_id=ImageModelEnum.FLUX_2_KLEIN_4B,
                license_spdx="Apache-2.0",
                license_kind=ImageLicenseKindEnum.PERMISSIVE,
                commercial_allowed=True,
                license_notes=(
                    "Apache-2.0 weights with non-gated Hub access; safe "
                    "default for commercial self-hosting."
                ),
                usages=[
                    ImageUsageEnum.STUDY,
                    ImageUsageEnum.RESEARCH,
                    ImageUsageEnum.COMMERCIAL,
                ],
                gated=False,
                weights_bytes=_gib(14.9),
                largest_component_bytes=_gib(7.50),
                recommended_vram_bytes=_gib(19.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=4,
                default_guidance_scale=1.0,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=False,
                supports_edit=False,
                diffusers_pipeline_key="flux2-klein",
                quality_rank=8,
                notes=(
                    "Measured Hub bf16 blobs: 14.9 GiB total (text_encoder "
                    "7.50 GiB + transformer 7.22 GiB + VAE 0.16 GiB). Uses "
                    "enable_model_cpu_offload() automatically on 16 GB GPUs."
                ),
            ),
            ImageModelEnum.Z_IMAGE_TURBO: ImageModelProfile(
                model_id=ImageModelEnum.Z_IMAGE_TURBO,
                license_spdx="Apache-2.0",
                license_kind=ImageLicenseKindEnum.PERMISSIVE,
                commercial_allowed=True,
                license_notes=(
                    "Apache-2.0 weights with non-gated Hub access; suitable "
                    "for commercial deployment."
                ),
                usages=[ImageUsageEnum.RESEARCH, ImageUsageEnum.COMMERCIAL],
                gated=False,
                weights_bytes=_gib(30.6),
                largest_component_bytes=_gib(22.93),
                recommended_vram_bytes=_gib(38.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=9,
                default_guidance_scale=0.0,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=False,
                supports_edit=False,
                diffusers_pipeline_key="z-image",
                quality_rank=9,
                notes=(
                    "Measured Hub bf16 blobs: 30.6 GiB total (text_encoder "
                    "7.49 GiB + transformer 22.93 GiB + VAE 0.16 GiB). "
                    "9 steps equals 8 DiT forward passes; use CPU offload on "
                    "consumer GPUs."
                ),
            ),
            ImageModelEnum.FLUX_1_SCHNELL: ImageModelProfile(
                model_id=ImageModelEnum.FLUX_1_SCHNELL,
                license_spdx="Apache-2.0",
                license_kind=ImageLicenseKindEnum.PERMISSIVE,
                commercial_allowed=True,
                license_notes=(
                    "Apache-2.0 weights; repository is gated on Hub and "
                    "requires accepting terms with an HF token."
                ),
                usages=[ImageUsageEnum.RESEARCH, ImageUsageEnum.COMMERCIAL],
                gated=True,
                weights_bytes=_gib(24.0),
                recommended_vram_bytes=_gib(30.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=4,
                default_guidance_scale=0.0,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=False,
                supports_edit=False,
                diffusers_pipeline_key="flux",
                quality_rank=8,
                notes=(
                    "Estimated bf16 runtime footprint (~24 GiB). Distilled "
                    "for 1-4 steps with guidance_scale=0.0; requires CPU "
                    "offload on 16 GB GPUs."
                ),
            ),
            ImageModelEnum.HIDREAM_I1_FAST: ImageModelProfile(
                model_id=ImageModelEnum.HIDREAM_I1_FAST,
                license_spdx="MIT",
                license_kind=ImageLicenseKindEnum.PERMISSIVE,
                commercial_allowed=True,
                license_notes=(
                    "Core weights are MIT; the text-encoder stack includes "
                    "Llama 3.1 (subject to the Meta Llama Community License "
                    "threshold of 700M MAU)."
                ),
                usages=[ImageUsageEnum.RESEARCH, ImageUsageEnum.COMMERCIAL],
                gated=False,
                components_gated=True,
                weights_bytes=_gib(32.0),
                recommended_vram_bytes=_gib(40.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=16,
                default_guidance_scale=0.0,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=False,
                supports_edit=False,
                diffusers_pipeline_class="HiDreamImagePipeline",
                quality_rank=9,
                notes=(
                    "Estimated bf16 footprint (~32 GiB). Not registered in "
                    "diffusers AutoPipelineForText2Image; ImageGenerator "
                    "resolves HiDreamImagePipeline directly."
                ),
            ),
            ImageModelEnum.SD_3_5_MEDIUM: ImageModelProfile(
                model_id=ImageModelEnum.SD_3_5_MEDIUM,
                license_spdx="stabilityai-ai-community",
                license_kind=ImageLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "Stability AI Community License: free for research and "
                    "commercial use under US$1M annual revenue; enterprise "
                    "license required above that threshold."
                ),
                usages=[ImageUsageEnum.RESEARCH, ImageUsageEnum.COMMERCIAL],
                gated=True,
                weights_bytes=_gib(14.0),
                recommended_vram_bytes=_gib(18.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=28,
                default_guidance_scale=4.5,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=True,
                supports_edit=True,
                diffusers_pipeline_key="stable-diffusion-3",
                quality_rank=6,
                notes=(
                    "Estimated bf16 footprint (~14 GiB). Gated on Hub; uses "
                    "CPU offload on 16 GB GPUs with desktop margin."
                ),
            ),
            ImageModelEnum.SD_3_5_LARGE: ImageModelProfile(
                model_id=ImageModelEnum.SD_3_5_LARGE,
                license_spdx="stabilityai-ai-community",
                license_kind=ImageLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "Stability AI Community License: free for research and "
                    "commercial use under US$1M annual revenue; enterprise "
                    "license required above that threshold."
                ),
                usages=[ImageUsageEnum.RESEARCH, ImageUsageEnum.COMMERCIAL],
                gated=True,
                weights_bytes=_gib(24.0),
                recommended_vram_bytes=_gib(30.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=28,
                default_guidance_scale=4.5,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=True,
                supports_edit=True,
                diffusers_pipeline_key="stable-diffusion-3",
                quality_rank=8,
                notes=(
                    "Estimated bf16 footprint (~24 GiB). Gated on Hub; use "
                    "CPU offload below 30 GiB VRAM."
                ),
            ),
            ImageModelEnum.FLUX_1_DEV: ImageModelProfile(
                model_id=ImageModelEnum.FLUX_1_DEV,
                license_spdx="flux-1-dev-non-commercial-license",
                license_kind=ImageLicenseKindEnum.NON_COMMERCIAL,
                commercial_allowed=False,
                license_notes=(
                    "Non-commercial research and evaluation only; commercial "
                    "self-hosting requires a separate Black Forest Labs "
                    "license."
                ),
                usages=[ImageUsageEnum.RESEARCH],
                gated=True,
                weights_bytes=_gib(24.0),
                recommended_vram_bytes=_gib(30.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=28,
                default_guidance_scale=3.5,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=False,
                supports_edit=False,
                diffusers_pipeline_key="flux",
                quality_rank=9,
                notes=(
                    "Estimated bf16 footprint (~24 GiB). Gated on Hub; use "
                    "CPU offload below 30 GiB VRAM."
                ),
            ),
            ImageModelEnum.FLUX_2_KLEIN_9B: ImageModelProfile(
                model_id=ImageModelEnum.FLUX_2_KLEIN_9B,
                license_spdx="flux-non-commercial-license",
                license_kind=ImageLicenseKindEnum.NON_COMMERCIAL,
                commercial_allowed=False,
                license_notes=(
                    "FLUX Non-Commercial License; research and personal "
                    "evaluation only without a paid commercial tier."
                ),
                usages=[ImageUsageEnum.RESEARCH],
                gated=True,
                weights_bytes=_gib(32.3),
                largest_component_bytes=_gib(16.91),
                recommended_vram_bytes=_gib(40.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=4,
                default_guidance_scale=1.0,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=False,
                supports_edit=False,
                diffusers_pipeline_key="flux2-klein",
                quality_rank=10,
                notes=(
                    "Measured Hub bf16 blobs: 32.3 GiB total (text_encoder "
                    "15.26 GiB + transformer 16.91 GiB + VAE 0.16 GiB)."
                ),
            ),
            ImageModelEnum.QWEN_IMAGE_2_1: ImageModelProfile(
                model_id=ImageModelEnum.QWEN_IMAGE_2_1,
                license_spdx="qwen-research",
                license_kind=ImageLicenseKindEnum.NON_COMMERCIAL,
                commercial_allowed=False,
                license_notes=(
                    "Qwen Research License: restricted to research and "
                    "evaluation; commercial use requires a separate "
                    "agreement."
                ),
                usages=[ImageUsageEnum.RESEARCH],
                gated=False,
                weights_bytes=_gib(30.8),
                largest_component_bytes=_gib(16.33),
                recommended_vram_bytes=_gib(38.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                default_steps=50,
                default_guidance_scale=4.0,
                default_width=1024,
                default_height=1024,
                variant=None,
                supports_negative_prompt=True,
                supports_edit=False,
                diffusers_pipeline_key="qwenimage21",
                quality_rank=10,
                notes=(
                    "Measured Hub bf16 blobs: 30.8 GiB total (text_encoder "
                    "16.33 GiB + transformer 13.25 GiB + VAE 1.26 GiB). "
                    "Non-gated research flagship; use CPU offload below "
                    "38 GiB VRAM."
                ),
            ),
        },
    )
)
"""Immutable catalog of profiles indexed by :class:`ImageModelEnum`."""


class ImageModelRecommendation(BaseSchema):
    """Result of :func:`recommend_image_model` for one usage tier and host.

    Attributes:
        usage (ImageUsageEnum): Requested usage tier.
        model_id (str): Recommended model id from :class:`ImageModelEnum`.
        profile (ImageModelProfile): Full metadata for the selected model.
        device (str): Resolved device (``"cuda"``, ``"mps"`` or ``"cpu"``).
        fits_full_vram (bool): Whether the entire pipeline is expected to fit
            in effective CUDA VRAM without offloading (``False`` on CPU).
        use_cpu_offload (bool): Whether CPU offload (``model`` or
            ``sequential``) should be enabled when loading on CUDA.
        cpu_offload_mode (ResolvedOffloadMode): Concrete placement strategy
            (``"none"``, ``"model"`` or ``"sequential"``).
        effective_vram_bytes (int | None): Free CUDA VRAM after subtracting
            ``reserve_vram_bytes``; ``None`` without CUDA.
        reserved_vram_bytes (int): Desktop/OS VRAM headroom reserved on CUDA.
        config (ImageGenerationConfig): Default generation settings for the
            selected model.
        pipeline_kwargs (dict[str, Any]): Default loader kwargs (such as
            ``{"variant": "fp16"}``).
        reason (str): Human-readable explanation of the pick.
        alternatives (list[str]): Other eligible model ids for comparison.
    """

    usage: ImageUsageEnum
    model_id: str
    profile: ImageModelProfile
    device: str
    fits_full_vram: bool
    use_cpu_offload: bool
    cpu_offload_mode: ResolvedOffloadMode = "none"
    effective_vram_bytes: int | None
    reserved_vram_bytes: int
    config: ImageGenerationConfig
    pipeline_kwargs: dict[str, Any] = Field(default_factory=dict)
    reason: str
    alternatives: list[str] = Field(default_factory=list)


def get_image_model_profile(model_id: str) -> ImageModelProfile | None:
    """Look up the static profile for a known Hugging Face model id.

    Args:
        model_id (str): Model id or :class:`ImageModelEnum` value.

    Returns:
        ImageModelProfile | None: The matching profile, or ``None`` for a
        custom id outside the catalog.
    """
    try:
        key = ImageModelEnum(model_id)
    except ValueError:
        return None
    return IMAGE_MODEL_PROFILES.get(key)


def list_image_models(
    *,
    usage: ImageUsageEnum | None = None,
    commercial_only: bool = False,
    allow_conditional_license: bool = False,
    include_gated: bool = True,
) -> list[ImageModelProfile]:
    """Filter catalogued image-generation models by usage and license rules.

    Args:
        usage (ImageUsageEnum | None): When set, keep only models marked for
            this usage tier.
        commercial_only (bool): When ``True``, drop non-commercial models;
            permissive licenses are kept, and conditional commercial ones
            only when ``allow_conditional_license`` is ``True``.
        allow_conditional_license (bool): Include OpenRAIL and Stability AI
            Community checkpoints when filtering commercially.
        include_gated (bool): When ``False``, exclude repositories that
            require accepting Hub terms (and components gated on Hub).

    Returns:
        list[ImageModelProfile]: Matching profiles ordered by
        ``quality_rank`` descending, then ``weights_bytes`` ascending.
        Returns ``[]`` when nothing matches.
    """
    results: list[ImageModelProfile] = []
    for profile in IMAGE_MODEL_PROFILES.values():
        if usage is not None and usage not in profile.usages:
            continue
        if commercial_only:
            if not profile.commercial_allowed:
                continue
            if (
                profile.license_kind == ImageLicenseKindEnum.CONDITIONAL_COMMERCIAL
                and not allow_conditional_license
            ):
                continue
        if not include_gated and (profile.gated or profile.components_gated):
            continue
        results.append(profile)
    results.sort(key=lambda item: (-item.quality_rank, item.weights_bytes))
    return results


def _pick_device_and_vram(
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


def _offload_mode_for_profile(
    profile: ImageModelProfile,
    effective_vram_bytes: int,
) -> ResolvedOffloadMode:
    """Choose ``none``, ``model`` or ``sequential`` for a CUDA VRAM budget."""
    full_required = int(profile.weights_bytes * IMAGE_VRAM_OVERHEAD_MULTIPLIER)
    if effective_vram_bytes >= full_required:
        return "none"
    if profile.largest_component_bytes is not None:
        comp_required = int(
            profile.largest_component_bytes * IMAGE_VRAM_OVERHEAD_MULTIPLIER
        )
        if effective_vram_bytes < comp_required:
            return "sequential"
    return "model"


def resolve_cpu_offload_mode(
    model_id: str,
    *,
    device: str,
    hardware: HardwareInfo | None = None,
    reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
) -> ResolvedOffloadMode:
    """Pick ``"none"``, ``"model"`` or ``"sequential"`` offload for a model.

    Only applies on CUDA: unknown model ids keep the historical
    ``pipeline.to(device)`` path (``"none"``). When effective free VRAM
    cannot hold the full pipeline (weights times
    :data:`IMAGE_VRAM_OVERHEAD_MULTIPLIER`), returns ``"sequential"`` if the
    measured largest submodule alone exceeds effective VRAM, and ``"model"``
    otherwise.

    Args:
        model_id (str): Hugging Face model id.
        device (str): Resolved target device.
        hardware (HardwareInfo | None): Optional hardware snapshot; probed
            when ``None``.
        reserve_vram_bytes (int): Desktop/OS VRAM margin subtracted on CUDA.

    Returns:
        ResolvedOffloadMode: ``"none"``, ``"model"`` or ``"sequential"``.
    """
    if device != "cuda":
        return "none"
    profile = get_image_model_profile(model_id)
    if profile is None:
        return "none"
    hw = hardware or probe_hardware()
    resolved_device, effective_vram = _pick_device_and_vram(hw, reserve_vram_bytes)
    if resolved_device != "cuda" or effective_vram is None:
        return "none"
    return _offload_mode_for_profile(profile, effective_vram)


def should_use_cpu_offload(
    model_id: str,
    *,
    device: str,
    hardware: HardwareInfo | None = None,
    reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
) -> bool:
    """Decide whether a catalogued model should load with CPU offload.

    Convenience wrapper around :func:`resolve_cpu_offload_mode`.

    Args:
        model_id (str): Hugging Face model id.
        device (str): Resolved target device.
        hardware (HardwareInfo | None): Optional hardware snapshot; probed
            when ``None``.
        reserve_vram_bytes (int): Desktop/OS VRAM margin subtracted on CUDA.

    Returns:
        bool: ``True`` when ``model`` or ``sequential`` offload is needed.
    """
    return (
        resolve_cpu_offload_mode(
            model_id,
            device=device,
            hardware=hardware,
            reserve_vram_bytes=reserve_vram_bytes,
        )
        != "none"
    )


def recommend_image_model(
    usage: ImageUsageEnum,
    *,
    hardware: HardwareInfo | None = None,
    allow_conditional_license: bool = False,
    allow_gated: bool = False,
    prefer_quality: bool = False,
    reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
) -> ImageModelRecommendation:
    """Recommend an image-generation model for ``usage`` and host hardware.

    For :attr:`ImageUsageEnum.COMMERCIAL`, only permissive licenses
    (Apache-2.0 / MIT) are eligible unless ``allow_conditional_license=True``.
    By default, non-gated checkpoints are preferred so callers can run
    without configuring a Hugging Face token.

    On CUDA, when ``prefer_quality`` is ``False`` the highest-ranked model
    that fits fully in effective VRAM wins (falling back to CPU offload only
    when none fits). When ``prefer_quality`` is ``True``, the highest-ranked
    eligible model wins even if it requires CPU offload.

    Args:
        usage (ImageUsageEnum): ``STUDY``, ``RESEARCH`` or ``COMMERCIAL``.
        hardware (HardwareInfo | None): Optional hardware snapshot; probed
            when ``None``.
        allow_conditional_license (bool): Allow OpenRAIL and Stability AI
            Community licenses for ``COMMERCIAL`` recommendations.
        allow_gated (bool): Allow gated repositories (or models with gated
            text encoders) to be selected.
        prefer_quality (bool): Prefer the top-ranked eligible model even if
            it needs CPU offload on the current GPU.
        reserve_vram_bytes (int): CUDA VRAM margin reserved for the
            desktop/OS.

    Returns:
        ImageModelRecommendation: Selected model, defaults, offload flag,
        rationale and alternatives.

    Raises:
        ValueError: When ``reserve_vram_bytes`` is negative or no catalog
            model matches the requested filters.
    """
    if reserve_vram_bytes < 0:
        raise ValueError("reserve_vram_bytes must be non-negative")

    candidates = list_image_models(
        usage=usage,
        commercial_only=usage == ImageUsageEnum.COMMERCIAL,
        allow_conditional_license=allow_conditional_license,
        include_gated=allow_gated,
    )
    if not candidates:
        raise ValueError(
            f"no image model matches usage={usage.value!r}, "
            f"allow_conditional_license={allow_conditional_license}, "
            f"allow_gated={allow_gated}.",
        )

    hw = hardware or probe_hardware()
    device, effective_vram = _pick_device_and_vram(hw, reserve_vram_bytes)
    applied_reserve = reserve_vram_bytes if device == "cuda" else 0

    def _fits_full(profile: ImageModelProfile) -> bool:
        if device != "cuda" or effective_vram is None:
            return False
        required = int(profile.weights_bytes * IMAGE_VRAM_OVERHEAD_MULTIPLIER)
        return effective_vram >= required

    if device == "cpu":
        chosen = min(
            candidates,
            key=lambda item: (item.weights_bytes, item.default_steps),
        )
        fits_full = False
        offload_mode: ResolvedOffloadMode = "none"
        reason = (
            f"No GPU available; selected {chosen.model_id} "
            f"({chosen.license_spdx}) as the lightest eligible "
            f"{usage.value} model."
        )
    elif device == "mps":
        chosen = (
            candidates[0]
            if prefer_quality
            else min(
                candidates,
                key=lambda item: (item.weights_bytes, -item.quality_rank),
            )
        )
        fits_full = False
        offload_mode = "none"
        reason = (
            f"Apple Silicon (MPS) detected; selected {chosen.model_id} "
            f"({chosen.license_spdx}) for {usage.value}."
        )
    else:
        fitting = [item for item in candidates if _fits_full(item)]
        if prefer_quality:
            chosen = candidates[0]
        elif fitting:
            chosen = fitting[0]
        else:
            chosen = min(
                candidates,
                key=lambda item: (item.weights_bytes, -item.quality_rank),
            )
        if effective_vram is None:
            offload_mode = "none"
        else:
            offload_mode = _offload_mode_for_profile(chosen, effective_vram)
        fits_full = offload_mode == "none"
        if offload_mode == "none":
            placement = "fits full CUDA VRAM"
        elif offload_mode == "sequential":
            largest_gib = (
                chosen.largest_component_bytes / _GIB
                if chosen.largest_component_bytes is not None
                else 0.0
            )
            placement = (
                f"uses enable_sequential_cpu_offload() because the largest "
                f"submodule (~{largest_gib:.1f} GiB) exceeds effective VRAM"
            )
        else:
            placement = "uses enable_model_cpu_offload() to stay within VRAM"
        reason = (
            f"Selected {chosen.model_id} ({chosen.license_spdx}) for "
            f"{usage.value}; {placement}."
        )

    alternatives = [
        item.model_id for item in candidates if item.model_id != chosen.model_id
    ]
    return ImageModelRecommendation(
        usage=usage,
        model_id=chosen.model_id,
        profile=chosen,
        device=device,
        fits_full_vram=fits_full,
        use_cpu_offload=offload_mode != "none",
        cpu_offload_mode=offload_mode,
        effective_vram_bytes=effective_vram,
        reserved_vram_bytes=applied_reserve,
        config=chosen.to_default_config(),
        pipeline_kwargs=chosen.to_pipeline_kwargs(),
        reason=reason,
        alternatives=alternatives,
    )


__all__: list[str] = [
    "IMAGE_MODEL_PROFILES",
    "IMAGE_VRAM_OVERHEAD_MULTIPLIER",
    "ImageLicenseKindEnum",
    "ImageModelProfile",
    "ImageModelRecommendation",
    "ImageUsageEnum",
    "ResolvedOffloadMode",
    "get_image_model_profile",
    "list_image_models",
    "recommend_image_model",
    "resolve_cpu_offload_mode",
    "should_use_cpu_offload",
]
