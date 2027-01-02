"""Image-to-Video model profiles, licensing metadata and recommendations.

While :class:`~tempest_agents.genai.catalog.VideoModelEnum` names the
Hugging Face checkpoints, this module records the facts needed to pick one
safely and run it without exhausting VRAM:

* **Licensing and intended use** — separating study, research and commercial
  deployments, with permissive licenses (Apache-2.0) kept distinct from
  conditional community licenses (Stability AI Community, LTXV Open Weights,
  OpenRAIL-M, Skywork Community, CogVideoX) and non-commercial research
  licenses.
* **Runtime footprint** — measured from public Hub blobs and safetensors
  header dtypes on 2027-01-02. When a Hub repository stores ``float32``
  shards that load into ``bfloat16`` at runtime (for example, Wan2.1/2.2 and
  T5 text encoders), ``weights_bytes`` and ``largest_component_bytes`` reflect
  the **runtime** ``bfloat16`` footprint while ``notes`` records the raw
  download size.
* **Verified inference defaults** — resolution, frame count, FPS, step count,
  guidance scale, prompt support and diffusers pipeline class name.

Everything here imports without ``diffusers``, ``torch`` or ``PIL``.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Final

from pydantic import Field
from tempest_common.enums import BaseStrEnum
from tempest_common.schemas import BaseSchema

from tempest_agents.genai._diffusion import (
    ResolvedOffloadMode,
    offload_mode_for_budget,
    pick_device_and_vram,
)
from tempest_agents.genai.catalog import VideoModelEnum
from tempest_agents.genai.hardware import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    probe_hardware,
)
from tempest_agents.genai.schemas import (
    HardwareInfo,
    ModelDtypeEnum,
    VideoGenerationConfig,
)

_GIB: Final[int] = 1024**3

VIDEO_VRAM_OVERHEAD_MULTIPLIER: Final[float] = 1.35
"""Safety multiplier for video temporal activations and 3D VAE decoding."""


class VideoUsageEnum(BaseStrEnum):
    """Intended usage tier for picking an Image-to-Video model.

    * ``STUDY`` — learning, prototyping, smoke tests and smaller GPUs.
    * ``RESEARCH`` — exploratory or academic work where conditional or
      non-commercial licenses are acceptable.
    * ``COMMERCIAL`` — production or revenue-generating use. Defaults to
      permissive licenses (Apache-2.0) unless conditional community licenses
      are opted into explicitly.
    """

    STUDY = "study"
    RESEARCH = "research"
    COMMERCIAL = "commercial"


class VideoLicenseKindEnum(BaseStrEnum):
    """Broad license category governing commercial deployment.

    * ``PERMISSIVE`` — Apache-2.0 or MIT on the model weights.
    * ``CONDITIONAL_COMMERCIAL`` — commercial use is allowed subject to
      acceptable-use clauses, registration or revenue thresholds.
    * ``NON_COMMERCIAL`` — study, evaluation and research only.
    """

    PERMISSIVE = "permissive"
    CONDITIONAL_COMMERCIAL = "conditional_commercial"
    NON_COMMERCIAL = "non_commercial"


class VideoModelProfile(BaseSchema):
    """Static metadata and defaults for one Image-to-Video checkpoint.

    Attributes:
        model_id (str): Hugging Face repository id.
        license_spdx (str): License identifier from the repository card or
            license file.
        license_kind (VideoLicenseKindEnum): Permissive, conditional or
            non-commercial classification.
        commercial_allowed (bool): Whether commercial use is permitted (with
            or without license conditions).
        license_notes (str): Important clauses such as revenue caps,
            registration requirements or acceptable-use rules.
        usages (list[VideoUsageEnum]): Usage tiers this model fits well.
        gated (bool): Whether downloading the repository requires accepting
            terms and passing an HF token.
        components_gated (bool): Whether a referenced sub-component may
            require an HF token even when the main repository is public.
        weights_bytes (int): Approximate runtime weight size in bytes for the
            recommended dtype/variant (excluding unused alternative shards).
        largest_component_bytes (int | None): Size in bytes of the single
            largest runtime submodule (``unet``, ``transformer`` or
            ``text_encoder``) when measured from Hub blobs.
        recommended_vram_bytes (int): Free VRAM suggested for full GPU
            placement without CPU offload.
        default_dtype (ModelDtypeEnum): Preferred weight precision on GPU.
        variant (str | None): Optional diffusers weight variant (such as
            ``"fp16"``).
        default_steps (int): Recommended ``num_inference_steps``.
        default_guidance_scale (float): Recommended guidance scale.
        default_width (int): Native output width in pixels.
        default_height (int): Native output height in pixels.
        default_num_frames (int): Native frame count per clip.
        default_fps (int): Native frame rate in frames per second.
        supports_prompt (bool): Whether the pipeline accepts text prompts.
        supports_negative_prompt (bool): Whether the pipeline accepts
            negative prompts.
        supports_image_to_video (bool): Whether Image-to-Video is supported.
        supports_text_to_video (bool): Whether the checkpoint also supports
            Text-to-Video.
        diffusers_pipeline_class (str): Explicit diffusers pipeline class
            name used to load this checkpoint for Image-to-Video.
        quality_rank (int): Relative ordering used by
            :func:`recommend_video_model` (higher is better).
        notes (str): Operational guidance, including Hub download size and
            consumer GPU limitations.
    """

    model_id: str
    license_spdx: str
    license_kind: VideoLicenseKindEnum
    commercial_allowed: bool
    license_notes: str = ""
    usages: list[VideoUsageEnum] = Field(default_factory=list)
    gated: bool = False
    components_gated: bool = False
    weights_bytes: int = Field(gt=0)
    largest_component_bytes: int | None = Field(default=None, gt=0)
    recommended_vram_bytes: int = Field(gt=0)
    default_dtype: ModelDtypeEnum = ModelDtypeEnum.BFLOAT16
    variant: str | None = None
    default_steps: int = Field(gt=0)
    default_guidance_scale: float = Field(ge=0.0)
    default_width: int = Field(gt=0)
    default_height: int = Field(gt=0)
    default_num_frames: int = Field(gt=0)
    default_fps: int = Field(gt=0)
    supports_prompt: bool = True
    supports_negative_prompt: bool = True
    supports_image_to_video: bool = True
    supports_text_to_video: bool = False
    diffusers_pipeline_class: str
    quality_rank: int = Field(default=1, ge=1)
    notes: str = ""

    def to_default_config(self) -> VideoGenerationConfig:
        """Build a :class:`VideoGenerationConfig` with this model's defaults.

        Returns:
            VideoGenerationConfig: Config carrying ``steps``,
            ``guidance_scale``, ``width``, ``height``, ``num_frames`` and
            ``fps``.
        """
        return VideoGenerationConfig(
            steps=self.default_steps,
            guidance_scale=self.default_guidance_scale,
            width=self.default_width,
            height=self.default_height,
            num_frames=self.default_num_frames,
            fps=self.default_fps,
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


VIDEO_MODEL_PROFILES: Final[MappingProxyType[VideoModelEnum, VideoModelProfile]] = (
    MappingProxyType(
        {
            VideoModelEnum.SVD_XT: VideoModelProfile(
                model_id=VideoModelEnum.SVD_XT,
                license_spdx="stabilityai-svd-community",
                license_kind=VideoLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "Stability AI Community License: free for research and "
                    "commercial use under US$1M annual revenue; enterprise "
                    "license required above that threshold."
                ),
                usages=[
                    VideoUsageEnum.STUDY,
                    VideoUsageEnum.RESEARCH,
                    VideoUsageEnum.COMMERCIAL,
                ],
                gated=False,
                weights_bytes=_gib(4.20),
                largest_component_bytes=_gib(2.84),
                recommended_vram_bytes=_gib(6.0),
                default_dtype=ModelDtypeEnum.FLOAT16,
                variant="fp16",
                default_steps=25,
                default_guidance_scale=3.0,
                default_width=1024,
                default_height=576,
                default_num_frames=25,
                default_fps=7,
                supports_prompt=False,
                supports_negative_prompt=False,
                supports_image_to_video=True,
                supports_text_to_video=False,
                diffusers_pipeline_class="StableVideoDiffusionPipeline",
                quality_rank=2,
                notes=(
                    "Measured Hub fp16 blobs: 4.20 GiB total (unet 2.84 GiB, "
                    "image_encoder 1.18 GiB, vae 0.18 GiB). Image-only "
                    "conditioning (no text prompt); set decode_chunk_size "
                    "(for example 2-4) on 6-8 GB GPUs. Fits on 16 GB "
                    "without offload and on 6-8 GB with model offload."
                ),
            ),
            VideoModelEnum.SVD_XT_1_1: VideoModelProfile(
                model_id=VideoModelEnum.SVD_XT_1_1,
                license_spdx="stabilityai-svd-1-1-community",
                license_kind=VideoLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "Stability AI Community License: free for research and "
                    "commercial use under US$1M annual revenue. Repository is "
                    "gated on Hub and requires accepting terms + HF token."
                ),
                usages=[
                    VideoUsageEnum.STUDY,
                    VideoUsageEnum.RESEARCH,
                    VideoUsageEnum.COMMERCIAL,
                ],
                gated=True,
                weights_bytes=_gib(4.20),
                largest_component_bytes=_gib(2.84),
                recommended_vram_bytes=_gib(6.0),
                default_dtype=ModelDtypeEnum.FLOAT16,
                variant="fp16",
                default_steps=25,
                default_guidance_scale=3.0,
                default_width=1024,
                default_height=576,
                default_num_frames=25,
                default_fps=6,
                supports_prompt=False,
                supports_negative_prompt=False,
                supports_image_to_video=True,
                supports_text_to_video=False,
                diffusers_pipeline_class="StableVideoDiffusionPipeline",
                quality_rank=3,
                notes=(
                    "Measured Hub fp16 blobs: 4.20 GiB total (unet 2.84 GiB, "
                    "image_encoder 1.18 GiB, vae 0.18 GiB). Improved motion "
                    "consistency over SVD-XT at 6 fps; gated on Hub. Use "
                    "decode_chunk_size=2-4 on 6-8 GB GPUs."
                ),
            ),
            VideoModelEnum.LTX_VIDEO: VideoModelProfile(
                model_id=VideoModelEnum.LTX_VIDEO,
                license_spdx="ltxv-open-weights-0.x",
                license_kind=VideoLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "LTXV Open Weights License 0.X: permits commercial use "
                    "for entities under US$10M annual revenue; paid "
                    "commercial agreement required above that threshold."
                ),
                usages=[
                    VideoUsageEnum.STUDY,
                    VideoUsageEnum.RESEARCH,
                    VideoUsageEnum.COMMERCIAL,
                ],
                gated=False,
                weights_bytes=_gib(14.01),
                largest_component_bytes=_gib(8.87),
                recommended_vram_bytes=_gib(19.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                variant=None,
                default_steps=50,
                default_guidance_scale=3.0,
                default_width=704,
                default_height=480,
                default_num_frames=161,
                default_fps=24,
                supports_prompt=True,
                supports_negative_prompt=True,
                supports_image_to_video=True,
                supports_text_to_video=True,
                diffusers_pipeline_class="LTXImageToVideoPipeline",
                quality_rank=4,
                notes=(
                    "Measured Hub diffusers subfolders: text_encoder 17.74 "
                    "GiB (F32 -> ~8.87 GiB bf16), transformer 7.17 GiB "
                    "(F32 -> ~3.58 GiB bf16), vae 1.56 GiB (~14.01 GiB "
                    "runtime bf16; repo root also holds 209.9 GiB of single-"
                    "file checkpoints ignored by diffusers). Uses model "
                    "offload on 16 GB GPUs and sequential offload on 6-8 GB."
                ),
            ),
            VideoModelEnum.LTX_VIDEO_0_9_5: VideoModelProfile(
                model_id=VideoModelEnum.LTX_VIDEO_0_9_5,
                license_spdx="OpenRAIL-M",
                license_kind=VideoLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "Distributed under ltx-video-2b-v0.9.5 OpenRAIL-M terms; "
                    "commercial use is allowed subject to acceptable-use "
                    "restrictions and downstream flow-down clauses."
                ),
                usages=[
                    VideoUsageEnum.STUDY,
                    VideoUsageEnum.RESEARCH,
                    VideoUsageEnum.COMMERCIAL,
                ],
                gated=False,
                weights_bytes=_gib(14.77),
                largest_component_bytes=_gib(8.87),
                recommended_vram_bytes=_gib(20.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                variant=None,
                default_steps=50,
                default_guidance_scale=3.0,
                default_width=704,
                default_height=480,
                default_num_frames=161,
                default_fps=24,
                supports_prompt=True,
                supports_negative_prompt=True,
                supports_image_to_video=True,
                supports_text_to_video=True,
                diffusers_pipeline_class="LTXImageToVideoPipeline",
                quality_rank=5,
                notes=(
                    "Measured Hub blobs: text_encoder 17.74 GiB (F32 -> "
                    "~8.87 GiB bf16), transformer 3.58 GiB (bf16), vae 2.32 "
                    "GiB (~14.77 GiB runtime bf16; 23.65 GiB download). "
                    "Uses model offload on 16 GB GPUs and sequential offload "
                    "on 6-8 GB. Enable VAE tiling for long clips."
                ),
            ),
            VideoModelEnum.SKYREELS_V2_I2V_1_3B: VideoModelProfile(
                model_id=VideoModelEnum.SKYREELS_V2_I2V_1_3B,
                license_spdx="skywork-community",
                license_kind=VideoLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "Skywork Community License: permits commercial use "
                    "subject to its safety, compliance and acceptable-use "
                    "terms."
                ),
                usages=[VideoUsageEnum.RESEARCH, VideoUsageEnum.COMMERCIAL],
                gated=False,
                weights_bytes=_gib(15.15),
                largest_component_bytes=_gib(10.58),
                recommended_vram_bytes=_gib(21.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                variant=None,
                default_steps=50,
                default_guidance_scale=5.0,
                default_width=960,
                default_height=544,
                default_num_frames=97,
                default_fps=24,
                supports_prompt=True,
                supports_negative_prompt=True,
                supports_image_to_video=True,
                supports_text_to_video=False,
                diffusers_pipeline_class="SkyReelsV2ImageToVideoPipeline",
                quality_rank=6,
                notes=(
                    "Measured Hub blobs: text_encoder 21.16 GiB (F32 -> "
                    "~10.58 GiB bf16), transformer 5.83 GiB (F32 -> ~2.92 "
                    "GiB bf16), image_encoder 2.35 GiB (~1.18 GiB bf16), "
                    "vae 0.47 GiB (~15.15 GiB runtime bf16; 29.82 GiB "
                    "download). Uses model/sequential offload on 16 GB GPUs "
                    "and sequential offload on 6-8 GB."
                ),
            ),
            VideoModelEnum.COGVIDEOX_5B_I2V: VideoModelProfile(
                model_id=VideoModelEnum.COGVIDEOX_5B_I2V,
                license_spdx="cogvideox-license",
                license_kind=VideoLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "CogVideoX License: free for academic research; "
                    "commercial use requires registering for a basic "
                    "commercial license at open.bigmodel.cn/mla/form."
                ),
                usages=[VideoUsageEnum.RESEARCH, VideoUsageEnum.COMMERCIAL],
                gated=False,
                weights_bytes=_gib(20.15),
                largest_component_bytes=_gib(10.48),
                recommended_vram_bytes=_gib(28.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                variant=None,
                default_steps=50,
                default_guidance_scale=6.0,
                default_width=720,
                default_height=480,
                default_num_frames=49,
                default_fps=8,
                supports_prompt=True,
                supports_negative_prompt=True,
                supports_image_to_video=True,
                supports_text_to_video=False,
                diffusers_pipeline_class="CogVideoXImageToVideoPipeline",
                quality_rank=6,
                notes=(
                    "Measured Hub bf16 blobs: 20.15 GiB total (transformer "
                    "10.48 GiB, text_encoder 8.87 GiB, vae 0.80 GiB). "
                    "Requires CPU offload plus vae.enable_slicing() / "
                    "vae.enable_tiling() on 16 GB GPUs; sequential offload "
                    "is needed on 6-8 GB GPUs. Fixed 720x480 resolution."
                ),
            ),
            VideoModelEnum.COGVIDEOX_1_5_5B_I2V: VideoModelProfile(
                model_id=VideoModelEnum.COGVIDEOX_1_5_5B_I2V,
                license_spdx="cogvideox-license",
                license_kind=VideoLicenseKindEnum.CONDITIONAL_COMMERCIAL,
                commercial_allowed=True,
                license_notes=(
                    "CogVideoX License: free for academic research; "
                    "commercial use requires registering for a basic "
                    "commercial license at open.bigmodel.cn/mla/form."
                ),
                usages=[VideoUsageEnum.RESEARCH, VideoUsageEnum.COMMERCIAL],
                gated=False,
                weights_bytes=_gib(20.05),
                largest_component_bytes=_gib(10.38),
                recommended_vram_bytes=_gib(28.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                variant=None,
                default_steps=50,
                default_guidance_scale=6.0,
                default_width=1360,
                default_height=768,
                default_num_frames=81,
                default_fps=8,
                supports_prompt=True,
                supports_negative_prompt=True,
                supports_image_to_video=True,
                supports_text_to_video=False,
                diffusers_pipeline_class="CogVideoXImageToVideoPipeline",
                quality_rank=7,
                notes=(
                    "Measured Hub blobs: text_encoder 17.74 GiB (F32 -> "
                    "~8.87 GiB bf16), transformer 10.38 GiB (bf16), vae 0.80 "
                    "GiB (~20.05 GiB runtime bf16; 28.92 GiB download). "
                    "Supports 1360x768 at 81 frames; use CPU offload and "
                    "VAE tiling/slicing on 16 GB GPUs."
                ),
            ),
            VideoModelEnum.WAN_2_1_I2V_14B_480P: VideoModelProfile(
                model_id=VideoModelEnum.WAN_2_1_I2V_14B_480P,
                license_spdx="Apache-2.0",
                license_kind=VideoLicenseKindEnum.PERMISSIVE,
                commercial_allowed=True,
                license_notes=(
                    "Apache-2.0 weights with non-gated Hub access; safe "
                    "permissive baseline for commercial self-hosting."
                ),
                usages=[VideoUsageEnum.RESEARCH, VideoUsageEnum.COMMERCIAL],
                gated=False,
                weights_bytes=_gib(42.77),
                largest_component_bytes=_gib(30.54),
                recommended_vram_bytes=_gib(58.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                variant=None,
                default_steps=50,
                default_guidance_scale=5.0,
                default_width=832,
                default_height=480,
                default_num_frames=81,
                default_fps=16,
                supports_prompt=True,
                supports_negative_prompt=True,
                supports_image_to_video=True,
                supports_text_to_video=False,
                diffusers_pipeline_class="WanImageToVideoPipeline",
                quality_rank=8,
                notes=(
                    "Measured Hub blobs: transformer 61.08 GiB (F32 -> "
                    "~30.54 GiB bf16), text_encoder 21.16 GiB (F32 -> "
                    "~10.58 GiB bf16), image_encoder 1.18 GiB, vae 0.47 GiB "
                    "(~42.77 GiB runtime bf16; 83.89 GiB download). "
                    "Requires sequential offload on 6-24 GB GPUs."
                ),
            ),
            VideoModelEnum.WAN_2_1_I2V_14B_720P: VideoModelProfile(
                model_id=VideoModelEnum.WAN_2_1_I2V_14B_720P,
                license_spdx="Apache-2.0",
                license_kind=VideoLicenseKindEnum.PERMISSIVE,
                commercial_allowed=True,
                license_notes=(
                    "Apache-2.0 weights with non-gated Hub access; safe "
                    "permissive choice for high-resolution commercial use."
                ),
                usages=[VideoUsageEnum.RESEARCH, VideoUsageEnum.COMMERCIAL],
                gated=False,
                weights_bytes=_gib(42.77),
                largest_component_bytes=_gib(30.54),
                recommended_vram_bytes=_gib(58.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                variant=None,
                default_steps=50,
                default_guidance_scale=5.0,
                default_width=1280,
                default_height=720,
                default_num_frames=81,
                default_fps=16,
                supports_prompt=True,
                supports_negative_prompt=True,
                supports_image_to_video=True,
                supports_text_to_video=False,
                diffusers_pipeline_class="WanImageToVideoPipeline",
                quality_rank=9,
                notes=(
                    "Measured Hub blobs: transformer 61.08 GiB (F32 -> "
                    "~30.54 GiB bf16), text_encoder 21.16 GiB (F32 -> "
                    "~10.58 GiB bf16), image_encoder 1.18 GiB, vae 0.47 GiB "
                    "(~42.77 GiB runtime bf16; 83.89 GiB download). Higher "
                    "activation peak than 480P; sequential offload on "
                    "6-24 GB GPUs."
                ),
            ),
            VideoModelEnum.WAN_2_2_I2V_A14B: VideoModelProfile(
                model_id=VideoModelEnum.WAN_2_2_I2V_A14B,
                license_spdx="Apache-2.0",
                license_kind=VideoLicenseKindEnum.PERMISSIVE,
                commercial_allowed=True,
                license_notes=(
                    "Apache-2.0 weights with non-gated Hub access; MoE "
                    "dual-expert flagship suitable for commercial clusters."
                ),
                usages=[VideoUsageEnum.RESEARCH, VideoUsageEnum.COMMERCIAL],
                gated=False,
                weights_bytes=_gib(64.29),
                largest_component_bytes=_gib(26.62),
                recommended_vram_bytes=_gib(87.0),
                default_dtype=ModelDtypeEnum.BFLOAT16,
                variant=None,
                default_steps=40,
                default_guidance_scale=3.5,
                default_width=832,
                default_height=480,
                default_num_frames=81,
                default_fps=16,
                supports_prompt=True,
                supports_negative_prompt=True,
                supports_image_to_video=True,
                supports_text_to_video=False,
                diffusers_pipeline_class="WanImageToVideoPipeline",
                quality_rank=10,
                notes=(
                    "Measured Hub blobs: transformer 53.23 GiB (F32 -> "
                    "~26.62 GiB bf16), transformer_2 53.23 GiB (F32 -> "
                    "~26.62 GiB bf16), text_encoder 10.58 GiB (bf16), vae "
                    "0.47 GiB (~64.29 GiB runtime bf16; 117.52 GiB "
                    "download). Requires sequential offload on 6-24 GB GPUs "
                    "or multi-GPU / 80 GB+ datacenter hardware."
                ),
            ),
        },
    )
)
"""Immutable catalog of Image-to-Video profiles indexed by :class:`VideoModelEnum`."""


class VideoModelRecommendation(BaseSchema):
    """Result of :func:`recommend_video_model` for one usage tier and host.

    Attributes:
        usage (VideoUsageEnum): Requested usage tier.
        model_id (str): Recommended model id from :class:`VideoModelEnum`.
        profile (VideoModelProfile): Full metadata for the selected model.
        device (str): Resolved device (``"cuda"``, ``"mps"`` or ``"cpu"``).
        fits_full_vram (bool): Whether the full pipeline is expected to fit
            in effective CUDA VRAM without offloading (``False`` on CPU/MPS).
        use_cpu_offload (bool): Whether CPU offload (``model`` or
            ``sequential``) should be enabled when loading on CUDA.
        cpu_offload_mode (ResolvedOffloadMode): Concrete placement strategy
            (``"none"``, ``"model"`` or ``"sequential"``).
        effective_vram_bytes (int | None): Free CUDA VRAM after subtracting
            ``reserve_vram_bytes``; ``None`` without CUDA.
        reserved_vram_bytes (int): Desktop/OS VRAM headroom reserved on CUDA.
        config (VideoGenerationConfig): Default generation settings for the
            selected model.
        pipeline_kwargs (dict[str, Any]): Default loader kwargs (such as
            ``{"variant": "fp16"}``).
        reason (str): Human-readable explanation of the pick.
        alternatives (list[str]): Other eligible model ids for comparison.
    """

    usage: VideoUsageEnum
    model_id: str
    profile: VideoModelProfile
    device: str
    fits_full_vram: bool
    use_cpu_offload: bool
    cpu_offload_mode: ResolvedOffloadMode = "none"
    effective_vram_bytes: int | None
    reserved_vram_bytes: int
    config: VideoGenerationConfig
    pipeline_kwargs: dict[str, Any] = Field(default_factory=dict)
    reason: str
    alternatives: list[str] = Field(default_factory=list)


def get_video_model_profile(model_id: str) -> VideoModelProfile | None:
    """Look up the static profile for a known Hugging Face video model id.

    Args:
        model_id (str): Model id or :class:`VideoModelEnum` value.

    Returns:
        VideoModelProfile | None: The matching profile, or ``None`` for a
        custom id outside the catalog.
    """
    try:
        key = VideoModelEnum(model_id)
    except ValueError:
        return None
    return VIDEO_MODEL_PROFILES.get(key)


def list_video_models(
    *,
    usage: VideoUsageEnum | None = None,
    commercial_only: bool = False,
    allow_conditional_license: bool = False,
    include_gated: bool = True,
) -> list[VideoModelProfile]:
    """Filter catalogued Image-to-Video models by usage and license rules.

    Args:
        usage (VideoUsageEnum | None): When set, keep only models marked for
            this usage tier.
        commercial_only (bool): When ``True``, drop non-commercial models;
            permissive licenses are kept, and conditional commercial ones
            only when ``allow_conditional_license`` is ``True``.
        allow_conditional_license (bool): Include conditional community
            licenses when filtering commercially.
        include_gated (bool): When ``False``, exclude repositories that
            require accepting Hub terms (and components gated on Hub).

    Returns:
        list[VideoModelProfile]: Matching profiles ordered by
        ``quality_rank`` descending, then ``weights_bytes`` ascending.
        Returns ``[]`` when nothing matches.
    """
    results: list[VideoModelProfile] = []
    for profile in VIDEO_MODEL_PROFILES.values():
        if usage is not None and usage not in profile.usages:
            continue
        if commercial_only:
            if not profile.commercial_allowed:
                continue
            if (
                profile.license_kind == VideoLicenseKindEnum.CONDITIONAL_COMMERCIAL
                and not allow_conditional_license
            ):
                continue
        if not include_gated and (profile.gated or profile.components_gated):
            continue
        results.append(profile)
    results.sort(key=lambda item: (-item.quality_rank, item.weights_bytes))
    return results


def resolve_video_cpu_offload_mode(
    model_id: str,
    *,
    device: str,
    hardware: HardwareInfo | None = None,
    reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
) -> ResolvedOffloadMode:
    """Pick ``"none"``, ``"model"`` or ``"sequential"`` offload for video.

    Only applies on CUDA: unknown model ids keep ``"none"``. When effective
    free VRAM cannot hold the full pipeline (weights times
    :data:`VIDEO_VRAM_OVERHEAD_MULTIPLIER`), returns ``"sequential"`` if the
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
    profile = get_video_model_profile(model_id)
    if profile is None:
        return "none"
    hw = hardware or probe_hardware()
    resolved_device, effective_vram = pick_device_and_vram(hw, reserve_vram_bytes)
    if resolved_device != "cuda" or effective_vram is None:
        return "none"
    return offload_mode_for_budget(
        weights_bytes=profile.weights_bytes,
        largest_component_bytes=profile.largest_component_bytes,
        overhead_multiplier=VIDEO_VRAM_OVERHEAD_MULTIPLIER,
        effective_vram_bytes=effective_vram,
    )


def should_use_video_cpu_offload(
    model_id: str,
    *,
    device: str,
    hardware: HardwareInfo | None = None,
    reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
) -> bool:
    """Decide whether a catalogued video model should load with CPU offload.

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
        resolve_video_cpu_offload_mode(
            model_id,
            device=device,
            hardware=hardware,
            reserve_vram_bytes=reserve_vram_bytes,
        )
        != "none"
    )


def recommend_video_model(
    usage: VideoUsageEnum,
    *,
    hardware: HardwareInfo | None = None,
    allow_conditional_license: bool = False,
    allow_gated: bool = False,
    prefer_quality: bool = False,
    reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
) -> VideoModelRecommendation:
    """Recommend an Image-to-Video model for ``usage`` and host hardware.

    For :attr:`VideoUsageEnum.COMMERCIAL`, only permissive licenses
    (Apache-2.0) are eligible unless ``allow_conditional_license=True``. By
    default, non-gated checkpoints are preferred so callers can run without
    configuring a Hugging Face token.

    On CUDA, when ``prefer_quality`` is ``False`` the highest-ranked model
    that fits fully in effective VRAM wins (falling back to the lightest
    eligible model with CPU offload when none fits). When ``prefer_quality``
    is ``True``, the highest-ranked eligible model wins even if it requires
    CPU offload.

    Args:
        usage (VideoUsageEnum): ``STUDY``, ``RESEARCH`` or ``COMMERCIAL``.
        hardware (HardwareInfo | None): Optional hardware snapshot; probed
            when ``None``.
        allow_conditional_license (bool): Allow conditional community
            licenses for ``COMMERCIAL`` recommendations.
        allow_gated (bool): Allow gated repositories to be selected.
        prefer_quality (bool): Prefer the top-ranked eligible model even if
            it needs CPU offload on the current GPU.
        reserve_vram_bytes (int): CUDA VRAM margin reserved for the
            desktop/OS.

    Returns:
        VideoModelRecommendation: Selected model, defaults, offload strategy,
        rationale and alternatives.

    Raises:
        ValueError: When ``reserve_vram_bytes`` is negative or no catalog
            model matches the requested filters.
    """
    if reserve_vram_bytes < 0:
        raise ValueError("reserve_vram_bytes must be non-negative")

    candidates = list_video_models(
        usage=usage,
        commercial_only=usage == VideoUsageEnum.COMMERCIAL,
        allow_conditional_license=allow_conditional_license,
        include_gated=allow_gated,
    )
    if not candidates:
        raise ValueError(
            f"no video model matches usage={usage.value!r}, "
            f"allow_conditional_license={allow_conditional_license}, "
            f"allow_gated={allow_gated}.",
        )

    hw = hardware or probe_hardware()
    device, effective_vram = pick_device_and_vram(hw, reserve_vram_bytes)
    applied_reserve = reserve_vram_bytes if device == "cuda" else 0

    def _fits_full(profile: VideoModelProfile) -> bool:
        if device != "cuda" or effective_vram is None:
            return False
        required = int(profile.weights_bytes * VIDEO_VRAM_OVERHEAD_MULTIPLIER)
        return effective_vram >= required

    if device == "cpu":
        chosen = min(
            candidates,
            key=lambda item: (
                item.weights_bytes,
                item.default_width * item.default_height,
                item.default_steps,
            ),
        )
        fits_full = False
        offload_mode: ResolvedOffloadMode = "none"
        reason = (
            f"No GPU available; selected {chosen.model_id} "
            f"({chosen.license_spdx}) as the lightest eligible "
            f"{usage.value} video model."
        )
    elif device == "mps":
        chosen = (
            candidates[0]
            if prefer_quality
            else min(
                candidates,
                key=lambda item: (
                    item.weights_bytes,
                    item.default_width * item.default_height,
                    -item.quality_rank,
                ),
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
                key=lambda item: (
                    item.weights_bytes,
                    item.default_width * item.default_height,
                    -item.quality_rank,
                ),
            )
        if effective_vram is None:
            offload_mode = "none"
        else:
            offload_mode = offload_mode_for_budget(
                weights_bytes=chosen.weights_bytes,
                largest_component_bytes=chosen.largest_component_bytes,
                overhead_multiplier=VIDEO_VRAM_OVERHEAD_MULTIPLIER,
                effective_vram_bytes=effective_vram,
            )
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
    return VideoModelRecommendation(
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
    "VIDEO_MODEL_PROFILES",
    "VIDEO_VRAM_OVERHEAD_MULTIPLIER",
    "VideoLicenseKindEnum",
    "VideoModelProfile",
    "VideoModelRecommendation",
    "VideoUsageEnum",
    "get_video_model_profile",
    "list_video_models",
    "recommend_video_model",
    "resolve_video_cpu_offload_mode",
    "should_use_video_cpu_offload",
]
