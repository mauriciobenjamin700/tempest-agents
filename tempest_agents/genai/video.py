"""Local Image-to-Video generation over HuggingFace diffusers and PyAV.

:class:`VideoGenerator` mirrors :class:`~tempest_agents.genai.ImageGenerator`
so services that already self-host image or text models reuse the same
conventions: lazy load under :class:`~tempest_common.lifecycle.ModelLifecycle`,
automatic CUDA CPU offload (``auto`` / ``model`` / ``sequential`` / ``none``),
``idle_unload_seconds``, default concurrency ``1``, :meth:`from_profile`,
optional Prometheus metrics and OpenTelemetry spans.

Video synthesis is **much** heavier than still-image rendering: a single
Image-to-Video clip can take **minutes** on consumer GPUs (especially with
CPU offload enabled). HTTP services such as ``tempest-ai`` should prefer an
async background job queue or high request timeouts rather than short
synchronous timeouts.

``diffusers``, ``torch``, ``PIL`` and ``av`` are all imported inside the
functions that need them, so this module imports cleanly without the
``[video]`` extra.
"""

from __future__ import annotations

import asyncio
import io
import secrets
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Protocol

from tempest_common.lifecycle import ModelLifecycle

from tempest_agents.genai._diffusion import ResolvedOffloadMode
from tempest_agents.genai._images import load_upright_rgb
from tempest_agents.genai.catalog import VideoModelEnum
from tempest_agents.genai.hardware import DEFAULT_DESKTOP_VRAM_MARGIN_BYTES
from tempest_agents.genai.hub import ModelRef
from tempest_agents.genai.image import CPU_OFFLOAD_MODES, CpuOffloadMode, ImageSource
from tempest_agents.genai.metrics import GenAIMetrics
from tempest_agents.genai.schemas import (
    GeneratedVideo,
    HardwareInfo,
    ModelDtypeEnum,
    VideoGenerationConfig,
)
from tempest_agents.genai.text import auto_dtype_name, resolve_device
from tempest_agents.genai.tracing import genai_span
from tempest_agents.genai.video_models import (
    VideoModelProfile,
    get_video_model_profile,
    resolve_video_cpu_offload_mode,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

_MAX_SEED: int = 2**32 - 1
_SUPPORTED_VIDEO_FORMATS: tuple[str, ...] = ("mp4",)
_VIDEO_MIME_TYPES: dict[str, str] = {"mp4": "video/mp4"}


class VideoPipelineOutput(Protocol):
    """Output object returned by a diffusers Image-to-Video pipeline."""

    @property
    def frames(self) -> Sequence[Any]:
        """Generated video batches, each a sequence of frames."""
        ...


class VideoDiffusionPipeline(Protocol):
    """Minimal surface of a loaded diffusers video pipeline."""

    def __call__(self, *args: Any, **kwargs: Any) -> VideoPipelineOutput:
        """Run video diffusion inference and return generated frames."""
        ...


def _layer_video_config(
    base: VideoGenerationConfig | None,
    call: VideoGenerationConfig | None,
) -> VideoGenerationConfig | None:
    """Layer a per-call video config on top of a generator default.

    Preserves native ``width`` and ``height`` from ``base`` when omitted by
    ``call``, because video checkpoints such as CogVideoX-5B and SVD expect
    specific aspect ratios and dimensions.

    Args:
        base (VideoGenerationConfig | None): Generator default config.
        call (VideoGenerationConfig | None): Config passed to this call.

    Returns:
        VideoGenerationConfig | None: Combined config, or ``None``.
    """
    if base is None:
        return call
    base_data = base.model_dump(exclude_unset=True)
    if call is None:
        return VideoGenerationConfig.model_validate(base_data) if base_data else None
    base_data.update(call.model_dump(exclude_unset=True))
    return VideoGenerationConfig.model_validate(base_data)


def _require_diffusers() -> tuple[Any, Any]:
    """Import ``torch`` + ``diffusers`` or raise a clear ``[video]`` hint."""
    try:
        import diffusers
        import torch
    except ImportError as exc:
        raise ImportError(
            "Video generation requires the optional [video] extra. "
            "Install with: pip install tempest-agents[video]",
        ) from exc
    return torch, diffusers


def _require_pillow() -> Any:
    """Import ``PIL.Image`` or raise a clear ``[video]`` hint."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Video generation requires the optional [video] extra. "
            "Install with: pip install tempest-agents[video]",
        ) from exc
    return Image


def _require_pyav() -> Any:
    """Import PyAV (``av``) or raise a clear ``[video]`` hint."""
    try:
        import av
    except ImportError as exc:
        raise ImportError(
            "MP4 encoding requires PyAV from the optional [video] extra. "
            "Install with: pip install tempest-agents[video]",
        ) from exc
    return av


def _require_numpy() -> Any:
    """Import ``numpy`` or raise a clear ``[video]`` hint."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "MP4 encoding requires numpy from the optional [video] extra. "
            "Install with: pip install tempest-agents[video]",
        ) from exc
    return np


def _load_image(source: Any) -> Any:
    """Decode and EXIF-orient the input image for I2V conditioning."""
    return load_upright_rgb(source, _require_pillow())


def _frame_to_rgb_array(frame: Any, np: Any) -> NDArray[Any]:
    """Normalize a PIL image or NumPy frame to contiguous ``uint8`` HxWx3."""
    if frame.__class__.__module__ == "numpy":
        arr = np.asarray(frame)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0.0, 1.0)
            arr = (arr * 255.0).round().astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"expected RGB video frame with shape (H, W, 3), got {arr.shape!r}"
            )
        return np.ascontiguousarray(arr)
    rgb = frame if getattr(frame, "mode", None) == "RGB" else frame.convert("RGB")
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8))


def _encode_mp4(frames: Sequence[Any], fps: int) -> tuple[bytes, int, int, int]:
    """Encode RGB video frames directly into in-memory MP4 bytes via PyAV.

    Uses ``libx264`` with ``yuv420p`` for universal player compatibility,
    falling back to ``mpeg4`` only if ``libx264`` is absent. Avoids
    ``movflags=+faststart`` because FFmpeg's second pass tries to reopen a
    filesystem path (``"<none>"``) and fails on in-memory ``BytesIO``.

    Args:
        frames (Sequence[Any]): Generated frames (``PIL.Image`` or NumPy
            arrays).
        fps (int): Output frame rate.

    Returns:
        tuple[bytes, int, int, int]: ``(mp4_bytes, width, height, num_frames)``.

    Raises:
        ImportError: When PyAV or numpy is missing.
        ValueError: When ``frames`` is empty, ``fps`` is non-positive, or
            frame dimensions are odd under ``yuv420p``.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not frames:
        raise ValueError("video pipeline returned no frames")

    av = _require_pyav()
    np = _require_numpy()

    arrays = [_frame_to_rgb_array(frame, np) for frame in frames]
    height, width, _ = arrays[0].shape
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(
            f"MP4 yuv420p encoding requires even dimensions, got {width}x{height}"
        )

    codec = "libx264" if "libx264" in av.codec.codecs_available else "mpeg4"
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream(codec, rate=fps)
        ctx = getattr(stream, "cctx", None) or stream.codec_context
        ctx.width = width
        ctx.height = height
        ctx.pix_fmt = "yuv420p"
        if codec == "libx264":
            ctx.options = {"crf": "23", "preset": "medium"}
        for array in arrays:
            video_frame = av.VideoFrame.from_ndarray(array, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    return buffer.getvalue(), width, height, len(arrays)


def _apply_memory_optimizations(pipeline: Any) -> None:
    """Enable VAE tiling and slicing when the loaded pipeline supports them.

    Some temporal decoders (such as SVD's ``AutoencoderKLTemporalDecoder``)
    inherit ``enable_slicing()`` / ``enable_tiling()`` stubs that raise
    ``NotImplementedError`` when called; those are ignored safely.
    """
    vae = getattr(pipeline, "vae", None)
    if vae is None:
        return
    for method_name in ("enable_slicing", "enable_tiling"):
        method = getattr(vae, method_name, None)
        if callable(method):
            try:
                method()
            except NotImplementedError:
                continue


def _generator_device(
    pipeline_class_name: str,
    offload_mode: ResolvedOffloadMode,
    device: str,
) -> str:
    """Pick the device for ``torch.Generator`` matching pipeline behavior.

    Most offloaded pipelines sample initial noise on CPU, while
    ``LTXImageToVideoPipeline`` passes ``generator`` into CUDA-device noise
    draws during VAE decoding and raises ``RuntimeError`` for a CPU generator.
    """
    if pipeline_class_name == "LTXImageToVideoPipeline":
        return device
    return "cpu" if offload_mode != "none" else device


def _adapt_pipeline_kwargs(
    *,
    pipeline_class_name: str,
    prompt: str,
    effective: VideoGenerationConfig | None,
    decode_chunk_size: int | None,
    motion_bucket_id: int | None,
) -> tuple[dict[str, Any], int]:
    """Build family-specific diffusers kwargs and resolve encoding FPS.

    Args:
        pipeline_class_name (str): Diffusers pipeline class name.
        prompt (str): Conditioning text prompt.
        effective (VideoGenerationConfig | None): Layered generation config.
        decode_chunk_size (int | None): Temporal VAE decode chunk size (SVD).
        motion_bucket_id (int | None): Motion intensity hint (SVD).

    Returns:
        tuple[dict[str, Any], int]: ``(call_kwargs, fps_for_encoding)``.
    """
    call_kwargs: dict[str, Any] = {}
    if effective is not None:
        call_kwargs.update(effective.to_pipeline_kwargs())

    fps = int(call_kwargs.get("fps", 8))

    if pipeline_class_name == "StableVideoDiffusionPipeline":
        call_kwargs.pop("negative_prompt", None)
        call_kwargs.pop("guidance_scale", None)
        call_kwargs["fps"] = fps
        if decode_chunk_size is not None:
            call_kwargs["decode_chunk_size"] = decode_chunk_size
        if motion_bucket_id is not None:
            call_kwargs["motion_bucket_id"] = motion_bucket_id
        return call_kwargs, fps

    call_kwargs["prompt"] = prompt
    if pipeline_class_name == "LTXImageToVideoPipeline":
        call_kwargs.pop("fps", None)
        call_kwargs["frame_rate"] = fps
    else:
        call_kwargs.pop("fps", None)
        call_kwargs.setdefault("output_type", "pil")

    return call_kwargs, fps


class VideoGenerator:
    """A lazily-loaded local Image-to-Video diffusion pipeline.

    Example:

        >>> gen = VideoGenerator.from_profile(VideoModelEnum.SVD_XT)
        >>> video = await gen.generate_from_image("scene.png")
        >>> Path("out.mp4").write_bytes(video.data)
        >>> gen.unload()

    Note:
        Synchronous generation typically runs for **tens of seconds to
        several minutes** on consumer GPUs, especially when CPU offload is
        active. In HTTP APIs, prefer an async job queue or high request
        timeouts.

    Attributes:
        model_id (str): Hugging Face model id.
        device (str): Resolved device (``"cuda"`` / ``"mps"`` / ``"cpu"``).
        dtype (ModelDtypeEnum): Resolved compute precision.
        source (ModelRef): Weight identity forwarded to ``from_pretrained``.
        video_format (str): Output container format (``"mp4"``).
        pipeline_kwargs (dict[str, Any]): Extra ``from_pretrained`` keywords.
        default_config (VideoGenerationConfig | None): Default config layered
            under each call's config.
        cpu_offload (CpuOffloadMode): Configured CUDA offload strategy.
        reserve_vram_bytes (int): Desktop/OS VRAM headroom reserved on CUDA.
        idle_unload_seconds (float | None): Idle threshold used by
            :meth:`unload_if_idle`.
        metrics (GenAIMetrics | None): Optional Prometheus tracker.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "auto",
        dtype: str | ModelDtypeEnum = "auto",
        cache_dir: str | None = None,
        hf_token: str | None = None,
        revision: str | None = None,
        local_files_only: bool | None = None,
        trust_remote_code: bool = False,
        video_format: str = "mp4",
        pipeline_kwargs: dict[str, Any] | None = None,
        default_config: VideoGenerationConfig | None = None,
        cpu_offload: CpuOffloadMode = "auto",
        reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
        max_concurrent: int = 1,
        idle_unload_seconds: float | None = None,
        hardware: HardwareInfo | None = None,
        metrics: GenAIMetrics | None = None,
    ) -> None:
        """Configure the generator without loading weights yet.

        Args:
            model_id (str): Hugging Face Image-to-Video model id.
            device (str): ``"auto"`` / ``"cuda"`` / ``"mps"`` / ``"cpu"``.
            dtype (str | ModelDtypeEnum): Compute precision, or ``"auto"``.
            cache_dir (str | None): Local Hub cache directory.
            hf_token (str | None): Hub token for gated/private repos.
            revision (str | None): Branch, tag or commit sha.
            local_files_only (bool | None): Offline loading flag.
            trust_remote_code (bool): Allow repository code at load time.
            video_format (str): Output format (currently ``"mp4"``).
            pipeline_kwargs (dict[str, Any] | None): Extra ``from_pretrained``
                keywords.
            default_config (VideoGenerationConfig | None): Default config
                layered beneath each call's config.
            cpu_offload (CpuOffloadMode): ``"auto"``, ``"model"``,
                ``"sequential"`` or ``"none"``.
            reserve_vram_bytes (int): CUDA desktop/OS VRAM margin.
            max_concurrent (int): Simultaneous renders (default ``1``).
            idle_unload_seconds (float | None): Idle unload threshold.
            hardware (HardwareInfo | None): Optional hardware snapshot.
            metrics (GenAIMetrics | None): Optional Prometheus metrics.

        Raises:
            ValueError: When ``max_concurrent`` is not positive,
                ``cpu_offload`` is unknown, ``reserve_vram_bytes`` is
                negative, or ``video_format`` is unsupported.
        """
        if max_concurrent <= 0:
            raise ValueError("max_concurrent must be positive")
        if cpu_offload not in CPU_OFFLOAD_MODES:
            raise ValueError(
                f"unknown cpu_offload {cpu_offload!r}; expected one of "
                f"{', '.join(CPU_OFFLOAD_MODES)}.",
            )
        if reserve_vram_bytes < 0:
            raise ValueError("reserve_vram_bytes must be non-negative")
        normalized_format = video_format.lower()
        if normalized_format not in _SUPPORTED_VIDEO_FORMATS:
            raise ValueError(
                f"unsupported video_format {video_format!r}; expected one of "
                f"{', '.join(_SUPPORTED_VIDEO_FORMATS)}.",
            )

        self.model_id = model_id
        self.device = resolve_device(device, hardware)
        self.dtype = (
            ModelDtypeEnum(auto_dtype_name(self.device))
            if dtype == "auto"
            else ModelDtypeEnum(dtype)
        )
        self.source = ModelRef(
            model_id=model_id,
            revision=revision,
            cache_dir=cache_dir,
            token=hf_token,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        self.video_format = normalized_format
        self.pipeline_kwargs: dict[str, Any] = dict(pipeline_kwargs or {})
        self.default_config = default_config
        self.cpu_offload: CpuOffloadMode = cpu_offload
        self.reserve_vram_bytes = reserve_vram_bytes
        self.idle_unload_seconds = idle_unload_seconds
        self.metrics = metrics
        self._hardware = hardware
        self._cpu_offload_mode_active: ResolvedOffloadMode = "none"
        self._pipeline: VideoDiffusionPipeline | None = None
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._lifecycle = ModelLifecycle(
            build=self._build,
            release=self._release,
            is_loaded=lambda: self._pipeline is not None,
        )

    @classmethod
    def from_profile(
        cls,
        model_id: str | VideoModelEnum,
        *,
        device: str = "auto",
        dtype: str | ModelDtypeEnum = "auto",
        cache_dir: str | None = None,
        hf_token: str | None = None,
        revision: str | None = None,
        local_files_only: bool | None = None,
        trust_remote_code: bool = False,
        video_format: str = "mp4",
        pipeline_kwargs: dict[str, Any] | None = None,
        default_config: VideoGenerationConfig | None = None,
        cpu_offload: CpuOffloadMode = "auto",
        reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
        max_concurrent: int = 1,
        idle_unload_seconds: float | None = None,
        hardware: HardwareInfo | None = None,
        metrics: GenAIMetrics | None = None,
    ) -> VideoGenerator:
        """Build a :class:`VideoGenerator` pre-configured from its profile.

        Args:
            model_id (str | VideoModelEnum): Catalogued video model id.
            device (str): Target device or ``"auto"``.
            dtype (str | ModelDtypeEnum): Precision override or ``"auto"``.
            cache_dir (str | None): Local Hub cache directory.
            hf_token (str | None): Optional Hugging Face token.
            revision (str | None): Optional Hub revision.
            local_files_only (bool | None): Offline loading flag.
            trust_remote_code (bool): Allow repository code at load time.
            video_format (str): Output format (``"mp4"``).
            pipeline_kwargs (dict[str, Any] | None): Extra loader kwargs.
            default_config (VideoGenerationConfig | None): Config layered on
                top of profile defaults.
            cpu_offload (CpuOffloadMode): Offload strategy.
            reserve_vram_bytes (int): CUDA desktop VRAM margin.
            max_concurrent (int): Simultaneous renders.
            idle_unload_seconds (float | None): Idle unload threshold.
            hardware (HardwareInfo | None): Optional hardware snapshot.
            metrics (GenAIMetrics | None): Optional Prometheus metrics.

        Returns:
            VideoGenerator: Configured generator instance.

        Raises:
            ValueError: When ``model_id`` is not in
                :data:`~tempest_agents.genai.video_models.VIDEO_MODEL_PROFILES`.
        """
        resolved_id = str(model_id)
        profile = get_video_model_profile(resolved_id)
        if profile is None:
            raise ValueError(
                f"unknown video model {resolved_id!r}; use VideoGenerator() "
                "directly or pick a member of VideoModelEnum.",
            )
        resolved_device = resolve_device(device, hardware)
        effective_dtype: str | ModelDtypeEnum = (
            profile.default_dtype
            if dtype == "auto" and resolved_device != "cpu"
            else dtype
        )
        merged_kwargs: dict[str, Any] = {
            **profile.to_pipeline_kwargs(),
            **(pipeline_kwargs or {}),
        }
        effective_config = _layer_video_config(
            profile.to_default_config(),
            default_config,
        )
        return cls(
            resolved_id,
            device=resolved_device,
            dtype=effective_dtype,
            cache_dir=cache_dir,
            hf_token=hf_token,
            revision=revision,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            video_format=video_format,
            pipeline_kwargs=merged_kwargs,
            default_config=effective_config,
            cpu_offload=cpu_offload,
            reserve_vram_bytes=reserve_vram_bytes,
            max_concurrent=max_concurrent,
            idle_unload_seconds=idle_unload_seconds,
            hardware=hardware,
            metrics=metrics,
        )

    @property
    def profile(self) -> VideoModelProfile | None:
        """Return the catalogued profile for :attr:`model_id`, if any."""
        return get_video_model_profile(self.model_id)

    @property
    def cpu_offload_mode_active(self) -> ResolvedOffloadMode:
        """Return the active CUDA offload mode for the loaded pipeline."""
        return self._cpu_offload_mode_active

    @property
    def cpu_offload_active(self) -> bool:
        """Return whether the loaded pipeline uses CPU offload."""
        return self._cpu_offload_mode_active != "none"

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` once the pipeline is in memory."""
        return self._pipeline is not None

    @property
    def seconds_idle(self) -> float:
        """Return seconds since the pipeline was last in use."""
        return self._lifecycle.seconds_idle()

    @property
    def pipeline(self) -> VideoDiffusionPipeline:
        """Return the underlying diffusers pipeline (loads on first access)."""
        self.load()
        if self._pipeline is None:
            raise RuntimeError("video pipeline is not loaded")
        return self._pipeline

    def load(self) -> None:
        """Download (if needed) and load the video pipeline (idempotent)."""
        self._lifecycle.load()

    def _resolve_offload_mode(self) -> ResolvedOffloadMode:
        """Resolve which offload strategy :meth:`_build` should apply."""
        if self.device != "cuda":
            return "none"
        if self.cpu_offload == "model":
            return "model"
        if self.cpu_offload == "sequential":
            return "sequential"
        if self.cpu_offload == "none":
            return "none"
        return resolve_video_cpu_offload_mode(
            self.model_id,
            device=self.device,
            hardware=self._hardware,
            reserve_vram_bytes=self.reserve_vram_bytes,
        )

    def _pipeline_class_name(self) -> str:
        """Determine the diffusers pipeline class name for this instance."""
        profile = self.profile
        if profile is not None:
            return profile.diffusers_pipeline_class
        if self._pipeline is not None:
            return type(self._pipeline).__name__
        return "DiffusionPipeline"

    def _build(self) -> None:  # pragma: no cover - needs torch + a real model
        """Build the pipeline once under the lifecycle load lock."""
        torch, diffusers = _require_diffusers()
        kwargs: dict[str, Any] = {
            "torch_dtype": getattr(torch, self.dtype.value),
            **self.source.loader_kwargs(),
            **self.pipeline_kwargs,
        }
        profile = self.profile
        if profile is not None:
            loader_cls = getattr(diffusers, profile.diffusers_pipeline_class)
        else:
            loader_cls = diffusers.DiffusionPipeline
        pipeline = loader_cls.from_pretrained(self.model_id, **kwargs)
        _apply_memory_optimizations(pipeline)
        mode = self._resolve_offload_mode()
        if mode == "sequential":
            pipeline.enable_sequential_cpu_offload()
            self._cpu_offload_mode_active = "sequential"
            self._pipeline = pipeline
        elif mode == "model":
            pipeline.enable_model_cpu_offload()
            self._cpu_offload_mode_active = "model"
            self._pipeline = pipeline
        else:
            self._cpu_offload_mode_active = "none"
            self._pipeline = pipeline.to(self.device)

    def unload(self) -> None:
        """Free the pipeline and return cached CUDA memory when loaded."""
        self._lifecycle.unload()

    def _release(self) -> None:
        """Drop the loaded pipeline and clear cached CUDA blocks."""
        self._pipeline = None
        self._cpu_offload_mode_active = "none"
        try:  # pragma: no cover - only meaningful with torch + CUDA
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def unload_if_idle(self) -> bool:
        """Free the pipeline when idle longer than :attr:`idle_unload_seconds`."""
        return self._lifecycle.unload_if_idle(self.idle_unload_seconds)

    def _resolve_seed(self, config: VideoGenerationConfig | None) -> int:
        """Return the configured seed or draw a reproducible random seed."""
        if config is not None and config.seed is not None:
            return config.seed
        return secrets.randbelow(_MAX_SEED)

    def _run_sync(
        self,
        *,
        image: ImageSource,
        call_kwargs: dict[str, Any],
        fps: int,
        seed: int,
    ) -> GeneratedVideo:
        """Load if needed, decode image, run inference and encode MP4."""
        with self._lifecycle.use():
            torch, _ = _require_diffusers()
            if self._pipeline is None:
                raise RuntimeError("video pipeline is not loaded")
            input_image = _load_image(image)
            generator_device = _generator_device(
                self._pipeline_class_name(),
                self._cpu_offload_mode_active,
                self.device,
            )
            generator = torch.Generator(device=generator_device).manual_seed(seed)
            output = self._pipeline(
                image=input_image,
                generator=generator,
                **call_kwargs,
            )
            frames = output.frames[0]
            data, width, height, num_frames = _encode_mp4(frames, fps)
            return GeneratedVideo(
                data=data,
                seed=seed,
                width=width,
                height=height,
                num_frames=num_frames,
                fps=fps,
                duration_seconds=round(num_frames / fps, 4),
                mime_type=_VIDEO_MIME_TYPES[self.video_format],
                video_format=self.video_format,
            )

    async def generate_from_image(
        self,
        image: ImageSource,
        prompt: str = "",
        *,
        config: VideoGenerationConfig | None = None,
        decode_chunk_size: int | None = None,
        motion_bucket_id: int | None = None,
    ) -> GeneratedVideo:
        """Generate an MP4 video clip from a starting image.

        Runs the blocking pipeline (including lazy load, EXIF orientation
        normalization and MP4 encoding) in a worker thread gated by the
        concurrency semaphore. Synchronous execution may take minutes on
        consumer GPUs.

        Args:
            image (ImageSource): Starting frame (path, ``bytes``,
                ``PIL.Image`` or NumPy array).
            prompt (str): Conditioning motion/scene prompt (ignored by
                image-only checkpoints such as Stable Video Diffusion).
            config (VideoGenerationConfig | None): Optional per-call
                overrides layered on top of ``default_config``.
            decode_chunk_size (int | None): Optional temporal VAE decode
                chunk size forwarded to SVD pipelines to curb peak VRAM.
            motion_bucket_id (int | None): Optional motion intensity value
                forwarded to SVD pipelines.

        Returns:
            GeneratedVideo: Encoded MP4 bytes with dimensions, frame count,
            FPS, duration and seed.

        Raises:
            ImportError: When the ``[video]`` extra is missing.
            TypeError: When ``image`` is not a supported source type.
            ValueError: When ``decode_chunk_size`` is not positive or
                ``motion_bucket_id`` is negative.
        """
        if decode_chunk_size is not None and decode_chunk_size <= 0:
            raise ValueError("decode_chunk_size must be positive")
        if motion_bucket_id is not None and motion_bucket_id < 0:
            raise ValueError("motion_bucket_id must be non-negative")

        effective = _layer_video_config(self.default_config, config)
        seed = self._resolve_seed(effective)
        call_kwargs, fps = _adapt_pipeline_kwargs(
            pipeline_class_name=self._pipeline_class_name(),
            prompt=prompt,
            effective=effective,
            decode_chunk_size=decode_chunk_size,
            motion_bucket_id=motion_bucket_id,
        )

        async def _execute() -> GeneratedVideo:
            async with self._semaphore:
                return await asyncio.to_thread(
                    self._run_sync,
                    image=image,
                    call_kwargs=call_kwargs,
                    fps=fps,
                    seed=seed,
                )

        async with genai_span("image_to_video", self.model_id):
            if self.metrics is None:
                return await _execute()
            async with self.metrics.track(self.model_id, "image_to_video"):
                return await _execute()


__all__: list[str] = [
    "VideoDiffusionPipeline",
    "VideoGenerator",
    "VideoPipelineOutput",
]
