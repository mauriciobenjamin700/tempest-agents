"""Local image generation over HuggingFace diffusers.

`ImageGenerator` loads a diffusion pipeline once and renders on your own
hardware. It mirrors :class:`~tempest_agents.genai.TextGenerator` —
same device/precision resolution, same lazy load, same idle unload, same
Hub pinning keywords — so a service that already self-hosts a language
model gains images without learning a second set of conventions.

Two operations, one loaded pipeline: :meth:`ImageGenerator.generate`
(text to image) and :meth:`ImageGenerator.edit` (image to image). The
second is built with ``AutoPipelineForImage2Image.from_pipe``, which
**reuses the already-loaded components** instead of allocating a second
copy of the weights — an SDXL pipeline is ~7 GB, and loading it twice on
one card is how a service OOMs at the first edit request.

``diffusers`` and ``torch`` are imported inside :meth:`ImageGenerator.load`,
so this module imports without the ``[image]`` extra.

Concurrency defaults to **one** render at a time. Unlike a language model,
a diffusion pipeline saturates the GPU on a single call; running two
concurrently makes both slower and doubles peak VRAM.
"""

from __future__ import annotations

import asyncio
import io
import secrets
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from tempest_common.lifecycle import ModelLifecycle

from tempest_agents.genai._diffusion import diffusers_dtype_kwarg
from tempest_agents.genai._images import load_upright_rgb
from tempest_agents.genai.catalog import ImageModelEnum
from tempest_agents.genai.hardware import DEFAULT_DESKTOP_VRAM_MARGIN_BYTES
from tempest_agents.genai.hub import ModelRef
from tempest_agents.genai.image_models import (
    ImageModelProfile,
    ResolvedOffloadMode,
    get_image_model_profile,
    resolve_cpu_offload_mode,
)
from tempest_agents.genai.metrics import GenAIMetrics
from tempest_agents.genai.schemas import (
    GeneratedImage,
    HardwareInfo,
    ImageGenerationConfig,
    ModelDtypeEnum,
)
from tempest_agents.genai.text import auto_dtype_name, resolve_device
from tempest_agents.genai.tracing import genai_span

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from PIL.Image import Image as PILImage

type ImageSource = str | Path | bytes | bytearray | PILImage | NDArray[Any]
"""Supported input image forms accepted by :meth:`ImageGenerator.edit`."""

_MAX_SEED: int = 2**32 - 1

CpuOffloadMode = Literal["auto", "model", "sequential", "none"]
"""How :class:`ImageGenerator` places pipeline weights on CUDA."""

CPU_OFFLOAD_MODES: tuple[CpuOffloadMode, ...] = ("auto", "model", "sequential", "none")
"""Runtime values of :data:`CpuOffloadMode`."""


def _layer_image_config(
    base: ImageGenerationConfig | None,
    call: ImageGenerationConfig | None,
    *,
    drop_size_from_base: bool = False,
) -> ImageGenerationConfig | None:
    """Layer a per-call image config on top of a generator default.

    Args:
        base (ImageGenerationConfig | None): Generator default config.
        call (ImageGenerationConfig | None): Config passed to this call.
        drop_size_from_base (bool): When ``True`` (used by ``edit``), omit
            ``width`` and ``height`` inherited from ``base`` so the input
            image keeps dictating the output dimensions unless the caller
            sets them explicitly.

    Returns:
        ImageGenerationConfig | None: Combined config, or ``None``.
    """
    if base is None:
        return call
    base_data = base.model_dump(exclude_unset=True)
    if drop_size_from_base:
        base_data.pop("width", None)
        base_data.pop("height", None)
    if call is None:
        return ImageGenerationConfig.model_validate(base_data) if base_data else None
    base_data.update(call.model_dump(exclude_unset=True))
    return ImageGenerationConfig.model_validate(base_data)


class ImagePipelineOutput(Protocol):
    """Output object returned by a diffusers text-to-image pipeline."""

    @property
    def images(self) -> Sequence[Any]:
        """Generated images, one per requested sample."""
        ...


class ImageDiffusionPipeline(Protocol):
    """Minimal surface of a loaded diffusers image pipeline."""

    def __call__(self, *args: Any, **kwargs: Any) -> ImagePipelineOutput:
        """Run diffusion inference and return generated images."""
        ...


def _require_diffusers() -> tuple[Any, Any]:
    """Import ``torch`` + ``diffusers`` or raise a helpful error.

    Returns:
        tuple[Any, Any]: ``(torch, diffusers)``.

    Raises:
        ImportError: When the ``[image]`` extra is not installed.
    """
    try:
        import diffusers
        import torch
    except ImportError as exc:
        raise ImportError(
            "Image generation requires the optional [image] extra. "
            "Install with: pip install tempest-agents[image]",
        ) from exc
    return torch, diffusers


def _require_pillow() -> Any:
    """Import ``PIL.Image`` or raise a helpful error.

    Returns:
        Any: The ``PIL.Image`` module.

    Raises:
        ImportError: When Pillow is missing (it ships with
            ``[image]``).
    """
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Image generation requires the optional [image] extra. "
            "Install with: pip install tempest-agents[image]",
        ) from exc
    return Image


def _load_image(source: Any) -> Any:
    """Load the image to edit, naming ``[image]`` when Pillow is missing.

    Args:
        source (Any): See :func:`~tempest_agents.genai._images.load_upright_rgb`.

    Returns:
        PIL.Image.Image: The upright RGB image.

    Raises:
        ImportError: When Pillow is missing.
        TypeError: When ``source`` is not a supported type.
        OSError: When the image cannot be decoded or is truncated.
    """
    return load_upright_rgb(source, _require_pillow())


def _encode(image: Any, image_format: str) -> bytes:
    """Encode a ``PIL.Image`` to bytes.

    Args:
        image (Any): The rendered ``PIL.Image``.
        image_format (str): Target encoding, lowercase (``"png"``,
            ``"jpeg"``, ``"webp"``).

    Returns:
        bytes: The encoded image.
    """
    buffer = io.BytesIO()
    image.save(buffer, format=image_format.upper())
    return buffer.getvalue()


class ImageGenerator:
    """A lazily-loaded local diffusion pipeline with idle unload.

    Example:

        >>> gen = ImageGenerator("stabilityai/sdxl-turbo")
        >>> images = await gen.generate(
        ...     "a lighthouse at dawn",
        ...     config=ImageGenerationConfig(steps=4, guidance_scale=0.0),
        ... )
        >>> Path("out.png").write_bytes(images[0].data)
        >>> gen.unload()

    Attributes:
        model_id (str): The HuggingFace model id.
        device (str): The resolved device (``cuda`` / ``mps`` / ``cpu``).
        dtype (ModelDtypeEnum): The resolved compute precision.
        source (ModelRef): The resolved weight identity forwarded to
            ``from_pretrained``.
        image_format (str): Encoding of the returned bytes.
        pipeline_kwargs (dict[str, Any]): Extra ``from_pretrained``
            keywords, applied last so they override what the SDK computes.
        idle_unload_seconds (float | None): Idle threshold used by
            :meth:`unload_if_idle`.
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
        image_format: str = "png",
        pipeline_kwargs: dict[str, Any] | None = None,
        default_config: ImageGenerationConfig | None = None,
        cpu_offload: CpuOffloadMode = "auto",
        reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
        max_concurrent: int = 1,
        idle_unload_seconds: float | None = None,
        hardware: HardwareInfo | None = None,
        metrics: GenAIMetrics | None = None,
    ) -> None:
        """Configure the generator (does not load weights yet).

        Args:
            model_id (str): HuggingFace diffusion model id.
            device (str): ``"auto"`` / ``"cuda"`` / ``"mps"`` / ``"cpu"``.
            dtype (str | ModelDtypeEnum): Compute precision, or ``"auto"``
                (bf16 on GPU, fp32 on CPU).
            cache_dir (str | None): Where the downloaded weights are
                written and read back from. ``None`` uses the
                ``huggingface_hub`` default — ``$HF_HOME/hub``, or
                ``~/.cache/huggingface/hub`` when ``HF_HOME`` is unset —
                which is why the second run of a script starts instantly
                instead of downloading again. Point it at a mounted
                volume when the process is a container, so the layer does
                not re-download the model on every restart.
            hf_token (str | None): Hub token for gated or private
                repositories. ``None`` falls back to ``HF_TOKEN`` in the
                environment; without either, anonymous downloads work but
                are rate-limited (the Hub says so on stderr).
            revision (str | None): Branch, tag or commit sha to load;
                ``None`` follows the moving Hub default.
            local_files_only (bool | None): Load from the cache without
                touching the network — what an air-gapped or deploy-frozen
                host wants. ``None`` (the default) takes ``GENAI_OFFLINE``
                from the environment; passing the argument overrides it.
            trust_remote_code (bool): Allow the repository's own Python to
                run at load time.
            image_format (str): Encoding of the returned bytes — ``"png"``
                (lossless, the default), ``"jpeg"`` or ``"webp"``.
            pipeline_kwargs (dict[str, Any] | None): Extra keywords for
                ``from_pretrained``, for the load-time decisions the SDK
                does not model. The three that come up constantly:
                ``{"safety_checker": None}`` skips the extra CLIP that
                Stable Diffusion 1.x repositories bundle (it costs memory
                and can blank an image); ``{"variant": "fp16"}`` fetches
                the half-precision weights, roughly halving the download;
                ``{"use_safetensors": True}`` refuses a pickle checkpoint.
                Keys here win over the ones the SDK computes, so this is
                also the way to override ``torch_dtype``.
            default_config (ImageGenerationConfig | None): Optional default
                generation config layered beneath each call's ``config``.
            cpu_offload (CpuOffloadMode): CUDA placement strategy:
                ``"auto"`` (default) picks ``"none"`` when a catalogued
                model fits in effective free VRAM, ``"model"`` when its
                largest submodule fits, and ``"sequential"`` when even a
                single submodule exceeds effective VRAM (uncatalogued ids
                keep ``"none"``); ``"model"`` calls
                ``enable_model_cpu_offload()``; ``"sequential"`` calls
                ``enable_sequential_cpu_offload()``; ``"none"`` always
                calls ``pipeline.to(device)``.
            reserve_vram_bytes (int): CUDA VRAM margin reserved for the
                desktop/OS during automatic offload checks.
            max_concurrent (int): Simultaneous renders. Defaults to ``1``
                because one diffusion call already saturates the GPU.
            idle_unload_seconds (float | None): When set,
                :meth:`unload_if_idle` frees the pipeline after this many
                idle seconds.
            hardware (HardwareInfo | None): Injected snapshot for device
                and offload resolution (tests); probed when ``None``.
            metrics (GenAIMetrics | None): Optional Prometheus metrics;
                when set, :meth:`generate` / :meth:`edit` record request
                count and latency (op ``"image"`` / ``"image_edit"``).

        Raises:
            ValueError: When ``max_concurrent`` is not positive,
                ``cpu_offload`` is invalid, or ``reserve_vram_bytes`` is
                negative.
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
        self.image_format = image_format.lower()
        self.pipeline_kwargs: dict[str, Any] = dict(pipeline_kwargs or {})
        self.default_config = default_config
        self.cpu_offload: CpuOffloadMode = cpu_offload
        self.reserve_vram_bytes = reserve_vram_bytes
        self.idle_unload_seconds = idle_unload_seconds
        self.metrics = metrics
        self._hardware = hardware
        self._cpu_offload_mode_active: ResolvedOffloadMode = "none"
        self._pipeline: ImageDiffusionPipeline | None = None
        self._edit_pipeline: Any = None
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._lifecycle = ModelLifecycle(
            build=self._build,
            release=self._release,
            is_loaded=lambda: self._pipeline is not None,
        )

    @classmethod
    def from_profile(
        cls,
        model_id: str | ImageModelEnum,
        *,
        device: str = "auto",
        dtype: str | ModelDtypeEnum = "auto",
        cache_dir: str | None = None,
        hf_token: str | None = None,
        revision: str | None = None,
        local_files_only: bool | None = None,
        trust_remote_code: bool = False,
        image_format: str = "png",
        pipeline_kwargs: dict[str, Any] | None = None,
        default_config: ImageGenerationConfig | None = None,
        cpu_offload: CpuOffloadMode = "auto",
        reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
        max_concurrent: int = 1,
        idle_unload_seconds: float | None = None,
        hardware: HardwareInfo | None = None,
        metrics: GenAIMetrics | None = None,
    ) -> ImageGenerator:
        """Build an :class:`ImageGenerator` pre-configured from its profile.

        Applies the catalogued ``default_dtype`` (on GPU when
        ``dtype="auto"``), ``variant`` loader kwarg and
        ``default_config`` (steps, guidance scale and native size). Any
        explicit argument passed by the caller overrides the profile.

        Args:
            model_id (str | ImageModelEnum): Catalogued model id.
            device (str): Target device or ``"auto"``.
            dtype (str | ModelDtypeEnum): Precision override, or ``"auto"``.
            cache_dir (str | None): Local Hub cache directory.
            hf_token (str | None): Optional Hugging Face token.
            revision (str | None): Optional Hub revision.
            local_files_only (bool | None): Offline loading flag.
            trust_remote_code (bool): Allow repository code at load time.
            image_format (str): Output format (``"png"``, ``"jpeg"``,
                ``"webp"``).
            pipeline_kwargs (dict[str, Any] | None): Extra loader kwargs
                merged on top of the profile's defaults.
            default_config (ImageGenerationConfig | None): Config layered
                on top of the profile's defaults.
            cpu_offload (CpuOffloadMode): Offload strategy.
            reserve_vram_bytes (int): CUDA desktop VRAM margin.
            max_concurrent (int): Simultaneous renders.
            idle_unload_seconds (float | None): Idle unload threshold.
            hardware (HardwareInfo | None): Optional hardware snapshot.
            metrics (GenAIMetrics | None): Optional Prometheus metrics.

        Returns:
            ImageGenerator: Configured generator instance.

        Raises:
            ValueError: When ``model_id`` is not in
                :data:`~tempest_agents.genai.image_models.IMAGE_MODEL_PROFILES`.
        """
        resolved_id = str(model_id)
        profile = get_image_model_profile(resolved_id)
        if profile is None:
            raise ValueError(
                f"unknown image model {resolved_id!r}; use ImageGenerator() "
                "directly or pick a member of ImageModelEnum.",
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
        effective_config = _layer_image_config(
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
            image_format=image_format,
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
    def profile(self) -> ImageModelProfile | None:
        """Return the catalogued profile for :attr:`model_id`, if any.

        Returns:
            ImageModelProfile | None: Matching profile or ``None``.
        """
        return get_image_model_profile(self.model_id)

    @property
    def cpu_offload_mode_active(self) -> ResolvedOffloadMode:
        """Return the active CUDA offload mode for the loaded pipeline.

        Returns:
            ResolvedOffloadMode: ``"none"``, ``"model"`` or ``"sequential"``.
        """
        return self._cpu_offload_mode_active

    @property
    def cpu_offload_active(self) -> bool:
        """Return whether the loaded pipeline uses CPU offload.

        Returns:
            bool: ``True`` after :meth:`load` enabled ``model`` or
            ``sequential`` offload.
        """
        return self._cpu_offload_mode_active != "none"

    @property
    def is_loaded(self) -> bool:
        """Return ``True`` once the pipeline is in memory.

        Returns:
            bool: Whether :meth:`load` has run without a later
            :meth:`unload`.
        """
        return self._pipeline is not None

    @property
    def seconds_idle(self) -> float:
        """Return seconds since the pipeline was last in use.

        A render in flight counts as use for its whole duration, so this
        reads ``0.0`` while one runs.

        Returns:
            float: Idle time in seconds.
        """
        return self._lifecycle.seconds_idle()

    @property
    def pipeline(self) -> ImageDiffusionPipeline:
        """Return the underlying diffusers pipeline (escape hatch).

        Use it to swap the scheduler, attach a LoRA or enable a memory
        optimization the SDK does not wrap. Loads on first access, which
        blocks for the whole download and build.

        Returns:
            ImageDiffusionPipeline: The loaded ``AutoPipelineForText2Image``.
        """
        self.load()
        if self._pipeline is None:
            raise RuntimeError("image pipeline is not loaded")
        return self._pipeline

    def load(self) -> None:
        """Download (if needed) and load the diffusion pipeline.

        Idempotent — a no-op once loaded. Called automatically by
        :meth:`generate` / :meth:`edit`, on their worker thread. Safe to
        call from several threads at once: concurrent callers on a cold
        instance wait for one build.

        Raises:
            ImportError: When the ``[image]`` extra is missing.
        """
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
        return resolve_cpu_offload_mode(
            self.model_id,
            device=self.device,
            hardware=self._hardware,
            reserve_vram_bytes=self.reserve_vram_bytes,
        )

    def _build(self) -> None:  # pragma: no cover - needs torch + a real model
        """Build the pipeline; called once, under the load lock.

        Raises:
            ImportError: When the ``[image]`` extra is missing.
        """
        torch, diffusers = _require_diffusers()
        kwargs: dict[str, Any] = {
            **diffusers_dtype_kwarg(
                getattr(torch, self.dtype.value),
                overrides=self.pipeline_kwargs,
            ),
            **self.source.loader_kwargs(),
            **self.pipeline_kwargs,
        }
        profile = self.profile
        if profile is not None and profile.diffusers_pipeline_class is not None:
            loader_cls = getattr(diffusers, profile.diffusers_pipeline_class)
        else:
            loader_cls = diffusers.AutoPipelineForText2Image
        pipeline = loader_cls.from_pretrained(
            self.model_id,
            **kwargs,
        )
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
        """Free the pipeline and its memory (VRAM/RAM).

        Safe to call when not loaded. After this, the next render reloads
        the weights. While renders are in flight the release waits for
        them: the last one to finish drops the pipeline.
        """
        self._lifecycle.unload()

    def _release(self) -> None:
        """Drop both pipelines and return cached CUDA memory."""
        self._pipeline = None
        self._edit_pipeline = None
        self._cpu_offload_mode_active = "none"
        try:  # pragma: no cover - only meaningful with torch + CUDA
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def unload_if_idle(self) -> bool:
        """Free the pipeline when it has been idle past the threshold.

        Returns:
            bool: ``True`` when this call unloaded the pipeline, ``False``
            when it was already free, still in use, or no
            ``idle_unload_seconds`` was configured.
        """
        return self._lifecycle.unload_if_idle(self.idle_unload_seconds)

    def _resolve_seed(self, config: ImageGenerationConfig | None) -> int:
        """Return the seed to render with, drawing one when unset.

        A seed is always chosen — never left to the pipeline's ambient RNG
        — so every returned image carries a value that reproduces it.

        Args:
            config (ImageGenerationConfig | None): The call's config.

        Returns:
            int: The seed for this render.
        """
        if config is not None and config.seed is not None:
            return config.seed
        return secrets.randbelow(_MAX_SEED)

    def _run_sync(
        self,
        kwargs: dict[str, Any],
        seed: int,
        *,
        edit_source: Any = None,
    ) -> list[GeneratedImage]:
        """Load if needed, run a pipeline and encode its output.

        Everything blocking — the first-call load, building the
        image-to-image pipeline, decoding the input image and the render
        itself — happens here, on the worker thread, inside the
        lifecycle's ``use()`` block so an unload cannot free the pipeline
        mid-render.

        Args:
            kwargs (dict[str, Any]): Pipeline keywords, already merged.
            seed (int): The seed to bind to the torch generator.
            edit_source (Any): The starting image for an edit; ``None``
                renders from text.

        Returns:
            list[GeneratedImage]: One entry per rendered image.
        """
        with self._lifecycle.use():
            torch, _ = _require_diffusers()
            pipeline: ImageDiffusionPipeline
            if edit_source is None:
                if self._pipeline is None:
                    raise RuntimeError("image pipeline is not loaded")
                pipeline = self._pipeline
            else:
                pipeline = self._load_edit_pipeline()
                kwargs = {**kwargs, "image": _load_image(edit_source)}
            generator_device = (
                "cpu" if self._cpu_offload_mode_active != "none" else self.device
            )
            generator = torch.Generator(device=generator_device).manual_seed(seed)
            result = pipeline(generator=generator, **kwargs)
            return [
                GeneratedImage(
                    data=_encode(image, self.image_format),
                    image_format=self.image_format,
                    seed=seed,
                    width=image.width,
                    height=image.height,
                )
                for image in result.images
            ]

    async def _render(
        self,
        kwargs: dict[str, Any],
        seed: int,
        *,
        edit_source: Any = None,
    ) -> list[GeneratedImage]:
        """Run the blocking pipeline off the event loop, one at a time.

        Args:
            kwargs (dict[str, Any]): Pipeline keywords, already merged.
            seed (int): The seed for this render.
            edit_source (Any): The starting image for an edit, or ``None``.

        Returns:
            list[GeneratedImage]: The encoded results.
        """
        async with self._semaphore:
            return await asyncio.to_thread(
                self._run_sync,
                kwargs,
                seed,
                edit_source=edit_source,
            )

    async def generate(
        self,
        prompt: str,
        *,
        config: ImageGenerationConfig | None = None,
    ) -> list[GeneratedImage]:
        """Render one or more images from a text prompt.

        Runs the blocking pipeline — including the first-call load — in a
        worker thread, capped by the concurrency semaphore, so it never
        blocks the event loop.

        Example:

            >>> images = await generator.generate("a red bicycle")
            >>> images[0].seed
            418223901

        Args:
            prompt (str): What to draw.
            config (ImageGenerationConfig | None): Size, steps, guidance,
                seed and count. Unset fields fall through to the model's
                own defaults, which differ by an order of magnitude
                between a turbo model and a full one.

        Returns:
            list[GeneratedImage]: The rendered images, each carrying the
            seed that reproduces it.

        Raises:
            ImportError: When the ``[image]`` extra is missing.
        """
        effective = _layer_image_config(self.default_config, config)
        seed = self._resolve_seed(effective)
        kwargs: dict[str, Any] = {"prompt": prompt}
        if effective is not None:
            kwargs.update(effective.to_pipeline_kwargs())
        async with genai_span("image", self.model_id):
            if self.metrics is None:
                return await self._render(kwargs, seed)
            async with self.metrics.track(self.model_id, "image"):
                return await self._render(kwargs, seed)

    def _load_edit_pipeline(self) -> Any:  # pragma: no cover - needs a model
        """Build the image-to-image pipeline over the loaded components.

        ``from_pipe`` shares the already-loaded UNet, VAE and text encoders
        rather than reading a second copy off disk, so enabling edits costs
        no additional VRAM. Built under the load lock, so two concurrent
        first edits build it once.

        Returns:
            Any: The ``AutoPipelineForImage2Image``.
        """
        with self._lifecycle.load_lock:
            if self._edit_pipeline is None:
                _, diffusers = _require_diffusers()
                self._edit_pipeline = diffusers.AutoPipelineForImage2Image.from_pipe(
                    self._pipeline,
                )
            return self._edit_pipeline

    async def edit(
        self,
        prompt: str,
        image: ImageSource,
        *,
        strength: float = 0.8,
        config: ImageGenerationConfig | None = None,
    ) -> list[GeneratedImage]:
        """Redraw an existing image under a new prompt (image-to-image).

        The load, the image-to-image pipeline build and the decoding of
        ``image`` all run on the worker thread with the render, so none of
        them blocks the event loop.

        Example:

            >>> edited = await generator.edit(
            ...     "the same room, at night",
            ...     "room.png",
            ...     strength=0.6,
            ... )

        Args:
            prompt (str): What the result should depict.
            image (ImageSource): The starting image — a path, ``bytes``, a
                ``PIL.Image`` or a NumPy array.
            strength (float): How far to move from the input, ``0..1``.
                Low values keep the composition; ``1.0`` ignores the input
                almost entirely.
            config (ImageGenerationConfig | None): Steps, guidance, seed
                and count. ``width``/``height`` are usually left unset
                here — the input image sets the size.

        Returns:
            list[GeneratedImage]: The redrawn images.

        Raises:
            ImportError: When the ``[image]`` extra is missing.
            TypeError: When ``image`` is not a supported source type.
            ValueError: When ``strength`` is outside ``0..1``.
        """
        if not 0.0 <= strength <= 1.0:
            raise ValueError("strength must be between 0.0 and 1.0")
        effective = _layer_image_config(
            self.default_config,
            config,
            drop_size_from_base=True,
        )
        seed = self._resolve_seed(effective)
        kwargs: dict[str, Any] = {"prompt": prompt, "strength": strength}
        if effective is not None:
            kwargs.update(effective.to_pipeline_kwargs())
        async with genai_span("image_edit", self.model_id):
            if self.metrics is None:
                return await self._render(kwargs, seed, edit_source=image)
            async with self.metrics.track(self.model_id, "image_edit"):
                return await self._render(kwargs, seed, edit_source=image)


__all__: list[str] = [
    "CPU_OFFLOAD_MODES",
    "CpuOffloadMode",
    "ImageDiffusionPipeline",
    "ImageGenerator",
    "ImagePipelineOutput",
    "ImageSource",
]
