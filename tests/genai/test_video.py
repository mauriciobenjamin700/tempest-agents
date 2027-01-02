"""Unit tests for ``VideoGenerator``, MP4 encoding and ``[video]`` ergonomics."""

from __future__ import annotations

import io
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import av
import numpy as np
import pytest
from PIL import Image

from tempest_agents.genai import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    GeneratedVideo,
    GPUInfo,
    HardwareInfo,
    ModelDtypeEnum,
    VideoGenerationConfig,
    VideoGenerator,
    VideoModelEnum,
)
from tempest_agents.genai._diffusion import diffusers_dtype_kwarg
from tempest_agents.genai.video import (
    _adapt_pipeline_kwargs,
    _apply_memory_optimizations,
    _encode_mp4,
    _generator_device,
    _layer_video_config,
)

_GIB = 1024**3


def _cuda_hw(vram_free_gib: float) -> HardwareInfo:
    """Build a synthetic CUDA host snapshot."""
    return HardwareInfo(
        cpu_cores=16,
        ram_total_bytes=64 * _GIB,
        ram_available_bytes=48 * _GIB,
        has_cuda=True,
        gpus=[
            GPUInfo(
                index=0,
                name="Synthetic CUDA GPU",
                vram_total_bytes=int(vram_free_gib * _GIB),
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


def _make_frames(
    count: int = 6, width: int = 64, height: int = 48
) -> list[Image.Image]:
    """Generate small synthetic RGB PIL frames."""
    frames: list[Image.Image] = []
    for idx in range(count):
        color = ((idx * 40) % 255, (idx * 70) % 255, 180)
        frames.append(Image.new("RGB", (width, height), color))
    return frames


def _make_png_bytes(width: int = 32, height: int = 24) -> bytes:
    """Create in-memory PNG bytes."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (20, 100, 220)).save(buf, format="PNG")
    return buf.getvalue()


def _make_exif_rotated_jpeg(width: int = 32, height: int = 16) -> bytes:
    """Create a JPEG whose EXIF orientation rotates it 90 degrees clockwise."""
    img = Image.new("RGB", (width, height), (240, 80, 40))
    exif = img.getexif()
    exif[0x0112] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


class _FakeTorchGenerator:
    """Stand-in for ``torch.Generator``."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> _FakeTorchGenerator:
        self.seed = seed
        return self


class _FakeTorch:
    """Minimal torch stand-in used by unit tests (no CUDA)."""

    float16 = "fp16"
    bfloat16 = "bf16"
    float32 = "fp32"
    Generator = _FakeTorchGenerator
    cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)


class _FakeVideoPipeline:
    """Record calls and return synthetic PIL frames."""

    def __init__(self, frames: list[Any] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.frames = frames if frames is not None else _make_frames()
        self.slicing_enabled = False
        self.tiling_enabled = False
        self.vae = SimpleNamespace(
            enable_slicing=self._enable_slicing,
            enable_tiling=self._enable_tiling,
        )

    def _enable_slicing(self) -> None:
        self.slicing_enabled = True

    def _enable_tiling(self) -> None:
        self.tiling_enabled = True

    def __call__(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(frames=[self.frames])


def _install_fake_diffusers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ``_require_diffusers`` so tests never load real torch/CUDA."""
    monkeypatch.setattr(
        "tempest_agents.genai.video._require_diffusers",
        lambda: (_FakeTorch, SimpleNamespace()),
    )


def test_from_profile_applies_defaults_and_overrides() -> None:
    """``from_profile`` layers profile -> default_config -> call overrides."""
    gen = VideoGenerator.from_profile(
        VideoModelEnum.SVD_XT,
        device="cuda",
        hardware=_cuda_hw(16.0),
        default_config=VideoGenerationConfig(steps=15, num_frames=14),
    )
    assert gen.dtype == ModelDtypeEnum.FLOAT16
    assert gen.pipeline_kwargs == {"variant": "fp16"}
    assert gen.default_config is not None
    assert gen.default_config.steps == 15
    assert gen.default_config.num_frames == 14
    assert gen.default_config.width == 1024
    assert gen.default_config.height == 576
    assert gen.default_config.fps == 7

    with pytest.raises(ValueError, match="unknown video model"):
        VideoGenerator.from_profile("example/does-not-exist", hardware=_cpu_hw())


def test_layer_video_config_keeps_base_dimensions() -> None:
    """Native width/height stay intact when call config omits them."""
    base = VideoGenerationConfig(width=720, height=480, num_frames=49, fps=8, steps=50)
    call = VideoGenerationConfig(steps=20, seed=9)
    layered = _layer_video_config(base, call)
    assert layered == VideoGenerationConfig(
        width=720,
        height=480,
        num_frames=49,
        fps=8,
        steps=20,
        seed=9,
    )
    assert _layer_video_config(None, call) == call
    assert _layer_video_config(base, None) == base


def test_constructor_validates_arguments() -> None:
    """Invalid concurrency, offload mode, reserve or format raise ``ValueError``."""
    with pytest.raises(ValueError, match="max_concurrent"):
        VideoGenerator("x/y", max_concurrent=0, hardware=_cpu_hw())
    with pytest.raises(ValueError, match="cpu_offload"):
        VideoGenerator("x/y", cpu_offload="bogus", hardware=_cpu_hw())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reserve_vram_bytes"):
        VideoGenerator("x/y", reserve_vram_bytes=-5, hardware=_cpu_hw())
    with pytest.raises(ValueError, match="video_format"):
        VideoGenerator("x/y", video_format="avi", hardware=_cpu_hw())


@pytest.mark.parametrize(
    ("model_id", "cpu_offload", "vram_gib", "expected"),
    [
        (VideoModelEnum.SVD_XT, "auto", 16.0, "none"),
        (VideoModelEnum.LTX_VIDEO_0_9_5, "auto", 16.0, "model"),
        (VideoModelEnum.WAN_2_1_I2V_14B_480P, "auto", 16.0, "sequential"),
        (VideoModelEnum.SVD_XT, "model", 24.0, "model"),
        (VideoModelEnum.SVD_XT, "sequential", 24.0, "sequential"),
        (VideoModelEnum.WAN_2_1_I2V_14B_480P, "none", 16.0, "none"),
    ],
)
def test_resolve_offload_mode_respects_overrides(
    model_id: VideoModelEnum,
    cpu_offload: str,
    vram_gib: float,
    expected: str,
) -> None:
    """Explicit offload modes override automatic VRAM heuristics on CUDA."""
    gen = VideoGenerator.from_profile(
        model_id,
        device="cuda",
        cpu_offload=cpu_offload,  # type: ignore[arg-type]
        reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
        hardware=_cuda_hw(vram_gib),
    )
    assert gen._resolve_offload_mode() == expected


def test_adapt_pipeline_kwargs_for_each_family() -> None:
    """SVD, LTX, CogVideoX and Wan receive their family-specific keywords."""
    cfg = VideoGenerationConfig(
        width=704,
        height=480,
        num_frames=25,
        fps=24,
        steps=20,
        guidance_scale=3.0,
        negative_prompt="blurry",
    )
    svd_kwargs, svd_fps = _adapt_pipeline_kwargs(
        pipeline_class_name="StableVideoDiffusionPipeline",
        prompt="ignored",
        effective=cfg,
        decode_chunk_size=4,
        motion_bucket_id=127,
    )
    assert svd_fps == 24
    assert "prompt" not in svd_kwargs
    assert "negative_prompt" not in svd_kwargs
    assert "guidance_scale" not in svd_kwargs
    assert svd_kwargs["fps"] == 24
    assert svd_kwargs["decode_chunk_size"] == 4
    assert svd_kwargs["motion_bucket_id"] == 127

    ltx_kwargs, ltx_fps = _adapt_pipeline_kwargs(
        pipeline_class_name="LTXImageToVideoPipeline",
        prompt="ocean waves",
        effective=cfg,
        decode_chunk_size=None,
        motion_bucket_id=None,
    )
    assert ltx_fps == 24
    assert "fps" not in ltx_kwargs
    assert ltx_kwargs["frame_rate"] == 24
    assert ltx_kwargs["prompt"] == "ocean waves"

    wan_kwargs, wan_fps = _adapt_pipeline_kwargs(
        pipeline_class_name="WanImageToVideoPipeline",
        prompt="camera pan",
        effective=cfg,
        decode_chunk_size=None,
        motion_bucket_id=None,
    )
    assert wan_fps == 24
    assert "fps" not in wan_kwargs
    assert wan_kwargs["output_type"] == "pil"
    assert wan_kwargs["prompt"] == "camera pan"


def test_apply_memory_optimizations_calls_vae_hooks() -> None:
    """VAE slicing and tiling are enabled whenever implemented."""
    pipe = _FakeVideoPipeline()
    _apply_memory_optimizations(pipe)
    assert pipe.slicing_enabled is True
    assert pipe.tiling_enabled is True

    def _unsupported() -> None:
        raise NotImplementedError("not implemented for temporal decoder")

    stub_pipe = SimpleNamespace(
        vae=SimpleNamespace(enable_slicing=_unsupported, enable_tiling=_unsupported)
    )
    _apply_memory_optimizations(stub_pipe)


def test_generator_device_uses_cuda_for_ltx_with_offload() -> None:
    """LTX keeps its generator on CUDA even when CPU offload is enabled."""
    assert _generator_device("LTXImageToVideoPipeline", "sequential", "cuda") == "cuda"
    assert _generator_device("LTXImageToVideoPipeline", "none", "cpu") == "cpu"
    assert (
        _generator_device("StableVideoDiffusionPipeline", "sequential", "cuda") == "cpu"
    )
    assert _generator_device("StableVideoDiffusionPipeline", "none", "cuda") == "cuda"


def test_diffusers_dtype_kwarg_avoids_conflicts() -> None:
    """Uses ``dtype`` on diffusers 0.43+ and defers to caller overrides."""
    assert diffusers_dtype_kwarg("bf16") == {"dtype": "bf16"}
    assert diffusers_dtype_kwarg("bf16", overrides={"torch_dtype": "fp16"}) == {}
    assert diffusers_dtype_kwarg("bf16", overrides={"dtype": "fp16"}) == {}


def test_encode_mp4_roundtrips_pil_and_numpy_frames() -> None:
    """PyAV encodes PIL and float NumPy frames into readable MP4 bytes."""
    data, width, height, count = _encode_mp4(_make_frames(6, 64, 48), fps=8)
    assert width == 64
    assert height == 48
    assert count == 6
    assert b"ftyp" in data[:16]
    with av.open(io.BytesIO(data), mode="r", format="mp4") as container:
        decoded = list(container.decode(video=0))
    assert len(decoded) == 6
    assert (decoded[0].width, decoded[0].height) == (64, 48)

    np_frames = [np.zeros((48, 64, 3), dtype=np.float32) for _ in range(4)]
    np_data, np_w, np_h, np_n = _encode_mp4(np_frames, fps=12)
    assert (np_w, np_h, np_n) == (64, 48, 4)
    assert b"ftyp" in np_data[:16]

    with pytest.raises(ValueError, match="even dimensions"):
        _encode_mp4(_make_frames(2, 63, 48), fps=8)
    with pytest.raises(ValueError, match="no frames"):
        _encode_mp4([], fps=8)
    with pytest.raises(ValueError, match="fps"):
        _encode_mp4(_make_frames(2, 64, 48), fps=0)


async def test_generate_from_image_supports_bytes_path_and_exif(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """``generate_from_image`` accepts bytes, Path and EXIF-rotated JPEGs."""
    _install_fake_diffusers(monkeypatch)
    pipe = _FakeVideoPipeline()
    gen = VideoGenerator.from_profile(
        VideoModelEnum.SVD_XT,
        device="cpu",
        hardware=_cpu_hw(),
    )
    gen._pipeline = pipe

    video = await gen.generate_from_image(
        _make_png_bytes(),
        config=VideoGenerationConfig(seed=123, fps=8),
        decode_chunk_size=2,
        motion_bucket_id=100,
    )
    assert isinstance(video, GeneratedVideo)
    assert video.seed == 123
    assert video.width == 64
    assert video.height == 48
    assert video.num_frames == 6
    assert video.fps == 8
    assert video.duration_seconds == 0.75
    assert video.mime_type == "video/mp4"
    assert video.video_format == "mp4"
    assert b"ftyp" in video.data[:16]
    assert pipe.calls[-1]["decode_chunk_size"] == 2
    assert pipe.calls[-1]["motion_bucket_id"] == 100
    assert pipe.calls[-1]["generator"].seed == 123

    img_path = tmp_path / "rotated.jpg"
    img_path.write_bytes(_make_exif_rotated_jpeg(width=32, height=16))
    await gen.generate_from_image(img_path, config=VideoGenerationConfig(fps=8))
    rotated_input = pipe.calls[-1]["image"]
    assert rotated_input.size == (16, 32)


async def test_generate_from_image_tracks_metrics_and_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metrics and OpenTelemetry span record op ``image_to_video``."""
    _install_fake_diffusers(monkeypatch)
    events: list[tuple[str, str]] = []

    class _FakeContext:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_: object) -> None:
            return None

    class _FakeMetrics:
        def track(self, model_id: str, op: str) -> _FakeContext:
            events.append((model_id, op))
            return _FakeContext()

    spans: list[tuple[str, str]] = []

    def _fake_span(op: str, model_id: str) -> _FakeContext:
        spans.append((op, model_id))
        return _FakeContext()

    monkeypatch.setattr("tempest_agents.genai.video.genai_span", _fake_span)
    gen = VideoGenerator.from_profile(
        VideoModelEnum.LTX_VIDEO_0_9_5,
        device="cpu",
        hardware=_cpu_hw(),
        metrics=_FakeMetrics(),  # type: ignore[arg-type]
    )
    gen._pipeline = _FakeVideoPipeline()

    await gen.generate_from_image(
        _make_png_bytes(),
        "slow camera dolly in",
        config=VideoGenerationConfig(fps=24),
    )
    assert events == [(VideoModelEnum.LTX_VIDEO_0_9_5.value, "image_to_video")]
    assert spans == [("image_to_video", VideoModelEnum.LTX_VIDEO_0_9_5.value)]


async def test_generate_from_image_validates_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid image source or SVD tuning values fail fast."""
    _install_fake_diffusers(monkeypatch)
    gen = VideoGenerator.from_profile(
        VideoModelEnum.SVD_XT,
        device="cpu",
        hardware=_cpu_hw(),
    )
    gen._pipeline = _FakeVideoPipeline()

    with pytest.raises(ValueError, match="decode_chunk_size"):
        await gen.generate_from_image(_make_png_bytes(), decode_chunk_size=0)
    with pytest.raises(ValueError, match="motion_bucket_id"):
        await gen.generate_from_image(_make_png_bytes(), motion_bucket_id=-1)
    with pytest.raises(TypeError, match="unsupported image source"):
        await gen.generate_from_image(12345)  # type: ignore[arg-type]


def test_unload_and_idle_unload() -> None:
    """``unload`` and ``unload_if_idle`` release the pipeline safely."""
    gen = VideoGenerator.from_profile(
        VideoModelEnum.SVD_XT,
        device="cpu",
        hardware=_cpu_hw(),
        idle_unload_seconds=0.05,
    )
    gen._pipeline = _FakeVideoPipeline()
    gen._cpu_offload_mode_active = "model"
    assert gen.is_loaded is True
    assert gen.cpu_offload_active is True

    time.sleep(0.08)
    assert gen.unload_if_idle() is True
    assert gen.is_loaded is False
    assert gen.cpu_offload_mode_active == "none"
    assert gen.unload_if_idle() is False


def test_missing_video_extra_message_and_clean_import() -> None:
    """Importing ``video`` avoids heavy extras and hints ``[video]`` on demand."""
    script = (
        "import importlib.abc, sys\n"
        "BLOCKED = ('diffusers', 'torch', 'PIL', 'av')\n"
        "class Refuse(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.', 1)[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked: {name}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Refuse())\n"
        "from tempest_agents.genai.video import (\n"
        "    VideoGenerator,\n"
        "    _require_diffusers,\n"
        "    _require_pyav,\n"
        ")\n"
        "for fn in (_require_diffusers, _require_pyav):\n"
        "    try:\n"
        "        fn()\n"
        "    except ImportError as exc:\n"
        "        assert 'tempest-agents[video]' in str(exc), str(exc)\n"
        "    else:\n"
        "        raise AssertionError('expected ImportError')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
