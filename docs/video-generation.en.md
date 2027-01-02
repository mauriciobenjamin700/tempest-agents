---
description: "Guide to Image-to-Video generation with VideoGenerator, license/VRAM model comparison, automatic CPU offload and HTTP service notes."
---

# Video generation (Image-to-Video)

`tempest-agents` provides a typed **Image-to-Video (I2V)** checkpoint
catalog (`VideoModelEnum`, `VIDEO_MODEL_PROFILES`, `recommend_video_model`)
and a local generator backed by `diffusers` + PyAV (`VideoGenerator`),
following the same conventions as `ImageGenerator`: lazy loading,
`ModelLifecycle`, automatic CUDA CPU offload, `idle_unload_seconds`, metrics
and tracing.

## Install

Install the optional `[video]` extra:

```bash
uv add "tempest-agents[video]"
```

!!! tip "CUDA 12 `torch` compatibility"
    The `[video]` extra declares `av>=11.0.0`, `diffusers>=0.39.0`,
    `pillow>=13.0.0`, `sentencepiece>=0.2.0` and `tempest-common[image]>=0.3.0`,
    with **no** upper bounds and no forced `torch` build. MP4 encoding uses
    **PyAV** (`libx264` + `yuv420p`) directly in memory (`io.BytesIO`),
    without `imageio-ffmpeg` or an `ffmpeg` subprocess — safe alongside
    `faster-whisper` (`ctranslate2` / CUDA 12).

## I2V model comparison

Sizes below were measured from public Hugging Face Hub blobs and `safetensors`
headers on `2027-01-02`. When a repository ships `float32` shards loaded as
`bfloat16` at runtime (such as `Wan2.1`, `Wan2.2` and T5 encoders), the table
lists the **runtime (`bf16`)** footprint alongside the raw download size.

### License and size

| Member (`VideoModelEnum`) | License | Kind | Gated | Runtime (largest) | Download |
| --- | --- | --- | --- | --- | --- |
| `SVD_XT` | `stabilityai-svd-community` | Conditional (< US$1M/yr) | No | 4.20 GiB (`2.84`) | 4.20 GiB (`fp16`) |
| `SVD_XT_1_1` | `stabilityai-svd-1-1-community` | Conditional (< US$1M/yr) | Yes | 4.20 GiB (`2.84`) | 4.20 GiB (`fp16`) |
| `LTX_VIDEO` | `ltxv-open-weights-0.x` | Conditional (< US$10M/yr) | No | ~14.01 GiB (`8.87`) | 26.47 GiB* |
| `LTX_VIDEO_0_9_5` | `OpenRAIL-M` | Conditional | No | ~14.77 GiB (`8.87`) | 23.65 GiB |
| `SKYREELS_V2_I2V_1_3B` | `skywork-community` | Conditional | No | ~15.15 GiB (`10.58`) | 29.82 GiB |
| `COGVIDEOX_5B_I2V` | `cogvideox-license` | Conditional (register)** | No | 20.15 GiB (`10.48`) | 20.15 GiB |
| `COGVIDEOX_1_5_5B_I2V` | `cogvideox-license` | Conditional (register)** | No | ~20.05 GiB (`10.38`) | 28.92 GiB |
| `WAN_2_1_I2V_14B_480P` | `Apache-2.0` | Permissive | No | ~42.77 GiB (`30.54`) | 83.89 GiB |
| `WAN_2_1_I2V_14B_720P` | `Apache-2.0` | Permissive | No | ~42.77 GiB (`30.54`) | 83.89 GiB |
| `WAN_2_2_I2V_A14B` | `Apache-2.0` | Permissive | No | ~64.29 GiB (`26.62`) | 117.52 GiB |

- \* `Lightricks/LTX-Video` also keeps 209.9 GiB of single-file checkpoints
  at the repository root that `diffusers` ignores; only the diffusers
  subfolders (`text_encoder`, `transformer`, `vae`) are downloaded.
- \*\* The `CogVideoX` license is free for academic research and requires
  registering for a basic commercial license at `open.bigmodel.cn/mla/form`.

### VRAM, offload and native parameters

| Member (`VideoModelEnum`) | Rec. VRAM | Offload 16 / 8 / 6 GB | Native (`W×H · f · fps`) | `neg_prompt` | T2V |
| --- | --- | --- | --- | --- | --- |
| `SVD_XT` | 6.0 GiB | `none` / `none` / `model` | `1024×576 · 25 · 7` | No | No |
| `SVD_XT_1_1` | 6.0 GiB | `none` / `none` / `model` | `1024×576 · 25 · 6` | No | No |
| `LTX_VIDEO` | 19.0 GiB | `model` / `seq` / `seq` | `704×480 · 161 · 24` | Yes | Yes |
| `LTX_VIDEO_0_9_5` | 20.0 GiB | `model` / `seq` / `seq` | `704×480 · 161 · 24` | Yes | Yes |
| `SKYREELS_V2_I2V_1_3B` | 21.0 GiB | `model` / `seq` / `seq` | `960×544 · 97 · 24` | Yes | No |
| `COGVIDEOX_5B_I2V` | 28.0 GiB | `model` / `seq` / `seq` | `720×480 · 49 · 8` | Yes | No |
| `COGVIDEOX_1_5_5B_I2V` | 28.0 GiB | `model` / `seq` / `seq` | `1360×768 · 81 · 8` | Yes | No |
| `WAN_2_1_I2V_14B_480P` | 58.0 GiB | `seq` / `seq` / `seq` | `832×480 · 81 · 16` | Yes | No |
| `WAN_2_1_I2V_14B_720P` | 58.0 GiB | `seq` / `seq` / `seq` | `1280×720 · 81 · 16` | Yes | No |
| `WAN_2_2_I2V_A14B` | 87.0 GiB | `seq` / `seq` / `seq` | `832×480 · 81 · 16` | Yes | No |

!!! note "Offload with `VIDEO_VRAM_OVERHEAD_MULTIPLIER = 1.35`"
    Video reserves more headroom than image (`1.25×`) because temporal
    activations and 3D VAE decoding spike higher. The column above assumes
    `reserve_vram_bytes=1 * 1024**3` (1 GiB margin) subtracted from free GPU
    VRAM (`none` = full GPU placement, `model` =
    `enable_model_cpu_offload()`, `seq` = `enable_sequential_cpu_offload()`).
    With `DEFAULT_DESKTOP_VRAM_MARGIN_BYTES` (4 GiB), models whose largest
    component is ~10 GiB switch to `sequential` on 16 GiB when free VRAM
    already accounts for the desktop.

!!! warning "Image-only checkpoints"
    `SVD_XT` and `SVD_XT_1_1` (`StableVideoDiffusionPipeline`) take **no text
    prompt** (`supports_prompt=False`). `VideoGenerator` drops `prompt`,
    `negative_prompt` and `guidance_scale` automatically for them and exposes
    `decode_chunk_size` and `motion_bucket_id`.

## Choosing a model by usage

Under `VideoUsageEnum.COMMERCIAL`, only **permissive** (`Apache-2.0`)
licenses are eligible by default. Pass `allow_conditional_license=True` to
opt into conditional community terms:

```python
from tempest_agents.genai import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    GPUInfo,
    HardwareInfo,
    VideoUsageEnum,
    recommend_video_model,
)

hw = HardwareInfo(
    cpu_cores=16,
    ram_total_bytes=64 * 1024**3,
    ram_available_bytes=48 * 1024**3,
    has_cuda=True,
    gpus=[
        GPUInfo(
            index=0,
            name="RTX 4070 Ti SUPER",
            vram_total_bytes=16 * 1024**3,
            vram_free_bytes=16 * 1024**3,
        )
    ],
)

study = recommend_video_model(
    VideoUsageEnum.STUDY,
    hardware=hw,
    reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
)
print(study.model_id, study.cpu_offload_mode)
# stabilityai/stable-video-diffusion-img2vid-xt none

commercial = recommend_video_model(
    VideoUsageEnum.COMMERCIAL,
    hardware=hw,
    allow_conditional_license=True,
    reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
)
print(commercial.model_id, commercial.config.fps)
# stabilityai/stable-video-diffusion-img2vid-xt 7

permissive = recommend_video_model(
    VideoUsageEnum.COMMERCIAL,
    hardware=hw,
    reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
)
print(permissive.model_id, permissive.cpu_offload_mode)
# Wan-AI/Wan2.1-I2V-14B-480P-Diffusers sequential
```

## Generating an MP4 video

```python
# docs-example: skip (downloads weights from Hugging Face)
import asyncio
from pathlib import Path

from tempest_agents.genai import (
    VideoGenerationConfig,
    VideoGenerator,
    VideoUsageEnum,
    recommend_video_model,
)


async def main() -> None:
    rec = recommend_video_model(VideoUsageEnum.STUDY, prefer_quality=True)
    gen = VideoGenerator.from_profile(
        rec.model_id,
        cpu_offload="auto",
        reserve_vram_bytes=2 * 1024**3,
        idle_unload_seconds=300.0,
    )
    try:
        video = await gen.generate_from_image(
            "input.png",
            prompt="slow camera dolly in, gentle wind moving the trees",
            config=VideoGenerationConfig(num_frames=49, steps=30, seed=42),
        )
        Path("output.mp4").write_bytes(video.data)
        print(video.width, video.height, video.num_frames, video.duration_seconds)
    finally:
        gen.unload()


asyncio.run(main())
```

To force a CUDA offload strategy or tune `SVD_XT` decode chunking:

```python
# docs-example: skip (downloads weights from Hugging Face)
import asyncio

from tempest_agents.genai import VideoGenerator, VideoModelEnum


async def main() -> None:
    gen = VideoGenerator.from_profile(
        VideoModelEnum.SVD_XT,
        cpu_offload="model",
        reserve_vram_bytes=1 * 1024**3,
    )
    video = await gen.generate_from_image(
        "input.png",
        decode_chunk_size=2,
        motion_bucket_id=127,
    )
    print(video.num_frames, video.fps)
    gen.unload()


asyncio.run(main())
```

## Measured benchmark under an 8 GB cap (`7.2 GiB` allocator limit)

Measured on an RTX 4070 Ti SUPER (`torch.cuda.set_per_process_memory_fraction`
capped at `7.2 GiB` so the full process stays `<= 8 GiB`), using a
`1024×1024` `FLUX_2_KLEIN_4B` render as input:

| Model & config | Offload | Load | Render + MP4 | Peak alloc | Result |
| --- | --- | ---: | ---: | ---: | --- |
| `LTX_VIDEO_0_9_5` · `704×480 · 49f · 30 steps` | `sequential` | `4.22 s` | `42.22 s` | `1 194 MiB` | OK (`756 KB`) |
| `LTX_VIDEO_0_9_5` · `704×480 · 97f · 50 steps` | `sequential` | `4.18 s` | `127.14 s` | `2 326 MiB` | OK (`1.19 MB`) |
| `LTX_VIDEO_0_9_5` · `704×480 · 161f · 50 steps` | `sequential` | `4.42 s` | `217.02 s` | `3 835 MiB` | OK (`2.09 MB`) |
| `SVD_XT` · `1024×576 · 25f` *(default)* | `none`/`model`/`seq` | — | — | `5 735–6 660 MiB` | OOM (UNet activations) |
| `SVD_XT` · `768×432 · 25f` (`chunk=2`) | `model` | — | — | `7 251 MiB` | OOM |
| `SVD_XT` · `576×320 · 25f` (`chunk=4`) | `model` | `3.40 s` | `26.43 s` | `5 585 MiB` | OK (`371 KB`) |
| `SVD_XT` · `768×432 · 14f` (`chunk=2`) | `none` | `4.23 s` | `25.25 s` | `6 823 MiB` | OK (`289 KB`) |
| `SVD_XT` · `1024×576 · 14f` (`chunk=2`) | `sequential` | `4.93 s` | `197.19 s` | `4 478 MiB` | OK (`373 KB`) |

!!! tip "Practical takeaway for 8 GB (and 6 GB) GPUs"
    For video, **activations outweigh weights**: `LTX_VIDEO_0_9_5` with
    `sequential` offload renders even the **full native 161 frames
    (`6.7 s @ 24 fps`) in just `3.75 GiB` allocated**, whereas `SVD_XT` must
    lower resolution or `num_frames` to fit under 8 GB.

## Operational notes for HTTP services (e.g., `tempest-ai`)

1. **Prefer async jobs over short synchronous routes.** On consumer GPUs, a
   single I2V clip typically takes **tens of seconds to several minutes**
   (especially under `model` or `sequential` offload). In HTTP APIs, enqueue
   background jobs (`202 Accepted` + polling/SSE) or raise server/proxy
   timeouts substantially.
2. **`max_concurrent=1` and `idle_unload_seconds`.** Like image diffusion, a
   video pipeline saturates the GPU on one call. Keep `max_concurrent=1`
   (default) and call `unload_if_idle()` periodically to release VRAM when
   idle.
3. **Temporal VAE decoding peaks.** `VideoGenerator` enables
   `vae.enable_slicing()` and `vae.enable_tiling()` automatically whenever
   the loaded pipeline exposes them. For `SVD_XT` on 6–8 GB GPUs, lower
   `decode_chunk_size` (e.g. `2` or `4`).
4. **PCIe paging on WSL/Windows.** Exceeding VRAM on Windows/WSL2 often spills
   silently over PCIe instead of raising an immediate OOM. Lower
   `reserve_vram_bytes` if `vram_free_bytes` already reflects desktop usage.
5. **Reproducibility and EXIF.** Inputs pass through `load_upright_rgb` to
   honor phone EXIF orientation, and `GeneratedVideo` returns the exact
   `seed` used.

## Recap

- Call `recommend_video_model(usage)` to pick a checkpoint matching your
  license rules and VRAM budget.
- Use `VideoGenerator.from_profile(...)` + `generate_from_image(...)` for
  lazy loading, per-family argument adaptation and in-memory PyAV MP4
  encoding.
- In production services, keep `max_concurrent=1`, configure
  `idle_unload_seconds` and prefer queued async jobs.
