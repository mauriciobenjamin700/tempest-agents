---
description: "Pick the right local model by use case, backend and VRAM based on the energy-bench study, with serving hints for slots, KV cache and thinking."
---

# Choosing a model

`recommend()` picks the weight **precision** (bf16 → int8 → int4) that fits
your hardware. `recommend_model()` answers **which model** to pick for each
use case, backend (`ollama`/GGUF vs. `transformers`) and VRAM budget, based
on the `energy-bench` study (`electrical-engineering`,
`language-models/energy-bench`, PRs #99–#109).

## Scenario table (16 GB GPU, `llama-server` / GGUF)

Selection rule: cheapest model within ~5 percentage points of the best
measured accuracy (RTX 4070 Ti SUPER 16 GB on WSL2, where the Windows desktop
uses 3–5 GB):

| Scenario (`TaskEnum`) | Balanced pick | Accuracy · energy/item | Higher accuracy option |
| --- | --- | --- | --- |
| `EXTRACT` (JSON / extraction) | `Qwen2.5-1.5B` `Q4_K_M` | 0.967 · 29 J | `Qwen3-8B` + draft: 1.000 · 31 J |
| `KNOWLEDGE` | **`Qwen3-30B-A3B-Instruct-2507` `IQ3_XXS`** | 0.800 · 14 J | `gpt-oss-20b` `low`, 4 slots: 0.827 · 65 J |
| `MATH` | **`Qwen3-30B-A3B-Instruct-2507` `IQ3_XXS`, 4 slots** | 0.938 · 73 J | `Qwen3-30B-A3B-Thinking-2507` `IQ3_XXS` (budget 1024): 0.975 · 462 J |
| `CODE` | **`Qwen3-30B-A3B-Instruct-2507` `IQ3_XXS`, 4 slots** | 0.925 · 115 J | `gpt-oss-20b` `medium`: 0.963 · 877 J |
| `LONG_DOC_RAG` | RAG (BM25 or `EmbeddingGemma-300M`) + `Qwen2.5` 1.5B–7B | 1.000 · 5–20 J | |
| `LONG_DOC_NEEDLE` (16k, no RAG) | `gpt-oss-20b` `low` (6k ctx) | 1.000 · 500 J | |
| `LONG_DOC_OPEN_4K` (no RAG) | `Qwen3-30B-A3B-Instruct-2507` `IQ3_XXS` | 1.000 · 186 J | |
| `LONG_DOC_OPEN_16K` (no RAG) | `Gemma 3 12B` `Q4_K_M` | 0.800 · 999 J | |
| No GPU (CPU) | RAG + `Qwen2.5-3B` (4 threads) | 1.000 · ~10 core-s | |

## Usage

```python
from tempest_agents.genai import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    GPUInfo,
    HardwareInfo,
    TaskEnum,
    recommend_model,
)

hw = HardwareInfo(
    cpu_cores=16,
    ram_total_bytes=32 * 1024**3,
    ram_available_bytes=20 * 1024**3,
    has_cuda=True,
    gpus=[
        GPUInfo(
            index=0,
            name="RTX 4070 Ti SUPER",
            vram_total_bytes=16 * 1024**3,
            vram_free_bytes=12 * 1024**3,
        )
    ],
)

rec = recommend_model(
    TaskEnum.CODE,
    hardware=hw,
    backend="ollama",
    reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
)
print(rec.model_id)  # Qwen/Qwen3-30B-A3B-Instruct-2507
print(rec.hints.quantization, rec.hints.slots)  # IQ3_XXS 4

tf_rec = recommend_model(TaskEnum.CODE, hardware=hw, backend="transformers")
print(tf_rec.model_id)  # Qwen/Qwen3-14B
```

## Key serving levers

1. **Full 3-bit MoE on GPU beats Q4 split with CPU.** `Qwen3-30B-A3B` in
   `Q4_K_M` (17 GB) spills experts to RAM and adds 100–800 J/item on the CPU;
   `IQ3_XXS` (11.4 GiB) stays in VRAM and decodes 2–6× faster.
2. **Parallel slots:** 4 slots cut MoE energy per item by 40–50% with no
   accuracy loss.
3. **Speculative decoding:** dense 12–14B models only (up to 2–3 concurrent
   requests); **never on MoE**.
4. **Thinking only when errors are expensive.** Try a larger non-thinking
   model first; on code, thinking did not pay off on any measured MoE.
5. **Always:** enable flash attention and keep KV cache at `q8_0` (never `q4`
   for keys).
6. **VRAM margin on WSL/Windows:** exceeding VRAM does not error — the driver
   reads weights over PCIe and decode drops to 1/4. Pass
   `reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES` to `can_run()` /
   `recommend()` whenever a desktop shares the GPU.

!!! note "`ollama` (GGUF) vs. `transformers`"
    Measurements come from `llama-server` (GGUF). On `transformers`,
    `Qwen3-30B-A3B` in bitsandbytes `int4` exceeds 16 GB and `gpt-oss-20b`
    depends on MXFP4 kernels, so `Qwen/Qwen3-14B` in `int4` is the practical
    16 GB ceiling. Measure 2–3 points locally before fixing defaults.

## Image generation (`ImageModelEnum` and `recommend_image_model`)

For local rendering with `diffusers` (extra `[image]`), `ImageModelEnum` and
the immutable `IMAGE_MODEL_PROFILES` mapping classify checkpoints by
**intended use** (`ImageUsageEnum`: `STUDY`, `RESEARCH`, `COMMERCIAL`),
**license tier** (`PERMISSIVE`, `CONDITIONAL_COMMERCIAL`, `NON_COMMERCIAL`),
whether the Hub repository is gated, and runtime weight footprint (measured
from Hugging Face blobs on 2026-12-31).

| Member | License | Gated | Weights | Recommended use |
| --- | --- | --- | --- | --- |
| `SD_TURBO` | `sai-nc-community` | No | 2.4 GiB (`fp16`) | Study / research (1 step, 512²) |
| `SDXL_TURBO` | `sai-nc-community` | No | 6.5 GiB (`fp16`) | Study / research (4 steps, 512²) |
| `SD_1_5` | `CreativeML-OpenRAIL-M` | No | 2.6 GiB (`fp16`) | Study / conditional commercial |
| `SDXL_BASE_1_0` | `CreativeML-OpenRAIL++-M` | No | 6.5 GiB (`fp16`) | Study / research / conditional commercial |
| `SANA_1600M_1024PX` | `Apache-2.0` (Gemma encoder) | No | 9.0 GiB (`fp16`) | Study / research / commercial |
| `FLUX_2_KLEIN_4B` | `Apache-2.0` | No | 14.9 GiB (`bf16`) | Study / research / commercial |
| `Z_IMAGE_TURBO` | `Apache-2.0` | No | 30.6 GiB (`bf16`) | Research / commercial |
| `FLUX_1_SCHNELL` | `Apache-2.0` | Yes | ~24 GiB (`bf16`) | Research / commercial |
| `HIDREAM_I1_FAST` | `MIT` (Llama 3.1 encoder) | No* | ~32 GiB (`bf16`) | Research / commercial |
| `SD_3_5_MEDIUM` | `stabilityai-ai-community` | Yes | ~14 GiB (`bf16`) | Research / conditional commercial (< US$1M/yr) |
| `SD_3_5_LARGE` | `stabilityai-ai-community` | Yes | ~24 GiB (`bf16`) | Research / conditional commercial (< US$1M/yr) |
| `FLUX_1_DEV` | `flux-1-dev-non-commercial-license` | Yes | ~24 GiB (`bf16`) | Research only |
| `FLUX_2_KLEIN_9B` | `flux-non-commercial-license` | Yes | 32.3 GiB (`bf16`) | Research only |
| `QWEN_IMAGE_2_1` | `qwen-research` | No | 30.8 GiB (`bf16`) | Research only |

!!! warning "Conditional licenses and third-party encoders"
    For `ImageUsageEnum.COMMERCIAL`, `recommend_image_model()` selects
    **only** permissive licenses (`Apache-2.0` / `MIT`). Pass
    `allow_conditional_license=True` to opt into `OpenRAIL` or
    `Stability AI Community` checkpoints (US$1M annual revenue cap). Models
    that bundle external text encoders (`SANA_1600M_1024PX` uses Gemma;
    `HIDREAM_I1_FAST` uses Llama 3.1, which may require an HF token) carry
    their encoder's terms as well.

```python
from tempest_agents.genai import (
    GPUInfo,
    HardwareInfo,
    ImageUsageEnum,
    recommend_image_model,
)

hw = HardwareInfo(
    cpu_cores=16,
    ram_total_bytes=32 * 1024**3,
    ram_available_bytes=20 * 1024**3,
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

study = recommend_image_model(ImageUsageEnum.STUDY, hardware=hw)
print(study.model_id, study.config.steps)  # Efficient-Large-Model/Sana_1600M_1024px_diffusers 20

commercial = recommend_image_model(
    ImageUsageEnum.COMMERCIAL,
    hardware=hw,
    prefer_quality=True,
)
print(commercial.model_id, commercial.use_cpu_offload)  # Tongyi-MAI/Z-Image-Turbo True
```

To build a generator directly from a profile — carrying `dtype`, `variant`,
`default_config` (`steps`, `guidance_scale`, `width`, `height`) and
automatic CPU offload when VRAM is tight:

```python
# docs-example: skip (downloads weights from Hugging Face)
from tempest_agents.genai import ImageGenerator, ImageModelEnum

gen = ImageGenerator.from_profile(ImageModelEnum.SD_TURBO)
images = await gen.generate("a red lighthouse at dawn")
gen.unload()
```

With the default `cpu_offload="auto"`, catalogued models that exceed free
VRAM (after subtracting `reserve_vram_bytes`) automatically call
`enable_model_cpu_offload()` when the largest submodule still fits, and
`enable_sequential_cpu_offload()` when even a single submodule exceeds free
VRAM (for example `Z_IMAGE_TURBO` at 22.9 GiB, `FLUX_2_KLEIN_9B` at 16.9 GiB
and `QWEN_IMAGE_2_1` at 16.3 GiB on a 16 GiB GPU). You can also force
`cpu_offload="model"`, `"sequential"` or `"none"`. Uncatalogued model ids
keep `pipeline.to(device)`.

!!! note "`sd-turbo` measurement and desktop margin"
    On an RTX 4070 Ti SUPER (16 GiB total / 11.96 GiB free with the desktop
    already running), subtracting `DEFAULT_DESKTOP_VRAM_MARGIN_BYTES` (4 GiB)
    double-reserves and sees only 7.96 GiB. When free VRAM already reflects
    the desktop, pass a smaller margin (e.g. `reserve_vram_bytes=1 * 1024**3`).
    On `sd-turbo` (512×512, 1 step, `fp16`), we measured 3,097 MiB / 0.15 s
    with `none`, 1,749 MiB / 1.09 s with `model` and 620 MiB / 1.16 s with
    `sequential`.

### Measured comparison (RTX 4070 Ti SUPER, 11.96 GiB free)

All 6 small/medium **non-gated** models were tested locally with the same
subject (detailed anime illustration of a character powering up a golden aura
on a rocky battlefield at sunset), using each model's native settings
(`steps`, `guidance_scale`, `negative_prompt` only where CFG applies, and
`cpu_offload`). Time includes pipeline load + generation:

| Model | License | Config | Offload | Time | Peak VRAM | Visual note |
| --- | --- | --- | --- | ---: | ---: | --- |
| `FLUX_2_KLEIN_4B` | `Apache-2.0` | `1024²` · 4 · `1.0` | `model` | 28.89 s | 7,996 MiB | Best prompt fidelity, anatomy and clean line art. |
| `SDXL_BASE_1_0` | `OpenRAIL++-M` | `1024²` · 30 · `7.5` | `none` | 10.03 s | 10,737 MiB | Runner-up; full body, clean hands/face, rocky ground. |
| `SANA_1600M_1024PX` | `Apache-2.0` (Gemma) | `1024²` · 20 · `4.5` | `none` | 5.76 s | 10,403 MiB | Fastest `1024²`; followed the full scene, softer face. |
| `SDXL_TURBO` | `sai-nc-community` | `512²` · 4 · `0.0` | `none` | 2.48 s | 7,856 MiB | Fastest overall; slightly skewed face and background. |
| `SD_TURBO` | `sai-nc-community` | `512²` · 4 · `0.0` | `none` | 4.70 s | 3,097 MiB | Very light and recognizable, but stylized with artifacts. |
| `SD_1_5` | `OpenRAIL-M` | `512²` · 30 · `7.5` | `none` | 6.85 s | 2,675 MiB | Weakest without a LoRA (distorted eyes/abstract bg). |

!!! tip "Two practical findings from the run"
    - **`SDXL_BASE_1_0` at `1024×1024`** peaked at **10,737 MiB** allocated
      VRAM (above the naive `6.5 × 1.25 = 8.1 GiB` estimate) due to `1024²`
      VAE decoding.
    - **`FLUX_2_KLEIN_4B`** requires `tokenizer/chat_template.jinja` in the
      local cache; without it offline loading fails with
      `tokenizer.chat_template is not set`.
    - **Under an 8 GB cap (`7.2 GiB` allocator limit):** `FLUX_2_KLEIN_4B`
      (`sequential`) rendered `1024×1024` in `18.84 s` with just
      **`2 455 MiB`** allocated; `SD_TURBO` (`none`, `3 097 MiB`, `5.75 s`),
      `SDXL_TURBO` (`model`, `5 083 MiB`, `21.21 s`), `SANA_1600M_1024PX`
      (`model`, `5 088 MiB`, `23.41 s`) and `SDXL_BASE_1_0` (`model`,
      `5 334 MiB`, `29.09 s`) all completed under 8 GB.

## VRAM / RAM / NVMe tiering for hybrid MoEs (`Qwen4-35B-A3B`)

Reports using Blackwell-focused engines (such as `Basalt 0.7.2` + `NVFP4`)
demonstrate hybrid architectures running on a 16 GB GPU with three-tier
placement: hot experts in VRAM, cold experts in system RAM, and static n-gram
lookup tables on NVMe.

What was **verified** in the local `Qwen/Qwen4-35B-A3B` `config.json`:

- **40 layers:** 30 linear-attention layers (`linear_attention`, Gated
  DeltaNet) + 10 sparse-attention layers (`full_attention` with
  `indexer_budget: 2048` and `indexer_compress_ratio: 4`, QSA).
- **MoE:** 256 routed experts, Top-8 (`num_experts_per_tok: 8`) + 1 shared
  expert (`shared_expert_intermediate_size: 512`), totaling ~32.2B routed
  expert parameters (~18 GiB in `NVFP4` at ~0.56 B/param).
- **PLE / Engram on layer 2** (`ple_layer_ids: [2]`, `ngram_size: 3`,
  `ngram_vocab_size_base: 10000000`): static lookup table — on-demand NVMe
  reads are cheap because there is no matrix multiplication.
- **Built-in MTP** (`mtp_num_hidden_layers: 1`): enables speculative
  decoding directly from the model.

!!! warning "Caveats when reading third-party benchmarks"
    - **Variables are not isolated:** `Basalt NVFP4` vs. `llama.cpp`
      (`UD-IQ4_NL`) comparisons often bundle quantization format, adaptive
      expert caching and speculative decoding into a single headline speedup.
    - **Accuracy without a BF16 baseline:** custom task suites (e.g. 59/60 on
      everyday tasks) show the setup works, not that `NVFP4` matches `BF16`
      on edge cases or full long-context windows.
    - **Inconsistent RAM accounting:** on a 128 GB RAM host, lowering a system
      RAM reserve from 6 to 4 GiB does not explain eliminating 4.5 GiB of SSD
      spill (likely VRAM, a cgroup/VM cap, or a reporting typo).
    - **Blackwell vs. Ada:** an `RTX 5060 Ti` (448 GB/s GDDR7) has native
      `FP4` Tensor Cores (`NVFP4`); an `RTX 4070 Ti SUPER` (672 GB/s) has 50%
      higher VRAM bandwidth but **no** native `FP4` — the VRAM/RAM/NVMe
      tiering pattern still applies, without the same `FP4` prefill jump.
