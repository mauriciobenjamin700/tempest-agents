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
