---
description: "Escolha o modelo local por caso de uso, backend e VRAM com base no estudo energy-bench, incluindo dicas de slots, KV cache e thinking."
---

# Escolhendo o modelo

O `recommend()` escolhe a **precisão** (bf16 → int8 → int4) que cabe no seu
hardware. Já o `recommend_model()` responde **qual modelo** usar para cada
caso de uso, backend (`ollama`/GGUF vs. `transformers`) e orçamento de VRAM,
com base nas medições do estudo `energy-bench`
(`electrical-engineering`, `language-models/energy-bench`, PRs #99–#109).

## Tabela por cenário (GPU de 16 GB, `llama-server` / GGUF)

Critério de escolha: o modelo mais barato a até ~5 pontos percentuais do
melhor medido (RTX 4070 Ti SUPER 16 GB no WSL2, onde o desktop do Windows
ocupa 3–5 GB):

| Cenário (`TaskEnum`) | Escolha equilibrada | Acurácia · energia/item | Se precisar de mais acurácia |
| --- | --- | --- | --- |
| `EXTRACT` (JSON / extração) | `Qwen2.5-1.5B` `Q4_K_M` | 0,967 · 29 J | `Qwen3-8B` + rascunho: 1,000 · 31 J |
| `KNOWLEDGE` | **`Qwen3-30B-A3B-Instruct-2507` `IQ3_XXS`** | 0,800 · 14 J | `gpt-oss-20b` `low`, 4 slots: 0,827 · 65 J |
| `MATH` | **`Qwen3-30B-A3B-Instruct-2507` `IQ3_XXS`, 4 slots** | 0,938 · 73 J | `Qwen3-30B-A3B-Thinking-2507` `IQ3_XXS` (budget 1024): 0,975 · 462 J |
| `CODE` | **`Qwen3-30B-A3B-Instruct-2507` `IQ3_XXS`, 4 slots** | 0,925 · 115 J | `gpt-oss-20b` `medium`: 0,963 · 877 J |
| `LONG_DOC_RAG` | RAG (BM25 ou `EmbeddingGemma-300M`) + `Qwen2.5` 1.5B–7B | 1,000 · 5–20 J | |
| `LONG_DOC_NEEDLE` (16k sem RAG) | `gpt-oss-20b` `low` (ctx 6k) | 1,000 · 500 J | |
| `LONG_DOC_OPEN_4K` (sem RAG) | `Qwen3-30B-A3B-Instruct-2507` `IQ3_XXS` | 1,000 · 186 J | |
| `LONG_DOC_OPEN_16K` (sem RAG) | `Gemma 3 12B` `Q4_K_M` | 0,800 · 999 J | |
| Sem GPU (CPU) | RAG + `Qwen2.5-3B` (4 threads) | 1,000 · ~10 core-s | |

## Como usar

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

## Principais alavancas de serviço

1. **MoE em 3 bits inteiro na GPU vence Q4 dividido com a CPU.** O
   `Qwen3-30B-A3B` em `Q4_K_M` (17 GB) deixa experts na RAM e soma 100–800 J
   por item na CPU; em `IQ3_XXS` (11,4 GiB) cabe inteiro e responde 2–6× mais
   rápido.
2. **Slots em paralelo:** 4 slots cortam 40–50% da energia por item nos MoE
   sem perder acurácia.
3. **Rascunho (speculative decoding):** use só em densos 12–14B com até 2–3
   requisições simultâneas; **nunca em MoE**.
4. **Thinking só quando o erro custa caro.** Antes de ligar raciocínio, teste
   um modelo maior sem ele; em código, pensar não compensou em nenhum MoE
   medido.
5. **Sempre:** flash attention ligada e KV cache em `q8_0` (nunca K em `q4`).
6. **Margem de VRAM no WSL/Windows:** estourar VRAM não dá erro — o driver lê
   pesos da RAM via PCIe e o decode cai a 1/4. Passe
   `reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES` em `can_run()` /
   `recommend()` quando o desktop divide a GPU.

!!! note "`ollama` (GGUF) vs. `transformers`"
    Os números do estudo foram medidos no `llama-server` (GGUF). No caminho
    `transformers`, o `Qwen3-30B-A3B` em `int4` (bitsandbytes) passa de 16 GB
    e o `gpt-oss-20b` depende dos kernels MXFP4 — ali o teto prático em 16 GB
    é o `Qwen/Qwen3-14B` em `int4`. Meça 2–3 pontos antes de fixar padrões.
