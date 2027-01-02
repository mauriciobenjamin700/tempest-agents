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

## Geração de imagem (`ImageModelEnum` e `recommend_image_model`)

Para geração local com `diffusers` (extra `[image]`), o `ImageModelEnum` e o
mapa imutável `IMAGE_MODEL_PROFILES` separam os checkpoints por **uso
pretendido** (`ImageUsageEnum`: `STUDY`, `RESEARCH`, `COMMERCIAL`), **tipo de
licença** (`PERMISSIVE`, `CONDITIONAL_COMMERCIAL`, `NON_COMMERCIAL`), se o
repositório é *gated* e o tamanho real dos pesos (blobs do Hugging Face
medidos em 2026-12-31).

| Membro | Licença | Gated | Pesos | Uso recomendado |
| --- | --- | --- | --- | --- |
| `SD_TURBO` | `sai-nc-community` | Não | 2,4 GiB (`fp16`) | Estudos / pesquisa (1 step, 512²) |
| `SDXL_TURBO` | `sai-nc-community` | Não | 6,5 GiB (`fp16`) | Estudos / pesquisa (4 steps, 512²) |
| `SD_1_5` | `CreativeML-OpenRAIL-M` | Não | 2,6 GiB (`fp16`) | Estudos / comercial condicional |
| `SDXL_BASE_1_0` | `CreativeML-OpenRAIL++-M` | Não | 6,5 GiB (`fp16`) | Estudos / pesquisa / comercial condicional |
| `SANA_1600M_1024PX` | `Apache-2.0` (encoder Gemma) | Não | 9,0 GiB (`fp16`) | Estudos / pesquisa / comercial |
| `FLUX_2_KLEIN_4B` | `Apache-2.0` | Não | 14,9 GiB (`bf16`) | Estudos / pesquisa / comercial |
| `Z_IMAGE_TURBO` | `Apache-2.0` | Não | 30,6 GiB (`bf16`) | Pesquisa / comercial |
| `FLUX_1_SCHNELL` | `Apache-2.0` | Sim | ~24 GiB (`bf16`) | Pesquisa / comercial |
| `HIDREAM_I1_FAST` | `MIT` (encoder Llama 3.1) | Não* | ~32 GiB (`bf16`) | Pesquisa / comercial |
| `SD_3_5_MEDIUM` | `stabilityai-ai-community` | Sim | ~14 GiB (`bf16`) | Pesquisa / comercial condicional (< US$ 1M/ano) |
| `SD_3_5_LARGE` | `stabilityai-ai-community` | Sim | ~24 GiB (`bf16`) | Pesquisa / comercial condicional (< US$ 1M/ano) |
| `FLUX_1_DEV` | `flux-1-dev-non-commercial-license` | Sim | ~24 GiB (`bf16`) | Somente pesquisa |
| `FLUX_2_KLEIN_9B` | `flux-non-commercial-license` | Sim | 32,3 GiB (`bf16`) | Somente pesquisa |
| `QWEN_IMAGE_2_1` | `qwen-research` | Não | 30,8 GiB (`bf16`) | Somente pesquisa |

!!! warning "Licenças condicionais e encoders de terceiros"
    Em `ImageUsageEnum.COMMERCIAL`, o `recommend_image_model()` escolhe
    **apenas** licenças permissivas (`Apache-2.0` / `MIT`). Para liberar
    modelos `OpenRAIL` ou `Stability AI Community` (teto de US$ 1M/ano), passe
    `allow_conditional_license=True`. Modelos marcados com encoder externo
    (`SANA_1600M_1024PX` usa Gemma; `HIDREAM_I1_FAST` usa Llama 3.1, que pode
    exigir token HF) também exigem conferência dos termos do encoder.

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

Para já carregar o pipeline com `dtype`, `variant`, `default_config` (`steps`,
`guidance_scale`, `width`, `height`) e CPU offload automático quando a GPU não
comporta os pesos inteiros:

```python
# docs-example: skip (downloads weights from Hugging Face)
from tempest_agents.genai import ImageGenerator, ImageModelEnum

gen = ImageGenerator.from_profile(ImageModelEnum.SD_TURBO)
images = await gen.generate("a red lighthouse at dawn")
gen.unload()
```

No `ImageGenerator(..., cpu_offload="auto")` (padrão), modelos do catálogo que
ultrapassam a VRAM livre (descontando `reserve_vram_bytes`) ativam
`enable_model_cpu_offload()` automaticamente quando o maior submódulo cabe na
GPU, e `enable_sequential_cpu_offload()` quando até um único submódulo passa
da VRAM livre (ex.: `Z_IMAGE_TURBO` 22,9 GiB, `FLUX_2_KLEIN_9B` 16,9 GiB e
`QWEN_IMAGE_2_1` 16,3 GiB em GPUs de 16 GiB). Também é possível forçar
`cpu_offload="model"`, `"sequential"` ou `"none"`. Modelos fora do catálogo
mantêm `pipeline.to(device)`.

!!! note "Medição de `sd-turbo` e margem de desktop"
    Na RTX 4070 Ti SUPER (16 GiB total / 11,96 GiB livres já com o desktop),
    descontar `DEFAULT_DESKTOP_VRAM_MARGIN_BYTES` (4 GiB) faz dupla reserva e
    enxerga só 7,96 GiB. Se a VRAM livre já reflete o desktop, passe uma margem
    menor (ex.: `reserve_vram_bytes=1 * 1024**3`). Em `sd-turbo` (512×512,
    1 step, `fp16`), medimos 3 097 MiB / 0,15 s em `none`, 1 749 MiB / 1,09 s
    em `model` e 620 MiB / 1,16 s em `sequential`.

### Comparativo medido (RTX 4070 Ti SUPER, 11,96 GiB livres)

Os 6 modelos **não gated** leves/médios foram testados localmente com o mesmo
tema (ilustração anime detalhada de personagem carregando aura dourada em
campo rochoso ao pôr do sol), cada um com seus parâmetros nativos (`steps`,
`guidance_scale`, `negative_prompt` só para modelos com CFG e `cpu_offload`).
O tempo inclui carga do pipeline + geração:

| Modelo | Licença | Config | Offload | Tempo | Pico VRAM | Avaliação |
| --- | --- | --- | --- | ---: | ---: | --- |
| `FLUX_2_KLEIN_4B` | `Apache-2.0` | `1024²` · 4 · `1.0` | `model` | 28,89 s | 7 996 MiB | Melhor fidelidade ao prompt, anatomia e line art limpo. |
| `SDXL_BASE_1_0` | `OpenRAIL++-M` | `1024²` · 30 · `7.5` | `none` | 10,03 s | 10 737 MiB | 2º lugar; corpo inteiro, mãos e rosto limpos, cenário rochoso. |
| `SANA_1600M_1024PX` | `Apache-2.0` (Gemma) | `1024²` · 20 · `4.5` | `none` | 5,76 s | 10 403 MiB | Melhor velocidade/`1024²`; seguiu todo o cenário, rosto menos nítido. |
| `SDXL_TURBO` | `sai-nc-community` | `512²` · 4 · `0.0` | `none` | 2,48 s | 7 856 MiB | Mais rápido; rosto levemente torto e fundo fora do prompt. |
| `SD_TURBO` | `sai-nc-community` | `512²` · 4 · `0.0` | `none` | 4,70 s | 3 097 MiB | Levíssimo e reconhecível, porém estilizado e com artefatos. |
| `SD_1_5` | `OpenRAIL-M` | `512²` · 30 · `7.5` | `none` | 6,85 s | 2 675 MiB | Mais fraco sem LoRA (olhos/rosto e fundo abstrato). |

!!! tip "Dois achados práticos da bateria"
    - **`SDXL_BASE_1_0` em `1024×1024`** chegou a **10 737 MiB** de VRAM
      alocada (acima dos `8,1 GiB` da estimativa simples `6,5 × 1,25`), devido
      ao decode do VAE em `1024²`.
    - **`FLUX_2_KLEIN_4B`** precisa do arquivo `tokenizer/chat_template.jinja`
      no cache local; sem ele o carregamento offline falha com
      `tokenizer.chat_template is not set`.
    - **Sob teto de 8 GB (`7,2 GiB` no alocador):** `FLUX_2_KLEIN_4B`
      (`sequential`) gerou `1024×1024` em `18,84 s` com apenas **`2 455 MiB`**
      alocados; `SD_TURBO` (`none`, `3 097 MiB`, `5,75 s`), `SDXL_TURBO`
      (`model`, `5 083 MiB`, `21,21 s`), `SANA_1600M_1024PX` (`model`,
      `5 088 MiB`, `23,41 s`) e `SDXL_BASE_1_0` (`model`, `5 334 MiB`,
      `29,09 s`) também passaram sem estourar 8 GB.

## Tiering VRAM / RAM / NVMe em MoEs híbridos (`Qwen4-35B-A3B`)

Relatos com motores específicos para Blackwell (como `Basalt 0.7.2` + `NVFP4`)
mostram arquiteturas híbridas rodando em GPU de 16 GB com tiering em três
níveis: especialistas quentes na VRAM, frios na RAM e tabela estática de
n-gramas no NVMe.

O que foi **conferido** no `config.json` local de `Qwen/Qwen4-35B-A3B`:

- **40 camadas:** 30 de atenção linear (`linear_attention`, Gated DeltaNet) +
  10 de atenção esparsa (`full_attention` com `indexer_budget: 2048` e
  `indexer_compress_ratio: 4`, QSA).
- **MoE:** 256 especialistas roteados, Top-8 (`num_experts_per_tok: 8`) +
  1 especialista compartilhado (`shared_expert_intermediate_size: 512`),
  totalizando ~32,2B parâmetros de especialistas roteados (~18 GiB em
  `NVFP4` a ~0,56 B/param).
- **PLE / Engram na camada 2** (`ple_layer_ids: [2]`, `ngram_size: 3`,
  `ngram_vocab_size_base: 10000000`): tabela de lookup estática — leitura sob
  demanda em NVMe custa pouco porque não há *matmul*.
- **MTP embutido** (`mtp_num_hidden_layers: 1`): viabiliza decodificação
  especulativa com o próprio modelo.

!!! warning "Ressalvas ao ler benchmarks de terceiros"
    - **Não isolam variáveis:** comparações `Basalt NVFP4` vs. `llama.cpp`
      (`UD-IQ4_NL`) costumam misturar formato de quantização, cache adaptativo
      de especialistas e decodificação especulativa no mesmo número.
    - **Acurácia sem baseline BF16:** baterias caseiras (ex.: 59/60 em tarefas
      cotidianas) indicam que o setup funciona, não que o `NVFP4` preservou a
      qualidade de `BF16` em casos de borda ou contexto cheio.
    - **Orçamento de memória inconsistente:** em hosts com 128 GB de RAM, uma
      redução de reserva de sistema de 6 para 4 GiB não explica eliminar
      4,5 GiB de *spill* no SSD (provavelmente trata-se de limite de VRAM,
      cgroup/VM ou erro de relato).
    - **Blackwell vs. Ada:** uma `RTX 5060 Ti` (448 GB/s GDDR7) tem Tensor
      Cores `FP4` nativos (`NVFP4`); uma `RTX 4070 Ti SUPER` (672 GB/s) tem
      50% mais banda de VRAM, mas **não** tem `FP4` nativo — o tiering
      VRAM/RAM/NVMe se aplica, mas sem o mesmo salto de *prefill* em `FP4`.
