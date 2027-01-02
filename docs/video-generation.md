---
description: "Guia de geração de vídeo Image-to-Video com VideoGenerator, comparativo de licenças/VRAM, offload automático e notas para serviços HTTP."
---

# Geração de vídeo (Image-to-Video)

O `tempest-agents` traz um catálogo tipado de checkpoints **Image-to-Video
(I2V)** (`VideoModelEnum`, `VIDEO_MODEL_PROFILES`, `recommend_video_model`) e
um gerador local baseado em `diffusers` + PyAV (`VideoGenerator`), seguindo as
mesmas convenções do `ImageGenerator`: carga lazy, `ModelLifecycle`, offload
automático em CUDA, `idle_unload_seconds`, métricas e tracing.

## Instalação

Instale o extra opcional `[video]`:

```bash
uv add "tempest-agents[video]"
```

!!! tip "Compatibilidade com `torch` CUDA 12"
    O extra `[video]` declara `av>=11.0.0`, `diffusers>=0.39.0`,
    `pillow>=13.0.0`, `sentencepiece>=0.2.0` e `tempest-common[image]>=0.3.0`,
    **sem** upper bounds e sem impor uma build específica de `torch`. O
    encoding MP4 usa **PyAV** (`libx264` + `yuv420p`) direto em memória
    (`io.BytesIO`), sem depender de `imageio-ffmpeg` nem de subprocesso
    `ffmpeg` — seguro ao lado de `faster-whisper` (`ctranslate2` / CUDA 12).

## Comparativo de modelos I2V

Os tamanhos abaixo foram medidos nos blobs públicos e headers `safetensors`
do Hugging Face Hub em `2027-01-02`. Quando o repositório publica shards em
`float32` carregados em `bfloat16` em runtime (como `Wan2.1`, `Wan2.2` e os
encoders T5), a tabela mostra o tamanho **em runtime (`bf16`)** e registra o
download bruto nas notas.

### Licença e tamanho

| Membro (`VideoModelEnum`) | Licença | Classificação | Gated | Runtime (maior) | Download |
| --- | --- | --- | --- | --- | --- |
| `SVD_XT` | `stabilityai-svd-community` | Condicional (< US$ 1M/ano) | Não | 4,20 GiB (`2,84`) | 4,20 GiB (`fp16`) |
| `SVD_XT_1_1` | `stabilityai-svd-1-1-community` | Condicional (< US$ 1M/ano) | Sim | 4,20 GiB (`2,84`) | 4,20 GiB (`fp16`) |
| `LTX_VIDEO` | `ltxv-open-weights-0.x` | Condicional (< US$ 10M/ano) | Não | ~14,01 GiB (`8,87`) | 26,47 GiB* |
| `LTX_VIDEO_0_9_5` | `OpenRAIL-M` | Condicional | Não | ~14,77 GiB (`8,87`) | 23,65 GiB |
| `SKYREELS_V2_I2V_1_3B` | `skywork-community` | Condicional | Não | ~15,15 GiB (`10,58`) | 29,82 GiB |
| `COGVIDEOX_5B_I2V` | `cogvideox-license` | Condicional (registro)** | Não | 20,15 GiB (`10,48`) | 20,15 GiB |
| `COGVIDEOX_1_5_5B_I2V` | `cogvideox-license` | Condicional (registro)** | Não | ~20,05 GiB (`10,38`) | 28,92 GiB |
| `WAN_2_1_I2V_14B_480P` | `Apache-2.0` | Permissiva | Não | ~42,77 GiB (`30,54`) | 83,89 GiB |
| `WAN_2_1_I2V_14B_720P` | `Apache-2.0` | Permissiva | Não | ~42,77 GiB (`30,54`) | 83,89 GiB |
| `WAN_2_2_I2V_A14B` | `Apache-2.0` | Permissiva | Não | ~64,29 GiB (`26,62`) | 117,52 GiB |

- \* Em `Lightricks/LTX-Video`, a raiz do repositório contém 209,9 GiB de
  checkpoints *single-file* ignorados pelo `diffusers`; apenas as subpastas
  (`text_encoder`, `transformer`, `vae`) são baixadas.
- \*\* A licença `CogVideoX` é gratuita para pesquisa acadêmica e exige
  registro para licença comercial básica em `open.bigmodel.cn/mla/form`.

### VRAM, offload e parâmetros nativos

| Membro (`VideoModelEnum`) | VRAM rec. | Offload 16 / 8 / 6 GB | Nativo (`W×H · f · fps`) | `neg_prompt` | T2V |
| --- | --- | --- | --- | --- | --- |
| `SVD_XT` | 6,0 GiB | `none` / `none` / `model` | `1024×576 · 25 · 7` | Não | Não |
| `SVD_XT_1_1` | 6,0 GiB | `none` / `none` / `model` | `1024×576 · 25 · 6` | Não | Não |
| `LTX_VIDEO` | 19,0 GiB | `model` / `seq` / `seq` | `704×480 · 161 · 24` | Sim | Sim |
| `LTX_VIDEO_0_9_5` | 20,0 GiB | `model` / `seq` / `seq` | `704×480 · 161 · 24` | Sim | Sim |
| `SKYREELS_V2_I2V_1_3B` | 21,0 GiB | `model` / `seq` / `seq` | `960×544 · 97 · 24` | Sim | Não |
| `COGVIDEOX_5B_I2V` | 28,0 GiB | `model` / `seq` / `seq` | `720×480 · 49 · 8` | Sim | Não |
| `COGVIDEOX_1_5_5B_I2V` | 28,0 GiB | `model` / `seq` / `seq` | `1360×768 · 81 · 8` | Sim | Não |
| `WAN_2_1_I2V_14B_480P` | 58,0 GiB | `seq` / `seq` / `seq` | `832×480 · 81 · 16` | Sim | Não |
| `WAN_2_1_I2V_14B_720P` | 58,0 GiB | `seq` / `seq` / `seq` | `1280×720 · 81 · 16` | Sim | Não |
| `WAN_2_2_I2V_A14B` | 87,0 GiB | `seq` / `seq` / `seq` | `832×480 · 81 · 16` | Sim | Não |

!!! note "Offload com `VIDEO_VRAM_OVERHEAD_MULTIPLIER = 1.35`"
    O cálculo de offload reserva mais margem que em imagem (`1,25×`) porque
    ativações temporais e o decode do VAE 3D têm picos maiores. A coluna
    acima considera `reserve_vram_bytes=1 * 1024**3` (1 GiB de margem) sobre
    a VRAM livre da GPU (`none` = pipeline inteiro na GPU, `model` =
    `enable_model_cpu_offload()`, `seq` = `enable_sequential_cpu_offload()`).
    Com `DEFAULT_DESKTOP_VRAM_MARGIN_BYTES` (4 GiB), modelos com maior
    componente de ~10 GiB passam para `sequential` em 16 GiB se a VRAM livre
    já incluir o desktop.

!!! warning "Modelos sem prompt de texto"
    `SVD_XT` e `SVD_XT_1_1` (`StableVideoDiffusionPipeline`) são condicionados
    **apenas** pela imagem inicial (`supports_prompt=False`). O
    `VideoGenerator` descarta `prompt`, `negative_prompt` e `guidance_scale`
    automaticamente nesse caso e aceita `decode_chunk_size` e
    `motion_bucket_id`.

## Escolhendo um modelo por uso

Em `VideoUsageEnum.COMMERCIAL`, apenas licenças **permissivas** (`Apache-2.0`)
são elegíveis por padrão. Passe `allow_conditional_license=True` para liberar
licenças comunitárias condicionais:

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

## Gerando um vídeo MP4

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
            "entrada.png",
            prompt="slow camera dolly in, gentle wind moving the trees",
            config=VideoGenerationConfig(num_frames=49, steps=30, seed=42),
        )
        Path("saida.mp4").write_bytes(video.data)
        print(video.width, video.height, video.num_frames, video.duration_seconds)
    finally:
        gen.unload()


asyncio.run(main())
```

Para forçar a estratégia de posicionamento em VRAM ou ajustar a margem de
desktop em `SVD_XT`:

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
        "entrada.png",
        decode_chunk_size=2,
        motion_bucket_id=127,
    )
    print(video.num_frames, video.fps)
    gen.unload()


asyncio.run(main())
```

## Benchmark medido sob teto de 8 GB (`7,2 GiB` no alocador)

Medido na RTX 4070 Ti SUPER (`torch.cuda.set_per_process_memory_fraction`
travado em `7,2 GiB` para manter o processo inteiro `<= 8 GiB`), usando como
entrada um render `1024×1024` do `FLUX_2_KLEIN_4B`:

| Modelo e config | Offload | Load | Geração + MP4 | Pico alloc | Resultado |
| --- | --- | ---: | ---: | ---: | --- |
| `LTX_VIDEO_0_9_5` · `704×480 · 49f · 30 steps` | `sequential` | `4,22 s` | `42,22 s` | `1 194 MiB` | OK (`756 KB`) |
| `LTX_VIDEO_0_9_5` · `704×480 · 97f · 50 steps` | `sequential` | `4,18 s` | `127,14 s` | `2 326 MiB` | OK (`1,19 MB`) |
| `LTX_VIDEO_0_9_5` · `704×480 · 161f · 50 steps` | `sequential` | `4,42 s` | `217,02 s` | `3 835 MiB` | OK (`2,09 MB`) |
| `SVD_XT` · `1024×576 · 25f` *(padrão)* | `none`/`model`/`seq` | — | — | `5 735–6 660 MiB` | OOM (ativações UNet) |
| `SVD_XT` · `768×432 · 25f` (`chunk=2`) | `model` | — | — | `7 251 MiB` | OOM |
| `SVD_XT` · `576×320 · 25f` (`chunk=4`) | `model` | `3,40 s` | `26,43 s` | `5 585 MiB` | OK (`371 KB`) |
| `SVD_XT` · `768×432 · 14f` (`chunk=2`) | `none` | `4,23 s` | `25,25 s` | `6 823 MiB` | OK (`289 KB`) |
| `SVD_XT` · `1024×576 · 14f` (`chunk=2`) | `sequential` | `4,93 s` | `197,19 s` | `4 478 MiB` | OK (`373 KB`) |

!!! tip "Conclusão prática para GPUs de 8 GB (e 6 GB)"
    Em vídeo, **ativações superam pesos**: o `LTX_VIDEO_0_9_5` com `sequential`
    offload entrega até os **161 frames nativos (`6,7 s @ 24 fps`) com apenas
    `3,75 GiB` alocados**, enquanto o `SVD_XT` exige reduzir resolução ou
    `num_frames` para caber em 8 GB.

## Notas operacionais para serviços HTTP (ex.: `tempest-ai`)

1. **Prefira job assíncrono a rota síncrona curta.** Em GPUs domésticas, um
   único clipe I2V costuma levar de **dezenas de segundos a vários minutos**
   (principalmente com `model` ou `sequential` offload). Em APIs HTTP,
   enfileire em background (`202 Accepted` + polling/SSE) ou configure timeouts
   altos no servidor e no proxy.
2. **Concorrência `max_concurrent=1` e `idle_unload_seconds`.** Assim como em
   imagem, um pipeline de vídeo satura a GPU em uma única chamada. Mantenha
   `max_concurrent=1` (padrão) e chame `unload_if_idle()` periodicamente para
   devolver VRAM quando o serviço ficar ocioso.
3. **Decode temporal e picos de VRAM.** O `VideoGenerator` habilita
   `vae.enable_slicing()` e `vae.enable_tiling()` automaticamente quando o
   pipeline expõe esses métodos. Em `SVD_XT`, reduza `decode_chunk_size` (ex.:
   `2` ou `4`) em GPUs de 6–8 GB.
4. **Paginação PCIe no WSL/Windows.** Estourar VRAM no driver Windows/WSL2
   costuma degradar silenciosamente a velocidade via RAM/PCIe em vez de
   disparar OOM imediato. Ajuste `reserve_vram_bytes` para não duplicar a
   reserva caso `vram_free_bytes` já desconte o uso do desktop.
5. **Reprodutibilidade e EXIF.** A entrada passa por `load_upright_rgb`,
   respeitando orientação EXIF de fotos de celular, e o `GeneratedVideo`
   devolve a `seed` usada.

## Resumo

- Use `recommend_video_model(usage)` para escolher checkpoints alinhados com
  licença e VRAM.
- Use `VideoGenerator.from_profile(...)` + `generate_from_image(...)` para
  carregar de forma lazy, adaptar argumentos por família e codificar MP4 em
  memória com PyAV.
- Em produção, mantenha `max_concurrent=1`, `idle_unload_seconds` e prefira
  execução assíncrona em fila.
