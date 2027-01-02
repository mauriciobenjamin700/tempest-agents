"""Named model ids for the tasks the SDK runs locally.

Every genai class takes a **string** model id, and a typo in one only
surfaces when the download 404s — after the process is up, sometimes
after minutes of unrelated work. These enums put the ids the SDK is
actually exercised against behind names, so the editor completes them and
a typo is a `NameError` at import.

They are a **starting point, not a whitelist**: the constructors keep
taking plain strings, so any Hub id still works.

    >>> from tempest_agents.genai import TextGenerator, TextModelEnum
    >>> gen = TextGenerator(TextModelEnum.QWEN2_5_7B_INSTRUCT)

Every id here resolved on huggingface.co when it was added (the Coqui TTS
names come from the Coqui model list, not the Hub). Sizes quoted in the
tables are the bf16 weights — int8 halves them, int4 quarters them, which
is what `recommend()` picks between.

See the docs page **Escolhendo o modelo / Choosing a model** for the
use-case table that goes with these values.
"""

from __future__ import annotations

from enum import StrEnum


class TextModelEnum(StrEnum):
    """Chat and instruction models for `TextGenerator` and agents.

    | Member | Params | Use it when |
    | --- | --- | --- |
    | `QWEN2_5_0_5B_INSTRUCT` | 0.5B | CI, tests, laptop CPU |
    | `QWEN2_5_1_5B_INSTRUCT` | 1.5B | JSON / extract (16 GB), small tool-caller |
    | `QWEN2_5_3B_INSTRUCT` | 3B | Small GPU (6 GB) or CPU fallback with RAG |
    | `QWEN2_5_7B_INSTRUCT` | 7B | General baseline, 8-16 GB VRAM |
    | `QWEN2_5_14B_INSTRUCT` | 14B | 24 GB VRAM, better multi-step goals |
    | `QWEN2_5_CODER_7B_INSTRUCT` | 7B | Code generation and review |
    | `QWEN3_8B` | 8B | High-accuracy JSON extract w/ draft (GGUF) |
    | `QWEN3_14B` | 14B | Practical 16 GB `transformers` int4 ceiling |
    | `QWEN3_30B_A3B_INSTRUCT_2507` | 30B/3B | Balanced 16 GB pick (`IQ3_XXS`) |
    | `QWEN3_30B_A3B_THINKING_2507` | 30B/3B | High-acc math (`IQ3_XXS`, 1024 tok) |
    | `GPT_OSS_20B` | 20B MoE | Top knowledge/code/16k needle (`MXFP4`) |
    | `GEMMA_3_12B_IT` | 12B | Open-ended 16k doc QA (`Q4_K_M`) |
    | `PHI_3_5_MINI_INSTRUCT` | 3.8B | Compact reasoning baseline |
    | `MISTRAL_7B_INSTRUCT_V03` | 7B | European multilingual, Apache-2.0 |
    | `LLAMA_3_1_8B_INSTRUCT` | 8B | Gated: needs licence + Hub token |
    """

    QWEN2_5_0_5B_INSTRUCT = "Qwen/Qwen2.5-0.5B-Instruct"
    QWEN2_5_1_5B_INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"
    QWEN2_5_3B_INSTRUCT = "Qwen/Qwen2.5-3B-Instruct"
    QWEN2_5_7B_INSTRUCT = "Qwen/Qwen2.5-7B-Instruct"
    QWEN2_5_14B_INSTRUCT = "Qwen/Qwen2.5-14B-Instruct"
    QWEN2_5_CODER_7B_INSTRUCT = "Qwen/Qwen2.5-Coder-7B-Instruct"
    QWEN3_8B = "Qwen/Qwen3-8B"
    QWEN3_14B = "Qwen/Qwen3-14B"
    QWEN3_30B_A3B_INSTRUCT_2507 = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    QWEN3_30B_A3B_THINKING_2507 = "Qwen/Qwen3-30B-A3B-Thinking-2507"
    GPT_OSS_20B = "openai/gpt-oss-20b"
    GEMMA_3_12B_IT = "google/gemma-3-12b-it"
    PHI_3_5_MINI_INSTRUCT = "microsoft/Phi-3.5-mini-instruct"
    MISTRAL_7B_INSTRUCT_V03 = "mistralai/Mistral-7B-Instruct-v0.3"
    LLAMA_3_1_8B_INSTRUCT = "meta-llama/Llama-3.1-8B-Instruct"


class EmbeddingModelEnum(StrEnum):
    """Sentence embedders for `Embedder`, RAG and semantic search.

    | Member | Dim | Use it when |
    | --- | --- | --- |
    | `ALL_MINILM_L6_V2` | 384 | English only, fastest, RAG default |
    | `PARAPHRASE_MULTILINGUAL_MINILM_L12_V2` | 384 | Cheap PT-BR |
    | `MULTILINGUAL_E5_LARGE` | 1024 | Best PT-BR retrieval |
    | `BGE_M3` | 1024 | Multilingual, 8k context, dense+sparse |
    | `EMBEDDING_GEMMA_300M` | 768 | Lightweight RAG (5-20 J); gated on Hub |

    `MULTILINGUAL_E5_LARGE` expects the ``query: `` / ``passage: ``
    prefixes on every text — without them retrieval quality drops to
    roughly the MiniLM level it was chosen to beat.
    """

    ALL_MINILM_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"
    PARAPHRASE_MULTILINGUAL_MINILM_L12_V2 = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    MULTILINGUAL_E5_LARGE = "intfloat/multilingual-e5-large"
    BGE_M3 = "BAAI/bge-m3"
    EMBEDDING_GEMMA_300M = "google/embeddinggemma-300m"


class RerankerModelEnum(StrEnum):
    """Cross-encoders for `Reranker`, the second stage of retrieval.

    | Member | Use it when |
    | --- | --- |
    | `MS_MARCO_MINILM_L6_V2` | English, small and fast — the usual pick. |
    | `BGE_RERANKER_V2_M3` | Multilingual, including PT-BR; heavier and better. |
    """

    MS_MARCO_MINILM_L6_V2 = "cross-encoder/ms-marco-MiniLM-L6-v2"
    BGE_RERANKER_V2_M3 = "BAAI/bge-reranker-v2-m3"


class VisionModelEnum(StrEnum):
    """Vision-language models for `VisionTextGenerator`.

    | Member | Params | Use it when |
    | --- | --- | --- |
    | `QWEN2_VL_2B_INSTRUCT` | 2B | Captions, agent self-checks, CPU |
    | `QWEN2_VL_7B_INSTRUCT` | 7B | Real visual QA, 16 GB VRAM |
    | `LLAVA_1_5_7B` | 7B | The classic, widely documented baseline |
    """

    QWEN2_VL_2B_INSTRUCT = "Qwen/Qwen2-VL-2B-Instruct"
    QWEN2_VL_7B_INSTRUCT = "Qwen/Qwen2-VL-7B-Instruct"
    LLAVA_1_5_7B = "llava-hf/llava-1.5-7b-hf"


class ImageModelEnum(StrEnum):
    """Diffusion checkpoints for `ImageGenerator`.

    Step counts and guidance scales differ by an order of magnitude across
    these checkpoints — a distilled turbo model wants 1-9 steps and
    ``guidance_scale=0.0``, while a full model wants 20-50 steps and CFG
    3.5-7.5. Prefer :func:`~tempest_agents.genai.image_models.recommend_image_model`
    or :meth:`~tempest_agents.genai.ImageGenerator.from_profile` so those
    defaults and the license/VRAM trade-offs travel with the model id.

    | Member | License | Gated | Weights | Use |
    | --- | --- | --- | --- | --- |
    | `SD_TURBO` | `sai-nc-community` | No | 2.4 GiB | Study, research |
    | `SDXL_TURBO` | `sai-nc-community` | No | 6.5 GiB | Study, research |
    | `SD_1_5` | `OpenRAIL-M` | No | 2.0 GiB | Study, commercial* |
    | `SDXL_BASE_1_0` | `OpenRAIL++-M` | No | 6.5 GiB | Study, commercial* |
    | `SANA_1600M_1024PX` | `Apache-2.0`** | No | 9.0 GiB | Study, commercial |
    | `FLUX_2_KLEIN_4B` | `Apache-2.0` | No | 14.9 GiB | Study, commercial |
    | `Z_IMAGE_TURBO` | `Apache-2.0` | No | 30.6 GiB | Research, commercial |
    | `FLUX_1_SCHNELL` | `Apache-2.0` | Yes | ~24 GiB | Research, commercial |
    | `HIDREAM_I1_FAST` | `MIT`** | No*** | ~32 GiB | Research, commercial |
    | `SD_3_5_MEDIUM` | `stabilityai-comm` | Yes | ~14 GiB | Research, commercial* |
    | `SD_3_5_LARGE` | `stabilityai-comm` | Yes | ~24 GiB | Research, commercial* |
    | `FLUX_1_DEV` | `flux-1-dev-nc` | Yes | ~24 GiB | Research only |
    | `FLUX_2_KLEIN_9B` | `flux-nc` | Yes | 32.3 GiB | Research only |
    | `QWEN_IMAGE_2_1` | `qwen-research` | No | 30.8 GiB | Research only |

    *Conditional commercial terms (OpenRAIL or Stability AI < US$1M/yr).
    **Check bundled text-encoder terms (Gemma for Sana; Llama 3.1 for
    HiDream). ***HiDream repo is non-gated, but Llama 3.1 encoder may
    require a Hub token.
    """

    SD_TURBO = "stabilityai/sd-turbo"
    SDXL_TURBO = "stabilityai/sdxl-turbo"
    SD_1_5 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    SDXL_BASE_1_0 = "stabilityai/stable-diffusion-xl-base-1.0"
    SANA_1600M_1024PX = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
    FLUX_2_KLEIN_4B = "black-forest-labs/FLUX.2-klein-4B"
    Z_IMAGE_TURBO = "Tongyi-MAI/Z-Image-Turbo"
    FLUX_1_SCHNELL = "black-forest-labs/FLUX.1-schnell"
    HIDREAM_I1_FAST = "HiDream-ai/HiDream-I1-Fast"
    SD_3_5_MEDIUM = "stabilityai/stable-diffusion-3.5-medium"
    SD_3_5_LARGE = "stabilityai/stable-diffusion-3.5-large"
    FLUX_1_DEV = "black-forest-labs/FLUX.1-dev"
    FLUX_2_KLEIN_9B = "black-forest-labs/FLUX.2-klein-9B"
    QWEN_IMAGE_2_1 = "Qwen/Qwen-Image-2.1"


class VideoModelEnum(StrEnum):
    """Image-to-Video diffusion checkpoints for `VideoGenerator`.

    Checkpoints differ sharply in VRAM footprint, license terms, native
    resolution, frame count, FPS and prompt support (for instance,
    Stable Video Diffusion takes no text prompt). Prefer
    :func:`~tempest_agents.genai.video_models.recommend_video_model` so
    verified defaults and license/VRAM trade-offs travel with the id.

    | Member | License | Gated | Weights | Use |
    | --- | --- | --- | --- | --- |
    | `SVD_XT` | `svd-comm`* | No | 4.2 GiB | Study, research, comm* |
    | `SVD_XT_1_1` | `svd-1-1`* | Yes | 4.2 GiB | Study, research, comm* |
    | `LTX_VIDEO` | `ltxv-0.x`* | No | ~14.0 GiB | Study, research, comm* |
    | `LTX_VIDEO_0_9_5` | `OpenRAIL-M`* | No | ~14.8 GiB | Study, research, comm* |
    | `SKYREELS_V2_I2V_1_3B` | `skywork`* | No | ~15.2 GiB | Research, comm* |
    | `COGVIDEOX_5B_I2V` | `cogvideox`* | No | 20.2 GiB | Research, comm* |
    | `COGVIDEOX_1_5_5B_I2V` | `cogvideox`* | No | ~20.1 GiB | Research, comm* |
    | `WAN_2_1_I2V_14B_480P` | `Apache-2.0` | No | ~42.8 GiB | Research, comm |
    | `WAN_2_1_I2V_14B_720P` | `Apache-2.0` | No | ~42.8 GiB | Research, comm |
    | `WAN_2_2_I2V_A14B` | `Apache-2.0` | No | ~64.3 GiB | Research, comm |

    *Conditional commercial terms (Stability AI < US$1M/yr, LTXV Open Weights
    < US$10M/yr, OpenRAIL-M, Skywork Community, or CogVideoX commercial
    registration). See ``VIDEO_MODEL_PROFILES`` for full notes.
    """

    SVD_XT = "stabilityai/stable-video-diffusion-img2vid-xt"
    SVD_XT_1_1 = "stabilityai/stable-video-diffusion-img2vid-xt-1-1"
    LTX_VIDEO = "Lightricks/LTX-Video"
    LTX_VIDEO_0_9_5 = "Lightricks/LTX-Video-0.9.5"
    SKYREELS_V2_I2V_1_3B = "Skywork/SkyReels-V2-I2V-1.3B-540P-Diffusers"
    COGVIDEOX_5B_I2V = "zai-org/CogVideoX-5b-I2V"
    COGVIDEOX_1_5_5B_I2V = "zai-org/CogVideoX1.5-5B-I2V"
    WAN_2_1_I2V_14B_480P = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
    WAN_2_1_I2V_14B_720P = "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers"
    WAN_2_2_I2V_A14B = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"


class SpeechToTextModelEnum(StrEnum):
    """Whisper sizes for `SpeechToText` (faster-whisper names, not Hub ids).

    | Member | Use it when |
    | --- | --- |
    | `TINY` | Smoke tests; misses accents and numbers. |
    | `BASE` | The default — usable PT-BR on CPU. |
    | `SMALL` | Noticeably better on noisy audio. |
    | `MEDIUM` | Interviews, calls, where the transcript is the product. |
    | `LARGE_V3` | Best accuracy; GPU or a lot of patience. |
    """

    TINY = "tiny"
    BASE = "base"
    SMALL = "small"
    MEDIUM = "medium"
    LARGE_V3 = "large-v3"


class TextToSpeechModelEnum(StrEnum):
    """Coqui TTS voices for `TextToSpeech`.

    | Member | Use it when |
    | --- | --- |
    | `XTTS_V2` | Multilingual + voice cloning — the default, heaviest. |
    | `VITS_PT_BR` | PT-BR only, fast, no cloning. |
    | `VITS_EN` | English only, fast. |
    """

    XTTS_V2 = "tts_models/multilingual/multi-dataset/xtts_v2"
    VITS_PT_BR = "tts_models/pt/cv/vits"
    VITS_EN = "tts_models/en/ljspeech/vits"
