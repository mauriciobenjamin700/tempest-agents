"""Use-case model recommendations grounded in the energy-bench study.

While :func:`~tempest_agents.genai.hardware.recommend` picks a weight
precision for a given parameter count, :func:`recommend_model` picks **which
model** fits a task, backend and VRAM budget, together with serving hints
(parallel slots, KV cache quantization, flash attention, thinking/effort and
context caps).

All table entries are ported from ``electrical-engineering``'s
``language-models/energy-bench`` study (PRs #99-#109), measured with
``llama-server`` (``llama.cpp`` b13171, GGUF) on an RTX 4070 Ti SUPER 16 GB
(where the Windows desktop claims 3-5 GB) + i9-13900F under WSL2, using NVML
for GPU energy and Windows RAPL for CPU energy. The balanced pick is the
cheapest model within ~5 percentage points of the best measured accuracy.

Important caveats:
    * Measurements come from ``llama-server`` (GGUF). On the
      ``transformers`` backend, model ranking should broadly hold, but peak
      memory and energy differ: ``Qwen3-30B-A3B`` in bitsandbytes ``int4``
      exceeds 16 GB, and ``gpt-oss-20b`` depends on MXFP4 kernels, so the
      practical 16 GB ceiling there is ``Qwen/Qwen3-14B`` in ``int4``.
      Measure 2-3 points locally before locking production defaults.
    * Recommendations never silently change any generator's default model.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from pydantic import Field
from tempest_common.enums import BaseStrEnum
from tempest_common.schemas import BaseSchema

from tempest_agents.genai.catalog import EmbeddingModelEnum, TextModelEnum
from tempest_agents.genai.hardware import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    probe_hardware,
)
from tempest_agents.genai.schemas import HardwareInfo

ModelBackend = Literal["ollama", "transformers"]
"""Inference backend targeted by :func:`recommend_model`."""

MODEL_BACKENDS: Final[tuple[ModelBackend, ...]] = ("ollama", "transformers")
"""Runtime values of :data:`ModelBackend`."""

ENERGY_BENCH_SOURCE: Final[str] = (
    "electrical-engineering/language-models/energy-bench (PRs #99-#109, "
    "llama-server b13171, RTX 4070 Ti SUPER 16 GB WSL2)"
)
"""Citation string for the measurements behind every recommendation constant."""

ENERGY_BENCH_16GB_FREE_BYTES: Final[int] = 10 * 1024 * 1024 * 1024
"""Effective free VRAM threshold (after desktop margin) for the 16 GB tier.

Ported from energy-bench (``language-models/energy-bench``, PRs #99-#109):
on a 16 GB GPU where the desktop holds 3-5 GB, roughly 11-13 GB remain; MoE
builds such as ``Qwen3-30B-A3B-Instruct-2507`` (``IQ3_XXS``, 11.4 GiB) and
``gpt-oss-20b`` (``MXFP4``, 11.3 GiB, peak 12.6-13 GB with desktop) fit when
total VRAM is 16 GB and context is bounded.
"""

ENERGY_BENCH_16GB_TOTAL_BYTES: Final[int] = 14 * 1024 * 1024 * 1024
"""Total GPU VRAM threshold qualifying a card for the 16 GB energy-bench tier."""

ENERGY_BENCH_RAG_EMBEDDERS: Final[tuple[EmbeddingModelEnum, ...]] = (
    EmbeddingModelEnum.EMBEDDING_GEMMA_300M,
    EmbeddingModelEnum.MULTILINGUAL_E5_LARGE,
)
"""RAG embedders recommended alongside small generators.

Ported from energy-bench: ``google/embeddinggemma-300m`` tied BM25 on long
document RAG for 5-20 J per item. ``intfloat/multilingual-e5-large`` remains
the non-gated PT-BR alternative.
"""


class TaskEnum(BaseStrEnum):
    """Use-case scenarios benchmarked by the energy-bench study."""

    EXTRACT = "extract"
    KNOWLEDGE = "knowledge"
    MATH = "math"
    CODE = "code"
    LONG_DOC_RAG = "long_doc_rag"
    LONG_DOC_NEEDLE = "long_doc_needle"
    LONG_DOC_OPEN_4K = "long_doc_open_4k"
    LONG_DOC_OPEN_16K = "long_doc_open_16k"


class ServingHints(BaseSchema):
    """Serving and decoding knobs that matter as much as the model choice.

    Attributes:
        slots (int | None): Parallel server slots. Four slots cut MoE energy
            per item by 40-50% with no accuracy drop.
        kv_cache (str | None): KV cache precision (``"q8_0"`` recommended;
            never ``q4`` for keys).
        flash_attention (bool): Enable flash attention whenever supported.
        thinking (bool | None): Whether to enable explicit reasoning mode.
        effort (str | None): Effort level for reasoning models (e.g.
            ``"low"`` or ``"medium"``).
        thinking_budget_tokens (int | None): Optional cap on thinking tokens.
        max_context (int | None): Recommended context cap (crucial for
            ``gpt-oss-20b`` on 16 GB VRAM).
        speculative_decoding (bool): Only helps dense 12-14B models with up to
            2-3 concurrent requests; never enable on MoE models.
        quantization (str | None): Recommended weight quantization string
            (GGUF format for ``ollama``, ``int4``/``int8`` for
            ``transformers``).
        accuracy (float | None): Measured accuracy in energy-bench (0..1),
            when directly measured for this backend.
        energy_j_per_item (float | None): Measured GPU+CPU energy per item in
            joules in energy-bench, when directly measured.
        cpu_threads (int | None): Recommended thread count for CPU-only runs.
        notes (str | None): Concise operational guidance for this scenario.
    """

    slots: int | None = None
    kv_cache: str | None = "q8_0"
    flash_attention: bool = True
    thinking: bool | None = None
    effort: str | None = None
    thinking_budget_tokens: int | None = None
    max_context: int | None = None
    speculative_decoding: bool = False
    quantization: str | None = None
    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    energy_j_per_item: float | None = Field(default=None, ge=0.0)
    cpu_threads: int | None = None
    notes: str | None = None


class ModelRecommendation(BaseSchema):
    """Result of :func:`recommend_model` for one task, backend and host.

    Attributes:
        task (TaskEnum): Requested use case.
        backend (ModelBackend): Target backend (``"ollama"`` or
            ``"transformers"``).
        model_id (str): Recommended model id from
            :class:`~tempest_agents.genai.catalog.TextModelEnum`.
        prefer_accuracy (bool): Whether the high-accuracy tier was requested.
        device (str): Selected device (``"cuda"``, ``"mps"`` or ``"cpu"``).
        fits_vram (bool): Whether the host meets the VRAM tier for the
            recommended model on CUDA (always ``True`` for CPU fallback).
        effective_vram_bytes (int | None): Free CUDA VRAM remaining after
            subtracting ``reserve_vram_bytes``; ``None`` without CUDA.
        reserved_vram_bytes (int): Desktop/OS VRAM margin subtracted on CUDA.
        hints (ServingHints): Serving and decoding settings for this choice.
        reason (str): Human-readable explanation citing the backend trade-off.
        alternatives (list[str]): Related model ids or RAG embedders to
            consider.
    """

    task: TaskEnum
    backend: ModelBackend
    model_id: str
    prefer_accuracy: bool
    device: str
    fits_vram: bool
    effective_vram_bytes: int | None
    reserved_vram_bytes: int
    hints: ServingHints
    reason: str
    alternatives: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class _Entry:
    """Internal constant row pairing a model id with its serving hints."""

    model_id: str
    hints: ServingHints
    reason: str
    alternatives: tuple[str, ...] = ()


ENERGY_BENCH_OLLAMA_16GB_BALANCED: Final[MappingProxyType[TaskEnum, _Entry]] = (
    MappingProxyType(
        {
            TaskEnum.EXTRACT: _Entry(
                model_id=TextModelEnum.QWEN2_5_1_5B_INSTRUCT,
                hints=ServingHints(
                    quantization="Q4_K_M",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    accuracy=0.967,
                    energy_j_per_item=29.0,
                    notes=(
                        "Ported from energy-bench: cheapest accurate model "
                        "for structured JSON extraction."
                    ),
                ),
                reason=(
                    "Qwen2.5-1.5B Q4_K_M reached 0.967 accuracy at 29 J/item "
                    "on extraction in energy-bench."
                ),
                alternatives=(TextModelEnum.QWEN3_8B,),
            ),
            TaskEnum.KNOWLEDGE: _Entry(
                model_id=TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507,
                hints=ServingHints(
                    quantization="IQ3_XXS",
                    slots=4,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    speculative_decoding=False,
                    accuracy=0.800,
                    energy_j_per_item=14.0,
                    notes=(
                        "Ported from energy-bench: keep all MoE weights in "
                        "VRAM at IQ3_XXS (11.4 GiB); never enable speculative "
                        "decoding on MoE."
                    ),
                ),
                reason=(
                    "Qwen3-30B-A3B-Instruct-2507 IQ3_XXS fits 16 GB VRAM and "
                    "scored 0.800 at 14 J/item."
                ),
                alternatives=(TextModelEnum.GPT_OSS_20B,),
            ),
            TaskEnum.MATH: _Entry(
                model_id=TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507,
                hints=ServingHints(
                    quantization="IQ3_XXS",
                    slots=4,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    speculative_decoding=False,
                    accuracy=0.938,
                    energy_j_per_item=73.0,
                    notes=(
                        "Ported from energy-bench: 4 parallel slots cut MoE "
                        "energy by 40-50%; never enable speculative decoding "
                        "on MoE."
                    ),
                ),
                reason=(
                    "Qwen3-30B-A3B-Instruct-2507 IQ3_XXS with 4 slots scored "
                    "0.938 at 73 J/item."
                ),
                alternatives=(TextModelEnum.QWEN3_30B_A3B_THINKING_2507,),
            ),
            TaskEnum.CODE: _Entry(
                model_id=TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507,
                hints=ServingHints(
                    quantization="IQ3_XXS",
                    slots=4,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    speculative_decoding=False,
                    accuracy=0.925,
                    energy_j_per_item=115.0,
                    notes=(
                        "Ported from energy-bench: thinking did not pay off "
                        "for code on any measured MoE; use 4 slots and skip "
                        "speculative decoding."
                    ),
                ),
                reason=(
                    "Qwen3-30B-A3B-Instruct-2507 IQ3_XXS with 4 slots scored "
                    "0.925 at 115 J/item."
                ),
                alternatives=(TextModelEnum.GPT_OSS_20B,),
            ),
            TaskEnum.LONG_DOC_RAG: _Entry(
                model_id=TextModelEnum.QWEN2_5_1_5B_INSTRUCT,
                hints=ServingHints(
                    quantization="Q4_K_M",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    accuracy=1.000,
                    energy_j_per_item=20.0,
                    notes=(
                        "Ported from energy-bench: pair RAG (BM25 or "
                        "google/embeddinggemma-300m) with Qwen2.5 1.5B-7B for "
                        "5-20 J/item."
                    ),
                ),
                reason=(
                    "RAG with BM25 or EmbeddingGemma-300M plus Qwen2.5 1.5B-7B "
                    "achieved 1.000 accuracy at 5-20 J/item."
                ),
                alternatives=(
                    TextModelEnum.QWEN2_5_7B_INSTRUCT,
                    EmbeddingModelEnum.EMBEDDING_GEMMA_300M,
                ),
            ),
            TaskEnum.LONG_DOC_NEEDLE: _Entry(
                model_id=TextModelEnum.GPT_OSS_20B,
                hints=ServingHints(
                    quantization="MXFP4",
                    slots=1,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=True,
                    effort="low",
                    max_context=6144,
                    speculative_decoding=False,
                    accuracy=1.000,
                    energy_j_per_item=500.0,
                    notes=(
                        "Ported from energy-bench: gpt-oss-20b fits 16 GB in "
                        "MXFP4 when context is capped (6k for 1 slot, 4.6k "
                        "for 4 slots). Prefer RAG when possible."
                    ),
                ),
                reason=(
                    "Without RAG, gpt-oss-20b at effort='low' reached 1.000 "
                    "accuracy on 16k exact needle at 500 J/item."
                ),
                alternatives=(TextModelEnum.QWEN2_5_1_5B_INSTRUCT,),
            ),
            TaskEnum.LONG_DOC_OPEN_4K: _Entry(
                model_id=TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507,
                hints=ServingHints(
                    quantization="IQ3_XXS",
                    slots=4,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    speculative_decoding=False,
                    accuracy=1.000,
                    energy_j_per_item=186.0,
                    notes=(
                        "Ported from energy-bench: the 2507 revision jumped "
                        "from 0.533 to 1.000 on 4k open-doc questions at the "
                        "same energy cost."
                    ),
                ),
                reason=(
                    "Qwen3-30B-A3B-Instruct-2507 IQ3_XXS scored 1.000 at "
                    "186 J/item on 4k descriptive long-doc QA."
                ),
                alternatives=(TextModelEnum.GEMMA_3_12B_IT,),
            ),
            TaskEnum.LONG_DOC_OPEN_16K: _Entry(
                model_id=TextModelEnum.GEMMA_3_12B_IT,
                hints=ServingHints(
                    quantization="Q4_K_M",
                    slots=2,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    speculative_decoding=True,
                    accuracy=0.800,
                    energy_j_per_item=999.0,
                    notes=(
                        "Ported from energy-bench: dense 12-14B models are "
                        "the only class where speculative decoding pays off "
                        "(up to 2-3 concurrent requests)."
                    ),
                ),
                reason=(
                    "Without RAG, Gemma 3 12B Q4_K_M led 16k open-ended QA "
                    "at 0.800 accuracy (999 J/item)."
                ),
                alternatives=(TextModelEnum.QWEN2_5_7B_INSTRUCT,),
            ),
        },
    )
)
"""Balanced 16 GB GPU recommendations for GGUF / ``ollama`` backends.

Ported from energy-bench (``language-models/energy-bench``, PRs #99-#109).
"""

ENERGY_BENCH_OLLAMA_16GB_ACCURATE: Final[MappingProxyType[TaskEnum, _Entry]] = (
    MappingProxyType(
        {
            TaskEnum.EXTRACT: _Entry(
                model_id=TextModelEnum.QWEN3_8B,
                hints=ServingHints(
                    quantization="Q4_K_M",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    speculative_decoding=True,
                    accuracy=1.000,
                    energy_j_per_item=31.0,
                    notes=(
                        "Ported from energy-bench: Qwen3-8B with draft model "
                        "reached 1.000 accuracy at 31 J/item."
                    ),
                ),
                reason=(
                    "High-accuracy extraction: Qwen3-8B with speculative "
                    "draft hit 1.000 at 31 J/item."
                ),
                alternatives=(TextModelEnum.QWEN2_5_1_5B_INSTRUCT,),
            ),
            TaskEnum.KNOWLEDGE: _Entry(
                model_id=TextModelEnum.GPT_OSS_20B,
                hints=ServingHints(
                    quantization="MXFP4",
                    slots=4,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=True,
                    effort="low",
                    max_context=4608,
                    speculative_decoding=False,
                    accuracy=0.827,
                    energy_j_per_item=65.0,
                    notes=(
                        "Ported from energy-bench: gpt-oss-20b always reasons "
                        "(60-260 tokens even at effort='low'); avoid 'high' "
                        "(~6k tokens/item) and cap context at 4.6k with 4 slots."
                    ),
                ),
                reason=(
                    "High-accuracy knowledge: gpt-oss-20b effort='low' with "
                    "4 slots scored 0.827 at 65 J/item."
                ),
                alternatives=(TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507,),
            ),
            TaskEnum.MATH: _Entry(
                model_id=TextModelEnum.QWEN3_30B_A3B_THINKING_2507,
                hints=ServingHints(
                    quantization="IQ3_XXS",
                    slots=4,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=True,
                    thinking_budget_tokens=1024,
                    speculative_decoding=False,
                    accuracy=0.975,
                    energy_j_per_item=462.0,
                    notes=(
                        "Ported from energy-bench: use thinking only when "
                        "errors are expensive; cap budget at 1024 tokens and "
                        "never enable speculative decoding on MoE."
                    ),
                ),
                reason=(
                    "High-accuracy math: Qwen3-30B-A3B-Thinking-2507 IQ3_XXS "
                    "(budget 1024) scored 0.975 at 462 J/item."
                ),
                alternatives=(TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507,),
            ),
            TaskEnum.CODE: _Entry(
                model_id=TextModelEnum.GPT_OSS_20B,
                hints=ServingHints(
                    quantization="MXFP4",
                    slots=1,
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=True,
                    effort="medium",
                    max_context=6144,
                    speculative_decoding=False,
                    accuracy=0.963,
                    energy_j_per_item=877.0,
                    notes=(
                        "Ported from energy-bench: gpt-oss-20b effort='medium' "
                        "hit the top measured code score; cap context at 6k "
                        "for 1 slot and avoid 'high'."
                    ),
                ),
                reason=(
                    "High-accuracy code: gpt-oss-20b effort='medium' scored "
                    "0.963 at 877 J/item."
                ),
                alternatives=(TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507,),
            ),
        },
    )
)
"""High-accuracy 16 GB GPU overrides for GGUF / ``ollama`` backends.

Ported from energy-bench (``language-models/energy-bench``, PRs #99-#109).
"""

ENERGY_BENCH_TRANSFORMERS_16GB: Final[MappingProxyType[TaskEnum, _Entry]] = (
    MappingProxyType(
        {
            TaskEnum.EXTRACT: _Entry(
                model_id=TextModelEnum.QWEN2_5_1_5B_INSTRUCT,
                hints=ServingHints(
                    quantization="int4",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    notes=(
                        "Derived from energy-bench GGUF ranking; validate 2-3 "
                        "points on transformers before fixing defaults."
                    ),
                ),
                reason=(
                    "On transformers, Qwen2.5-1.5B easily fits 16 GB VRAM "
                    "with headroom for JSON extraction."
                ),
                alternatives=(TextModelEnum.QWEN3_8B,),
            ),
            TaskEnum.KNOWLEDGE: _Entry(
                model_id=TextModelEnum.QWEN3_14B,
                hints=ServingHints(
                    quantization="int4",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    notes=(
                        "Qwen3-30B-A3B int4 (bitsandbytes) exceeds 16 GB and "
                        "gpt-oss-20b needs MXFP4 kernels; Qwen3-14B int4 is "
                        "the practical 16 GB transformers ceiling."
                    ),
                ),
                reason=(
                    "Practical 16 GB transformers ceiling: Qwen3-14B in int4 "
                    "fits where Qwen3-30B-A3B bitsandbytes int4 spills."
                ),
                alternatives=(TextModelEnum.QWEN3_8B,),
            ),
            TaskEnum.MATH: _Entry(
                model_id=TextModelEnum.QWEN3_14B,
                hints=ServingHints(
                    quantization="int4",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    notes=(
                        "Derived from energy-bench; measure 2-3 points on "
                        "transformers before enabling thinking by default."
                    ),
                ),
                reason=(
                    "Qwen3-14B in int4 is the strongest practical math choice "
                    "within 16 GB VRAM on transformers."
                ),
                alternatives=(TextModelEnum.QWEN3_8B,),
            ),
            TaskEnum.CODE: _Entry(
                model_id=TextModelEnum.QWEN3_14B,
                hints=ServingHints(
                    quantization="int4",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    notes=(
                        "Derived from energy-bench; validate latency and "
                        "memory on transformers before fixing defaults."
                    ),
                ),
                reason=(
                    "Qwen3-14B in int4 is the strongest practical code choice "
                    "within 16 GB VRAM on transformers."
                ),
                alternatives=(TextModelEnum.QWEN2_5_CODER_7B_INSTRUCT,),
            ),
            TaskEnum.LONG_DOC_RAG: _Entry(
                model_id=TextModelEnum.QWEN2_5_7B_INSTRUCT,
                hints=ServingHints(
                    quantization="int4",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    notes=(
                        "Pair RAG (BM25 or google/embeddinggemma-300m) with "
                        "Qwen2.5 1.5B-7B."
                    ),
                ),
                reason=(
                    "RAG keeps context short so Qwen2.5-7B fits comfortably "
                    "in 16 GB VRAM on transformers."
                ),
                alternatives=(
                    TextModelEnum.QWEN2_5_1_5B_INSTRUCT,
                    EmbeddingModelEnum.EMBEDDING_GEMMA_300M,
                ),
            ),
            TaskEnum.LONG_DOC_NEEDLE: _Entry(
                model_id=TextModelEnum.QWEN3_14B,
                hints=ServingHints(
                    quantization="int4",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    notes=(
                        "gpt-oss-20b requires MXFP4 kernels on transformers; "
                        "prefer RAG or Qwen3-14B int4."
                    ),
                ),
                reason=(
                    "Qwen3-14B int4 avoids MXFP4 kernel requirements on "
                    "transformers; prefer RAG for long documents."
                ),
                alternatives=(TextModelEnum.GEMMA_3_12B_IT,),
            ),
            TaskEnum.LONG_DOC_OPEN_4K: _Entry(
                model_id=TextModelEnum.QWEN3_14B,
                hints=ServingHints(
                    quantization="int4",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    notes=(
                        "Qwen3-30B-A3B int4 spills 16 GB on bitsandbytes; "
                        "Qwen3-14B int4 is the practical transformers pick."
                    ),
                ),
                reason=(
                    "Qwen3-14B int4 fits 16 GB VRAM on transformers for 4k "
                    "open-ended document QA."
                ),
                alternatives=(TextModelEnum.GEMMA_3_12B_IT,),
            ),
            TaskEnum.LONG_DOC_OPEN_16K: _Entry(
                model_id=TextModelEnum.GEMMA_3_12B_IT,
                hints=ServingHints(
                    quantization="int4",
                    kv_cache="q8_0",
                    flash_attention=True,
                    thinking=False,
                    speculative_decoding=True,
                    notes=(
                        "Derived from energy-bench; keep KV cache quantized "
                        "and validate 16k memory on transformers."
                    ),
                ),
                reason=(
                    "Gemma 3 12B in int4 targets 16k open-ended document QA "
                    "within 16 GB VRAM on transformers."
                ),
                alternatives=(TextModelEnum.QWEN3_8B,),
            ),
        },
    )
)
"""16 GB GPU recommendations adapted for ``transformers`` (bitsandbytes).

Derived from energy-bench (``language-models/energy-bench``, PRs #99-#109):
``Qwen3-30B-A3B`` in bitsandbytes ``int4`` exceeds 16 GB VRAM and
``gpt-oss-20b`` depends on MXFP4 kernels, so ``Qwen/Qwen3-14B`` is the
practical ceiling.
"""

ENERGY_BENCH_CPU_FALLBACK: Final[_Entry] = _Entry(
    model_id=TextModelEnum.QWEN2_5_3B_INSTRUCT,
    hints=ServingHints(
        quantization="Q4_K_M",
        kv_cache="q8_0",
        flash_attention=False,
        thinking=False,
        cpu_threads=4,
        accuracy=1.000,
        notes=(
            "Ported from energy-bench: without GPU, pair RAG with "
            "Qwen2.5-3B on CPU (4 threads, ~10 core-s per item on GGUF)."
        ),
    ),
    reason=(
        "No qualifying GPU available; RAG with Qwen2.5-3B on CPU (4 threads) "
        "is the energy-bench CPU fallback."
    ),
    alternatives=(
        TextModelEnum.QWEN2_5_1_5B_INSTRUCT,
        EmbeddingModelEnum.EMBEDDING_GEMMA_300M,
    ),
)
"""CPU-only fallback recommendation ported from energy-bench."""


def _pick_device_and_vram(
    hardware: HardwareInfo,
    reserve_vram_bytes: int,
) -> tuple[str, int | None, int]:
    """Resolve active device, effective VRAM and total VRAM on CUDA.

    Args:
        hardware (HardwareInfo): Probed or injected hardware snapshot.
        reserve_vram_bytes (int): Desktop/OS margin subtracted on CUDA.

    Returns:
        tuple[str, int | None, int]: ``(device, effective_free, max_total)``.
    """
    if hardware.has_cuda and hardware.gpus:
        strongest = max(hardware.gpus, key=lambda gpu: gpu.vram_free_bytes)
        effective = max(0, strongest.vram_free_bytes - reserve_vram_bytes)
        return "cuda", effective, strongest.vram_total_bytes
    if hardware.has_mps:
        return "mps", None, 0
    return "cpu", None, 0


def _qualifies_for_16gb_tier(
    device: str,
    effective_vram_bytes: int | None,
    total_vram_bytes: int,
) -> bool:
    """Tell whether the host can hold the 16 GB energy-bench tier models."""
    if device != "cuda" or effective_vram_bytes is None:
        return False
    return (
        effective_vram_bytes >= ENERGY_BENCH_16GB_FREE_BYTES
        or total_vram_bytes >= ENERGY_BENCH_16GB_TOTAL_BYTES
    )


def recommend_model(
    task: TaskEnum,
    *,
    hardware: HardwareInfo | None = None,
    backend: ModelBackend = "ollama",
    prefer_accuracy: bool = False,
    reserve_vram_bytes: int = DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
) -> ModelRecommendation:
    """Recommend a model id and serving hints for ``task`` and ``backend``.

    Args:
        task (TaskEnum): Use case to optimize for.
        hardware (HardwareInfo | None): Optional hardware snapshot; defaults
            to :func:`~tempest_agents.genai.hardware.probe_hardware`.
        backend (ModelBackend): ``"ollama"`` (GGUF, default) or
            ``"transformers"`` (bitsandbytes ``int4``/``int8``).
        prefer_accuracy (bool): When ``True`` on ``ollama`` 16 GB, select the
            higher-accuracy tier even when it burns more energy.
        reserve_vram_bytes (int): CUDA VRAM headroom reserved for the
            desktop/OS. Defaults to
            :data:`~tempest_agents.genai.hardware.DEFAULT_DESKTOP_VRAM_MARGIN_BYTES`
            (4 GiB, matching the 3-5 GB desktop usage observed in
            energy-bench on WSL/Windows).

    Returns:
        ModelRecommendation: Chosen model id, serving hints, VRAM fit flag
        and rationale.

    Raises:
        ValueError: When ``backend`` is unknown or ``reserve_vram_bytes`` is
            negative.
    """
    if backend not in MODEL_BACKENDS:
        raise ValueError(
            f"unknown backend {backend!r}; expected one of {', '.join(MODEL_BACKENDS)}."
        )
    if reserve_vram_bytes < 0:
        raise ValueError("reserve_vram_bytes must be non-negative")

    hw = hardware or probe_hardware()
    device, effective_vram, total_vram = _pick_device_and_vram(
        hw,
        reserve_vram_bytes,
    )
    applied_reserve = reserve_vram_bytes if device == "cuda" else 0

    if not _qualifies_for_16gb_tier(device, effective_vram, total_vram):
        entry = ENERGY_BENCH_CPU_FALLBACK
        if task == TaskEnum.EXTRACT:
            entry = ENERGY_BENCH_OLLAMA_16GB_BALANCED[TaskEnum.EXTRACT]
        hints = entry.hints.model_copy(deep=True)
        if backend == "transformers" and device == "cpu":
            hints.quantization = None
            hints.notes = (
                "No qualifying GPU; on CPU prefer a GGUF build via "
                "OllamaGenerator rather than bitsandbytes int4."
            )
        reason = entry.reason
        if device == "cuda":
            reason = (
                "Available CUDA VRAM is below the 16 GB energy-bench tier "
                f"after reserving {applied_reserve / (1024**3):.1f} GiB; "
                f"falling back to {entry.model_id}."
            )
        return ModelRecommendation(
            task=task,
            backend=backend,
            model_id=entry.model_id,
            prefer_accuracy=prefer_accuracy,
            device=device,
            fits_vram=device != "cuda",
            effective_vram_bytes=effective_vram,
            reserved_vram_bytes=applied_reserve,
            hints=hints,
            reason=reason,
            alternatives=list(entry.alternatives),
        )

    if backend == "ollama":
        entry = (
            ENERGY_BENCH_OLLAMA_16GB_ACCURATE.get(task) if prefer_accuracy else None
        ) or ENERGY_BENCH_OLLAMA_16GB_BALANCED[task]
    else:
        entry = ENERGY_BENCH_TRANSFORMERS_16GB[task]

    return ModelRecommendation(
        task=task,
        backend=backend,
        model_id=entry.model_id,
        prefer_accuracy=prefer_accuracy,
        device=device,
        fits_vram=True,
        effective_vram_bytes=effective_vram,
        reserved_vram_bytes=applied_reserve,
        hints=entry.hints.model_copy(deep=True),
        reason=entry.reason,
        alternatives=list(entry.alternatives),
    )


__all__: list[str] = [
    "ENERGY_BENCH_16GB_FREE_BYTES",
    "ENERGY_BENCH_16GB_TOTAL_BYTES",
    "ENERGY_BENCH_CPU_FALLBACK",
    "ENERGY_BENCH_OLLAMA_16GB_ACCURATE",
    "ENERGY_BENCH_OLLAMA_16GB_BALANCED",
    "ENERGY_BENCH_RAG_EMBEDDERS",
    "ENERGY_BENCH_SOURCE",
    "ENERGY_BENCH_TRANSFORMERS_16GB",
    "MODEL_BACKENDS",
    "ModelBackend",
    "ModelRecommendation",
    "ServingHints",
    "TaskEnum",
    "recommend_model",
]
