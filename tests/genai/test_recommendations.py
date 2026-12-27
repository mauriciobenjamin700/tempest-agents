"""Tests for updated model catalogs, VRAM margin and energy-bench picks."""

from __future__ import annotations

import pytest

from tempest_agents.genai import (
    DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
    ENERGY_BENCH_CPU_FALLBACK,
    ENERGY_BENCH_OLLAMA_16GB_ACCURATE,
    ENERGY_BENCH_OLLAMA_16GB_BALANCED,
    ENERGY_BENCH_RAG_EMBEDDERS,
    ENERGY_BENCH_TRANSFORMERS_16GB,
    EmbeddingModelEnum,
    GPUInfo,
    HardwareInfo,
    ModelDtypeEnum,
    TaskEnum,
    TextModelEnum,
    can_run,
    recommend,
    recommend_model,
)


def _gpu_16gb(free_gb: float = 12.0, total_gb: float = 16.0) -> HardwareInfo:
    return HardwareInfo(
        cpu_cores=16,
        ram_total_bytes=32 * 1024**3,
        ram_available_bytes=20 * 1024**3,
        has_cuda=True,
        gpus=[
            GPUInfo(
                index=0,
                name="RTX 4070 Ti SUPER",
                vram_total_bytes=int(total_gb * 1024**3),
                vram_free_bytes=int(free_gb * 1024**3),
            )
        ],
    )


def _cpu_only() -> HardwareInfo:
    return HardwareInfo(
        cpu_cores=8,
        ram_total_bytes=16 * 1024**3,
        ram_available_bytes=12 * 1024**3,
    )


class TestCatalogUpdates:
    def test_text_model_enum_includes_energy_bench_winners(self) -> None:
        assert TextModelEnum.QWEN3_8B == "Qwen/Qwen3-8B"
        assert TextModelEnum.QWEN3_14B == "Qwen/Qwen3-14B"
        assert (
            TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507
            == "Qwen/Qwen3-30B-A3B-Instruct-2507"
        )
        assert (
            TextModelEnum.QWEN3_30B_A3B_THINKING_2507
            == "Qwen/Qwen3-30B-A3B-Thinking-2507"
        )
        assert TextModelEnum.GPT_OSS_20B == "openai/gpt-oss-20b"
        assert TextModelEnum.GEMMA_3_12B_IT == "google/gemma-3-12b-it"
        assert TextModelEnum.QWEN2_5_7B_INSTRUCT == "Qwen/Qwen2.5-7B-Instruct"

    def test_embedding_model_enum_includes_embeddinggemma(self) -> None:
        assert EmbeddingModelEnum.EMBEDDING_GEMMA_300M == "google/embeddinggemma-300m"
        assert EmbeddingModelEnum.EMBEDDING_GEMMA_300M in ENERGY_BENCH_RAG_EMBEDDERS


class TestEnergyBenchConstantsPinned:
    def test_balanced_ollama_16gb_table_matches_study(self) -> None:
        extract = ENERGY_BENCH_OLLAMA_16GB_BALANCED[TaskEnum.EXTRACT]
        assert extract.model_id == TextModelEnum.QWEN2_5_1_5B_INSTRUCT
        assert extract.hints.quantization == "Q4_K_M"
        assert extract.hints.accuracy == pytest.approx(0.967)
        assert extract.hints.energy_j_per_item == pytest.approx(29.0)

        knowledge = ENERGY_BENCH_OLLAMA_16GB_BALANCED[TaskEnum.KNOWLEDGE]
        assert knowledge.model_id == TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507
        assert knowledge.hints.quantization == "IQ3_XXS"
        assert knowledge.hints.slots == 4
        assert knowledge.hints.speculative_decoding is False
        assert knowledge.hints.accuracy == pytest.approx(0.800)
        assert knowledge.hints.energy_j_per_item == pytest.approx(14.0)

        math_entry = ENERGY_BENCH_OLLAMA_16GB_BALANCED[TaskEnum.MATH]
        assert math_entry.model_id == TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507
        assert math_entry.hints.slots == 4
        assert math_entry.hints.accuracy == pytest.approx(0.938)
        assert math_entry.hints.energy_j_per_item == pytest.approx(73.0)

        code = ENERGY_BENCH_OLLAMA_16GB_BALANCED[TaskEnum.CODE]
        assert code.model_id == TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507
        assert code.hints.slots == 4
        assert code.hints.thinking is False
        assert code.hints.accuracy == pytest.approx(0.925)
        assert code.hints.energy_j_per_item == pytest.approx(115.0)

        needle = ENERGY_BENCH_OLLAMA_16GB_BALANCED[TaskEnum.LONG_DOC_NEEDLE]
        assert needle.model_id == TextModelEnum.GPT_OSS_20B
        assert needle.hints.quantization == "MXFP4"
        assert needle.hints.effort == "low"
        assert needle.hints.max_context == 6144
        assert needle.hints.energy_j_per_item == pytest.approx(500.0)

        open_4k = ENERGY_BENCH_OLLAMA_16GB_BALANCED[TaskEnum.LONG_DOC_OPEN_4K]
        assert open_4k.model_id == TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507
        assert open_4k.hints.accuracy == pytest.approx(1.000)
        assert open_4k.hints.energy_j_per_item == pytest.approx(186.0)

        open_16k = ENERGY_BENCH_OLLAMA_16GB_BALANCED[TaskEnum.LONG_DOC_OPEN_16K]
        assert open_16k.model_id == TextModelEnum.GEMMA_3_12B_IT
        assert open_16k.hints.quantization == "Q4_K_M"
        assert open_16k.hints.speculative_decoding is True
        assert open_16k.hints.accuracy == pytest.approx(0.800)
        assert open_16k.hints.energy_j_per_item == pytest.approx(999.0)

    def test_high_accuracy_ollama_16gb_overrides_match_study(self) -> None:
        extract = ENERGY_BENCH_OLLAMA_16GB_ACCURATE[TaskEnum.EXTRACT]
        assert extract.model_id == TextModelEnum.QWEN3_8B
        assert extract.hints.accuracy == pytest.approx(1.000)
        assert extract.hints.energy_j_per_item == pytest.approx(31.0)

        knowledge = ENERGY_BENCH_OLLAMA_16GB_ACCURATE[TaskEnum.KNOWLEDGE]
        assert knowledge.model_id == TextModelEnum.GPT_OSS_20B
        assert knowledge.hints.effort == "low"
        assert knowledge.hints.slots == 4
        assert knowledge.hints.max_context == 4608
        assert knowledge.hints.accuracy == pytest.approx(0.827)
        assert knowledge.hints.energy_j_per_item == pytest.approx(65.0)

        math_entry = ENERGY_BENCH_OLLAMA_16GB_ACCURATE[TaskEnum.MATH]
        assert math_entry.model_id == TextModelEnum.QWEN3_30B_A3B_THINKING_2507
        assert math_entry.hints.thinking is True
        assert math_entry.hints.thinking_budget_tokens == 1024
        assert math_entry.hints.accuracy == pytest.approx(0.975)
        assert math_entry.hints.energy_j_per_item == pytest.approx(462.0)

        code = ENERGY_BENCH_OLLAMA_16GB_ACCURATE[TaskEnum.CODE]
        assert code.model_id == TextModelEnum.GPT_OSS_20B
        assert code.hints.effort == "medium"
        assert code.hints.accuracy == pytest.approx(0.963)
        assert code.hints.energy_j_per_item == pytest.approx(877.0)

    def test_every_task_has_both_backends_covered(self) -> None:
        for task in TaskEnum:
            assert task in ENERGY_BENCH_OLLAMA_16GB_BALANCED
            assert task in ENERGY_BENCH_TRANSFORMERS_16GB
        assert ENERGY_BENCH_CPU_FALLBACK.model_id == TextModelEnum.QWEN2_5_3B_INSTRUCT
        assert ENERGY_BENCH_CPU_FALLBACK.hints.cpu_threads == 4


class TestRecommendModel:
    def test_ollama_balanced_and_accurate(self) -> None:
        hw = _gpu_16gb()
        balanced = recommend_model(TaskEnum.CODE, hardware=hw, backend="ollama")
        assert balanced.model_id == TextModelEnum.QWEN3_30B_A3B_INSTRUCT_2507
        assert balanced.hints.slots == 4
        assert balanced.hints.kv_cache == "q8_0"
        assert balanced.hints.flash_attention is True
        assert balanced.fits_vram is True

        accurate = recommend_model(
            TaskEnum.CODE,
            hardware=hw,
            backend="ollama",
            prefer_accuracy=True,
        )
        assert accurate.model_id == TextModelEnum.GPT_OSS_20B
        assert accurate.hints.effort == "medium"

    def test_transformers_caps_at_qwen3_14b_on_16gb(self) -> None:
        hw = _gpu_16gb()
        rec = recommend_model(TaskEnum.CODE, hardware=hw, backend="transformers")
        assert rec.model_id == TextModelEnum.QWEN3_14B
        assert rec.hints.quantization == "int4"
        assert rec.backend == "transformers"

    def test_cpu_fallback_uses_qwen2_5_3b(self) -> None:
        rec = recommend_model(
            TaskEnum.LONG_DOC_RAG,
            hardware=_cpu_only(),
            backend="ollama",
        )
        assert rec.device == "cpu"
        assert rec.model_id == TextModelEnum.QWEN2_5_3B_INSTRUCT
        assert rec.hints.cpu_threads == 4

    def test_small_gpu_falls_back_when_margin_leaves_too_little_vram(self) -> None:
        small = _gpu_16gb(free_gb=6.0, total_gb=8.0)
        rec = recommend_model(TaskEnum.KNOWLEDGE, hardware=small, backend="ollama")
        assert rec.device == "cuda"
        assert rec.fits_vram is False
        assert rec.model_id == TextModelEnum.QWEN2_5_3B_INSTRUCT
        assert rec.reserved_vram_bytes == DEFAULT_DESKTOP_VRAM_MARGIN_BYTES

    def test_rejects_invalid_backend_and_negative_margin(self) -> None:
        with pytest.raises(ValueError, match="unknown backend"):
            recommend_model(
                TaskEnum.CODE,
                hardware=_cpu_only(),
                backend="vllm",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="non-negative"):
            recommend_model(
                TaskEnum.CODE,
                hardware=_cpu_only(),
                reserve_vram_bytes=-1,
            )


class TestReserveVramMargin:
    def test_can_run_and_recommend_subtract_desktop_margin(self) -> None:
        hw = _gpu_16gb(free_gb=13.0, total_gb=16.0)
        without_margin = can_run(
            num_params=14_000_000_000,
            dtype=ModelDtypeEnum.INT4,
            hardware=hw,
            reserve_vram_bytes=0,
        )
        with_margin = can_run(
            num_params=14_000_000_000,
            dtype=ModelDtypeEnum.INT4,
            hardware=hw,
            reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
        )
        assert without_margin.fits is True
        assert with_margin.fits is False
        assert "reserved" in with_margin.reason

        rec = recommend(
            num_params=14_000_000_000,
            hardware=hw,
            reserve_vram_bytes=DEFAULT_DESKTOP_VRAM_MARGIN_BYTES,
        )
        assert rec.fits is False

    def test_negative_reserve_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            can_run(
                num_params=1_000_000_000,
                hardware=_cpu_only(),
                reserve_vram_bytes=-10,
            )
