"""How :class:`OnnxEmbedder` builds its ONNX Runtime session.

ONNX Runtime drops a provider it cannot load and goes on with another, so
the embedder has to read back what the session got. The runtime is replaced
only where the host decides the outcome (which providers exist); the rest
opens a real one-node graph.
"""

from __future__ import annotations

import base64
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from tempest_agents.genai import OnnxEmbedder
from tempest_agents.genai import onnx_embed as onnx_module

CPU: str = "CPUExecutionProvider"
CUDA: str = "CUDAExecutionProvider"

RELU_GRAPH: bytes = base64.b64decode(
    "CAk6OwoMCgF4EgF5IgRSZWx1EgFwWhMKAXgSDgoMCAESCAoCCAEKAggB"
    "YhMKAXkSDgoMCAESCAoCCAEKAggBQgQKABAR"
)
"""A serialized ONNX model with a single ``Relu`` node, opset 17."""


@pytest.fixture
def model_files(tmp_path: Path) -> tuple[str, str]:
    """Write the one-node graph and a two-word tokenizer.

    Args:
        tmp_path (Path): Test directory.

    Returns:
        tuple[str, str]: Paths of the model and of the ``tokenizer.json``.
    """
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    model = tmp_path / "model.onnx"
    model.write_bytes(RELU_GRAPH)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(
        json.dumps(
            {
                "version": "1.0",
                "added_tokens": [],
                "model": {
                    "type": "WordLevel",
                    "vocab": {"[PAD]": 0, "[UNK]": 1},
                    "unk_token": "[UNK]",
                },
            }
        ),
        encoding="utf-8",
    )
    return str(model), str(tokenizer)


class _Session:
    """Session stand-in that reports a fixed provider list."""

    def __init__(self, providers: list[str]) -> None:
        self._providers: list[str] = providers

    def get_providers(self) -> list[str]:
        return self._providers


@pytest.fixture
def assigned(
    monkeypatch: pytest.MonkeyPatch, model_files: tuple[str, str]
) -> list[str]:
    """Replace ONNX Runtime by one that assigns the returned list.

    Args:
        monkeypatch (pytest.MonkeyPatch): Restores the runtime afterwards.
        model_files (tuple[str, str]): Requested so the extra is present.

    Returns:
        list[str]: Providers the next session gets; mutate to change them.
    """
    from tokenizers import Tokenizer

    got: list[str] = [CPU]

    class _Runtime:
        def InferenceSession(self, path: str, **kwargs: Any) -> _Session:  # noqa: N802
            return _Session(got)

    monkeypatch.setattr(onnx_module, "_require_onnx", lambda: (_Runtime(), Tokenizer))
    return got


class TestProviders:
    @pytest.mark.parametrize("requested", [[CUDA], [CUDA, CPU]])
    def test_dropped_provider_is_an_error(
        self,
        requested: list[str],
        assigned: list[str],
        model_files: tuple[str, str],
    ) -> None:
        model, tokenizer = model_files
        emb = OnnxEmbedder(model, tokenizer=tokenizer, providers=requested)

        with pytest.raises(RuntimeError, match=f"{CUDA}.*{CPU}"):
            emb.load()
        assert emb.is_loaded is False

    def test_fallback_is_allowed_on_request_and_logged(
        self,
        assigned: list[str],
        model_files: tuple[str, str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        model, tokenizer = model_files
        emb = OnnxEmbedder(
            model,
            tokenizer=tokenizer,
            providers=[CUDA],
            allow_provider_fallback=True,
        )

        with caplog.at_level(logging.WARNING):
            emb.load()

        assert emb.active_providers == [CPU]
        assert CUDA in caplog.text

    def test_assigned_provider_loads(
        self, assigned: list[str], model_files: tuple[str, str]
    ) -> None:
        assigned[:] = [CUDA, CPU]
        model, tokenizer = model_files
        emb = OnnxEmbedder(model, tokenizer=tokenizer, providers=[CUDA])
        emb.load()
        assert emb.active_providers == [CUDA, CPU]

    @pytest.mark.parametrize("requested", [None, [CPU]])
    def test_cpu_and_default_load_on_the_real_runtime(
        self, requested: list[str] | None, model_files: tuple[str, str]
    ) -> None:
        model, tokenizer = model_files
        emb = OnnxEmbedder(model, tokenizer=tokenizer, providers=requested)
        assert emb.active_providers == []
        emb.load()
        assert CPU in emb.active_providers
        emb.unload()
        assert emb.active_providers == []


class TestThreads:
    def test_values_reach_the_real_session(self, model_files: tuple[str, str]) -> None:
        import onnxruntime

        model, tokenizer = model_files
        emb = OnnxEmbedder(
            model, tokenizer=tokenizer, intra_op_threads=3, inter_op_threads=2
        )
        emb.load()
        options = emb._session.get_session_options()
        assert options.intra_op_num_threads == 3
        assert options.inter_op_num_threads == 2
        assert options.execution_mode == onnxruntime.ExecutionMode.ORT_PARALLEL

    def test_intra_op_alone_keeps_sequential_execution(
        self, model_files: tuple[str, str]
    ) -> None:
        import onnxruntime

        model, tokenizer = model_files
        emb = OnnxEmbedder(model, tokenizer=tokenizer, intra_op_threads=1)
        emb.load()
        options = emb._session.get_session_options()
        assert options.intra_op_num_threads == 1
        assert options.execution_mode == onnxruntime.ExecutionMode.ORT_SEQUENTIAL

    def test_default_leaves_the_runtime_options_alone(
        self, model_files: tuple[str, str]
    ) -> None:
        import onnxruntime

        model, tokenizer = model_files
        emb = OnnxEmbedder(model, tokenizer=tokenizer)
        emb.load()
        options = emb._session.get_session_options()
        default = onnxruntime.SessionOptions()
        assert options.intra_op_num_threads == default.intra_op_num_threads
        assert options.inter_op_num_threads == default.inter_op_num_threads

    @pytest.mark.parametrize("name", ["intra_op_threads", "inter_op_threads"])
    def test_non_positive_is_refused(self, name: str) -> None:
        options: dict[str, Any] = {name: 0}
        with pytest.raises(ValueError, match=name):
            OnnxEmbedder("m.onnx", tokenizer="t.json", **options)
