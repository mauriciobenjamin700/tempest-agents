"""Tests for the in-process transformers decision backend, without network."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import cast

import huggingface_hub
import pytest
import transformers
from pydantic import JsonValue
from tempest_common.errors import InvalidInputError

from tempest_agents.decisions import (
    DecisionBackendError,
    DecisionModel,
    DecisionRequest,
    NoulAnswer,
    NoulQuestion,
    TransformersDecisionModel,
)

REPO: str = "acme/decider"
SHA: str = "cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b"
PAYLOAD: dict[str, JsonValue] = {"answers": {"spam": {"noul": 0.9}}, "model": "fake"}
SAFE_FILES: list[str] = ["config.json", "model.safetensors", "modeling_decider.py"]
SAME_REPO_MAP: dict[str, JsonValue] = {
    "AutoConfig": "configuration_decider.DeciderConfig",
    "AutoModel": "modeling_decider.DeciderModel",
}


class SystemOneFake:
    """A loaded model exposing ``system_one``."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay: float = delay
        self.active: int = 0
        self.most_active: int = 0
        self.guard: threading.Lock = threading.Lock()

    def system_one(
        self,
        state: str | dict[str, JsonValue],
        questions: dict[str, JsonValue],
    ) -> object:
        with self.guard:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        time.sleep(self.delay)
        with self.guard:
            self.active -= 1
        return PAYLOAD


class Hub:
    """Records hub calls and serves a fake ``config.json``."""

    def __init__(
        self,
        tmp_path: Path,
        config: dict[str, JsonValue],
        files: list[str] | None = None,
        served: str = SHA,
    ) -> None:
        folder = tmp_path / "snapshots" / served
        folder.mkdir(parents=True)
        self.path: Path = folder / "config.json"
        self.path.write_text(json.dumps(config), encoding="utf-8")
        self.files: list[str] = SAFE_FILES if files is None else files
        self.downloads: list[tuple[str, str, str | None]] = []
        self.listings: list[tuple[str, str | None]] = []

    def hf_hub_download(
        self, repo_id: str, filename: str, *, revision: str | None = None
    ) -> str:
        self.downloads.append((repo_id, filename, revision))
        return str(self.path)

    def list_repo_files(
        self, repo_id: str, *, revision: str | None = None
    ) -> list[str]:
        self.listings.append((repo_id, revision))
        return self.files


class Loader:
    """Stands in for ``transformers.AutoModel.from_pretrained``."""

    def __init__(
        self, result: object | None = None, error: Exception | None = None
    ) -> None:
        self.result: object = SystemOneFake() if result is None else result
        self.error: Exception | None = error
        self.calls: list[tuple[str, dict[str, object]]] = []

    def __call__(self, repo_id: str, **kwargs: object) -> object:
        self.calls.append((repo_id, kwargs))
        if self.error is not None:
            raise self.error
        return self.result


def _install(
    monkeypatch: pytest.MonkeyPatch, hub: Hub, loader: Loader | None = None
) -> Loader:
    """Patch the hub and the loader with fakes.

    Args:
        monkeypatch (pytest.MonkeyPatch): The fixture.
        hub (Hub): The fake hub.
        loader (Loader | None): The fake loader; a fresh one when ``None``.

    Returns:
        Loader: The loader in place.
    """
    active = Loader() if loader is None else loader
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub.hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", hub.list_repo_files)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", active)
    return active


def _request() -> DecisionRequest:
    return DecisionRequest(
        state="Buy now!!!", questions={"spam": NoulQuestion(instructions="Spam?")}
    )


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> object:
        raise AssertionError("the hub was called")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", refuse)
    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", refuse)


@pytest.mark.parametrize(
    "revision",
    [
        "main",
        "v1.0",
        SHA[:7],
        SHA[:39],
        SHA + "0",
        SHA.upper(),
        "g" * 40,
        "",
    ],
)
def test_branch_revision_refused(
    monkeypatch: pytest.MonkeyPatch, revision: str
) -> None:
    _forbid_network(monkeypatch)
    with pytest.raises(InvalidInputError, match="40"):
        TransformersDecisionModel.from_pretrained(REPO, revision=revision)


@pytest.mark.parametrize(
    "auto_map",
    [
        {"AutoModel": "other/repo--modeling.Decision"},
        {"AutoConfig": "configuration.C", "AutoModel": "other/repo--modeling.M"},
        {"AutoTokenizer": ["other/repo--tok.Slow", None]},
        {"AutoModel": "acme/decider-evil--modeling.M"},
    ],
)
def test_cross_repo_auto_map_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    auto_map: dict[str, JsonValue],
) -> None:
    hub = Hub(tmp_path, {"auto_map": auto_map})
    loader = _install(monkeypatch, hub)
    with pytest.raises(InvalidInputError, match="other repository"):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert hub.downloads == [(REPO, "config.json", SHA)]
    assert loader.calls == []


@pytest.mark.parametrize("auto_map", [["modeling.M"], {"AutoModel": 3}, "x"])
def test_malformed_auto_map_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, auto_map: JsonValue
) -> None:
    loader = _install(monkeypatch, Hub(tmp_path, {"auto_map": auto_map}))
    with pytest.raises(InvalidInputError, match="auto_map"):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert loader.calls == []


async def test_same_repo_auto_map_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = Hub(tmp_path, {"auto_map": SAME_REPO_MAP})
    loader = _install(monkeypatch, hub)
    model: DecisionModel = TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert loader.calls == [
        (
            REPO,
            {
                "revision": SHA,
                "code_revision": SHA,
                "trust_remote_code": True,
                "use_safetensors": True,
                "device_map": "cpu",
            },
        )
    ]
    assert hub.listings == [(REPO, SHA)]
    response = await model.decide(_request())
    assert response.answers["spam"] == NoulAnswer(noul=0.9)


def test_same_repo_prefixed_auto_map_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    auto_map: dict[str, JsonValue] = {"AutoModel": f"{REPO}--modeling_decider.M"}
    loader = _install(monkeypatch, Hub(tmp_path, {"auto_map": auto_map}))
    TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert loader.calls[0][1]["trust_remote_code"] is True


def test_no_auto_map_loads_without_remote_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = Hub(tmp_path, {"model_type": "bert"}, ["config.json", "model.safetensors"])
    loader = _install(monkeypatch, hub)
    TransformersDecisionModel.from_pretrained(
        REPO, revision=SHA, device="cuda:1", dtype="bfloat16"
    )
    assert loader.calls[0][1] == {
        "revision": SHA,
        "code_revision": SHA,
        "trust_remote_code": False,
        "use_safetensors": True,
        "device_map": "cuda:1",
        "dtype": "bfloat16",
    }


@pytest.mark.parametrize(
    "files",
    [
        ["config.json", "pytorch_model.bin"],
        ["config.json", "README.md"],
    ],
)
def test_repo_without_safetensors_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, files: list[str]
) -> None:
    loader = _install(monkeypatch, Hub(tmp_path, {"model_type": "bert"}, files))
    with pytest.raises(InvalidInputError, match="safetensors"):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert loader.calls == []


@pytest.mark.parametrize(
    "extra", ["pytorch_model.bin", "backbone/weights.pt", "head.pkl", "x.ckpt"]
)
def test_remote_code_with_pickle_weights_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, extra: str
) -> None:
    hub = Hub(tmp_path, {"auto_map": SAME_REPO_MAP}, [*SAFE_FILES, extra])
    loader = _install(monkeypatch, hub)
    with pytest.raises(InvalidInputError, match="pickle"):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert loader.calls == []


def test_model_without_system_one_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = Hub(tmp_path, {"auto_map": SAME_REPO_MAP})
    _install(monkeypatch, hub, Loader(result=object()))
    with pytest.raises(InvalidInputError, match="system_one"):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)


def test_hub_failure_becomes_backend_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = Hub(tmp_path, {})

    def offline(repo_id: str, filename: str, *, revision: str | None = None) -> str:
        raise huggingface_hub.errors.LocalEntryNotFoundError("offline")

    _install(monkeypatch, hub)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(DecisionBackendError, match="acme/decider"):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)


def test_unreadable_config_becomes_backend_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = Hub(tmp_path, {})
    hub.path.write_text("{not json", encoding="utf-8")
    _install(monkeypatch, hub)
    with pytest.raises(DecisionBackendError, match=r"config\.json"):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)


@pytest.mark.parametrize("error", [ValueError("bad manifest"), ImportError("x")])
def test_load_failure_becomes_backend_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: Exception
) -> None:
    hub = Hub(tmp_path, {"auto_map": SAME_REPO_MAP})
    _install(monkeypatch, hub, Loader(error=error))
    with pytest.raises(DecisionBackendError, match=str(error)) as caught:
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert caught.value.__cause__ is error


def _transport_error(message: str) -> Exception:
    """Build the transport error of the HTTP library the hub uses.

    Args:
        message (str): The error text.

    Returns:
        Exception: An instance of the library's ``HTTPError`` subclass for a
        failed read, as ``http_get`` re-raises it after its retries.
    """
    from huggingface_hub.errors import HfHubHTTPError

    base = next(
        cls
        for cls in HfHubHTTPError.__mro__
        if cls.__name__ == "HTTPError" and not issubclass(cls, OSError)
    )
    library = sys.modules[base.__module__]
    return cast("Exception", library.ReadError(message))


@pytest.mark.parametrize("kind", ["os", "transport"])
def test_hub_failure_while_loading_becomes_backend_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    error = OSError("gone") if kind == "os" else _transport_error("read reset")
    hub = Hub(tmp_path, {"auto_map": SAME_REPO_MAP})
    _install(monkeypatch, hub, Loader(error=error))
    with pytest.raises(DecisionBackendError, match=str(error)) as caught:
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert caught.value.__cause__ is None


def test_programming_error_while_loading_propagates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = Hub(tmp_path, {"auto_map": SAME_REPO_MAP})
    _install(monkeypatch, hub, Loader(error=TypeError("bad keyword")))
    with pytest.raises(TypeError, match="bad keyword"):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)


def test_transport_failure_becomes_backend_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from huggingface_hub.errors import HfHubHTTPError

    transport = next(
        base
        for base in HfHubHTTPError.__mro__
        if base.__name__ == "HTTPError" and not issubclass(base, OSError)
    )
    hub = Hub(tmp_path, {})

    def unreachable(repo_id: str, *, revision: str | None = None) -> list[str]:
        raise transport("connection reset")

    _install(monkeypatch, hub)
    monkeypatch.setattr(huggingface_hub, "list_repo_files", unreachable)
    with pytest.raises(DecisionBackendError, match="connection reset") as caught:
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert caught.value.__cause__ is None


def test_malformed_repo_id_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from huggingface_hub.errors import HFValidationError

    hub = Hub(tmp_path, {})

    def invalid(repo_id: str, filename: str, *, revision: str | None = None) -> str:
        raise HFValidationError("Repo id must use alphanumeric chars")

    loader = _install(monkeypatch, hub)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", invalid)
    with pytest.raises(InvalidInputError, match="repo_id") as caught:
        TransformersDecisionModel.from_pretrained("bad repo!!", revision=SHA)
    assert caught.value.code == "DECISION_REPO"
    assert loader.calls == []


def test_served_commit_must_be_the_pinned_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = Hub(tmp_path, {}, served="f" * 40)
    loader = _install(monkeypatch, hub)
    with pytest.raises(DecisionBackendError, match="f" * 40):
        TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    assert loader.calls == []


async def test_cancelled_call_still_blocks_the_next_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = SystemOneFake(delay=0.3)
    _install(monkeypatch, Hub(tmp_path, {}), Loader(result=fake))
    model = TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    first = asyncio.create_task(model.decide(_request()))
    await asyncio.sleep(0.05)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    await model.decide(_request())
    assert fake.most_active == 1


async def test_one_call_at_a_time_per_instance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = SystemOneFake(delay=0.05)
    _install(monkeypatch, Hub(tmp_path, {}), Loader(result=fake))
    model = TransformersDecisionModel.from_pretrained(REPO, revision=SHA)
    await asyncio.gather(*(model.decide(_request()) for _ in range(4)))
    assert fake.most_active == 1


def test_import_does_not_load_heavy_dependencies() -> None:
    code = (
        "import sys\n"
        "import tempest_agents.decisions as d\n"
        "d.TransformersDecisionModel\n"
        "heavy = {'torch', 'transformers', 'huggingface_hub', 'safetensors'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"
