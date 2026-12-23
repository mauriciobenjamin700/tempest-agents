"""Decision models from the Hugging Face Hub, run in this process by transformers.

The models published for decisions answer through a ``system_one`` method
that their own repository code defines, so loading one usually means
``trust_remote_code=True``: the Python files of the repository run here. The
loader narrows that to code someone can review once and trust afterwards:

- ``revision`` must be a full 40-hex commit hash. A branch or a tag can move
  after the review; a commit cannot. It is checked before any download.
- ``config.json`` is read at that commit first. Remote code is trusted only
  when its ``auto_map`` asks for it, and every ``auto_map`` entry must live in
  the same repository: an entry such as ``"other/repo--modeling.Class"`` would
  run code from a repository the hash does not pin.
- The same commit is passed as ``revision`` and ``code_revision``, so config,
  code and weights come from one snapshot.
- Weights load with ``use_safetensors=True``; a repository without a
  ``.safetensors`` file is refused. A remote-code loader may ignore
  ``use_safetensors`` (the Decision 2.0 loader drops it and reads its weights
  itself), so the guard is the file list at the pinned commit: a repository
  with remote code that also ships a pickle-based weight file (``.bin``,
  ``.pt``, ``.pth``, ``.pkl``, ``.ckpt``) is refused.

None of this replaces reading the remote code at that commit before pinning
it. ``torch``, ``transformers`` and ``huggingface_hub`` come from the
``decision-local`` extra and are imported only when a model is loaded.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Self, cast

from pydantic import JsonValue
from tempest_common.errors import ErrorKindEnum, make_error

from tempest_agents.decisions.errors import DecisionBackendError
from tempest_agents.decisions.judge import JudgeDecisionModel, SystemOneCallable

if TYPE_CHECKING:
    from tempest_agents.decisions.schemas import DecisionRequest, DecisionResponse

_COMMIT = re.compile(r"[0-9a-f]{40}")
_PICKLE_SUFFIXES: tuple[str, ...] = (".bin", ".pt", ".pth", ".pkl", ".ckpt")


def _invalid(message: str, code: str) -> BaseException:
    """Build the input error raised for a model the loader refuses.

    Args:
        message (str): What is wrong.
        code (str): The machine-readable code.

    Returns:
        BaseException: ``INVALID_INPUT`` with ``code``.
    """
    return make_error(ErrorKindEnum.INVALID_INPUT, message, code=code)


def _check_revision(revision: str) -> None:
    """Refuse anything that is not a full lowercase commit hash.

    Args:
        revision (str): The revision asked for.

    Raises:
        InvalidInputError: When it is a branch, a tag or a short hash (or the
            class registered for ``INVALID_INPUT``).
    """
    if _COMMIT.fullmatch(revision) is None:
        raise _invalid(
            f"revision must be a 40-hex lowercase commit hash, got {revision!r}; "
            "a branch or a tag can move after the code was reviewed",
            "DECISION_REVISION",
        )


def _auto_map_references(auto_map: object) -> list[str]:
    """List the class references of an ``auto_map``.

    Args:
        auto_map (object): The ``auto_map`` value of ``config.json``.

    Returns:
        list[str]: Every reference, entries of list values included.

    Raises:
        InvalidInputError: When the value does not have the shape
            transformers reads (or the class registered for
            ``INVALID_INPUT``).
    """
    if not isinstance(auto_map, Mapping):
        raise _invalid("config.json auto_map is not an object", "DECISION_REMOTE_CODE")
    references: list[str] = []
    for value in auto_map.values():
        entries = value if isinstance(value, list) else [value]
        for entry in entries:
            if entry is None and isinstance(value, list):
                continue
            if not isinstance(entry, str):
                raise _invalid(
                    f"config.json auto_map has a non-text entry: {entry!r}",
                    "DECISION_REMOTE_CODE",
                )
            references.append(entry)
    return references


def _needs_remote_code(config: Mapping[str, object], repo_id: str) -> bool:
    """Say whether the model runs repository code, refusing code from elsewhere.

    Args:
        config (Mapping[str, object]): The parsed ``config.json``.
        repo_id (str): The repository being loaded.

    Returns:
        bool: ``True`` when ``config.json`` has an ``auto_map``.

    Raises:
        InvalidInputError: When an ``auto_map`` entry names another
            repository, or the ``auto_map`` is malformed (or the class
            registered for ``INVALID_INPUT``).
    """
    if "auto_map" not in config:
        return False
    for reference in _auto_map_references(config["auto_map"]):
        if "--" in reference and reference.split("--", 1)[0] != repo_id:
            raise _invalid(
                f"auto_map entry {reference!r} loads code from another repository, "
                f"which the commit of {repo_id} does not pin",
                "DECISION_REMOTE_CODE",
            )
    return True


def _check_weights(files: list[str], *, remote_code: bool) -> None:
    """Require safetensors weights, and only those when remote code loads them.

    Args:
        files (list[str]): The repository files at the pinned commit.
        remote_code (bool): Whether the repository code will run.

    Raises:
        InvalidInputError: When there is no ``.safetensors`` file, or remote
            code sits next to a pickle-based weight file (or the class
            registered for ``INVALID_INPUT``).
    """
    if not any(name.endswith(".safetensors") for name in files):
        raise _invalid(
            "the repository has no .safetensors weights; pickle-based weights "
            "are never loaded",
            "DECISION_WEIGHTS",
        )
    pickled = sorted(name for name in files if name.endswith(_PICKLE_SUFFIXES))
    if remote_code and pickled:
        raise _invalid(
            f"the repository runs its own code and ships pickle-based weights "
            f"{pickled}, which that code could load instead of safetensors",
            "DECISION_WEIGHTS",
        )


def _fetch(repo_id: str, revision: str) -> tuple[dict[str, object], list[str]]:
    """Read ``config.json`` and the file list at the pinned commit.

    Args:
        repo_id (str): The repository.
        revision (str): The commit hash.

    Returns:
        tuple[dict[str, object], list[str]]: The parsed config and the
        repository files.

    Raises:
        DecisionBackendError: When the hub cannot serve it or it is not a
            JSON object.
    """
    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError

    try:
        path = huggingface_hub.hf_hub_download(
            repo_id, "config.json", revision=revision
        )
        files = huggingface_hub.list_repo_files(repo_id, revision=revision)
    except (OSError, EntryNotFoundError) as exc:
        raise DecisionBackendError(
            f"cannot read {repo_id}@{revision} from the hub: {exc}"
        ) from exc
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DecisionBackendError(
            f"config.json of {repo_id}@{revision} is unreadable: {exc}"
        ) from exc
    if not isinstance(config, dict):
        raise DecisionBackendError(
            f"config.json of {repo_id}@{revision} is not an object"
        )
    return config, list(files)


class TransformersDecisionModel:
    """A Hugging Face decision model loaded in this process.

    Build it with :meth:`from_pretrained`. Each instance answers one request
    at a time: the model is not assumed to be thread-safe, so concurrent
    ``decide`` calls wait on a lock, and the blocking inference runs in a
    worker thread.
    """

    def __init__(self, model: SystemOneCallable) -> None:
        """Wrap a model already loaded.

        Args:
            model (SystemOneCallable): An object with ``system_one``.
        """
        self._judge: JudgeDecisionModel = JudgeDecisionModel(model)
        self._lock: asyncio.Lock = asyncio.Lock()

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        revision: str,
        device: str = "cpu",
        dtype: str | None = None,
    ) -> Self:
        """Load a decision model pinned to one commit of a Hub repository.

        Blocking: it downloads and loads weights. Call it at startup, or
        through ``asyncio.to_thread`` from async code.

        Args:
            repo_id (str): The repository, such as
                ``"vllm-sr/Decision-2.0-Kai-0.6B"``.
            revision (str): The 40-hex commit hash whose code was reviewed.
            device (str): Passed as ``device_map``.
            dtype (str | None): Passed as ``dtype`` when given. A
                remote-code model may fix its own numerics and accept only
                ``None`` or ``"auto"`` (``vllm-sr/Decision-2.0-Kai-0.6B``
                does); another value then fails inside its loader and comes
                back as :class:`DecisionBackendError`.

        Returns:
            Self: The loaded model.

        Raises:
            InvalidInputError: When the revision is not a commit hash, an
                ``auto_map`` entry names another repository, the weights are
                not safetensors, or the model has no ``system_one`` (or the
                class registered for ``INVALID_INPUT``).
            DecisionBackendError: When the hub or transformers fails to
                fetch or load the model.
        """
        _check_revision(revision)
        config, files = _fetch(repo_id, revision)
        remote_code = _needs_remote_code(config, repo_id)
        _check_weights(files, remote_code=remote_code)
        model = _load(
            repo_id, revision, remote_code=remote_code, device=device, dtype=dtype
        )
        if not callable(getattr(model, "system_one", None)):
            raise _invalid(
                f"{repo_id} loads as {type(model).__name__}, which has no "
                "system_one method",
                "DECISION_MODEL",
            )
        return cls(cast("SystemOneCallable", model))

    async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
        """Ask the model every question of the request.

        Args:
            request (DecisionRequest): The state and the questions about it.

        Returns:
            DecisionResponse: One answer per asked question.

        Raises:
            InvalidInputError: When an image cannot be read (or the class
                registered for ``INVALID_INPUT``).
            DecisionBackendError: When the model raises or returns an
                invalid answer.
        """
        async with self._lock:
            return await self._judge.decide(request)


def _load(
    repo_id: str,
    revision: str,
    *,
    remote_code: bool,
    device: str,
    dtype: str | None,
) -> object:
    """Load the model through ``transformers.AutoModel``.

    Args:
        repo_id (str): The repository.
        revision (str): The commit hash, for config, code and weights.
        remote_code (bool): Whether to trust the repository code.
        device (str): The ``device_map``.
        dtype (str | None): The ``dtype``, omitted when ``None``.

    Returns:
        object: The loaded model.

    Raises:
        DecisionBackendError: When the hub or the loader fails.
    """
    import transformers
    from huggingface_hub.errors import EntryNotFoundError

    options: dict[str, JsonValue] = {
        "revision": revision,
        "code_revision": revision,
        "trust_remote_code": remote_code,
        "use_safetensors": True,
        "device_map": device,
    }
    if dtype is not None:
        options["dtype"] = dtype
    loader: Callable[..., object] = transformers.AutoModel.from_pretrained
    try:
        model = loader(repo_id, **options)
    except (OSError, ValueError, ImportError, RuntimeError, EntryNotFoundError) as exc:
        raise DecisionBackendError(f"cannot load {repo_id}@{revision}: {exc}") from exc
    return model


__all__: list[str] = [
    "TransformersDecisionModel",
]
