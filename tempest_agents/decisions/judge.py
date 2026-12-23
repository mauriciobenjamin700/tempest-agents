"""Adapter from an already loaded ``system-one`` judge to :class:`DecisionModel`.

The models published for decisions come with one of two Python entry points:
``judge(request)``, as in FRIDA-Decisions ``OnnxJudge``, or
``system_one(state, questions)``, as in the laya and ``transformers``
models. Load the judge with whatever library its card asks for and hand the
object to :class:`JudgeDecisionModel`; this module imports none of them.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Protocol, cast

from pydantic import JsonValue

from tempest_agents.decisions.errors import DecisionBackendError
from tempest_agents.decisions.schemas import DecisionRequest, DecisionResponse


class SystemOneCallable(Protocol):
    """A judge called as ``system_one(state=..., questions=...)``."""

    def system_one(
        self,
        state: str | dict[str, JsonValue],
        questions: dict[str, JsonValue],
    ) -> object:
        """Answer the questions about a state.

        A judge that reads images also takes a ``media`` keyword, which is
        passed only when the request has images.

        Args:
            state (str | dict[str, JsonValue]): The state on the wire.
            questions (dict[str, JsonValue]): The questions on the wire.

        Returns:
            object: A mapping in the ``system-one`` response shape.
        """
        ...


class JudgeCallable(Protocol):
    """A judge called as ``judge(request)`` with the whole wire request."""

    def judge(self, request: dict[str, JsonValue], /) -> object:
        """Answer the questions of a request.

        Args:
            request (dict[str, JsonValue]): ``state``, ``questions`` and,
                when there are images, ``media``.

        Returns:
            object: A mapping in the ``system-one`` response shape.
        """
        ...


SystemOneJudge = SystemOneCallable | JudgeCallable
"""Either shape of judge."""


class JudgeDecisionModel:
    """A :class:`DecisionModel` backed by a judge already in memory.

    An object that has ``system_one`` is called that way; any other one is
    called through ``judge``. The call runs in a worker thread, so a judge
    that blocks on inference does not stall the event loop.
    """

    def __init__(self, judge: SystemOneJudge) -> None:
        """Keep the judge.

        Args:
            judge (SystemOneJudge): The loaded model.
        """
        self._judge: SystemOneJudge = judge

    async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
        """Ask the judge every question of the request.

        Args:
            request (DecisionRequest): The state and the questions about it.

        Returns:
            DecisionResponse: One answer per asked question.

        Raises:
            InvalidInputError: When an image cannot be read or recognized
                (or the class registered for ``INVALID_INPUT``).
            DecisionBackendError: When the judge raises, returns something
                that is not a mapping or returns an invalid answer.
        """
        return await asyncio.to_thread(self._decide, request)

    def _decide(self, request: DecisionRequest) -> DecisionResponse:
        """Serialize, call the judge and parse, all blocking.

        Args:
            request (DecisionRequest): The request.

        Returns:
            DecisionResponse: The parsed answers.

        Raises:
            InvalidInputError: When an image cannot be read or recognized.
            DecisionBackendError: When the judge or its answer fails.
        """
        wire = request.to_wire()
        try:
            result = self._call(wire)
        except Exception as exc:
            raise DecisionBackendError(f"the judge failed: {exc}") from exc
        if not isinstance(result, Mapping):
            raise DecisionBackendError(
                f"the judge returned {type(result).__name__}, not a mapping"
            )
        return DecisionResponse.from_wire(
            cast("dict[str, JsonValue]", dict(result)), request
        )

    def _call(self, wire: dict[str, JsonValue]) -> object:
        """Call whichever entry point the judge has.

        Args:
            wire (dict[str, JsonValue]): The serialized request.

        Returns:
            object: What the judge returned.
        """
        loaded: object = self._judge
        if not hasattr(loaded, "system_one"):
            return cast("JudgeCallable", loaded).judge(wire)
        judge = cast("SystemOneCallable", loaded)
        media: dict[str, JsonValue] = (
            {"media": wire["media"]} if "media" in wire else {}
        )
        return judge.system_one(
            state=cast("str | dict[str, JsonValue]", wire["state"]),
            questions=cast("dict[str, JsonValue]", wire["questions"]),
            **media,
        )


__all__: list[str] = [
    "JudgeCallable",
    "JudgeDecisionModel",
    "SystemOneCallable",
    "SystemOneJudge",
]
