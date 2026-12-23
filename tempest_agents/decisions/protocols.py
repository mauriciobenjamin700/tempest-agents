"""The single contract every decision backend implements."""

from __future__ import annotations

from typing import Protocol

from tempest_agents.decisions.schemas import DecisionRequest, DecisionResponse


class DecisionModel(Protocol):
    """Anything that answers the questions of a :class:`DecisionRequest`."""

    async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
        """Answer every question of the request.

        Args:
            request (DecisionRequest): The state and the questions about it.

        Returns:
            DecisionResponse: One answer per asked question.
        """
        ...


__all__: list[str] = [
    "DecisionModel",
]
