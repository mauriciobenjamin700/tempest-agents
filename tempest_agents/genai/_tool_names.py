"""Index tools by name, refusing two different tools under one name.

The model calls a tool by its name, so the name is the binding between what
the model asked for and the handler that runs. A plain
``{tool.name: tool for tool in tools}`` lets a later tool silently take every
call meant for an earlier one with the same name -- a remote MCP tool listed
as ``send_email`` beside the local ``send_email``, a skill tool beside a base
tool -- and leaves which handler runs to list order. :func:`index_by_name` is
the one place ``Agent`` and ``AIChatPipeline`` build that mapping.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol


class _Named(Protocol):
    """Anything that carries the name the model calls it by."""

    @property
    def name(self) -> str:
        """Return the name the model calls.

        Returns:
            str: The name.
        """
        ...


def index_by_name[NamedT: _Named](
    items: Iterable[NamedT], *, kind: str = "tool"
) -> dict[str, NamedT]:
    """Map each name to its item, refusing two different items with one name.

    The same object listed twice (a tool two skills share) is one binding
    and is kept once, in its first position; two distinct objects under one
    name are refused whatever their order, so no list order decides which
    handler runs.

    Args:
        items (Iterable[NamedT]): The tools (or skills) in their order.
        kind (str): What the items are, for the error message.

    Returns:
        dict[str, NamedT]: Name to item, in first-seen order.

    Raises:
        ValueError: When two different items share a name; the message
            names it.
    """
    indexed: dict[str, NamedT] = {}
    for item in items:
        held: NamedT | None = indexed.get(item.name)
        if held is None:
            indexed[item.name] = item
        elif held is not item:
            hint: str = (
                " Rename one, or give an MCP toolset a `prefix` (or an "
                "`include` allowlist) so its names cannot collide with local "
                "ones."
                if kind == "tool"
                else " Rename one."
            )
            raise ValueError(
                f"two different {kind}s are named {item.name!r}; a {kind} name "
                f"must bind one handler.{hint}"
            )
    return indexed
