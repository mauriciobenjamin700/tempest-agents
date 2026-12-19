"""Agent tool that looks names up in a known list.

:func:`name_search_tool` searches any name index the service built: a
:class:`~tempest_common.text.FuzzyIndex` (spelling), a
:class:`~tempest_agents.genai.rag.SemanticNameIndex` (meaning) or a
:class:`~tempest_agents.genai.rag.HybridNameIndex` (both). It returns plain
text the model reads, one match per line, and tells the model when nothing
matched instead of returning an empty string.

The municipality tool (``municipality_search_tool``) needs the offline
Brazilian gazetteer of ``tempest-fastapi-sdk``'s ``geo`` package, so it stays
there, in ``tempest_fastapi_sdk.agents.search_tools``, built on the same
:class:`~tempest_agents.agents.tools.AgentTool`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tempest_common.text import FuzzyIndex, FuzzyMatch

from tempest_agents.agents.tools import AgentContext, AgentTool, AgentToolError

if TYPE_CHECKING:
    from tempest_agents.genai.rag.name_search import (
        HybridNameIndex,
        NameMatch,
        SemanticNameIndex,
    )


def _score_note(match: FuzzyMatch[Any] | NameMatch[Any]) -> str:
    """Describe the scores a name match carries.

    A ``FuzzyMatch`` carries only its spelling score; a ``NameMatch`` may
    carry the spelling and the meaning score separately. The check is on
    ``FuzzyMatch`` so the module never imports the ``genai`` package at
    runtime.

    Args:
        match (FuzzyMatch[Any] | NameMatch[Any]): The match to describe.

    Returns:
        str: ``"spelling 0.93, meaning 0.79"``, or just the score.
    """
    if isinstance(match, FuzzyMatch):
        return f"score {match.score:.2f}"
    parts: list[str] = []
    if match.lexical_score is not None:
        parts.append(f"spelling {match.lexical_score:.2f}")
    if match.semantic_score is not None:
        parts.append(f"meaning {match.semantic_score:.2f}")
    return ", ".join(parts) or f"score {match.score:.2f}"


def name_search_tool(
    index: FuzzyIndex[Any] | SemanticNameIndex[Any] | HybridNameIndex[Any],
    *,
    name: str = "search_names",
    description: str = (
        "Find entries of a known list whose name matches what the user "
        "wrote, tolerating typos (and synonyms when the list is indexed by "
        "meaning). Returns one entry per line: name, value and why it matched."
    ),
    limit: int = 5,
) -> AgentTool:
    """Build a tool that searches a name index.

    Args:
        index (FuzzyIndex[Any] | SemanticNameIndex[Any] | HybridNameIndex[Any]):
            The index to search. ``FuzzyIndex`` searches synchronously; the
            two semantic indexes are awaited.
        name (str): The function name the model calls.
        description (str): What the tool does, written for the model. Say
            what the list holds (products, cities, categories): it is the
            only text steering the model to the tool.
        limit (int): Matches to return when the model does not say.

    Returns:
        AgentTool: The search tool.
    """

    async def handler(arguments: dict[str, Any], _context: AgentContext) -> str:
        """Search the index and render one match per line.

        Args:
            arguments (dict[str, Any]): ``query`` and optional ``limit``.
            _context (AgentContext): Unused.

        Returns:
            str: The matches, or a sentence saying there were none.

        Raises:
            AgentToolError: When ``query`` is missing.
        """
        query = str(arguments.get("query", "")).strip()
        if not query:
            raise AgentToolError("'query' is required")
        requested = arguments.get("limit")
        count = int(requested) if requested else limit
        found: list[FuzzyMatch[Any]] | list[NameMatch[Any]]
        if isinstance(index, FuzzyIndex):
            found = index.search(query, limit=count)
        else:
            found = await index.search(query, limit=count)
        if not found:
            return f"No entry matches {query!r}."
        return "\n".join(
            f"{match.key} -> {match.value} ({_score_note(match)})" for match in found
        )

    return AgentTool(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The name as the user wrote it.",
                },
                "limit": {
                    "type": "integer",
                    "description": "How many matches to return.",
                },
            },
            "required": ["query"],
        },
        handler=handler,
    )


__all__: list[str] = [
    "name_search_tool",
]
