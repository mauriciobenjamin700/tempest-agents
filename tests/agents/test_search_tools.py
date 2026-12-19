"""Tests for the name and municipality agent tools."""

from __future__ import annotations

from typing import Any

import pytest
from tempest_common.text import FuzzyIndex

from tempest_agents.agents import (
    AgentToolError,
    name_search_tool,
)


async def _call(tool: Any, arguments: dict[str, Any]) -> str:
    """Run a tool's handler outside an agent.

    Args:
        tool (Any): The ``AgentTool``.
        arguments (dict[str, Any]): What the model would pass.

    Returns:
        str: The handler's text.
    """
    return str(await tool.handler(arguments, None))


class TestNameSearchTool:
    async def test_lists_matches_with_why(self) -> None:
        """Cenário: ``FuzzyIndex`` síncrono, consulta com erro.

        Esperado: uma linha por achado, com nome, valor e nota.
        """
        tool = name_search_tool(FuzzyIndex([("Camiseta básica", 101)]))
        assert tool.name == "search_names"
        text = await _call(tool, {"query": "camizeta basica"})
        assert text.startswith("camiseta basica -> 101 (score 0.9")

    async def test_says_when_nothing_matches(self) -> None:
        """Cenário: consulta sem achado.

        Esperado: frase dizendo que nada casou, não string vazia.
        """
        tool = name_search_tool(FuzzyIndex([("Camiseta", 1)]))
        assert await _call(tool, {"query": "geladeira"}) == (
            "No entry matches 'geladeira'."
        )

    async def test_query_is_required(self) -> None:
        """Cenário: sem ``query``.

        Esperado: ``AgentToolError``, que o agente devolve ao modelo.
        """
        with pytest.raises(AgentToolError):
            await _call(name_search_tool(FuzzyIndex()), {})
