"""Model Context Protocol for the agents, both directions, over FastMCP.

**Consume.** Connect to an MCP server -- a subprocess over stdio or a
streamable HTTP endpoint -- and hand its tools to an
:class:`~tempest_agents.agents.Agent`:

    >>> async with MCPToolset.http(url, name="crm", token=token) as crm:
    ...     agent = Agent(backend, tools=await crm.tools())

**Serve.** Publish an :class:`~tempest_agents.agents.AgentTool` you already
have on a ``fastmcp.FastMCP`` server:

    >>> server = FastMCP("orders", mask_error_details=True)
    >>> server.add_tool(AgentToolAdapter.wrap(lookup_order, timeout=30.0))

Mounting that server inside a FastAPI app, behind the app's own
authentication, is what ``tempest-fastapi-sdk``'s ``mcp`` module adds.

Submodule import, like ``agents``: ``from tempest_agents.mcp import MCPToolset``.
Needs the ``[mcp]`` extra; the import itself works without it, and using a name
raises an ``ImportError`` naming the extra.

Names load on first access (PEP 562) through :func:`__getattr__`: ``fastmcp``
loads Starlette, and importing this package must not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tempest_agents._lazy import load_lazy_attribute

if TYPE_CHECKING:
    from tempest_agents.mcp.adapter import AgentToolAdapter as AgentToolAdapter
    from tempest_agents.mcp.adapter import artifact_content as artifact_content
    from tempest_agents.mcp.adapter import result_content as result_content
    from tempest_agents.mcp.client import (
        DEFAULT_MCP_CALL_TIMEOUT as DEFAULT_MCP_CALL_TIMEOUT,
    )
    from tempest_agents.mcp.client import MCPToolset as MCPToolset

_LAZY_ATTRIBUTES: dict[str, str] = {
    "AgentToolAdapter": "tempest_agents.mcp.adapter",
    "artifact_content": "tempest_agents.mcp.adapter",
    "DEFAULT_MCP_CALL_TIMEOUT": "tempest_agents.mcp.client",
    "MCPToolset": "tempest_agents.mcp.client",
    "result_content": "tempest_agents.mcp.adapter",
}
"""Exported name → submodule that defines it, for :func:`__getattr__`."""

if not TYPE_CHECKING:

    def __getattr__(name: str) -> Any:
        """Import an exported name on first access and cache it.

        Defined only when not type checking: a module-level ``__getattr__``
        makes a checker type **every** unknown attribute as ``Any``, so a
        misspelled name would stop being an error in the consumer's code.
        Checkers read the names from the ``TYPE_CHECKING`` block instead.

        Args:
            name (str): The attribute being looked up.

        Returns:
            Any: The object the defining submodule exports under ``name``,
            or the submodule itself.

        Raises:
            AttributeError: When ``name`` is neither exported nor a
                submodule.
            ImportError: When the name comes from the adapter and the
                ``[mcp]`` extra is not installed.
        """
        return load_lazy_attribute(__name__, name, _LAZY_ATTRIBUTES, globals())


def __dir__() -> list[str]:
    """List the exported names, loaded or not.

    Returns:
        list[str]: :data:`__all__` plus the module's own globals.
    """
    return sorted({*globals(), *__all__})


__all__: list[str] = [
    "DEFAULT_MCP_CALL_TIMEOUT",
    "AgentToolAdapter",
    "MCPToolset",
    "artifact_content",
    "result_content",
]
