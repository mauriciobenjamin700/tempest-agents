"""``MCPToolset.http`` and ``AgentToolAdapter`` over a real HTTP round trip.

``mcp_fixture_server.py`` publishes agent tools through ``AgentToolAdapter``
and is served by uvicorn, so each test covers both ends: the adapter renders a
result, the toolset reads it back.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

pytest.importorskip("fastmcp")

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Route

from tempest_agents.agents import AgentContext, AgentToolError
from tempest_agents.mcp import MCPToolset
from tests.mcp.conftest import Serve
from tests.mcp.mcp_fixture_server import (
    AGENT_TOOLS,
    LEAKED_SECRET,
    PDF_BYTES,
    PNG_BYTES,
    QuoteRequestSchema,
    build_server,
)


@asynccontextmanager
async def _toolset(
    serve: Serve, *, tool_timeout: float | None = 120.0
) -> AsyncIterator[MCPToolset]:
    """Serve the fixture server and connect a toolset to it.

    Args:
        serve (Serve): The uvicorn fixture.
        tool_timeout (float | None): Ceiling of each served agent tool.

    Yields:
        MCPToolset: The connected toolset.
    """
    async with (
        serve(build_server(tool_timeout=tool_timeout).http_app(path="/mcp")) as base,
        MCPToolset.http(
            f"{base}/mcp",
            name="fixture",
            token="bearer-secret",
            headers={"X-Shared": "shared-secret"},
        ) as toolset,
    ):
        yield toolset


async def _call(toolset: MCPToolset, name: str, **arguments: Any) -> Any:
    """Call one remote tool the way an agent does.

    Args:
        toolset (MCPToolset): The connected toolset.
        name (str): The remote tool's name.
        **arguments (Any): Its arguments.

    Returns:
        Any: The tool's result.
    """
    tools = {tool.name: tool for tool in await toolset.tools()}
    return await tools[name].invoke(arguments, AgentContext())


def _without_titles(schema: Any) -> Any:
    """Drop ``title`` keys, which the MCP side strips from the schema.

    Args:
        schema (Any): A JSON schema, or a piece of one.

    Returns:
        Any: The same schema without titles.
    """
    if isinstance(schema, dict):
        return {k: _without_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_without_titles(item) for item in schema]
    return schema


class TestRoundTrip:
    async def test_the_token_and_headers_reach_the_server(self, serve: Serve) -> None:
        async with _toolset(serve) as toolset:
            result = await _call(toolset, "headers")
        assert result.text == "Bearer bearer-secret shared-secret"

    async def test_text_crosses(self, serve: Serve) -> None:
        async with _toolset(serve) as toolset:
            result = await _call(toolset, "echo", text="over http")
        assert result.text == "echo: over http"

    async def test_the_schema_is_the_agent_tools_own(self, serve: Serve) -> None:
        async with _toolset(serve) as toolset:
            remote = {tool.name: tool.parameters for tool in await toolset.tools()}
        for tool in AGENT_TOOLS:
            assert remote[tool.name] == tool.parameters

    async def test_artifacts_cross_as_bytes(self, serve: Serve) -> None:
        async with _toolset(serve) as toolset:
            result = await _call(toolset, "draw")
        by_type = {artifact.media_type: artifact for artifact in result.artifacts}
        assert by_type["image/png"].data == PNG_BYTES
        assert by_type["application/pdf"].data == PDF_BYTES
        assert by_type["application/pdf"].name == "report.pdf"
        assert "Drew chart.png" in result.text

    async def test_a_native_tool_schema_is_derived_from_pydantic(
        self, serve: Serve
    ) -> None:
        async with _toolset(serve) as toolset:
            remote = {tool.name: tool.parameters for tool in await toolset.tools()}
            result = await _call(toolset, "quote", request={"sku": "A1", "quantity": 3})
        expected = _without_titles(QuoteRequestSchema.model_json_schema())
        assert _without_titles(remote["quote"]["properties"]["request"]) == expected
        assert result.text == "3 x A1 = 30"


class TestFailures:
    async def test_agent_tool_error_reaches_the_client_verbatim(
        self, serve: Serve
    ) -> None:
        async with _toolset(serve) as toolset:
            with pytest.raises(AgentToolError, match="order 42 is already closed"):
                await _call(toolset, "refuse")

    async def test_unexpected_exception_text_stays_on_the_server(
        self, serve: Serve, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="tempest_agents.mcp.adapter"):
            async with _toolset(serve) as toolset:
                with pytest.raises(AgentToolError) as caught:
                    await _call(toolset, "explode")
        assert str(caught.value) == "tool failed: RuntimeError"
        assert LEAKED_SECRET not in str(caught.value)
        logged = [r for r in caplog.records if r.name == "tempest_agents.mcp.adapter"]
        assert [r.getMessage() for r in logged] == [
            "MCP tool 'explode' raised RuntimeError"
        ]

    async def test_server_side_timeout_answers_the_client(self, serve: Serve) -> None:
        async with _toolset(serve, tool_timeout=0.2) as toolset:
            with pytest.raises(AgentToolError, match=r"'nap' timed out after 0.2s"):
                await _call(toolset, "nap", seconds=5)


class TestClientRedirect:
    async def test_a_cross_origin_redirect_does_not_carry_the_credentials(
        self, serve: Serve
    ) -> None:
        seen: list[dict[str, str]] = []
        methods = ["GET", "POST", "DELETE"]

        async def record(request: Request) -> JSONResponse:
            seen.append(dict(request.headers))
            return JSONResponse({})

        elsewhere = Starlette(routes=[Route("/mcp", record, methods=methods)])
        async with serve(elsewhere) as target:

            async def bounce(_request: Request) -> RedirectResponse:
                return RedirectResponse(f"{target}/mcp", status_code=307)

            bouncer = Starlette(routes=[Route("/mcp", bounce, methods=methods)])
            async with serve(bouncer) as base:
                toolset = MCPToolset.http(
                    f"{base}/mcp",
                    name="b",
                    token="bearer-secret",
                    headers={"X-Token": "shared-secret"},
                )
                with pytest.raises(Exception):  # noqa: B017
                    await toolset.connect()
        assert seen == []
        assert not toolset.connected
