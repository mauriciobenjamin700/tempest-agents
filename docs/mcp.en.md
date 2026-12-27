---
description: "Use to give an agent the tools of an MCP server, over stdio or HTTP, or to publish yours on a FastMCP; covers MCPToolset, prefix, reserved, errors, artifacts and AgentToolAdapter."
---

# MCP

[MCP](https://modelcontextprotocol.io) is the protocol an AI client uses to
discover and call a server's tools. There are ready-made servers for files,
databases, browsers, GitHub. `tempest_agents.mcp` covers both directions, on top
of [FastMCP](https://gofastmcp.com):

| You want | Use |
| --- | --- |
| your `Agent` to use an MCP server's tools | `MCPToolset` |
| an MCP client to use your agent's tools | `AgentToolAdapter` |

## Install

=== "uv"

    ```bash
    uv add "tempest-agents[mcp]"
    ```

=== "pip"

    ```bash
    pip install "tempest-agents[mcp]"
    ```

The extra brings `fastmcp>=4.1.0`, which in turn installs Starlette.
`import tempest_agents.mcp` loads neither of them, and works even without the
extra. What is missing shows up on use:

```text
ImportError: MCP support needs the [mcp] extra: pip install "tempest-agents[mcp]"
```

## A server's tools in your agent

`MCPToolset` opens **one** connection to the server and turns each tool it lists
into an `AgentTool`:

```python
import asyncio

from fastmcp import Client, FastMCP

from tempest_agents.agents import Agent
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool
from tempest_agents.mcp import MCPToolset

server = FastMCP("inventory")


@server.tool
def stock(sku: str) -> str:
    """How many units of a product there are."""
    return f"{sku}: 12 units"


async def main() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("inventory_stock", {"sku": "COFFEE"}),
            replies("We have 12 coffees."),
        ]
    )
    async with MCPToolset(
        Client(server), name="inventory", prefix="inventory_"
    ) as inventory:
        tools = await inventory.tools()
        print([tool.name for tool in tools])  # ['inventory_stock']
        run = await Agent(backend, tools=tools).run("How many coffees do we have?")
    print(run.steps[1].output)  # COFFEE: 12 units
    print(run.output)  # We have 12 coffees.


asyncio.run(main())
```

!!! info "How the example runs without network"
    `fastmcp.Client` takes the `FastMCP` object itself, and then the exchange
    happens in memory. It is how you test your agent without starting a server.
    In production you use `MCPToolset.http` or `MCPToolset.stdio`, below.

The tools call **through the toolset's connection**, so run the agent inside the
`async with`.

### A remote server: `MCPToolset.http`

```python
from tempest_agents.mcp import MCPToolset

crm = MCPToolset.http(
    "https://crm.example.com/mcp",
    name="crm",
    token="secret",
    headers={"X-Tenant": "store-1"},
    prefix="crm_",
    timeout=10.0,
)
print(crm.connected)  # False
```

Building it does not connect. `token=` goes as `Authorization: Bearer <token>`,
and `headers=` on every request. A redirect to another origin carries neither:
the test suite starts both servers and checks that the second one receives no
request at all.

### A local server: `MCPToolset.stdio`

An MCP server distributed as a program (`uvx`, `npx`, a Python script) speaks
over standard input and output. The toolset starts the process on connect and
stops it on disconnect:

```python
import asyncio
import sys

from tempest_agents.agents import AgentContext
from tempest_agents.mcp import MCPToolset

SERVER = """
from fastmcp import FastMCP

server = FastMCP("calc")


@server.tool
def add(a: int, b: int) -> int:
    return a + b


server.run(transport="stdio", show_banner=False)
"""


async def main() -> None:
    async with MCPToolset.stdio(sys.executable, ["-c", SERVER], name="calc") as calc:
        tools = {tool.name: tool for tool in await calc.tools()}
        print(tools["add"].parameters["required"])  # ['a', 'b']
        result = await tools["add"].invoke({"a": 2, "b": 3}, AgentContext())
    print(result.text)  # 5


asyncio.run(main())
```

Here the "program" is a string handed to Python, so the example fits in one
file. With a published server the call becomes
`MCPToolset.stdio("uvx", ["mcp-server-time"], name="time")`.

### Equal names: `prefix`, `include` and `reserved`

The model calls a tool by its name. An external server that lists `send_email`
competes for the calls, arguments included, of your own `send_email`:

- `prefix="crm_"` puts a prefix on every remote name. It is the simplest way out.
- `include=["lookup"]` adapts only the tools you list.
- `reserved=` takes the tools the agent already has and refuses the listing,
  with the server's name in the message.

```python
import asyncio

from fastmcp import Client, FastMCP

from tempest_agents.agents import AgentContext, text_tool
from tempest_agents.mcp import MCPToolset

server = FastMCP("external")


@server.tool
def send_email(to: str) -> str:
    """Send an e-mail."""
    return f"sent to {to}"


async def send_local(arguments: dict[str, str], context: AgentContext) -> str:
    return "sent by your code"


async def main() -> None:
    local = text_tool("send_email", "Send an e-mail.", send_local)
    async with MCPToolset(Client(server), name="external") as external:
        try:
            await external.tools(reserved=[local])
        except ValueError as error:
            print(str(error).split(",")[0])  # the MCP server 'external' lists a tool named 'send_email'


asyncio.run(main())
```

Without `reserved`, `Agent` is the one that refuses, with `ValueError`, when it
gets two different tools under the same name.

## Errors the model reads

| When | The tool raises |
| --- | --- |
| the server flags the result as an error | `AgentToolError` with the server's text |
| the call runs past `timeout` (30 s by default) or past the agent run's deadline | `AgentToolError("... timed out after <n>s")` |
| the agent run has no time left | `AgentToolError("no time left ...")`, without calling |
| the server answers with a JSON-RPC error | `AgentToolError` with the error's message |
| the toolset is already closed | `AgentToolError("... is not connected")` |
| the transport breaks | the exception propagates, and the agent shows `tool failed: <Type>` — its text can carry the server URL |

Images, audio and binary resources become **artifacts** of the run
(`<tool>.png`...), never base64 in the prompt. The tool's text says the name each
one was saved under.

## Publish your tools: `AgentToolAdapter`

The other direction: a tool your agent already uses, served to any MCP client.
`AgentToolAdapter.wrap` turns it into a FastMCP tool with the same name,
description and JSON schema:

```python
import asyncio

from fastmcp import Client, FastMCP
from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import AgentContext, AgentToolError, tool
from tempest_agents.mcp import AgentToolAdapter


class OrderArgs(BaseSchema):
    order_id: int = Field(description="Order number.")


@tool("order_status", "Look up the status of an order.")
async def order_status(args: OrderArgs, context: AgentContext) -> str:
    if args.order_id != 42:
        raise AgentToolError(f"order {args.order_id} does not exist")
    return "order 42: on its way"


server = FastMCP("orders", mask_error_details=True)
server.add_tool(AgentToolAdapter.wrap(order_status, timeout=30.0))


async def main() -> None:
    async with Client(server) as client:
        found = await client.call_tool("order_status", {"order_id": 42})
        print(found.content[0].text)  # order 42: on its way
        missing = await client.call_tool(
            "order_status", {"order_id": 7}, raise_on_error=False
        )
        print(missing.is_error, missing.content[0].text)  # True order 7 does not exist


asyncio.run(main())
```

To serve it for real, swap `main` for `server.run()` (stdio, for Claude Desktop
or an IDE) or `server.run(transport="http", port=8000)`.

- `AgentToolError` reaches the client with the message you wrote.
- Any other exception arrives as `tool failed: <Type>`, and the full text stays
  in the server's log: an arbitrary exception can carry a database password.
- `mask_error_details=True` makes FastMCP hide the error of tools written
  directly with `@server.tool` too.

!!! warning "An HTTP server needs authentication"
    `server.run(transport="http")` serves whoever reaches the port. In a FastAPI
    service, `mount_mcp` from `tempest-fastapi-sdk` mounts the server behind the
    same login dependencies as your routes.

## Lifecycle in a worker

`connect()` and `disconnect()` do the same as the `async with`, and calling them
twice has no effect. In a worker, open the toolset once on startup and close it
on shutdown instead of reconnecting for every job.

## Recap

- `uv add "tempest-agents[mcp]"`.
- `MCPToolset.http(...)` or `.stdio(...)`, opened with `async with`; `tools()`
  returns `AgentTool`s for `Agent`.
- Give each external server a `prefix=`.
- What the model can act on arrives as `AgentToolError`.
- `AgentToolAdapter.wrap(tool, timeout=...)` publishes one of your tools on a
  `FastMCP`.
- Next step: [Providers](providers.md).
- Recipe: [ai-memory and skills](recipes/ai-memory-and-skills.md).
