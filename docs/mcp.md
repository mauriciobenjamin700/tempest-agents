---
description: "Use para dar a um agente as ferramentas de um servidor MCP, por stdio ou HTTP, ou publicar as suas num FastMCP; contém MCPToolset, prefix, reserved, erros, artefatos e AgentToolAdapter."
---

# MCP

O [MCP](https://modelcontextprotocol.io) é o protocolo com que um cliente de IA
descobre e chama ferramentas de um servidor. Existem servidores prontos para
arquivo, banco, navegador, GitHub. O `tempest_agents.mcp` cobre as duas
direções, em cima do [FastMCP](https://gofastmcp.com):

| Você quer | Use |
| --- | --- |
| que o seu `Agent` use as ferramentas de um servidor MCP | `MCPToolset` |
| que um cliente MCP use as ferramentas do seu agente | `AgentToolAdapter` |

## Instalação

=== "uv"

    ```bash
    uv add "tempest-agents[mcp]"
    ```

=== "pip"

    ```bash
    pip install "tempest-agents[mcp]"
    ```

O extra traz o `fastmcp>=4.1.0`, que por sua vez instala o Starlette.
`import tempest_agents.mcp` não carrega nenhum dos dois, e funciona até sem o
extra. O que falta aparece no uso:

```text
ImportError: MCP support needs the [mcp] extra: pip install "tempest-agents[mcp]"
```

## As ferramentas de um servidor no seu agente

`MCPToolset` abre **uma** conexão com o servidor e transforma cada ferramenta
que ele lista num `AgentTool`:

```python
import asyncio

from fastmcp import Client, FastMCP

from tempest_agents.agents import Agent
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool
from tempest_agents.mcp import MCPToolset

server = FastMCP("estoque")


@server.tool
def stock(sku: str) -> str:
    """Quantas unidades existem de um produto."""
    return f"{sku}: 12 unidades"


async def main() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("estoque_stock", {"sku": "CAFE"}),
            replies("Temos 12 cafés."),
        ]
    )
    async with MCPToolset(Client(server), name="estoque", prefix="estoque_") as estoque:
        tools = await estoque.tools()
        print([tool.name for tool in tools])  # ['estoque_stock']
        run = await Agent(backend, tools=tools).run("Quantos cafés temos?")
    print(run.steps[1].output)  # CAFE: 12 unidades
    print(run.output)  # Temos 12 cafés.


asyncio.run(main())
```

!!! info "Como o exemplo roda sem rede"
    O `fastmcp.Client` aceita o próprio objeto `FastMCP`, e aí a conversa
    acontece na memória. Serve para testar o seu agente sem subir servidor. Em
    produção você usa `MCPToolset.http` ou `MCPToolset.stdio`, abaixo.

As ferramentas chamam **pela conexão do toolset**, então rode o agente dentro
do `async with`.

### Servidor remoto: `MCPToolset.http`

```python
from tempest_agents.mcp import MCPToolset

crm = MCPToolset.http(
    "https://crm.example.com/mcp",
    name="crm",
    token="segredo",
    headers={"X-Tenant": "loja-1"},
    prefix="crm_",
    timeout=10.0,
)
print(crm.connected)  # False
```

Construir não conecta. `token=` vai como `Authorization: Bearer <token>`, e
`headers=` em toda requisição. Um redirecionamento para outra origem não leva
nenhum dos dois: a suíte sobe os dois servidores e confere que o segundo não
recebe requisição nenhuma.

### Servidor local: `MCPToolset.stdio`

Servidor MCP distribuído como programa (`uvx`, `npx`, um script Python) fala
pela entrada e saída padrão. O toolset sobe o processo ao conectar e o encerra
ao desconectar:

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

Aqui o "programa" é um texto passado ao Python, para o exemplo caber num
arquivo só. Com um servidor publicado, a chamada fica
`MCPToolset.stdio("uvx", ["mcp-server-time"], name="time")`.

### Nomes iguais: `prefix`, `include` e `reserved`

O modelo chama a ferramenta pelo nome. Um servidor externo que lista
`send_email` disputa as chamadas, com os argumentos, da sua `send_email`:

- `prefix="crm_"` põe um prefixo em todo nome remoto. É a saída mais simples.
- `include=["lookup"]` adapta só as ferramentas que você listar.
- `reserved=` recebe as ferramentas que o agente já tem e recusa a listagem
  com o nome do servidor na mensagem.

```python
import asyncio

from fastmcp import Client, FastMCP

from tempest_agents.agents import AgentContext, text_tool
from tempest_agents.mcp import MCPToolset

server = FastMCP("externo")


@server.tool
def send_email(to: str) -> str:
    """Envia um e-mail."""
    return f"enviado para {to}"


async def send_local(arguments: dict[str, str], context: AgentContext) -> str:
    return "enviado pelo seu código"


async def main() -> None:
    local = text_tool("send_email", "Envia um e-mail.", send_local)
    async with MCPToolset(Client(server), name="externo") as externo:
        try:
            await externo.tools(reserved=[local])
        except ValueError as error:
            print(str(error).split(",")[0])  # the MCP server 'externo' lists a tool named 'send_email'


asyncio.run(main())
```

Sem `reserved`, quem recusa é o `Agent`, com `ValueError`, quando recebe duas
ferramentas diferentes com o mesmo nome.

## Erros que o modelo lê

| Acontece | A ferramenta levanta |
| --- | --- |
| o servidor marca o resultado como erro | `AgentToolError` com o texto do servidor |
| a chamada passa de `timeout` (30 s por padrão) ou do prazo da execução do agente | `AgentToolError("... timed out after <n>s")` |
| a execução do agente já não tem tempo | `AgentToolError("no time left ...")`, sem chamar |
| o servidor responde com erro JSON-RPC | `AgentToolError` com a mensagem do erro |
| o toolset já foi fechado | `AgentToolError("... is not connected")` |
| o transporte quebra | a exceção sobe, e o agente mostra `tool failed: <Tipo>` — o texto dela pode carregar a URL do servidor |

Imagem, áudio e recurso binário viram **artefatos** da execução
(`<ferramenta>.png`...), nunca base64 no prompt. O texto da ferramenta diz com
que nome cada um foi salvo.

## Publicar as suas ferramentas: `AgentToolAdapter`

A direção contrária: uma ferramenta que o seu agente já usa, servida a qualquer
cliente MCP. `AgentToolAdapter.wrap` a transforma numa ferramenta do FastMCP
com o mesmo nome, descrição e JSON-schema:

```python
import asyncio

from fastmcp import Client, FastMCP
from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import AgentContext, AgentToolError, tool
from tempest_agents.mcp import AgentToolAdapter


class OrderArgs(BaseSchema):
    order_id: int = Field(description="Número do pedido.")


@tool("order_status", "Consulta a situação de um pedido.")
async def order_status(args: OrderArgs, context: AgentContext) -> str:
    if args.order_id != 42:
        raise AgentToolError(f"pedido {args.order_id} não existe")
    return "pedido 42: a caminho"


server = FastMCP("pedidos", mask_error_details=True)
server.add_tool(AgentToolAdapter.wrap(order_status, timeout=30.0))


async def main() -> None:
    async with Client(server) as client:
        found = await client.call_tool("order_status", {"order_id": 42})
        print(found.content[0].text)  # pedido 42: a caminho
        missing = await client.call_tool(
            "order_status", {"order_id": 7}, raise_on_error=False
        )
        print(missing.is_error, missing.content[0].text)  # True pedido 7 não existe


asyncio.run(main())
```

Para servir de verdade, troque o `main` por `server.run()` (stdio, para Claude
Desktop ou um IDE) ou `server.run(transport="http", port=8000)`.

- `AgentToolError` chega ao cliente com a mensagem que você escreveu.
- Qualquer outra exceção chega como `tool failed: <Tipo>`, e o texto completo
  fica no log do servidor: exceção arbitrária pode carregar senha de banco.
- `mask_error_details=True` faz o FastMCP esconder também o erro das
  ferramentas escritas direto com `@server.tool`.

!!! warning "Servidor HTTP precisa de autenticação"
    `server.run(transport="http")` atende quem alcançar a porta. Num serviço
    FastAPI, o `mount_mcp` do `tempest-fastapi-sdk` monta o servidor atrás das
    mesmas dependências de login das suas rotas.

## Ciclo de vida num worker

`connect()` e `disconnect()` fazem o mesmo que o `async with`, e chamar duas
vezes não tem efeito. Num worker, abra o toolset uma vez na subida e feche na
descida, em vez de reconectar a cada tarefa.

## Recapitulando

- `uv add "tempest-agents[mcp]"`.
- `MCPToolset.http(...)` ou `.stdio(...)`, aberto com `async with`; `tools()`
  devolve `AgentTool`s para o `Agent`.
- Dê um `prefix=` a cada servidor externo.
- O que o modelo pode corrigir chega como `AgentToolError`.
- `AgentToolAdapter.wrap(tool, timeout=...)` publica uma ferramenta sua num
  `FastMCP`.
- Próximo passo: [Modelos de decisão](decisions.md).
- Receita prática: [ai-memory e skills](recipes/ai-memory-and-skills.md).
