---
description: "Use para montar um agente de IA com ferramentas; contém stop_reason, orçamento, ferramenta tipada, erro de ferramenta, memória, saída estruturada e delegação."
---

# Agentes

Um **agente** recebe um objetivo, decide o que fazer, chama ferramentas e
conta o que fez. Essa última parte é o que o separa de um chat: a execução
volta com o **traço passo a passo** — argumentos, saídas, tempos, falhas.

```python
from tempest_agents.agents import Agent
```

O módulo importa sem nenhum extra. O peso está no modelo que **você** injeta.

!!! info "Todo exemplo desta página roda sem modelo"
    Os exemplos usam o `ScriptedBackend` de `tempest_agents.agents.testing`:
    um backend em que você escreve o que o modelo responderia. Assim cada
    bloco roda em milissegundos, sem rede, e a suíte do pacote executa todos
    eles. Para ligar um modelo de verdade, troque o backend — veja
    [Provedores](providers.md).

## O primeiro agente

Uma ferramenta, um objetivo, uma execução:

```python title="first_agent.py"
import asyncio

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import Agent, AgentContext, AgentRun, tool
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool


class WeatherArgs(BaseSchema):
    city: str = Field(description="City name.")


@tool("get_weather", "Get the current weather for a city.")
async def get_weather(args: WeatherArgs, context: AgentContext) -> str:
    return f"{args.city}: 22 graus, céu limpo"


async def main() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("get_weather", {"city": "Recife"}),
            replies("Em Recife faz 22 graus, com céu limpo."),
        ]
    )
    agent = Agent(backend, tools=[get_weather])
    run: AgentRun = await agent.run("Qual o tempo no Recife?")

    print(run.output)  # Em Recife faz 22 graus, com céu limpo.
    print(run.tool_calls)  # ['get_weather']
    print([(step.kind, step.name) for step in run.steps])  # [('model', 'chat'), ('tool', 'get_weather'), ('model', 'chat')]


asyncio.run(main())
```

Pedaço por pedaço:

1. **`WeatherArgs`** descreve os argumentos. O JSON-schema dele é o que o
   modelo lê, e o agente **valida** o que o modelo mandou antes de chamar a
   sua função.
2. **`@tool(nome, descrição)`** transforma a função numa `AgentTool`. A
   função recebe uma instância já validada de `WeatherArgs` e o
   `AgentContext` da execução.
3. **O backend** respondeu duas vezes: primeiro pedindo a ferramenta,
   depois com o texto final.
4. **O traço** mostra os três passos: o modelo pediu a ferramenta, a
   ferramenta rodou, o modelo leu o resultado e respondeu.

O modelo **não executa nada**: ele devolve um pedido
(`get_weather`, `{"city": "Recife"}`). O agente roda a função, anexa a saída
à conversa como uma mensagem de papel `tool` e pergunta de novo. Quando o
modelo responde sem pedir ferramenta, o laço fecha.

!!! tip "A descrição da ferramenta é o que importa"
    O modelo escolhe pela `description` — é o único texto que ele lê sobre a
    ferramenta. Vale mais cuidado ali que na implementação.

!!! warning "Um nome, uma ferramenta"
    O modelo chama a ferramenta pelo nome, então o nome decide qual handler
    roda. Duas ferramentas **diferentes** com o mesmo nome — nas `tools`, no
    `load_skill` ou nas ferramentas de qualquer `Skill` — fazem o `Agent`
    levantar `ValueError` com o nome repetido, já na construção; o mesmo vale
    para duas skills com o mesmo nome e para o `AIChatPipeline`. A conferência
    se repete a cada turno, então uma ferramenta acrescentada depois em
    `agent.tools` ou em `skill.tools` também é recusada. Listar o **mesmo**
    objeto duas vezes (uma ferramenta que duas skills compartilham) não é
    repetição. Ao juntar ferramentas de um servidor MCP com as locais, dê ao
    toolset um `prefix` (ou um `include`) para os nomes não colidirem.

!!! warning "`agent.run` é corrotina"
    Fora de uma função `async`, use `asyncio.run(main())`. Numa view Django
    `async def` ou num endpoint FastAPI você já está em contexto assíncrono:
    chame `await agent.run(...)` direto.

## Sempre olhe o `stop_reason`

`run.succeeded` só é `True` quando o **modelo** decidiu que terminou. Os
outros motivos são o agente cortando a execução:

| `stop_reason` | O que aconteceu |
| --- | --- |
| `completed` | O modelo respondeu com texto, sem pedir outra ferramenta. |
| `max_steps` | O teto de passos acabou primeiro. |
| `timeout` | O teto de tempo acabou primeiro. |
| `max_tool_calls` | O teto de chamadas de ferramenta acabou primeiro. |
| `error` | O backend do modelo falhou. |
| `blocked` | A moderação recusou o objetivo ou a resposta. |
| `empty_response` | O modelo encerrou a vez sem texto e sem chamar ferramenta. |

```python
import asyncio

from tempest_agents.agents import Agent
from tempest_agents.agents.testing import FailingBackend


async def main() -> None:
    run = await Agent(FailingBackend("ollama is down")).run("Qual o tempo?")
    print(run.succeeded)  # False
    print(run.stop_reason)  # error
    print(run.output)  # RuntimeError: ollama is down


asyncio.run(main())
```

O backend caiu e o agente **não levantou exceção**: a falha virou
`stop_reason="error"`, com a mensagem no `output`. Numa view, isso é o que
separa uma resposta `503` bem escrita de um `500` com traceback.

!!! warning "Uma execução truncada ainda traz texto"
    O `output` de uma execução cortada é a última coisa que o modelo disse —
    trabalho parcial, não resposta final. Confira `run.succeeded` antes de
    mostrar o `output` como resposta.

## Orçamento

O critério natural de parada — "o modelo decidiu que acabou" — é justamente
o que um modelo confuso não cumpre. O `AgentBudget` põe teto:

```python
import asyncio

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import Agent, AgentBudget, AgentContext, tool
from tempest_agents.agents.testing import ScriptedBackend, replies_with_tool


class CityArgs(BaseSchema):
    city: str = Field(description="City name.")


@tool("get_weather", "Get the current weather for a city.")
async def get_weather(args: CityArgs, context: AgentContext) -> str:
    return f"{args.city}: 22 graus"


async def main() -> None:
    stubborn = ScriptedBackend(
        [replies_with_tool("get_weather", {"city": "Recife"})],
        repeat_last=True,
    )
    agent = Agent(stubborn, tools=[get_weather], budget=AgentBudget(max_steps=4))
    run = await agent.run("Qual o tempo?")
    print(run.stop_reason, run.succeeded)  # max_steps False
    print(repr(run.output))  # ''


asyncio.run(main())
```

`repeat_last=True` faz o backend pedir a ferramenta para sempre — o modelo
que nunca para. Com `max_steps=4` a execução termina em `max_steps`, com
`output` vazio, porque ele nunca chegou a escrever texto.

| Campo | Padrão | O que limita |
| --- | --- | --- |
| `max_steps` | `12` | passos: voltas do modelo mais chamadas de ferramenta |
| `max_seconds` | `120.0` | tempo de parede; `None` desliga |
| `max_tool_calls` | `None` | chamadas de ferramenta; `None` limita só por passos |

Passos sozinhos não bastam: uma ferramenta pode travar sem estourar passo
nenhum. Por isso cada chamada de modelo e de ferramenta roda sob o tempo que
**resta** no relógio e é cancelada quando ele acaba:

```python
import asyncio
from typing import Any

from tempest_agents.agents import Agent, AgentBudget, AgentContext, text_tool
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool


async def slow_lookup(arguments: dict[str, Any], context: AgentContext) -> str:
    await asyncio.sleep(3)
    return "late"


async def main() -> None:
    backend = ScriptedBackend(
        [replies_with_tool("lookup", {"text": "x"}), replies("never reached")]
    )
    agent = Agent(
        backend,
        tools=[text_tool("lookup", "Look something up.", slow_lookup)],
        budget=AgentBudget(max_seconds=0.5),
    )
    run = await agent.run("Procure x.")
    print(run.stop_reason, run.seconds < 1.5)  # timeout True


asyncio.run(main())
```

A ferramenta dorme 3 s; a execução parou em `timeout` antes disso (0,75 s
medidos: os 0,5 s do orçamento mais uma folga curta que o agente dá para a
ferramenta encerrar).

`text_tool` é o atalho para ferramenta de um argumento `text`, sem modelo
Pydantic — a função recebe o `dict` cru de argumentos.

## Quando a ferramenta falha

Erro de ferramenta não derruba a execução: vira uma **observação** que o
modelo lê e da qual se recupera. Levante `AgentToolError` com uma mensagem
escrita para o modelo:

```python
import asyncio

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import Agent, AgentContext, AgentToolError, tool
from tempest_agents.agents.testing import (
    ScriptedBackend,
    failed_steps,
    replies,
    replies_with_tool,
)


class CityArgs(BaseSchema):
    city: str = Field(description="City name.")


@tool("get_weather", "Get the current weather for a city.")
async def get_weather(args: CityArgs, context: AgentContext) -> str:
    if args.city != "Recife":
        raise AgentToolError(f"no station in {args.city}; try Recife")
    return "Recife: 22 graus"


async def main() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("get_weather", {"city": "Olinda"}),
            replies_with_tool("get_weather", {"city": "Recife"}),
            replies("Não há estação em Olinda; em Recife faz 22 graus."),
        ]
    )
    run = await Agent(backend, tools=[get_weather]).run("Tempo em Olinda?")
    print(run.stop_reason, run.tool_calls)  # completed ['get_weather', 'get_weather']
    print([step.error for step in failed_steps(run)])  # ['AgentToolError: no station in Olinda; try Recife']

    broken = ScriptedBackend([replies_with_tool("get_weather", {}), replies("ok")])
    run = await Agent(broken, tools=[get_weather]).run("Tempo?")
    print(failed_steps(run)[0].error)  # AgentToolError: invalid arguments for get_weather: city: Field required


asyncio.run(main())
```

- A primeira chamada falhou, o modelo leu o erro e tentou de novo — a
  execução terminou `completed`, com o passo falho registrado no traço.
- Argumento inválido (o `city` faltando) é recusado **antes** da sua função
  rodar, com a mensagem do Pydantic devolvida ao modelo.

!!! danger "Exceção qualquer não vaza para o modelo"
    A mensagem de `AgentToolError` chega ao modelo como está escrita. Uma
    exceção **qualquer** (um `KeyError`, um erro de banco) chega só como
    `tool failed: <Tipo>`: o texto dela pode carregar uma DSN ou um token, e
    o modelo repete o que lê. `Agent(..., expose_tool_errors=True)` muda isso
    para desenvolvimento.

## Memória

"O agente deve lembrar" esconde três necessidades diferentes:

| Camada | Vive | Para quê | Peça |
| --- | --- | --- | --- |
| Rascunho | uma execução | guardar um achado para um passo seguinte | `scratchpad_tools()` |
| Fatos | para sempre, editável | uma verdade: preferência, id de conta, política | `FactStore`, `fact_tools`, `facts_prompt` |
| Lembrança | para sempre, aproximada | conversas passadas que **talvez** importem | `recall_prompt` sobre uma memória de chat |

### Fatos

Fato é chaveado: dá para listar, corrigir, apagar e mostrar ao usuário o que
o sistema acredita sobre ele.

```python
import asyncio

from tempest_agents.agents import (
    DEFAULT_SYSTEM_PROMPT,
    Agent,
    InMemoryFactStore,
    fact_tools,
    facts_prompt,
)
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool


async def main() -> None:
    store = InMemoryFactStore()
    await store.put("timezone", "America/Recife", subject="user-42")

    backend = ScriptedBackend(
        [
            replies_with_tool("fact_remember", {"key": "plan", "value": "enterprise"}),
            replies("Anotado: plano enterprise."),
        ]
    )
    system_prompt = DEFAULT_SYSTEM_PROMPT + await facts_prompt(store, subject="user-42")
    agent = Agent(
        backend,
        tools=fact_tools(store, subject="user-42"),
        system_prompt=system_prompt,
    )
    run = await agent.run("Meu plano é o enterprise, guarde isso.")

    print(agent.tool_names)  # ['fact_remember', 'fact_recall', 'fact_list', 'fact_forget']
    print(run.output)  # Anotado: plano enterprise.
    print("America/Recife" in backend.system_prompts[0])  # True
    print([(fact.key, fact.value) for fact in await store.all(subject="user-42")])  # [('plan', 'enterprise'), ('timezone', 'America/Recife')]
    print(await store.all(subject="user-7"))  # []


asyncio.run(main())
```

- `facts_prompt` injeta os fatos no system prompt: o modelo não tem como
  esquecer de consultá-los.
- `fact_tools` dá ao modelo as ferramentas para gravar, ler, listar e
  esquecer. `allow_forget=False` tira a última.
- `subject` separa os fatos por usuário. Sem ele, todos compartilham um
  espaço só — certo para um agente de propósito único, errado para qualquer
  coisa por usuário.

!!! tip "Fatos que sobrevivem ao reinício"
    `InMemoryFactStore` some quando o processo reinicia. Com Redis, troque-o
    por `RedisFactStore` (extra `[cache]`): um hash por `subject`, então todas
    as réplicas leem os mesmos fatos. No seu banco, `FactStore` é um `Protocol`
    de quatro métodos (`get`, `put`, `forget`, `all`): qualquer classe com eles
    serve. A [receita Django](recipes/django.md) implementa um sobre o ORM do
    Django.

```python
import asyncio

from fakeredis import FakeAsyncRedis

from tempest_agents.agents import RedisFactStore


async def main() -> None:
    redis = FakeAsyncRedis(decode_responses=True)
    store = RedisFactStore(redis, prefix="agent:facts")
    await store.put("plan", "enterprise", subject="user-42")
    fact = await store.get("plan", subject="user-42")
    print(fact.value if fact else None)  # enterprise
    print(await redis.keys())  # ['agent:facts:user-42']


asyncio.run(main())
```

O exemplo usa o `fakeredis`, que guarda os dados na memória, para rodar sem
servidor. Em produção, passe o cliente de verdade:
`Redis.from_url("redis://localhost:6379/0")`, de `redis.asyncio`.

### Lembrança

`recall_prompt` busca na memória de chat o que **parece** relacionado ao
objetivo e devolve um bloco para o system prompt. Ele aceita qualquer objeto
com `search(*, user_id, query, top_k)` (`SupportsMemorySearch`) —
`ChatMemory` (ChromaDB, extra `[chroma]`) ou o seu:

```python
import asyncio
from collections.abc import Sequence

from tempest_agents.agents import recall_prompt
from tempest_agents.genai.rag import MemoryHit


class StaticMemory:
    async def search(
        self, *, user_id: str, query: str, top_k: int
    ) -> Sequence[MemoryHit]:
        hit = MemoryHit(
            content="Prefiro respostas curtas.",
            role="user",
            chat_id="chat-1",
            similarity=0.91,
            score=0.91,
        )
        return [hit][:top_k]


async def main() -> None:
    block = await recall_prompt(StaticMemory(), "resuma o relatório", user_id="user-42")
    print(block.strip().splitlines())  # ['Possibly relevant from earlier conversations:', '- Prefiro respostas curtas.']


asyncio.run(main())
```

Lembrança é aproximada, por isso o cabeçalho diz "possibly". Se o backend
da memória cair, `recall_prompt` registra um `WARNING` e devolve bloco vazio:
o agente segue sem memória em vez de falhar.

## Saída estruturada

Quando você quer um objeto e não um texto, `run_structured` dá ao agente uma
ferramenta de resposta no formato do seu modelo Pydantic. Chamar essa
ferramenta é como o modelo termina:

```python
import asyncio

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import FINAL_ANSWER_TOOL, Agent
from tempest_agents.agents.testing import ScriptedBackend, replies_with_tool


class Invoice(BaseSchema):
    customer: str = Field(description="Who pays.")
    total_cents: int = Field(description="Total in cents.", ge=0)


async def main() -> None:
    backend = ScriptedBackend(
        [replies_with_tool(FINAL_ANSWER_TOOL, {"customer": "ACME", "total_cents": 12990})]
    )
    run = await Agent(backend).run_structured("Leia a nota fiscal.", Invoice)
    print(FINAL_ANSWER_TOOL)  # final_answer
    print(run.has_data)  # True
    print(run.data)  # customer='ACME' total_cents=12990


asyncio.run(main())
```

`run.data` é uma instância validada de `Invoice`, ou `None` com o motivo em
`run.parse_error`.

## Delegação: um agente como ferramenta de outro

`agent_tool` expõe um agente especialista como ferramenta. O traço do filho
fica pendurado no passo do pai:

```python
import asyncio

from tempest_common.text import FuzzyIndex

from tempest_agents.agents import (
    Agent,
    InMemoryAgentRunSink,
    agent_tool,
    name_search_tool,
)
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool


async def main() -> None:
    cities: FuzzyIndex[str] = FuzzyIndex([("São Paulo", "SP"), ("Recife", "PE")])
    sink = InMemoryAgentRunSink(max_runs=10)

    geo = Agent(
        ScriptedBackend(
            [replies_with_tool("search_names", {"query": "sao paolo"}), replies("SP")]
        ),
        tools=[name_search_tool(cities, description="Search Brazilian cities.")],
        name="geo",
        run_sink=sink,
    )
    assistant = Agent(
        ScriptedBackend(
            [replies_with_tool("ask_geo", {"goal": "UF de sao paolo?"}), replies("É SP.")]
        ),
        tools=[agent_tool(geo, description="Answers questions about cities.")],
        run_sink=sink,
    )
    run = await assistant.run("Qual a UF de sao paolo?")

    print(run.output, run.tool_calls)  # É SP. ['ask_geo']
    print(run.steps[1].kind, [child.name for child in run.steps[1].children])  # agent ['chat', 'search_names', 'chat']
    print([kept.agent for kept in sink.recent()])  # ['agent', 'geo']


asyncio.run(main())
```

- A ferramenta se chama `ask_<nome do agente>` por padrão; o argumento é um
  `goal` autocontido, porque o especialista não vê a conversa do pai.
- `name_search_tool` busca numa lista conhecida tolerando erro de digitação
  (`sao paolo` → São Paulo), sobre o `FuzzyIndex` do `tempest-common`.
- `InMemoryAgentRunSink` guarda as últimas execuções, a mais nova primeiro.
  `run_sink=` aceita qualquer `async def sink(run: AgentRun) -> None` — uma
  falha do sink nunca derruba a execução.

## Recapitulando

- `Agent(backend, tools=[...])` + `await agent.run(objetivo)` → `AgentRun`
  com `output`, `steps`, `tool_calls` e `stop_reason`.
- Confira `run.succeeded`; o `AgentBudget` garante que toda execução termina.
- Ferramenta tipada com `@tool`; erro para o modelo com `AgentToolError`.
- Memória: rascunho, fatos (`FactStore`) e lembrança (`recall_prompt`).
- `run_structured` para objeto; `agent_tool` para delegar.
- Próximo passo: [Testando agentes](testing.md).
