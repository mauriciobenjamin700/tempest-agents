---
description: "Use para testar um agente sem modelo; contém ScriptedBackend, FailingBackend, o que o modelo viu em cada volta e os asserts de tempest_agents.agents.testing."
---

# Testando agentes

O comportamento de um agente depende do que o modelo decide, e isso parece
intestável: não dá para fazer assert no humor de um modelo de 0,5B. Mas quase
todo defeito que vale pegar está no **seu** código — uma ferramenta que trata
mal um argumento, um orçamento que nunca dispara, uma memória que não chega
ao prompt.

Tudo isso se testa **roteirizando as decisões do modelo**: você escreve o que
ele responderia e verifica o que o seu agente fez com isso.

```python
from tempest_agents.agents.testing import ScriptedBackend
```

O módulo importa sem extra e sem modelo.

## Um teste com `pytest`

```python title="test_weather_agent.py"
import asyncio

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import Agent, AgentContext, tool
from tempest_agents.agents.testing import (
    ScriptedBackend,
    assert_completed,
    assert_used_tools,
    replies,
    replies_with_tool,
)


class CityArgs(BaseSchema):
    city: str = Field(description="City name.")


@tool("get_weather", "Get the current weather for a city.")
async def get_weather(args: CityArgs, context: AgentContext) -> str:
    return f"{args.city}: 22 graus"


async def test_the_agent_reads_the_tool_before_answering() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("get_weather", {"city": "Recife"}),
            replies("Em Recife faz 22 graus."),
        ]
    )
    run = await Agent(backend, tools=[get_weather]).run("Tempo no Recife?")

    assert_completed(run)
    assert_used_tools(run, "get_weather")
    assert backend.exhausted
    assert backend.messages_seen[1][-1] == {"role": "tool", "content": "Recife: 22 graus"}


asyncio.run(test_the_agent_reads_the_tool_before_answering())
print("ok")  # ok
```

Com `pytest-asyncio` em `asyncio_mode = "auto"`, a função `async def test_...`
roda sozinha; a última linha (`asyncio.run`) só existe para o bloco rodar
como script aqui.

- **`replies_with_tool(nome, argumentos)`** roteiriza o modelo pedindo uma
  ferramenta; **`replies(texto)`** roteiriza a resposta final.
- **`assert_completed`** falha se a execução não terminou em `completed` — o
  assert que todo mundo esquece, porque uma execução truncada também traz
  `output`.
- **`assert_used_tools`** confere as ferramentas chamadas, na ordem.
- **`backend.exhausted`** confere que o roteiro inteiro foi usado. Um teste
  que roteiriza cinco voltas e usa duas está verificando menos do que parece.
- **`backend.messages_seen`** é a conversa que o modelo recebeu em cada
  volta, copiada no momento da chamada. É como você verifica o que a
  observação de uma ferramenta pôs na frente do modelo.

## O que o backend grava

| Atributo | O que guarda |
| --- | --- |
| `calls` | quantas vezes o modelo foi chamado |
| `prompts` | o objetivo visto em cada chamada |
| `system_prompts` | o system prompt de cada chamada — memória e skills aparecem aqui |
| `specs_seen` | os nomes das ferramentas oferecidas em cada chamada |
| `messages_seen` | a conversa inteira de cada chamada |

```python
import asyncio

from tempest_agents.agents import DEFAULT_SYSTEM_PROMPT, Agent, InMemoryFactStore, facts_prompt
from tempest_agents.agents.testing import ScriptedBackend, replies


async def main() -> None:
    store = InMemoryFactStore()
    await store.put("language", "pt-BR")
    backend = ScriptedBackend([replies("Olá!")])
    prompt = DEFAULT_SYSTEM_PROMPT + await facts_prompt(store)
    await Agent(backend, system_prompt=prompt).run("Diga olá.")

    print(backend.calls)  # 1
    print(backend.prompts)  # ['Diga olá.']
    print(backend.system_prompts[0].endswith("- language: pt-BR"))  # True
    print(backend.specs_seen)  # [[]]


asyncio.run(main())
```

## O caminho de erro

`FailingBackend` levanta em toda chamada. Use para provar que a sua camada
trata `stop_reason="error"` em vez de deixar a exceção escapar:

```python
import asyncio

from tempest_agents.agents import Agent
from tempest_agents.agents.testing import FailingBackend


async def main() -> None:
    run = await Agent(FailingBackend("timeout talking to the model")).run("Oi")
    print(run.stop_reason, run.output)  # error RuntimeError: timeout talking to the model


asyncio.run(main())
```

## Vários pedidos numa volta

`replies_with_tools` roteiriza o modelo pedindo várias ferramentas de uma vez,
com `tool_call` para cada uma; `tool_steps` devolve só os passos de
ferramenta:

```python
import asyncio
from typing import Any

from tempest_agents.agents import Agent, AgentContext, text_tool
from tempest_agents.agents.testing import (
    ScriptedBackend,
    replies,
    replies_with_tools,
    tool_call,
    tool_steps,
)


async def shout(arguments: dict[str, Any], context: AgentContext) -> str:
    return str(arguments["text"]).upper()


async def main() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tools(
                tool_call("shout", {"text": "oi"}),
                tool_call("shout", {"text": "tchau"}),
            ),
            replies("OI e TCHAU."),
        ]
    )
    run = await Agent(backend, tools=[text_tool("shout", "Upper-case text.", shout)]).run("Grite.")
    print([step.output for step in tool_steps(run)])  # ['OI', 'TCHAU']


asyncio.run(main())
```

!!! tip "E se eu quiser saber se o modelo escolhe a ferramenta certa?"
    Isso o roteiro não responde — é pergunta sobre o modelo, não sobre o seu
    código. Rode contra um modelo local pequeno num teste separado, marcado
    (`@pytest.mark.model`), fora da suíte rápida.

## Recapitulando

- `ScriptedBackend([...])` faz o papel do modelo; `replies` e
  `replies_with_tool` escrevem o roteiro.
- `assert_completed`, `assert_used_tools`, `failed_steps`, `tool_steps` e
  `backend.exhausted` verificam o que o agente fez.
- `messages_seen` e `system_prompts` mostram o que o modelo leu.
- `FailingBackend` testa o caminho de erro.
- Próximo passo: [RAG](rag.md).
