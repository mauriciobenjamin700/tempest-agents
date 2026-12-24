---
description: "Use para ligar um modelo de verdade; contém OllamaGenerator, OpenAICompatGenerator, AnthropicGenerator, hosted_generator, os erros HTTP dos provedores e como testar com httpx.MockTransport."
---

# Provedores

Até aqui o "modelo" foi um `ScriptedBackend`. Esta página troca por um de
verdade. Os três clientes falam HTTP com `httpx` — nenhum precisa de extra
além da base:

| Classe | Fala com | Autenticação |
| --- | --- | --- |
| `OllamaGenerator` | um daemon Ollama (`http://localhost:11434`) | nenhuma |
| `OpenAICompatGenerator` | qualquer API no formato `/chat/completions` (OpenAI, DeepSeek, Gemini, OpenRouter, vLLM...) | `Authorization: Bearer` |
| `AnthropicGenerator` | a API de Messages da Anthropic (`/v1/messages`) | `x-api-key` |

Os três implementam `chat` e `chat_with_tools`, então qualquer um vai direto
no `Agent`. O construtor **não** faz chamada de rede: a primeira acontece no
primeiro `chat`.

!!! info "Como os exemplos rodam sem rede"
    Todo cliente aceita `transport=`, repassado ao `httpx`. Os exemplos passam
    um `httpx.MockTransport`: uma função que recebe o `httpx.Request` e
    devolve a resposta que o provedor daria. É também como você testa o seu
    código sem gastar token. Em produção, simplesmente não passe `transport`.

## Ollama

```bash
ollama pull qwen2.5:3b
```

```python
import asyncio
import json
from typing import Any

import httpx
from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import Agent, AgentContext, tool
from tempest_agents.genai import OllamaGenerator

TURNS: list[dict[str, Any]] = [
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Recife"}}}],
    },
    {"role": "assistant", "content": "Recife: 22 graus."},
]
bodies: list[dict[str, Any]] = []


def daemon(request: httpx.Request) -> httpx.Response:
    body: dict[str, Any] = json.loads(request.content)
    bodies.append(body)
    return httpx.Response(200, json={"message": TURNS[len(bodies) - 1], "done": True})


class CityArgs(BaseSchema):
    city: str = Field(description="City name.")


@tool("get_weather", "Get the current weather for a city.")
async def get_weather(args: CityArgs, context: AgentContext) -> str:
    return f"{args.city}: 22 graus"


async def main() -> None:
    generator = OllamaGenerator(
        "qwen2.5:3b",
        num_ctx=8192,
        transport=httpx.MockTransport(daemon),
    )
    run = await Agent(generator, tools=[get_weather]).run("Tempo no Recife?")
    print(run.output, run.tool_calls)  # Recife: 22 graus. ['get_weather']
    print(bodies[0]["options"])  # {'num_ctx': 8192}
    print([spec["function"]["name"] for spec in bodies[0]["tools"]])  # ['get_weather']
    print(bodies[1]["messages"][-1])  # {'role': 'tool', 'content': 'Recife: 22 graus'}


asyncio.run(main())
```

O que o exemplo mostra sobre o fio:

- O `Agent` chamou `POST /api/chat` duas vezes. Na primeira mandou o
  `tools` com o JSON-schema da ferramenta; o daemon respondeu com
  `tool_calls`.
- Na segunda, a saída da ferramenta foi como mensagem `role: tool`.
- `num_ctx=8192` saiu em `options` em **toda** chamada.

!!! warning "Passe `num_ctx` para agente"
    O `Agent` chama `chat_with_tools(messages, tools)` e nada mais, então o
    que não estiver no construtor do `OllamaGenerator` fica no default do
    daemon — inclusive a janela de contexto, que **corta o prompt em
    silêncio**. O prompt de um agente é o system prompt, toda spec de
    ferramenta e toda saída de ferramenta até ali: ele cresce rápido.
    `config=`, `options=`, `think=` e `truncate=` também viram default de
    toda chamada.

## APIs compatíveis com OpenAI

Uma classe para qualquer servidor que fala `/chat/completions`. O que muda é
o `base_url`:

```python
import asyncio

import httpx

from tempest_agents.genai import OpenAICompatGenerator

requests: list[httpx.Request] = []


def provider(request: httpx.Request) -> httpx.Response:
    requests.append(request)
    return httpx.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Olá!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    )


async def main() -> None:
    generator = OpenAICompatGenerator(
        "deepseek-chat",
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        transport=httpx.MockTransport(provider),
    )
    try:
        print(await generator.chat([{"role": "user", "content": "oi"}]))  # Olá!
    finally:
        await generator.aclose()
    print(requests[0].url)  # https://api.deepseek.com/chat/completions
    print(requests[0].headers["authorization"])  # Bearer sk-test


asyncio.run(main())
```

!!! tip "`api_key` vazia falha na hora"
    `OpenAICompatGenerator(..., api_key="")` levanta `ValueError` no
    construtor, onde a configuração é lida — e não como um `401` dentro do
    primeiro job em segundo plano. Vale para o `AnthropicGenerator` também.

### Quando o modelo recusa `temperature`

Alguns modelos só aceitam a própria `temperature` padrão e respondem `400`
para qualquer outra, com `error.param` igual a `temperature` e `error.code`
igual a `unsupported_value`. Sem tratamento, trocar o modelo por configuração
derruba chamadas que funcionavam.

O `OpenAICompatGenerator` repete essa chamada **uma vez, sem o campo**, e a
instância lembra: as próximas já saem sem `temperature`.

```python
import asyncio
import json
from typing import Any

import httpx

from tempest_agents.genai import OpenAICompatGenerator

temperatures: list[float | None] = []


def picky(request: httpx.Request) -> httpx.Response:
    body: dict[str, Any] = json.loads(request.content)
    temperatures.append(body.get("temperature"))
    if "temperature" in body:
        error = {
            "message": "Unsupported value: 'temperature'.",
            "type": "invalid_request_error",
            "param": "temperature",
            "code": "unsupported_value",
        }
        return httpx.Response(400, json={"error": error})
    message = {"role": "assistant", "content": "ok"}
    return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})


async def main() -> None:
    generator = OpenAICompatGenerator(
        "o3",
        api_key="sk-test",
        transport=httpx.MockTransport(picky),
    )
    messages = [{"role": "user", "content": "oi"}]
    try:
        print(await generator.chat(messages, temperature=0))  # ok
        print(await generator.chat(messages, temperature=0))  # ok
    finally:
        await generator.aclose()
    print(temperatures)  # [0, None, None]


asyncio.run(main())
```

Três requisições para duas chamadas: a primeira foi recusada e repetida, a
segunda já saiu sem o campo. A instância registra **um** warning, com o modelo
e o valor recusado:

```text
Model 'o3' refused temperature=0; repeating without it. This instance samples at the model's default from now on.
```

!!! warning "O valor pedido se perde"
    Quem pede `temperature=0` quer a mesma resposta para o mesmo prompt. Num
    modelo que recusa o campo, a resposta passa a vir da amostragem padrão
    dele. Se isso não serve para você, passe `drop_refused_temperature=False`:
    a chamada levanta `HostedAPIError` com o `400` do provedor.

Vale para `chat`, `generate`, `chat_with_tools`, `chat_structured`,
`complete_structured`, `stream_chat` e `stream_chat_with_tools`. No streaming a
recusa chega antes do primeiro pedaço de texto, então nada é repetido para
quem está lendo. Outro `400` não é repetido: quem decide são os campos `param`
e `code`, nunca o texto da mensagem.

## Anthropic

```python
import asyncio
import json

import httpx

from tempest_agents.genai import AnthropicGenerator

requests: list[httpx.Request] = []


def messages_api(request: httpx.Request) -> httpx.Response:
    requests.append(request)
    return httpx.Response(
        200,
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": [{"type": "text", "text": "Oi!"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2},
        },
    )


async def main() -> None:
    claude = AnthropicGenerator(
        "claude-haiku-5-5",
        api_key="sk-ant-test",
        transport=httpx.MockTransport(messages_api),
    )
    try:
        print(await claude.chat([{"role": "user", "content": "oi"}]))  # Oi!
    finally:
        await claude.aclose()
    print(requests[0].url)  # https://api.anthropic.com/v1/messages
    print(requests[0].headers["x-api-key"])  # sk-ant-test
    print(json.loads(requests[0].content)["max_tokens"])  # 16000


asyncio.run(main())
```

A API da Anthropic exige `max_tokens` em toda chamada; o cliente manda
`16000` (`DEFAULT_ANTHROPIC_MAX_TOKENS`) quando você não passa
`max_tokens=` no construtor.

## Escolher o provedor pelo nome do modelo: `hosted_generator`

Um serviço que hoje roda no Claude e amanhã no Gemini quer trocar **uma
variável de ambiente**, não a linha que constrói o cliente.
`hosted_generator` lê o provedor do nome do modelo e monta o cliente com o
endpoint e os campos que aquele provedor documenta:

```python
import asyncio

import httpx

from tempest_agents.genai import (
    HOSTED_PROVIDERS,
    OpenAICompatGenerator,
    hosted_generator,
    resolve_provider,
)

urls: list[str] = []


def provider(request: httpx.Request) -> httpx.Response:
    urls.append(str(request.url))
    message = {"role": "assistant", "content": "ok"}
    return httpx.Response(200, json={"choices": [{"index": 0, "message": message}]})


async def main() -> None:
    print(HOSTED_PROVIDERS)  # ('anthropic', 'openai', 'google', 'deepseek')
    print(resolve_provider("claude-sonnet-5-5"), resolve_provider("gemini-2.5-flash"))  # anthropic google

    for model in ("gpt-5", "gemini-2.5-flash", "deepseek-chat"):
        generator = hosted_generator(
            model, api_key="sk-test", transport=httpx.MockTransport(provider)
        )
        assert isinstance(generator, OpenAICompatGenerator)
        await generator.chat([{"role": "user", "content": "oi"}])
        await generator.aclose()
    for url in urls:
        print(url)


asyncio.run(main())
```

```text
https://api.openai.com/v1/chat/completions
https://generativelanguage.googleapis.com/v1beta/openai/chat/completions
https://api.deepseek.com/chat/completions
```

| Provedor | Prefixos do modelo | Cliente |
| --- | --- | --- |
| `anthropic` | `claude-` | `AnthropicGenerator` |
| `openai` | `gpt-`, `chatgpt-`, `o1`, `o3`, `o4` | `OpenAICompatGenerator` |
| `google` | `gemini-` | `OpenAICompatGenerator` no endpoint OpenAI-compatível do Gemini |
| `deepseek` | `deepseek-` | `OpenAICompatGenerator` |

Modelo fora desses prefixos (um *fine-tune*, um modelo atrás de um servidor
próprio) não é adivinhado: `resolve_provider` levanta `ValueError`, e você
passa `provider=` explicitamente.

## Quando o provedor responde erro

Um status de erro de um provedor hospedado vira uma subclasse de
`HostedAPIError` (que herda de `httpx.HTTPStatusError`, então quem já trata
essa continua funcionando):

| Exceção | Status | Vale repetir? |
| --- | --- | --- |
| `HostedAuthenticationError` | `401`, `403` | Não: a mesma chave falha igual |
| `HostedRateLimitError` | `429` | Sim, depois de `retry_after` segundos quando vier |
| `HostedServerError` | `5xx`, incluindo `529` | Sim, mais tarde, ou troque de provedor |

```python
import asyncio

import httpx
from tempest_common.http import RetryPolicy

from tempest_agents.genai import HostedRateLimitError, hosted_generator

calls: list[int] = []


def throttled(request: httpx.Request) -> httpx.Response:
    calls.append(1)
    return httpx.Response(
        429,
        headers={"retry-after": "7"},
        json={"error": {"type": "rate_limit_error", "message": "slow down"}},
    )


async def main() -> None:
    generator = hosted_generator(
        "claude-haiku-5-5",
        api_key="sk-ant-test",
        retry_policy=RetryPolicy(max_attempts=1),
        transport=httpx.MockTransport(throttled),
    )
    try:
        await generator.chat([{"role": "user", "content": "oi"}])
    except HostedRateLimitError as error:
        print(error.provider, error.status_code, error.retry_after)  # anthropic 429 7.0
        print(error.detail)  # slow down
    finally:
        await generator.aclose()
    print(len(calls))  # 1


asyncio.run(main())
```

!!! note "O cliente já repete antes de levantar"
    Sem `retry_policy=`, o cliente HTTP (o `HTTPClient` do `tempest-common`)
    usa a política padrão: medido com o mesmo `429`, foram **3** requisições
    (cerca de 1,5 s de backoff) antes do `HostedRateLimitError`. O exemplo
    passa `RetryPolicy(max_attempts=1)` para mostrar o erro de primeira.

## Recapitulando

- `OllamaGenerator` para modelo local via Ollama — passe `num_ctx`.
- `OpenAICompatGenerator` para qualquer `/chat/completions`;
  `AnthropicGenerator` para a Anthropic.
- `hosted_generator(modelo, api_key=...)` escolhe pelo prefixo do modelo.
- Erros: `HostedAuthenticationError`, `HostedRateLimitError`,
  `HostedServerError`.
- `transport=httpx.MockTransport(...)` testa tudo sem rede.
- Próximo passo: [Erros](errors.md).
