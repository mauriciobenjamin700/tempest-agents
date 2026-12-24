---
description: "Use to plug in a real model; covers OllamaGenerator, OpenAICompatGenerator, AnthropicGenerator, hosted_generator, the providers' HTTP errors and testing with httpx.MockTransport."
---

# Providers

So far the "model" has been a `ScriptedBackend`. This page swaps it for a
real one. The three clients speak HTTP through `httpx` — none needs an extra
beyond the base:

| Class | Talks to | Authentication |
| --- | --- | --- |
| `OllamaGenerator` | an Ollama daemon (`http://localhost:11434`) | none |
| `OpenAICompatGenerator` | any API in the `/chat/completions` format (OpenAI, DeepSeek, Gemini, OpenRouter, vLLM...) | `Authorization: Bearer` |
| `AnthropicGenerator` | Anthropic's Messages API (`/v1/messages`) | `x-api-key` |

All three implement `chat` and `chat_with_tools`, so any of them goes
straight into `Agent`. The constructor makes **no** network call: the first
one happens on the first `chat`.

!!! info "How the examples run without network"
    Every client takes `transport=`, passed on to `httpx`. The examples pass
    an `httpx.MockTransport`: a function that receives the `httpx.Request`
    and returns the response the provider would give. It is also how you
    test your own code without spending tokens. In production, just leave
    `transport` out.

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
    {"role": "assistant", "content": "Recife: 22 degrees."},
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
    return f"{args.city}: 22 degrees"


async def main() -> None:
    generator = OllamaGenerator(
        "qwen2.5:3b",
        num_ctx=8192,
        transport=httpx.MockTransport(daemon),
    )
    run = await Agent(generator, tools=[get_weather]).run("Weather in Recife?")
    print(run.output, run.tool_calls)  # Recife: 22 degrees. ['get_weather']
    print(bodies[0]["options"])  # {'num_ctx': 8192}
    print([spec["function"]["name"] for spec in bodies[0]["tools"]])  # ['get_weather']
    print(bodies[1]["messages"][-1])  # {'role': 'tool', 'content': 'Recife: 22 degrees'}


asyncio.run(main())
```

What the example shows about the wire:

- `Agent` called `POST /api/chat` twice. The first time it sent `tools` with
  the tool's JSON schema; the daemon answered with `tool_calls`.
- The second time, the tool's output went as a `role: tool` message.
- `num_ctx=8192` went out in `options` on **every** call.

!!! warning "Pass `num_ctx` for an agent"
    `Agent` calls `chat_with_tools(messages, tools)` and nothing else, so
    whatever is not in the `OllamaGenerator` constructor stays at the
    daemon's default — including the context window, which **truncates the
    prompt silently**. An agent's prompt is the system prompt, every tool
    spec and every tool output so far: it grows fast. `config=`, `options=`,
    `think=` and `truncate=` also become defaults for every call.

## OpenAI-compatible APIs

One class for any server that speaks `/chat/completions`. What changes is
the `base_url`:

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
                    "message": {"role": "assistant", "content": "Hello!"},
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
        print(await generator.chat([{"role": "user", "content": "hi"}]))  # Hello!
    finally:
        await generator.aclose()
    print(requests[0].url)  # https://api.deepseek.com/chat/completions
    print(requests[0].headers["authorization"])  # Bearer sk-test


asyncio.run(main())
```

!!! tip "An empty `api_key` fails right away"
    `OpenAICompatGenerator(..., api_key="")` raises `ValueError` in the
    constructor, where the configuration is read — not as a `401` inside the
    first background job. The same holds for `AnthropicGenerator`.

### When the model refuses `temperature`

Some models accept only their own default `temperature` and answer `400` to
any other, with `error.param` equal to `temperature` and `error.code` equal to
`unsupported_value`. Left alone, switching the model by configuration breaks
calls that used to work.

`OpenAICompatGenerator` repeats that call **once, without the field**, and the
instance remembers: the next ones already go out without `temperature`.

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
    messages = [{"role": "user", "content": "hi"}]
    try:
        print(await generator.chat(messages, temperature=0))  # ok
        print(await generator.chat(messages, temperature=0))  # ok
    finally:
        await generator.aclose()
    print(temperatures)  # [0, None, None]


asyncio.run(main())
```

Three requests for two calls: the first was refused and repeated, the second
already went out without the field. The instance logs **one** warning, with the
model and the refused value:

```text
Model 'o3' refused temperature=0; repeating without it. This instance samples at the model's default from now on.
```

!!! warning "The value you asked for is lost"
    Whoever asks for `temperature=0` wants the same answer for the same
    prompt. On a model that refuses the field, the answer comes from its
    default sampling instead. If that does not work for you, pass
    `drop_refused_temperature=False`: the call raises `HostedAPIError` with
    the provider's `400`.

It covers `chat`, `generate`, `chat_with_tools`, `chat_structured`,
`complete_structured`, `stream_chat` and `stream_chat_with_tools`. On a stream
the refusal arrives before the first piece of text, so nothing is replayed to
whoever is reading. Another `400` is not repeated: the `param` and `code`
fields decide, never the message text.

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
            "content": [{"type": "text", "text": "Hi!"}],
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
        print(await claude.chat([{"role": "user", "content": "hi"}]))  # Hi!
    finally:
        await claude.aclose()
    print(requests[0].url)  # https://api.anthropic.com/v1/messages
    print(requests[0].headers["x-api-key"])  # sk-ant-test
    print(json.loads(requests[0].content)["max_tokens"])  # 16000


asyncio.run(main())
```

The Anthropic API requires `max_tokens` on every call; the client sends
`16000` (`DEFAULT_ANTHROPIC_MAX_TOKENS`) when you do not pass `max_tokens=`
to the constructor.

## Pick the provider from the model name: `hosted_generator`

A service that runs on Claude today and on Gemini tomorrow wants to change
**one environment variable**, not the line that builds the client.
`hosted_generator` reads the provider off the model name and builds the
client with the endpoint and fields that provider documents:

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
        await generator.chat([{"role": "user", "content": "hi"}])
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

| Provider | Model prefixes | Client |
| --- | --- | --- |
| `anthropic` | `claude-` | `AnthropicGenerator` |
| `openai` | `gpt-`, `chatgpt-`, `o1`, `o3`, `o4` | `OpenAICompatGenerator` |
| `google` | `gemini-` | `OpenAICompatGenerator` on Gemini's OpenAI-compatible endpoint |
| `deepseek` | `deepseek-` | `OpenAICompatGenerator` |

A model outside those prefixes (a fine-tune, a model behind your own server)
is not guessed: `resolve_provider` raises `ValueError`, and you pass
`provider=` explicitly.

## When the provider answers with an error

An error status from a hosted provider becomes a subclass of
`HostedAPIError` (which inherits from `httpx.HTTPStatusError`, so code that
already handles that keeps working):

| Exception | Status | Worth retrying? |
| --- | --- | --- |
| `HostedAuthenticationError` | `401`, `403` | No: the same key fails the same way |
| `HostedRateLimitError` | `429` | Yes, after `retry_after` seconds when present |
| `HostedServerError` | `5xx`, including `529` | Yes, later, or fail over to another provider |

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
        await generator.chat([{"role": "user", "content": "hi"}])
    except HostedRateLimitError as error:
        print(error.provider, error.status_code, error.retry_after)  # anthropic 429 7.0
        print(error.detail)  # slow down
    finally:
        await generator.aclose()
    print(len(calls))  # 1


asyncio.run(main())
```

!!! note "The client already retries before raising"
    Without `retry_policy=`, the HTTP client (`tempest-common`'s
    `HTTPClient`) uses the default policy: measured with the same `429`, it
    made **3** requests (about 1.5 s of backoff) before the
    `HostedRateLimitError`. The example passes `RetryPolicy(max_attempts=1)`
    to show the error on the first try.

## Recap

- `OllamaGenerator` for a local model through Ollama — pass `num_ctx`.
- `OpenAICompatGenerator` for any `/chat/completions`; `AnthropicGenerator`
  for Anthropic.
- `hosted_generator(model, api_key=...)` picks by the model prefix.
- Errors: `HostedAuthenticationError`, `HostedRateLimitError`,
  `HostedServerError`.
- `transport=httpx.MockTransport(...)` tests everything without network.
- Next step: [Errors](errors.md).
