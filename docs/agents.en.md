---
description: "Use to build an AI agent with tools; covers stop_reason, budget, typed tools, tool errors, memory, structured output and delegation."
---

# Agents

An **agent** takes a goal, decides what to do, calls tools and reports what
it did. That last part is what sets it apart from a chat: the run comes back
with a **step-by-step trace** — arguments, outputs, timings, failures.

```python
from tempest_agents.agents import Agent
```

The module imports with no extra. The weight is in the model **you** inject.

!!! info "Every example on this page runs without a model"
    The examples use `ScriptedBackend` from `tempest_agents.agents.testing`:
    a backend where you write what the model would answer. Each block runs in
    milliseconds, without network, and the package's suite executes all of
    them. To plug in a real model, swap the backend — see
    [Providers](providers.md).

## The first agent

One tool, one goal, one run:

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
    return f"{args.city}: 22 degrees, clear sky"


async def main() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("get_weather", {"city": "Recife"}),
            replies("It is 22 degrees in Recife, with a clear sky."),
        ]
    )
    agent = Agent(backend, tools=[get_weather])
    run: AgentRun = await agent.run("What is the weather in Recife?")

    print(run.output)  # It is 22 degrees in Recife, with a clear sky.
    print(run.tool_calls)  # ['get_weather']
    print([(step.kind, step.name) for step in run.steps])  # [('model', 'chat'), ('tool', 'get_weather'), ('model', 'chat')]


asyncio.run(main())
```

Piece by piece:

1. **`WeatherArgs`** describes the arguments. Its JSON schema is what the
   model reads, and the agent **validates** what the model sent before
   calling your function.
2. **`@tool(name, description)`** turns the function into an `AgentTool`.
   The function receives a validated `WeatherArgs` instance and the run's
   `AgentContext`.
3. **The backend** answered twice: first asking for the tool, then with the
   final text.
4. **The trace** shows the three steps: the model asked for the tool, the
   tool ran, the model read the result and answered.

The model **executes nothing**: it returns a request
(`get_weather`, `{"city": "Recife"}`). The agent runs the function, appends
the output to the conversation as a `tool` message and asks again. When the
model answers without asking for a tool, the loop closes.

!!! tip "The tool description is what matters"
    The model chooses by `description` — it is the only text it reads about
    the tool. It deserves more care than the implementation.

!!! warning "One name, one tool"
    The model calls a tool by name, so the name decides which handler runs.
    Two **different** tools with the same name — in `tools`, `load_skill` or
    any `Skill`'s tools — make `Agent` raise `ValueError` naming it, at
    construction; the same goes for two skills with one name and for
    `AIChatPipeline`. The check runs again on every turn, so a tool appended
    later to `agent.tools` or `skill.tools` is refused too. Listing the
    **same** object twice (a tool two skills share) is not a duplicate. When
    you combine an MCP server's tools with local ones, give the toolset a
    `prefix` (or an `include`) so the names cannot collide.

!!! warning "`agent.run` is a coroutine"
    Outside an `async` function, use `asyncio.run(main())`. In an
    `async def` Django view or a FastAPI endpoint you are already in an async
    context: call `await agent.run(...)` directly.

## Always check `stop_reason`

`run.succeeded` is `True` only when the **model** decided it was done. The
other reasons are the agent cutting the run short:

| `stop_reason` | What happened |
| --- | --- |
| `completed` | The model answered with text, without asking for another tool. |
| `max_steps` | The step budget ran out first. |
| `timeout` | The time budget ran out first. |
| `max_tool_calls` | The tool-call budget ran out first. |
| `error` | The model backend failed. |
| `blocked` | Moderation rejected the goal or the answer. |
| `empty_response` | The model ended its turn with neither text nor a tool call. |

```python
import asyncio

from tempest_agents.agents import Agent
from tempest_agents.agents.testing import FailingBackend


async def main() -> None:
    run = await Agent(FailingBackend("ollama is down")).run("What is the weather?")
    print(run.succeeded)  # False
    print(run.stop_reason)  # error
    print(run.output)  # RuntimeError: ollama is down


asyncio.run(main())
```

The backend went down and the agent **did not raise**: the failure became
`stop_reason="error"`, with the message in `output`. In a view, that is the
difference between a well-written `503` and a `500` with a traceback.

!!! warning "A truncated run still carries text"
    The `output` of a cut run is the last thing the model said — partial
    work, not a final answer. Check `run.succeeded` before showing `output`
    as the answer.

## Budget

The natural stopping rule — "the model decided it was done" — is exactly
what a confused model fails to follow. `AgentBudget` sets ceilings:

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
    return f"{args.city}: 22 degrees"


async def main() -> None:
    stubborn = ScriptedBackend(
        [replies_with_tool("get_weather", {"city": "Recife"})],
        repeat_last=True,
    )
    agent = Agent(stubborn, tools=[get_weather], budget=AgentBudget(max_steps=4))
    run = await agent.run("What is the weather?")
    print(run.stop_reason, run.succeeded)  # max_steps False
    print(repr(run.output))  # ''


asyncio.run(main())
```

`repeat_last=True` makes the backend ask for the tool forever — the model
that never stops. With `max_steps=4` the run ends in `max_steps`, with an
empty `output`, because it never got to write text.

| Field | Default | What it bounds |
| --- | --- | --- |
| `max_steps` | `12` | steps: model turns plus tool calls |
| `max_seconds` | `120.0` | wall-clock time; `None` disables it |
| `max_tool_calls` | `None` | tool calls; `None` bounds by steps alone |

Steps alone are not enough: a tool can hang without spending a single step.
That is why every model and tool call runs under the time **left** on the
clock and is cancelled when it runs out:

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
    run = await agent.run("Look up x.")
    print(run.stop_reason, run.seconds < 1.5)  # timeout True


asyncio.run(main())
```

The tool sleeps 3 s; the run stopped in `timeout` before that (0.75 s
measured: the 0.5 s budget plus a short grace the agent gives the tool to
wind down).

`text_tool` is the shortcut for a tool with a single `text` argument and no
Pydantic model — the function receives the raw arguments `dict`.

## When a tool fails

A tool error does not bring the run down: it becomes an **observation** the
model reads and recovers from. Raise `AgentToolError` with a message written
for the model:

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
    return "Recife: 22 degrees"


async def main() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("get_weather", {"city": "Olinda"}),
            replies_with_tool("get_weather", {"city": "Recife"}),
            replies("There is no station in Olinda; Recife is at 22 degrees."),
        ]
    )
    run = await Agent(backend, tools=[get_weather]).run("Weather in Olinda?")
    print(run.stop_reason, run.tool_calls)  # completed ['get_weather', 'get_weather']
    print([step.error for step in failed_steps(run)])  # ['AgentToolError: no station in Olinda; try Recife']

    broken = ScriptedBackend([replies_with_tool("get_weather", {}), replies("ok")])
    run = await Agent(broken, tools=[get_weather]).run("Weather?")
    print(failed_steps(run)[0].error)  # AgentToolError: invalid arguments for get_weather: city: Field required


asyncio.run(main())
```

- The first call failed, the model read the error and tried again — the run
  ended `completed`, with the failed step recorded in the trace.
- An invalid argument (the missing `city`) is refused **before** your
  function runs, with Pydantic's message handed back to the model.

!!! danger "An arbitrary exception does not leak to the model"
    An `AgentToolError` message reaches the model as written. **Any other**
    exception (a `KeyError`, a database error) reaches it only as
    `tool failed: <Type>`: its text can carry a DSN or a token, and the model
    repeats what it reads. `Agent(..., expose_tool_errors=True)` changes that
    for development.

## Memory

"The agent should remember" hides three different needs:

| Layer | Lives | What for | Piece |
| --- | --- | --- | --- |
| Scratchpad | one run | park a finding for a later step | `scratchpad_tools()` |
| Facts | forever, editable | a truth: preference, account id, policy | `FactStore`, `fact_tools`, `facts_prompt` |
| Recall | forever, approximate | past conversations that **might** matter | `recall_prompt` over a chat memory |

### Facts

A fact is keyed: you can list it, correct it, delete it and show users what
the system believes about them.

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
            replies("Noted: enterprise plan."),
        ]
    )
    system_prompt = DEFAULT_SYSTEM_PROMPT + await facts_prompt(store, subject="user-42")
    agent = Agent(
        backend,
        tools=fact_tools(store, subject="user-42"),
        system_prompt=system_prompt,
    )
    run = await agent.run("My plan is enterprise, remember that.")

    print(agent.tool_names)  # ['fact_remember', 'fact_recall', 'fact_list', 'fact_forget']
    print(run.output)  # Noted: enterprise plan.
    print("America/Recife" in backend.system_prompts[0])  # True
    print([(fact.key, fact.value) for fact in await store.all(subject="user-42")])  # [('plan', 'enterprise'), ('timezone', 'America/Recife')]
    print(await store.all(subject="user-7"))  # []


asyncio.run(main())
```

- `facts_prompt` injects the facts into the system prompt: the model cannot
  forget to consult them.
- `fact_tools` gives the model tools to write, read, list and forget.
  `allow_forget=False` drops the last one.
- `subject` keeps facts per user. Without it, everyone shares one namespace
  — right for a single-purpose agent, wrong for anything per user.

!!! tip "Facts that survive a restart"
    `InMemoryFactStore` vanishes when the process restarts. With Redis, swap it
    for `RedisFactStore` (`[cache]` extra): one hash per `subject`, so every
    replica reads the same facts. In your own database, `FactStore` is a
    four-method `Protocol` (`get`, `put`, `forget`, `all`): any class with them
    works. The [Django recipe](recipes/django.md) implements one on the Django
    ORM.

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

The example uses `fakeredis`, which keeps the data in memory, so it runs without
a server. In production pass the real client:
`Redis.from_url("redis://localhost:6379/0")`, from `redis.asyncio`.

### Recall

`recall_prompt` searches a chat memory for what **looks** related to the goal
and returns a system-prompt block. It takes any object with
`search(*, user_id, query, top_k)` (`SupportsMemorySearch`) — `ChatMemory`
(ChromaDB, `[chroma]` extra) or your own:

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
            content="I prefer short answers.",
            role="user",
            chat_id="chat-1",
            similarity=0.91,
            score=0.91,
        )
        return [hit][:top_k]


async def main() -> None:
    block = await recall_prompt(StaticMemory(), "summarize the report", user_id="user-42")
    print(block.strip().splitlines())  # ['Possibly relevant from earlier conversations:', '- I prefer short answers.']


asyncio.run(main())
```

Recall is approximate, which is why the heading says "possibly". If the
memory backend fails, `recall_prompt` logs a `WARNING` and returns an empty
block: the agent goes on without memory instead of failing.

## Structured output

When you want an object rather than text, `run_structured` gives the agent
an answer tool shaped like your Pydantic model. Calling that tool is how the
model finishes:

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
    run = await Agent(backend).run_structured("Read the invoice.", Invoice)
    print(FINAL_ANSWER_TOOL)  # final_answer
    print(run.has_data)  # True
    print(run.data)  # customer='ACME' total_cents=12990


asyncio.run(main())
```

`run.data` is a validated `Invoice`, or `None` with the reason in
`run.parse_error`.

## Delegation: an agent as another agent's tool

`agent_tool` exposes a specialist agent as a tool. The child's trace hangs
off the parent's step:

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
            [replies_with_tool("ask_geo", {"goal": "State of sao paolo?"}), replies("It is SP.")]
        ),
        tools=[agent_tool(geo, description="Answers questions about cities.")],
        run_sink=sink,
    )
    run = await assistant.run("Which state is sao paolo in?")

    print(run.output, run.tool_calls)  # It is SP. ['ask_geo']
    print(run.steps[1].kind, [child.name for child in run.steps[1].children])  # agent ['chat', 'search_names', 'chat']
    print([kept.agent for kept in sink.recent()])  # ['agent', 'geo']


asyncio.run(main())
```

- The tool is named `ask_<agent name>` by default; its argument is a
  self-contained `goal`, because the specialist cannot see the parent's
  conversation.
- `name_search_tool` searches a known list tolerating typos (`sao paolo` →
  São Paulo), over `tempest-common`'s `FuzzyIndex`.
- `InMemoryAgentRunSink` keeps the latest runs, newest first. `run_sink=`
  takes any `async def sink(run: AgentRun) -> None` — a sink failure never
  brings the run down.

## Recap

- `Agent(backend, tools=[...])` + `await agent.run(goal)` → `AgentRun` with
  `output`, `steps`, `tool_calls` and `stop_reason`.
- Check `run.succeeded`; `AgentBudget` guarantees every run ends.
- Typed tools with `@tool`; errors for the model with `AgentToolError`.
- Memory: scratchpad, facts (`FactStore`) and recall (`recall_prompt`).
- `run_structured` for an object; `agent_tool` to delegate.
- Next step: [Testing agents](testing.md).
