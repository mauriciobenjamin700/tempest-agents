---
description: "Use to test an agent without a model; covers ScriptedBackend, FailingBackend, what the model saw on each turn and the asserts in tempest_agents.agents.testing."
---

# Testing agents

An agent's behavior depends on what the model decides, which makes it feel
untestable: you cannot assert on a 0.5B model's mood. But almost every bug
worth catching is in **your** code — a tool that mishandles an argument, a
budget that never fires, a memory that never reaches the prompt.

All of that is testable by **scripting the model's decisions**: you write
what it would answer and check what your agent did with it.

```python
from tempest_agents.agents.testing import ScriptedBackend
```

The module imports with no extra and no model.

## A test with `pytest`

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
    return f"{args.city}: 22 degrees"


async def test_the_agent_reads_the_tool_before_answering() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("get_weather", {"city": "Recife"}),
            replies("Recife is at 22 degrees."),
        ]
    )
    run = await Agent(backend, tools=[get_weather]).run("Weather in Recife?")

    assert_completed(run)
    assert_used_tools(run, "get_weather")
    assert backend.exhausted
    assert backend.messages_seen[1][-1] == {"role": "tool", "content": "Recife: 22 degrees"}


asyncio.run(test_the_agent_reads_the_tool_before_answering())
print("ok")  # ok
```

With `pytest-asyncio` in `asyncio_mode = "auto"`, the `async def test_...`
function runs on its own; the last line (`asyncio.run`) only exists so the
block runs as a script here.

- **`replies_with_tool(name, arguments)`** scripts the model asking for a
  tool; **`replies(text)`** scripts the final answer.
- **`assert_completed`** fails when the run did not end in `completed` — the
  assert everyone forgets, because a truncated run also carries `output`.
- **`assert_used_tools`** checks the tools called, in order.
- **`backend.exhausted`** checks the whole script was used. A test that
  scripts five turns and uses two is asserting less than it seems.
- **`backend.messages_seen`** is the conversation the model received on each
  turn, copied at call time. It is how you check what a tool's observation
  put in front of the model.

## What the backend records

| Attribute | What it holds |
| --- | --- |
| `calls` | how many times the model was called |
| `prompts` | the goal seen on each call |
| `system_prompts` | each call's system prompt — memory and skills show up here |
| `specs_seen` | the tool names offered on each call |
| `messages_seen` | each call's whole conversation |

```python
import asyncio

from tempest_agents.agents import DEFAULT_SYSTEM_PROMPT, Agent, InMemoryFactStore, facts_prompt
from tempest_agents.agents.testing import ScriptedBackend, replies


async def main() -> None:
    store = InMemoryFactStore()
    await store.put("language", "en-US")
    backend = ScriptedBackend([replies("Hello!")])
    prompt = DEFAULT_SYSTEM_PROMPT + await facts_prompt(store)
    await Agent(backend, system_prompt=prompt).run("Say hello.")

    print(backend.calls)  # 1
    print(backend.prompts)  # ['Say hello.']
    print(backend.system_prompts[0].endswith("- language: en-US"))  # True
    print(backend.specs_seen)  # [[]]


asyncio.run(main())
```

## The error path

`FailingBackend` raises on every call. Use it to prove your layer handles
`stop_reason="error"` instead of letting the exception escape:

```python
import asyncio

from tempest_agents.agents import Agent
from tempest_agents.agents.testing import FailingBackend


async def main() -> None:
    run = await Agent(FailingBackend("timeout talking to the model")).run("Hi")
    print(run.stop_reason, run.output)  # error RuntimeError: timeout talking to the model


asyncio.run(main())
```

## Several requests in one turn

`replies_with_tools` scripts the model asking for several tools at once,
with a `tool_call` for each; `tool_steps` returns only the tool steps:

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
                tool_call("shout", {"text": "hi"}),
                tool_call("shout", {"text": "bye"}),
            ),
            replies("HI and BYE."),
        ]
    )
    run = await Agent(backend, tools=[text_tool("shout", "Upper-case text.", shout)]).run("Shout.")
    print([step.output for step in tool_steps(run)])  # ['HI', 'BYE']


asyncio.run(main())
```

!!! tip "And if I want to know whether the model picks the right tool?"
    The script cannot answer that — it is a question about the model, not
    about your code. Run against a small local model in a separate, marked
    test (`@pytest.mark.model`), outside the fast suite.

## Recap

- `ScriptedBackend([...])` plays the model; `replies` and
  `replies_with_tool` write the script.
- `assert_completed`, `assert_used_tools`, `failed_steps`, `tool_steps` and
  `backend.exhausted` check what the agent did.
- `messages_seen` and `system_prompts` show what the model read.
- `FailingBackend` tests the error path.
- Next step: [RAG](rag.md).
