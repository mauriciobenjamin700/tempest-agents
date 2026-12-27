---
description: "Use local claude and agy CLIs as a backend for personal and study projects; covers safety defaults, FakeCLIRunner and scope limits."
---

# CLI providers

If you already pay for a coding assistant subscription (`claude` from
Anthropic or `agy` from Antigravity), you can reuse it in **personal and study
projects** without buying separate API credits. `ClaudeCLIGenerator` and
`AgyCLIGenerator` invoke the locally installed CLI in non-interactive print
mode (`-p --output-format json`) with zero extra dependencies in the base
package.

!!! warning "Scope: personal and study use only"
    These adapters target **local, personal and study** workflows only. They
    are **not** recommended or supported as multi-tenant production backends,
    incur subprocess latency on every call, and remain subject to each
    provider's subscription terms of service. For production services, use
    [Providers](providers.md) (`hosted_generator`, `OllamaGenerator`).

## Installation and local sign-in

No extra Python package is required — the adapters ship in the base
`tempest-agents` install. The CLI must be available on `PATH` and signed in to
your local account:

```bash
# Claude Code CLI
claude auth login

# Antigravity CLI
agy login
```

Before executing anything, the adapters resolve the executable via
`shutil.which`. When it is missing, they raise `NotFoundError` with code
`CLI_BINARY_NOT_FOUND`.

## Usage (with `FakeCLIRunner` to run without a binary)

Both `ClaudeCLIGenerator` and `AgyCLIGenerator` implement `ChatBackend` (they
plug straight into `Agent`) and `StructuredCompletionBackend`. The example
below uses `FakeCLIRunner` and `fake_which` so it runs with no CLI installed
and no network:

```python
import asyncio

from tempest_agents.agents import Agent
from tempest_agents.genai import (
    ClaudeCLIGenerator,
    FakeCLIRunner,
    cli_generator,
    cli_json_reply,
    fake_which,
)


async def main() -> None:
    runner = FakeCLIRunner([cli_json_reply("Hello from local CLI.")])
    gen = cli_generator(
        "claude",
        model="sonnet",
        system_prompt="Answer concisely.",
        effort="low",
        timeout=60.0,
        runner=runner,
        which=fake_which(),
    )
    run = await Agent(gen).run("Say hi")
    print(run.output)  # Hello from local CLI.
    print(isinstance(gen, ClaudeCLIGenerator))  # True
    print("--tools" in runner.calls[0].argv)  # True


asyncio.run(main())
```

With a real CLI installed, simply omit `runner=` and `which=`:

```python
# docs-example: skip (requires a locally installed and authenticated claude CLI)
import asyncio

from tempest_agents.genai import AgyCLIGenerator, ClaudeCLIGenerator


async def main() -> None:
    claude = ClaudeCLIGenerator(model="sonnet", timeout=90.0)
    print(await claude.generate("Explain async/await in two sentences."))

    agy = AgyCLIGenerator(effort="low", timeout=90.0)
    print(await agy.generate("Summarize list vs tuple."))


asyncio.run(main())
```

## Security defaults

- **No `shell=True`:** subprocesses always run via
  `asyncio.create_subprocess_exec` with an explicit argument vector.
- **Prompt on `stdin`:** prompts never appear in argv, keeping them out of `ps`
  listings and avoiding OS argument-length limits.
- **Sanitized environment:** only variables listed in
  `DEFAULT_CLI_ENV_ALLOWLIST` (`PATH`, `HOME`, `XDG_*`, locale, TLS certs...)
  are copied to the child process. Parent secrets (`OPENAI_API_KEY`,
  `ANTHROPIC_API_KEY`, `DATABASE_URL`, etc.) are not forwarded by default.
- **Tools disabled by default (`allow_tools=False`):**
  - `claude` receives `--tools ""`, `--safe-mode`, `--no-session-persistence`
    and `--permission-prompts none`;
  - `agy` receives `--sandbox` and `--disable-slash-commands`.
- **Timeout and cancellation:** expiring the timeout (or cancelling the task)
  calls `terminate()` on the child process and escalates to `kill()` if needed.

## Differences between `claude` and `agy`

| Aspect | `ClaudeCLIGenerator` | `AgyCLIGenerator` |
| --- | --- | --- |
| Default binary | `claude` | `agy` |
| `system_prompt` | Native `--system-prompt` flag | Prepended on `stdin` |
| Tools off | `--tools "" --safe-mode` | `--sandbox` |
| CLI timeout | Enforced by subprocess runner | `--print-timeout <N>s` + subprocess |
| Structured output | `--json-schema` | `--json-schema` |

## Typed errors

Every failure is created through `tempest_agents.errors.make_error`, so it
integrates with any factory registered by the host framework:

| Condition | Default class | `error.code` |
| --- | --- | --- |
| Binary missing on `PATH` | `NotFoundError` | `CLI_BINARY_NOT_FOUND` |
| CLI not signed in | `UnauthorizedError` | `CLI_NOT_AUTHENTICATED` |
| Quota or rate limit | `TooManyRequestsError` | `CLI_RATE_LIMITED` |
| Timeout expired | `InvalidInputError` | `CLI_TIMEOUT` |
| Non-zero exit or `is_error` | `InvalidInputError` | `CLI_EXIT_ERROR` |
| Invalid or incomplete JSON | `InvalidInputError` | `CLI_MALFORMED_OUTPUT` |
| Invalid config or blank prompt | `InvalidInputError` | `CLI_INVALID_INPUT` |

## Structured output

Both adapters also implement `complete_structured` and `chat_structured`,
forwarding the Pydantic model's JSON Schema via `--json-schema`:

```python
import asyncio

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.genai import (
    AgyCLIGenerator,
    FakeCLIRunner,
    cli_json_reply,
    fake_which,
)


class Summary(BaseSchema):
    topic: str = Field(description="Main topic.")


async def main() -> None:
    runner = FakeCLIRunner(
        [cli_json_reply("", structured_output={"topic": "billing"})]
    )
    gen = AgyCLIGenerator(runner=runner, which=fake_which())
    result = await gen.chat_structured(
        [{"role": "user", "content": "Invoice charged twice"}],
        Summary,
    )
    print(result.topic)  # billing


asyncio.run(main())
```
