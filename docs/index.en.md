---
description: "What tempest-agents is, who it is for (FastAPI, Django or a script) and the map of its subpackages: agents, RAG, providers and errors."
---

# tempest-agents

**AI agents, RAG and model providers — without a web framework.**

`tempest-fastapi-sdk` started with everything together: agents, RAG, Ollama,
Anthropic, and also FastAPI and SQLAlchemy. Anyone who only wanted an agent
in a Django project got FastAPI thrown in.

`tempest-agents` is the AI part, on its own. It does not import FastAPI,
Starlette, SQLAlchemy or Alembic, and it runs the same in a FastAPI service,
a Django view or a script.

```python
import asyncio

from tempest_agents.agents import Agent
from tempest_agents.agents.testing import ScriptedBackend, replies


async def main() -> None:
    agent = Agent(ScriptedBackend([replies("Hello! I am an agent.")]))
    run = await agent.run("Say hello.")
    print(run.output)  # Hello! I am an agent.
    print(run.stop_reason)  # completed


asyncio.run(main())
```

`ScriptedBackend` plays the model: you write what it answers. That is how
every example in these docs runs without downloading a model and without
network. Switching to a real model means replacing that line with an
`OllamaGenerator("qwen2.5:3b")` or an `AnthropicGenerator(...)` — see
[Providers](providers.md).

!!! info "Coming from `tempest-fastapi-sdk`?"
    Nothing changes in your code: the SDK keeps exporting the same names
    from the usual paths. See
    [Coming from tempest-fastapi-sdk](from-sdk.md).

## What is in it

| Subpackage | What for |
| --- | --- |
| [`tempest_agents.agents`](agents.md) | `Agent`, typed tools, memory, structured output, delegation between agents |
| [`tempest_agents.agents.testing`](testing.md) | `ScriptedBackend`, `FailingBackend` and asserts to test an agent without a model |
| [`tempest_agents.decisions`](decisions.md) | decision models: typed questions in, probabilities out, policy, evaluation and agent tool |
| [`tempest_agents.genai`](providers.md) | `OllamaGenerator`, `OpenAICompatGenerator`, `AnthropicGenerator`, `hosted_generator`, `AIChatPipeline`, embeddings, moderation, tokens |
| [`tempest_agents.genai` on this machine](local-models.md) | `VisionTextGenerator`, `VisionLocator`, `OnnxEmbedder`, `ClassifierModerator`, `choose_threshold` |
| [`tempest_agents.genai.rag`](rag.md) | `chunk_text`, `Retriever`, `HybridRetriever`, `InMemoryVectorStore`, `ChromaVectorStore`, `ChatMemory` |
| `tempest_agents.genai.audio` | transcription, speech synthesis and diarization (extras `[audio]`, `[tts-coqui]`, `[diarization]`) |
| [`tempest_agents.errors`](errors.md) | `TempestError` (from `tempest-common`) and the translation point to your framework's exception |

The package root only has `__version__`: every public name comes from its
subpackage.

## Where to start

1. [Installation](installation.md) — the base and the extras.
2. [Agents](agents.md) — the first agent, tools, budget and memory.
3. [Testing agents](testing.md) — the same agent under test, without a model.
4. [RAG](rag.md) — search over your own content.
5. [Providers](providers.md) — Ollama, OpenAI-compatible APIs and Anthropic.
6. [Errors](errors.md) and the [Django recipe](recipes/django.md).

## Recap

- `tempest-agents` = the AI of `tempest-fastapi-sdk`, without a web
  framework.
- Minimal base: `pydantic`, `httpx` and `tempest-common`. Local models,
  audio and ChromaDB come through extras.
- Next step: [Installation](installation.md).
