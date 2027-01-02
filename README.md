# tempest-agents

> **Docs:** [PT-BR](https://mauriciobenjamin700.github.io/tempest-agents/) · [EN-US](https://mauriciobenjamin700.github.io/tempest-agents/en/)

Framework-free AI building blocks: agents with tools, RAG, hosted and
self-hosted model providers (Ollama, OpenAI-compatible APIs, Anthropic),
embeddings, speech and structured output. No FastAPI, Starlette, SQLAlchemy
or Alembic — it runs the same in a FastAPI service, a Django view or a plain
script.

## Install

```bash
uv add tempest-agents                 # base: agents, in-memory RAG, Ollama/OpenAI-compatible/Anthropic clients
uv add "tempest-agents[rag,chroma]"   # + web search, PDF, BM25 hybrid search, ChromaDB
```

Python 3.12+. The base depends on `httpx`, `pydantic` and `tempest-common`
only; every heavy runtime (`torch`, `transformers`, `chromadb`,
`faster-whisper`...) sits behind an extra and is imported inside the
function that needs it.

## What is in it

| Subpackage | What for |
| --- | --- |
| `tempest_agents.agents` | `Agent`, typed tools (`@tool`), memory (`FactStore`, `fact_tools`, `recall_prompt`), structured output, delegation (`agent_tool`), run sinks |
| `tempest_agents.agents.testing` | `ScriptedBackend`, `FailingBackend` and asserts to test an agent without a model |
| `tempest_agents.decisions` | decision models: typed questions in, probabilities out — HTTP, in-memory judge, pinned transformers, tabular ONNX, vision; `DecisionPolicy`, `evaluate_decisions`, `decision_tool` |
| `tempest_agents.genai` | `OllamaGenerator`, `OpenAICompatGenerator`, `AnthropicGenerator`, `hosted_generator`, `ClaudeCLIGenerator`, `AgyCLIGenerator`, `recommend_model`, `AIChatPipeline`, embeddings, moderation, tokens, image, video (`VideoGenerator`) and vision |
| `tempest_agents.genai.rag` | `chunk_text`, `Retriever`, `HybridRetriever`, `InMemoryVectorStore`, `ChromaVectorStore`, `ChatMemory`, `VectorStore`/`ChatMemoryStore` protocols, web search |
| `tempest_agents.genai.audio` | transcription, speech synthesis, diarization |
| `tempest_agents.errors` | `TempestError` (re-exported from `tempest-common`) and `register_error_factory`, to raise your framework's exception instead |

The package root only exports `__version__`.

## Example

The `ScriptedBackend` plays the model, so this runs without a model or
network. Swap it for `OllamaGenerator("qwen2.5:3b", num_ctx=8192)` or
`hosted_generator("claude-sonnet-5-5", api_key=...)` to use a real one.

```python
import asyncio

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.agents import Agent, AgentContext, tool
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool


class WeatherArgs(BaseSchema):
    city: str = Field(description="City name.")


@tool("get_weather", "Get the current weather for a city.")
async def get_weather(args: WeatherArgs, context: AgentContext) -> str:
    return f"{args.city}: 22 degrees"


async def main() -> None:
    backend = ScriptedBackend(
        [
            replies_with_tool("get_weather", {"city": "Recife"}),
            replies("It is 22 degrees in Recife."),
        ]
    )
    run = await Agent(backend, tools=[get_weather]).run("Weather in Recife?")
    print(run.output)  # It is 22 degrees in Recife.
    print(run.tool_calls, run.stop_reason)  # ['get_weather'] completed


asyncio.run(main())
```

## Coming from tempest-fastapi-sdk

This is the SDK's AI core, moved out so non-FastAPI projects can use it. A
FastAPI service that uses the SDK changes nothing: the SDK keeps exporting
the same names from its usual paths. Routers (`make_genai_router`,
`make_agent_router`...), the admin panel and the SQLAlchemy stores
(`PgVectorStore`, `DbFactStore`...) stay in the SDK. The extras are the SDK's
`[genai*]` extras without the `genai-` prefix, and `[genai]` became
`[local]`. Details:
[Coming from tempest-fastapi-sdk](https://mauriciobenjamin700.github.io/tempest-agents/en/from-sdk/).

## Extras

| Extra | What for |
| --- | --- |
| `[audio]` | transcription (`faster-whisper`, `torch`) |
| `[cache]` | Redis embedding and generation cache, `RedisFactStore` (`redis`) |
| `[chroma]` | `ChromaVectorStore`, `ChatMemory` (`chromadb`) |
| `[decision-http]` | decision model behind a `/v1/systemone` server (`httpx`, already in the base) |
| `[decision-local]` | Hugging Face decision model pinned to a commit (`transformers>=5.17.0`, `torch`, `huggingface-hub`, `safetensors`, `accelerate`) |
| `[decision-tabular]` | tabular ONNX decision model (`ort-vision-sdk`, `onnx`) |
| `[decision-vision]` | classifier/detector decision model (`ort-vision-sdk`) |
| `[diarization]` | speaker diarization (`sherpa-onnx`, `sherpa-onnx-core`, `numpy`) |
| `[hosted]` | Anthropic / OpenAI-compatible clients (`httpx`, already in the base) |
| `[hub]` | Hugging Face Hub downloads and cache (`huggingface-hub`) |
| `[image]` | image generation (`diffusers`, `pillow`, `tempest-common[image]`) |
| `[local]` | Hugging Face models on this host (`transformers`, `torch`, `accelerate`, `safetensors`, `huggingface-hub`) |
| `[mcp]` | MCP server tools in an agent, and agent tools on a FastMCP server (`fastmcp`) |
| `[metrics]` | hardware probe (`psutil`, `nvidia-ml-py`) |
| `[ollama]` | Ollama clients (`httpx`, already in the base) |
| `[onnx]` | ONNX Runtime embeddings (`onnxruntime`, `tokenizers`) |
| `[otel]` | OpenTelemetry spans (`opentelemetry-sdk`) |
| `[prometheus]` | Prometheus counters (`prometheus-client`) |
| `[quant]` | 4/8-bit quantization (`bitsandbytes`) |
| `[rag]` | web search, page extraction, PDF, BM25 hybrid search (`httpx`, `trafilatura`, `pymupdf`, `rank-bm25`) |
| `[sound]` | diffusion audio generation (`diffusers`) |
| `[structured]` | grammar-enforced JSON on local models (`lm-format-enforcer`) |
| `[tts-coqui]` | Coqui XTTS speech synthesis (`coqui-tts`, `torch`, `torchaudio`, `torchcodec`, `six`) |
| `[video]` | Image-to-Video generation and in-memory MP4 encoding (`av`, `diffusers`, `pillow`, `sentencepiece`, `tempest-common[image]`) — [guide (PT-BR)](https://mauriciobenjamin700.github.io/tempest-agents/video-generation/) · [guide (EN-US)](https://mauriciobenjamin700.github.io/tempest-agents/en/video-generation/) |
| `[vlm]` | vision-language models (`pillow`, `torchvision`, `tempest-common[image]`) |

## Development

```bash
make install      # uv sync --all-extras --group docs
make check        # ruff + format check + mypy --strict + pytest
make docs-build   # mkdocs build --strict (PT-BR + EN)
make smoke        # build the wheel and import it in a clean venv
```

Releases run locally (`make release`, `make publish`, `make docs-deploy`);
nothing in this repository depends on GitHub Actions. `make publish` takes
the PyPI token at a hidden prompt or as one line on stdin
(`<secret command> | make publish VERSION=X.Y.Z`) and refuses to start with
`UV_PUBLISH_TOKEN` exported, so only the `uv publish` step ever sees it.

## License

MIT
