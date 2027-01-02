---
description: "How to install tempest-agents with uv or pip, what the base brings and what each extra adds (local models, RAG, audio, ChromaDB...)."
---

# Installation

Python **3.12 or newer**.

=== "uv"

    ```bash
    uv add tempest-agents
    ```

=== "pip"

    ```bash
    pip install tempest-agents
    ```

## What the base brings

The base has three direct dependencies, with no upper bound (a cap here
would cap the lock of every project that installs the package):

| Dependency | Floor |
| --- | --- |
| `httpx` | `>=0.28.1` |
| `pydantic` | `>=2.13.5` |
| `tempest-common` | `>=0.3.0` |

With the base alone you already have `Agent`, tools, memory, RAG with
`InMemoryVectorStore`, `AIChatPipeline`, the errors and the three HTTP model
clients — `OllamaGenerator`, `OpenAICompatGenerator` and
`AnthropicGenerator`. Measured in an empty venv with
`uv pip install tempest-agents` (no extra): 13 packages installed, none of
them `torch`, `fastapi`, `starlette` or `sqlalchemy`, and the examples of
[Agents](agents.md), [Providers](providers.md) and [Errors](errors.md) ran
there.

## Checking

```python
import tempest_agents
from tempest_agents.agents import Agent
from tempest_agents.genai import OllamaGenerator
from tempest_agents.genai.rag import InMemoryVectorStore

print(tempest_agents.__version__)  # 0.10.1
print(Agent.__name__, OllamaGenerator.__name__, len(InMemoryVectorStore()))  # Agent OllamaGenerator 0
```

## The extras

Each extra brings the heavy package of one capability. Every optional import
happens inside the function that needs it, so `import tempest_agents.genai`
works with no extra at all; what is missing only shows up when you **use**
the capability, as an `ImportError` naming the extra to install:

```text
ImportError: Hybrid search requires the optional [rag] extra (rank-bm25). Install with: pip install tempest-agents[rag]
```

(Message measured by calling `HybridRetriever.index` in a venv with the base
only.)

| Extra | What for | Brings |
| --- | --- | --- |
| `[audio]` | transcription (`SpeechToText`) | `faster-whisper`, `torch` |
| `[cache]` | embedding and generation cache in Redis, and `RedisFactStore` | `redis` |
| `[chroma]` | `ChromaVectorStore` and `ChatMemory` | `chromadb` |
| `[decision-http]` | a decision model behind a `/v1/systemone` server (`SystemOneHTTPDecisionModel`) | `httpx` (already in the base) |
| `[decision-local]` | a Hugging Face decision model in this process, pinned to a commit (`TransformersDecisionModel`) | `transformers>=5.17.0`, `torch`, `huggingface-hub>=1.5.0`, `safetensors`, `accelerate` |
| `[decision-tabular]` | a tabular model exported to ONNX (`TabularDecisionModel`, `write_decision_manifest`) | `ort-vision-sdk`, `onnx` |
| `[decision-vision]` | a classifier and a detector as decision models (`VisionDecisionModel`, `DetectionDecisionModel`) | `ort-vision-sdk` |
| `[diarization]` | who spoke when (`SpeakerDiarizer`) | `sherpa-onnx`, `sherpa-onnx-core`, `numpy` |
| `[hosted]` | `AnthropicGenerator`, `OpenAICompatGenerator`, `hosted_generator` | `httpx` (already in the base) |
| `[hub]` | download and list Hugging Face models | `huggingface-hub` |
| `[image]` | image generation (`ImageGenerator`) | `diffusers`, `pillow`, `tempest-common[image]` |
| `[local]` | Hugging Face models running on this host (`TextGenerator`, `Embedder`) | `transformers`, `torch`, `accelerate`, `safetensors`, `huggingface-hub` |
| `[mcp]` | an MCP server's tools in the agent (`MCPToolset`) and yours on a FastMCP (`AgentToolAdapter`) | `fastmcp` |
| `[metrics]` | hardware probe (CPU, RAM, NVIDIA GPU) | `psutil`, `nvidia-ml-py` |
| `[ollama]` | `OllamaGenerator`, `OllamaEmbedder`, `OllamaSpeech` | `httpx` (already in the base) |
| `[onnx]` | embeddings on ONNX Runtime (`OnnxEmbedder`) | `onnxruntime`, `tokenizers` |
| `[otel]` | OpenTelemetry spans around model calls | `opentelemetry-sdk` |
| `[prometheus]` | Prometheus counters (`GenAIMetrics`) | `prometheus-client` |
| `[quant]` | 4/8-bit quantization | `bitsandbytes` |
| `[rag]` | web search, page extraction, PDF and hybrid search (BM25) | `httpx`, `trafilatura`, `pymupdf`, `rank-bm25` |
| `[sound]` | diffusion audio generation (`AudioGenerator`) | `diffusers` |
| `[structured]` | grammar-enforced JSON output on a local model | `lm-format-enforcer` |
| `[tts-coqui]` | speech synthesis with Coqui XTTS | `coqui-tts`, `torch`, `torchaudio`, `torchcodec`, `six` |
| `[video]` | Image-to-Video generation and in-memory MP4 encoding (`VideoGenerator`) | `av>=11.0.0`, `diffusers>=0.39.0`, `pillow>=13.0.0`, `sentencepiece>=0.2.0`, `tempest-common[image]>=0.3.0` |
| `[vlm]` | vision models (`VisionTextGenerator`) | `pillow`, `torchvision`, `tempest-common[image]` |

!!! tip "`[ollama]`, `[hosted]` and `[decision-http]` bring nothing new today"
    All three only declare `httpx`, which is already in the base. Declare them
    anyway: if the client ever needs another package, it goes into the extra
    and your `pyproject.toml` stays right.

!!! warning "`torch` only through four paths"
    `[local]`, `[decision-local]`, `[audio]` and `[tts-coqui]` bring `torch`
    (hundreds of MB). An agent over Ollama or a hosted API needs none of them,
    and neither do the HTTP, tabular and vision decision models.

## Coming from `tempest-fastapi-sdk`

The extras carry the same packages and floors as the SDK's `[genai*]`
extras, minus the `genai-` prefix. The SDK's `[genai]` became `[local]`,
because that is the one that runs models on this host. The full map and
what stayed in the SDK are in
[Coming from tempest-fastapi-sdk](from-sdk.md).

## Recap

- `uv add tempest-agents` installs the base: agent, in-memory RAG and the
  Ollama, OpenAI-compatible and Anthropic clients.
- Extras only for what is heavy: local models, audio, ChromaDB, BM25.
- Next step: [Agents](agents.md).
