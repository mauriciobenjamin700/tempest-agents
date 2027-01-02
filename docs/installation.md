---
description: "Como instalar o tempest-agents com uv ou pip, o que vem na base e o que cada extra acrescenta (modelo local, RAG, áudio, ChromaDB...)."
---

# Instalação

Python **3.12 ou mais novo**.

=== "uv"

    ```bash
    uv add tempest-agents
    ```

=== "pip"

    ```bash
    pip install tempest-agents
    ```

## O que vem na base

A base traz três dependências diretas, sem teto de versão (um teto aqui
travaria o lock de todo projeto que instala o pacote):

| Dependência | Piso |
| --- | --- |
| `httpx` | `>=0.28.1` |
| `pydantic` | `>=2.13.5` |
| `tempest-common` | `>=0.3.0` |

Só com a base você já tem o `Agent`, as ferramentas, a memória, o RAG com
`InMemoryVectorStore`, o `AIChatPipeline`, os erros e os três clientes HTTP de
modelo — `OllamaGenerator`, `OpenAICompatGenerator` e `AnthropicGenerator`.
Medido numa venv vazia com `uv pip install tempest-agents` (sem extra): 13
pacotes instalados, nenhum deles `torch`, `fastapi`, `starlette` ou
`sqlalchemy`, e os exemplos de [Agentes](agents.md), [Provedores](providers.md)
e [Erros](errors.md) rodaram ali.

## Conferindo

```python
import tempest_agents
from tempest_agents.agents import Agent
from tempest_agents.genai import OllamaGenerator
from tempest_agents.genai.rag import InMemoryVectorStore

print(tempest_agents.__version__)  # 0.10.1
print(Agent.__name__, OllamaGenerator.__name__, len(InMemoryVectorStore()))  # Agent OllamaGenerator 0
```

## Os extras

Cada extra traz o pacote pesado de uma capacidade. Todo import opcional
acontece dentro da função que precisa dele, então `import tempest_agents.genai`
funciona sem extra nenhum; o que falta só aparece quando você **usa** a
capacidade, como um `ImportError` dizendo qual extra instalar:

```text
ImportError: Hybrid search requires the optional [rag] extra (rank-bm25). Install with: pip install tempest-agents[rag]
```

(Mensagem medida chamando `HybridRetriever.index` numa venv só com a base.)

| Extra | Para quê | Traz |
| --- | --- | --- |
| `[audio]` | transcrição (`SpeechToText`) | `faster-whisper`, `torch` |
| `[cache]` | cache de embedding e de geração no Redis, e `RedisFactStore` | `redis` |
| `[chroma]` | `ChromaVectorStore` e `ChatMemory` | `chromadb` |
| `[decision-http]` | modelo de decisão atrás de um servidor `/v1/systemone` (`SystemOneHTTPDecisionModel`) | `httpx` (já na base) |
| `[decision-local]` | modelo de decisão do Hugging Face neste processo, com commit fixado (`TransformersDecisionModel`) | `transformers>=5.17.0`, `torch`, `huggingface-hub>=1.5.0`, `safetensors`, `accelerate` |
| `[decision-tabular]` | modelo tabular exportado para ONNX (`TabularDecisionModel`, `write_decision_manifest`) | `ort-vision-sdk`, `onnx` |
| `[decision-vision]` | classificador e detector como modelo de decisão (`VisionDecisionModel`, `DetectionDecisionModel`) | `ort-vision-sdk` |
| `[diarization]` | quem falou quando (`SpeakerDiarizer`) | `sherpa-onnx`, `sherpa-onnx-core`, `numpy` |
| `[hosted]` | `AnthropicGenerator`, `OpenAICompatGenerator`, `hosted_generator` | `httpx` (já na base) |
| `[hub]` | baixar e listar modelos do Hugging Face | `huggingface-hub` |
| `[image]` | geração de imagem (`ImageGenerator`) | `diffusers`, `pillow`, `tempest-common[image]` |
| `[local]` | modelos do Hugging Face rodando nesta máquina (`TextGenerator`, `Embedder`) | `transformers`, `torch`, `accelerate`, `safetensors`, `huggingface-hub` |
| `[mcp]` | ferramentas de um servidor MCP no agente (`MCPToolset`) e as suas num FastMCP (`AgentToolAdapter`) | `fastmcp` |
| `[metrics]` | sonda de hardware (CPU, RAM, GPU NVIDIA) | `psutil`, `nvidia-ml-py` |
| `[ollama]` | `OllamaGenerator`, `OllamaEmbedder`, `OllamaSpeech` | `httpx` (já na base) |
| `[onnx]` | embeddings em ONNX Runtime (`OnnxEmbedder`) | `onnxruntime`, `tokenizers` |
| `[otel]` | spans OpenTelemetry das chamadas de modelo | `opentelemetry-sdk` |
| `[prometheus]` | contadores Prometheus (`GenAIMetrics`) | `prometheus-client` |
| `[quant]` | quantização em 4/8 bits | `bitsandbytes` |
| `[rag]` | busca na web, extração de página, PDF e busca híbrida (BM25) | `httpx`, `trafilatura`, `pymupdf`, `rank-bm25` |
| `[sound]` | geração de áudio por difusão (`AudioGenerator`) | `diffusers` |
| `[structured]` | saída JSON garantida por gramática em modelo local | `lm-format-enforcer` |
| `[tts-coqui]` | síntese de voz com Coqui XTTS | `coqui-tts`, `torch`, `torchaudio`, `torchcodec`, `six` |
| `[video]` | geração de vídeo Image-to-Video e encode MP4 em memória (`VideoGenerator`) | `av>=11.0.0`, `diffusers>=0.39.0`, `pillow>=13.0.0`, `sentencepiece>=0.2.0`, `tempest-common[image]>=0.3.0` |
| `[vlm]` | modelos de visão (`VisionTextGenerator`) | `pillow`, `torchvision`, `tempest-common[image]` |

!!! tip "`[ollama]`, `[hosted]` e `[decision-http]` não trazem nada novo hoje"
    Os três só declaram `httpx`, que já está na base. Declare-os mesmo
    assim: se um dia o cliente precisar de outro pacote, ele entra no extra e
    o seu `pyproject.toml` continua certo.

!!! warning "`torch` só por quatro caminhos"
    `[local]`, `[decision-local]`, `[audio]` e `[tts-coqui]` trazem `torch`
    (centenas de MB). Um agente sobre Ollama ou sobre uma API hospedada não
    precisa de nenhum deles, e os modelos de decisão por HTTP, tabular e de
    visão também não.

## Vindo do `tempest-fastapi-sdk`

Os extras têm os mesmos pacotes e pisos dos extras `[genai*]` do SDK, sem o
prefixo `genai-`. O `[genai]` do SDK virou `[local]`, porque é o que roda
modelo nesta máquina. O mapa completo e o que ficou no SDK estão em
[Vindo do tempest-fastapi-sdk](from-sdk.md).

## Recapitulando

- `uv add tempest-agents` instala a base: agente, RAG em memória e os
  clientes de Ollama, OpenAI-compatível e Anthropic.
- Extra só para o que é pesado: modelo local, áudio, ChromaDB, BM25.
- Próximo passo: [Agentes](agents.md).
