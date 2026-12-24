---
description: "Para quem já usa o tempest-fastapi-sdk: de onde cada subpacote veio, o mapa dos extras [genai*] e o que ficou no SDK (routers, admin, stores SQLAlchemy)."
---

# Vindo do tempest-fastapi-sdk

O núcleo de IA do `tempest-fastapi-sdk` mora aqui agora. Se o seu serviço é
FastAPI e usa o SDK, **não mude nada**: o desenho é o SDK depender do
`tempest-agents` e continuar exportando os mesmos nomes dos caminhos de
sempre (`tempest_fastapi_sdk.agents.Agent`, `tempest_fastapi_sdk.genai.OllamaGenerator`...).

Instale o `tempest-agents` direto quando o projeto **não** é FastAPI — um
projeto Django, um worker, um script.

## De onde veio cada subpacote

| No SDK | Aqui |
| --- | --- |
| `tempest_fastapi_sdk.agents` | `tempest_agents.agents` |
| `tempest_fastapi_sdk.agents.testing` | `tempest_agents.agents.testing` |
| `tempest_fastapi_sdk.genai` | `tempest_agents.genai` |
| `tempest_fastapi_sdk.genai.rag` | `tempest_agents.genai.rag` |
| `tempest_fastapi_sdk.genai.audio` | `tempest_agents.genai.audio` |
| o cliente de `tempest_fastapi_sdk.mcp` (`MCPToolset`) | `tempest_agents.mcp` — veja [MCP](mcp.md) |
| as exceções HTTP que o núcleo levantava (`ValidationException`...) | `tempest_agents.errors` — veja [Erros](errors.md) |

Os nomes que vieram são os mesmos. A única troca de comportamento é a das
exceções: aqui o núcleo levanta `TempestError` (do `tempest-common`), a não ser que uma
factory esteja registrada — e é registrando as dele que o SDK mantém as
mesmas exceções HTTP de antes.

## O mapa dos extras

| Extra do SDK | Extra aqui |
| --- | --- |
| `[fastmcp]` | `[mcp]` |
| `[genai]` | `[local]` |
| `[genai-audio]` | `[audio]` |
| `[genai-chroma]` | `[chroma]` |
| `[genai-diarization]` | `[diarization]` |
| `[genai-hosted]` | `[hosted]` |
| `[genai-hub]` | `[hub]` |
| `[genai-image]` | `[image]` |
| `[genai-ollama]` | `[ollama]` |
| `[genai-onnx]` | `[onnx]` |
| `[genai-quant]` | `[quant]` |
| `[genai-rag]` | `[rag]` — sem `pgvector` |
| `[genai-sound]` | `[sound]` |
| `[genai-structured]` | `[structured]` |
| `[genai-tts-coqui]` | `[tts-coqui]` |
| `[genai-vlm]` | `[vlm]` |

Os extras `[genai*]` têm os mesmos pacotes e os mesmos pisos do SDK. Mais
quatro levam o nome que já tinham no SDK, só com os pacotes que o núcleo de
IA lê: `[cache]` (`redis`), `[metrics]` (`psutil`, `nvidia-ml-py`), `[otel]`
(`opentelemetry-sdk`) e `[prometheus]` (`prometheus-client`).

## O que ficou no SDK

Tudo o que depende de FastAPI, Starlette ou SQLAlchemy:

| Ficou no SDK | Por quê | Aqui, o equivalente |
| --- | --- | --- |
| `make_genai_router`, `make_agent_router`, `make_ai_chat_router`, `make_voice_router` | são routers FastAPI | a sua view chama `Agent`/`AIChatPipeline` direto ([receita Django](recipes/django.md)) |
| `mount_mcp`, `add_agent_tools`, `add_fastapi_routes`, `mcp_principal` | montam o servidor FastMCP na sua app FastAPI | `AgentToolAdapter` num `FastMCP` que você roda ([MCP](mcp.md)) |
| painel admin | é FastAPI + SQLAlchemy | — |
| `genai.usage` | grava uso em tabela SQLAlchemy | — |
| `PgVectorStore`, `PgChatMemory` | pgvector via SQLAlchemy | `InMemoryVectorStore`, `ChromaVectorStore`, `ChatMemory`, ou o seu `VectorStore`/`ChatMemoryStore` |
| `DbFactStore`, `DbAgentRunSink` | SQLAlchemy | `RedisFactStore`, `InMemoryFactStore`, `InMemoryAgentRunSink`, ou o seu `FactStore`/`AgentRunSink` |
| `municipality_search_tool` | depende do módulo `geo` do SDK | `name_search_tool` sobre o seu índice |
| perfis de voz (`VoiceProfileService`) | models SQLAlchemy | `VoiceEmbedder`, `pack_embedding`/`unpack_embedding`, `cosine_similarity` e `VoiceMatch`, sobre a sua tabela |

## Recapitulando

- Serviço FastAPI com o SDK: nada muda.
- Outro framework: `uv add tempest-agents` e os mesmos nomes, sob
  `tempest_agents`.
- Extras: tire o prefixo `genai-`; `[genai]` virou `[local]`.
- Router, admin e stores SQLAlchemy continuam no SDK.
