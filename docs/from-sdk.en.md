---
description: "For tempest-fastapi-sdk users: where each subpackage came from, the map of the [genai*] extras and what stayed in the SDK (routers, admin, SQLAlchemy stores)."
---

# Coming from tempest-fastapi-sdk

The AI core of `tempest-fastapi-sdk` lives here now. If your service is
FastAPI and uses the SDK, **change nothing**: the design is for the SDK to
depend on `tempest-agents` and keep exporting the same names from the usual
paths (`tempest_fastapi_sdk.agents.Agent`,
`tempest_fastapi_sdk.genai.OllamaGenerator`...).

Install `tempest-agents` directly when the project is **not** FastAPI — a
Django project, a worker, a script.

## Where each subpackage came from

| In the SDK | Here |
| --- | --- |
| `tempest_fastapi_sdk.agents` | `tempest_agents.agents` |
| `tempest_fastapi_sdk.agents.testing` | `tempest_agents.agents.testing` |
| `tempest_fastapi_sdk.genai` | `tempest_agents.genai` |
| `tempest_fastapi_sdk.genai.rag` | `tempest_agents.genai.rag` |
| `tempest_fastapi_sdk.genai.audio` | `tempest_agents.genai.audio` |
| the client in `tempest_fastapi_sdk.mcp` (`MCPToolset`) | `tempest_agents.mcp` — see [MCP](mcp.md) |
| the HTTP exceptions the core used to raise (`ValidationException`...) | `tempest_agents.errors` — see [Errors](errors.md) |

The names that moved are the same. The only behavior change is the exceptions:
here the core raises `TempestError` (from `tempest-common`), unless a factory is registered —
and registering its own is how the SDK keeps the same HTTP exceptions as
before.

## The extras map

| SDK extra | Extra here |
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
| `[genai-rag]` | `[rag]` — without `pgvector` |
| `[genai-sound]` | `[sound]` |
| `[genai-structured]` | `[structured]` |
| `[genai-tts-coqui]` | `[tts-coqui]` |
| `[genai-vlm]` | `[vlm]` |

The `[genai*]` extras carry the same packages and the same floors as the
SDK. Four more keep the name they already had in the SDK, with only the
packages the AI core reads: `[cache]` (`redis`), `[metrics]` (`psutil`,
`nvidia-ml-py`), `[otel]` (`opentelemetry-sdk`) and `[prometheus]`
(`prometheus-client`).

## What stayed in the SDK

Everything that depends on FastAPI, Starlette or SQLAlchemy:

| Stayed in the SDK | Why | Here, the equivalent |
| --- | --- | --- |
| `make_genai_router`, `make_agent_router`, `make_ai_chat_router`, `make_voice_router` | they are FastAPI routers | your view calls `Agent`/`AIChatPipeline` directly ([Django recipe](recipes/django.md)) |
| `mount_mcp`, `add_agent_tools`, `add_fastapi_routes`, `mcp_principal` | they mount the FastMCP server in your FastAPI app | `AgentToolAdapter` on a `FastMCP` you run ([MCP](mcp.md)) |
| admin panel | it is FastAPI + SQLAlchemy | — |
| `genai.usage` | records usage in a SQLAlchemy table | — |
| `PgVectorStore`, `PgChatMemory` | pgvector through SQLAlchemy | `InMemoryVectorStore`, `ChromaVectorStore`, `ChatMemory`, or your own `VectorStore`/`ChatMemoryStore` |
| `DbFactStore`, `DbAgentRunSink` | SQLAlchemy | `RedisFactStore`, `InMemoryFactStore`, `InMemoryAgentRunSink`, or your own `FactStore`/`AgentRunSink` |
| `municipality_search_tool` | depends on the SDK's `geo` module | `name_search_tool` over your own index |
| voice profiles (`VoiceProfileService`) | SQLAlchemy models | `VoiceEmbedder`, `pack_embedding`/`unpack_embedding`, `cosine_similarity` and `VoiceMatch`, over your own table |

## Recap

- FastAPI service with the SDK: nothing changes.
- Another framework: `uv add tempest-agents` and the same names, under
  `tempest_agents`.
- Extras: drop the `genai-` prefix; `[genai]` became `[local]`.
- Router, admin and SQLAlchemy stores stay in the SDK.
