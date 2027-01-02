---
description: "Referência de API gerada das docstrings, um subpacote do tempest-agents por página."
---

# Referência

Gerada das docstrings (em inglês), um subpacote por página. A raiz
`tempest_agents` só exporta `__version__`.

| Página | O que cobre |
| --- | --- |
| [`tempest_agents.agents`](reference/agents.md) | `Agent`, ferramentas, memória, skills, delegação, saída estruturada, laços |
| [`tempest_agents.agents.testing`](reference/testing.md) | `ScriptedBackend`, `FailingBackend` e os asserts |
| [`tempest_agents.decisions`](reference/decisions.md) | perguntas e respostas, backends (HTTP, judge, transformers, tabular, visão), `DecisionPolicy`, `evaluate_decisions`, `decision_tool` |
| [`tempest_agents.errors`](reference/errors.md) | `TempestError`, `ErrorKindEnum`, `make_error`, `register_error_factory` (reexportados do `tempest-common`) |
| [`tempest_agents.genai`](reference/genai.md) | provedores, embeddings, `AIChatPipeline`, moderação, tokens, imagem, vídeo, visão, hardware |
| [`tempest_agents.genai.audio`](reference/audio.md) | transcrição, síntese de voz, diarização |
| [`tempest_agents.genai.rag`](reference/rag.md) | `chunk_text`, `Retriever`, `HybridRetriever`, vector stores, memória de chat, busca na web |
| [`tempest_agents.mcp`](reference/mcp.md) | `MCPToolset`, `AgentToolAdapter` (extra `[mcp]`) |
