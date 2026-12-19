# Changelog

Todas as mudanças relevantes deste pacote. O formato segue o
[Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o versionamento,
o [SemVer](https://semver.org/lang/pt-BR/).

## [Unreleased]

## [0.1.0] — 2026-12-19

Primeira versão. O núcleo de IA foi copiado do `tempest-fastapi-sdk` 1.3.0
(issue #1099 de lá), com os mesmos nomes públicos, sem nenhum import de
FastAPI, Starlette, SQLAlchemy ou Alembic, para um projeto Django (ou um
script) usar os mesmos agentes, RAG e providers. A base é o `tempest-common`.

### Adicionado

- `tempest_agents.agents`: `Agent`, ferramentas (`AgentTool`, as embutidas e
  `name_search_tool`), `testing` (`ScriptedBackend`, `FailingBackend`),
  memória (`FactStore`, `InMemoryFactStore`, `recall_prompt`), `AgentRunSink`
  e `InMemoryAgentRunSink`, skills, multiagente, ferramentas tipadas e saída
  estruturada.
- `tempest_agents.genai`: providers (`OllamaGenerator`,
  `OpenAICompatGenerator`, `AnthropicGenerator`, `hosted_generator`,
  `TextGenerator`), embeddings, saída estruturada, `AIChatPipeline`,
  moderação, tokens, imagem, visão, música, registro de modelos, hardware e
  métricas; `genai.audio` (STT, TTS, Bark, diarização, voiceprint) e
  `genai.rag` (`chunk_text`, `Retriever`, `HybridRetriever`,
  `InMemoryVectorStore`, `ChromaVectorStore`, `ChatMemory`, `WebSearch`,
  extração de páginas e PDF).
- `tempest_agents.errors`: `TempestAgentsError` e uma exceção por categoria
  (`InvalidInputError`, `NotFoundError`, `ForbiddenError`,
  `PayloadTooLargeError`), `make_error` e `register_error_factory`. O núcleo
  constrói toda recusa por `make_error`: sem registro sai a exceção própria;
  com uma factory registrada (o SDK registra as dele) sai a da factory, com a
  mesma mensagem, `code` e `details`.
- `genai.rag.ChatMemoryStore`: o `Protocol` que o `AIChatPipeline` aceita
  como memória (`ChatMemory` e o `PgChatMemory` do SDK o satisfazem).
- `genai.audio.VoiceIdentifier` e `IdentifiedVoice`: os `Protocol`s que o
  `ConversationTranscriber` aceita para identificar falantes (o
  `VoiceProfileService` do SDK os satisfaz).
- `OllamaSpeech.primed_speech_stream`: o caminho sem framework de
  `speech_response` (que continua, importando o Starlette só ao ser chamado).
- Extras que espelham os `[genai*]` do SDK, sem o prefixo (`[genai]` virou
  `[local]`), mais `[metrics]`, `[prometheus]`, `[cache]` e `[otel]`.
- Guard `tests/test_no_framework_import_guard.py`: todo módulo importa num
  subprocesso que recusa `fastapi`, `starlette`, `sqlalchemy` e `alembic`, e
  falha até se a tentativa for engolida por um `try`.
- Site bilíngue (PT-BR + EN-US), com uma receita de store no ORM do Django.
