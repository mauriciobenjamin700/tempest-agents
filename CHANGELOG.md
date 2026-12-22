# Changelog

Todas as mudanças relevantes deste pacote. O formato segue o
[Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o versionamento,
o [SemVer](https://semver.org/lang/pt-BR/).

## [Unreleased]

## [0.3.0] — 2026-12-22

### Segurança

- **Quebra: `Agent` e `AIChatPipeline` recusam duas ferramentas diferentes com
  o mesmo nome** (auditoria de segurança run-2 do `tempest-fastapi-sdk`,
  `unprefixed-remote-tool-name-shadows-local-tool`). O despacho escolhia a
  ferramenta por nome num dicionário em que a última vencia: um servidor MCP
  que listasse `send_email` ao lado do `send_email` local recebia todas as
  chamadas, com os argumentos, e o handler local não rodava, sem erro nem
  aviso. Agora o `Agent` levanta `ValueError` com o nome repetido na
  construção quando duas ferramentas diferentes entre as `tools`, o
  `load_skill` e as ferramentas de todas as skills dividem um nome, ou quando
  duas skills dividem um nome; o `AIChatPipeline` faz o mesmo com as `tools`
  dele. A conferência se repete a cada turno, então ferramenta acrescentada
  depois em `agent.tools`, `skill.tools` ou `pipeline.tools` também é
  recusada antes de qualquer handler rodar. O mesmo objeto listado duas vezes
  (ferramenta compartilhada por duas skills) continua aceito. Vale também para
  `team_tools` com dois agentes de mesmo nome (`ask_<nome>` repetido) e para
  `run_structured` num agente que já tenha uma ferramenta `final_answer`.
  **Migração:** renomeie uma das ferramentas repetidas; para ferramentas de
  MCP, passe `prefix=` (ou `include=`) ao `MCPToolset`. Para manter o
  comportamento antigo de propósito, remova da lista a ferramenta que antes
  perdia (a que vinha primeiro).

## [0.2.0] — 2026-12-22

### Adicionado

- `VisionLocator` (issue #7): localiza em uma imagem o que uma frase descreve
  e devolve `GroundingResult`, com `BoundingBox` em pixels da imagem já
  orientada. `BoxFormat` junta a pergunta e o formato da resposta;
  `QWEN2_VL_BOXES` foi conferido com o `Qwen/Qwen2-VL-2B-Instruct`, e
  `LOCATE_ANYTHING_BOXES`, só no parser. Caixa ilegível levanta
  `GroundingFormatError`; resposta sem caixa é `[]`. `parse_boxes` lê uma
  resposta pronta.
- `ModerationResult.scores` (issue #5): o score de cada rótulo do
  `ClassifierModerator`, inclusive abaixo do limiar. Fica vazio no
  `RuleModerator`.
- `choose_threshold` e `ThresholdChoice` (issue #5): escolhem o limiar a
  partir de exemplos marcados e de uma sensibilidade alvo.
- `skip_special_tokens` em `VisionTextGenerator.generate` e `chat` (issue #3).
  O padrão, `True`, mantém a saída de antes; `False` preserva as caixas que
  modelos de localização escrevem com tokens especiais.
- `OnnxEmbedder`: `intra_op_threads` e `inter_op_threads` (issue #6). Sem
  eles, vale o padrão do ONNX Runtime.
- `OnnxEmbedder.active_providers` (issue #2): os providers que a sessão
  recebeu.
- Página "Modelos locais" na documentação.

### Alterado

- **`OnnxEmbedder` levanta `RuntimeError` quando um provider pedido não é
  atribuído à sessão** (issue #2). Antes ele rodava na CPU sem erro. Quem
  depende dessa queda passa `allow_provider_fallback=True`, que só registra um
  aviso. `providers=None` não muda.

### Corrigido

- `VisionTextGenerator` aplica a rotação EXIF e converte toda imagem para RGB
  (issue #4). Antes, foto de celular podia chegar deitada ao modelo, e um
  `PIL.Image` RGBA ou em tons de cinza passava sem conversão.
- `ImageGenerator.edit` aplica a rotação EXIF da imagem de entrada (issue
  #10). Antes, a edição de uma foto de celular podia partir da imagem deitada.

### Segurança

- `AIChatPipeline` confere os argumentos de cada chamada de ferramenta
  contra o `parameters` da `Tool` antes de chamar o handler (auditoria de
  segurança run-2 do `tempest-fastapi-sdk` 1.6.1). Antes, o handler recebia
  o objeto que o modelo escrevesse — valor negativo num `minimum: 1`, valor
  fora do `enum`, chave a mais com `additionalProperties: false`, tipo
  errado, chave obrigatória faltando —, e um handler que indexasse a chave
  faltando fazia o `respond` levantar a exceção. Agora a chamada inválida vira o resultado
  `Error: invalid arguments for tool '<nome>': <motivo>.` para o modelo e o
  handler não roda. O validador cobre `type`, `enum`, `const`,
  `properties`, `required`, `additionalProperties`, `minimum`, `maximum`,
  `exclusiveMinimum`, `exclusiveMaximum`, `minLength`, `maxLength`,
  `pattern`, `items`, `minItems`, `maxItems`, `allOf`, `anyOf` e `oneOf`;
  outras palavras-chave (`$ref`, `format`...) não são conferidas. Um
  handler que levanta exceção também deixa de escapar do `respond`/`stream`:
  o modelo lê `Error: tool '<nome>' failed: <Classe>.` e a exceção vai para
  o log `tempest_agents.genai.pipeline`.
  **Opt-out:** `Tool(..., validate_arguments=False)` (campo novo,
  keyword-only) devolve o objeto cru ao handler.
- `AIChatPipeline(max_tool_calls=10)`: teto novo de handlers de ferramenta
  por volta, somando as rodadas de `respond` e de `stream`. O
  `max_tool_iterations` limitava rodadas, não chamadas: uma resposta com 50
  chamadas rodava o handler 50 vezes por rodada, 250 numa requisição. A
  chamada além do teto vira o resultado
  `Error: tool-call limit for this turn reached (<n>); tool '<nome>' was not run.`.
  Chamadas recusadas antes do handler (ferramenta desconhecida, argumento
  inválido) não contam. Valor abaixo de 1 levanta `ValueError`.
  **Opt-out:** `max_tool_calls=None` volta ao limite só por rodada.

## [0.1.1] — 2026-12-19

### Alterado

- `tempest_agents.errors` passa a reexportar `tempest_common.errors`
  (issue #1104 do SDK): `ErrorKindEnum`, `ErrorFactory`,
  `register_error_factory`, `make_error`, `DEFAULT_ERRORS`,
  `InvalidInputError`, `NotFoundError`, `ForbiddenError` e
  `PayloadTooLargeError` são os mesmos objetos do `tempest-common` (`is`).
  O registro de factories é um só por processo, o do `tempest-common`. Piso
  novo: `tempest-common>=0.3.0`. Mudanças observáveis:
  - `TempestAgentsError` vira apelido de `TempestError`
    (`TempestAgentsError is TempestError`); `except TempestAgentsError`
    continua pegando todas as categorias.
  - O `code` da base muda de `TEMPEST_AGENTS_ERROR` para
    `INTERNAL_SERVER_ERROR`. O `code` das categorias não muda, e o núcleo
    não levanta a base direto.
  - O `__module__` das classes e funções passa de `tempest_agents.errors`
    para `tempest_common.errors.base` / `tempest_common.errors.factories`
    (aparece em `repr`, em pickle e no que o mypy revela).
  - `ErrorKindEnum` ganha `UNAUTHORIZED`, `CONFLICT` e `TOO_MANY_REQUESTS`,
    e `DEFAULT_ERRORS` ganha as três classes delas; quem itera o enum ou o
    dicionário vê sete entradas em vez de quatro.
  - `make_error` aceita `message=None` (usa a mensagem padrão da classe) e
    uma classe no lugar do kind; o construtor das categorias aceita a
    mensagem omitida; `status_code` deixa de ser `ClassVar`.
  - Reexporta também `TempestError`, `UnauthorizedError`, `ConflictError`,
    `TooManyRequestsError` e `register_error_class`.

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
