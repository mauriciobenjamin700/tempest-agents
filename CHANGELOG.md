# Changelog

Todas as mudanças relevantes deste pacote. O formato segue o
[Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e o versionamento,
o [SemVer](https://semver.org/lang/pt-BR/).

## [Unreleased]

## [0.10.1] — 2027-01-02

### Corrigido

- `VideoGenerator._build()` ignora `NotImplementedError` quando o VAE não
  implementa `enable_slicing()` / `enable_tiling()` (caso do
  `AutoencoderKLTemporalDecoder` no `SVD_XT` em `diffusers 0.43.0`).
- `VideoGenerator._run_sync()` mantém o `torch.Generator` em CUDA para
  `LTXImageToVideoPipeline` mesmo com CPU offload ativo (`_generator_device`),
  evitando `RuntimeError: Expected a 'cuda' device type for generator but found 'cpu'`
  no decode do VAE.
- Extra opcional `[video]` passa a incluir `sentencepiece>=0.2.0`, exigido
  pelos tokenizers T5/UMT5 de `LTX`, `CogVideoX`, `Wan` e `SkyReels`.

### Documentação

- Adicionados resultados medidos sob teto rígido de `7,2 GiB` (`<= 8 GiB`
  totais) na RTX 4070 Ti SUPER para `LTX_VIDEO_0_9_5` e `SVD_XT` em
  `docs/video-generation.md` e `docs/video-generation.en.md`
  ([#34](https://github.com/mauriciobenjamin700/tempest-agents/issues/34)).

## [0.10.0] — 2027-01-02

### Adicionado

- Catálogo Image-to-Video em `VideoModelEnum` (10 checkpoints verificados nos
  blobs públicos, headers `safetensors` e arquivos de licença do Hugging Face
  Hub em `2027-01-02`: `SVD_XT`, `SVD_XT_1_1`, `LTX_VIDEO`,
  `LTX_VIDEO_0_9_5`, `SKYREELS_V2_I2V_1_3B`, `COGVIDEOX_5B_I2V`,
  `COGVIDEOX_1_5_5B_I2V`, `WAN_2_1_I2V_14B_480P`, `WAN_2_1_I2V_14B_720P` e
  `WAN_2_2_I2V_A14B`), com perfis imutáveis em `VIDEO_MODEL_PROFILES`,
  `VIDEO_VRAM_OVERHEAD_MULTIPLIER = 1.35`, `VideoUsageEnum`,
  `VideoLicenseKindEnum`, `VideoModelProfile`, `VideoModelRecommendation`,
  `VideoGenerationConfig`, `get_video_model_profile()`, `list_video_models()`,
  `resolve_video_cpu_offload_mode()`, `should_use_video_cpu_offload()` e
  `recommend_video_model()`
  ([#28](https://github.com/mauriciobenjamin700/tempest-agents/issues/28),
  [PR #31](https://github.com/mauriciobenjamin700/tempest-agents/pull/31)).
- Helper compartilhado `tempest_agents.genai._diffusion`
  (`ResolvedOffloadMode`, `pick_device_and_vram`, `offload_mode_for_budget`),
  reutilizado por `image_models` e `video_models` sem alterar a identidade dos
  símbolos públicos de imagem.
- `VideoGenerator` em `tempest_agents.genai.video` com `GeneratedVideo`, extra
  opcional `[video]` (`av>=11.0.0`, `diffusers>=0.39.0`, `pillow>=13.0.0`,
  `tempest-common[image]>=0.3.0`), encode MP4 em memória via PyAV (`libx264` +
  `yuv420p`, sem arquivo temporário nem subprocesso), carga lazy com
  `ModelLifecycle`, `from_profile()`, hooks automáticos de
  `vae.enable_slicing()` / `vae.enable_tiling()`, orientação EXIF via
  `load_upright_rgb`, adaptação de argumentos por família (`SVD`, `LTX`,
  `CogVideoX`, `Wan`, `SkyReels`), `GenAIMetrics` e `genai_span`
  (`"image_to_video"`)
  ([#29](https://github.com/mauriciobenjamin700/tempest-agents/issues/29),
  [PR #32](https://github.com/mauriciobenjamin700/tempest-agents/pull/32)).
- Guia bilíngue de geração de vídeo (`docs/video-generation.md` e
  `docs/video-generation.en.md`) com comparativo de modelos/VRAM/licenças,
  exemplos executáveis, notas operacionais para serviços HTTP e atualização do
  `README.md` e `mkdocs.yml`
  ([#30](https://github.com/mauriciobenjamin700/tempest-agents/issues/30),
  [PR #33](https://github.com/mauriciobenjamin700/tempest-agents/pull/33)).

## [0.9.0] — 2026-12-31

### Adicionado

- Catálogo expandido de geração de imagem em `ImageModelEnum` (14 checkpoints
  verificados na API do Hugging Face e no `diffusers 0.43.0`, mantendo os 3
  membros anteriores), com perfis imutáveis em `IMAGE_MODEL_PROFILES`,
  `ImageUsageEnum` (`STUDY`, `RESEARCH`, `COMMERCIAL`), `ImageLicenseKindEnum`
  (`PERMISSIVE`, `CONDITIONAL_COMMERCIAL`, `NON_COMMERCIAL`),
  `ImageModelProfile`, `ImageModelRecommendation`, `get_image_model_profile()`,
  `list_image_models()`, `resolve_cpu_offload_mode()`,
  `should_use_cpu_offload()` e `recommend_image_model()`
  ([PR #27](https://github.com/mauriciobenjamin700/tempest-agents/pull/27)).
  Em `COMMERCIAL`, o padrão aceita apenas licenças permissivas (`Apache-2.0` /
  `MIT`) e modelos não gated; `allow_conditional_license=True` e
  `allow_gated=True` liberam as demais opções explicitamente.
- `ImageGenerator.from_profile(model_id, ...)`, layering de `default_config`
  em `generate()` / `edit()` (sem herdar `width`/`height` em `edit()`),
  `cpu_offload: Literal["auto", "model", "sequential", "none"] = "auto"` com
  `cpu_offload_mode_active` / `cpu_offload_active` (ativando
  `enable_model_cpu_offload()` quando o maior submódulo cabe na VRAM livre e
  `enable_sequential_cpu_offload()` quando até um único submódulo excede a
  VRAM livre), RNG do `torch.Generator` em `"cpu"` com offload ativo e suporte
  a `diffusers_pipeline_class` explícita (ex.: `HiDreamImagePipeline`).
- Comparativo real de 6 modelos não gated (`SD_TURBO`, `SD_1_5`, `SDXL_TURBO`,
  `SDXL_BASE_1_0`, `SANA_1600M_1024PX` e `FLUX_2_KLEIN_4B`) em prompt de anime
  na RTX 4070 Ti SUPER, medições de `none`/`model`/`sequential` no `sd-turbo`
  e seção sobre tiering VRAM/RAM/NVMe em MoEs híbridos (`Qwen4-35B-A3B`) em
  `docs/choosing-a-model.md` e `docs/choosing-a-model.en.md`.

## [0.8.0] — 2026-12-28

### Adicionado

- `OpenAICompatSpeech.health(timeout=3.0)` e
  `OpenAICompatSpeech.health_detail(timeout=3.0)` (retornando
  `SpeechHealthResult` com `ok`, `status_code` e `reason`) para verificar se o
  backend de fala está acessível e aceitando a chave via
  `GET {base_url}/models`, sem enviar áudio
  ([#25](https://github.com/mauriciobenjamin700/tempest-agents/issues/25),
  [PR #26](https://github.com/mauriciobenjamin700/tempest-agents/pull/26)).
  Reutiliza `_http()`, `_headers()` e `extra_headers` da própria instância,
  envolve a chamada em `asyncio.wait_for` para limitar também o backoff de
  retry do `HTTPClient`, nunca levanta exceção em falhas HTTP/rede/breaker/timeout
  e distingue chave recusada (`401`/`403` -> `"unauthorized"`) de erro HTTP
  (`"http_<status>"`), timeout (`"timeout"`) e exceções de transporte.

## [0.7.1] — 2026-12-27

### Corrigido

- `AgyCLIGenerator` não passa mais `-p`: no `agy` essa flag recebe o prompt
  como valor, então a CLI lia `--output-format` como prompt e toda chamada
  falhava com `CLI_EXIT_ERROR` (status 2). O prompt segue por `stdin`.

## [0.7.0] — 2026-12-27

### Adicionado

- Adaptadores opcionais de geração de texto via CLI local para uso pessoal e
  de estudo: `ClaudeCLIGenerator` (`claude` / Claude Code) e `AgyCLIGenerator`
  (`agy` / Antigravity), além da factory `cli_generator`, sem dependências
  obrigatórias no pacote base
  ([#20](https://github.com/mauriciobenjamin700/tempest-agents/issues/20),
  [PR #22](https://github.com/mauriciobenjamin700/tempest-agents/pull/22)).
  Executam sempre via `asyncio.create_subprocess_exec` (nunca `shell=True`),
  com `shutil.which`, prompt em `stdin`, timeout com encerramento limpo e
  cancelamento, allowlist mínima de ambiente (`DEFAULT_CLI_ENV_ALLOWLIST`),
  ferramentas desabilitadas/sandboxed por padrão (`allow_tools=False`),
  implementação de `ChatBackend` e `StructuredCompletionBackend`, erros via
  `make_error` (`CLI_BINARY_NOT_FOUND`, `CLI_NOT_AUTHENTICATED`,
  `CLI_RATE_LIMITED`, `CLI_TIMEOUT`, `CLI_EXIT_ERROR`, `CLI_MALFORMED_OUTPUT`,
  `CLI_INVALID_INPUT`) e dublê `FakeCLIRunner` para testes unitários. Inclui
  página bilíngue **Provedores via CLI / CLI providers** avisando que o escopo
  é exclusivamente local, pessoal e de estudo.
- Catálogo atualizado com base no estudo `energy-bench`: `TextModelEnum` ganha
  `QWEN3_8B`, `QWEN3_14B`, `QWEN3_30B_A3B_INSTRUCT_2507`,
  `QWEN3_30B_A3B_THINKING_2507`, `GPT_OSS_20B` e `GEMMA_3_12B_IT`;
  `EmbeddingModelEnum` ganha `EMBEDDING_GEMMA_300M`
  (`google/embeddinggemma-300m`, gated)
  ([#21](https://github.com/mauriciobenjamin700/tempest-agents/issues/21),
  [PR #23](https://github.com/mauriciobenjamin700/tempest-agents/pull/23)).
- Recomendação por caso de uso (`recommend_model`, `TaskEnum`, `ServingHints`,
  `ModelRecommendation`) e constantes `ENERGY_BENCH_*` cobrindo cenários em
  `ollama` (GGUF) e `transformers` (`bitsandbytes`) com dicas de serviço
  (slots, KV `q8_0`, flash attention, speculative decoding, thinking/esforço e
  limite de contexto), além da página bilíngue **Escolhendo o modelo /
  Choosing a model**
  ([#21](https://github.com/mauriciobenjamin700/tempest-agents/issues/21),
  [PR #23](https://github.com/mauriciobenjamin700/tempest-agents/pull/23)).
- `DEFAULT_DESKTOP_VRAM_MARGIN_BYTES` (4 GiB) e parâmetro opcional
  `reserve_vram_bytes: int = 0` em `can_run()` e `recommend()` para considerar
  a VRAM ocupada pelo desktop no WSL/Windows (retrocompatível)
  ([#21](https://github.com/mauriciobenjamin700/tempest-agents/issues/21),
  [PR #23](https://github.com/mauriciobenjamin700/tempest-agents/pull/23)).

## [0.6.1] — 2026-12-24

A 0.6.0 não foi ao PyPI: quem vem da 0.5.0 recebe nesta versão também tudo o
que está na seção 0.6.0 do `CHANGELOG.md`.

### Corrigido

- `RuleModerator` não trava mais o event loop com uma mensagem de milhares de
  acentos avulsos. No Python 3.12 e no 3.13, `unicodedata.normalize` é quadrático
  nesse caso: uma mensagem de 64 KB levava 1 050 ms, e agora leva 1 ms
  (`test_a_wall_of_accents_does_not_reach_the_quadratic_sort`). A sequência é
  cortada em 30 marcas antes, o limite do Stream-Safe Text Format (UAX #15). O
  Python 3.14 não tem o problema.

## [0.6.0] — 2026-12-24

### Adicionado

- `tempest_agents.mcp`, com o extra `[mcp]` (`fastmcp>=4.1.0`), vindo de
  `tempest_fastapi_sdk.mcp`
  ([#16](https://github.com/mauriciobenjamin700/tempest-agents/issues/16)).
  `MCPToolset` abre um servidor MCP por stdio ou HTTP e entrega as ferramentas
  dele como `AgentTool`; `AgentToolAdapter`, `artifact_content` e
  `result_content` publicam uma ferramenta de agente num `FastMCP`. O import do
  subpacote não carrega o `fastmcp` nem o Starlette. Montar o servidor numa app
  FastAPI (`mount_mcp`, `add_fastapi_routes`) continua no
  `tempest-fastapi-sdk`.
- `RedisFactStore` em `tempest_agents.agents`, vindo do `tempest-fastapi-sdk`:
  fatos num hash do Redis por `subject`, com o mesmo layout de chaves
  ([#16](https://github.com/mauriciobenjamin700/tempest-agents/issues/16)).
- `pack_embedding`, `unpack_embedding` e `VoiceMatch` em
  `tempest_agents.genai.audio`, vindos do `tempest-fastapi-sdk`: guardar uma
  impressão vocal em bytes (float32 little-endian) e descrever uma voz
  reconhecida, sobre a tabela que o projeto tiver
  ([#16](https://github.com/mauriciobenjamin700/tempest-agents/issues/16)).

### Alterado

- `OpenAICompatGenerator` repete a chamada uma vez, sem `temperature`, quando
  o modelo recusa o campo (`400` com `param` igual a `temperature` e `code`
  igual a `unsupported_value`). A instância lembra a recusa, para de mandar o
  campo e registra um warning com o modelo e o valor; a resposta passa a vir da
  amostragem padrão do modelo, então `temperature=0` deixa de valer nele. Vale
  para chat, saída estruturada, ferramentas e streaming. O parâmetro novo
  `drop_refused_temperature=False` mantém o `400`, como antes
  ([#15](https://github.com/mauriciobenjamin700/tempest-agents/issues/15)).

## [0.5.0] — 2026-12-23

### Alterado

- `AIChatPipeline` põe a memória recuperada ("Relevant memory") e o contexto
  da web ("Web context") na mensagem do usuário, antes da pergunta. Antes
  iam no system prompt, na frente do histórico, e mudavam a cada volta: o
  servidor do modelo perdia o prompt-cache e reprocessava o histórico
  inteiro. O system prompt agora é só o `base_system_prompt`; sem ele, não
  há mensagem `system`. Quem lia esses blocos em `messages[0]` passa a ler em
  `messages[-1]`.
- `build_context` (e o `retrieve` de `Retriever`, `HybridRetriever` e
  `WebSearch`) põe a pergunta depois das fontes, não antes, para várias
  perguntas sobre as mesmas fontes reaproveitarem o prompt-cache.

## [0.4.0] — 2026-12-23

### Adicionado

- `tempest_agents.decisions`: modelos de decisão — um estado e perguntas
  nomeadas entram, números saem. Quatro tipos de pergunta (`ChoiceQuestion`,
  `NoulQuestion`, `ScoreQuestion`, `NumberQuestion`) com as respostas tipadas
  correspondentes, no JSON `system-one` dos cartões de modelo de decisão.
  `DecisionResponse.from_wire` confere cada resposta contra a pergunta e
  levanta `DecisionBackendError` com o nome dela (resposta faltando,
  probabilidade fora de `[0, 1]`, soma diferente de 1, opção desconhecida). O
  formato de score dos modelos Decision 2.0 (nível esperado em `score`,
  probabilidades num objeto `"0".."K-1"`) é lido: `ScoreAnswer.expected`
  guarda o nível esperado e `score` vira o nível mais provável.
- Backends, todos sob o contrato `DecisionModel`:
  `SystemOneHTTPDecisionModel` (servidor `/v1/systemone`, extra
  `[decision-http]`), `JudgeDecisionModel` (judge já carregado, sem extra),
  `TransformersDecisionModel.from_pretrained` (modelo do Hub com commit de 40
  hex obrigatório, `trust_remote_code` só com `auto_map` do mesmo
  repositório, recusa de pesos pickle pela lista de arquivos, commit servido
  conferido; extra `[decision-local]`, `transformers>=5.17.0`),
  `TabularDecisionModel` (ONNX exportado de scikit-learn/boosting, com
  `TabularManifest`, `write_decision_manifest`, `decision_model_sha256` e
  integridade por `expected_sha256`; extra `[decision-tabular]`) e
  `VisionDecisionModel`/`DetectionDecisionModel` (classificador e detector do
  `ort-vision-sdk`; extra `[decision-vision]`).
- `DecisionPolicy`/`QuestionPolicy`/`Verdict`: limiar por opção, `flag_at`,
  margem de revisão, faixa de dúvida do sim/não e limites de número; o que a
  política não consegue julgar (empate, opção faltando, número sem intervalo
  com `max_interval_width`, `choice`/`score` que não é o mais provável) vai
  para revisão. `DecisionPolicy.check` recusa regra para pergunta, opção ou
  nível inexistente.
- `evaluate_decisions` com `ClassificationEvaluation`, `ScoreEvaluation`,
  `MultiLabelEvaluation` e `RegressionEvaluation` (acurácia, confusão,
  precisão/revocação, calibração e ECE, erro de nível, MAE/RMSE, cobertura de
  intervalo). Só `DecisionBackendError` e `TempestError` contam como erro do
  exemplo; outra exceção propaga.
- `decision_tool` (modelo de decisão como ferramenta de agente, com as
  perguntas fixas e o texto de `DecisionBackendError` escondido do LLM; visão
  pelo nome de um artefato de imagem) e `explain_decision`/
  `build_explanation_prompt` (explicação por um LLM a partir só dos números,
  num bloco de dados delimitado).
- Página "Modelos de decisão" e as receitas "Triagem de chamados" e "Inspeção
  visual" na documentação, com a referência de `tempest_agents.decisions`.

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
