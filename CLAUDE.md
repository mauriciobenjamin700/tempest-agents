# CLAUDE.md — tempest-agents

Pacote PyPI público com o **núcleo de IA** do `tempest-fastapi-sdk`
(agentes, RAG, providers, genai), sem framework, para um projeto Django ou um
script usar (issue #1099 do SDK). Segue as regras do SDK — leia o `CLAUDE.md`,
o `tests/CLAUDE.md` e o `docs/CLAUDE.md` de
`/home/mauriciobenjamin700/projects/my/packages/tempest-fastapi-sdk` — e o
global. Aqui fica só o que difere. Base: `tempest-common` (irmão, mesmas
regras de infra).

## O que é diferente do SDK

- **Nenhum import de framework.** Nada de `fastapi`, `starlette`,
  `sqlalchemy` ou `alembic`, nem transitivo, nem num `try` no topo do
  módulo. Guard: `tests/test_no_framework_import_guard.py` (subprocesso com
  `meta_path` que recusa os quatro e registra a tentativa). A única exceção
  é import **dentro** de função para o caller FastAPI
  (`OllamaSpeech.speech_response`); o caminho sem framework existe ao lado
  (`primed_speech_stream`).
- **Os nomes públicos são os do SDK**, e o SDK reexporta **os mesmos
  objetos** (`tempest_fastapi_sdk.genai.X is tempest_agents.genai.X`). Renomear
  aqui quebra o SDK: trate como quebra de API e coordene com ele.
- **O que é borda fica no SDK:** router, admin, tabela/store SQLAlchemy
  (`PgVectorStore`, `PgChatMemory`, `DbFactStore`, `DbAgentRunSink`, uso,
  perfis de voz) e tudo que depende de `geo`. Aqui ficam os `Protocol`s que
  essas implementações satisfazem (`VectorStore`, `ChatMemoryStore`,
  `FactStore`, `AgentRunSink`, `VoiceIdentifier`) e as versões em memória.
- **Erro do núcleo sai por `tempest_agents.errors.make_error`**, nunca por
  classe de framework. O SDK registra as dele com `register_error_factory`;
  não levante `TempestError` (ou o apelido `TempestAgentsError`) direto num
  caminho que o SDK expõe por HTTP, senão o 4xx dele some. Desde a 0.1.1 o
  `errors.py` só reexporta `tempest_common.errors` (um registro por
  processo); classe ou função local ali é defeito. Guard:
  `tests/test_common_reexport_guard.py`.
- **`__init__` preguiçosos** (`genai`, `genai.audio`, `agents`, `mcp`) com
  `_LAZY_ATTRIBUTES`; guard `tests/test_lazy_init_guard.py`. A raiz exporta só
  `__version__`.
- **`mcp/adapter.py` é a exceção do guard de framework**: herda de
  `fastmcp.tools.Tool`, e o `fastmcp` carrega o Starlette. Só é importado
  quando alguém pede um nome dele (`THROUGH_AN_EXTRA` no guard). O `client.py`
  importa o `fastmcp` dentro das funções. O que monta o servidor no FastAPI
  (`mount_mcp` e companhia) fica no SDK.
- **Extra sem o prefixo `genai-`** (`[genai]` do SDK é `[local]` aqui). Toda
  dependência opcional é importada dentro da função que a usa.
- **Teste de exemplo de doc roda de verdade** (`tests/test_docs_examples_guard.py`),
  como no `tempest-common`.
- **Lock de dev com `torch<2.15`** (`[tool.uv] constraint-dependencies`): o
  torch 2.16.0+cu132 dá SIGSEGV em `torch.cuda.is_available()` neste host
  WSL2. Só o lock; o metadado publicado não tem teto.

## Release

Igual ao `tempest-common`, local: `make release VERSION=X.Y.Z SUBJECT="..."`
→ `git push origin main && git push origin vX.Y.Z` → `make publish
VERSION=X.Y.Z` → `make docs-deploy`. O token do PyPI (do projeto
`tempest-agents`) entra **por stdin ou pelo prompt oculto, nunca
exportado**: `grep -oP '^UV_PUBLISH_TOKEN_TEMPEST_ACCOUNT=\K.*'
~/.config/tempest/pypi.env | make publish VERSION=X.Y.Z`. O script recusa
começar com `UV_PUBLISH_TOKEN` no ambiente (até com `DRY_RUN=1`), guarda o
token em memória e o entrega só ao `uv publish`; todo outro filho nasce sem
ele e com `/dev/null` no stdin, e o smoke instala as dependências de um
`uv export --locked` com `--require-hashes` (e `--no-config`, senão o
`torch<2.15` do lock de dev vira requisito sem pin) e a wheel com
`--no-deps`. Guard: `tests/test_publish_token_guard.py`.
`make publish DRY_RUN=1` ensaia sem token. Sem
`.github/workflows/` e sem Dependabot (`tests/test_release_flow_guard.py`);
o Actions do repo fica ligado só para o `pages-build-deployment` do Pages.
