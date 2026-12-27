---
description: "Use as CLIs locais claude e agy como backend em projetos pessoais e de estudo; inclui segurança, FakeCLIRunner e limites de uso."
---

# Provedores via CLI

Quem já paga assinatura de um assistente de código (`claude`, da Anthropic, ou
`agy`, do Antigravity) pode reutilizá-la em **projetos pessoais e de estudo**
sem contratar créditos de API separados. Os adaptadores
`ClaudeCLIGenerator` e `AgyCLIGenerator` chamam a CLI instalada localmente em
modo não interativo (`-p --output-format json`), sem adicionar dependências ao
pacote base.

!!! warning "Escopo de uso: pessoal e estudo"
    Estes adaptadores são voltados **exclusivamente a uso local, pessoal e de
    estudo**. Eles **não** são recomendados nem suportados como backend
    multi-tenant de produção, têm latência de subprocesso por chamada e o uso
    continua sujeito aos termos de uso da assinatura de cada provedor. Para
    serviços em produção, use [Provedores](providers.md) (`hosted_generator`,
    `OllamaGenerator`).

## Instalação e autenticação local

Nenhuma dependência Python extra é necessária — os adaptadores ficam na
instalação base de `tempest-agents`. O que precisa existir na máquina é a CLI
instalada no `PATH` e autenticada na sua conta:

```bash
# Claude Code CLI
claude auth login

# Antigravity CLI
agy login
```

Antes de rodar qualquer comando, os adaptadores verificam o executável com
`shutil.which`. Se não estiver instalado, levantam `NotFoundError` com código
`CLI_BINARY_NOT_FOUND`.

## Como usar (com `FakeCLIRunner` para rodar sem binário)

Tanto `ClaudeCLIGenerator` quanto `AgyCLIGenerator` implementam `ChatBackend`
(plugam direto no `Agent`) e `StructuredCompletionBackend`. O exemplo abaixo
usa `FakeCLIRunner` e `fake_which` para rodar sem exigir binário instalado nem
rede:

```python
import asyncio

from tempest_agents.agents import Agent
from tempest_agents.genai import (
    ClaudeCLIGenerator,
    FakeCLIRunner,
    cli_generator,
    cli_json_reply,
    fake_which,
)


async def main() -> None:
    runner = FakeCLIRunner([cli_json_reply("Olá da CLI local.")])
    gen = cli_generator(
        "claude",
        model="sonnet",
        system_prompt="Responda de forma objetiva.",
        effort="low",
        timeout=60.0,
        runner=runner,
        which=fake_which(),
    )
    run = await Agent(gen).run("Diga oi")
    print(run.output)  # Olá da CLI local.
    print(isinstance(gen, ClaudeCLIGenerator))  # True
    print("--tools" in runner.calls[0].argv)  # True


asyncio.run(main())
```

Com a CLI instalada de verdade, basta remover `runner=` e `which=`:

```python
# docs-example: skip (requires a locally installed and authenticated claude CLI)
import asyncio

from tempest_agents.genai import AgyCLIGenerator, ClaudeCLIGenerator


async def main() -> None:
    claude = ClaudeCLIGenerator(model="sonnet", timeout=90.0)
    print(await claude.generate("Explique async/await em duas frases."))

    agy = AgyCLIGenerator(effort="low", timeout=90.0)
    print(await agy.generate("Resuma a diferença entre lista e tupla."))


asyncio.run(main())
```

## Garantias de segurança

- **Sem `shell=True`:** a execução usa `asyncio.create_subprocess_exec` com
  vetor explícito de argumentos.
- **Prompt via `stdin`:** o prompt não vai na linha de comando, evitando
  exposição em `ps` e o limite de tamanho de argumentos do SO.
- **Ambiente sanitizado:** só as variáveis em `DEFAULT_CLI_ENV_ALLOWLIST`
  (`PATH`, `HOME`, `XDG_*`, locale, TLS certs...) são repassadas ao filho.
  Credenciais do processo pai (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
  `DATABASE_URL` etc.) não vazam por padrão.
- **Ferramentas desabilitadas por padrão (`allow_tools=False`):**
  - no `claude`: adiciona `--tools ""`, `--safe-mode`,
    `--no-session-persistence` e `--permission-prompts none`;
  - no `agy`: adiciona `--sandbox` e `--disable-slash-commands`.
- **Timeout e cancelamento:** se o tempo limite expirar (ou a task for
  cancelada), o subprocesso recebe `terminate()` e, se necessário, `kill()`.

## Diferenças entre `claude` e `agy`

| Aspecto | `ClaudeCLIGenerator` | `AgyCLIGenerator` |
| --- | --- | --- |
| Binário padrão | `claude` | `agy` |
| `system_prompt` | Flag nativa `--system-prompt` | Prefixado no `stdin` |
| Ferramentas desligadas | `--tools "" --safe-mode` | `--sandbox` |
| Timeout no CLI | Controlado pelo subprocesso | `--print-timeout <N>s` + subprocesso |
| Saída estruturada | `--json-schema` | `--json-schema` |

## Erros tipados

Todos os erros passam por `tempest_agents.errors.make_error`, então integram
com qualquer factory registrada pelo framework hospedeiro:

| Situação | Classe padrão | `error.code` |
| --- | --- | --- |
| Binário ausente no `PATH` | `NotFoundError` | `CLI_BINARY_NOT_FOUND` |
| Sessão não autenticada | `UnauthorizedError` | `CLI_NOT_AUTHENTICATED` |
| Limite de cota / rate limit | `TooManyRequestsError` | `CLI_RATE_LIMITED` |
| Tempo limite excedido | `InvalidInputError` | `CLI_TIMEOUT` |
| Código de saída != 0 ou `is_error` | `InvalidInputError` | `CLI_EXIT_ERROR` |
| JSON inválido ou incompleto | `InvalidInputError` | `CLI_MALFORMED_OUTPUT` |
| Config ou prompt inválido | `InvalidInputError` | `CLI_INVALID_INPUT` |

## Saída estruturada

Os adaptadores também implementam `complete_structured` e `chat_structured`
enviando o JSON Schema do modelo Pydantic pela flag `--json-schema`:

```python
import asyncio

from pydantic import Field
from tempest_common.schemas import BaseSchema

from tempest_agents.genai import (
    AgyCLIGenerator,
    FakeCLIRunner,
    cli_json_reply,
    fake_which,
)


class Summary(BaseSchema):
    topic: str = Field(description="Main topic.")


async def main() -> None:
    runner = FakeCLIRunner(
        [cli_json_reply("", structured_output={"topic": "billing"})]
    )
    gen = AgyCLIGenerator(runner=runner, which=fake_which())
    result = await gen.chat_structured(
        [{"role": "user", "content": "Invoice charged twice"}],
        Summary,
    )
    print(result.topic)  # billing


asyncio.run(main())
```
