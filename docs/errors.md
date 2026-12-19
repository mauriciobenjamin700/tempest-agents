---
description: "Use para tratar os erros do núcleo de IA no seu framework; contém TempestError (do tempest-common), ErrorKindEnum, make_error e register_error_factory, e o uso no SDK e no Django."
---

# Erros

O núcleo de IA recusa entrada ruim em alguns pontos: um áudio com canais
demais, uma voz que não existe, um endpoint de fala que responde `413`. Num
pacote que roda em qualquer framework, a pergunta é: **que exceção ele
levanta?**

Não pode ser a do FastAPI (o pacote não importa FastAPI), nem a do Django.
A resposta é um ponto de tradução:

- **sem nada registrado**, sai a exceção da categoria — uma subclasse de
  `TempestError`;
- **com uma factory registrada** para aquela categoria, sai o que a factory
  devolver, construído com a mesma mensagem, o mesmo `code` e os mesmos
  `details`.

```python
from tempest_agents.errors import TempestError, register_error_factory
```

## Os erros vêm do `tempest-common`

Desde a 0.1.1, `tempest_agents.errors` não define nenhuma classe nem
função: ele reexporta os objetos de `tempest_common.errors`, o pacote base
sem framework que o `tempest-agents` já instala. O caminho de import não
muda; o objeto é o mesmo (`is`, não uma cópia):

```python
import tempest_common.errors

from tempest_agents.errors import (
    ErrorKindEnum,
    TempestAgentsError,
    TempestError,
    make_error,
    register_error_factory,
)

print(make_error is tempest_common.errors.make_error)  # True
print(register_error_factory is tempest_common.errors.register_error_factory)  # True
print(TempestAgentsError is TempestError)  # True
print(TempestError.__module__)  # tempest_common.errors.base
print(TempestError.code)  # INTERNAL_SERVER_ERROR
print(len(ErrorKindEnum))  # 7
```

O que isso muda para você:

- **Um registro só por processo.** Uma factory registrada por
  `tempest_agents.errors.register_error_factory` vale para todo pacote que
  constrói erro pelo `tempest-common`, e vice-versa.
- **`TempestAgentsError` é apelido de `TempestError`**: o
  `except TempestAgentsError` que você já escreveu continua pegando todas
  as categorias. Código novo usa `TempestError`.
- **O `code` da base** passou de `TEMPEST_AGENTS_ERROR` para
  `INTERNAL_SERVER_ERROR`. Nenhuma categoria mudou de `code`, e o núcleo
  nunca levanta a base direto.

## As categorias

Cada erro tem uma categoria (`ErrorKindEnum`), que é a chave do registro:

| `ErrorKindEnum` | Exceção própria | `code` padrão | `status_code` |
| --- | --- | --- | --- |
| `INVALID_INPUT` | `InvalidInputError` | `VALIDATION_ERROR` | `422` |
| `NOT_FOUND` | `NotFoundError` | `NOT_FOUND` | `404` |
| `FORBIDDEN` | `ForbiddenError` | `FORBIDDEN` | `403` |
| `PAYLOAD_TOO_LARGE` | `PayloadTooLargeError` | `FILE_TOO_LARGE` | `413` |
| `UNAUTHORIZED` | `UnauthorizedError` | `UNAUTHORIZED` | `401` |
| `CONFLICT` | `ConflictError` | `CONFLICT` | `409` |
| `TOO_MANY_REQUESTS` | `TooManyRequestsError` | `TOO_MANY_REQUESTS` | `429` |

As três últimas vieram com o `tempest-common`; o núcleo de IA hoje só
levanta `INVALID_INPUT` e `PAYLOAD_TOO_LARGE`, mas o seu código pode usar
qualquer uma pelo `make_error`.

Toda `TempestError` carrega `message`, `code`, `details` (um `dict`) e
`kind`. O `status_code` é informativo: nada no pacote o lê; ele existe para
a sua camada web responder com ele.

## Sem registro: a exceção do pacote

O `OllamaSpeech` recusa o argumento `language` (o Ollama tira o idioma da
voz) e traduz um `400` do daemon em entrada inválida:

```python
import asyncio

import httpx

from tempest_agents.errors import InvalidInputError, TempestError
from tempest_agents.genai import OllamaSpeech


def refuse(request: httpx.Request) -> httpx.Response:
    return httpx.Response(400, json={"error": "voice 'pirate' not found"})


async def main() -> None:
    speech = OllamaSpeech("phonon", transport=httpx.MockTransport(refuse))
    try:
        await speech.synthesize("Olá", language="pt")
    except InvalidInputError as error:
        print(type(error).__name__, error.code, error.status_code)  # InvalidInputError VALIDATION_ERROR 422
        print(error.details)  # {'field': 'language'}

    try:
        await speech.synthesize("Olá", voice="pirate")
    except TempestError as error:
        print(error.kind, error.message)  # invalid_input voice 'pirate' not found
        print(error.details)  # {'backend': 'ollama', 'model': 'phonon'}


asyncio.run(main())
```

Capturar `TempestError` pega qualquer categoria; capturar
`InvalidInputError` pega só aquela.

## Com registro: a exceção do seu framework

`register_error_factory(categoria, factory)` faz o núcleo construir a sua
exceção no lugar da dele. A factory é qualquer chamável com a forma de
`ErrorFactory` — uma classe serve:

```python
import asyncio
from typing import Any

from tempest_agents.errors import ErrorKindEnum, make_error, register_error_factory
from tempest_agents.genai import OllamaSpeech


class UnprocessableError(Exception):
    def __init__(
        self, message: str, /, *, code: str | None, details: dict[str, Any]
    ) -> None:
        super().__init__(message)
        self.code: str = code or "UNPROCESSABLE"
        self.details: dict[str, Any] = details


async def main() -> None:
    previous = register_error_factory(ErrorKindEnum.INVALID_INPUT, UnprocessableError)
    print(previous)  # None
    try:
        await OllamaSpeech("phonon").synthesize("Olá", language="pt")
    except UnprocessableError as error:
        print(type(error).__name__, error.code, error.details)  # UnprocessableError UNPROCESSABLE {'field': 'language'}

    built = make_error(ErrorKindEnum.INVALID_INPUT, "bad", code="MY_CODE")
    print(type(built).__name__, getattr(built, "code"))  # UnprocessableError MY_CODE

    register_error_factory(ErrorKindEnum.INVALID_INPUT, previous)
    print(type(make_error(ErrorKindEnum.INVALID_INPUT, "bad")).__name__)  # InvalidInputError


asyncio.run(main())
```

- A factory recebe a mensagem (posicional), `code` e `details` (nomeados).
  `code=None` significa "use o seu padrão" — por isso o primeiro erro saiu
  com `UNPROCESSABLE` e o segundo, que passou `code="MY_CODE"`, com o dele.
- `register_error_factory` devolve a factory anterior. Passar `None`
  remove o registro e a exceção do pacote volta.
- `make_error` é o mesmo ponto de construção que o núcleo usa por dentro —
  o seu código pode usá-lo para levantar erro que segue o registro.
- Há também `register_error_class(classe, subclasse)`, do
  `tempest-common`: em vez de uma factory por categoria, registra uma
  **subclasse** da classe sem framework. Quem captura a classe original
  continua pegando o erro. Detalhes na documentação do `tempest-common`.

!!! warning "O registro vale para o processo inteiro"
    Registre uma vez, no import ou no startup — não por requisição. Num
    teste que registra, devolva a factory anterior no fim (é para isso que
    o retorno existe).

## Como o `tempest-fastapi-sdk` usa isto

As classes `AppException` do SDK (`ValidationException`,
`NotFoundException`, `ForbiddenException`, `FileTooLargeException`) já
aceitam a mensagem posicional e `code`/`details` nomeados — o formato de
`ErrorFactory` —, então cada uma registra como está.
O desenho é o SDK registrar cada uma na categoria dela quando é importado.
Assim um serviço FastAPI que chama `tempest_fastapi_sdk.genai` continua
recebendo a mesma subclasse de `HTTPException`, e o mesmo 4xx, de antes de o
núcleo vir para cá — sem mudar uma linha.

## Num projeto Django

Duas saídas, e as duas cabem em poucas linhas:

1. **Capturar `TempestError`** (ou uma categoria) num middleware e responder com
   `JsonResponse(..., status=error.status_code)`. Mantém `code` e `details`
   na resposta.
2. **Registrar factories** que devolvem as exceções que o Django já
   transforma em resposta: `BadRequest` (400), `PermissionDenied` (403),
   `Http404` (404). Não precisa de middleware, mas `code` e `details` se
   perdem, porque essas exceções não os carregam.

O código das duas, testado num projeto Django, está na
[receita Django](recipes/django.md#erros-viram-resposta-http).

## Recapitulando

- Os erros são os objetos de `tempest_common.errors`, reexportados; o
  registro é um só por processo, e `TempestAgentsError` é `TempestError`.
- Sem registro: `InvalidInputError`, `NotFoundError`, `ForbiddenError`,
  `PayloadTooLargeError` (e as categorias 401, 409 e 429) — todas
  `TempestError`, com `code`, `details` e `status_code`.
- `register_error_factory(kind, factory)` troca pela exceção do seu
  framework, com a mesma mensagem, `code` e `details`.
- Registre uma vez por processo; o retorno é a factory anterior.
- Próximo passo: a [receita Django](recipes/django.md).
