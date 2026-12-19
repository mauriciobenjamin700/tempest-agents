---
description: "Use para usar agente e RAG num projeto Django; contém FactStore e VectorStore sobre o ORM async do Django, uma view async com o agente e os erros virando resposta 4xx."
---

# Django

O `tempest-agents` não tem pacote de integração com Django, e não precisa: os
pontos onde o seu banco entra são `Protocol`s pequenos. Esta receita
implementa dois deles com o ORM do Django e liga tudo numa view async:

- um **`FactStore`** (fatos do agente, por usuário) — quatro métodos;
- um **`VectorStore`** (os pedaços do RAG) — dois métodos;
- uma **view async** que monta o agente com os dois;
- um **middleware** que transforma `TempestError` em `JsonResponse` 4xx.

!!! warning "Estes blocos não rodam na suíte do pacote"
    Django não é dependência do `tempest-agents`, nem de desenvolvimento.
    Por isso os blocos desta página começam com o marcador
    `# docs-example: skip (needs Django)` e o guard de exemplos
    (`tests/test_docs_examples_guard.py`) os pula — diferente de todas as
    outras páginas, onde cada bloco roda e passa `mypy --strict`.

    O código foi verificado à mão num projeto Django 6.1.4 com SQLite: as
    migrações, os quatro métodos do `FactStore`, a substituição por fonte do
    `VectorStore`, a view (401, 422 e 200) e o fato gravado pelo agente
    chegando ao system prompt da requisição seguinte. Passou também
    `mypy --strict` com `django-stubs`. As saídas citadas abaixo são dessa
    execução.

Requer Django 5.0 ou mais novo (`request.auser()`; o ORM async — `aget`,
`aupdate_or_create`, `adelete`, `async for` — existe desde o 4.1).

## Os models

```python title="assistant/models.py"
# docs-example: skip (needs Django)
from django.db import models


class FactModel(models.Model):
    subject = models.CharField(max_length=200, default="", blank=True)
    key = models.CharField(max_length=200)
    value = models.TextField()
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["subject", "key"], name="unique_fact_per_subject"),
        ]


class ChunkModel(models.Model):
    source = models.CharField(max_length=500, db_index=True)
    index = models.IntegerField()
    page = models.IntegerField(null=True, blank=True)
    text = models.TextField()
    vector = models.JSONField()
```

Duas decisões:

- **`subject` é `""`, não `NULL`, quando o fato não tem dono.** O
  `FactStore` aceita `subject=None`, mas uma restrição única com `NULL` não
  funciona igual em todo banco (no SQL padrão, dois `NULL` não colidem). Com
  `""` a restrição `(subject, key)` vale em qualquer um; o store converte nas
  duas direções.
- **O vetor mora num `JSONField`** e a similaridade é calculada em Python.
  Funciona em qualquer banco e serve até alguns milhares de pedaços — o
  mesmo patamar do `InMemoryVectorStore`. Acima disso, troque o `search` por
  uma consulta numa extensão vetorial do seu banco; o resto da receita não
  muda.

```bash
python manage.py makemigrations assistant
python manage.py migrate
```

## O `FactStore`

O `Protocol` (`tempest_agents.agents.FactStore`) tem quatro métodos, todos
async e chaveados por `(subject, key)`:

```python title="assistant/stores.py"
# docs-example: skip (needs Django)
from collections.abc import Sequence

from asgiref.sync import sync_to_async
from django.db import transaction

from assistant.models import ChunkModel, FactModel
from tempest_agents.agents import Fact
from tempest_agents.genai import cosine_similarity
from tempest_agents.genai.rag import Chunk


def _to_fact(row: FactModel) -> Fact:
    return Fact(
        key=row.key,
        value=row.value,
        subject=row.subject or None,
        updated_at=row.updated_at.timestamp(),
    )


class DjangoFactStore:
    """A FactStore over FactModel. ``subject=None`` is stored as ``""``."""

    async def get(self, key: str, *, subject: str | None = None) -> Fact | None:
        try:
            row = await FactModel.objects.aget(subject=subject or "", key=key)
        except FactModel.DoesNotExist:
            return None
        return _to_fact(row)

    async def put(self, key: str, value: str, *, subject: str | None = None) -> Fact:
        row, _created = await FactModel.objects.aupdate_or_create(
            subject=subject or "",
            key=key,
            defaults={"value": value},
        )
        return _to_fact(row)

    async def forget(self, key: str, *, subject: str | None = None) -> bool:
        deleted, _per_model = await FactModel.objects.filter(
            subject=subject or "", key=key
        ).adelete()
        return deleted > 0

    async def all(self, *, subject: str | None = None) -> list[Fact]:
        rows = FactModel.objects.filter(subject=subject or "").order_by("key")
        return [_to_fact(row) async for row in rows]
```

Cada método segue o contrato do `InMemoryFactStore`: `get` devolve `None`
quando não há fato, `put` substitui o valor anterior, `forget` diz se havia
algo, `all` volta ordenado por chave e `[]` quando vazio. Na execução de
verificação: `put("tz", ...)` duas vezes deixou **um** fato com o segundo
valor, e `forget` devolveu `True` e depois `False`.

## O `VectorStore`

Continuação do mesmo `assistant/stores.py`:

```python title="assistant/stores.py (continuação)"
# docs-example: skip (needs Django)
def _replace_sources(rows: list[ChunkModel], sources: set[str]) -> None:
    with transaction.atomic():
        ChunkModel.objects.filter(source__in=sources).delete()
        ChunkModel.objects.bulk_create(rows)


class DjangoVectorStore:
    """A VectorStore over ChunkModel: vectors in a JSONField, cosine in Python."""

    async def add(self, chunks: Sequence[Chunk], vectors: Sequence[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        seen: set[tuple[str, int, str]] = set()
        rows: list[ChunkModel] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            identity = (chunk.source, chunk.index, chunk.text)
            if identity in seen:
                continue
            seen.add(identity)
            rows.append(
                ChunkModel(
                    source=chunk.source,
                    index=chunk.index,
                    page=chunk.page,
                    text=chunk.text,
                    vector=list(vector),
                )
            )
        sources = {chunk.source for chunk in chunks}
        await sync_to_async(_replace_sources)(rows, sources)

    async def search(self, vector: list[float], *, top_k: int = 5) -> list[Chunk]:
        if top_k <= 0:
            return []
        scored: list[Chunk] = [
            Chunk(
                text=row.text,
                source=row.source,
                index=row.index,
                page=row.page,
                score=cosine_similarity(vector, row.vector),
            )
            async for row in ChunkModel.objects.all()
        ]
        scored.sort(key=lambda chunk: chunk.score or 0.0, reverse=True)
        return scored[:top_k]
```

O contrato de todo store do pacote, que o `Retriever` assume:

- **`add` substitui** tudo o que havia para as fontes do lote. O apagar e o
  gravar rodam numa transação só, para uma busca no meio nunca ver a fonte
  vazia. `transaction.atomic` não roda em código async, por isso a parte de
  banco vai numa função síncrona chamada por `sync_to_async`.
- Pedaços repetidos no lote (mesmo `source`, `index` e `text`) entram uma
  vez.
- `search` devolve os `Chunk`s com `score` e `[]` para `top_k <= 0`.

Na execução de verificação, indexar `pix.md` e `boleto.md` e depois
reindexar só `pix.md` com texto novo deixou **2** linhas, e a busca trouxe
o texto novo.

## Ligando no agente

```python title="assistant/agent.py"
# docs-example: skip (needs Django)
from tempest_agents.agents import (
    DEFAULT_SYSTEM_PROMPT,
    Agent,
    AgentBackend,
    AgentBudget,
    fact_tools,
    facts_prompt,
    retrieve_tool,
)
from tempest_agents.genai import OllamaEmbedder, OllamaGenerator
from tempest_agents.genai.rag import Retriever

from assistant.stores import DjangoFactStore, DjangoVectorStore

FACTS: DjangoFactStore = DjangoFactStore()
RETRIEVER: Retriever = Retriever(
    OllamaEmbedder("nomic-embed-text"),
    DjangoVectorStore(),
)
GENERATOR: OllamaGenerator = OllamaGenerator("qwen2.5:3b", num_ctx=8192)


def default_generator() -> AgentBackend:
    return GENERATOR


async def build_agent(subject: str, generator: AgentBackend) -> Agent:
    system_prompt = DEFAULT_SYSTEM_PROMPT + await facts_prompt(FACTS, subject=subject)
    return Agent(
        generator,
        tools=[
            *fact_tools(FACTS, subject=subject),
            retrieve_tool(RETRIEVER, top_k=3),
        ],
        system_prompt=system_prompt,
        budget=AgentBudget(max_steps=8, max_seconds=60),
    )
```

- Os fatos do usuário entram no system prompt (`facts_prompt`) **e** o
  modelo ganha as ferramentas para gravar novos (`fact_tools`), sempre
  presos ao `subject` — o id do usuário logado.
- O RAG entra como ferramenta (`retrieve_tool`) sobre o `Retriever` com o
  store Django. Para indexar, chame `await RETRIEVER.index(chunks)` num
  comando de gerenciamento ou numa task.
- O agente é montado **por requisição**, porque o system prompt depende do
  usuário. O `Retriever`, os stores e o `GENERATOR` (com o cliente HTTP do
  Ollama dentro) são do processo.

## A view

```python title="assistant/views.py"
# docs-example: skip (needs Django)
import json

from django.http import HttpRequest, JsonResponse
from django.views.decorators.http import require_POST

from assistant.agent import build_agent, default_generator
from tempest_agents.errors import ErrorKindEnum, make_error


@require_POST
async def ask(request: HttpRequest) -> JsonResponse:
    user = await request.auser()
    if not user.is_authenticated:
        return JsonResponse({"detail": "login required"}, status=401)
    goal = str(json.loads(request.body).get("goal", "")).strip()
    if not goal:
        raise make_error(ErrorKindEnum.INVALID_INPUT, "goal is required", details={"field": "goal"})
    agent = await build_agent(str(user.pk), default_generator())
    run = await agent.run(goal)
    return JsonResponse(
        {
            "output": run.output,
            "succeeded": run.succeeded,
            "stop_reason": run.stop_reason,
            "tool_calls": run.tool_calls,
        },
        status=200 if run.succeeded else 503,
    )
```

```python title="proj/urls.py"
# docs-example: skip (needs Django)
from django.urls import path

from assistant.views import ask

urlpatterns = [path("ask/", ask)]
```

- **View `async def`**: `await agent.run(...)` direto, sem `asyncio.run`.
  Sirva o projeto por ASGI (`uvicorn proj.asgi:application`, por exemplo).
  Medido no Django 6.1.4: sob WSGI cada requisição a uma view async rodou
  num event loop diferente; sob ASGI, todas no mesmo — que é onde um cliente
  HTTP compartilhado como o do `GENERATOR` deve viver, e a view não ocupa
  uma thread enquanto o modelo pensa.
- **`run.succeeded` decide o status.** Uma execução cortada por orçamento ou
  com o backend fora do ar não é resposta: vai como `503`, com o
  `stop_reason` dizendo por quê.
- **Objetivo vazio** levanta pelo mesmo `make_error` que o núcleo usa — e
  por isso segue o mesmo caminho de erro da próxima seção.

## Erros viram resposta HTTP

=== "Middleware (mantém `code` e `details`)"

    ```python title="assistant/middleware.py"
    # docs-example: skip (needs Django)
    from collections.abc import Awaitable, Callable

    from asgiref.sync import markcoroutinefunction
    from django.http import HttpRequest, HttpResponseBase, JsonResponse

    from tempest_agents.errors import TempestError


    class TempestErrorMiddleware:
        async_capable = True
        sync_capable = False

        def __init__(
            self, get_response: Callable[[HttpRequest], Awaitable[HttpResponseBase]]
        ) -> None:
            self.get_response = get_response
            markcoroutinefunction(self)

        async def __call__(self, request: HttpRequest) -> HttpResponseBase:
            return await self.get_response(request)

        async def process_exception(
            self, request: HttpRequest, exception: Exception
        ) -> JsonResponse | None:
            if not isinstance(exception, TempestError):
                return None
            return JsonResponse(
                {"code": exception.code, "detail": exception.message, "details": exception.details},
                status=exception.status_code,
            )
    ```

    ```python title="proj/settings.py"
    # docs-example: skip (needs Django)
    MIDDLEWARE = [
        "django.contrib.sessions.middleware.SessionMiddleware",
        "django.contrib.auth.middleware.AuthenticationMiddleware",
        "assistant.middleware.TempestErrorMiddleware",
    ]
    ```

    Na execução de verificação, `POST /ask/` com `{"goal": ""}` respondeu:

    ```text
    422 {'code': 'VALIDATION_ERROR', 'detail': 'goal is required', 'details': {'field': 'goal'}}
    ```

    `TempestError` vem do `tempest-common`: `tempest_agents.errors` só o
    reexporta, então tanto faz importar de um ou de outro — é o mesmo
    objeto. Ele é a base de todas as categorias, por isso o middleware pega
    qualquer erro do núcleo. Para tratar **uma categoria só**, troque
    `TempestError` pela classe dela (`InvalidInputError`,
    `PayloadTooLargeError`...) no `isinstance`, ou capture-a na view:

    ```python title="assistant/views.py"
    # docs-example: skip (needs Django)
    from tempest_agents.errors import InvalidInputError


    async def ask_or_hint(request: HttpRequest) -> JsonResponse:
        try:
            return await ask(request)
        except InvalidInputError as error:
            return JsonResponse({"hint": error.message, "field": error.details.get("field")}, status=400)
    ```

    Na execução de verificação (Django 6.1.4, `tempest-common` 0.3.0),
    `POST` com `{"goal": ""}` nessa view respondeu
    `400 {'hint': 'goal is required', 'field': 'goal'}`; um `NotFoundError`
    que o teste fez `ask` levantar passou pelo `except` e chegou ao
    middleware, que respondeu
    `404 {'code': 'NOT_FOUND', 'detail': 'voice not found', 'details': {}}`.
    Um projeto que ainda importa `TempestAgentsError` continua igual: o nome
    é um apelido de `TempestError` (`TempestAgentsError is TempestError`).

=== "Factories (exceções nativas do Django)"

    ```python title="assistant/error_factories.py"
    # docs-example: skip (needs Django)
    from typing import Any

    from django.core.exceptions import BadRequest, PermissionDenied
    from django.http import Http404

    from tempest_agents.errors import ErrorKindEnum, register_error_factory


    def bad_request(message: str, /, *, code: str | None, details: dict[str, Any]) -> BaseException:
        return BadRequest(message)


    def not_found(message: str, /, *, code: str | None, details: dict[str, Any]) -> BaseException:
        return Http404(message)


    def forbidden(message: str, /, *, code: str | None, details: dict[str, Any]) -> BaseException:
        return PermissionDenied(message)


    def register_django_errors() -> None:
        register_error_factory(ErrorKindEnum.INVALID_INPUT, bad_request)
        register_error_factory(ErrorKindEnum.PAYLOAD_TOO_LARGE, bad_request)
        register_error_factory(ErrorKindEnum.NOT_FOUND, not_found)
        register_error_factory(ErrorKindEnum.FORBIDDEN, forbidden)
    ```

    ```python title="assistant/apps.py"
    # docs-example: skip (needs Django)
    from django.apps import AppConfig


    class AssistantConfig(AppConfig):
        name = "assistant"

        def ready(self) -> None:
            from assistant.error_factories import register_django_errors

            register_django_errors()
    ```

    O Django transforma `BadRequest` em `400`, `PermissionDenied` em `403` e
    `Http404` em `404` sozinho. Na execução de verificação, o mesmo
    `{"goal": ""}` respondeu `400`. O preço: essas exceções não carregam
    `code` nem `details`, e o Django não tem exceção nativa para `413`, por
    isso `PAYLOAD_TOO_LARGE` cai em `400` aqui.

Um ou outro, não os dois: com as factories registradas, o núcleo não
levanta mais `TempestError` naquelas categorias, e o middleware não tem
o que capturar.

## Testando sem modelo

O `default_generator` existe para o teste trocá-lo por um `ScriptedBackend` — com `unittest.mock.patch` no nome que a view importou:

```python title="assistant/tests.py"
# docs-example: skip (needs Django)
import json
from unittest.mock import patch

from django.contrib.auth.models import User
from django.test import AsyncClient, TestCase

from assistant.agent import FACTS
from tempest_agents.agents.testing import ScriptedBackend, replies, replies_with_tool


class AskViewTests(TestCase):
    async def test_the_agent_remembers_the_plan(self) -> None:
        user = await User.objects.acreate_user("ana", password="x")
        client = AsyncClient()
        await client.aforce_login(user)
        backend = ScriptedBackend(
            [
                replies_with_tool("fact_remember", {"key": "plan", "value": "enterprise"}),
                replies("Anotei seu plano."),
            ]
        )

        with patch("assistant.views.default_generator", return_value=backend):
            response = await client.post(
                "/ask/",
                data=json.dumps({"goal": "Meu plano é enterprise."}),
                content_type="application/json",
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["tool_calls"], ["fact_remember"])
        facts = await FACTS.all(subject=str(user.pk))
        self.assertEqual([(fact.key, fact.value) for fact in facts], [("plan", "enterprise")])
```

Na execução de verificação, a requisição seguinte do mesmo usuário recebeu
`- plan: enterprise` no system prompt: o fato que o agente gravou pelo ORM
voltou como contexto.

## Recapitulando

- `FactStore` = `get`, `put`, `forget`, `all`; `VectorStore` = `add`,
  `search`. Implementados com o ORM async do Django, sem pacote de
  integração.
- `add` substitui por fonte, numa transação via `sync_to_async`.
- View `async def` monta o agente por requisição e decide o status por
  `run.succeeded`.
- `TempestError` (do `tempest-common`) vira `JsonResponse` num middleware, ou vira exceção
  nativa do Django por `register_error_factory`.
