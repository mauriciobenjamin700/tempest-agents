---
description: "Use to run an agent and RAG in a Django project; covers FactStore and VectorStore on Django's async ORM, an async view with the agent and errors turned into 4xx responses."
---

# Django

`tempest-agents` has no Django integration package, and does not need one:
the points where your database comes in are small `Protocol`s. This recipe
implements two of them with the Django ORM and wires everything into an async
view:

- a **`FactStore`** (the agent's facts, per user) — four methods;
- a **`VectorStore`** (the RAG chunks) — two methods;
- an **async view** that builds the agent with both;
- a **middleware** that turns `TempestError` into a 4xx `JsonResponse`.

!!! warning "These blocks do not run in the package's suite"
    Django is not a dependency of `tempest-agents`, not even a development
    one. That is why the blocks on this page start with the marker
    `# docs-example: skip (needs Django)` and the examples guard
    (`tests/test_docs_examples_guard.py`) skips them — unlike every other
    page, where each block runs and passes `mypy --strict`.

    The code was checked by hand in a Django 6.1.4 project on SQLite: the
    migrations, the four `FactStore` methods, the per-source replacement of
    the `VectorStore`, the view (401, 422 and 200) and the fact written by
    the agent reaching the system prompt of the next request. It also passed
    `mypy --strict` with `django-stubs`. The outputs quoted below come from
    that run.

Requires Django 5.0 or newer (`request.auser()`; the async ORM — `aget`,
`aupdate_or_create`, `adelete`, `async for` — exists since 4.1).

## The models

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

Two decisions:

- **`subject` is `""`, not `NULL`, when a fact has no owner.** `FactStore`
  accepts `subject=None`, but a unique constraint over `NULL` does not behave
  the same on every database (in standard SQL, two `NULL`s do not collide).
  With `""` the `(subject, key)` constraint holds on any of them; the store
  converts both ways.
- **The vector lives in a `JSONField`** and similarity is computed in Python.
  It works on any database and serves up to a few thousand chunks — the same
  range as `InMemoryVectorStore`. Beyond that, replace `search` with a query
  on your database's vector extension; the rest of the recipe does not
  change.

```bash
python manage.py makemigrations assistant
python manage.py migrate
```

## The `FactStore`

The `Protocol` (`tempest_agents.agents.FactStore`) has four methods, all
async and keyed by `(subject, key)`:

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

Each method follows the `InMemoryFactStore` contract: `get` returns `None`
when there is no fact, `put` replaces the previous value, `forget` says
whether something was there, `all` comes back sorted by key and `[]` when
empty. In the verification run: `put("tz", ...)` twice left **one** fact with
the second value, and `forget` returned `True` and then `False`.

## The `VectorStore`

Continuing the same `assistant/stores.py`:

```python title="assistant/stores.py (continued)"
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

The contract of every store in the package, which `Retriever` relies on:

- **`add` replaces** everything the batch's sources held. Deleting and
  writing run in a single transaction, so a search in between never sees
  the source empty. `transaction.atomic` does not run in async code, so the
  database part goes in a sync function called through `sync_to_async`.
- Repeated chunks in the batch (same `source`, `index` and `text`) are kept
  once.
- `search` returns the `Chunk`s with `score`, and `[]` for `top_k <= 0`.

In the verification run, indexing `pix.md` and `boleto.md` and then
re-indexing only `pix.md` with new text left **2** rows, and the search
brought back the new text.

## Wiring the agent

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

- The user's facts go into the system prompt (`facts_prompt`) **and** the
  model gets the tools to write new ones (`fact_tools`), always bound to the
  `subject` — the logged-in user's id.
- RAG comes in as a tool (`retrieve_tool`) over the `Retriever` with the
  Django store. To index, call `await RETRIEVER.index(chunks)` in a
  management command or a task.
- The agent is built **per request**, because the system prompt depends on
  the user. The `Retriever`, the stores and the `GENERATOR` (holding the
  Ollama HTTP client) belong to the process.

## The view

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

- **`async def` view**: `await agent.run(...)` directly, no `asyncio.run`.
  Serve the project over ASGI (`uvicorn proj.asgi:application`, for
  example). Measured on Django 6.1.4: under WSGI each request to an async
  view ran on a different event loop; under ASGI, all on the same one —
  which is where a shared HTTP client like the `GENERATOR`'s should live, and
  the view does not hold a thread while the model thinks.
- **`run.succeeded` decides the status.** A run cut by the budget or with
  the backend down is not an answer: it goes out as `503`, with
  `stop_reason` saying why.
- **An empty goal** raises through the same `make_error` the core uses — and
  so it follows the same error path as the next section.

## Errors become HTTP responses

=== "Middleware (keeps `code` and `details`)"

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

    In the verification run, `POST /ask/` with `{"goal": ""}` answered:

    ```text
    422 {'code': 'VALIDATION_ERROR', 'detail': 'goal is required', 'details': {'field': 'goal'}}
    ```

    `TempestError` comes from `tempest-common`: `tempest_agents.errors` only
    re-exports it, so importing from either is the same — it is the same
    object. It is the base of every category, which is why the middleware
    catches any core error. To handle **a single category**, replace
    `TempestError` with its class (`InvalidInputError`,
    `PayloadTooLargeError`...) in the `isinstance`, or catch it in the view:

    ```python title="assistant/views.py"
    # docs-example: skip (needs Django)
    from tempest_agents.errors import InvalidInputError


    async def ask_or_hint(request: HttpRequest) -> JsonResponse:
        try:
            return await ask(request)
        except InvalidInputError as error:
            return JsonResponse({"hint": error.message, "field": error.details.get("field")}, status=400)
    ```

    In the verification run (Django 6.1.4, `tempest-common` 0.3.0), a
    `POST` with `{"goal": ""}` to that view answered
    `400 {'hint': 'goal is required', 'field': 'goal'}`; a `NotFoundError`
    the test made `ask` raise went past the `except` and reached the
    middleware, which answered
    `404 {'code': 'NOT_FOUND', 'detail': 'voice not found', 'details': {}}`.
    A project that still imports `TempestAgentsError` is unchanged: the name
    is an alias of `TempestError` (`TempestAgentsError is TempestError`).

=== "Factories (Django's native exceptions)"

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

    Django turns `BadRequest` into `400`, `PermissionDenied` into `403` and
    `Http404` into `404` on its own. In the verification run, the same
    `{"goal": ""}` answered `400`. The price: those exceptions carry neither
    `code` nor `details`, and Django has no native exception for `413`, so
    `PAYLOAD_TOO_LARGE` falls back to `400` here.

One or the other, not both: with the factories registered, the core no
longer raises `TempestError` in those categories, and the middleware
has nothing to catch.

## Testing without a model

`default_generator` exists so a test can swap it for a `ScriptedBackend` —
with `unittest.mock.patch` on the name the view imported:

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
                replies("Noted your plan."),
            ]
        )

        with patch("assistant.views.default_generator", return_value=backend):
            response = await client.post(
                "/ask/",
                data=json.dumps({"goal": "My plan is enterprise."}),
                content_type="application/json",
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["tool_calls"], ["fact_remember"])
        facts = await FACTS.all(subject=str(user.pk))
        self.assertEqual([(fact.key, fact.value) for fact in facts], [("plan", "enterprise")])
```

In the verification run, the same user's next request got
`- plan: enterprise` in the system prompt: the fact the agent wrote through
the ORM came back as context.

## Recap

- `FactStore` = `get`, `put`, `forget`, `all`; `VectorStore` = `add`,
  `search`. Implemented with Django's async ORM, no integration package.
- `add` replaces per source, in a transaction through `sync_to_async`.
- An `async def` view builds the agent per request and decides the status
  from `run.succeeded`.
- `TempestError` (from `tempest-common`) becomes a `JsonResponse` in a middleware, or a native
  Django exception through `register_error_factory`.
