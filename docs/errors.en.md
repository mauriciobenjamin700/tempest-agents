---
description: "Use to handle the AI core's errors in your framework; covers TempestError (from tempest-common), ErrorKindEnum, make_error and register_error_factory, and their use in the SDK and Django."
---

# Errors

The AI core refuses bad input in a few places: an audio file with too many
channels, a voice that does not exist, a speech endpoint answering `413`. In
a package that runs on any framework, the question is: **which exception
does it raise?**

It cannot be FastAPI's (the package does not import FastAPI), nor Django's.
The answer is a translation point:

- **with nothing registered**, the category's exception comes out — a
  subclass of `TempestError`;
- **with a factory registered** for that category, whatever the factory
  returns comes out, built from the same message, the same `code` and the
  same `details`.

```python
from tempest_agents.errors import TempestError, register_error_factory
```

## The errors come from `tempest-common`

Since 0.1.1, `tempest_agents.errors` defines no class or function: it
re-exports the objects of `tempest_common.errors`, the framework-free base
package `tempest-agents` already installs. The import path is unchanged;
the object is the same one (`is`, not a copy):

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

What that changes for you:

- **One registry per process.** A factory registered through
  `tempest_agents.errors.register_error_factory` applies to every package
  that builds its errors through `tempest-common`, and the other way round.
- **`TempestAgentsError` is an alias of `TempestError`**: the
  `except TempestAgentsError` you already wrote keeps catching every
  category. New code uses `TempestError`.
- **The base's `code`** went from `TEMPEST_AGENTS_ERROR` to
  `INTERNAL_SERVER_ERROR`. No category changed its `code`, and the core
  never raises the base directly.

## The categories

Each error has a category (`ErrorKindEnum`), which is the registry key:

| `ErrorKindEnum` | Own exception | Default `code` | `status_code` |
| --- | --- | --- | --- |
| `INVALID_INPUT` | `InvalidInputError` | `VALIDATION_ERROR` | `422` |
| `NOT_FOUND` | `NotFoundError` | `NOT_FOUND` | `404` |
| `FORBIDDEN` | `ForbiddenError` | `FORBIDDEN` | `403` |
| `PAYLOAD_TOO_LARGE` | `PayloadTooLargeError` | `FILE_TOO_LARGE` | `413` |
| `UNAUTHORIZED` | `UnauthorizedError` | `UNAUTHORIZED` | `401` |
| `CONFLICT` | `ConflictError` | `CONFLICT` | `409` |
| `TOO_MANY_REQUESTS` | `TooManyRequestsError` | `TOO_MANY_REQUESTS` | `429` |

The last three came with `tempest-common`; the AI core today raises only
`INVALID_INPUT` and `PAYLOAD_TOO_LARGE`, but your code can use any of them
through `make_error`.

Every `TempestError` carries `message`, `code`, `details` (a `dict`)
and `kind`. `status_code` is informational: nothing in the package reads it;
it exists for your web layer to answer with.

## Nothing registered: the package's exception

`OllamaSpeech` refuses the `language` argument (Ollama takes the language
from the voice) and translates a `400` from the daemon into invalid input:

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
        await speech.synthesize("Hello", language="en")
    except InvalidInputError as error:
        print(type(error).__name__, error.code, error.status_code)  # InvalidInputError VALIDATION_ERROR 422
        print(error.details)  # {'field': 'language'}

    try:
        await speech.synthesize("Hello", voice="pirate")
    except TempestError as error:
        print(error.kind, error.message)  # invalid_input voice 'pirate' not found
        print(error.details)  # {'backend': 'ollama', 'model': 'phonon'}


asyncio.run(main())
```

Catching `TempestError` catches every category; catching
`InvalidInputError` catches only that one.

## Registered: your framework's exception

`register_error_factory(category, factory)` makes the core build your
exception instead of its own. The factory is any callable shaped like
`ErrorFactory` — a class works:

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
        await OllamaSpeech("phonon").synthesize("Hello", language="en")
    except UnprocessableError as error:
        print(type(error).__name__, error.code, error.details)  # UnprocessableError UNPROCESSABLE {'field': 'language'}

    built = make_error(ErrorKindEnum.INVALID_INPUT, "bad", code="MY_CODE")
    print(type(built).__name__, getattr(built, "code"))  # UnprocessableError MY_CODE

    register_error_factory(ErrorKindEnum.INVALID_INPUT, previous)
    print(type(make_error(ErrorKindEnum.INVALID_INPUT, "bad")).__name__)  # InvalidInputError


asyncio.run(main())
```

- The factory receives the message (positional), `code` and `details`
  (keyword). `code=None` means "use your default" — that is why the first
  error came out as `UNPROCESSABLE` and the second, which passed
  `code="MY_CODE"`, with its own.
- `register_error_factory` returns the previous factory. Passing `None`
  removes the registration and the package's exception comes back.
- `make_error` is the same construction point the core uses internally —
  your code can use it to raise an error that follows the registry.
- There is also `register_error_class(cls, subclass)`, from
  `tempest-common`: instead of one factory per category, it registers a
  **subclass** of the framework-free class. Code that catches the original
  class still catches the error. Details in the `tempest-common` docs.

!!! warning "The registry is process-wide"
    Register once, at import or startup — not per request. In a test that
    registers, put the previous factory back at the end (that is what the
    return value is for).

## How `tempest-fastapi-sdk` uses this

The SDK's `AppException` classes (`ValidationException`,
`NotFoundException`, `ForbiddenException`, `FileTooLargeException`) already
take the message positionally and `code`/`details` as keywords — the
`ErrorFactory` shape — so each one registers as is. The design is for the
SDK to register each one under its category when it is imported. That way a
FastAPI service calling `tempest_fastapi_sdk.genai` keeps getting the same
`HTTPException` subclass, and the same 4xx, as before the core moved here —
without changing a line.

## In a Django project

Two ways out, both a few lines long:

1. **Catch `TempestError`** (or one category) in a middleware and answer with
   `JsonResponse(..., status=error.status_code)`. Keeps `code` and
   `details` in the response.
2. **Register factories** returning the exceptions Django already turns
   into a response: `BadRequest` (400), `PermissionDenied` (403), `Http404`
   (404). No middleware needed, but `code` and `details` are lost, because
   those exceptions do not carry them.

The code for both, tested in a Django project, is in the
[Django recipe](recipes/django.md#errors-become-http-responses).

## Recap

- The errors are the objects of `tempest_common.errors`, re-exported; the
  registry is one per process, and `TempestAgentsError` is `TempestError`.
- Nothing registered: `InvalidInputError`, `NotFoundError`,
  `ForbiddenError`, `PayloadTooLargeError` (and the 401, 409 and 429
  categories) — all `TempestError`, with `code`, `details` and
  `status_code`.
- `register_error_factory(kind, factory)` swaps in your framework's
  exception, with the same message, `code` and `details`.
- Register once per process; the return value is the previous factory.
- Next step: the [Django recipe](recipes/django.md).
