"""Framework-free errors of the AI core, re-exported from ``tempest-common``.

The core refuses bad input in a handful of places (an audio file with too
many channels, a Bark voice that does not exist, a hosted speech endpoint
answering ``413``). It never raises a web framework's exception: it builds
one through :func:`make_error`, which picks the class for the error's
:class:`ErrorKindEnum`:

* with nothing registered, the category class --
  :class:`InvalidInputError`, :class:`NotFoundError`,
  :class:`ForbiddenError`, :class:`PayloadTooLargeError`... -- all
  subclasses of :class:`TempestError`;
* with a factory registered for that kind (:func:`register_error_factory`),
  whatever the factory returns, built from the same message, ``code`` and
  ``details``.

Since 0.1.1 every name here **is** the object of
:mod:`tempest_common.errors` (``tempest_agents.errors.make_error is
tempest_common.errors.make_error``): this module keeps the import path,
``tempest-common`` owns the code. There is therefore a single registry per
process, shared with every other package that builds its errors through
``tempest-common``. ``tempest-fastapi-sdk`` registers its
``ValidationException``/``NotFoundException``/``ForbiddenException``/
``FileTooLargeException`` when it is imported, so a service that calls
``tempest_fastapi_sdk.genai`` keeps getting the same ``HTTPException``
subclass, and the same 4xx. A Django project registers its own, or catches
:class:`TempestError` (or one category).

:data:`TempestAgentsError` is the name 0.1.0 published for the base; it is
now :class:`TempestError` itself, so ``except TempestAgentsError`` keeps
catching every category.

The registry is process-wide: register once, at import or startup, not per
request. :func:`register_error_factory` and :func:`register_error_class`
return what they replaced so a test can put it back.
"""

from __future__ import annotations

from tempest_common.errors import DEFAULT_ERRORS as DEFAULT_ERRORS
from tempest_common.errors import ConflictError as ConflictError
from tempest_common.errors import ErrorFactory as ErrorFactory
from tempest_common.errors import ErrorKindEnum as ErrorKindEnum
from tempest_common.errors import ForbiddenError as ForbiddenError
from tempest_common.errors import InvalidInputError as InvalidInputError
from tempest_common.errors import NotFoundError as NotFoundError
from tempest_common.errors import PayloadTooLargeError as PayloadTooLargeError
from tempest_common.errors import TempestError as TempestError
from tempest_common.errors import TooManyRequestsError as TooManyRequestsError
from tempest_common.errors import UnauthorizedError as UnauthorizedError
from tempest_common.errors import make_error as make_error
from tempest_common.errors import register_error_class as register_error_class
from tempest_common.errors import register_error_factory as register_error_factory

TempestAgentsError = TempestError
"""The 0.1.0 name of the base: the same class as :class:`TempestError`."""

__all__: list[str] = [
    "DEFAULT_ERRORS",
    "ConflictError",
    "ErrorFactory",
    "ErrorKindEnum",
    "ForbiddenError",
    "InvalidInputError",
    "NotFoundError",
    "PayloadTooLargeError",
    "TempestAgentsError",
    "TempestError",
    "TooManyRequestsError",
    "UnauthorizedError",
    "make_error",
    "register_error_class",
    "register_error_factory",
]
