"""Framework-free errors of the AI core, with a registrable translation point.

The core refuses bad input in a handful of places (an audio file with too
many channels, a Bark voice that does not exist, a hosted speech endpoint
answering ``413``). It never raises a web framework's exception: it builds
one through :func:`make_error`, which picks the class for the error's
:class:`ErrorKindEnum`:

* with nothing registered, the package's own error —
  :class:`InvalidInputError`, :class:`NotFoundError`,
  :class:`ForbiddenError` or :class:`PayloadTooLargeError`, all subclasses
  of :class:`TempestAgentsError`;
* with a factory registered for that kind (:func:`register_error_factory`),
  whatever the factory returns, built from the same message, ``code`` and
  ``details``.

That is how a web layer keeps its status codes. ``tempest-fastapi-sdk``
registers its ``ValidationException``/``NotFoundException``/
``ForbiddenException``/``FileTooLargeException`` when it is imported, so a
service that calls ``tempest_fastapi_sdk.genai`` keeps getting the same
``HTTPException`` subclass, and the same 4xx, that it got before the core
moved here. A Django project registers its own, or catches
:class:`TempestAgentsError`.

The registry is process-wide: register once, at import or startup, not per
request. :func:`register_error_factory` returns the factory it replaced so
a test can put it back.
"""

from __future__ import annotations

from typing import Any, ClassVar, Protocol

from tempest_common.enums import BaseStrEnum


class ErrorKindEnum(BaseStrEnum):
    """Category of a core error; the key of the factory registry.

    Attributes:
        INVALID_INPUT: The caller's input breaks a rule (HTTP ``422``).
        NOT_FOUND: A named resource does not exist (HTTP ``404``).
        FORBIDDEN: The caller may not do this (HTTP ``403``).
        PAYLOAD_TOO_LARGE: The input is larger than accepted (HTTP ``413``).
    """

    INVALID_INPUT = "invalid_input"
    NOT_FOUND = "not_found"
    FORBIDDEN = "forbidden"
    PAYLOAD_TOO_LARGE = "payload_too_large"


class TempestAgentsError(Exception):
    """Base of every error the AI core raises on its own.

    Carries the same context a web layer's exception needs: a human
    message, a stable machine ``code`` and free-form ``details``.

    Class attributes:
        kind (ErrorKindEnum): The category, for code that dispatches on it.
        code (str): Default machine-readable identifier.
        status_code (int): The HTTP status the category maps to, for a
            caller that wants to answer with it. Informational: nothing in
            this package reads it.

    Attributes:
        message (str): The message passed in.
        code (str): The ``code`` passed in, or the class default.
        details (dict[str, Any]): Context attached by the raise site.
    """

    kind: ClassVar[ErrorKindEnum]
    code: str = "TEMPEST_AGENTS_ERROR"
    status_code: ClassVar[int] = 500

    def __init__(
        self,
        message: str,
        /,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the error.

        Args:
            message (str): Human-readable explanation.
            code (str | None): Override the class-level ``code``.
            details (dict[str, Any] | None): Context for the caller.
        """
        super().__init__(message)
        self.message: str = message
        self.code = code if code is not None else type(self).code
        self.details: dict[str, Any] = dict(details or {})


class InvalidInputError(TempestAgentsError):
    """The input breaks a rule beyond its schema (category ``422``)."""

    kind: ClassVar[ErrorKindEnum] = ErrorKindEnum.INVALID_INPUT
    code: str = "VALIDATION_ERROR"
    status_code: ClassVar[int] = 422


class NotFoundError(TempestAgentsError):
    """A named resource does not exist (category ``404``)."""

    kind: ClassVar[ErrorKindEnum] = ErrorKindEnum.NOT_FOUND
    code: str = "NOT_FOUND"
    status_code: ClassVar[int] = 404


class ForbiddenError(TempestAgentsError):
    """The caller may not perform the operation (category ``403``)."""

    kind: ClassVar[ErrorKindEnum] = ErrorKindEnum.FORBIDDEN
    code: str = "FORBIDDEN"
    status_code: ClassVar[int] = 403


class PayloadTooLargeError(TempestAgentsError):
    """The input is larger than accepted (category ``413``)."""

    kind: ClassVar[ErrorKindEnum] = ErrorKindEnum.PAYLOAD_TOO_LARGE
    code: str = "FILE_TOO_LARGE"
    status_code: ClassVar[int] = 413


class ErrorFactory(Protocol):
    """Builds the exception raised for one :class:`ErrorKindEnum`.

    The shape is the constructor of ``tempest_fastapi_sdk``'s
    ``AppException`` subclasses, so such a class registers as is:
    ``register_error_factory(ErrorKindEnum.INVALID_INPUT,
    ValidationException)``.
    """

    def __call__(
        self,
        message: str,
        /,
        *,
        code: str | None,
        details: dict[str, Any],
    ) -> BaseException:
        """Build the exception.

        Args:
            message (str): Human-readable explanation.
            code (str | None): The raise site's ``code``; ``None`` means
                "use your default".
            details (dict[str, Any]): Context attached by the raise site.

        Returns:
            BaseException: The exception the core raises.
        """
        ...


DEFAULT_ERRORS: dict[ErrorKindEnum, type[TempestAgentsError]] = {
    ErrorKindEnum.INVALID_INPUT: InvalidInputError,
    ErrorKindEnum.NOT_FOUND: NotFoundError,
    ErrorKindEnum.FORBIDDEN: ForbiddenError,
    ErrorKindEnum.PAYLOAD_TOO_LARGE: PayloadTooLargeError,
}
"""The package's own error per kind, used when no factory is registered."""

_FACTORIES: dict[ErrorKindEnum, ErrorFactory] = {}


def register_error_factory(
    kind: ErrorKindEnum, factory: ErrorFactory | None
) -> ErrorFactory | None:
    """Make :func:`make_error` build ``kind`` errors with ``factory``.

    Args:
        kind (ErrorKindEnum): The category to translate.
        factory (ErrorFactory | None): The builder; ``None`` removes the
            registration, so the package's own error is raised again.

    Returns:
        ErrorFactory | None: The factory registered before, so a caller
        (a test, typically) can restore it.
    """
    previous = _FACTORIES.pop(kind, None)
    if factory is not None:
        _FACTORIES[kind] = factory
    return previous


def make_error(
    kind: ErrorKindEnum,
    message: str,
    *,
    code: str | None = None,
    details: dict[str, Any] | None = None,
) -> BaseException:
    """Build the exception the core raises for ``kind``.

    The caller raises it (``raise make_error(...) from exc``), so chaining
    and the type checker's control flow keep working at the raise site.

    Args:
        kind (ErrorKindEnum): The category of the failure.
        message (str): Human-readable explanation.
        code (str | None): Machine identifier; ``None`` keeps the default
            of whichever class is built.
        details (dict[str, Any] | None): Context for the caller.

    Returns:
        BaseException: The registered factory's exception, or the
        package's own :class:`TempestAgentsError` subclass.
    """
    context: dict[str, Any] = dict(details or {})
    factory = _FACTORIES.get(kind)
    if factory is not None:
        return factory(message, code=code, details=context)
    return DEFAULT_ERRORS[kind](message, code=code, details=context)


__all__: list[str] = [
    "DEFAULT_ERRORS",
    "ErrorFactory",
    "ErrorKindEnum",
    "ForbiddenError",
    "InvalidInputError",
    "NotFoundError",
    "PayloadTooLargeError",
    "TempestAgentsError",
    "make_error",
    "register_error_factory",
]
