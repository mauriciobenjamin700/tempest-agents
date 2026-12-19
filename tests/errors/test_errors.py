"""``tempest_agents.errors``: the package's own errors and the factory registry."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from tempest_agents.errors import (
    DEFAULT_ERRORS,
    ErrorKindEnum,
    ForbiddenError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    TempestAgentsError,
    make_error,
    register_error_factory,
)
from tempest_agents.genai.audio.decoding import load_audio


class WebError(Exception):
    """Stand-in for a web layer's exception (``AppException`` shape)."""

    def __init__(
        self,
        message: str | None = None,
        *,
        code: str | None = None,
        details: dict[str, Any] | None = None,
        status_code: int | None = None,
    ) -> None:
        """Store what the factory received.

        Args:
            message (str | None): The message.
            code (str | None): The code, ``None`` for the class default.
            details (dict[str, Any] | None): The context.
            status_code (int | None): Unused; mirrors ``AppException``.
        """
        super().__init__(message)
        self.message = message
        self.code = code if code is not None else "WEB_DEFAULT"
        self.details = details or {}
        self.status_code = status_code or 422


@pytest.fixture(autouse=True)
def isolated_registry() -> Iterator[None]:
    """Leave the process-wide registry as each test found it."""
    previous = {kind: register_error_factory(kind, None) for kind in ErrorKindEnum}
    yield
    for kind, factory in previous.items():
        register_error_factory(kind, factory)


class TestWithoutRegistration:
    @pytest.mark.parametrize(
        ("kind", "cls", "code"),
        [
            (ErrorKindEnum.INVALID_INPUT, InvalidInputError, "VALIDATION_ERROR"),
            (ErrorKindEnum.NOT_FOUND, NotFoundError, "NOT_FOUND"),
            (ErrorKindEnum.FORBIDDEN, ForbiddenError, "FORBIDDEN"),
            (ErrorKindEnum.PAYLOAD_TOO_LARGE, PayloadTooLargeError, "FILE_TOO_LARGE"),
        ],
    )
    def test_the_package_error_is_built(
        self, kind: ErrorKindEnum, cls: type[TempestAgentsError], code: str
    ) -> None:
        error = make_error(kind, "nope", details={"field": "x"})
        assert type(error) is cls
        assert isinstance(error, TempestAgentsError)
        assert error.kind is kind
        assert (error.message, error.code, error.details) == (
            "nope",
            code,
            {"field": "x"},
        )
        assert str(error) == "nope"

    def test_an_explicit_code_wins(self) -> None:
        error = make_error(ErrorKindEnum.NOT_FOUND, "gone", code="VOICE_NOT_FOUND")
        assert isinstance(error, NotFoundError)
        assert error.code == "VOICE_NOT_FOUND"

    def test_every_kind_has_a_default(self) -> None:
        assert set(DEFAULT_ERRORS) == set(ErrorKindEnum)
        assert all(cls.kind is kind for kind, cls in DEFAULT_ERRORS.items())

    def test_details_are_copied(self) -> None:
        details: dict[str, Any] = {"a": 1}
        error = make_error(ErrorKindEnum.INVALID_INPUT, "m", details=details)
        details["a"] = 2
        assert isinstance(error, InvalidInputError)
        assert error.details == {"a": 1}

    def test_a_core_raise_site_raises_the_package_error(self) -> None:
        """``load_audio`` refuses a WAV with too many channels."""
        import io
        import wave

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            handle.setnchannels(9)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(b"\x00\x00" * 9 * 10)
        with pytest.raises(InvalidInputError) as caught:
            load_audio(buffer.getvalue(), target_rate=16000)
        assert caught.value.details == {"max_channels": 8}


class TestWithAFactory:
    def test_the_factory_error_is_built_with_the_same_context(self) -> None:
        register_error_factory(ErrorKindEnum.INVALID_INPUT, WebError)
        error = make_error(
            ErrorKindEnum.INVALID_INPUT,
            "bad seed",
            code="SEED",
            details={"field": "seed"},
        )
        assert type(error) is WebError
        assert (error.message, error.code, error.details) == (
            "bad seed",
            "SEED",
            {"field": "seed"},
        )

    def test_a_missing_code_reaches_the_factory_as_none(self) -> None:
        register_error_factory(ErrorKindEnum.INVALID_INPUT, WebError)
        error = make_error(ErrorKindEnum.INVALID_INPUT, "m")
        assert isinstance(error, WebError)
        assert error.code == "WEB_DEFAULT"
        assert error.details == {}

    def test_other_kinds_keep_the_package_error(self) -> None:
        register_error_factory(ErrorKindEnum.INVALID_INPUT, WebError)
        assert type(make_error(ErrorKindEnum.NOT_FOUND, "m")) is NotFoundError

    def test_registration_returns_the_previous_factory(self) -> None:
        assert register_error_factory(ErrorKindEnum.FORBIDDEN, WebError) is None
        assert register_error_factory(ErrorKindEnum.FORBIDDEN, None) is WebError
        assert type(make_error(ErrorKindEnum.FORBIDDEN, "m")) is ForbiddenError

    def test_a_core_raise_site_raises_the_factory_error(self) -> None:
        import io
        import wave

        register_error_factory(ErrorKindEnum.INVALID_INPUT, WebError)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            handle.setnchannels(9)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(b"\x00\x00" * 9 * 10)
        with pytest.raises(WebError) as caught:
            load_audio(buffer.getvalue(), target_rate=16000)
        assert caught.value.details == {"max_channels": 8}
        assert caught.value.code == "WEB_DEFAULT"


class TestIsolation:
    """The autouse fixture restores the registry between tests."""

    def test_first_registers(self) -> None:
        register_error_factory(ErrorKindEnum.NOT_FOUND, WebError)
        assert isinstance(make_error(ErrorKindEnum.NOT_FOUND, "m"), WebError)

    def test_second_sees_nothing_registered(self) -> None:
        assert type(make_error(ErrorKindEnum.NOT_FOUND, "m")) is NotFoundError
