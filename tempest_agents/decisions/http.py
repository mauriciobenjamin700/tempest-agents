"""Decision model served over HTTP by a ``/v1/systemone`` endpoint.

Speaks the request and response format of the ``POST /v1/systemone`` examples
on the decision model cards (``transformers serve``, vLLM, SGLang). ``httpx``
is imported on first use.
"""

from __future__ import annotations

import asyncio
import json
from types import TracebackType
from typing import TYPE_CHECKING, Self

from pydantic import JsonValue
from tempest_common.errors import ErrorKindEnum, make_error
from tempest_common.redaction import RedactionPolicy

from tempest_agents.decisions.errors import DecisionBackendError
from tempest_agents.decisions.schemas import DecisionRequest, DecisionResponse

if TYPE_CHECKING:
    import httpx

_ERROR_BODY_LIMIT: int = 500
_CONNECT_ATTEMPTS: int = 2


class SystemOneHTTPDecisionModel:
    """A :class:`~tempest_agents.decisions.DecisionModel` behind an HTTP server.

    A request that fails to connect is sent once more; timeouts and error
    statuses are not retried.

    Attributes:
        url (str): The endpoint the requests are posted to.
        model (str | None): Model name sent with each request.
        timeout (float): Timeout in seconds of the client this instance owns.
    """

    def __init__(
        self,
        base_url: str,
        *,
        model: str | None = None,
        path: str = "/v1/systemone",
        api_key: str | None = None,
        timeout: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        """Configure the backend without opening a connection.

        Args:
            base_url (str): Server address, with or without a trailing slash.
            model (str | None): Sent as the top-level ``model`` field when
                given.
            path (str): Endpoint path under ``base_url``.
            api_key (str | None): Sent as ``Authorization: Bearer`` when
                given. Printable ASCII with no surrounding whitespace.
            timeout (float): Per-request timeout in seconds. Ignored when
                ``client`` is given.
            client (httpx.AsyncClient | None): An injected client. It is used
                as configured and never closed by this instance.

        Raises:
            InvalidInputError: When ``api_key`` is empty, has surrounding
                whitespace or holds a character that is not printable ASCII
                (or the class registered for ``INVALID_INPUT``). The value
                is not echoed.
        """
        if api_key is not None and not (
            api_key
            and api_key.isascii()
            and api_key.isprintable()
            and api_key == api_key.strip()
        ):
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                "api_key must be printable ASCII with no surrounding "
                "whitespace; check for a trailing newline",
                code="DECISION_API_KEY",
            )
        self.url: str = f"{base_url.rstrip('/')}/{path.lstrip('/')}"
        self.model: str | None = model
        self.timeout: float = timeout
        self._api_key: str | None = api_key
        self._client: httpx.AsyncClient | None = client
        self._owns_client: bool = client is None

    async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
        """Post the request and parse the answers.

        Args:
            request (DecisionRequest): The state and the questions about it.

        Returns:
            DecisionResponse: One answer per asked question.

        Raises:
            InvalidInputError: When an image cannot be read or recognized
                (or the class registered for ``INVALID_INPUT``).
            DecisionBackendError: When the server cannot be reached, answers
                with a status outside 2xx, or returns a body that does not
                answer the questions or is nested too deeply to read.
        """
        body = await asyncio.to_thread(request.to_wire)
        if self.model is not None:
            body["model"] = self.model
        response = await self._post(body)
        if not response.is_success:
            raise DecisionBackendError(
                f"the decision server answered {response.status_code}: "
                f"{self._safe_text(response.text)}"
            )
        try:
            payload = response.json()
        except (ValueError, RecursionError):
            raise DecisionBackendError("the response is not JSON") from None
        if not isinstance(payload, dict):
            raise DecisionBackendError("the response is not a JSON object")
        try:
            return DecisionResponse.from_wire(self._scrub(payload), request)
        except RecursionError:
            raise DecisionBackendError(
                "the response is nested too deeply to read"
            ) from None
        except DecisionBackendError as exc:
            raise DecisionBackendError(self._safe_text(str(exc))) from None

    async def aclose(self) -> None:
        """Close the HTTP client when this instance owns it."""
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def __aenter__(self) -> Self:
        """Enter the context.

        Returns:
            Self: This backend.
        """
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the owned client on leaving the context.

        Args:
            exc_type (type[BaseException] | None): Raised exception type.
            exc (BaseException | None): Raised exception.
            traceback (TracebackType | None): Its traceback.
        """
        await self.aclose()

    async def _post(self, body: dict[str, JsonValue]) -> httpx.Response:
        """Send the body, retrying once when the connection fails.

        Args:
            body (dict[str, JsonValue]): The JSON to post.

        Returns:
            httpx.Response: The server response, whatever its status.

        Raises:
            DecisionBackendError: When no response was received.
        """
        import httpx

        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        attempt = 1
        while True:
            try:
                return await self._client.post(self.url, json=body, headers=headers)
            except (httpx.HTTPError, httpx.InvalidURL) as exc:
                if isinstance(exc, httpx.ConnectError) and attempt < _CONNECT_ATTEMPTS:
                    attempt += 1
                    continue
                raise DecisionBackendError(
                    f"the decision request failed: {type(exc).__name__}: "
                    f"{self._safe_text(str(exc))}"
                ) from None

    def _scrub(self, payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
        """Replace the API key wherever the decoded response echoes it.

        Done before parsing because a validation error quotes long values
        cut in the middle, where the whole key can no longer be matched.

        Args:
            payload (dict[str, JsonValue]): The decoded response body.

        Returns:
            dict[str, JsonValue]: The body without the API key.
        """
        return {
            self._scrub_text(name): self._scrub_value(value)
            for name, value in payload.items()
        }

    def _scrub_value(self, value: JsonValue) -> JsonValue:
        """Replace the API key in one JSON value and everything inside it.

        Args:
            value (JsonValue): Any decoded JSON value.

        Returns:
            JsonValue: The value without the API key.
        """
        if isinstance(value, str):
            return self._scrub_text(value)
        if isinstance(value, list):
            return [self._scrub_value(item) for item in value]
        if isinstance(value, dict):
            return self._scrub(value)
        return value

    def _scrub_text(self, text: str) -> str:
        """Replace the API key, as sent or JSON-escaped, in a string.

        Args:
            text (str): Any text that came from outside.

        Returns:
            str: The text without the API key.
        """
        if self._api_key:
            for form in (self._api_key, json.dumps(self._api_key)[1:-1]):
                text = text.replace(form, RedactionPolicy().replacement)
        return text

    def _safe_text(self, text: str) -> str:
        """Redact credentials from server or transport text and truncate it.

        Redaction runs before the cut, so a secret crossing the limit is not
        left half visible.

        Args:
            text (str): Text that may echo what was sent.

        Returns:
            str: At most 500 characters without the API key.
        """
        return RedactionPolicy().redact_text(self._scrub_text(text))[:_ERROR_BODY_LIMIT]


__all__: list[str] = [
    "SystemOneHTTPDecisionModel",
]
