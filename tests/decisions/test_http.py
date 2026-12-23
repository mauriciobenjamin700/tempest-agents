"""Tests for the ``/v1/systemone`` HTTP backend."""

from __future__ import annotations

import json
import sys
import traceback
from collections.abc import Callable

import httpx
import pytest
from pydantic import JsonValue
from tempest_common.errors import InvalidInputError

from tempest_agents.decisions import (
    ChoiceQuestion,
    DecisionBackendError,
    DecisionModel,
    DecisionRequest,
    NoulAnswer,
    NoulQuestion,
    SystemOneHTTPDecisionModel,
)

PAYLOAD: dict[str, JsonValue] = {
    "answers": {"spam": {"noul": 0.9}},
    "usage": {"input_tokens": 12, "output_tokens": 1},
    "model": "served",
}

Handler = Callable[[httpx.Request], httpx.Response]


def _request() -> DecisionRequest:
    return DecisionRequest(
        state="buy now", questions={"spam": NoulQuestion(instructions="Is it spam?")}
    )


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=PAYLOAD)


def _client(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class Recorder:
    """A handler that keeps the requests it received."""

    def __init__(self, response: httpx.Response | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self.response: httpx.Response = response or httpx.Response(200, json=PAYLOAD)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.response


class Failing:
    """A handler that raises for the first ``times`` requests, then answers."""

    def __init__(self, error: type[httpx.TransportError], times: int) -> None:
        self.error: type[httpx.TransportError] = error
        self.times: int = times
        self.calls: int = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.calls <= self.times:
            raise self.error("boom", request=request)
        return httpx.Response(200, json=PAYLOAD)


async def test_payload_is_the_wire_request_plus_model() -> None:
    recorder = Recorder()
    backend: DecisionModel = SystemOneHTTPDecisionModel(
        "http://host:8000", model="nemotron", client=_client(recorder)
    )
    response = await backend.decide(_request())
    sent = recorder.requests[0]
    assert sent.method == "POST"
    assert str(sent.url) == "http://host:8000/v1/systemone"
    assert json.loads(sent.content) == {**_request().to_wire(), "model": "nemotron"}
    assert response.answers["spam"] == NoulAnswer(noul=0.9)
    assert response.usage is not None
    assert response.usage.input_tokens == 12
    assert response.model == "served"


async def test_no_model_leaves_the_field_out() -> None:
    recorder = Recorder()
    backend = SystemOneHTTPDecisionModel("http://host", client=_client(recorder))
    await backend.decide(_request())
    assert json.loads(recorder.requests[0].content) == _request().to_wire()


@pytest.mark.parametrize(
    ("base_url", "path"),
    [
        ("http://host/api/", "/v1/systemone"),
        ("http://host/api", "v1/systemone"),
        ("http://host/api//", "//v1/systemone"),
    ],
)
async def test_url_is_joined_without_double_slashes(base_url: str, path: str) -> None:
    recorder = Recorder()
    backend = SystemOneHTTPDecisionModel(base_url, path=path, client=_client(recorder))
    await backend.decide(_request())
    assert str(recorder.requests[0].url) == "http://host/api/v1/systemone"


async def test_authorization_is_sent_only_with_an_api_key() -> None:
    recorder = Recorder()
    client = _client(recorder)
    await SystemOneHTTPDecisionModel("http://host", client=client).decide(_request())
    await SystemOneHTTPDecisionModel("http://host", api_key="k", client=client).decide(
        _request()
    )
    assert "Authorization" not in recorder.requests[0].headers
    assert recorder.requests[1].headers["Authorization"] == "Bearer k"


async def test_non_2xx_raises_backend_error_with_truncated_body() -> None:
    body = "x" * 500 + "TAIL"
    backend = SystemOneHTTPDecisionModel(
        "http://host", client=_client(Recorder(httpx.Response(500, text=body)))
    )
    with pytest.raises(DecisionBackendError) as caught:
        await backend.decide(_request())
    message = str(caught.value)
    assert "500" in message
    assert "x" * 500 in message
    assert "TAIL" not in message


async def test_error_body_never_echoes_the_credential() -> None:
    key = "sk-very-secret-key"
    body = "a" * 490 + key + " Authorization: Bearer other-token-123"
    backend = SystemOneHTTPDecisionModel(
        "http://host",
        api_key=key,
        client=_client(Recorder(httpx.Response(401, text=body))),
    )
    with pytest.raises(DecisionBackendError) as caught:
        await backend.decide(_request())
    assert "sk-very" not in str(caught.value)
    assert "other-token-123" not in str(caught.value)


async def test_redirect_is_an_error() -> None:
    backend = SystemOneHTTPDecisionModel(
        "http://host", client=_client(Recorder(httpx.Response(302)))
    )
    with pytest.raises(DecisionBackendError, match="302"):
        await backend.decide(_request())


@pytest.mark.parametrize("body", ["not json", "[1, 2]"])
async def test_success_body_that_is_not_an_object_raises(body: str) -> None:
    backend = SystemOneHTTPDecisionModel(
        "http://host", client=_client(Recorder(httpx.Response(200, text=body)))
    )
    with pytest.raises(DecisionBackendError):
        await backend.decide(_request())


async def test_missing_question_in_answers_raises() -> None:
    backend = SystemOneHTTPDecisionModel(
        "http://host",
        client=_client(Recorder(httpx.Response(200, json={"answers": {}}))),
    )
    with pytest.raises(DecisionBackendError, match="spam"):
        await backend.decide(_request())


async def test_usage_absent_is_none() -> None:
    payload: dict[str, JsonValue] = {"answers": {"spam": {"noul": 0.9}}}
    backend = SystemOneHTTPDecisionModel(
        "http://host",
        client=_client(Recorder(httpx.Response(200, json=payload))),
    )
    assert (await backend.decide(_request())).usage is None


async def test_connect_error_is_retried_once() -> None:
    handler = Failing(httpx.ConnectError, times=1)
    backend = SystemOneHTTPDecisionModel("http://host", client=_client(handler))
    await backend.decide(_request())
    assert handler.calls == 2


async def test_second_connect_error_raises_backend_error() -> None:
    handler = Failing(httpx.ConnectError, times=2)
    backend = SystemOneHTTPDecisionModel("http://host", client=_client(handler))
    with pytest.raises(DecisionBackendError, match="ConnectError"):
        await backend.decide(_request())
    assert handler.calls == 2


@pytest.mark.parametrize("error", [httpx.ConnectTimeout, httpx.ReadTimeout])
async def test_timeouts_are_not_retried(error: type[httpx.TransportError]) -> None:
    handler = Failing(error, times=1)
    backend = SystemOneHTTPDecisionModel("http://host", client=_client(handler))
    with pytest.raises(DecisionBackendError, match=error.__name__):
        await backend.decide(_request())
    assert handler.calls == 1


async def test_http_status_error_is_not_retried() -> None:
    recorder = Recorder(httpx.Response(503))
    backend = SystemOneHTTPDecisionModel("http://host", client=_client(recorder))
    with pytest.raises(DecisionBackendError):
        await backend.decide(_request())
    assert len(recorder.requests) == 1


async def test_invalid_media_is_invalid_input_and_sends_nothing() -> None:
    recorder = Recorder()
    backend = SystemOneHTTPDecisionModel("http://host", client=_client(recorder))
    request = DecisionRequest(
        state="x",
        questions={"spam": NoulQuestion(instructions="Is it spam?")},
        media=[b"not an image"],
    )
    with pytest.raises(InvalidInputError):
        await backend.decide(request)
    assert recorder.requests == []


async def test_injected_client_is_left_open() -> None:
    client = _client(_ok)
    async with SystemOneHTTPDecisionModel("http://host", client=client) as backend:
        await backend.decide(_request())
    assert not client.is_closed


async def test_owned_client_uses_the_timeout_and_is_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[httpx.AsyncClient] = []
    real = httpx.AsyncClient

    def factory(*, timeout: float) -> httpx.AsyncClient:
        client = real(timeout=timeout, transport=httpx.MockTransport(_ok))
        created.append(client)
        return client

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    async with SystemOneHTTPDecisionModel("http://host", timeout=7.0) as backend:
        await backend.decide(_request())
        await backend.decide(_request())
        assert not created[0].is_closed
    assert len(created) == 1
    assert created[0].timeout == httpx.Timeout(7.0)
    assert created[0].is_closed


SECRET: str = "sk-SECRETKEY123456"
LONG_SECRET: str = "sk-proj-" + "A1b2C3d4" * 20


def _assert_no_leak(error: BaseException, secret: str) -> None:
    rendered = "".join(traceback.format_exception(error))
    for fragment in (secret, secret[:8], secret[-8:]):
        assert fragment not in str(error)
        assert fragment not in rendered


@pytest.mark.parametrize(
    "echoed",
    [SECRET, LONG_SECRET, "prefix " * 40 + LONG_SECRET + " suffix" * 40],
)
async def test_success_body_echoing_the_key_does_not_leak_it(echoed: str) -> None:
    key = SECRET if echoed == SECRET else LONG_SECRET
    payload: dict[str, JsonValue] = {"answers": {"spam": {"noul": echoed}}}
    backend = SystemOneHTTPDecisionModel(
        "http://host",
        api_key=key,
        client=_client(Recorder(httpx.Response(200, json=payload))),
    )
    with pytest.raises(DecisionBackendError, match="spam") as caught:
        await backend.decide(_request())
    _assert_no_leak(caught.value, key)


async def test_unknown_option_echoing_the_key_does_not_leak_it() -> None:
    request = DecisionRequest(
        state="x",
        questions={"kind": ChoiceQuestion(instructions="Which?", criteria=["a"])},
    )
    payload: dict[str, JsonValue] = {
        "answers": {"kind": {"choice": SECRET, "probabilities": {SECRET: 1.0}}}
    }
    backend = SystemOneHTTPDecisionModel(
        "http://host",
        api_key=SECRET,
        client=_client(Recorder(httpx.Response(200, json=payload))),
    )
    with pytest.raises(DecisionBackendError, match="kind") as caught:
        await backend.decide(request)
    _assert_no_leak(caught.value, SECRET)


async def test_long_parse_error_is_truncated() -> None:
    payload: dict[str, JsonValue] = {
        "answers": {"kind": {"choice": "z" * 2000, "probabilities": {"a": 1.0}}}
    }
    request = DecisionRequest(
        state="x",
        questions={"kind": ChoiceQuestion(instructions="Which?", criteria=["a"])},
    )
    backend = SystemOneHTTPDecisionModel(
        "http://host",
        client=_client(Recorder(httpx.Response(200, json=payload))),
    )
    with pytest.raises(DecisionBackendError) as caught:
        await backend.decide(request)
    assert len(str(caught.value)) <= 500


@pytest.mark.parametrize(
    "key",
    [
        "sk-SECRET\n",
        "sk-SEC\nRET",
        "sk-SECRÉT",
        "sk-SECRET\t",
        " sk-SECRET",
        "sk-SECRET ",
        "",
    ],
)
def test_malformed_api_key_is_invalid_input_without_echo(key: str) -> None:
    with pytest.raises(InvalidInputError) as caught:
        SystemOneHTTPDecisionModel("http://host", api_key=key)
    rendered = "".join(traceback.format_exception(caught.value))
    assert "api_key" in str(caught.value)
    assert "SEC" not in str(caught.value)
    assert key == "" or key not in rendered


async def test_transport_error_traceback_does_not_contain_the_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.LocalProtocolError(
            f"Illegal header value b'Bearer {SECRET}'", request=request
        )

    backend = SystemOneHTTPDecisionModel(
        "http://host", api_key=SECRET, client=_client(handler)
    )
    with pytest.raises(DecisionBackendError, match="LocalProtocolError") as caught:
        await backend.decide(_request())
    _assert_no_leak(caught.value, SECRET)


@pytest.mark.parametrize(
    "depth", [sys.getrecursionlimit() + 100, 100_000], ids=["scrub", "decode"]
)
async def test_deeply_nested_body_is_a_backend_error(depth: int) -> None:
    """A hostile body nested past the recursion limit is not a raw RecursionError.

    Just past the interpreter's recursion limit the JSON decodes but the
    credential scrub overflows; at 100 000 levels the decoder itself does.
    """
    body = '{"answers": {"spam": {"noul": 0.9}}, "extra": ' + "[" * depth
    body += "]" * depth + "}"
    backend = SystemOneHTTPDecisionModel(
        "http://host", client=_client(Recorder(httpx.Response(200, text=body)))
    )
    with pytest.raises(DecisionBackendError):
        await backend.decide(_request())
