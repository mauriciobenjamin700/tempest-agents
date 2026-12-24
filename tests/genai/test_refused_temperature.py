"""A model that refuses ``temperature`` gets the call again without it.

Some models accept only their own default ``temperature`` and answer ``400``
with ``error.param == "temperature"`` and ``error.code ==
"unsupported_value"``. The provider here is an ``httpx.MockTransport`` that
answers exactly that whenever the body carries the field.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from tempest_agents.genai import (
    GenerationConfig,
    HostedAPIError,
    OpenAICompatGenerator,
    StreamTextDelta,
    StreamToolCalls,
)

MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "oi"}]
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {"name": "ping", "parameters": {"type": "object"}},
    }
]
REFUSAL: dict[str, Any] = {
    "message": "Unsupported value: 'temperature' does not support 0.2.",
    "type": "invalid_request_error",
    "param": "temperature",
    "code": "unsupported_value",
}
LOGGER: str = "tempest_agents.genai.openai_compat"


class Answer(BaseModel):
    """The structured reply the tests ask for.

    Attributes:
        ok (bool): The only field.
    """

    ok: bool


class Provider:
    """A provider that refuses any body carrying ``temperature``.

    Attributes:
        bodies (list[dict[str, Any]]): Every decoded request body, in order.
        error (dict[str, Any]): The ``error`` object of the refusal.
        status (int): The status of the refusal.
        always (bool): Refuse every request, with or without the field.
        reply (dict[str, Any]): The assistant message of a success.
    """

    def __init__(
        self,
        *,
        error: dict[str, Any] | None = None,
        status: int = 400,
        always: bool = False,
        reply: dict[str, Any] | None = None,
    ) -> None:
        """Build the provider.

        Args:
            error (dict[str, Any] | None): The ``error`` object to refuse
                with; ``None`` uses :data:`REFUSAL`.
            status (int): The status to refuse with.
            always (bool): Refuse even a body without ``temperature``.
            reply (dict[str, Any] | None): The assistant message to answer
                with; ``None`` answers ``"ok"``.
        """
        self.bodies: list[dict[str, Any]] = []
        self.error = error if error is not None else REFUSAL
        self.status = status
        self.always = always
        self.reply = reply or {"role": "assistant", "content": "ok"}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Record the body and answer it.

        Args:
            request (httpx.Request): The outgoing request.

        Returns:
            httpx.Response: The refusal, or a success in the asked format.
        """
        body: dict[str, Any] = json.loads(request.content)
        self.bodies.append(body)
        if self.always or "temperature" in body:
            return httpx.Response(self.status, json={"error": self.error})
        if body["stream"]:
            event = json.dumps({"choices": [{"delta": self.reply}]})
            return httpx.Response(200, text=f"data: {event}\n\ndata: [DONE]\n\n")
        choice = {"message": self.reply, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice]})

    @property
    def temperatures(self) -> list[float | None]:
        """Return the ``temperature`` of each request, ``None`` when absent.

        Returns:
            list[float | None]: One entry per request.
        """
        return [body.get("temperature") for body in self.bodies]


def generator(provider: Provider, **kwargs: Any) -> OpenAICompatGenerator:
    """Build a generator wired to ``provider``.

    Args:
        provider (Provider): The mock transport handler.
        **kwargs (Any): Extra constructor arguments.

    Returns:
        OpenAICompatGenerator: The generator under test.
    """
    return OpenAICompatGenerator(
        "picky-model",
        api_key="sk-test",
        base_url="https://api.example.com/v1",
        transport=httpx.MockTransport(provider),
        **kwargs,
    )


async def _chat(gen: OpenAICompatGenerator, **kwargs: Any) -> None:
    """Call ``chat``.

    Args:
        gen (OpenAICompatGenerator): The generator.
        **kwargs (Any): Per-call parameters.
    """
    assert await gen.chat(MESSAGES, **kwargs) == "ok"


async def _generate(gen: OpenAICompatGenerator, **kwargs: Any) -> None:
    """Call ``generate``.

    Args:
        gen (OpenAICompatGenerator): The generator.
        **kwargs (Any): Per-call parameters.
    """
    assert await gen.generate("oi", **kwargs) == "ok"


async def _chat_with_tools(gen: OpenAICompatGenerator, **kwargs: Any) -> None:
    """Call ``chat_with_tools``.

    Args:
        gen (OpenAICompatGenerator): The generator.
        **kwargs (Any): Per-call parameters.
    """
    message = await gen.chat_with_tools(MESSAGES, TOOLS, **kwargs)
    assert message["content"] == "ok"


async def _stream_chat(gen: OpenAICompatGenerator, **kwargs: Any) -> None:
    """Drain ``stream_chat``.

    Args:
        gen (OpenAICompatGenerator): The generator.
        **kwargs (Any): Per-call parameters.
    """
    pieces = [piece async for piece in gen.stream_chat(MESSAGES, **kwargs)]
    assert pieces == ["ok"]


async def _stream_chat_with_tools(gen: OpenAICompatGenerator, **kwargs: Any) -> None:
    """Drain ``stream_chat_with_tools``.

    Args:
        gen (OpenAICompatGenerator): The generator.
        **kwargs (Any): Per-call parameters.
    """
    stream = gen.stream_chat_with_tools(MESSAGES, TOOLS, **kwargs)
    assert [event async for event in stream] == [StreamTextDelta("ok")]


Call = Callable[..., Awaitable[None]]

TEXT_CALLS: list[Call] = [
    _chat,
    _generate,
    _chat_with_tools,
    _stream_chat,
    _stream_chat_with_tools,
]


class TestRepeatsOnce:
    """Every way of calling the model survives the refusal."""

    @pytest.mark.parametrize("call", TEXT_CALLS)
    async def test_text_calls_repeat_without_the_field(self, call: Call) -> None:
        """The second request is the first one minus ``temperature``."""
        provider = Provider()
        await call(generator(provider), temperature=0.2, top_p=0.9)
        assert provider.temperatures == [0.2, None]
        first, second = provider.bodies
        assert second == {k: v for k, v in first.items() if k != "temperature"}

    async def test_chat_structured_keeps_the_response_format(self) -> None:
        """The schema still goes out on the repeated call."""
        provider = Provider(reply={"role": "assistant", "content": '{"ok": true}'})
        answer = await generator(provider).chat_structured(
            MESSAGES, Answer, temperature=0.2
        )
        assert answer == Answer(ok=True)
        assert provider.temperatures == [0.2, None]
        assert provider.bodies[1]["response_format"]["type"] == "json_schema"

    async def test_complete_structured_repeats(self) -> None:
        """The outcome-reporting variant repeats too."""
        provider = Provider(reply={"role": "assistant", "content": '{"ok": true}'})
        done = await generator(provider).complete_structured(
            MESSAGES, Answer, effort="low", temperature=0.2
        )
        assert done.output == Answer(ok=True)
        assert provider.temperatures == [0.2, None]
        assert provider.bodies[1]["reasoning_effort"] == "low"

    async def test_streamed_tool_calls_survive(self) -> None:
        """The tool calls of the repeated stream are the ones yielded."""
        call = {
            "index": 0,
            "id": "c1",
            "type": "function",
            "function": {"name": "ping", "arguments": "{}"},
        }
        provider = Provider(reply={"tool_calls": [call]})
        stream = generator(provider).stream_chat_with_tools(
            MESSAGES, TOOLS, temperature=0.2
        )
        events = [event async for event in stream]
        assert [type(event) for event in events] == [StreamToolCalls]
        assert provider.temperatures == [0.2, None]

    async def test_config_and_greedy_count_as_temperature(self) -> None:
        """``GenerationConfig`` and ``do_sample=False`` reach the same field."""
        for kwargs in (
            {"config": GenerationConfig(temperature=0.2)},
            {"do_sample": False},
        ):
            provider = Provider()
            await _chat(generator(provider), **kwargs)
            assert len(provider.bodies) == 2
            assert provider.temperatures[1] is None

    async def test_extra_body_temperature_is_dropped_too(self) -> None:
        """The field is dropped wherever the instance took it from."""
        provider = Provider()
        await _chat(generator(provider, extra_body={"temperature": 0.7}))
        assert provider.temperatures == [0.7, None]

    @pytest.mark.parametrize("call", TEXT_CALLS)
    async def test_second_failure_propagates(self, call: Call) -> None:
        """A provider that refuses again gets no third request."""
        provider = Provider(always=True)
        with pytest.raises(HostedAPIError) as caught:
            await call(generator(provider), temperature=0.2)
        assert caught.value.status_code == 400
        assert provider.temperatures == [0.2, None]


class TestRemembers:
    """The refusal is paid once per instance."""

    @pytest.mark.parametrize("call", TEXT_CALLS)
    async def test_next_calls_skip_the_field(self, call: Call) -> None:
        """After one refusal, no later request carries ``temperature``."""
        provider = Provider()
        gen = generator(provider)
        await _chat(gen, temperature=0.2)
        await call(gen, temperature=0.9)
        await call(gen, temperature=0.0)
        assert provider.temperatures == [0.2, None, None, None]

    async def test_another_instance_starts_over(self) -> None:
        """The memory belongs to the instance, not to the class."""
        provider = Provider()
        await _chat(generator(provider), temperature=0.2)
        await _chat(generator(provider), temperature=0.2)
        assert provider.temperatures == [0.2, None, 0.2, None]

    async def test_warns_once_with_model_and_value(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """The loss of the asked value is logged once, not per call."""
        gen = generator(Provider())
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            await _chat(gen, temperature=0.2)
            await _chat(gen, temperature=0.9)
        messages = [r.getMessage() for r in caplog.records if r.name == LOGGER]
        assert len(messages) == 1
        assert "picky-model" in messages[0]
        assert "0.2" in messages[0]

    async def test_opting_out_later_sends_it_again(self) -> None:
        """The public attribute wins over the remembered refusal."""
        provider = Provider()
        gen = generator(provider)
        await _chat(gen, temperature=0.2)
        gen.drop_refused_temperature = False
        with pytest.raises(HostedAPIError):
            await _chat(gen, temperature=0.2)
        assert provider.temperatures == [0.2, None, 0.2]


class TestDoesNotRepeat:
    """Everything that is not that exact refusal keeps its error."""

    @pytest.mark.parametrize("call", TEXT_CALLS)
    @pytest.mark.parametrize(
        "error",
        [
            {**REFUSAL, "param": "top_p"},
            {**REFUSAL, "code": "invalid_value"},
            {**REFUSAL, "code": None},
            {"message": REFUSAL["message"], "type": "invalid_request_error"},
        ],
    )
    async def test_another_400(self, call: Call, error: dict[str, Any]) -> None:
        """Only ``param`` and ``code`` decide; the message text does not."""
        provider = Provider(error=error)
        with pytest.raises(HostedAPIError):
            await call(generator(provider), temperature=0.2)
        assert len(provider.bodies) == 1

    async def test_another_status(self) -> None:
        """The same body under a ``422`` is not the documented refusal."""
        provider = Provider(status=422)
        with pytest.raises(HostedAPIError):
            await _chat(generator(provider), temperature=0.2)
        assert len(provider.bodies) == 1

    @pytest.mark.parametrize("call", TEXT_CALLS)
    async def test_request_without_temperature(self, call: Call) -> None:
        """Nothing to drop means nothing to repeat."""
        provider = Provider(always=True)
        with pytest.raises(HostedAPIError):
            await call(generator(provider))
        assert len(provider.bodies) == 1

    @pytest.mark.parametrize("call", TEXT_CALLS)
    async def test_opt_out(self, call: Call, caplog: pytest.LogCaptureFixture) -> None:
        """``drop_refused_temperature=False`` keeps the 400, every time."""
        provider = Provider()
        gen = generator(provider, drop_refused_temperature=False)
        for _ in range(2):
            with pytest.raises(HostedAPIError):
                await call(gen, temperature=0.2)
        assert provider.temperatures == [0.2, 0.2]
        assert not [r for r in caplog.records if r.name == LOGGER]
