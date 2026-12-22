"""The AIChatPipeline tool loop enforces the tool schema and a per-turn call cap.

Two findings of the run-2 security audit of ``tempest-fastapi-sdk`` 1.6.1:

* the handler of a :class:`Tool` received whatever object the model wrote,
  never checked against ``parameters`` -- a negative amount, an out-of-enum
  value, an extra key, wrong types or a missing required key all reached
  it, and a handler that raised escaped :meth:`AIChatPipeline.respond`;
* ``max_tool_iterations`` bounded rounds, not calls: one reply listing 50
  calls ran the handler 50 times per round, 250 times in one turn.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tempest_agents.genai import AIChatPipeline, Tool
from tempest_agents.genai._tool_arguments import check_tool_arguments
from tests._fakes.genai import FakeToolStreamingBackend

TRANSFER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "amount": {"type": "integer", "minimum": 1, "maximum": 100},
        "pocket": {"type": "string", "enum": ["savings", "checking"]},
    },
    "required": ["amount", "pocket"],
    "additionalProperties": False,
}

INVALID_ARGUMENTS: list[object] = [
    {"amount": -5, "pocket": "savings"},
    {"amount": 5, "pocket": "nope"},
    {"amount": 5, "pocket": "savings", "extra": 1},
    json.dumps({"amount": "x", "pocket": 1}),
    {},
    {"amount": True, "pocket": "savings"},
    {"amount": 5.5, "pocket": "savings"},
]


class ScriptedToolBackend:
    """A ``ToolCallingBackend`` that answers from a fixed list of replies.

    Attributes:
        replies (list[dict[str, Any]]): The replies still to hand out.
        rounds (int): How many ``chat_with_tools`` calls were made.
        seen (list[list[dict[str, Any]]]): The messages of each call.
    """

    def __init__(self, replies: list[dict[str, Any]], *, repeat: bool = False) -> None:
        """Store the script.

        Args:
            replies (list[dict[str, Any]]): One reply per round.
            repeat (bool): Keep handing out the last reply once the script
                runs out, instead of a plain ``"done"``.
        """
        self.replies = list(replies)
        self.repeat = repeat
        self.rounds = 0
        self.seen: list[list[dict[str, Any]]] = []

    async def chat(self, messages: list[dict[str, Any]]) -> str:
        """Answer a plain chat.

        Args:
            messages (list[dict[str, Any]]): The conversation.

        Returns:
            str: A fixed reply.
        """
        return "plain"

    async def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return the next scripted reply.

        Args:
            messages (list[dict[str, Any]]): The conversation.
            tools (list[dict[str, Any]]): The tool specs (ignored).

        Returns:
            dict[str, Any]: The reply.
        """
        self.rounds += 1
        self.seen.append([dict(message) for message in messages])
        if len(self.replies) > 1 or (self.replies and not self.repeat):
            return self.replies.pop(0)
        if self.replies:
            return self.replies[0]
        return {"role": "assistant", "content": "done"}


class Recorder:
    """A tool handler that records every call.

    Attributes:
        calls (list[dict[str, Any]]): The arguments of each call.
    """

    def __init__(self, *, fail: bool = False) -> None:
        """Start empty.

        Args:
            fail (bool): Raise instead of answering.
        """
        self.calls: list[dict[str, Any]] = []
        self.fail = fail

    async def handle(self, arguments: dict[str, Any]) -> str:
        """Record the call and answer.

        Args:
            arguments (dict[str, Any]): What the pipeline passed.

        Returns:
            str: The observation.

        Raises:
            KeyError: When built with ``fail=True``.
        """
        self.calls.append(arguments)
        if self.fail:
            raise KeyError("city")
        return "ok"


def call(name: str, arguments: object) -> dict[str, Any]:
    """Build one native tool call.

    Args:
        name (str): The tool name.
        arguments (object): The arguments, a dict or JSON text.

    Returns:
        dict[str, Any]: The ``tool_calls`` entry.
    """
    return {"function": {"name": name, "arguments": arguments}}


def round_of(*calls: dict[str, Any]) -> dict[str, Any]:
    """Build one assistant reply asking for ``calls``.

    Args:
        *calls (dict[str, Any]): The tool calls.

    Returns:
        dict[str, Any]: The reply.
    """
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def transfer(recorder: Recorder, *, validate: bool = True) -> Tool:
    """Build the ``transfer`` tool bound to ``recorder``.

    Args:
        recorder (Recorder): Receives every call.
        validate (bool): The tool's ``validate_arguments``.

    Returns:
        Tool: The tool.
    """
    return Tool(
        name="transfer",
        description="Move money between pockets.",
        parameters=TRANSFER_SCHEMA,
        handler=recorder.handle,
        validate_arguments=validate,
    )


def ping(recorder: Recorder) -> Tool:
    """Build a ``ping`` tool with no arguments.

    Args:
        recorder (Recorder): Receives every call.

    Returns:
        Tool: The tool.
    """
    return Tool(
        name="ping",
        description="Ping.",
        parameters={"type": "object", "properties": {}},
        handler=recorder.handle,
    )


class TestArgumentValidation:
    """The handler only sees arguments that satisfy ``parameters``."""

    @pytest.mark.parametrize("arguments", INVALID_ARGUMENTS)
    async def test_invalid_arguments_never_reach_the_handler(
        self, arguments: object
    ) -> None:
        """Each audited payload becomes an error result for the model."""
        recorder = Recorder()
        backend = ScriptedToolBackend([round_of(call("transfer", arguments))])
        pipeline = AIChatPipeline(backend, tools=[transfer(recorder)])

        result = await pipeline.respond(user_id=None, chat_id="c", content="x")

        assert recorder.calls == []
        assert result.reply == "done"
        tool_message = backend.seen[1][-1]
        assert tool_message["role"] == "tool"
        assert tool_message["content"].startswith(
            "Error: invalid arguments for tool 'transfer'"
        )

    async def test_valid_arguments_reach_the_handler(self) -> None:
        """A call inside the schema runs unchanged."""
        recorder = Recorder()
        good = {"amount": 5, "pocket": "savings"}
        backend = ScriptedToolBackend([round_of(call("transfer", good))])
        pipeline = AIChatPipeline(backend, tools=[transfer(recorder)])

        await pipeline.respond(user_id=None, chat_id="c", content="x")

        assert recorder.calls == [good]
        assert backend.seen[1][-1] == {"role": "tool", "content": "ok"}

    async def test_opt_out_passes_raw_arguments(self) -> None:
        """``validate_arguments=False`` restores the unchecked behavior."""
        recorder = Recorder()
        raw = {"amount": -5, "pocket": "nope", "extra": 1}
        backend = ScriptedToolBackend([round_of(call("transfer", raw))])
        pipeline = AIChatPipeline(backend, tools=[transfer(recorder, validate=False)])

        await pipeline.respond(user_id=None, chat_id="c", content="x")

        assert recorder.calls == [raw]

    async def test_handler_exception_becomes_an_error_result(self) -> None:
        """A handler that raises does not escape ``respond``."""
        recorder = Recorder(fail=True)
        backend = ScriptedToolBackend([round_of(call("ping", {}))])
        pipeline = AIChatPipeline(backend, tools=[ping(recorder)])

        result = await pipeline.respond(user_id=None, chat_id="c", content="x")

        assert result.reply == "done"
        assert backend.seen[1][-1] == {
            "role": "tool",
            "content": "Error: tool 'ping' failed: KeyError.",
        }


class TestToolCallBudget:
    """``max_tool_calls`` bounds handler runs per turn, across rounds."""

    async def test_respond_runs_at_most_max_tool_calls(self) -> None:
        """50 calls per round for 5 rounds run the handler 10 times."""
        recorder = Recorder()
        burst = round_of(*[call("ping", {}) for _ in range(50)])
        backend = ScriptedToolBackend([burst], repeat=True)
        pipeline = AIChatPipeline(backend, tools=[ping(recorder)])

        await pipeline.respond(user_id=None, chat_id="c", content="x")

        assert backend.rounds == 5
        assert len(recorder.calls) == 10
        refused = backend.seen[1][-1]
        assert refused["role"] == "tool"
        assert refused["content"].startswith("Error: tool-call limit")

    async def test_budget_spans_rounds(self) -> None:
        """Calls spread over rounds share one budget."""
        recorder = Recorder()
        pair = round_of(call("ping", {}), call("ping", {}))
        backend = ScriptedToolBackend([pair, pair, pair])
        pipeline = AIChatPipeline(backend, tools=[ping(recorder)], max_tool_calls=3)

        await pipeline.respond(user_id=None, chat_id="c", content="x")

        assert len(recorder.calls) == 3

    async def test_none_lifts_the_cap(self) -> None:
        """``max_tool_calls=None`` restores the round-only bound."""
        recorder = Recorder()
        burst = round_of(*[call("ping", {}) for _ in range(50)])
        backend = ScriptedToolBackend([burst], repeat=True)
        pipeline = AIChatPipeline(backend, tools=[ping(recorder)], max_tool_calls=None)

        await pipeline.respond(user_id=None, chat_id="c", content="x")

        assert len(recorder.calls) == 250

    async def test_text_tool_call_list_is_capped(self) -> None:
        """A JSON list of calls written in the reply text is capped too."""
        recorder = Recorder()
        text = json.dumps([{"name": "ping", "arguments": {}} for _ in range(50)])
        backend = ScriptedToolBackend(
            [{"role": "assistant", "content": text}], repeat=True
        )
        pipeline = AIChatPipeline(backend, tools=[ping(recorder)])

        await pipeline.respond(user_id=None, chat_id="c", content="x")

        assert len(recorder.calls) == 10

    async def test_stream_runs_at_most_max_tool_calls(self) -> None:
        """The single-pass streaming path shares the same cap."""
        recorder = Recorder()
        backend = FakeToolStreamingBackend(default="fim")
        for _ in range(5):
            backend.queue_tool_calls(*[call("ping", {}) for _ in range(50)])
        pipeline = AIChatPipeline(backend, tools=[ping(recorder)], max_tool_calls=4)

        pieces = [
            piece
            async for piece in pipeline.stream(user_id=None, chat_id="c", content="x")
        ]

        assert len(recorder.calls) == 4
        assert "".join(pieces) == "fim"

    @pytest.mark.parametrize("value", [0, -1])
    def test_rejects_a_non_positive_cap(self, value: int) -> None:
        """A cap below one is a configuration error."""
        with pytest.raises(ValueError, match="max_tool_calls"):
            AIChatPipeline(ScriptedToolBackend([]), max_tool_calls=value)


class TestCheckToolArguments:
    """The keyword subset the validator enforces, one case each."""

    @pytest.mark.parametrize(
        ("schema", "good", "bad"),
        [
            ({"type": "integer"}, 3.0, 3.5),
            ({"type": ["string", "null"]}, None, 1),
            ({"const": True}, True, 1),
            ({"exclusiveMinimum": 0}, 1, 0),
            ({"exclusiveMaximum": 10}, 9.5, 10),
            ({"minLength": 2, "maxLength": 3}, "ab", "abcd"),
            ({"pattern": "^[a-z]+$"}, "abc", "ab1"),
            ({"items": {"type": "integer"}, "maxItems": 2}, [1, 2], [1, "2"]),
            ({"minItems": 1}, [0], []),
            (
                {"properties": {"a": {"properties": {"b": {"enum": [1]}}}}},
                {"a": {"b": 1}},
                {"a": {"b": 2}},
            ),
            ({"additionalProperties": {"type": "string"}}, {"k": "v"}, {"k": 1}),
            ({"allOf": [{"minimum": 0}, {"maximum": 5}]}, 3, 6),
            ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, 1, 1.5),
            ({"oneOf": [{"minimum": 0}, {"maximum": 5}]}, 9, 3),
        ],
    )
    def test_keyword(self, schema: dict[str, Any], good: object, bad: object) -> None:
        """``good`` passes and ``bad`` is reported, without echoing it."""
        assert check_tool_arguments(good, schema) is None
        problem = check_tool_arguments(bad, schema)
        assert problem is not None
        assert problem.startswith("arguments")

    def test_invalid_pattern_rejects(self) -> None:
        """A ``pattern`` that does not compile fails closed."""
        assert check_tool_arguments("x", {"pattern": "("}) is not None

    def test_unsupported_keywords_are_ignored(self) -> None:
        """``$ref`` and ``format`` impose nothing (documented limit)."""
        schema = {"$ref": "#/defs/x", "format": "email"}
        assert check_tool_arguments("not-an-email", schema) is None
