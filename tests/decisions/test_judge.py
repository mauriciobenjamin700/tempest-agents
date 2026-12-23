"""Tests for the system-one judge adapter."""

from __future__ import annotations

import threading

import pytest
from pydantic import JsonValue
from tempest_common.errors import InvalidInputError

from tempest_agents.decisions import (
    DecisionBackendError,
    DecisionModel,
    DecisionRequest,
    JudgeDecisionModel,
    NoulAnswer,
    NoulQuestion,
)

PNG: bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

PAYLOAD: dict[str, JsonValue] = {"answers": {"spam": {"noul": 0.9}}, "model": "fake"}


class SystemOneFake:
    """A judge shaped like the laya and transformers models."""

    def __init__(self, result: object = PAYLOAD) -> None:
        self.result: object = result
        self.calls: list[dict[str, object]] = []
        self.threads: list[int] = []

    def system_one(
        self,
        state: str | dict[str, JsonValue],
        questions: dict[str, JsonValue],
        **options: object,
    ) -> object:
        self.threads.append(threading.get_ident())
        self.calls.append({"state": state, "questions": questions, **options})
        return self.result


class JudgeFake:
    """A judge shaped like FRIDA-Decisions ``OnnxJudge``."""

    def __init__(self, result: object = PAYLOAD) -> None:
        self.result: object = result
        self.requests: list[dict[str, JsonValue]] = []

    def judge(self, request: dict[str, JsonValue]) -> object:
        self.requests.append(request)
        return self.result


class TextOnlyFake:
    """A judge whose ``system_one`` takes no media."""

    def system_one(
        self, state: str | dict[str, JsonValue], questions: dict[str, JsonValue]
    ) -> object:
        return PAYLOAD


class FailingFake:
    """A judge that raises."""

    def judge(self, request: dict[str, JsonValue]) -> object:
        raise RuntimeError("boom")


def _request(media: bytes | None = None) -> DecisionRequest:
    return DecisionRequest(
        state="win a prize",
        questions={"spam": NoulQuestion(instructions="Is this spam?")},
        media=[] if media is None else [media],
    )


async def test_both_judge_shapes_give_the_same_response() -> None:
    first: DecisionModel = JudgeDecisionModel(SystemOneFake())
    second: DecisionModel = JudgeDecisionModel(JudgeFake())
    response = await first.decide(_request())
    assert response == await second.decide(_request())
    assert response.answers["spam"] == NoulAnswer(noul=0.9)
    assert response.model == "fake"


async def test_system_one_gets_state_and_questions_without_media() -> None:
    judge = SystemOneFake()
    request = _request()
    await JudgeDecisionModel(judge).decide(request)
    wire = request.to_wire()
    assert judge.calls == [{"state": wire["state"], "questions": wire["questions"]}]


async def test_system_one_gets_media_when_the_request_has_it() -> None:
    judge = SystemOneFake()
    request = _request(PNG)
    await JudgeDecisionModel(judge).decide(request)
    assert judge.calls[0]["media"] == request.to_wire()["media"]


async def test_judge_gets_the_whole_wire_request() -> None:
    judge = JudgeFake()
    request = _request(PNG)
    await JudgeDecisionModel(judge).decide(request)
    assert judge.requests == [request.to_wire()]


async def test_the_judge_runs_off_the_event_loop_thread() -> None:
    judge = SystemOneFake()
    await JudgeDecisionModel(judge).decide(_request())
    assert judge.threads != [threading.get_ident()]


@pytest.mark.parametrize("noul", [float("nan"), 1.5])
async def test_invalid_probabilities_raise_backend_error(noul: float) -> None:
    judge = JudgeFake({"answers": {"spam": {"noul": noul}}})
    with pytest.raises(DecisionBackendError, match="spam"):
        await JudgeDecisionModel(judge).decide(_request())


@pytest.mark.parametrize("result", [None, "yes", [PAYLOAD]])
async def test_a_result_that_is_not_a_mapping_is_a_backend_error(
    result: object,
) -> None:
    with pytest.raises(DecisionBackendError, match="not a mapping"):
        await JudgeDecisionModel(JudgeFake(result)).decide(_request())


async def test_judge_exception_wrapped_in_backend_error() -> None:
    with pytest.raises(DecisionBackendError, match="boom") as caught:
        await JudgeDecisionModel(FailingFake()).decide(_request())
    assert isinstance(caught.value.__cause__, RuntimeError)


async def test_media_on_a_text_only_judge_is_a_backend_error() -> None:
    with pytest.raises(DecisionBackendError) as caught:
        await JudgeDecisionModel(TextOnlyFake()).decide(_request(PNG))
    assert isinstance(caught.value.__cause__, TypeError)


async def test_bad_media_stays_an_input_error() -> None:
    judge = JudgeFake()
    with pytest.raises(InvalidInputError):
        await JudgeDecisionModel(judge).decide(_request(b"not an image"))
    assert judge.requests == []
