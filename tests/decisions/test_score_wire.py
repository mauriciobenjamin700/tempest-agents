"""Score answers in the shape the Decision 2.0 models send on the wire."""

from __future__ import annotations

import pytest
from pydantic import JsonValue

from tempest_agents.decisions import (
    DecisionBackendError,
    DecisionPolicy,
    DecisionRequest,
    DecisionResponse,
    ScoreAnswer,
    ScoreQuestion,
)

LEVELS: list[str] = ["Routine", "Soon", "Today"]
KAI_URGENCY: dict[str, JsonValue] = {
    "type": "score",
    "score": 1.4751535558315803,
    "probabilities": {
        "0": 0.16424670481194611,
        "1": 0.1963530345445276,
        "2": 0.6394002606435263,
    },
    "confidence": 0.1787093753523804,
    "legend": {"0": "Routine", "1": "Soon", "2": "Today"},
}


def _request() -> DecisionRequest:
    return DecisionRequest(
        state="s",
        questions={
            "urgency": ScoreQuestion(instructions="How urgent?", criteria=LEVELS)
        },
    )


def _parse(answer: JsonValue) -> DecisionResponse:
    return DecisionResponse.from_wire({"answers": {"urgency": answer}}, _request())


def test_kai_score_payload_parses() -> None:
    answer = _parse(KAI_URGENCY).answers["urgency"]
    assert isinstance(answer, ScoreAnswer)
    assert answer.score == 2
    assert answer.expected == pytest.approx(1.4751535558315803)
    assert answer.probabilities == pytest.approx([0.16424670, 0.19635303, 0.63940026])
    assert answer.legend == LEVELS
    assert answer.confidence == pytest.approx(0.1787093753523804)


def test_int_score_and_lists_still_parse_without_expected() -> None:
    answer = _parse({"score": 1, "probabilities": [0.2, 0.5, 0.3]}).answers["urgency"]
    assert isinstance(answer, ScoreAnswer)
    assert answer.score == 1
    assert answer.expected is None


@pytest.mark.parametrize(
    "keys",
    [
        ["0", "1"],
        ["0", "1", "3"],
        ["1", "2", "3"],
        ["0", "1", "2", "3"],
        ["a", "1", "2"],
    ],
)
@pytest.mark.parametrize("field", ["probabilities", "legend"])
def test_level_keys_must_be_the_contiguous_indices(keys: list[str], field: str) -> None:
    answer = dict(KAI_URGENCY)
    values = [0.2, 0.3, 0.5, 0.0][: len(keys)] if field == "probabilities" else keys
    answer[field] = dict(zip(keys, values, strict=True))
    with pytest.raises(DecisionBackendError, match="urgency"):
        _parse(answer)


@pytest.mark.parametrize("score", [-0.1, 2.0001, float("nan"), float("inf")])
def test_float_score_outside_the_scale_is_refused(score: float) -> None:
    with pytest.raises(DecisionBackendError, match="urgency"):
        _parse({**KAI_URGENCY, "score": score})


def test_expected_value_tie_goes_to_review() -> None:
    answer = {
        **KAI_URGENCY,
        "score": 1.0,
        "probabilities": {"0": 0.4, "1": 0.2, "2": 0.4},
    }
    response = _parse(answer)
    verdict = DecisionPolicy().apply(response, _request())["urgency"]
    assert verdict.review is True
    assert verdict.outcomes == []


def test_expected_value_parse_gives_the_argmax_level_to_the_policy() -> None:
    verdict = DecisionPolicy().apply(_parse(KAI_URGENCY), _request())["urgency"]
    assert verdict.outcomes == ["Today"]


def test_expected_out_of_range_refused_on_the_model() -> None:
    with pytest.raises(DecisionBackendError):
        ScoreAnswer(score=0, probabilities=[0.6, 0.4], expected=1.5)


def test_integral_float_score_is_an_expected_level() -> None:
    answer = _parse({"score": 2.0, "probabilities": [0.5, 0.2, 0.3]}).answers["urgency"]
    assert isinstance(answer, ScoreAnswer)
    assert answer.expected == 2.0
    assert answer.score == 0
