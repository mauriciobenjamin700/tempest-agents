"""Wire contract of :mod:`tempest_agents.decisions.schemas`."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import pytest

from tempest_agents.decisions import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionBackendError,
    DecisionRequest,
    DecisionResponse,
    DecisionUsage,
    NoulAnswer,
    NoulCriteria,
    NoulQuestion,
    NumberAnswer,
    NumberQuestion,
    ScoreAnswer,
    ScoreQuestion,
)
from tempest_agents.errors import InvalidInputError

PNG: bytes = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)

CARD_REQUEST: str = """
{"state": "I was charged twice for my subscription.",
 "questions": {
   "route":   {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "...", "technical": "...", "general": "..."}},
   "urgent":  {"type": "noul", "instructions": "Is it urgent?"},
   "severity":{"type": "score", "instructions": "How severe?",
                "criteria": ["low", "medium", "high"]}}}
"""

CARD_RESPONSE: str = """
{"answers": {
   "route":   {"choice": "billing", "confidence": 0.96,
               "probabilities": {"billing": 0.96, "technical": 0.01, "general": 0.03}},
   "urgent":  {"noul": 0.12},
   "severity":{"score": 1, "confidence": 0.7, "probabilities": [0.2, 0.7, 0.1],
               "legend": ["low", "medium", "high"]}},
 "usage": {"input_tokens": 14, "output_tokens": 0}}
"""


def card_request() -> DecisionRequest:
    """Build the request the model cards publish."""
    return DecisionRequest(
        state="I was charged twice for my subscription.",
        questions={
            "route": ChoiceQuestion(
                instructions="Which team should handle this?",
                criteria={"billing": "...", "technical": "...", "general": "..."},
            ),
            "urgent": NoulQuestion(instructions="Is it urgent?"),
            "severity": ScoreQuestion(
                instructions="How severe?", criteria=["low", "medium", "high"]
            ),
        },
    )


def test_request_matches_card_wire() -> None:
    expected = json.dumps(json.loads(CARD_REQUEST))
    request = card_request()
    assert json.dumps(request.to_wire()) == expected
    dumped = request.model_dump(mode="json", exclude_none=True)
    assert json.dumps(dumped) == expected
    assert DecisionRequest.model_validate(json.loads(CARD_REQUEST)) == request


def test_optional_question_fields_reach_the_wire() -> None:
    request = DecisionRequest(
        state={"sku": "a", "promo": None, "note": " keep "},
        questions={
            "tags": ChoiceQuestion(instructions="t", criteria=["a"], multiple=True),
            "spam": NoulQuestion(
                instructions="s", criteria=NoulCriteria(true="yes", false="no")
            ),
            "demand": NumberQuestion(instructions="d", unit="units"),
        },
    )
    assert request.to_wire() == {
        "state": {"sku": "a", "promo": None, "note": " keep "},
        "questions": {
            "tags": {
                "type": "choice",
                "instructions": "t",
                "criteria": ["a"],
                "multiple": True,
            },
            "spam": {
                "type": "noul",
                "instructions": "s",
                "criteria": {"true": "yes", "false": "no"},
            },
            "demand": {"type": "number", "instructions": "d", "unit": "units"},
        },
    }


def test_text_state_is_not_stripped() -> None:
    request = DecisionRequest(state="  indented\n", questions={})
    assert request.to_wire()["state"] == "  indented\n"


def test_response_from_wire_types_each_answer() -> None:
    payload = json.loads(CARD_RESPONSE)
    response = DecisionResponse.from_wire(payload, card_request())
    assert isinstance(response.answers["route"], ChoiceAnswer)
    assert isinstance(response.answers["urgent"], NoulAnswer)
    assert isinstance(response.answers["severity"], ScoreAnswer)
    assert response.usage == DecisionUsage(input_tokens=14, output_tokens=0)
    assert response.model is None
    assert response.model_dump(mode="json", exclude_none=True) == payload
    assert DecisionResponse.model_validate(response.model_dump()) == response


def test_from_wire_types_number_and_multiple_choice() -> None:
    request = DecisionRequest(
        state="x",
        questions={
            "tags": ChoiceQuestion(
                instructions="t", criteria=["a", "b"], multiple=True
            ),
            "demand": NumberQuestion(instructions="d"),
        },
    )
    response = DecisionResponse.from_wire(
        {
            "answers": {
                "tags": {"choices": ["a", "b"], "probabilities": {"a": 0.9, "b": 0.8}},
                "demand": {"number": 12.5, "interval": [10, 15]},
            },
            "model": "m",
        },
        request,
    )
    tags = response.answers["tags"]
    assert isinstance(tags, ChoiceAnswer)
    assert tags.choice is None
    assert tags.choices == ["a", "b"]
    demand = response.answers["demand"]
    assert isinstance(demand, NumberAnswer)
    assert demand.interval == (10.0, 15.0)
    assert response.model == "m"


def test_media_serializes_as_data_url(tmp_path: Path) -> None:
    url = f"data:image/png;base64,{base64.b64encode(PNG).decode()}"
    part = {"type": "image", "url": url}
    path = tmp_path / "a.png"
    path.write_bytes(PNG)
    request = DecisionRequest(
        state="x", questions={}, media=[PNG, bytearray(PNG), path, str(path)]
    )
    assert request.to_wire()["media"] == [part] * 4
    assert request.model_dump(mode="json")["media"] == [part] * 4


def test_media_encodes_pillow_and_numpy_as_png() -> None:
    numpy = pytest.importorskip("numpy")
    image_module = pytest.importorskip("PIL.Image")
    request = DecisionRequest(
        state="x",
        questions={},
        media=[
            image_module.new("RGB", (2, 2)),
            numpy.zeros((2, 2, 3), dtype=numpy.uint8),
        ],
    )
    for part in request.to_wire()["media"]:
        prefix, data = part["url"].split(",")
        assert prefix == "data:image/png;base64"
        assert image_module.open(io.BytesIO(base64.b64decode(data))).size == (2, 2)


@pytest.mark.parametrize("source", [b"not an image", 42, "/does/not/exist.png"])
def test_media_that_is_not_an_image_is_invalid_input(source: object) -> None:
    with pytest.raises(InvalidInputError):
        DecisionRequest(state="x", questions={}, media=[source]).to_wire()


def test_media_absent_when_empty() -> None:
    request = card_request()
    assert "media" not in request.to_wire()
    assert "media" not in request.model_dump(mode="json")


@pytest.mark.parametrize("levels", [1, 11])
def test_score_needs_two_to_ten_levels(levels: int) -> None:
    with pytest.raises(InvalidInputError):
        ScoreQuestion(instructions="s", criteria=["x"] * levels)


@pytest.mark.parametrize("levels", [2, 10])
def test_score_accepts_the_bounds(levels: int) -> None:
    assert len(ScoreQuestion(instructions="s", criteria=["x"] * levels).criteria)


@pytest.mark.parametrize(
    "probabilities",
    [[math.nan, 1.0], [0.5, 0.2], [1.5, -0.5], [math.inf, 0.0], []],
)
def test_probabilities_must_be_finite_and_sum_to_one(
    probabilities: list[float],
) -> None:
    with pytest.raises(DecisionBackendError):
        ChoiceAnswer(
            choice="0",
            probabilities={str(i): p for i, p in enumerate(probabilities)},
        )
    with pytest.raises(DecisionBackendError):
        ScoreAnswer(score=0, probabilities=probabilities)


def test_probabilities_within_tolerance_pass() -> None:
    assert ChoiceAnswer(choice="a", probabilities={"a": 0.5, "b": 0.4995})
    with pytest.raises(DecisionBackendError):
        ChoiceAnswer(choice="a", probabilities={"a": 0.5, "b": 0.498})


@pytest.mark.parametrize(
    "build",
    [
        lambda: NoulAnswer(noul=math.nan),
        lambda: NoulAnswer(noul=1.2),
        lambda: NumberAnswer(number=math.inf),
        lambda: NumberAnswer(number=1.0, interval=(2.0, 1.0)),
        lambda: ScoreAnswer(score=2, probabilities=[0.5, 0.5]),
        lambda: ChoiceAnswer(choice="a", probabilities={"a": 1.0}, confidence=math.nan),
    ],
)
def test_invalid_backend_numbers_are_refused(build: object) -> None:
    assert callable(build)
    with pytest.raises(DecisionBackendError):
        build()


def test_from_wire_rejects_missing_question() -> None:
    payload = json.loads(CARD_RESPONSE)
    del payload["answers"]["urgent"]
    with pytest.raises(DecisionBackendError, match="urgent"):
        DecisionResponse.from_wire(payload, card_request())


@pytest.mark.parametrize(
    "answer",
    [
        "yes",
        {},
        {"noul": "high"},
    ],
)
def test_from_wire_rejects_a_malformed_answer(answer: object) -> None:
    payload = json.loads(CARD_RESPONSE)
    payload["answers"]["urgent"] = answer
    with pytest.raises(DecisionBackendError, match="urgent"):
        DecisionResponse.from_wire(payload, card_request())


def test_from_wire_rejects_a_single_choice_without_choice() -> None:
    payload = json.loads(CARD_RESPONSE)
    del payload["answers"]["route"]["choice"]
    with pytest.raises(DecisionBackendError, match="route"):
        DecisionResponse.from_wire(payload, card_request())


@pytest.mark.parametrize("payload", [{}, {"answers": []}])
def test_from_wire_rejects_a_body_without_answers(
    payload: dict[str, list[int]],
) -> None:
    with pytest.raises(DecisionBackendError, match="answers"):
        DecisionResponse.from_wire(dict(payload), card_request())


def test_from_wire_rejects_malformed_usage() -> None:
    payload = json.loads(CARD_RESPONSE)
    payload["usage"] = "14"
    with pytest.raises(DecisionBackendError, match="usage"):
        DecisionResponse.from_wire(payload, card_request())


@pytest.mark.parametrize(
    "route",
    [
        {"choice": "zzz", "probabilities": {"billing": 1.0}},
        {"choice": "billing", "probabilities": {"billing": 0.5, "q": 0.5}},
        {"choice": "billing", "probabilities": {"technical": 1.0}},
        {
            "choice": "billing",
            "choices": ["billing", "zzz"],
            "probabilities": {"billing": 1.0},
        },
    ],
)
def test_from_wire_rejects_a_choice_outside_the_options(
    route: dict[str, object],
) -> None:
    payload = json.loads(CARD_RESPONSE)
    payload["answers"]["route"] = route
    with pytest.raises(DecisionBackendError, match="route"):
        DecisionResponse.from_wire(payload, card_request())


@pytest.mark.parametrize(
    "answer",
    [
        {"choices": ["zzz"], "probabilities": {"a": 0.9}},
        {"choices": ["a"], "probabilities": {"a": 0.9, "zzz": 0.1}},
    ],
)
def test_from_wire_checks_multiple_choice_against_list_criteria(
    answer: dict[str, object],
) -> None:
    request = DecisionRequest(
        state="x",
        questions={
            "tags": ChoiceQuestion(instructions="t", criteria=["a", "b"], multiple=True)
        },
    )
    with pytest.raises(DecisionBackendError, match="tags"):
        DecisionResponse.from_wire({"answers": {"tags": answer}}, request)


@pytest.mark.parametrize(
    "severity",
    [
        {"score": 1, "probabilities": [0.5, 0.5]},
        {"score": 1, "probabilities": [0.2, 0.7, 0.1], "legend": ["x"]},
    ],
)
def test_from_wire_rejects_a_scale_of_another_size(
    severity: dict[str, object],
) -> None:
    payload = json.loads(CARD_RESPONSE)
    payload["answers"]["severity"] = severity
    with pytest.raises(DecisionBackendError, match="severity"):
        DecisionResponse.from_wire(payload, card_request())


@pytest.mark.parametrize(
    "shape,dtype",
    [
        (None, "float64"),
        ((4,), "uint8"),
        ((2, 2, 7), "uint8"),
        ((2, 2, 2), "uint8"),
        ((0, 0), "uint8"),
        ((2, 2, 3), "float64"),
    ],
)
def test_array_that_is_not_an_image_is_invalid_input(
    shape: tuple[int, ...] | None, dtype: str
) -> None:
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    source = numpy.float64(1.0) if shape is None else numpy.zeros(shape, dtype)
    request = DecisionRequest(state="x", questions={}, media=[source])
    with pytest.raises(InvalidInputError):
        request.to_wire()


@pytest.mark.parametrize("shape", [(2, 2), (2, 2, 1), (2, 2, 4)])
def test_image_shaped_arrays_are_encoded(shape: tuple[int, ...]) -> None:
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("PIL.Image")
    source = numpy.zeros(shape, numpy.uint8)
    request = DecisionRequest(state="x", questions={}, media=[source])
    assert request.to_wire()["media"][0]["url"].startswith("data:image/png")
