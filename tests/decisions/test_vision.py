"""Tests for the vision backends over ``ort_vision_sdk``."""

from __future__ import annotations

import io
import threading
from pathlib import Path

import numpy
import pytest
from ort_vision_sdk import Classifier, Detector
from PIL import Image
from pydantic import ValidationError
from tempest_common.errors import InvalidInputError

from tempest_agents.decisions import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionBackendError,
    DecisionModel,
    DecisionRequest,
    DecisionResponse,
    DetectionDecisionModel,
    DetectionQuestion,
    NoulAnswer,
    NoulQuestion,
    Question,
    VisionDecisionModel,
)

_SIZE: int = 64


class FakeBackend:
    """An ``InferenceBackend`` that returns one fixed output."""

    def __init__(
        self, output: numpy.ndarray, *, error: Exception | None = None
    ) -> None:
        self.output: numpy.ndarray = output
        self.error: Exception | None = error
        self.feeds: list[numpy.ndarray] = []
        self.threads: list[int] = []
        self.input_names: list[str] = ["images"]
        self.input_name: str = "images"
        self.input_shapes: list[tuple[int | str, ...]] = [(1, 3, _SIZE, _SIZE)]
        self.input_shape: tuple[int | str, ...] = self.input_shapes[0]
        self.input_dtypes: list[str] = ["tensor(float)"]
        self.input_dtype: str = "tensor(float)"
        self.output_names: list[str] = ["output"]
        self.output_shapes: list[tuple[int | str, ...]] = [output.shape]

    def run(
        self,
        feeds: dict[str, numpy.ndarray],
        *,
        output_names: list[str] | None = None,
    ) -> list[numpy.ndarray]:
        self.threads.append(threading.get_ident())
        self.feeds.append(feeds["images"])
        if self.error is not None:
            raise self.error
        return [self.output]

    async def async_run(
        self,
        feeds: dict[str, numpy.ndarray],
        *,
        output_names: list[str] | None = None,
    ) -> list[numpy.ndarray]:
        return self.run(feeds)

    async def ort_async_run(
        self,
        feeds: dict[str, numpy.ndarray],
        *,
        output_names: list[str] | None = None,
    ) -> list[numpy.ndarray]:
        return self.run(feeds)


def _png(width: int = _SIZE, height: int = _SIZE) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 10, 10)).save(buffer, format="PNG")
    return buffer.getvalue()


def _request(
    questions: dict[str, Question], media: list[object] | None = None
) -> DecisionRequest:
    return DecisionRequest(
        state="", questions=questions, media=[_png()] if media is None else media
    )


def _classifier(
    scores: list[float], labels: list[str] | None = None
) -> tuple[Classifier, FakeBackend]:
    backend = FakeBackend(numpy.asarray([scores], dtype=numpy.float32))
    classifier = Classifier(
        "unused.onnx",
        backend=backend,
        labels=labels or ["ok", "scratch", "dent"],
        apply_softmax=False,
    )
    return classifier, backend


def _vision(
    scores: list[float] | None = None,
) -> tuple[VisionDecisionModel, FakeBackend]:
    classifier, backend = _classifier(scores or [0.2, 0.7, 0.1])
    model = VisionDecisionModel(
        classifier, question="damage", instructions="Which damage?"
    )
    return model, backend


def _noul(response: DecisionResponse, name: str) -> float:
    answer = response.answers[name]
    assert isinstance(answer, NoulAnswer)
    return answer.noul


def _detector(
    boxes: list[tuple[float, float, float]], *, raise_on_empty: bool = False
) -> tuple[Detector, FakeBackend]:
    """A detector over ``person``/``helmet``; one box per ``(x, person, helmet)``."""
    anchors = numpy.zeros((1, 6, 8), dtype=numpy.float32)
    for index, (x, person, helmet) in enumerate(boxes):
        anchors[0, :, index] = [x, 8, 8, 8, person, helmet]
    backend = FakeBackend(anchors)
    detector = Detector(
        "unused.onnx",
        backend=backend,
        labels=["person", "helmet"],
        raise_on_empty=raise_on_empty,
    )
    return detector, backend


def _detection(
    boxes: list[tuple[float, float, float]],
    *,
    min_confidence: float = 0.25,
    raise_on_empty: bool = False,
) -> DetectionDecisionModel:
    detector, _ = _detector(boxes, raise_on_empty=raise_on_empty)
    return DetectionDecisionModel(
        detector,
        questions={
            name: DetectionQuestion(
                label=name,
                min_confidence=min_confidence,
                instructions=f"Is there a {name}?",
            )
            for name in ("person", "helmet")
        },
    )


async def test_classifier_probabilities_are_keyed_by_label() -> None:
    model, backend = _vision()
    decision_model: DecisionModel = model

    response = await decision_model.decide(_request(model.questions))

    answer = response.answers["damage"]
    assert isinstance(answer, ChoiceAnswer)
    assert answer.choice == "scratch"
    assert answer.probabilities == pytest.approx(
        {"ok": 0.2, "scratch": 0.7, "dent": 0.1}
    )
    assert answer.confidence == pytest.approx(0.7)
    assert backend.threads != [threading.get_ident()]


def test_vision_questions_use_the_classifier_labels() -> None:
    model, _ = _vision()

    assert model.questions == {
        "damage": ChoiceQuestion(
            instructions="Which damage?", criteria=["ok", "scratch", "dent"]
        )
    }


async def test_criteria_order_and_descriptions_are_free() -> None:
    model, _ = _vision()
    question = ChoiceQuestion(
        instructions="?",
        criteria={"dent": "a dent", "ok": "fine", "scratch": "a line"},
    )

    response = await model.decide(_request({"damage": question}))

    assert (
        response.answers["damage"]
        == (await model.decide(_request(model.questions))).answers["damage"]
    )


@pytest.mark.parametrize(
    "questions",
    [
        {"other": ChoiceQuestion(instructions="?", criteria=["ok", "scratch", "dent"])},
        {"damage": NoulQuestion(instructions="?")},
        {"damage": ChoiceQuestion(instructions="?", criteria=["ok", "scratch"])},
        {
            "damage": ChoiceQuestion(
                instructions="?", criteria=["ok", "scratch", "dent", "rust"]
            )
        },
        {
            "damage": ChoiceQuestion(
                instructions="?", criteria=["ok", "scratch", "dent"], multiple=True
            )
        },
    ],
    ids=["name", "type", "missing-label", "extra-label", "multiple"],
)
async def test_question_mismatch_invalid_input(
    questions: dict[str, Question],
) -> None:
    model, backend = _vision()

    with pytest.raises(InvalidInputError):
        await model.decide(_request(questions))

    assert backend.feeds == []


@pytest.mark.parametrize("count", [0, 2])
async def test_requires_exactly_one_image(count: int) -> None:
    model, _ = _vision()
    detection = _detection([])

    for backend_model in (model, detection):
        with pytest.raises(InvalidInputError, match="exactly one image"):
            await backend_model.decide(
                _request(backend_model.questions, [_png()] * count)
            )


async def test_every_image_source_reaches_the_model(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    path.write_bytes(_png())
    pil = Image.open(io.BytesIO(_png()))
    sources: list[object] = [
        path,
        str(path),
        _png(),
        bytearray(_png()),
        pil,
        numpy.asarray(pil),
    ]
    model, backend = _vision()

    for source in sources:
        await model.decide(_request(model.questions, [source]))

    assert len(backend.feeds) == len(sources)
    for feed in backend.feeds[1:]:
        numpy.testing.assert_array_equal(feed, backend.feeds[0])


async def test_exif_orientation_is_applied() -> None:
    stored = Image.new("RGB", (_SIZE, _SIZE), (0, 0, 0))
    stored.paste((255, 255, 255), (0, 0, _SIZE, _SIZE // 2))
    exif = Image.Exif()
    exif[0x0112] = 3
    buffer = io.BytesIO()
    stored.save(buffer, format="PNG", exif=exif)
    model, backend = _vision()

    await model.decide(_request(model.questions, [buffer.getvalue()]))

    feed = backend.feeds[0]
    assert feed[0, 0, 0, 0] < feed[0, 0, -1, 0]


@pytest.mark.parametrize(
    "source",
    [b"not an image", "/nonexistent/image.png", numpy.zeros((4,), dtype=numpy.uint8)],
    ids=["bytes", "path", "array"],
)
async def test_unreadable_image_is_invalid_input(source: object) -> None:
    model, _ = _vision()

    with pytest.raises(InvalidInputError):
        await model.decide(_request(model.questions, [source]))


async def test_inference_failure_is_a_backend_error() -> None:
    model, backend = _vision()
    backend.error = RuntimeError("boom")

    with pytest.raises(DecisionBackendError, match="boom"):
        await model.decide(_request(model.questions))


async def test_scores_that_are_not_probabilities_are_a_backend_error() -> None:
    model, _ = _vision([4.0, 2.0, 1.0])

    with pytest.raises(DecisionBackendError):
        await model.decide(_request(model.questions))


def test_duplicate_labels_are_refused() -> None:
    classifier, _ = _classifier([0.5, 0.5], labels=["ok", "ok"])

    with pytest.raises(InvalidInputError, match="repeat"):
        VisionDecisionModel(classifier, question="q", instructions="?")


async def test_detection_answers_the_max_confidence_per_label() -> None:
    model = _detection([(8, 0.6, 0.0), (40, 0.9, 0.0)])

    response = await model.decide(_request(model.questions))

    assert _noul(response, "person") == pytest.approx(0.9)
    assert _noul(response, "helmet") == 0.0


async def test_detection_below_min_confidence_is_zero() -> None:
    model = _detection([(8, 0.6, 0.4)], min_confidence=0.5)

    response = await model.decide(_request(model.questions))

    assert _noul(response, "person") == pytest.approx(0.6)
    assert response.answers["helmet"] == NoulAnswer(noul=0.0)


async def test_min_confidence_below_the_detector_threshold_is_honoured() -> None:
    model = _detection([(8, 0.1, 0.0)], min_confidence=0.05)

    response = await model.decide(_request(model.questions))

    assert _noul(response, "person") == pytest.approx(0.1)


async def test_detector_that_raises_on_empty_still_answers_zero() -> None:
    model = _detection([], raise_on_empty=True)

    response = await model.decide(_request(model.questions))

    assert response.answers["person"] == NoulAnswer(noul=0.0)


async def test_detection_answers_only_what_was_asked() -> None:
    model = _detection([(8, 0.6, 0.0)])

    response = await model.decide(_request({"helmet": NoulQuestion(instructions="?")}))

    assert list(response.answers) == ["helmet"]


@pytest.mark.parametrize(
    "questions",
    [
        {"gloves": NoulQuestion(instructions="?")},
        {"person": ChoiceQuestion(instructions="?", criteria=["a", "b"])},
    ],
    ids=["name", "type"],
)
async def test_detection_question_mismatch_invalid_input(
    questions: dict[str, Question],
) -> None:
    model = _detection([])

    with pytest.raises(InvalidInputError):
        await model.decide(_request(questions))


def test_detection_questions_expose_noul_questions() -> None:
    model = _detection([])

    assert model.questions["helmet"] == NoulQuestion(instructions="Is there a helmet?")


@pytest.mark.parametrize(
    "questions",
    [{}, {"q": DetectionQuestion(label="gloves", instructions="?")}],
    ids=["empty", "unknown-label"],
)
def test_detection_configuration_is_validated(
    questions: dict[str, DetectionQuestion],
) -> None:
    detector, _ = _detector([])

    with pytest.raises(InvalidInputError):
        DetectionDecisionModel(detector, questions=questions)


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan")])
def test_min_confidence_is_a_probability(value: float) -> None:
    with pytest.raises(ValidationError):
        DetectionQuestion(label="person", min_confidence=value, instructions="?")
