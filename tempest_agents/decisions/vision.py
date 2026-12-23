"""Decision models over ``ort_vision_sdk`` classifiers and detectors.

The team loads the model with ``ort_vision_sdk``; these backends turn its
output into answers. A classifier answers one ``choice`` question over its
own labels, a detector answers one ``noul`` question per configured label.
The image is the single item of :attr:`DecisionRequest.media`; ``state`` is
not read. The image is decoded upright (EXIF orientation applied) and
inference runs off the event loop. ``ort_vision_sdk`` is installed by the
``decision-vision`` extra.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import TYPE_CHECKING

from pydantic import Field
from tempest_common.errors import ErrorKindEnum, make_error
from tempest_common.schemas import BaseSchema

from tempest_agents.decisions.errors import DecisionBackendError
from tempest_agents.decisions.schemas import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
    Question,
    _check_array_shape,
)

if TYPE_CHECKING:
    from ort_vision_sdk import Classifier, Detector
    from PIL.Image import Image

    from tempest_agents.genai.image import ImageSource


class DetectionQuestion(BaseSchema):
    """A "is there a ``<label>``?" question for a detector.

    Attributes:
        label (str): A class name of the detector.
        min_confidence (float): Detections below this are ignored. It
            replaces the detector's ``conf_threshold`` for these calls.
        instructions (str): What is being asked.
    """

    label: str
    min_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    instructions: str


def _question_error(message: str) -> BaseException:
    """Build the error for a question this model cannot answer.

    Args:
        message (str): What is wrong.

    Returns:
        BaseException: ``INVALID_INPUT`` with code ``DECISION_QUESTION``.
    """
    return make_error(ErrorKindEnum.INVALID_INPUT, message, code="DECISION_QUESTION")


def _open_image(source: ImageSource) -> Image:
    """Decode an image source to an upright RGB image.

    Args:
        source (ImageSource): A path, encoded bytes, a ``PIL.Image`` or an
            ``ndarray``.

    Returns:
        Image: The decoded image.

    Raises:
        InvalidInputError: With code ``DECISION_MEDIA`` when it cannot be
            read as an image (or the class registered for
            ``INVALID_INPUT``).
    """
    from PIL import Image

    from tempest_agents.genai._images import load_upright_rgb

    source = _check_array_shape(source)
    try:
        return load_upright_rgb(source, Image)
    except ImportError:
        raise
    except Exception as exc:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"cannot read the image: {exc}",
            code="DECISION_MEDIA",
        ) from exc


async def _load_single_image(request: DecisionRequest) -> Image:
    """Decode the one image of a request in a worker thread.

    Args:
        request (DecisionRequest): The request.

    Returns:
        Image: The decoded image.

    Raises:
        InvalidInputError: With code ``DECISION_MEDIA`` when ``media`` does
            not hold exactly one readable image (or the class registered for
            ``INVALID_INPUT``).
    """
    if len(request.media) != 1:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"a vision model takes exactly one image in media, got "
            f"{len(request.media)}",
            code="DECISION_MEDIA",
        )
    return await asyncio.to_thread(_open_image, request.media[0])


class VisionDecisionModel:
    """A :class:`~tempest_agents.decisions.DecisionModel` over an image classifier.

    It answers one question, named at construction, with a single-label
    :class:`ChoiceAnswer` over the classifier's labels.
    """

    def __init__(
        self,
        classifier: Classifier,
        *,
        question: str,
        instructions: str,
    ) -> None:
        """Wrap a loaded classifier.

        Args:
            classifier (Classifier): An ``ort_vision_sdk`` classifier. Its
                output has to be a probability per class, summing to one.
            question (str): Name of the question it answers.
            instructions (str): Instructions of that question, used by
                :attr:`questions`.

        Raises:
            InvalidInputError: With code ``DECISION_LABELS`` when two classes
                share a label (or the class registered for
                ``INVALID_INPUT``).
        """
        labels = list(classifier.labels)
        if len(set(labels)) != len(labels):
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"the classifier labels repeat: {labels}",
                code="DECISION_LABELS",
            )
        self._classifier: Classifier = classifier
        self._labels: list[str] = labels
        self._question: str = question
        self._instructions: str = instructions

    @property
    def questions(self) -> dict[str, Question]:
        """The question this model answers, ready for a request.

        Returns:
            dict[str, Question]: A ``choice`` question over the labels.
        """
        return {
            self._question: ChoiceQuestion(
                instructions=self._instructions, criteria=list(self._labels)
            )
        }

    async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
        """Classify the image of the request.

        Args:
            request (DecisionRequest): One image in ``media`` and the model's
                question, asked as a single-label ``choice`` whose options
                are exactly the classifier's labels.

        Returns:
            DecisionResponse: The probability of every label.

        Raises:
            InvalidInputError: With code ``DECISION_QUESTION`` on any other
                question, or ``DECISION_MEDIA`` when ``media`` does not hold
                exactly one readable image (or the class registered for
                ``INVALID_INPUT``).
            DecisionBackendError: When inference fails or the output is not a
                probability distribution.
        """
        for name, question in request.questions.items():
            if name != self._question:
                raise _question_error(
                    f"this model only answers {self._question!r}, not {name!r}"
                )
            if not isinstance(question, ChoiceQuestion) or question.multiple:
                raise _question_error(f"{name!r} has to be a single-label choice")
            if set(question.criteria) != set(self._labels):
                raise _question_error(
                    f"the options of {name!r} have to be the classifier labels "
                    f"{self._labels}, got {list(question.criteria)}"
                )
        image = await _load_single_image(request)
        if not request.questions:
            return DecisionResponse(answers={})
        try:
            result = (await self._classifier.async_predict(image))[0].result
        except Exception as exc:
            raise DecisionBackendError(f"classification failed: {exc}") from exc
        answer = ChoiceAnswer(
            choice=result.class_name,
            probabilities={
                item.class_name: item.probability for item in result.probabilities
            },
            confidence=result.confidence,
        )
        return DecisionResponse(answers={self._question: answer})


class DetectionDecisionModel:
    """A :class:`~tempest_agents.decisions.DecisionModel` over an object detector.

    Each configured question asks whether a label is in the image. The answer
    is the highest detection confidence of that label, or ``0.0`` when no
    detection reaches ``min_confidence``.
    """

    def __init__(
        self,
        detector: Detector,
        *,
        questions: Mapping[str, DetectionQuestion],
    ) -> None:
        """Wrap a loaded detector.

        Args:
            detector (Detector): An ``ort_vision_sdk`` detector.
            questions (Mapping[str, DetectionQuestion]): Questions by name.

        Raises:
            InvalidInputError: With code ``DECISION_LABELS`` when there is no
                question or a label is not one of the detector's (or the
                class registered for ``INVALID_INPUT``).
        """
        labels = set(detector.labels)
        unknown = sorted({item.label for item in questions.values()} - labels)
        if not questions or unknown:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"the detector has no label {unknown}; it has {sorted(labels)}"
                if unknown
                else "a detection model needs at least one question",
                code="DECISION_LABELS",
            )
        self._detector: Detector = detector
        self._questions: dict[str, DetectionQuestion] = dict(questions)

    @property
    def questions(self) -> dict[str, Question]:
        """The questions this model answers, ready for a request.

        Returns:
            dict[str, Question]: One ``noul`` question per configured name.
        """
        return {
            name: NoulQuestion(instructions=item.instructions)
            for name, item in self._questions.items()
        }

    async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
        """Detect objects in the image of the request.

        Args:
            request (DecisionRequest): One image in ``media`` and ``noul``
                questions among the configured names.

        Returns:
            DecisionResponse: One probability per asked question.

        Raises:
            InvalidInputError: With code ``DECISION_QUESTION`` on a question
                that is not configured or not ``noul``, or ``DECISION_MEDIA``
                when ``media`` does not hold exactly one readable image (or
                the class registered for ``INVALID_INPUT``).
            DecisionBackendError: When inference fails or a confidence is not
                a probability.
        """
        asked: dict[str, DetectionQuestion] = {}
        for name, question in request.questions.items():
            if name not in self._questions:
                raise _question_error(
                    f"this model only answers {sorted(self._questions)}, not {name!r}"
                )
            if not isinstance(question, NoulQuestion):
                raise _question_error(f"{name!r} has to be a noul question")
            asked[name] = self._questions[name]
        image = await _load_single_image(request)
        if not asked:
            return DecisionResponse(answers={})
        try:
            results = await self._detector.async_predict(
                image,
                conf_threshold=min(item.min_confidence for item in asked.values()),
                classes=[
                    class_id
                    for class_id, label in self._detector.names.items()
                    if label in {item.label for item in asked.values()}
                ],
                raise_on_empty=False,
            )
        except Exception as exc:
            raise DecisionBackendError(f"detection failed: {exc}") from exc
        return DecisionResponse(
            answers={
                name: NoulAnswer(
                    noul=max(
                        (
                            found.confidence
                            for found in results[0]
                            if found.class_name == item.label
                            and found.confidence >= item.min_confidence
                        ),
                        default=0.0,
                    )
                )
                for name, item in asked.items()
            }
        )


__all__: list[str] = [
    "DetectionDecisionModel",
    "DetectionQuestion",
    "VisionDecisionModel",
]
