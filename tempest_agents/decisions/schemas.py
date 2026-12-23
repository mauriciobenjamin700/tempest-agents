"""Typed requests and answers in the ``system-one`` wire format.

A decision model reads a ``state`` and a set of named questions, and answers
each one with numbers instead of prose. The JSON these schemas produce is the
convention shared by the decision model cards on Hugging Face, so an HTTP
server, an in-process judge and a local ONNX model all speak it.

Each answer type is picked by the type of the question that asked for it
(:meth:`DecisionResponse.from_wire`): answers carry no discriminator on the
wire.
"""

from __future__ import annotations

import base64
import io
import math
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast

from pydantic import (
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_serializer,
    field_validator,
    model_serializer,
    model_validator,
)
from tempest_common.errors import ErrorKindEnum, make_error
from tempest_common.media import sniff_mime
from tempest_common.schemas import BaseSchema

from tempest_agents.decisions.errors import DecisionBackendError

if TYPE_CHECKING:
    from tempest_agents.genai.image import ImageSource
else:
    ImageSource = object

_PROBABILITY_TOLERANCE: float = 1e-3
_MIN_SCORE_LEVELS: int = 2
_MAX_SCORE_LEVELS: int = 10


class ChoiceQuestion(BaseSchema):
    """Pick one option, or several, out of a closed set.

    Attributes:
        type (Literal["choice"]): Question kind.
        instructions (str): What to decide.
        criteria (dict[str, str] | list[str]): The options, either as
            label to description or as bare labels.
        multiple (bool): Whether more than one option can apply. Left out
            of the JSON when ``False``.
    """

    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, str] | list[str]
    multiple: bool = False

    @model_serializer(mode="wrap")
    def _omit_single(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        """Leave ``multiple`` out of the dump when it is ``False``.

        Args:
            handler (SerializerFunctionWrapHandler): The default serializer.

        Returns:
            dict[str, object]: The serialized question.
        """
        data: dict[str, object] = handler(self)
        if not self.multiple:
            data.pop("multiple", None)
        return data


class NoulCriteria(BaseSchema):
    """What counts as yes and as no for a :class:`NoulQuestion`.

    Attributes:
        true (str): When the answer is yes.
        false (str): When the answer is no.
    """

    true: str = Field(validation_alias="true", serialization_alias="true")
    false: str = Field(validation_alias="false", serialization_alias="false")


class NoulQuestion(BaseSchema):
    """A yes or no question answered with the probability of yes.

    Attributes:
        type (Literal["noul"]): Question kind.
        instructions (str): What to decide.
        criteria (NoulCriteria | None): Optional definition of each side.
    """

    type: Literal["noul"] = "noul"
    instructions: str
    criteria: NoulCriteria | None = None


class ScoreQuestion(BaseSchema):
    """Place the state on an ordered scale of two to ten levels.

    Attributes:
        type (Literal["score"]): Question kind.
        instructions (str): What to rate.
        criteria (list[str]): The levels, lowest first.
    """

    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str]

    @field_validator("criteria")
    @classmethod
    def _check_levels(cls, value: list[str]) -> list[str]:
        """Refuse a scale outside the supported size.

        Args:
            value (list[str]): The levels.

        Returns:
            list[str]: The same levels.

        Raises:
            InvalidInputError: With fewer than two or more than ten levels
                (or the class registered for ``INVALID_INPUT``).
        """
        if not _MIN_SCORE_LEVELS <= len(value) <= _MAX_SCORE_LEVELS:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"a score question takes {_MIN_SCORE_LEVELS} to "
                f"{_MAX_SCORE_LEVELS} levels, got {len(value)}",
                code="DECISION_SCORE_LEVELS",
            )
        return value


class NumberQuestion(BaseSchema):
    """Estimate a quantity.

    Attributes:
        type (Literal["number"]): Question kind.
        instructions (str): What to estimate.
        unit (str | None): Unit of the answer.
    """

    type: Literal["number"] = "number"
    instructions: str
    unit: str | None = None


Question = Annotated[
    ChoiceQuestion | NoulQuestion | ScoreQuestion | NumberQuestion,
    Field(discriminator="type"),
]
"""Any question, discriminated by ``type``."""


def _check_array_shape(source: ImageSource) -> ImageSource:
    """Refuse an array that is not shaped like an image.

    An array has to be ``(height, width)`` or ``(height, width, channels)``
    with one, three or four channels. Pillow images pass through.

    Args:
        source (ImageSource): A ``PIL.Image`` or an ``ndarray``.

    Returns:
        ImageSource: The source, with a single-channel axis dropped.

    Raises:
        InvalidInputError: When the array is not shaped like an image (or
            the class registered for ``INVALID_INPUT``).
    """
    shape: tuple[int, ...] | None = getattr(source, "shape", None)
    if shape is None:
        return source
    if not (len(shape) == 2 or (len(shape) == 3 and shape[2] in (1, 3, 4))):
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"an array of shape {shape} is not an image",
            code="DECISION_MEDIA",
        )
    if len(shape) == 3 and shape[2] == 1:
        import numpy

        return numpy.asarray(source)[:, :, 0]
    return source


def _encode_png(source: ImageSource) -> bytes:
    """Encode a Pillow image or a NumPy array as PNG.

    Args:
        source (ImageSource): A ``PIL.Image`` or an ``ndarray``.

    Returns:
        bytes: The PNG file.

    Raises:
        InvalidInputError: When the array is not shaped like an image (see
            :func:`_check_array_shape`) or Pillow cannot convert it (or the
            class registered for ``INVALID_INPUT``).
        ImportError: When Pillow is not installed.
    """
    from PIL import Image

    from tempest_agents.genai._images import load_upright_rgb

    source = _check_array_shape(source)
    buffer = io.BytesIO()
    try:
        load_upright_rgb(source, Image).save(buffer, format="PNG")
    except ImportError:
        raise
    except Exception as exc:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"cannot encode the image: {exc}",
            code="DECISION_MEDIA",
        ) from exc
    return buffer.getvalue()


def _image_part(source: ImageSource) -> dict[str, str]:
    """Turn one image source into the media entry sent on the wire.

    Encoded bytes and files are sent as they are; a Pillow image or a NumPy
    array is encoded as PNG.

    Args:
        source (ImageSource): A path, encoded bytes, a ``PIL.Image`` or an
            ``ndarray``.

    Returns:
        dict[str, str]: ``{"type": "image", "url": "data:<mime>;base64,..."}``.

    Raises:
        InvalidInputError: When the file cannot be read or the bytes are not
            a recognized image (or the class registered for
            ``INVALID_INPUT``).
        ImportError: When a Pillow image or an array is given without
            Pillow installed.
    """
    data: bytes
    if isinstance(source, str | Path):
        try:
            data = Path(source).read_bytes()
        except (OSError, ValueError) as exc:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"cannot read the image file: {source}",
                code="DECISION_MEDIA",
            ) from exc
    elif isinstance(source, bytes | bytearray):
        data = bytes(source)
    else:
        data = _encode_png(source)
    mime = sniff_mime(data)
    if mime is None or not mime.startswith("image/"):
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            "media is not a recognized image",
            code="DECISION_MEDIA",
        )
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image", "url": f"data:{mime};base64,{encoded}"}


class DecisionRequest(BaseSchema):
    """A state and the named questions to answer about it.

    Attributes:
        state (str | dict[str, JsonValue]): Free text or a JSON object such
            as tabular features. Sent untrimmed, unlike other schema strings.
        questions (dict[str, Question]): Questions by name; the answers come
            back under the same names.
        media (list[ImageSource]): Images that go with the state. Serialized
            as base64 data URLs and left out of the JSON when empty.
    """

    model_config = ConfigDict(str_strip_whitespace=False)

    state: str | dict[str, JsonValue]
    questions: dict[str, Question]
    media: list[ImageSource] = Field(default_factory=list)

    @field_validator("media")
    @classmethod
    def _check_sources(cls, value: list[ImageSource]) -> list[ImageSource]:
        """Refuse an object that cannot be an image source.

        Args:
            value (list[ImageSource]): The sources.

        Returns:
            list[ImageSource]: The same sources.

        Raises:
            InvalidInputError: When an item has an unsupported type (or the
                class registered for ``INVALID_INPUT``).
        """
        for source in value:
            if isinstance(source, str | Path | bytes | bytearray):
                continue
            if type(source).__module__.split(".")[0] not in ("PIL", "numpy"):
                raise make_error(
                    ErrorKindEnum.INVALID_INPUT,
                    f"unsupported image source type: {type(source).__name__}",
                    code="DECISION_MEDIA",
                )
        return value

    @field_serializer("media", when_used="json")
    def _serialize_media(self, value: list[ImageSource]) -> list[dict[str, str]]:
        """Encode the images for a JSON dump.

        Args:
            value (list[ImageSource]): The sources.

        Returns:
            list[dict[str, str]]: One wire entry per image.
        """
        return [_image_part(source) for source in value]

    @model_serializer(mode="wrap")
    def _omit_empty_media(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Leave ``media`` out of the dump when there is none.

        Args:
            handler (SerializerFunctionWrapHandler): The default serializer.

        Returns:
            dict[str, object]: The serialized request.
        """
        data: dict[str, object] = handler(self)
        if not self.media:
            data.pop("media", None)
        return data

    def to_wire(self) -> dict[str, JsonValue]:
        """Build the JSON object sent to a ``system-one`` backend.

        Unset question fields are left out. ``state`` is sent as given,
        including its ``None`` values, which
        ``model_dump(exclude_none=True)`` would drop.

        Returns:
            dict[str, JsonValue]: ``state``, ``questions`` and, when there
            are images, ``media``.

        Raises:
            InvalidInputError: When an image cannot be read or recognized
                (or the class registered for ``INVALID_INPUT``).
        """
        wire: dict[str, JsonValue] = {
            "state": self.model_dump(mode="json", include={"state"})["state"],
            "questions": {
                name: question.model_dump(mode="json", exclude_none=True)
                for name, question in self.questions.items()
            },
        }
        if self.media:
            wire["media"] = [dict(_image_part(source)) for source in self.media]
        return wire


class FeatureEffect(BaseSchema):
    """How much one feature moved the prediction.

    Attributes:
        feature (str): Feature name.
        typical (JsonValue): The typical value it was compared against.
        prediction_at_typical (float): Prediction with the feature set to
            that value.
        delta (float): Prediction minus ``prediction_at_typical``.
    """

    feature: str
    typical: JsonValue
    prediction_at_typical: float
    delta: float


class DecisionExplanation(BaseSchema):
    """Why a model answered what it did.

    Attributes:
        method (Literal["typical_value"]): How the effects were measured.
        effects (list[FeatureEffect]): One entry per feature.
        note (str): Caveat to show with the effects.
    """

    method: Literal["typical_value"]
    effects: list[FeatureEffect]
    note: str


def _check_unit_interval(name: str, value: float) -> None:
    """Refuse a number that is not a probability.

    Args:
        name (str): What the number is, for the message.
        value (float): The number.

    Raises:
        DecisionBackendError: When it is not finite or outside ``[0, 1]``.
    """
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise DecisionBackendError(f"{name} must be between 0 and 1, got {value}")


def _check_probabilities(values: Sequence[float], *, exclusive: bool) -> None:
    """Refuse a distribution that cannot be trusted.

    Args:
        values (Sequence[float]): The probabilities.
        exclusive (bool): Whether the options exclude each other, in which
            case they must sum to one.

    Raises:
        DecisionBackendError: When there are none, one of them is not between
            zero and one, or an exclusive set does not sum to one within
            ``1e-3``.
    """
    if not values:
        raise DecisionBackendError("the answer has no probabilities")
    for value in values:
        _check_unit_interval("a probability", value)
    total = math.fsum(values)
    if exclusive and abs(total - 1.0) > _PROBABILITY_TOLERANCE:
        raise DecisionBackendError(f"probabilities sum to {total}, not 1")


class ChoiceAnswer(BaseSchema):
    """Answer to a :class:`ChoiceQuestion`.

    A single-label answer carries ``choice``, and its probabilities sum to
    one. A multi-label answer has no ``choice``: the selected options are in
    ``choices`` and each probability stands on its own.

    Attributes:
        choice (str | None): The selected option of a single-label answer.
        choices (list[str]): The selected options of a multi-label answer.
        probabilities (dict[str, float]): Probability per option.
        confidence (float | None): Confidence reported by the model.
        explanation (DecisionExplanation | None): Why, when the backend can
            tell.
    """

    choice: str | None = None
    choices: list[str] = Field(default_factory=list)
    probabilities: dict[str, float]
    confidence: float | None = None
    explanation: DecisionExplanation | None = None

    @model_validator(mode="after")
    def _check_numbers(self) -> Self:
        """Validate the distribution and the confidence.

        Returns:
            Self: The answer.

        Raises:
            DecisionBackendError: On a number that cannot be trusted.
        """
        _check_probabilities(
            list(self.probabilities.values()), exclusive=self.choice is not None
        )
        if self.confidence is not None:
            _check_unit_interval("confidence", self.confidence)
        return self

    @model_serializer(mode="wrap")
    def _omit_empty_choices(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Leave ``choices`` out of the dump when it is empty.

        Args:
            handler (SerializerFunctionWrapHandler): The default serializer.

        Returns:
            dict[str, object]: The serialized answer.
        """
        data: dict[str, object] = handler(self)
        if not self.choices:
            data.pop("choices", None)
        return data


class NoulAnswer(BaseSchema):
    """Answer to a :class:`NoulQuestion`.

    Attributes:
        noul (float): Probability of yes.
        explanation (DecisionExplanation | None): Why, when the backend can
            tell.
    """

    noul: float
    explanation: DecisionExplanation | None = None

    @model_validator(mode="after")
    def _check_numbers(self) -> Self:
        """Validate the probability.

        Returns:
            Self: The answer.

        Raises:
            DecisionBackendError: When it is not between zero and one.
        """
        _check_unit_interval("noul", self.noul)
        return self


class ScoreAnswer(BaseSchema):
    """Answer to a :class:`ScoreQuestion`.

    Attributes:
        score (int): Zero-based index of the level.
        probabilities (list[float]): Probability per level, lowest first.
        confidence (float | None): Confidence reported by the model.
        legend (list[str]): The level labels.
        expected (float | None): The expected level, between ``0`` and the
            last index, when the backend sent one instead of a level (the
            Decision 2.0 models do); ``score`` is then the most probable
            level.
        explanation (DecisionExplanation | None): Why, when the backend can
            tell.
    """

    score: int
    probabilities: list[float]
    confidence: float | None = None
    legend: list[str] = Field(default_factory=list)
    expected: float | None = None
    explanation: DecisionExplanation | None = None

    @model_validator(mode="after")
    def _check_numbers(self) -> Self:
        """Validate the distribution, the level and the confidence.

        Returns:
            Self: The answer.

        Raises:
            DecisionBackendError: On a number that cannot be trusted.
        """
        _check_probabilities(self.probabilities, exclusive=True)
        if not 0 <= self.score < len(self.probabilities):
            raise DecisionBackendError(f"score {self.score} is not one of the levels")
        if self.expected is not None and not (
            0.0 <= self.expected <= len(self.probabilities) - 1
        ):
            raise DecisionBackendError(
                f"expected level {self.expected} is outside the scale"
            )
        if self.confidence is not None:
            _check_unit_interval("confidence", self.confidence)
        return self


class NumberAnswer(BaseSchema):
    """Answer to a :class:`NumberQuestion`.

    Attributes:
        number (float): The estimate.
        interval (tuple[float, float] | None): Lower and upper bound.
        explanation (DecisionExplanation | None): Why, when the backend can
            tell.
    """

    number: float
    interval: tuple[float, float] | None = None
    explanation: DecisionExplanation | None = None

    @model_validator(mode="after")
    def _check_numbers(self) -> Self:
        """Validate the estimate and its bounds.

        Returns:
            Self: The answer.

        Raises:
            DecisionBackendError: When a number is not finite or the bounds
                are inverted.
        """
        bounds = self.interval or (self.number, self.number)
        if not all(math.isfinite(value) for value in (self.number, *bounds)):
            raise DecisionBackendError("number and interval must be finite")
        if bounds[0] > bounds[1]:
            raise DecisionBackendError(f"interval {bounds} is inverted")
        return self


Answer = ChoiceAnswer | NoulAnswer | ScoreAnswer | NumberAnswer
"""Any answer."""

_ANSWER_TYPES: dict[str, type[Answer]] = {
    "choice": ChoiceAnswer,
    "noul": NoulAnswer,
    "score": ScoreAnswer,
    "number": NumberAnswer,
}


def _by_level(value: JsonValue, levels: int, field: str) -> JsonValue:
    """Turn an object keyed by level index into a list, lowest level first.

    Args:
        value (JsonValue): A list (returned as is) or an object keyed
            ``"0"`` to ``"K-1"``.
        levels (int): How many levels the question has.
        field (str): The field name, for the error.

    Returns:
        JsonValue: The values in level order.

    Raises:
        DecisionBackendError: When the keys are not exactly the level
            indices.
    """
    if not isinstance(value, dict):
        return value
    expected = [str(index) for index in range(levels)]
    if sorted(value) != sorted(expected):
        raise DecisionBackendError(
            f"{field} keys {sorted(value)} are not the level indices {expected}"
        )
    return [value[key] for key in expected]


def _score_wire(raw: JsonValue, levels: int) -> JsonValue:
    """Bring a score answer to the shape of :class:`ScoreAnswer`.

    ``probabilities`` and ``legend`` may come as objects keyed by level
    index, and ``score`` as the expected level (a float). The expected level
    moves to ``expected`` and ``score`` becomes the most probable level, the
    first one on a tie. Any float counts as an expected level, an integral
    one too: ``2.0`` gives ``expected=2.0`` and ``score`` the argmax, which
    may be another level.

    Args:
        raw (JsonValue): The answer as received.
        levels (int): How many levels the question has.

    Returns:
        JsonValue: The answer ready for validation.

    Raises:
        DecisionBackendError: When level keys are wrong or the expected
            level is not a finite number on the scale.
    """
    if not isinstance(raw, dict):
        return raw
    answer = dict(raw)
    for field in ("probabilities", "legend"):
        if field in answer:
            answer[field] = _by_level(answer[field], levels, field)
    score = answer.get("score")
    if isinstance(score, float):
        if not (math.isfinite(score) and 0.0 <= score <= levels - 1):
            raise DecisionBackendError(f"expected level {score} is outside the scale")
        probabilities = answer.get("probabilities")
        if isinstance(probabilities, list) and all(
            isinstance(value, int | float) and not isinstance(value, bool)
            for value in probabilities
        ):
            numbers = [float(cast("float", value)) for value in probabilities]
            if numbers:
                answer["expected"] = score
                answer["score"] = numbers.index(max(numbers))
    return answer


def _mismatch(question: Question, answer: Answer) -> str | None:
    """Say how an answer disagrees with the question it answers.

    Args:
        question (Question): What was asked.
        answer (Answer): What came back, already of the matching type.

    Returns:
        str | None: The disagreement, or ``None`` when there is none.
    """
    if isinstance(question, ChoiceQuestion) and isinstance(answer, ChoiceAnswer):
        if not question.multiple:
            if answer.choice is None:
                return "no choice"
            if answer.choice not in answer.probabilities:
                return f"choice {answer.choice!r} has no probability"
        options = set(question.criteria)
        named = [*answer.probabilities, *answer.choices]
        if answer.choice is not None:
            named.append(answer.choice)
        unknown = sorted(set(named) - options)
        if unknown:
            return f"not among the options: {unknown}"
    if isinstance(question, ScoreQuestion) and isinstance(answer, ScoreAnswer):
        levels = len(question.criteria)
        if len(answer.probabilities) != levels:
            return f"{len(answer.probabilities)} probabilities for {levels} levels"
        if answer.legend and len(answer.legend) != levels:
            return f"{len(answer.legend)} legend entries for {levels} levels"
    return None


class DecisionUsage(BaseSchema):
    """Token counts reported by a backend.

    Attributes:
        input_tokens (int | None): Tokens read.
        output_tokens (int | None): Tokens written.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None


class DecisionResponse(BaseSchema):
    """The answers of one request.

    Attributes:
        answers (dict[str, Answer]): Answers by question name.
        usage (DecisionUsage | None): Token counts, when reported.
        model (str | None): Model that answered, when reported.
    """

    answers: dict[str, Answer]
    usage: DecisionUsage | None = None
    model: str | None = None

    @classmethod
    def from_wire(cls, payload: dict[str, JsonValue], request: DecisionRequest) -> Self:
        """Parse the JSON object a ``system-one`` backend returned.

        The type of each answer comes from the question of the same name.
        Answers to questions that were not asked are ignored.

        Args:
            payload (dict[str, JsonValue]): The decoded response body.
            request (DecisionRequest): The request that produced it.

        Returns:
            Self: The typed response.

        Raises:
            DecisionBackendError: When an asked question has no answer, or
                the body does not have the expected shape or numbers.
        """
        raw = payload.get("answers")
        if not isinstance(raw, dict):
            raise DecisionBackendError("the response has no answers object")
        answers: dict[str, Answer] = {}
        for name, question in request.questions.items():
            if name not in raw:
                raise DecisionBackendError(f"no answer for question {name!r}")
            try:
                received = raw[name]
                if isinstance(question, ScoreQuestion):
                    received = _score_wire(received, len(question.criteria))
                answer = _ANSWER_TYPES[question.type].model_validate(received)
            except (ValidationError, DecisionBackendError) as exc:
                raise DecisionBackendError(
                    f"invalid answer for question {name!r}: {exc}"
                ) from exc
            problem = _mismatch(question, answer)
            if problem is not None:
                raise DecisionBackendError(
                    f"invalid answer for question {name!r}: {problem}"
                )
            answers[name] = answer
        try:
            return cls.model_validate(
                {
                    "answers": answers,
                    "usage": payload.get("usage"),
                    "model": payload.get("model"),
                }
            )
        except ValidationError as exc:
            raise DecisionBackendError(f"invalid usage or model: {exc}") from exc


__all__: list[str] = [
    "Answer",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DecisionExplanation",
    "DecisionRequest",
    "DecisionResponse",
    "DecisionUsage",
    "FeatureEffect",
    "NoulAnswer",
    "NoulCriteria",
    "NoulQuestion",
    "NumberAnswer",
    "NumberQuestion",
    "Question",
    "ScoreAnswer",
    "ScoreQuestion",
]
