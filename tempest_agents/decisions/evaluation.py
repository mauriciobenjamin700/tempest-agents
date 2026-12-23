"""Measure a decision model on a labelled set before trusting it.

:func:`evaluate_decisions` asks a model every example and reports the quality
of one question, with the metrics that fit its type. A confidence reported by a
model is not a probability of being right until it was measured; the
calibration bins are that measurement, on your data. Pure Python, no extra
needed.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

from pydantic import ConfigDict, Field
from tempest_common.errors import ErrorKindEnum, TempestError, make_error
from tempest_common.schemas import BaseSchema

from tempest_agents.decisions.errors import DecisionBackendError
from tempest_agents.decisions.protocols import DecisionModel
from tempest_agents.decisions.schemas import (
    _ANSWER_TYPES,
    Answer,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    NoulAnswer,
    NoulQuestion,
    NumberAnswer,
    NumberQuestion,
    Question,
    ScoreAnswer,
    ScoreQuestion,
    _mismatch,
)

_MESSAGE_LIMIT: int = 200
"""Characters kept of the message of a failed example."""

_EDGE_SLACK: float = 1e-9
"""Keeps a confidence on a bin edge in the lower bin despite float error."""

_NOUL_LABELS: tuple[str, str] = ("true", "false")


class LabeledDecision(BaseSchema):
    """A request and the answer it should get for the evaluated question.

    Attributes:
        request (DecisionRequest): What to send to the model.
        expected (bool | int | float | str | list[str]): The right answer.
            An option label for a choice; the list of labels that apply for a
            multi-label choice; ``True``/``False``, ``"true"``/``"false"`` or
            ``1``/``0`` for a yes or no; a level index (from zero) or a level
            name for a score; a finite number for a number.
    """

    model_config = ConfigDict(str_strip_whitespace=False)

    request: DecisionRequest
    expected: bool | int | float | str | list[str]


class EvaluationError(BaseSchema):
    """An example the model did not answer, left out of the metrics.

    Attributes:
        index (int): Position of the example in the input.
        code (str): The ``code`` of the error, or its class name without one.
        message (str): The error message, cut at 200 characters.
    """

    index: int
    code: str
    message: str


class CalibrationBin(BaseSchema):
    """The examples whose confidence fell in one range.

    Attributes:
        lower (float): Lower edge, excluded (included in the first bin).
        upper (float): Upper edge, included.
        count (int): Examples in the bin.
        confidence (float): Their mean top probability.
        accuracy (float): Fraction of them whose top option was right.
    """

    lower: float
    upper: float
    count: int
    confidence: float
    accuracy: float


class ClassificationEvaluation(BaseSchema):
    """Quality of a single-label choice or of a yes or no.

    Accuracy, confusion, precision and recall judge what the model answered
    (for a yes or no, the probability cut at ``threshold``). Calibration judges
    the most probable option and its probability, whatever the threshold.
    Every metric is ``None`` or empty when no example was answered.

    Attributes:
        n (int): Examples measured.
        errors (list[EvaluationError]): Examples that failed, in input order.
        accuracy (float | None): Fraction answered right.
        confusion (dict[str, dict[str, int]]): Count by expected option, then
            by answered option.
        precision (dict[str, float]): Per option; absent for an option the
            model never answered.
        recall (dict[str, float]): Per option; absent for an option no
            example expects.
        calibration_bins (list[CalibrationBin]): The non-empty bins, lowest
            first.
        expected_calibration_error (float | None): Gap between confidence and
            accuracy of each bin, averaged by bin size.
    """

    n: int
    errors: list[EvaluationError] = Field(default_factory=list)
    accuracy: float | None = None
    confusion: dict[str, dict[str, int]] = Field(default_factory=dict)
    precision: dict[str, float] = Field(default_factory=dict)
    recall: dict[str, float] = Field(default_factory=dict)
    calibration_bins: list[CalibrationBin] = Field(default_factory=list)
    expected_calibration_error: float | None = None


class ScoreEvaluation(ClassificationEvaluation):
    """Quality of a score, where missing by one level is not missing by three.

    Attributes:
        within_one_accuracy (float | None): Fraction at most one level away.
        mean_absolute_level_error (float | None): Mean distance in levels.
    """

    within_one_accuracy: float | None = None
    mean_absolute_level_error: float | None = None


class MultiLabelEvaluation(BaseSchema):
    """Quality of a multi-label choice, judged on the selected ``choices``.

    Attributes:
        n (int): Examples measured.
        errors (list[EvaluationError]): Examples that failed, in input order.
        exact_match_ratio (float | None): Fraction whose selected set is
            exactly the expected one.
        precision (dict[str, float]): Per option; absent for an option the
            model never selected.
        recall (dict[str, float]): Per option; absent for an option no
            example expects.
    """

    n: int
    errors: list[EvaluationError] = Field(default_factory=list)
    exact_match_ratio: float | None = None
    precision: dict[str, float] = Field(default_factory=dict)
    recall: dict[str, float] = Field(default_factory=dict)


class RegressionEvaluation(BaseSchema):
    """Quality of an estimated number.

    Attributes:
        n (int): Examples measured.
        errors (list[EvaluationError]): Examples that failed, in input order.
        mae (float | None): Mean absolute error.
        rmse (float | None): Root mean squared error.
        interval_coverage (float | None): Among the answers with an interval,
            the fraction whose interval holds the expected value; ``None``
            when no answer has one.
    """

    n: int
    errors: list[EvaluationError] = Field(default_factory=list)
    mae: float | None = None
    rmse: float | None = None
    interval_coverage: float | None = None


Evaluation = (
    ClassificationEvaluation
    | ScoreEvaluation
    | MultiLabelEvaluation
    | RegressionEvaluation
)
"""The result of :func:`evaluate_decisions`, by question type."""


class _Case(NamedTuple):
    """One validated example.

    Attributes:
        request (DecisionRequest): What to send.
        question (Question): The evaluated question of the request.
        expected (float | str | frozenset[str]): The label in one shape: an
            option or level name, a set of options, or a number.
    """

    request: DecisionRequest
    question: Question
    expected: float | str | frozenset[str]


def _invalid(message: str) -> BaseException:
    """Build the invalid input error of an evaluation.

    Args:
        message (str): What is wrong.

    Returns:
        BaseException: The error registered for ``INVALID_INPUT``.
    """
    return make_error(ErrorKindEnum.INVALID_INPUT, message, code="DECISION_EVALUATION")


def _label(
    question: Question, expected: bool | int | float | str | list[str]
) -> float | str | frozenset[str] | None:
    """Put an expected value in the shape the metrics compare.

    Args:
        question (Question): The evaluated question.
        expected (bool | int | float | str | list[str]): The label as given.

    Returns:
        float | str | frozenset[str] | None: The label, or ``None`` when the
        question cannot produce it.
    """
    if isinstance(question, NumberQuestion):
        if isinstance(expected, bool) or not isinstance(expected, int | float):
            return None
        return float(expected) if math.isfinite(expected) else None
    if isinstance(question, NoulQuestion):
        if isinstance(expected, str):
            return expected if expected in _NOUL_LABELS else None
        if isinstance(expected, int) and expected in (0, 1):
            return "true" if expected else "false"
        return None
    if isinstance(question, ScoreQuestion):
        if type(expected) is int:
            in_scale = 0 <= expected < len(question.criteria)
            return question.criteria[expected] if in_scale else None
        if isinstance(expected, str) and expected in question.criteria:
            return expected
        return None
    if question.multiple:
        if not isinstance(expected, list) or set(expected) - set(question.criteria):
            return None
        return frozenset(expected)
    if isinstance(expected, str) and expected in question.criteria:
        return expected
    return None


def _cases(examples: Sequence[LabeledDecision], name: str) -> list[_Case]:
    """Validate the whole set before the first call to the model.

    Args:
        examples (Sequence[LabeledDecision]): The labelled set.
        name (str): The evaluated question.

    Returns:
        list[_Case]: One case per example, in order.

    Raises:
        InvalidInputError: On an empty set, a request without the question,
            questions of different types or scales, a scale with a repeated
            level, or a label the question cannot produce (or the class
            registered for ``INVALID_INPUT``).
    """
    if not examples:
        raise _invalid("there are no examples to evaluate")
    cases: list[_Case] = []
    for index, example in enumerate(examples):
        question = example.request.questions.get(name)
        if question is None:
            raise _invalid(f"example {index} does not ask question {name!r}")
        if isinstance(question, ScoreQuestion) and len(set(question.criteria)) < len(
            question.criteria
        ):
            raise _invalid(f"example {index} repeats a level of question {name!r}")
        first = cases[0].question if cases else question
        if _shape(question) != _shape(first):
            raise _invalid(
                f"example {index} asks {name!r} with another type or scale "
                "than example 0"
            )
        expected = _label(question, example.expected)
        if expected is None:
            raise _invalid(
                f"example {index} expects {example.expected!r}, which the "
                f"{question.type} question {name!r} cannot answer"
            )
        cases.append(_Case(example.request, question, expected))
    return cases


def _shape(question: Question) -> tuple[str, bool, tuple[str, ...]]:
    """Say what has to agree across the examples of one evaluation.

    Args:
        question (Question): The evaluated question of one example.

    Returns:
        tuple[str, bool, tuple[str, ...]]: Type, whether it is multi-label
        and, for a score, the scale. Choice options may differ per example.
    """
    return (
        question.type,
        isinstance(question, ChoiceQuestion) and question.multiple,
        tuple(question.criteria) if isinstance(question, ScoreQuestion) else (),
    )


async def _ask(
    model: DecisionModel, case: _Case, name: str, limit: asyncio.Semaphore
) -> Answer:
    """Ask one example and check the answer against its question.

    Args:
        model (DecisionModel): The model.
        case (_Case): The example.
        name (str): The evaluated question.
        limit (asyncio.Semaphore): Bounds the calls in flight.

    Returns:
        Answer: The answer to the evaluated question.

    Raises:
        DecisionBackendError: When the answer is missing, of another type or
            does not match the options or levels of the question.
    """
    async with limit:
        response = await model.decide(case.request)
    answer = response.answers.get(name)
    if answer is None:
        raise DecisionBackendError(f"no answer for question {name!r}")
    if not isinstance(answer, _ANSWER_TYPES[case.question.type]):
        raise DecisionBackendError(
            f"the answer for question {name!r} is not a {case.question.type} answer"
        )
    problem = _mismatch(case.question, answer)
    if problem is not None:
        raise DecisionBackendError(f"invalid answer for question {name!r}: {problem}")
    return answer


async def evaluate_decisions(
    model: DecisionModel,
    examples: Sequence[LabeledDecision],
    *,
    question: str,
    bins: int = 10,
    threshold: float = 0.5,
    concurrency: int = 4,
) -> Evaluation:
    """Run a model over a labelled set and measure one question.

    Each request is sent as it is, with all its questions. An example whose
    call raises :class:`DecisionBackendError` or
    :class:`~tempest_common.errors.TempestError`, or whose answer does not fit
    the question, is recorded in ``errors`` and left out of the metrics. Any
    other exception is a bug, not an error rate: it cancels the calls in
    flight and propagates.

    Args:
        model (DecisionModel): The model to measure.
        examples (Sequence[LabeledDecision]): Requests with the right answer.
        question (str): Name of the question to measure, asked by every
            example with the same type (and, for a score, the same scale).
        bins (int): Equal-width confidence bins of the calibration.
        threshold (float): A yes or no is yes at or above it; unused for the
            other types.
        concurrency (int): Calls to the model in flight at once.

    Returns:
        Evaluation: :class:`ClassificationEvaluation` for a single-label
        choice or a yes or no, :class:`ScoreEvaluation` for a score,
        :class:`MultiLabelEvaluation` for a multi-label choice and
        :class:`RegressionEvaluation` for a number.

    Raises:
        InvalidInputError: On an argument out of range, an empty set, a
            request without the question, questions of different types or
            scales, or a label the question cannot produce, all before the
            model is called (or the class registered for ``INVALID_INPUT``).
    """
    if concurrency < 1:
        raise _invalid(f"concurrency must be at least 1, got {concurrency}")
    if bins < 1:
        raise _invalid(f"bins must be at least 1, got {bins}")
    if not 0.0 <= threshold <= 1.0:
        raise _invalid(f"threshold must be between 0 and 1, got {threshold}")
    cases = _cases(examples, question)
    limit = asyncio.Semaphore(concurrency)
    tasks = [
        asyncio.create_task(_attempt(model, index, case, question, limit))
        for index, case in enumerate(cases)
    ]
    try:
        outcomes = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    answered: list[tuple[_Case, Answer]] = []
    errors: list[EvaluationError] = []
    for case, outcome in zip(cases, outcomes, strict=True):
        if isinstance(outcome, EvaluationError):
            errors.append(outcome)
        else:
            answered.append((case, outcome))
    first = cases[0].question
    if isinstance(first, NumberQuestion):
        return _regression(answered, errors)
    if isinstance(first, ChoiceQuestion) and first.multiple:
        return _multi_label(answered, errors)
    return _classification(first, answered, errors, bins=bins, threshold=threshold)


async def _attempt(
    model: DecisionModel,
    index: int,
    case: _Case,
    name: str,
    limit: asyncio.Semaphore,
) -> Answer | EvaluationError:
    """Ask one example, turning an expected failure into its record.

    Args:
        model (DecisionModel): The model.
        index (int): Position of the example.
        case (_Case): The example.
        name (str): The evaluated question.
        limit (asyncio.Semaphore): Bounds the calls in flight.

    Returns:
        Answer | EvaluationError: The checked answer, or the failure of a
        backend (:class:`DecisionBackendError`) or of the library
        (:class:`~tempest_common.errors.TempestError`, which includes the
        classes a web layer registers over it). Any other exception
        propagates.
    """
    try:
        return await _ask(model, case, name, limit)
    except (DecisionBackendError, TempestError) as exc:
        code = getattr(exc, "code", None) or type(exc).__name__
        return EvaluationError(
            index=index, code=str(code), message=str(exc)[:_MESSAGE_LIMIT]
        )


def _mean(values: Sequence[float]) -> float | None:
    """Average, or ``None`` of nothing.

    Args:
        values (Sequence[float]): The values.

    Returns:
        float | None: Their mean.
    """
    return math.fsum(values) / len(values) if values else None


def _precision_recall(
    pairs: Sequence[tuple[frozenset[str], frozenset[str]]], labels: Sequence[str]
) -> tuple[dict[str, float], dict[str, float]]:
    """Count precision and recall of every option.

    Args:
        pairs (Sequence[tuple[frozenset[str], frozenset[str]]]): Expected and
            answered options of each example.
        labels (Sequence[str]): The options.

    Returns:
        tuple[dict[str, float], dict[str, float]]: Precision and recall,
        without the options that have nothing to divide by.
    """
    expected = Counter(label for truth, _ in pairs for label in truth)
    answered = Counter(label for _, predicted in pairs for label in predicted)
    hits = Counter(label for truth, predicted in pairs for label in truth & predicted)
    return (
        {label: hits[label] / answered[label] for label in labels if answered[label]},
        {label: hits[label] / expected[label] for label in labels if expected[label]},
    )


def _decided(
    answer: Answer, question: Question, threshold: float
) -> tuple[str, str, float]:
    """Read what a categorical answer decided and how sure it was.

    Args:
        answer (Answer): A choice, yes or no, or score answer.
        question (Question): What it answers.
        threshold (float): Cut of a yes or no.

    Returns:
        tuple[str, str, float]: The answered label, the most probable label
        and the top probability. An exact tie counts the answered option.

    Raises:
        DecisionBackendError: For an answer that has no options.
    """
    probabilities: dict[str, float]
    if isinstance(answer, NoulAnswer):
        yes = answer.noul
        return (
            "true" if yes >= threshold else "false",
            "true" if yes >= 0.5 else "false",
            max(yes, 1.0 - yes),
        )
    if isinstance(answer, ScoreAnswer) and isinstance(question, ScoreQuestion):
        probabilities = dict(zip(question.criteria, answer.probabilities, strict=True))
        answered = question.criteria[answer.score]
    elif isinstance(answer, ChoiceAnswer) and answer.choice is not None:
        probabilities = answer.probabilities
        answered = answer.choice
    else:
        raise DecisionBackendError("the answer has no decided option")
    top = max(probabilities, key=probabilities.__getitem__)
    if probabilities[answered] >= probabilities[top]:
        top = answered
    return answered, top, probabilities[top]


def _calibration(
    samples: Sequence[tuple[float, bool]], bins: int
) -> list[CalibrationBin]:
    """Group confidences in equal-width bins.

    Args:
        samples (Sequence[tuple[float, bool]]): Top probability and whether
            the top option was right.
        bins (int): How many bins split ``[0, 1]``.

    Returns:
        list[CalibrationBin]: The bins that have examples.
    """
    grouped: dict[int, list[tuple[float, bool]]] = {}
    for confidence, right in samples:
        index = math.ceil(confidence * bins - _EDGE_SLACK) - 1
        grouped.setdefault(min(max(index, 0), bins - 1), []).append((confidence, right))
    return [
        CalibrationBin(
            lower=index / bins,
            upper=(index + 1) / bins,
            count=len(members),
            confidence=math.fsum(c for c, _ in members) / len(members),
            accuracy=sum(right for _, right in members) / len(members),
        )
        for index, members in sorted(grouped.items())
    ]


def _classification(
    first: Question,
    answered: Sequence[tuple[_Case, Answer]],
    errors: list[EvaluationError],
    *,
    bins: int,
    threshold: float,
) -> ClassificationEvaluation:
    """Measure a single-label choice, a yes or no or a score.

    Args:
        first (Question): The question of the first example.
        answered (Sequence[tuple[_Case, Answer]]): Examples with an answer.
        errors (list[EvaluationError]): Examples without one.
        bins (int): Calibration bins.
        threshold (float): Cut of a yes or no.

    Returns:
        ClassificationEvaluation: The metrics; a :class:`ScoreEvaluation`
        for a score.
    """
    kind = (
        ScoreEvaluation
        if isinstance(first, ScoreQuestion)
        else ClassificationEvaluation
    )
    if not answered:
        return kind(n=0, errors=errors)
    labels: list[str] = list(
        dict.fromkeys(
            label
            for case, _ in answered
            for label in (
                _NOUL_LABELS
                if isinstance(case.question, NoulQuestion)
                else getattr(case.question, "criteria", ())
            )
        )
    )
    confusion = {row: dict.fromkeys(labels, 0) for row in labels}
    pairs: list[tuple[str, str]] = []
    samples: list[tuple[float, bool]] = []
    for case, answer in answered:
        truth = str(case.expected)
        predicted, top, confidence = _decided(answer, case.question, threshold)
        confusion[truth][predicted] += 1
        pairs.append((truth, predicted))
        samples.append((confidence, top == truth))
    precision, recall = _precision_recall(
        [(frozenset({t}), frozenset({p})) for t, p in pairs], labels
    )
    grouped = _calibration(samples, bins)
    result = kind(
        n=len(answered),
        errors=errors,
        accuracy=sum(t == p for t, p in pairs) / len(pairs),
        confusion=confusion,
        precision=precision,
        recall=recall,
        calibration_bins=grouped,
        expected_calibration_error=math.fsum(
            b.count * abs(b.accuracy - b.confidence) for b in grouped
        )
        / len(samples),
    )
    if isinstance(result, ScoreEvaluation):
        distances = [abs(labels.index(t) - labels.index(p)) for t, p in pairs]
        result.within_one_accuracy = sum(d <= 1 for d in distances) / len(distances)
        result.mean_absolute_level_error = _mean(distances)
    return result


def _multi_label(
    answered: Sequence[tuple[_Case, Answer]], errors: list[EvaluationError]
) -> MultiLabelEvaluation:
    """Measure a multi-label choice.

    Args:
        answered (Sequence[tuple[_Case, Answer]]): Examples with an answer.
        errors (list[EvaluationError]): Examples without one.

    Returns:
        MultiLabelEvaluation: The metrics.
    """
    if not answered:
        return MultiLabelEvaluation(n=0, errors=errors)
    labels: list[str] = list(
        dict.fromkeys(
            label
            for case, _ in answered
            for label in getattr(case.question, "criteria", ())
        )
    )
    pairs: list[tuple[frozenset[str], frozenset[str]]] = [
        (case.expected, frozenset(answer.choices))
        for case, answer in answered
        if isinstance(case.expected, frozenset) and isinstance(answer, ChoiceAnswer)
    ]
    precision, recall = _precision_recall(pairs, labels)
    return MultiLabelEvaluation(
        n=len(pairs),
        errors=errors,
        exact_match_ratio=sum(t == p for t, p in pairs) / len(pairs),
        precision=precision,
        recall=recall,
    )


def _regression(
    answered: Sequence[tuple[_Case, Answer]], errors: list[EvaluationError]
) -> RegressionEvaluation:
    """Measure an estimated number.

    Args:
        answered (Sequence[tuple[_Case, Answer]]): Examples with an answer.
        errors (list[EvaluationError]): Examples without one.

    Returns:
        RegressionEvaluation: The metrics.
    """
    differences: list[float] = []
    covered: list[bool] = []
    for case, answer in answered:
        if not (isinstance(answer, NumberAnswer) and isinstance(case.expected, float)):
            continue
        differences.append(answer.number - case.expected)
        if answer.interval is not None:
            low, high = answer.interval
            covered.append(low <= case.expected <= high)
    squared = _mean([d * d for d in differences])
    return RegressionEvaluation(
        n=len(differences),
        errors=errors,
        mae=_mean([abs(d) for d in differences]),
        rmse=None if squared is None else math.sqrt(squared),
        interval_coverage=_mean([float(c) for c in covered]),
    )


__all__: list[str] = [
    "CalibrationBin",
    "ClassificationEvaluation",
    "Evaluation",
    "EvaluationError",
    "LabeledDecision",
    "MultiLabelEvaluation",
    "RegressionEvaluation",
    "ScoreEvaluation",
    "evaluate_decisions",
]
