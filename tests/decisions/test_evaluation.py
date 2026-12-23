"""Tests for :func:`tempest_agents.decisions.evaluate_decisions`."""

from __future__ import annotations

import asyncio
import math
from typing import ClassVar

import pytest
from pydantic import JsonValue
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    precision_score,
    recall_score,
    root_mean_squared_error,
)
from tempest_common.errors import ErrorKindEnum, InvalidInputError, make_error

from tempest_agents.decisions import (
    ChoiceQuestion,
    ClassificationEvaluation,
    DecisionBackendError,
    DecisionRequest,
    DecisionResponse,
    LabeledDecision,
    MultiLabelEvaluation,
    NoulQuestion,
    NumberQuestion,
    Question,
    RegressionEvaluation,
    ScoreEvaluation,
    ScoreQuestion,
    evaluate_decisions,
)


class _ScriptedModel:
    """Answer question ``q`` with the payload scripted for each state."""

    def __init__(self, answers: list[dict[str, JsonValue] | Exception]) -> None:
        """Keep the script.

        Args:
            answers (list[dict[str, JsonValue] | Exception]): Wire answer, or
                the error to raise, for the example whose state is the index.
        """
        self.answers: list[dict[str, JsonValue] | Exception] = answers
        self.calls: int = 0

    async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
        """Return the scripted answer.

        Args:
            request (DecisionRequest): The request.

        Returns:
            DecisionResponse: The parsed scripted answer.
        """
        self.calls += 1
        scripted = self.answers[int(str(request.state))]
        if isinstance(scripted, Exception):
            raise scripted
        return DecisionResponse.from_wire({"answers": {"q": scripted}}, request)


def _examples(
    question: Question, expected: list[bool | int | float | str | list[str]]
) -> list[LabeledDecision]:
    """Build one example per expected value, with the index as state.

    Args:
        question (Question): The question asked in every example.
        expected (list[bool | int | float | str | list[str]]): The labels.

    Returns:
        list[LabeledDecision]: The examples.
    """
    return [
        LabeledDecision(
            request=DecisionRequest(state=str(index), questions={"q": question}),
            expected=value,
        )
        for index, value in enumerate(expected)
    ]


_CHOICE = ChoiceQuestion(instructions="which", criteria=["a", "b", "c"])
_CHOICE_EXPECTED: list[str] = ["a", "a", "a", "a", "b", "b", "b", "c", "c", "c"]
_CHOICE_PREDICTED: list[str] = ["a", "a", "a", "b", "b", "b", "c", "c", "a", "a"]
_CHOICE_TOP: list[float] = [0.95, 0.85, 0.75, 0.65, 0.95, 0.75, 0.55, 0.85, 0.45, 0.65]


def _choice_answer(choice: str, top: float, labels: list[str]) -> dict[str, JsonValue]:
    """Build a single-label wire answer with ``choice`` on top.

    Args:
        choice (str): The picked option.
        top (float): Its probability.
        labels (list[str]): Every option.

    Returns:
        dict[str, JsonValue]: The answer.
    """
    rest = (1.0 - top) / (len(labels) - 1)
    return {
        "choice": choice,
        "probabilities": {label: top if label == choice else rest for label in labels},
    }


def _sklearn_ece(correct: list[int], confidence: list[float], bins: int) -> float:
    """Compute the ECE from scikit-learn's reliability curve.

    Args:
        correct (list[int]): 1 when the prediction was right.
        confidence (list[float]): Probability of the prediction.
        bins (int): Equal-width bins.

    Returns:
        float: The expected calibration error.
    """
    observed, predicted = calibration_curve(
        correct, confidence, n_bins=bins, strategy="uniform"
    )
    counts = [0] * bins
    for value in confidence:
        counts[max(0, math.ceil(value * bins - 1e-9) - 1)] += 1
    weights = [count for count in counts if count]
    return sum(
        weight * abs(o - p)
        for weight, o, p in zip(weights, observed, predicted, strict=True)
    ) / len(confidence)


class TestChoice:
    """Single-label choice."""

    async def test_metrics_match_scikit_learn(self) -> None:
        """Every metric agrees with scikit-learn on ten examples."""
        labels = ["a", "b", "c"]
        model = _ScriptedModel(
            [
                _choice_answer(choice, top, labels)
                for choice, top in zip(_CHOICE_PREDICTED, _CHOICE_TOP, strict=True)
            ]
        )

        result = await evaluate_decisions(
            model, _examples(_CHOICE, list(_CHOICE_EXPECTED)), question="q"
        )

        assert type(result) is ClassificationEvaluation
        assert result.n == 10
        assert result.errors == []
        assert result.accuracy == 0.6
        assert result.accuracy == accuracy_score(_CHOICE_EXPECTED, _CHOICE_PREDICTED)
        matrix = confusion_matrix(_CHOICE_EXPECTED, _CHOICE_PREDICTED, labels=labels)
        assert result.confusion == {
            row: {column: int(matrix[i][j]) for j, column in enumerate(labels)}
            for i, row in enumerate(labels)
        }
        precision = precision_score(
            _CHOICE_EXPECTED, _CHOICE_PREDICTED, labels=labels, average=None
        )
        recall = recall_score(
            _CHOICE_EXPECTED, _CHOICE_PREDICTED, labels=labels, average=None
        )
        assert result.precision == pytest.approx(
            dict(zip(labels, precision, strict=True))
        )
        assert result.recall == pytest.approx(dict(zip(labels, recall, strict=True)))
        correct = [
            int(e == p)
            for e, p in zip(_CHOICE_EXPECTED, _CHOICE_PREDICTED, strict=True)
        ]
        assert result.expected_calibration_error == pytest.approx(
            _sklearn_ece(correct, _CHOICE_TOP, 10)
        )
        assert sum(b.count for b in result.calibration_bins) == 10
        assert all(b.count for b in result.calibration_bins)

    async def test_perfectly_calibrated_set_has_zero_ece(self) -> None:
        """Three right out of four at 0.75 is calibrated."""
        question = ChoiceQuestion(instructions="which", criteria=["a", "b"])
        model = _ScriptedModel([_choice_answer("a", 0.75, ["a", "b"])] * 4)

        result = await evaluate_decisions(
            model, _examples(question, ["a", "a", "a", "b"]), question="q"
        )

        assert isinstance(result, ClassificationEvaluation)
        assert result.expected_calibration_error == pytest.approx(0.0)
        [only] = result.calibration_bins
        assert (only.lower, only.upper, only.count) == (0.7, 0.8, 4)

    async def test_empty_class_is_absent_instead_of_dividing_by_zero(self) -> None:
        """No example of ``c`` and none predicted: no precision, no recall."""
        model = _ScriptedModel([_choice_answer("a", 0.9, ["a", "b", "c"])] * 2)

        result = await evaluate_decisions(
            model, _examples(_CHOICE, ["a", "b"]), question="q"
        )

        assert isinstance(result, ClassificationEvaluation)
        assert result.precision == {"a": 0.5}
        assert result.recall == {"a": 1.0, "b": 0.0}


class TestNoul:
    """Yes or no."""

    _P: ClassVar[list[float]] = [
        0.95,
        0.85,
        0.65,
        0.55,
        0.45,
        0.35,
        0.25,
        0.15,
        0.75,
        0.05,
    ]
    _Y: ClassVar[list[bool]] = [
        True,
        True,
        False,
        True,
        True,
        False,
        False,
        False,
        True,
        False,
    ]

    @pytest.mark.parametrize("threshold", [0.5, 0.7])
    async def test_threshold_cuts_and_calibration_ignores_it(
        self, threshold: float
    ) -> None:
        """Predictions follow the threshold; ECE uses the top probability."""
        model = _ScriptedModel([{"noul": p} for p in self._P])

        result = await evaluate_decisions(
            model,
            _examples(NoulQuestion(instructions="is it"), list(self._Y)),
            question="q",
            threshold=threshold,
        )

        assert isinstance(result, ClassificationEvaluation)
        expected = [str(y).lower() for y in self._Y]
        predicted = [str(p >= threshold).lower() for p in self._P]
        labels = ["true", "false"]
        assert result.accuracy == accuracy_score(expected, predicted)
        matrix = confusion_matrix(expected, predicted, labels=labels)
        assert result.confusion == {
            row: {column: int(matrix[i][j]) for j, column in enumerate(labels)}
            for i, row in enumerate(labels)
        }
        assert result.recall == pytest.approx(
            dict(
                zip(
                    labels,
                    recall_score(expected, predicted, labels=labels, average=None),
                    strict=True,
                )
            )
        )
        correct = [int((p >= 0.5) == y) for p, y in zip(self._P, self._Y, strict=True)]
        confidence = [max(p, 1 - p) for p in self._P]
        assert result.expected_calibration_error == pytest.approx(
            _sklearn_ece(correct, confidence, 10)
        )

    async def test_label_spellings(self) -> None:
        """``True``, ``"true"`` and ``1`` are the same label."""
        model = _ScriptedModel([{"noul": 0.9}] * 3)

        result = await evaluate_decisions(
            model,
            _examples(NoulQuestion(instructions="is it"), [True, "true", 1]),
            question="q",
        )

        assert isinstance(result, ClassificationEvaluation)
        assert result.accuracy == 1.0


class TestScore:
    """Ordinal levels."""

    async def test_ordinal_metrics(self) -> None:
        """Ten examples: exact, within one and error in levels."""
        levels = ["low", "mid", "high", "top"]
        truth = [0, 0, 1, 1, 2, 2, 3, 3, 0, 3]
        predicted = [0, 1, 1, 3, 2, 1, 3, 0, 0, 2]
        model = _ScriptedModel(
            [
                {
                    "score": level,
                    "probabilities": [float(i == level) for i in range(4)],
                }
                for level in predicted
            ]
        )
        expected: list[bool | int | float | str | list[str]] = [*truth]
        expected[0] = "low"

        result = await evaluate_decisions(
            model,
            _examples(ScoreQuestion(instructions="rate", criteria=levels), expected),
            question="q",
        )

        assert isinstance(result, ScoreEvaluation)
        assert result.accuracy == accuracy_score(truth, predicted) == 0.5
        assert result.within_one_accuracy == 0.8
        assert result.mean_absolute_level_error == pytest.approx(
            mean_absolute_error(truth, predicted)
        )
        matrix = confusion_matrix(truth, predicted, labels=[0, 1, 2, 3])
        assert result.confusion == {
            row: {column: int(matrix[i][j]) for j, column in enumerate(levels)}
            for i, row in enumerate(levels)
        }
        assert result.expected_calibration_error == pytest.approx(0.5)


class TestNumber:
    """Regression."""

    async def test_errors_and_interval_coverage(self) -> None:
        """MAE and RMSE match scikit-learn; coverage counts intervals only."""
        truth = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        predicted = [1.5, 2.0, 2.0, 6.0, 5.0, 6.5, 7.0, 5.0, 9.0, 11.0]
        answers: list[dict[str, JsonValue] | Exception] = [
            {"number": value} for value in predicted
        ]
        answers[0] = {"number": 1.5, "interval": [1.0, 2.0]}
        answers[1] = {"number": 2.0, "interval": [1.5, 2.5]}
        answers[2] = {"number": 2.0, "interval": [1.0, 2.5]}
        answers[3] = {"number": 6.0, "interval": [5.0, 7.0]}

        result = await evaluate_decisions(
            _ScriptedModel(answers),
            _examples(NumberQuestion(instructions="how much"), list(truth)),
            question="q",
        )

        assert isinstance(result, RegressionEvaluation)
        assert result.n == 10
        assert result.mae == pytest.approx(mean_absolute_error(truth, predicted))
        assert result.rmse == pytest.approx(root_mean_squared_error(truth, predicted))
        assert result.interval_coverage == 0.5

    async def test_no_interval_means_no_coverage(self) -> None:
        """Coverage is ``None`` when no answer has an interval."""
        result = await evaluate_decisions(
            _ScriptedModel([{"number": 2.0}]),
            _examples(NumberQuestion(instructions="how much"), [2]),
            question="q",
        )

        assert isinstance(result, RegressionEvaluation)
        assert (result.mae, result.rmse, result.interval_coverage) == (0.0, 0.0, None)


class TestMultiLabel:
    """Multi-label choice."""

    async def test_per_option_and_exact_match(self) -> None:
        """Precision and recall per option, without calibration."""
        question = ChoiceQuestion(
            instructions="tags", criteria=["a", "b", "c"], multiple=True
        )
        truth: list[list[str]] = [["a"], ["a", "b"], ["b"], []]
        predicted: list[list[str]] = [["a"], ["a"], ["a", "b"], []]
        model = _ScriptedModel(
            [
                {
                    "choices": list(chosen),
                    "probabilities": {
                        label: 0.9 if label in chosen else 0.1 for label in "abc"
                    },
                }
                for chosen in predicted
            ]
        )

        result = await evaluate_decisions(
            model, _examples(question, list(truth)), question="q"
        )

        assert isinstance(result, MultiLabelEvaluation)
        y_true = [[label in row for label in "abc"] for row in truth]
        y_pred = [[label in row for label in "abc"] for row in predicted]
        assert result.exact_match_ratio == accuracy_score(y_true, y_pred) == 0.5
        assert result.precision == pytest.approx({"a": 2 / 3, "b": 1.0})
        assert result.recall == pytest.approx({"a": 1.0, "b": 0.5})
        assert not hasattr(result, "expected_calibration_error")


class TestFailures:
    """Errors of the backend and of the caller."""

    async def test_failed_examples_are_reported_and_left_out(self) -> None:
        """One failure does not abort; metrics cover the others."""
        labels = ["a", "b", "c"]
        model = _ScriptedModel(
            [
                _choice_answer("a", 0.9, labels),
                DecisionBackendError("x" * 500),
                {"choice": "z", "probabilities": {"z": 1.0}},
                _choice_answer("b", 0.9, labels),
            ]
        )

        result = await evaluate_decisions(
            model, _examples(_CHOICE, ["a", "a", "a", "b"]), question="q"
        )

        assert isinstance(result, ClassificationEvaluation)
        assert (result.n, result.accuracy) == (2, 1.0)
        assert [error.index for error in result.errors] == [1, 2]
        assert result.errors[0].code == "DecisionBackendError"
        assert result.errors[0].message == "x" * 200

    async def test_library_errors_are_counted_with_their_code(self) -> None:
        """An input the backend refuses is one failed example."""
        refused = make_error(
            ErrorKindEnum.INVALID_INPUT, "unknown category", code="DECISION_FEATURE"
        )
        model = _ScriptedModel([refused, {"number": 1.0}])

        result = await evaluate_decisions(
            model,
            _examples(NumberQuestion(instructions="how much"), [1, 1]),
            question="q",
        )

        assert result.n == 1
        assert [(e.index, e.code) for e in result.errors] == [(0, "DECISION_FEATURE")]

    async def test_unexpected_exception_aborts_and_cancels_the_rest(self) -> None:
        """A programming bug is not an error rate, and no call is left behind."""

        class _Buggy:
            """Fake model that breaks on the first example."""

            started: int = 0
            running: int = 0

            async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
                """Raise on example 0, hang on the others."""
                self.started += 1
                if str(request.state) == "0":
                    raise RuntimeError("bug in the backend")
                self.running += 1
                try:
                    await asyncio.sleep(30)
                finally:
                    self.running -= 1
                return DecisionResponse(answers={})

        model = _Buggy()

        with pytest.raises(RuntimeError, match="bug in the backend"):
            async with asyncio.timeout(5):
                await evaluate_decisions(
                    model, _examples(_CHOICE, ["a"] * 10), question="q", concurrency=2
                )

        assert model.running == 0
        assert model.started <= 3

    async def test_answer_built_by_the_model_is_checked(self) -> None:
        """A model that skips ``from_wire`` cannot pass a wrong answer."""

        class _Empty:
            """Fake model."""

            async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
                """Stand in for a backend."""
                return DecisionResponse(answers={})

        result = await evaluate_decisions(
            _Empty(), _examples(_CHOICE, ["a"]), question="q"
        )

        assert isinstance(result, ClassificationEvaluation)
        assert result.n == 0
        assert [error.index for error in result.errors] == [0]

    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            (_CHOICE, "a"),
            (NoulQuestion(instructions="is it"), True),
            (ScoreQuestion(instructions="rate", criteria=["x", "y"]), 1),
            (NumberQuestion(instructions="how much"), 1.0),
            (ChoiceQuestion(instructions="t", criteria=["a"], multiple=True), ["a"]),
        ],
    )
    async def test_every_example_failing_gives_none(
        self, question: Question, expected: bool | int | float | str | list[str]
    ) -> None:
        """No metric is 0.0 or NaN when nothing was measured."""
        model = _ScriptedModel([DecisionBackendError("down")])

        result = await evaluate_decisions(
            model, _examples(question, [expected]), question="q"
        )

        dumped = result.model_dump()
        assert dumped.pop("n") == 0
        assert len(dumped.pop("errors")) == 1
        assert all(value in (None, {}, []) for value in dumped.values())

    @pytest.mark.parametrize(
        ("question", "expected"),
        [
            (_CHOICE, "z"),
            (_CHOICE, ["a"]),
            (NoulQuestion(instructions="is it"), "yes"),
            (NoulQuestion(instructions="is it"), 2),
            (ScoreQuestion(instructions="rate", criteria=["x", "y"]), 2),
            (ScoreQuestion(instructions="rate", criteria=["x", "y"]), True),
            (ScoreQuestion(instructions="rate", criteria=["x", "y"]), "z"),
            (NumberQuestion(instructions="how much"), "1"),
            (NumberQuestion(instructions="how much"), math.nan),
            (ChoiceQuestion(instructions="t", criteria=["a"], multiple=True), "a"),
            (ChoiceQuestion(instructions="t", criteria=["a"], multiple=True), ["z"]),
        ],
    )
    async def test_impossible_label_is_refused_before_any_call(
        self, question: Question, expected: bool | int | float | str | list[str]
    ) -> None:
        """A label the question cannot produce is invalid input."""
        model = _ScriptedModel([])

        with pytest.raises(InvalidInputError, match="example 0"):
            await evaluate_decisions(
                model, _examples(question, [expected]), question="q"
            )
        assert model.calls == 0

    async def test_bad_arguments(self) -> None:
        """Empty set, unknown question and out-of-range knobs are refused."""
        model = _ScriptedModel([])
        examples = _examples(_CHOICE, ["a"])
        with pytest.raises(InvalidInputError):
            await evaluate_decisions(model, [], question="q")
        with pytest.raises(InvalidInputError):
            await evaluate_decisions(model, examples, question="other")
        with pytest.raises(InvalidInputError):
            await evaluate_decisions(model, examples, question="q", concurrency=0)
        with pytest.raises(InvalidInputError):
            await evaluate_decisions(model, examples, question="q", bins=0)
        with pytest.raises(InvalidInputError):
            await evaluate_decisions(model, examples, question="q", threshold=1.5)
        assert model.calls == 0

    async def test_repeated_level_is_refused(self) -> None:
        """A level name that appears twice cannot be told apart."""
        question = ScoreQuestion(instructions="r", criteria=["x", "x"])

        with pytest.raises(InvalidInputError, match="repeats a level"):
            await evaluate_decisions(
                _ScriptedModel([]), _examples(question, [0]), question="q"
            )

    async def test_mixed_question_shapes_are_refused(self) -> None:
        """Types and score scales must agree across examples."""
        mixed = [
            *_examples(_CHOICE, ["a"]),
            *_examples(NoulQuestion(instructions="is it"), [True]),
        ]
        scales = [
            *_examples(ScoreQuestion(instructions="r", criteria=["x", "y"]), [0]),
            *_examples(ScoreQuestion(instructions="r", criteria=["y", "x"]), [0]),
        ]
        for examples in (mixed, scales):
            with pytest.raises(InvalidInputError, match="example 1"):
                await evaluate_decisions(_ScriptedModel([]), examples, question="q")


class TestConcurrency:
    """Bounded parallel calls."""

    @pytest.mark.parametrize("limit", [1, 3])
    async def test_limit_and_order(self, limit: int) -> None:
        """Never more than ``limit`` in flight; results keep input order."""

        class _Slow:
            """Fake model."""

            running: int = 0
            peak: int = 0

            async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
                """Stand in for a backend."""
                self.running += 1
                self.peak = max(self.peak, self.running)
                index = int(str(request.state))
                await asyncio.sleep(0.001 * (10 - index))
                self.running -= 1
                raise DecisionBackendError(str(index))

        model = _Slow()

        result = await evaluate_decisions(
            model, _examples(_CHOICE, ["a"] * 10), question="q", concurrency=limit
        )

        assert model.peak == limit
        assert [error.message for error in result.errors] == [
            str(index) for index in range(10)
        ]

    async def test_cancellation_propagates(self) -> None:
        """``CancelledError`` is not recorded as a backend failure."""

        class _Cancel:
            """Fake model."""

            async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
                """Stand in for a backend."""
                raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await evaluate_decisions(_Cancel(), _examples(_CHOICE, ["a"]), question="q")
