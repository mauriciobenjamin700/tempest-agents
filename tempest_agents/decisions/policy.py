"""Turn the numbers of a decision model into verdicts.

A :class:`DecisionPolicy` is applied over the response of any backend. It
accepts an option only above its threshold, flags an option that is costly to
miss even when it is not the top one, and marks the ambiguous cases for a
person to review. It is pure: no I/O and no model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Self

from pydantic import ConfigDict, Field, model_validator
from tempest_common.errors import ErrorKindEnum, make_error
from tempest_common.schemas import BaseSchema

from tempest_agents.decisions.errors import DecisionBackendError
from tempest_agents.decisions.schemas import (
    Answer,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
    NumberAnswer,
    NumberQuestion,
    Question,
    ScoreAnswer,
    ScoreQuestion,
    _mismatch,
)

_SLACK: float = 1e-9
"""Absorbs float error in differences (``0.6 - 0.4`` < ``0.2``)."""

_MULTIPLE_THRESHOLD: float = 0.5
"""Cut for an option of a multi-label question without a threshold."""

_Probability = Annotated[float, Field(ge=0.0, le=1.0)]

_STRICT: ConfigDict = ConfigDict(extra="forbid", str_strip_whitespace=False)


class QuestionPolicy(BaseSchema):
    """Rules for the answer to one question.

    Attributes:
        thresholds (dict[str, float]): Minimum probability to accept an
            option of a choice, or a level of a score. An option of a
            multi-label choice without one uses ``0.5``.
        flag_at (dict[str, float]): Flag the option or level when its
            probability reaches the value, even when it is not the top one.
        review_margin (float): Review when the two highest probabilities are
            closer than this. In a multi-label choice, review when an option
            is closer than this to its threshold.
        noul_threshold (float): The answer is yes at or above it.
        noul_review_band (float): Review a yes or no closer than this to
            ``noul_threshold``; ``0`` means no band.
        max_interval_width (float | None): Review a number whose interval is
            wider than this, and a number without an interval.
        minimum (float | None): Review a number below this.
        maximum (float | None): Review a number above this.
    """

    model_config = _STRICT

    thresholds: dict[str, _Probability] = Field(default_factory=dict)
    flag_at: dict[str, _Probability] = Field(default_factory=dict)
    review_margin: _Probability = 0.0
    noul_threshold: _Probability = 0.5
    noul_review_band: _Probability = 0.0
    max_interval_width: float | None = Field(default=None, ge=0.0)
    minimum: float | None = Field(default=None, allow_inf_nan=False)
    maximum: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        """Refuse an inverted range.

        Returns:
            Self: The policy.

        Raises:
            ValueError: When ``minimum`` is above ``maximum``.
        """
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError("minimum is above maximum")
        return self


class Verdict(BaseSchema):
    """What a policy made of one answer.

    Attributes:
        question (str): Question name.
        outcomes (list[str]): Accepted options. At most one, except for a
            multi-label choice. Empty for a number, for a top option below
            its threshold, for an exact tie and for a multi-label choice where
            no option reaches its threshold (no tag applies, which alone is
            not a review).
        review (bool): Whether a person should look at it.
        flagged (list[str]): Options that reached their ``flag_at`` value,
            most probable first.
        answer (Answer): The answer the verdict came from.
    """

    model_config = _STRICT

    question: str
    outcomes: list[str] = Field(default_factory=list)
    review: bool = False
    flagged: list[str] = Field(default_factory=list)
    answer: Answer


class DecisionPolicy(BaseSchema):
    """Per-question rules applied over a decision response.

    Attributes:
        questions (dict[str, QuestionPolicy]): Rules by question name. A
            question without one uses ``QuestionPolicy()``; a name the
            request does not ask is ignored.
    """

    model_config = _STRICT

    questions: dict[str, QuestionPolicy] = Field(default_factory=dict)

    def check(self, questions: Mapping[str, Question]) -> None:
        """Refuse rules that can never apply to these questions.

        :meth:`apply` ignores a rule for a question the request does not
        ask, so a policy can be shared over a subset of questions. Call this
        where the questions are known up front (a tool, a pipeline) to catch
        a misspelled question, option or level before the first decision.

        Args:
            questions (Mapping[str, Question]): The questions the policy
                will judge, by name.

        Raises:
            InvalidInputError: With code ``DECISION_POLICY`` when a rule names
                a question that is not among ``questions``, or ``thresholds``
                or ``flag_at`` name something that is not an option or level
                of its question (or the class registered for
                ``INVALID_INPUT``).
        """
        unknown = sorted(set(self.questions) - set(questions))
        if unknown:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"the policy names questions that are not asked: {unknown}; "
                f"the questions are {sorted(questions)}",
                code="DECISION_POLICY",
            )
        for name, rules in self.questions.items():
            question = questions[name]
            options: list[str] = (
                list(question.criteria)
                if isinstance(question, ChoiceQuestion | ScoreQuestion)
                else []
            )
            _check_names(name, rules, options)

    def apply(
        self, response: DecisionResponse, request: DecisionRequest
    ) -> dict[str, Verdict]:
        """Judge every question of the request.

        Args:
            response (DecisionResponse): The answers of a backend.
            request (DecisionRequest): The request that produced them.

        Returns:
            dict[str, Verdict]: One verdict per question, by name.

        Raises:
            InvalidInputError: When ``thresholds`` or ``flag_at`` names
                something that is not an option or level of the question
                (or the class registered for ``INVALID_INPUT``).
            DecisionBackendError: When a question has no answer, or an answer
                of another type or that does not match its options or levels.
        """
        verdicts: dict[str, Verdict] = {}
        for name, question in request.questions.items():
            answer = response.answers.get(name)
            if answer is None:
                raise DecisionBackendError(f"no answer for question {name!r}")
            problem = _mismatch(question, answer)
            if problem is not None:
                raise DecisionBackendError(
                    f"invalid answer for question {name!r}: {problem}"
                )
            rules = self.questions.get(name) or QuestionPolicy()
            verdicts[name] = _judge(name, question, answer, rules)
        return verdicts


def _judge(
    name: str, question: Question, answer: Answer, rules: QuestionPolicy
) -> Verdict:
    """Apply the rules of one question to its answer.

    Args:
        name (str): Question name.
        question (Question): What was asked.
        answer (Answer): What came back.
        rules (QuestionPolicy): The rules.

    Returns:
        Verdict: The verdict.

    Raises:
        InvalidInputError: On an unknown option name (or the class registered
            for ``INVALID_INPUT``).
        DecisionBackendError: When the answer does not match the question.
    """
    if isinstance(question, ChoiceQuestion) and isinstance(answer, ChoiceAnswer):
        _check_names(name, rules, list(question.criteria))
        if question.multiple:
            return _judge_multiple(name, question, answer, rules)
        return _judge_single(name, answer, rules)
    if isinstance(question, ScoreQuestion) and isinstance(answer, ScoreAnswer):
        _check_names(name, rules, question.criteria)
        return _judge_score(name, question, answer, rules)
    if isinstance(question, NoulQuestion) and isinstance(answer, NoulAnswer):
        _check_names(name, rules, [])
        return _judge_noul(name, answer, rules)
    if isinstance(question, NumberQuestion) and isinstance(answer, NumberAnswer):
        _check_names(name, rules, [])
        return _judge_number(name, answer, rules)
    raise DecisionBackendError(
        f"the answer for question {name!r} is not a {question.type} answer"
    )


def _check_names(name: str, rules: QuestionPolicy, options: Sequence[str]) -> None:
    """Refuse a rule about something the question does not offer.

    Args:
        name (str): Question name.
        rules (QuestionPolicy): The rules.
        options (Sequence[str]): Options or levels of the question; empty for
            a yes or no and for a number.

    Raises:
        InvalidInputError: When ``thresholds`` or ``flag_at`` names another
            (or the class registered for ``INVALID_INPUT``).
    """
    unknown = sorted({*rules.thresholds, *rules.flag_at} - set(options))
    if unknown:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"the policy of question {name!r} names {unknown}, "
            f"not among its options {list(options)}",
            code="DECISION_POLICY",
        )


def _ranked(probabilities: dict[str, float]) -> list[str]:
    """Order options from the most to the least probable.

    Args:
        probabilities (dict[str, float]): Probability per option.

    Returns:
        list[str]: The options; equal ones keep their order.
    """
    return sorted(probabilities, key=probabilities.__getitem__, reverse=True)


def _flagged(probabilities: dict[str, float], rules: QuestionPolicy) -> list[str]:
    """List the options that reached their ``flag_at`` value.

    Args:
        probabilities (dict[str, float]): Probability per option.
        rules (QuestionPolicy): The rules.

    Returns:
        list[str]: The flagged options, most probable first.
    """
    return [
        option
        for option in _ranked(probabilities)
        if option in rules.flag_at and probabilities[option] >= rules.flag_at[option]
    ]


def _closeness(
    probabilities: dict[str, float], rules: QuestionPolicy
) -> tuple[bool, bool]:
    """Compare the two highest probabilities.

    Args:
        probabilities (dict[str, float]): Probability per option.
        rules (QuestionPolicy): The rules.

    Returns:
        tuple[bool, bool]: Whether they are tied, and whether they are closer
        than ``review_margin``.
    """
    top = sorted(probabilities.values(), reverse=True)[:2]
    if len(top) < 2:
        return False, False
    gap = top[0] - top[1]
    return gap <= _SLACK, gap < rules.review_margin - _SLACK


def _is_argmax(probability: float, probabilities: dict[str, float]) -> bool:
    """Say whether a probability is the highest of the distribution.

    Args:
        probability (float): The probability of what the model picked.
        probabilities (dict[str, float]): Probability per option.

    Returns:
        bool: Whether no option is more probable.
    """
    return probability >= max(probabilities.values()) - _SLACK


def _judge_single(name: str, answer: ChoiceAnswer, rules: QuestionPolicy) -> Verdict:
    """Judge a single-label choice.

    The top option is the most probable one. An exact tie accepts neither, and
    a ``choice`` that is not the most probable goes to review.

    Args:
        name (str): Question name.
        answer (ChoiceAnswer): The answer.
        rules (QuestionPolicy): The rules.

    Returns:
        Verdict: The verdict.
    """
    probabilities = answer.probabilities
    top = _ranked(probabilities)[0]
    tied, close = _closeness(probabilities, rules)
    below = probabilities[top] < rules.thresholds.get(top, 0.0)
    disagrees = answer.choice is not None and not _is_argmax(
        probabilities[answer.choice], probabilities
    )
    return Verdict(
        question=name,
        outcomes=[] if tied or below else [top],
        review=tied or close or below or disagrees,
        flagged=_flagged(probabilities, rules),
        answer=answer,
    )


def _judge_multiple(
    name: str, question: ChoiceQuestion, answer: ChoiceAnswer, rules: QuestionPolicy
) -> Verdict:
    """Judge a multi-label choice.

    An option without a probability cannot be judged, so it goes to review.

    Args:
        name (str): Question name.
        question (ChoiceQuestion): The question.
        answer (ChoiceAnswer): The answer.
        rules (QuestionPolicy): The rules.

    Returns:
        Verdict: The verdict.
    """
    probabilities = answer.probabilities
    cuts = {
        option: rules.thresholds.get(option, _MULTIPLE_THRESHOLD)
        for option in probabilities
    }
    unjudged = {*question.criteria, *answer.choices} - set(probabilities)
    return Verdict(
        question=name,
        outcomes=[
            option
            for option in _ranked(probabilities)
            if probabilities[option] >= cuts[option]
        ],
        review=bool(unjudged)
        or any(
            abs(probabilities[option] - cuts[option]) < rules.review_margin - _SLACK
            for option in probabilities
        ),
        flagged=_flagged(probabilities, rules),
        answer=answer,
    )


def _judge_score(
    name: str, question: ScoreQuestion, answer: ScoreAnswer, rules: QuestionPolicy
) -> Verdict:
    """Judge a level on an ordered scale.

    The level is the one the model answered, named as in the question, which
    is also what ``thresholds`` and ``flag_at`` use. A level that is not the
    most probable goes to review.

    Args:
        name (str): Question name.
        question (ScoreQuestion): The question.
        answer (ScoreAnswer): The answer.
        rules (QuestionPolicy): The rules.

    Returns:
        Verdict: The verdict.
    """
    probabilities = dict(zip(question.criteria, answer.probabilities, strict=True))
    level = question.criteria[answer.score]
    tied, close = _closeness(probabilities, rules)
    below = probabilities[level] < rules.thresholds.get(level, 0.0)
    disagrees = not _is_argmax(probabilities[level], probabilities)
    return Verdict(
        question=name,
        outcomes=[] if tied or below else [level],
        review=tied or close or below or disagrees,
        flagged=_flagged(probabilities, rules),
        answer=answer,
    )


def _judge_noul(name: str, answer: NoulAnswer, rules: QuestionPolicy) -> Verdict:
    """Judge a yes or no.

    Args:
        name (str): Question name.
        answer (NoulAnswer): The answer.
        rules (QuestionPolicy): The rules.

    Returns:
        Verdict: The verdict, with ``"true"`` or ``"false"`` as outcome.
    """
    distance = abs(answer.noul - rules.noul_threshold)
    return Verdict(
        question=name,
        outcomes=["true" if answer.noul >= rules.noul_threshold else "false"],
        review=distance < rules.noul_review_band - _SLACK,
        answer=answer,
    )


def _judge_number(name: str, answer: NumberAnswer, rules: QuestionPolicy) -> Verdict:
    """Judge an estimate.

    A number is not an option, so there is no outcome: only the declared
    range and the interval width send it to review.

    Args:
        name (str): Question name.
        answer (NumberAnswer): The answer.
        rules (QuestionPolicy): The rules.

    Returns:
        Verdict: The verdict.
    """
    below = rules.minimum is not None and answer.number < rules.minimum
    above = rules.maximum is not None and answer.number > rules.maximum
    wide = rules.max_interval_width is not None and (
        answer.interval is None
        or answer.interval[1] - answer.interval[0] > rules.max_interval_width + _SLACK
    )
    return Verdict(question=name, review=below or above or wide, answer=answer)
