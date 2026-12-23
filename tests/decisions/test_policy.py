"""Tests for the decision policy."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from tempest_common.errors import InvalidInputError

from tempest_agents.decisions import (
    Answer,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionBackendError,
    DecisionPolicy,
    DecisionRequest,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
    NumberAnswer,
    NumberQuestion,
    Question,
    QuestionPolicy,
    ScoreAnswer,
    ScoreQuestion,
    Verdict,
)

TEAMS: ChoiceQuestion = ChoiceQuestion(
    instructions="Which team?", criteria=["billing", "security", "sales"]
)
TAGS: ChoiceQuestion = ChoiceQuestion(
    instructions="Which tags?", criteria=["bug", "urgent", "ui"], multiple=True
)
SEVERITY: ScoreQuestion = ScoreQuestion(
    instructions="How bad?", criteria=["low", "medium", "high"]
)
SPAM: NoulQuestion = NoulQuestion(instructions="Spam?")
DEMAND: NumberQuestion = NumberQuestion(instructions="Units next week?")


def _apply(
    question: Question, answer: Answer, policy: QuestionPolicy | None = None
) -> Verdict:
    """Apply a policy to one answered question.

    Args:
        question (Question): The question.
        answer (Answer): Its answer.
        policy (QuestionPolicy | None): Rules for it, or the defaults.

    Returns:
        Verdict: The verdict.
    """
    request = DecisionRequest(state="ticket", questions={"q": question})
    response = DecisionResponse(answers={"q": answer})
    rules: dict[str, QuestionPolicy] = {} if policy is None else {"q": policy}
    return DecisionPolicy(questions=rules).apply(response, request)["q"]


def _teams(billing: float, security: float, sales: float) -> ChoiceAnswer:
    """Build a single-label team answer.

    Args:
        billing (float): Probability of billing.
        security (float): Probability of security.
        sales (float): Probability of sales.

    Returns:
        ChoiceAnswer: The answer.
    """
    probabilities = {"billing": billing, "security": security, "sales": sales}
    return ChoiceAnswer(
        choice=max(probabilities, key=probabilities.__getitem__),
        probabilities=probabilities,
    )


def test_top_option_is_the_outcome() -> None:
    answer = _teams(0.7, 0.2, 0.1)
    verdict = _apply(TEAMS, answer)
    assert verdict.question == "q"
    assert verdict.outcomes == ["billing"]
    assert verdict.review is False
    assert verdict.flagged == []
    assert verdict.answer == answer


def test_flag_below_top() -> None:
    verdict = _apply(
        TEAMS, _teams(0.7, 0.2, 0.1), QuestionPolicy(flag_at={"security": 0.2})
    )
    assert verdict.outcomes == ["billing"]
    assert verdict.flagged == ["security"]
    assert verdict.review is False


def test_flagged_is_in_probability_order() -> None:
    verdict = _apply(
        TEAMS,
        _teams(0.7, 0.1, 0.2),
        QuestionPolicy(flag_at={"security": 0.05, "sales": 0.05, "billing": 0.5}),
    )
    assert verdict.flagged == ["billing", "sales", "security"]


def test_tie_goes_to_review() -> None:
    verdict = _apply(TEAMS, _teams(0.45, 0.45, 0.1))
    assert verdict.review is True
    assert verdict.outcomes == []


@pytest.mark.parametrize(("billing", "review"), [(0.5, True), (0.6, False)])
def test_review_margin(billing: float, review: bool) -> None:
    verdict = _apply(
        TEAMS,
        _teams(billing, 0.4, 0.6 - billing),
        QuestionPolicy(review_margin=0.2),
    )
    assert verdict.review is review
    assert verdict.outcomes == ["billing"]


def test_below_threshold_goes_to_review() -> None:
    verdict = _apply(
        TEAMS, _teams(0.5, 0.3, 0.2), QuestionPolicy(thresholds={"billing": 0.6})
    )
    assert verdict.review is True
    assert verdict.outcomes == []


def test_multiple_choice_outcomes_list() -> None:
    answer = ChoiceAnswer(probabilities={"bug": 0.6, "urgent": 0.9, "ui": 0.1})
    verdict = _apply(TAGS, answer)
    assert verdict.outcomes == ["urgent", "bug"]
    assert verdict.review is False


def test_multiple_choice_thresholds_and_review_band() -> None:
    answer = ChoiceAnswer(probabilities={"bug": 0.6, "urgent": 0.9, "ui": 0.28})
    verdict = _apply(
        TAGS,
        answer,
        QuestionPolicy(thresholds={"bug": 0.7, "ui": 0.3}, review_margin=0.05),
    )
    assert verdict.outcomes == ["urgent"]
    assert verdict.review is True


@pytest.mark.parametrize(
    ("noul", "outcome", "review"),
    [
        (0.9, "true", False),
        (0.65, "false", True),
        (0.75, "true", True),
        (0.8, "true", False),
        (0.1, "false", False),
    ],
)
def test_noul_band_review(noul: float, outcome: str, review: bool) -> None:
    verdict = _apply(
        SPAM,
        NoulAnswer(noul=noul),
        QuestionPolicy(noul_threshold=0.7, noul_review_band=0.1),
    )
    assert verdict.outcomes == [outcome]
    assert verdict.review is review


def test_noul_without_band_never_reviews() -> None:
    verdict = _apply(SPAM, NoulAnswer(noul=0.5))
    assert verdict.outcomes == ["true"]
    assert verdict.review is False


def test_score_threshold_per_level() -> None:
    answer = ScoreAnswer(
        score=2, probabilities=[0.1, 0.3, 0.6], legend=["low", "medium", "high"]
    )
    accepted = _apply(SEVERITY, answer, QuestionPolicy(thresholds={"high": 0.5}))
    refused = _apply(SEVERITY, answer, QuestionPolicy(thresholds={"high": 0.7}))
    assert (accepted.outcomes, accepted.review) == (["high"], False)
    assert (refused.outcomes, refused.review) == ([], True)


def test_score_without_legend_flag_and_margin() -> None:
    answer = ScoreAnswer(score=1, probabilities=[0.1, 0.5, 0.4])
    verdict = _apply(
        SEVERITY,
        answer,
        QuestionPolicy(flag_at={"high": 0.3}, review_margin=0.2),
    )
    assert verdict.outcomes == ["medium"]
    assert verdict.flagged == ["high"]
    assert verdict.review is True


@pytest.mark.parametrize(
    ("number", "review"), [(5.0, False), (-1.0, True), (11.0, True), (10.0, False)]
)
def test_number_out_of_declared_range_review(number: float, review: bool) -> None:
    verdict = _apply(
        DEMAND,
        NumberAnswer(number=number),
        QuestionPolicy(minimum=0.0, maximum=10.0),
    )
    assert verdict.outcomes == []
    assert verdict.review is review


@pytest.mark.parametrize(("upper", "review"), [(7.0, False), (7.5, True)])
def test_number_wide_interval_review(upper: float, review: bool) -> None:
    verdict = _apply(
        DEMAND,
        NumberAnswer(number=6.0, interval=(5.0, upper)),
        QuestionPolicy(max_interval_width=2.0),
    )
    assert verdict.review is review


def test_every_question_gets_a_verdict() -> None:
    request = DecisionRequest(state="ticket", questions={"a": SPAM, "b": DEMAND})
    response = DecisionResponse(
        answers={"a": NoulAnswer(noul=0.9), "b": NumberAnswer(number=3.0)}
    )
    verdicts = DecisionPolicy().apply(response, request)
    assert list(verdicts) == ["a", "b"]


@pytest.mark.parametrize(
    ("question", "answer", "policy"),
    [
        (TEAMS, _teams(0.7, 0.2, 0.1), QuestionPolicy(flag_at={"securty": 0.2})),
        (TEAMS, _teams(0.7, 0.2, 0.1), QuestionPolicy(thresholds={"x": 0.2})),
        (
            SEVERITY,
            ScoreAnswer(score=0, probabilities=[1.0, 0.0, 0.0]),
            QuestionPolicy(thresholds={"critical": 0.2}),
        ),
        (SPAM, NoulAnswer(noul=0.9), QuestionPolicy(flag_at={"true": 0.2})),
        (DEMAND, NumberAnswer(number=1.0), QuestionPolicy(thresholds={"a": 0.2})),
    ],
)
def test_unknown_option_is_refused(
    question: Question, answer: Answer, policy: QuestionPolicy
) -> None:
    with pytest.raises(InvalidInputError):
        _apply(question, answer, policy)


@pytest.mark.parametrize(
    "answers", [{}, {"q": NoulAnswer(noul=0.5)}], ids=["missing", "wrong-type"]
)
def test_response_that_does_not_answer_the_question(
    answers: dict[str, Answer],
) -> None:
    request = DecisionRequest(state="ticket", questions={"q": TEAMS})
    with pytest.raises(DecisionBackendError, match="'q'"):
        DecisionPolicy().apply(DecisionResponse(answers=answers), request)


@pytest.mark.parametrize(
    "values",
    [
        {"review_margin": -0.1},
        {"noul_threshold": 1.5},
        {"thresholds": {"a": float("nan")}},
        {"minimum": 2.0, "maximum": 1.0},
        {"flag_above": {"a": 0.1}},
    ],
)
def test_invalid_policy_is_refused(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        QuestionPolicy.model_validate(values)


@pytest.mark.parametrize(
    ("choices", "policy"),
    [
        ([], QuestionPolicy(thresholds={"ui": 0.2}, flag_at={"ui": 0.2})),
        (["ui"], QuestionPolicy(flag_at={"ui": 0.2})),
    ],
    ids=["not-returned", "chosen-without-probability"],
)
def test_multiple_option_without_probability_goes_to_review(
    choices: list[str], policy: QuestionPolicy
) -> None:
    answer = ChoiceAnswer(choices=choices, probabilities={"bug": 0.1, "urgent": 0.9})
    verdict = _apply(TAGS, answer, policy)
    assert verdict.review is True
    assert verdict.outcomes == ["urgent"]


def test_multiple_with_no_tag_is_not_reviewed() -> None:
    answer = ChoiceAnswer(probabilities={"bug": 0.1, "urgent": 0.2, "ui": 0.1})
    verdict = _apply(TAGS, answer)
    assert (verdict.outcomes, verdict.review) == ([], False)


def test_number_without_interval_goes_to_review_when_width_is_limited() -> None:
    verdict = _apply(
        DEMAND, NumberAnswer(number=6.0), QuestionPolicy(max_interval_width=2.0)
    )
    assert verdict.review is True


def test_choice_that_is_not_the_most_probable_goes_to_review() -> None:
    answer = ChoiceAnswer(
        choice="security",
        probabilities={"billing": 0.7, "security": 0.2, "sales": 0.1},
    )
    verdict = _apply(TEAMS, answer)
    assert (verdict.outcomes, verdict.review) == (["billing"], True)


def test_score_that_is_not_the_most_probable_goes_to_review() -> None:
    answer = ScoreAnswer(score=0, probabilities=[0.2, 0.1, 0.7])
    verdict = _apply(SEVERITY, answer)
    assert (verdict.outcomes, verdict.review) == (["low"], True)


def test_score_outcome_is_the_level_of_the_question() -> None:
    answer = ScoreAnswer(score=2, probabilities=[0.1, 0.2, 0.7], legend=["a", "b", "c"])
    assert _apply(SEVERITY, answer).outcomes == ["high"]


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (SEVERITY, ScoreAnswer(score=0, probabilities=[0.6, 0.4])),
        (SEVERITY, ScoreAnswer(score=3, probabilities=[0.1, 0.1, 0.1, 0.7])),
        (
            SEVERITY,
            ScoreAnswer(score=2, probabilities=[0.1, 0.2, 0.7], legend=["low"]),
        ),
        (TEAMS, ChoiceAnswer(choice="x", probabilities={"x": 1.0})),
        (TEAMS, ChoiceAnswer(probabilities={"billing": 0.5})),
        (TAGS, ChoiceAnswer(choices=["x"], probabilities={"bug": 0.5})),
    ],
    ids=[
        "too-few-levels",
        "too-many-levels",
        "short-legend",
        "unknown-option",
        "no-choice",
        "unknown-tag",
    ],
)
def test_answer_that_does_not_match_the_question(
    question: Question, answer: Answer
) -> None:
    with pytest.raises(DecisionBackendError, match="'q'"):
        _apply(question, answer)


_CHECKED: dict[str, Question] = {
    "risk": ChoiceQuestion(instructions="Risk?", criteria=["low", "high"]),
    "grade": ScoreQuestion(instructions="Grade?", criteria=["bad", "ok", "good"]),
    "late": NoulQuestion(instructions="Late?"),
}


def test_check_accepts_rules_that_fit() -> None:
    DecisionPolicy(
        questions={
            "risk": QuestionPolicy(thresholds={"high": 0.7}, flag_at={"high": 0.3}),
            "grade": QuestionPolicy(thresholds={"good": 0.6}),
            "late": QuestionPolicy(noul_threshold=0.7),
        }
    ).check(_CHECKED)


@pytest.mark.parametrize(
    ("name", "rules", "named"),
    [
        ("rsik", QuestionPolicy(), "rsik"),
        ("risk", QuestionPolicy(thresholds={"hgih": 0.5}), "hgih"),
        ("risk", QuestionPolicy(flag_at={"medium": 0.5}), "medium"),
        ("grade", QuestionPolicy(thresholds={"great": 0.5}), "great"),
        ("late", QuestionPolicy(thresholds={"yes": 0.5}), "yes"),
    ],
)
def test_check_refuses_rules_that_never_apply(
    name: str, rules: QuestionPolicy, named: str
) -> None:
    with pytest.raises(InvalidInputError) as caught:
        DecisionPolicy(questions={name: rules}).check(_CHECKED)
    assert caught.value.code == "DECISION_POLICY"
    assert named in str(caught.value)
