"""Opt-in run of a real Hub decision model through transformers.

Downloads ``vllm-sr/Decision-2.0-Kai-0.6B`` (about 1.5 GB) at a reviewed
commit and runs it on the CPU. Not in the default suite:
``uv run pytest -m real_model tests/decisions/test_local_real.py -q``.
"""

from __future__ import annotations

import pytest

from tempest_agents.decisions import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    TransformersDecisionModel,
)

pytestmark = pytest.mark.real_model

REPO: str = "vllm-sr/Decision-2.0-Kai-0.6B"
REVIEWED_COMMIT: str = "cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b"
STATE: str = (
    "The order arrived damaged yesterday. The customer has a receipt and asks "
    "for a replacement today."
)


async def test_kai_answers_choice_and_noul() -> None:
    model = TransformersDecisionModel.from_pretrained(REPO, revision=REVIEWED_COMMIT)
    request = DecisionRequest(
        state=STATE,
        questions={
            "route": ChoiceQuestion(
                instructions="Which team should handle this request?",
                criteria={
                    "returns": "Refunds, replacements and damaged deliveries",
                    "billing": "Payments, invoices and charges",
                    "technical": "Product setup and faults",
                },
            ),
            "receipt": NoulQuestion(instructions="Does the customer have a receipt?"),
        },
    )
    response = await model.decide(request)
    route = response.answers["route"]
    receipt = response.answers["receipt"]
    assert isinstance(route, ChoiceAnswer)
    assert route.choice == "returns"
    assert isinstance(receipt, NoulAnswer)
    assert receipt.noul > 0.5
    assert response.model == "Decision-2.0-Kai-0.6B"


async def test_kai_score_answer_parses() -> None:
    """Kai sends the expected level and per-level objects; both are read."""
    model = TransformersDecisionModel.from_pretrained(REPO, revision=REVIEWED_COMMIT)
    request = DecisionRequest(
        state=STATE,
        questions={
            "urgency": ScoreQuestion(
                instructions="How urgent is this request?",
                criteria=["Routine", "Soon", "Today"],
            )
        },
    )
    response = await model.decide(request)
    urgency = response.answers["urgency"]
    assert isinstance(urgency, ScoreAnswer)
    assert urgency.score == 2
    assert urgency.expected is not None
    assert 1.0 < urgency.expected < 2.0
    assert urgency.legend == ["Routine", "Soon", "Today"]
