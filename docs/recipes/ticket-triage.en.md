---
description: "Recipe: ticket triage with a decision model over HTTP — queue, yes/no, urgency, a policy with human review and the model as an agent tool."
---

# Ticket triage

A ticket arrives as free text. Three questions decide what to do with it:
**which team** handles it (choice), **whether there is proof of purchase**
(yes/no) and **how urgent** it is (a three-level score). The policy turns the
answers into a next step, and what it cannot judge goes to a person.

The model sits behind a `POST /v1/systemone` server
([Text over HTTP](../decisions.md#text-over-http)), extra `[decision-http]`.
So the recipe runs without a server, an `httpx.MockTransport` returns the
answers `vllm-sr/Decision-2.0-Kai-0.6B` gave for this same ticket in the
[CPU measurement](../decisions.md#a-local-hub-model-transformers), recorded.
Look at the urgency: it comes in the Decision 2.0 shape, with the expected
level in `score` and the probabilities in an object keyed `"0"`..`"2"`.

```python
import asyncio

import httpx
from pydantic import JsonValue

from tempest_agents.decisions import (
    ChoiceQuestion,
    DecisionPolicy,
    DecisionRequest,
    NoulQuestion,
    Question,
    QuestionPolicy,
    ScoreAnswer,
    ScoreQuestion,
    SystemOneHTTPDecisionModel,
    Verdict,
)

KAI_ANSWERS: dict[str, JsonValue] = {
    "route": {
        "choice": "returns",
        "probabilities": {"returns": 0.9621, "billing": 0.0135, "technical": 0.0243},
        "confidence": 0.8309,
    },
    "receipt": {"noul": 0.9158},
    "urgency": {
        "score": 1.4751535558315803,
        "probabilities": {"0": 0.1642, "1": 0.1964, "2": 0.6394},
        "confidence": 0.1787,
        "legend": {"0": "Routine", "1": "Soon", "2": "Today"},
    },
}

QUESTIONS: dict[str, Question] = {
    "route": ChoiceQuestion(
        instructions="Which team should handle this request?",
        criteria={
            "returns": "Refunds, replacements and damaged deliveries",
            "billing": "Payments, invoices and charges",
            "technical": "Product setup and faults",
        },
    ),
    "receipt": NoulQuestion(instructions="Does the customer have a receipt?"),
    "urgency": ScoreQuestion(
        instructions="How urgent is this request?",
        criteria=["Routine", "Soon", "Today"],
    ),
}

POLICY = DecisionPolicy(
    questions={
        "route": QuestionPolicy(review_margin=0.2),
        "receipt": QuestionPolicy(noul_review_band=0.2),
        "urgency": QuestionPolicy(thresholds={"Today": 0.7}, flag_at={"Today": 0.5}),
    }
)


def next_step(verdicts: dict[str, Verdict]) -> str:
    if any(verdict.review for verdict in verdicts.values()):
        return "human-review"
    if "Today" in verdicts["urgency"].flagged:
        return "on-call"
    return f"queue:{verdicts['route'].outcomes[0]}"


def recorded_server(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"answers": KAI_ANSWERS})


async def main() -> None:
    POLICY.check(QUESTIONS)
    client = httpx.AsyncClient(transport=httpx.MockTransport(recorded_server))
    async with SystemOneHTTPDecisionModel("http://decider:8000", client=client) as model:
        request = DecisionRequest(
            state=(
                "The order arrived damaged yesterday. The customer has a receipt "
                "and asks for a replacement today."
            ),
            questions=QUESTIONS,
        )
        response = await model.decide(request)
        urgency = response.answers["urgency"]
        assert isinstance(urgency, ScoreAnswer)
        print(urgency.score, urgency.legend[urgency.score], urgency.expected)  # 2 Today 1.4751535558315803
        verdicts = POLICY.apply(response, request)
        for name, verdict in verdicts.items():
            print(name, verdict.outcomes, verdict.review, verdict.flagged)
        print(next_step(verdicts))  # human-review
    await client.aclose()


asyncio.run(main())
```

```text
2 Today 1.4751535558315803
route ['returns'] False []
receipt ['true'] False []
urgency [] True ['Today']
human-review
```

What happened:

- `route` gave `"returns"` at 96%, far from the second option: accepted
  without review (`review_margin=0.2`).
- `receipt` gave 0.9158, outside the 0.3 to 0.7 doubt band: `"true"`.
- `urgency` has "Today" as the most probable level (64%), but below the 0.7
  threshold: nothing accepted, and **review**. At the same time, "Today"
  reached the 0.5 `flag_at` and is in `flagged`.
- `next_step` looks at `review` first. The policy does **not** combine flag
  and review for you: if a flagged ticket has to page on-call even while it is
  in review, that order is your code's decision.

`POLICY.check(QUESTIONS)` runs before any ticket: a rule for `"urgnecy"` or
for a `"today"` level would be refused there with `DECISION_POLICY`, instead
of never firing.

## Inside an agent

For a support agent to decide by itself when to triage, the same model
becomes a tool with the same questions and the same policy:

```python
# docs-example: skip (needs a running /v1/systemone server)
from tempest_agents.agents import Agent
from tempest_agents.decisions import SystemOneHTTPDecisionModel, decision_tool

model = SystemOneHTTPDecisionModel("http://decider:8000", api_key=DECIDER_KEY)
triage = decision_tool(
    model,
    name="triage_ticket",
    description="Route a support ticket and rate its urgency.",
    questions=QUESTIONS,
    policy=POLICY,
)
agent = Agent(generator, tools=[triage])
```

!!! note "Why this block does not run in the suite"
    It talks to a real server. The same `decision_tool` over an in-memory
    model runs in [As an agent tool](../decisions.md#as-an-agent-tool).

The LLM sends only `{"state": "<ticket text>"}` and reads back, per
question, the answer, the verdict and the explanation. If the server goes
down, the LLM reads `"the decision model failed; try again later"` — the
failure text, which can carry an internal address, stays in the log.

## Before going to production

Measure the model on your tickets with
[`evaluate_decisions`](../decisions.md#evaluation-measure-before-you-trust),
one question at a time — `question="urgency"` returns a `ScoreEvaluation`,
with `within_one_accuracy` (off by one level) next to the accuracy. The policy
thresholds come out of that measurement, not out of a guess.

## Recap

- Three typed questions about the same text, in one request.
- The policy accepts, sends to review and flags; combining flags and review
  is your code's job.
- `decision_tool` takes the same questions and policy to an agent, without
  showing third-party errors to the LLM.
