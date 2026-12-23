---
description: "Receita: triagem de chamados com um modelo de decisão por HTTP — fila, sim/não, urgência, política com revisão humana e o modelo como ferramenta do agente."
---

# Triagem de chamados

Um chamado chega em texto livre. Três perguntas decidem o que fazer com ele:
**qual time** atende (escolha), **se há comprovante** (sim/não) e **quão
urgente** é (score de três níveis). A política transforma as respostas em um
próximo passo, e o que ela não consegue julgar vai para uma pessoa.

O modelo fica atrás de um servidor `POST /v1/systemone`
([Texto por HTTP](../decisions.md#texto-por-http)), extra `[decision-http]`.
Para a receita rodar sem servidor, um `httpx.MockTransport` devolve as
respostas que o `vllm-sr/Decision-2.0-Kai-0.6B` deu para este mesmo chamado na
[medição em CPU](../decisions.md#modelo-local-do-hub-transformers), gravadas.
Repare na urgência: ela vem no formato dos modelos Decision 2.0, com o nível
esperado em `score` e as probabilidades num objeto com chaves `"0"`..`"2"`.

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

O que aconteceu:

- `route` deu `"returns"` com 96%, longe da segunda opção: aceito sem
  revisão (`review_margin=0.2`).
- `receipt` deu 0,9158, fora da faixa de dúvida de 0,3 a 0,7: `"true"`.
- `urgency` tem "Today" como nível mais provável (64%), mas abaixo do limiar
  de 0,7: nada aceito e **revisão**. Ao mesmo tempo, "Today" passou o
  `flag_at` de 0,5 e saiu em `flagged`.
- `next_step` olha `review` primeiro. A política **não** junta flag e
  revisão por você: se um chamado sinalizado tem de acordar o plantão mesmo
  quando está em revisão, essa ordem é decisão do seu código.

`POLICY.check(QUESTIONS)` roda antes de qualquer chamado: uma regra para
`"urgencia"` ou para um nível `"today"` seria recusada ali com
`DECISION_POLICY`, em vez de nunca disparar.

## Dentro de um agente

Para um agente de atendimento decidir sozinho quando triar, o mesmo modelo
vira ferramenta com as mesmas perguntas e a mesma política:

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

!!! note "Por que este bloco não roda na suíte"
    Ele fala com um servidor de verdade. O mesmo `decision_tool` com um
    modelo em memória roda em
    [Como ferramenta de agente](../decisions.md#como-ferramenta-de-agente).

O LLM manda só `{"state": "<texto do chamado>"}` e lê de volta, por
pergunta, a resposta, o veredito e a explicação. Se o servidor cair, o LLM lê
`"the decision model failed; try again later"` — o texto da falha, que pode
trazer endereço interno, fica no log.

## Antes de ligar em produção

Meça o modelo nos seus chamados com
[`evaluate_decisions`](../decisions.md#avaliacao-meca-antes-de-confiar), uma
pergunta por vez — `question="urgency"` devolve um `ScoreEvaluation`, com
`within_one_accuracy` (errar por um nível) ao lado da acurácia. Os limiares
da política saem dessa medição, não do chute.

## Recapitulando

- Três perguntas tipadas sobre o mesmo texto, um pedido só.
- A política aceita, manda para revisão e sinaliza; quem combina
  sinalização e revisão é o seu código.
- `decision_tool` leva as mesmas perguntas e a mesma política para um
  agente, sem mostrar ao LLM o erro de terceiro.
