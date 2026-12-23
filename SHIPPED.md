# SHIPPED.md — o que o tempest-agents já cobre

Inventário do que está entregue, por assunto, para não re-planejar trabalho
pronto. Entrega nova escreve a entrada aqui, na mesma PR. O histórico por
versão está em [`CHANGELOG.md`](CHANGELOG.md); o que veio do
`tempest-fastapi-sdk` (agentes, RAG, provedores, genai, áudio) está na tabela
"What is in it" do [`README.md`](README.md) e em
[`docs/from-sdk.md`](docs/from-sdk.md).

## Modelos de decisão — `tempest_agents.decisions`

Estado e perguntas nomeadas entram, números saem. Guia:
[`docs/decisions.md`](docs/decisions.md); receitas
[`docs/recipes/ticket-triage.md`](docs/recipes/ticket-triage.md) e
[`docs/recipes/visual-inspection.md`](docs/recipes/visual-inspection.md).

- **Contrato e formato**: `DecisionModel.decide`, `DecisionRequest`
  (`to_wire()`), `DecisionResponse.from_wire` (confere resposta × pergunta),
  as quatro perguntas (`choice`, `noul`, `score`, `number`) e respostas, o
  formato de score dos modelos Decision 2.0 (`ScoreAnswer.expected`).
  `DecisionBackendError` para falha de backend; entrada inválida por
  `make_error(INVALID_INPUT)`.
- **Backends**: `SystemOneHTTPDecisionModel` (`[decision-http]`),
  `JudgeDecisionModel` (sem extra), `TransformersDecisionModel`
  (`[decision-local]`: commit fixado, `auto_map` do mesmo repositório, sem
  pickle, commit servido conferido; sem modo offline),
  `TabularDecisionModel` + `TabularManifest` + `write_decision_manifest` +
  `decision_model_sha256` (`[decision-tabular]`: ONNX de scikit-learn e
  boosting, rótulos por posição, `expected_sha256`, explicação por valor
  típico), `VisionDecisionModel`/`DetectionDecisionModel`
  (`[decision-vision]`, uma imagem por pedido).
- **Política**: `DecisionPolicy`, `QuestionPolicy`, `Verdict`,
  `DecisionPolicy.check`. Flag não implica revisão.
- **Avaliação**: `evaluate_decisions` e os quatro resultados por tipo,
  com calibração.
- **Agente**: `decision_tool` (visão pelo nome de um artefato),
  `explain_decision`, `build_explanation_prompt`, `DEFAULT_AUDIENCE`.
- **Medido**: `vllm-sr/Decision-2.0-Kai-0.6B` no commit
  `cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b`, em CPU — números e escopo em
  [`docs/decisions.md`](docs/decisions.md#modelo-local-do-hub-transformers);
  teste opt-in `pytest -m real_model tests/decisions/test_local_real.py`.

Fora, por ora: modelo de decisão por trás de router HTTP ou admin (borda do
`tempest-fastapi-sdk`), carga offline do `TransformersDecisionModel`, e
intervalo na resposta de regressão tabular.
