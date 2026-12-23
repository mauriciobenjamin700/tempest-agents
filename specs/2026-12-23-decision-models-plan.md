# Decision models Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `tempest_agents.decisions`: one `DecisionModel` contract (system-one wire format) with text (HTTP, transformers, judge adapter), tabular (ONNX + manifest + per-feature explanation) and vision (ort-vision-sdk) backends, a decision policy, evaluation, and agent delivery (tool + explain pipeline).

**Architecture:** Pydantic schemas mirror the system-one JSON (`state` + `questions` → `answers`). Every backend implements `async decide(request) -> DecisionResponse`. Policy, evaluation, tool and explanation consume only the contract, so they work over any backend.

**Tech Stack:** Python 3.12+, Pydantic v2 (`tempest_common.schemas.BaseSchema`), httpx, transformers/torch/huggingface-hub, ort-vision-sdk (`OrtSession`, `Classifier`, `Detector`), onnx, skl2onnx + scikit-learn (dev only).

**Spec:** `specs/2026-12-23-decision-models-design.md`

## Global Constraints

- Work in worktree `../tempest-agents-decisions`, branch `feat/decision-models`.
- No import of fastapi/starlette/sqlalchemy/alembic, even transitively (`tests/test_no_framework_import_guard.py`).
- `tempest_agents/decisions/__init__.py` is lazy: `_LAZY_ATTRIBUTES` + `load_lazy_attribute`, `TYPE_CHECKING` re-exports with `from x import Y as Y`, `__all__` (`tests/test_lazy_init_guard.py`, `tests/test_reexport_guard.py`).
- Every optional dependency is imported inside the function that uses it.
- Extras: `decision-http = ["httpx>=0.28.1"]`, `decision-local` (transformers, torch, huggingface-hub; floors measured at implementation), `decision-tabular` (ort-vision-sdk, onnx), `decision-vision` (ort-vision-sdk). Floors: the version measured working, checked on floor and lock.
- Input errors: `make_error(ErrorKindEnum.INVALID_INPUT, message, code=...)` from `tempest_common.errors`. Backend/transport failure: new `DecisionBackendError(Exception)` in `decisions/errors.py` (same pattern as `AgentToolError`).
- No public `-> Any` and no bare `Any` parameter; JSON values use `JsonValue`.
- Double quotes, full typing, Google docstrings in English, no inline comments, files < 1000 lines.
- Pickle/joblib never loaded. `trust_remote_code=True` only with a 40-hex commit `revision` and no cross-repo `auto_map`.
- Docs: `docs/decisions.md` + `docs/decisions.en.md`, both `nav:` (alphabetical), examples executed by `tests/test_docs_examples_guard.py`. No behavior claim in docs without the test/command that produced it.
- Version 0.4.0 entry in CHANGELOG, `SHIPPED.md`, README extras table.
- Done = `make check` green, PR opened. Merge/release only on user's answer.

## Review Focus

1. Tabular request with a missing, extra or wrongly-typed feature, or an unknown category → 422-style `INVALID_INPUT` naming the feature, never an ONNX runtime crash. Test in Task 4.
2. Probabilities that do not sum to 1 or contain NaN coming from a backend (HTTP or judge) → `DecisionBackendError`, not a silent verdict. Test in Task 2 (validation on `ChoiceAnswer`).
3. Policy tie between the two top options with `review_margin=0` → `review=True`, not an arbitrary pick. Test in Task 6.
4. Request question type the backend cannot answer (e.g. `score` sent to a tabular classifier) → `INVALID_INPUT`. Tests in Tasks 4 and 5.
5. HTTP server returning 2xx with a body missing an asked question → `DecisionBackendError` naming the question. Test in Task 3.

---

### Task 1: Schemas and contract

**Files:**
- Create: `tempest_agents/decisions/__init__.py`, `decisions/schemas.py`, `decisions/protocols.py`, `decisions/errors.py`
- Modify: `tempest_agents/__init__.py` only if lazy registry requires it
- Test: `tests/decisions/test_schemas.py`

**Interfaces:**
- Produces: `ChoiceQuestion(instructions: str, criteria: dict[str, str] | list[str], multiple: bool = False)`, `NoulQuestion(instructions: str, criteria: NoulCriteria | None = None)`, `NoulCriteria(true: str, false: str)` (wire keys `"true"`/`"false"` via `validation_alias`+`serialization_alias`), `ScoreQuestion(instructions: str, criteria: list[str])` (2..10), `NumberQuestion(instructions: str, unit: str | None = None)`; `Question` = discriminated union on `type` (`"choice"|"noul"|"score"|"number"`).
- `DecisionRequest(state: str | dict[str, JsonValue], questions: dict[str, Question], media: list[ImageSource])`; `DecisionRequest.to_wire() -> dict[str, JsonValue]` (media → `{"type": "image", "url": "data:<mime>;base64,..."}`, omitted when empty).
- `ChoiceAnswer(choice: str | None, choices: list[str], probabilities: dict[str, float], confidence: float | None, explanation: DecisionExplanation | None)`, `NoulAnswer(noul: float, ...)`, `ScoreAnswer(score: int, probabilities: list[float], confidence: float | None, legend: list[str], ...)`, `NumberAnswer(number: float, interval: tuple[float, float] | None, ...)`; `Answer` union.
- `FeatureEffect(feature: str, typical: JsonValue, prediction_at_typical: float, delta: float)`, `DecisionExplanation(method: Literal["typical_value"], effects: list[FeatureEffect], note: str)`.
- `DecisionUsage(input_tokens: int | None, output_tokens: int | None)`, `DecisionResponse(answers: dict[str, Answer], usage: DecisionUsage | None, model: str | None)`; `DecisionResponse.from_wire(payload: dict[str, JsonValue], request: DecisionRequest) -> DecisionResponse` (answer type picked by the request's question type).
- `class DecisionModel(Protocol): async def decide(self, request: DecisionRequest, /) -> DecisionResponse`.
- `class DecisionBackendError(Exception)`.

- [ ] **Step 1: failing tests** — `test_request_matches_card_wire` (the three-question JSON from the spec round-trips byte-equal after `json.loads`), `test_response_from_wire_types_each_answer`, `test_media_serializes_as_data_url` (PNG bytes → `data:image/png;base64,`), `test_media_absent_when_empty`, `test_score_needs_two_to_ten_levels`, `test_probabilities_must_be_finite_and_sum_to_one` (tolerance 1e-3; NaN and 0.5+0.2 rejected), `test_from_wire_rejects_missing_question`.
- [ ] **Step 2: run** `uv run pytest tests/decisions/test_schemas.py -q` → FAIL (import error).
- [ ] **Step 3: implement** the types above; lazy `__init__` listing every public name.
- [ ] **Step 4: run** same command → PASS; `uv run pytest tests/test_lazy_init_guard.py tests/test_reexport_guard.py tests/test_public_any_param_guard.py tests/test_public_any_return_guard.py -q` → PASS.
- [ ] **Step 5: commit** `feat: contrato DecisionModel e tipos no formato system-one`.

### Task 2: Judge adapter (text path 3)

**Files:** Create `decisions/judge.py`; Test `tests/decisions/test_judge.py`

**Interfaces:**
- Consumes: Task 1 types.
- Produces: `SystemOneJudge` Protocol (either `system_one(self, state, questions, /)` or `judge(self, request, /)` returning a mapping), `JudgeDecisionModel(judge: SystemOneJudge)` implementing `DecisionModel`; calls in `asyncio.to_thread`.

- [ ] **Step 1: failing tests** — fake object with `system_one` and fake with `judge` both produce the same `DecisionResponse`; `test_invalid_probabilities_raise_backend_error`; `test_judge_exception_wrapped_in_backend_error`.
- [ ] **Step 2: run** `uv run pytest tests/decisions/test_judge.py -q` → FAIL.
- [ ] **Step 3: implement** dispatch on `hasattr(judge, "system_one")`, else `judge`; parse with `DecisionResponse.from_wire`.
- [ ] **Step 4: run** → PASS.
- [ ] **Step 5: commit** `feat: adaptador de juiz system-one para decision models`.

### Task 3: HTTP backend (text path 1)

**Files:** Create `decisions/http.py`; Modify `pyproject.toml` (extra `decision-http`); Test `tests/decisions/test_http.py`

**Interfaces:**
- Produces: `SystemOneHTTPDecisionModel(base_url: str, *, model: str | None = None, path: str = "/v1/systemone", api_key: str | None = None, timeout: float = 30.0, client: httpx.AsyncClient | None = None)` + `aclose()` and async context manager.

- [ ] **Step 1: failing tests** (`httpx.MockTransport`) — payload equals `request.to_wire()` plus top-level `model`; `Authorization: Bearer k` only when `api_key`; `test_non_2xx_raises_backend_error_with_truncated_body` (body > 500 chars truncated); `test_missing_question_in_answers_raises`; `test_usage_absent_is_none`.
- [ ] **Step 2: run** → FAIL.
- [ ] **Step 3: implement** with httpx imported inside `__init__`/method; one retry on connect error only.
- [ ] **Step 4: run** → PASS.
- [ ] **Step 5: commit** `feat: backend HTTP /v1/systemone para decision models`.

### Task 4: Tabular backend + manifest + explanation

**Files:** Create `decisions/tabular/manifest.py`, `decisions/tabular/model.py`, `decisions/tabular/explain.py`; Modify `pyproject.toml` (extra `decision-tabular`, dev deps `scikit-learn`, `skl2onnx`, `lightgbm` or sklearn `HistGradientBoosting*`); Test `tests/decisions/tabular/` with fixtures building tiny ONNX models in `conftest.py`.

**Interfaces:**
- Produces: `FeatureSpec(name, type: Literal["number","integer","boolean","category"], description: str, unit: str | None, categories: list[str], typical: JsonValue | None, minimum: float | None, maximum: float | None)`; `TabularManifest(schema_version: int = 1, task: Literal["classification","regression"], question: str, instructions: str, features: list[FeatureSpec], labels: list[str], unit: str | None, input_layout: Literal["matrix","columns"], outputs: dict[str, str], model_sha256: str)`; `MANIFEST_METADATA_KEY = "tempest.decision.manifest"`; `write_decision_manifest(onnx_path: Path, manifest: TabularManifest) -> None`; `TabularManifest.features_schema() -> dict[str, JsonValue]` (JSON Schema).
- `TabularDecisionModel.load(onnx_path: Path, *, manifest_path: Path | None = None, providers: list[ProviderSpec] | None = None) -> TabularDecisionModel`; `.manifest`; `async decide(request)`; `async predict(features: Mapping[str, JsonValue]) -> ChoiceAnswer | NumberAnswer`.
- `explain_by_typical_values(...)` internal; effects sorted by `abs(delta)` desc; one batched run of `k+1` rows.

- [ ] **Step 1: failing tests** — logistic regression (stock up/down) in `matrix` layout and a pipeline with `ColumnTransformer` (category + number) in `columns` layout both return `ChoiceAnswer` whose probabilities equal sklearn `predict_proba` within 1e-5; regression returns `NumberAnswer` equal to `predict` within 1e-4; `test_embedded_and_sidecar_manifest_load`; `test_divergent_manifests_refused`; `test_wrong_sha_refused_before_session`; `test_explanation_matches_manual_recompute` (set each feature to typical, call sklearn, compare delta 1e-5); `test_no_typical_means_no_explanation`; Review Focus 1: `test_missing_feature_invalid_input`, `test_extra_feature_invalid_input`, `test_unknown_category_invalid_input`, `test_out_of_range_invalid_input`; Review Focus 4: `test_score_question_refused`.
- [ ] **Step 2: run** `uv run pytest tests/decisions/tabular -q` → FAIL.
- [ ] **Step 3: implement** via `ort_vision_sdk.OrtSession`; ZipMap output handled (list of dicts) and disabled form; sha256 streamed before session open.
- [ ] **Step 4: run** → PASS.
- [ ] **Step 5: commit** `feat: decision model tabular sobre ONNX com manifesto e explicação`.

### Task 5: Vision backends

**Files:** Create `decisions/vision.py`; Modify `pyproject.toml` (extra `decision-vision`); Test `tests/decisions/test_vision.py`

**Interfaces:**
- Produces: `VisionDecisionModel(classifier: Classifier, *, question: str, instructions: str)`; `DetectionQuestion(label: str, min_confidence: float = 0.25, instructions: str)`; `DetectionDecisionModel(detector: Detector, *, questions: dict[str, DetectionQuestion])`.

- [ ] **Step 1: failing tests** (ort-vision `backend=` fake) — classifier probabilities become `ChoiceAnswer.probabilities` keyed by label; detection max confidence per label → `NoulAnswer`, `0.0` when absent; `test_requires_exactly_one_image`; `test_question_mismatch_invalid_input`.
- [ ] **Step 2: run** → FAIL. **Step 3: implement** using `async_predict`. **Step 4: run** → PASS.
- [ ] **Step 5: commit** `feat: decision models de visão sobre o ort-vision-sdk`.

### Task 6: Policy

**Files:** Create `decisions/policy.py`; Test `tests/decisions/test_policy.py`

**Interfaces:**
- Produces: `QuestionPolicy(thresholds: dict[str, float], flag_at: dict[str, float], review_margin: float = 0.0, noul_threshold: float = 0.5, noul_review_band: float = 0.0, max_interval_width: float | None = None)`; `DecisionPolicy(questions: dict[str, QuestionPolicy])`; `Verdict(question: str, outcomes: list[str], review: bool, flagged: list[str], answer: Answer)`; `DecisionPolicy.apply(response: DecisionResponse, request: DecisionRequest) -> dict[str, Verdict]`.

- [ ] **Step 1: failing tests** — `test_flag_below_top` (security 0.2 flagged while billing wins); `test_tie_goes_to_review` (Review Focus 3); `test_below_threshold_goes_to_review`; `test_multiple_choice_outcomes_list`; `test_noul_band_review`; `test_number_out_of_declared_range_review`; `test_score_threshold_per_level`.
- [ ] **Step 2–4:** run FAIL → implement → PASS.
- [ ] **Step 5: commit** `feat: política de decisão com limiar, custo assimétrico e revisão`.

### Task 7: Evaluation

**Files:** Create `decisions/evaluation.py`; Test `tests/decisions/test_evaluation.py`

**Interfaces:**
- Produces: `LabeledDecision(request: DecisionRequest, expected: str | float | int)`; `ClassificationEvaluation(n, accuracy, confusion: dict[str, dict[str, int]], precision: dict[str, float], recall: dict[str, float], calibration_bins: list[CalibrationBin], expected_calibration_error)`; `ScoreEvaluation(ClassificationEvaluation + within_one_accuracy, mean_absolute_level_error)`; `RegressionEvaluation(n, mae, rmse, interval_coverage: float | None)`; `async evaluate_decisions(model: DecisionModel, examples: Sequence[LabeledDecision], *, question: str, bins: int = 10) -> ClassificationEvaluation | ScoreEvaluation | RegressionEvaluation`.

- [ ] **Step 1: failing tests** with a scripted fake model: exact numbers for a 10-example set per type; empty class has `recall` absent not ZeroDivision; ECE of a perfectly calibrated toy set is 0.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: commit** `feat: avaliação de decision models por tipo de pergunta`.

### Task 8: Agent delivery (tool + explain pipeline)

**Files:** Create `decisions/agent.py`; Test `tests/decisions/test_agent.py`

**Interfaces:**
- Consumes: `AgentTool(name, description, parameters, handler)` from `tempest_agents.agents.tools`; `ChatBackend` from `tempest_agents.agents.protocols`; `ScriptedBackend` from `tempest_agents.agents.testing` (tests).
- Produces: `decision_tool(model: DecisionModel, *, name: str, description: str, questions: dict[str, Question] | None = None, policy: DecisionPolicy | None = None) -> AgentTool`; `async explain_decision(generator: ChatBackend, request: DecisionRequest, response: DecisionResponse, *, verdicts: Mapping[str, Verdict] | None = None, audience: str = "the person using the system", language: str = "pt-BR") -> str`; `build_explanation_prompt(...) -> list[ChatMessage]` (public, testable).

- [ ] **Step 1: failing tests** — tabular tool `parameters` equals `manifest.features_schema()`; text tool requires `questions` (`INVALID_INPUT` without); tool result JSON contains answer, verdict, explanation; prompt contains every probability and every feature delta, contains the "do not cite causes outside this list" instruction, and says "revisão humana" when `review=True`; `test_no_explanation_prompt_says_no_reason_available`; `explain_decision` returns the `ScriptedBackend` text.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: commit** `feat: decision model como ferramenta do agente e pipeline de explicação`.

### Task 9: Transformers backend (text path 2)

**Files:** Create `decisions/local.py`; Modify `pyproject.toml` (extra `decision-local`, pytest marker `real_model` excluded by default); Test `tests/decisions/test_local.py`, `tests/decisions/test_local_real.py`

**Interfaces:**
- Produces: `TransformersDecisionModel.from_pretrained(repo_id: str, *, revision: str, device: str = "cpu", dtype: str | None = None) -> TransformersDecisionModel`; one `asyncio.Lock` per instance; `system_one` in `asyncio.to_thread`.

- [ ] **Step 1: failing tests** (no network) — `test_branch_revision_refused` (`"main"`, 39-hex, tag) before any download (monkeypatched hub raises if called); `test_cross_repo_auto_map_refused` (fake `config.json` with `"other/repo--modeling.Decision"`); `test_same_repo_auto_map_accepted` (fake loader).
- [ ] **Step 2–4:** FAIL → implement (read `config.json` via `hf_hub_download(repo_id, "config.json", revision=revision)` first) → PASS.
- [ ] **Step 5: real run (opt-in)** `uv run pytest -m real_model tests/decisions/test_local_real.py -q` with `vllm-sr/Decision-2.0-Kai-0.6B` at a pinned commit; record measured output and latency for docs.
- [ ] **Step 6: commit** `feat: decision model local via transformers com revisão fixada`.

### Task 10: Docs, recipes, release notes

**Files:** Create `docs/decisions.md`, `docs/decisions.en.md`; Modify `mkdocs.yml` (both navs), `README.md`, `CHANGELOG.md` (`## [Unreleased]` entries), `SHIPPED.md`, `docs/installation*.md` (extras)

- [ ] **Step 1:** write the tutorial (concept → HTTP text → tabular stock with logistic regression: train + export with skl2onnx + `write_decision_manifest`, load, decide, explain → boosting demand regression → vision → policy/review → evaluate → agent tool and `explain_decision`), ticket triage and visual inspection recipes; every code block typed and runnable by the examples guard (tiny models built in the snippet, HTTP via fake transport, Kai results quoted from Task 9 step 5 measurement).
- [ ] **Step 2: run** `make docs-build` and `uv run pytest tests/test_docs_organization.py tests/test_docs_examples_guard.py tests/test_docs_description_guard.py -q` → PASS.
- [ ] **Step 3: run** `make check` → green.
- [ ] **Step 4: commit** `docs: decision models — tutorial, receitas e CHANGELOG` and open PR (`gh pr create`, PT-BR template).
