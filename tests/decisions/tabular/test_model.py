"""Tests for :class:`TabularDecisionModel`: loading, prediction, refusals."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy
import pytest
from pydantic import JsonValue
from tempest_common.errors import InvalidInputError

from tempest_agents.decisions import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionBackendError,
    DecisionModel,
    DecisionRequest,
    NoulQuestion,
    NumberAnswer,
    NumberQuestion,
    ScoreQuestion,
    TabularDecisionModel,
    decision_model_sha256,
)
from tests.decisions.tabular.conftest import ExportedModel


def _matrix(model: ExportedModel, row: dict[str, object]) -> numpy.ndarray:
    names = [feature.name for feature in model.manifest.features]
    return numpy.array([[row[name] for name in names]], dtype=numpy.float32)


def _table(row: dict[str, object]) -> numpy.ndarray:
    table = numpy.empty((1, 3), dtype=object)
    table[0] = [row["store"], row["weekly_sales"], float(bool(row["on_promotion"]))]
    return table


def _features(row: dict[str, object]) -> dict[str, JsonValue]:
    return dict(row)  # type: ignore[arg-type]


def test_satisfies_the_protocol(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model: DecisionModel = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    assert model is not None


async def test_matrix_classifier_matches_predict_proba(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    assert model.manifest == stock_classifier.manifest
    for row in stock_classifier.rows:
        answer = await model.predict(_features(row))
        assert isinstance(answer, ChoiceAnswer)
        expected = stock_classifier.estimator.predict_proba(  # type: ignore[attr-defined]
            _matrix(stock_classifier, row)
        )[0]
        labels = list(stock_classifier.manifest.labels)
        for index, label in enumerate(labels):
            assert answer.probabilities[label] == pytest.approx(
                expected[index], abs=1e-5
            )
        assert answer.choice == labels[int(numpy.argmax(expected))]


async def test_zipmap_boosting_classifier_matches_predict_proba(
    boosting_zipmap_classifier: ExportedModel, tmp_path: Path
) -> None:
    exported = boosting_zipmap_classifier
    model = TabularDecisionModel.load(exported.copy_to(tmp_path))
    for row in exported.rows:
        answer = await model.predict(_features(row))
        assert isinstance(answer, ChoiceAnswer)
        expected = exported.estimator.predict_proba(_matrix(exported, row))[0]  # type: ignore[attr-defined]
        for index, label in enumerate(exported.manifest.labels):
            assert answer.probabilities[label] == pytest.approx(
                expected[index], abs=1e-5
            )


async def test_columns_pipeline_matches_predict_proba(
    store_pipeline: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(store_pipeline.copy_to(tmp_path))
    for row in store_pipeline.rows:
        answer = await model.predict(_features(row))
        assert isinstance(answer, ChoiceAnswer)
        expected = store_pipeline.estimator.predict_proba(_table(row))[0]  # type: ignore[attr-defined]
        for index, label in enumerate(store_pipeline.manifest.labels):
            assert answer.probabilities[label] == pytest.approx(
                expected[index], abs=1e-5
            )


async def test_regressor_matches_predict(
    demand_regressor: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(demand_regressor.copy_to(tmp_path))
    for row in demand_regressor.rows:
        answer = await model.predict(_features(row))
        assert isinstance(answer, NumberAnswer)
        expected = demand_regressor.estimator.predict(_matrix(demand_regressor, row))[0]  # type: ignore[attr-defined]
        assert answer.number == pytest.approx(float(expected), abs=1e-4)


async def test_decide_answers_its_question(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    request = DecisionRequest(
        state=_features(stock_classifier.rows[0]),
        questions={"stock_trend": stock_classifier.manifest.to_question()},
    )
    response = await model.decide(request)
    assert list(response.answers) == ["stock_trend"]
    assert response.answers["stock_trend"] == await model.predict(
        _features(stock_classifier.rows[0])
    )


async def test_decide_accepts_criteria_as_a_mapping(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    question = ChoiceQuestion(
        instructions="trend", criteria={"up": "goes up", "down": "goes down"}
    )
    request = DecisionRequest(
        state=_features(stock_classifier.rows[0]), questions={"stock_trend": question}
    )
    response = await model.decide(request)
    assert isinstance(response.answers["stock_trend"], ChoiceAnswer)


async def test_embedded_and_sidecar_manifest_load(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    embedded_dir = tmp_path / "embedded"
    sidecar_dir = tmp_path / "sidecar"
    both_dir = tmp_path / "both"
    explicit_dir = tmp_path / "explicit"
    for directory in (embedded_dir, sidecar_dir, both_dir, explicit_dir):
        directory.mkdir()
    embedded = TabularDecisionModel.load(
        stock_classifier.copy_to(embedded_dir, sidecar=False)
    )
    sidecar = TabularDecisionModel.load(stock_classifier.copy_to(sidecar_dir))
    both_path = stock_classifier.copy_to(both_dir, sidecar=False)
    pinned = stock_classifier.manifest.model_copy(
        update={"model_sha256": decision_model_sha256(both_path)}
    )
    (both_dir / "model.decision.json").write_text(
        pinned.model_dump_json(), encoding="utf-8"
    )
    both = TabularDecisionModel.load(both_path)
    explicit_path = stock_classifier.copy_to(explicit_dir)
    moved = explicit_dir / "manifest.json"
    (explicit_dir / "model.decision.json").rename(moved)
    explicit = TabularDecisionModel.load(explicit_path, manifest_path=moved)
    row = _features(stock_classifier.rows[0])
    answers = [await m.predict(row) for m in (embedded, sidecar, both, explicit)]
    assert all(answer == answers[0] for answer in answers)
    assert sidecar.manifest == stock_classifier.manifest
    assert embedded.manifest == stock_classifier.manifest.model_copy(
        update={"model_sha256": None}
    )


def test_divergent_manifests_refused(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path, sidecar=False)
    other = stock_classifier.manifest.model_copy(
        update={"instructions": "other", "model_sha256": decision_model_sha256(path)}
    )
    (tmp_path / "model.decision.json").write_text(
        other.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError) as info:
        TabularDecisionModel.load(path)
    assert info.value.code == "DECISION_MANIFEST"
    assert "differ" in str(info.value)


def test_missing_manifest_refused(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = tmp_path / "model.onnx"
    path.write_bytes(stock_classifier.path.read_bytes())
    with pytest.raises(InvalidInputError) as info:
        TabularDecisionModel.load(path)
    assert info.value.code == "DECISION_MANIFEST"


def test_malformed_sidecar_refused(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path)
    (tmp_path / "model.decision.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(InvalidInputError) as info:
        TabularDecisionModel.load(path)
    assert info.value.code == "DECISION_MANIFEST"


def test_missing_model_file_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError) as info:
        TabularDecisionModel.load(tmp_path / "absent.onnx")
    assert info.value.code == "DECISION_MODEL_FILE"


def test_wrong_sha_refused_before_session(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path)
    wrong = stock_classifier.manifest.model_copy(update={"model_sha256": "f" * 64})
    (tmp_path / "model.decision.json").write_text(
        wrong.model_dump_json(), encoding="utf-8"
    )
    with (
        patch("ort_vision_sdk.OrtSession") as session,
        pytest.raises(InvalidInputError) as info,
    ):
        TabularDecisionModel.load(path)
    assert info.value.code == "DECISION_MODEL_SHA256"
    session.assert_not_called()


def test_wrong_expected_sha_refused_before_session(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path, sidecar=False)
    with (
        patch("ort_vision_sdk.OrtSession") as session,
        pytest.raises(InvalidInputError) as info,
    ):
        TabularDecisionModel.load(path, expected_sha256="0" * 64)
    assert info.value.code == "DECISION_MODEL_SHA256"
    assert "expected_sha256" in str(info.value)
    session.assert_not_called()


def test_tampered_embedded_model_refused_by_the_pin(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path, sidecar=False)
    pin = decision_model_sha256(path)
    assert TabularDecisionModel.load(path, expected_sha256=pin) is not None
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(InvalidInputError) as info:
        TabularDecisionModel.load(path, expected_sha256=pin)
    assert info.value.code == "DECISION_MODEL_SHA256"


def test_embedded_digest_is_ignored(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    import onnx

    from tempest_agents.decisions import MANIFEST_METADATA_KEY

    path = tmp_path / "model.onnx"
    model = onnx.load(str(stock_classifier.path))
    item = model.metadata_props.add()
    item.key = MANIFEST_METADATA_KEY
    item.value = stock_classifier.manifest.model_copy(
        update={"model_sha256": "e" * 64}
    ).model_dump_json()
    path.write_bytes(model.SerializeToString())
    loaded = TabularDecisionModel.load(path)
    assert loaded.manifest.model_sha256 == "e" * 64


def test_sidecar_without_digest_refused(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path)
    unpinned = stock_classifier.manifest.model_copy(update={"model_sha256": None})
    (tmp_path / "model.decision.json").write_text(
        unpinned.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError) as info:
        TabularDecisionModel.load(path)
    assert info.value.code == "DECISION_MANIFEST"


def test_manifest_that_does_not_fit_the_model_refused(
    store_pipeline: ExportedModel, tmp_path: Path
) -> None:
    path = store_pipeline.copy_to(tmp_path)
    renamed = [
        feature.model_copy(update={"name": f"{feature.name}_x"})
        for feature in store_pipeline.manifest.features
    ]
    wrong = store_pipeline.manifest.model_copy(update={"features": renamed})
    (tmp_path / "model.decision.json").write_text(
        wrong.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError) as info:
        TabularDecisionModel.load(path)
    assert info.value.code == "DECISION_MANIFEST"


def test_matrix_width_mismatch_refused(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path)
    fewer = stock_classifier.manifest.model_copy(
        update={"features": stock_classifier.manifest.features[:2]}
    )
    (tmp_path / "model.decision.json").write_text(
        fewer.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(InvalidInputError) as info:
        TabularDecisionModel.load(path)
    assert info.value.code == "DECISION_MANIFEST"


async def test_labels_in_the_wrong_order_detected(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path)
    swapped = stock_classifier.manifest.model_copy(update={"labels": ["up", "down"]})
    (tmp_path / "model.decision.json").write_text(
        swapped.model_dump_json(), encoding="utf-8"
    )
    model = TabularDecisionModel.load(path)
    with pytest.raises(DecisionBackendError):
        await model.predict(_features(stock_classifier.rows[0]))


async def test_missing_feature_invalid_input(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    row = _features(stock_classifier.rows[0])
    del row["stock_level"]
    with pytest.raises(InvalidInputError) as info:
        await model.predict(row)
    assert info.value.code == "DECISION_FEATURE_MISSING"
    assert "stock_level" in str(info.value)


async def test_extra_feature_invalid_input(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    row = _features(stock_classifier.rows[0])
    row["weather"] = "rain"
    with pytest.raises(InvalidInputError) as info:
        await model.predict(row)
    assert info.value.code == "DECISION_FEATURE_UNKNOWN"
    assert "weather" in str(info.value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("sales_last_4_weeks", "lots"),
        ("sales_last_4_weeks", True),
        ("sales_last_4_weeks", None),
        ("sales_last_4_weeks", float("nan")),
        ("lead_time_days", 2.5),
        ("lead_time_days", "3"),
    ],
)
async def test_wrongly_typed_feature_invalid_input(
    stock_classifier: ExportedModel, tmp_path: Path, name: str, value: JsonValue
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    row = _features(stock_classifier.rows[0])
    row[name] = value
    with pytest.raises(InvalidInputError) as info:
        await model.predict(row)
    assert info.value.code == "DECISION_FEATURE_TYPE"
    assert name in str(info.value)


async def test_integral_float_accepted_for_integer(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    row = _features(stock_classifier.rows[0])
    as_int = await model.predict(row)
    row["lead_time_days"] = float(row["lead_time_days"])  # type: ignore[arg-type]
    assert await model.predict(row) == as_int


async def test_wrongly_typed_boolean_invalid_input(
    store_pipeline: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(store_pipeline.copy_to(tmp_path))
    row = _features(store_pipeline.rows[0])
    row["on_promotion"] = 1
    with pytest.raises(InvalidInputError) as info:
        await model.predict(row)
    assert info.value.code == "DECISION_FEATURE_TYPE"


async def test_unknown_category_invalid_input(
    store_pipeline: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(store_pipeline.copy_to(tmp_path))
    row = _features(store_pipeline.rows[0])
    row["store"] = "east"
    with pytest.raises(InvalidInputError) as info:
        await model.predict(row)
    assert info.value.code == "DECISION_FEATURE_CATEGORY"
    assert "store" in str(info.value)
    assert "east" in str(info.value)


async def test_out_of_range_invalid_input(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    row = _features(stock_classifier.rows[0])
    row["stock_level"] = 5000.0
    with pytest.raises(InvalidInputError) as info:
        await model.predict(row)
    assert info.value.code == "DECISION_FEATURE_RANGE"
    assert "stock_level" in str(info.value)


async def test_text_state_invalid_input(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    request = DecisionRequest(
        state="sales are high",
        questions={"stock_trend": stock_classifier.manifest.to_question()},
    )
    with pytest.raises(InvalidInputError) as info:
        await model.decide(request)
    assert info.value.code == "DECISION_STATE"


async def test_score_question_refused(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    request = DecisionRequest(
        state=_features(stock_classifier.rows[0]),
        questions={
            "stock_trend": ScoreQuestion(instructions="rate", criteria=["low", "high"])
        },
    )
    with pytest.raises(InvalidInputError) as info:
        await model.decide(request)
    assert info.value.code == "DECISION_QUESTION"
    assert "stock_trend" in str(info.value)


@pytest.mark.parametrize(
    "questions",
    [
        {"other": ChoiceQuestion(instructions="x", criteria=["down", "up"])},
        {"stock_trend": NoulQuestion(instructions="down?")},
        {"stock_trend": NumberQuestion(instructions="how much?")},
        {"stock_trend": ChoiceQuestion(instructions="x", criteria=["down", "flat"])},
        {
            "stock_trend": ChoiceQuestion(
                instructions="x", criteria=["down", "up"], multiple=True
            )
        },
    ],
)
async def test_questions_the_model_cannot_answer_refused(
    stock_classifier: ExportedModel,
    tmp_path: Path,
    questions: dict[str, ChoiceQuestion | NoulQuestion | NumberQuestion],
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    request = DecisionRequest(
        state=_features(stock_classifier.rows[0]),
        questions=dict(questions),
    )
    with pytest.raises(InvalidInputError) as info:
        await model.decide(request)
    assert info.value.code == "DECISION_QUESTION"


async def test_regressor_refuses_a_choice_question(
    demand_regressor: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(demand_regressor.copy_to(tmp_path))
    request = DecisionRequest(
        state=_features(demand_regressor.rows[0]),
        questions={
            "next_week_demand": ChoiceQuestion(instructions="x", criteria=["a", "b"])
        },
    )
    with pytest.raises(InvalidInputError) as info:
        await model.decide(request)
    assert info.value.code == "DECISION_QUESTION"


def test_sidecar_is_json_with_the_manifest(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    stock_classifier.copy_to(tmp_path)
    data = json.loads((tmp_path / "model.decision.json").read_text(encoding="utf-8"))
    assert data["question"] == "stock_trend"
