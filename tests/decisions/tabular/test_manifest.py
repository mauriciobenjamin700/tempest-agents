"""Tests for the tabular manifest: validation, schema, embedding."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from pydantic import ValidationError
from tempest_common.errors import InvalidInputError

from tempest_agents.decisions import (
    MANIFEST_METADATA_KEY,
    ChoiceQuestion,
    FeatureSpec,
    NumberQuestion,
    TabularManifest,
    decision_model_sha256,
    write_decision_manifest,
)
from tests.decisions.tabular.conftest import ExportedModel


def test_features_schema_describes_every_feature(
    store_pipeline: ExportedModel,
) -> None:
    schema = store_pipeline.manifest.features_schema()
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["store", "weekly_sales", "on_promotion"]
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert properties["store"] == {
        "type": "string",
        "description": "Store that sells the item",
        "enum": ["north", "south", "center"],
    }
    assert properties["weekly_sales"] == {
        "type": "number",
        "description": "Units sold last week (units)",
    }
    assert properties["on_promotion"]["type"] == "boolean"  # type: ignore[index]


def test_features_schema_carries_bounds(stock_classifier: ExportedModel) -> None:
    properties = stock_classifier.manifest.features_schema()["properties"]
    assert isinstance(properties, dict)
    assert properties["stock_level"]["minimum"] == 0.0  # type: ignore[index]
    assert properties["stock_level"]["maximum"] == 1000.0  # type: ignore[index]
    assert properties["lead_time_days"]["type"] == "integer"  # type: ignore[index]


def test_to_question_matches_the_task(
    stock_classifier: ExportedModel, demand_regressor: ExportedModel
) -> None:
    choice = stock_classifier.manifest.to_question()
    assert isinstance(choice, ChoiceQuestion)
    assert choice.criteria == ["down", "up"]
    number = demand_regressor.manifest.to_question()
    assert isinstance(number, NumberQuestion)
    assert number.unit == "units"


def _manifest(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "task": "classification",
        "question": "q",
        "instructions": "decide",
        "features": [{"name": "x", "type": "number"}],
        "labels": ["a", "b"],
        "input_layout": "matrix",
        "model_sha256": "0" * 64,
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    "overrides",
    [
        {"labels": []},
        {"labels": ["a", "a"]},
        {"task": "regression"},
        {"features": []},
        {"features": [{"name": "x", "type": "number"}] * 2},
        {"features": [{"name": "c", "type": "category"}]},
        {"features": [{"name": "x", "type": "number", "categories": ["a"]}]},
        {"features": [{"name": "c", "type": "category", "categories": ["a"]}]},
        {"features": [{"name": "x", "type": "number", "typical": "high"}]},
        {"features": [{"name": "x", "type": "number", "minimum": 2, "maximum": 1}]},
        {"features": [{"name": "x", "type": "number", "maximum": 1, "typical": 3}]},
        {"model_sha256": "abc"},
        {"schema_version": 2},
        {"outputs": {"score": "y"}},
        {"typo_field": 1},
    ],
)
def test_invalid_manifest_refused(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TabularManifest.model_validate(_manifest(**overrides))


def test_regression_manifest_has_no_labels() -> None:
    manifest = TabularManifest.model_validate(
        _manifest(task="regression", labels=[], unit="units")
    )
    assert manifest.labels == []


def test_columns_layout_accepts_categories() -> None:
    manifest = TabularManifest.model_validate(
        _manifest(
            input_layout="columns",
            features=[{"name": "c", "type": "category", "categories": ["a", "b"]}],
        )
    )
    assert manifest.features[0].categories == ["a", "b"]


def test_feature_spec_typical_must_be_a_known_category() -> None:
    with pytest.raises(ValidationError):
        FeatureSpec(name="c", type="category", categories=["a"], typical="z")


def test_sha_of_a_plain_file_is_its_sha256(stock_classifier: ExportedModel) -> None:
    expected = hashlib.sha256(stock_classifier.path.read_bytes()).hexdigest()
    assert decision_model_sha256(stock_classifier.path) == expected


def test_embedding_keeps_the_model_digest(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path, sidecar=False)
    assert path.read_bytes() != stock_classifier.path.read_bytes()
    assert decision_model_sha256(path) == stock_classifier.manifest.model_sha256


def test_embedded_manifest_is_onnx_metadata(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    import onnx

    path = stock_classifier.copy_to(tmp_path, sidecar=False)
    props = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
    stored = TabularManifest.model_validate_json(props[MANIFEST_METADATA_KEY])
    assert stored == stock_classifier.manifest


def test_rewriting_replaces_the_embedded_manifest(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    import onnx

    path = stock_classifier.copy_to(tmp_path, sidecar=False)
    changed = stock_classifier.manifest.model_copy(update={"instructions": "new"})
    write_decision_manifest(path, changed)
    entries = [
        p for p in onnx.load(str(path)).metadata_props if p.key == MANIFEST_METADATA_KEY
    ]
    assert len(entries) == 1
    assert TabularManifest.model_validate_json(entries[0].value) == changed
    assert decision_model_sha256(path) == changed.model_sha256


def test_writing_a_manifest_for_another_file_is_refused(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    path = stock_classifier.copy_to(tmp_path, sidecar=False)
    wrong = stock_classifier.manifest.model_copy(update={"model_sha256": "1" * 64})
    before = path.read_bytes()
    with pytest.raises(InvalidInputError) as info:
        write_decision_manifest(path, wrong)
    assert info.value.code == "DECISION_MODEL_SHA256"
    assert path.read_bytes() == before


def test_not_an_onnx_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "model.onnx"
    path.write_bytes(b"\xff\xff\xff")
    with pytest.raises(InvalidInputError) as info:
        decision_model_sha256(path)
    assert info.value.code == "DECISION_MODEL_FILE"
