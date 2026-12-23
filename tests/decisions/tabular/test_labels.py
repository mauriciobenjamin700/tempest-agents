"""Tests for labels mapped by position and for typed ONNX inputs."""

from __future__ import annotations

from pathlib import Path

import numpy
import pytest
from pydantic import JsonValue

from tempest_agents.decisions import (
    ChoiceAnswer,
    DecisionBackendError,
    TabularDecisionModel,
)
from tests.decisions.tabular.conftest import ExportedModel


def _matrix(model: ExportedModel, row: dict[str, object]) -> numpy.ndarray:
    names = [feature.name for feature in model.manifest.features]
    return numpy.array([[row[name] for name in names]], dtype=numpy.float32)


@pytest.mark.parametrize("zipmap", [False, True])
async def test_integer_classes_answer_with_display_labels(
    integer_class_classifiers: dict[bool, ExportedModel],
    tmp_path: Path,
    zipmap: bool,
) -> None:
    exported = integer_class_classifiers[zipmap]
    model = TabularDecisionModel.load(exported.copy_to(tmp_path))
    for row in exported.rows:
        features: dict[str, JsonValue] = dict(row)  # type: ignore[arg-type]
        answer = await model.predict(features)
        assert isinstance(answer, ChoiceAnswer)
        expected = exported.estimator.predict_proba(_matrix(exported, row))[0]  # type: ignore[attr-defined]
        assert answer.probabilities["queda"] == pytest.approx(expected[0], abs=1e-5)
        assert answer.probabilities["alta"] == pytest.approx(expected[1], abs=1e-5)
        predicted = int(exported.estimator.predict(_matrix(exported, row))[0])  # type: ignore[attr-defined]
        assert answer.choice == ["queda", "alta"][predicted]
    assert {
        answer.choice
        for answer in [await model.predict(dict(r)) for r in exported.rows]
    } == {"queda", "alta"}  # type: ignore[arg-type]


@pytest.mark.parametrize("zipmap", [False, True])
async def test_wrong_label_count_refused(
    integer_class_classifiers: dict[bool, ExportedModel],
    tmp_path: Path,
    zipmap: bool,
) -> None:
    exported = integer_class_classifiers[zipmap]
    path = exported.copy_to(tmp_path)
    three = exported.manifest.model_copy(
        update={"labels": ["queda", "estavel", "alta"]}
    )
    (tmp_path / "model.decision.json").write_text(
        three.model_dump_json(), encoding="utf-8"
    )
    model = TabularDecisionModel.load(path)
    with pytest.raises(DecisionBackendError, match="2 classes and the manifest 3"):
        await model.predict(dict(exported.rows[0]))  # type: ignore[arg-type]


async def test_zipmap_class_names_out_of_order_refused(
    boosting_zipmap_classifier: ExportedModel, tmp_path: Path
) -> None:
    exported = boosting_zipmap_classifier
    path = exported.copy_to(tmp_path)
    swapped = exported.manifest.model_copy(
        update={"labels": list(reversed(exported.manifest.labels))}
    )
    (tmp_path / "model.decision.json").write_text(
        swapped.model_dump_json(), encoding="utf-8"
    )
    model = TabularDecisionModel.load(path)
    with pytest.raises(DecisionBackendError, match="class order"):
        await model.predict(dict(exported.rows[0]))  # type: ignore[arg-type]


async def test_int64_and_bool_inputs_match_predict_proba(
    typed_columns_pipeline: ExportedModel, tmp_path: Path
) -> None:
    exported = typed_columns_pipeline
    model = TabularDecisionModel.load(exported.copy_to(tmp_path))
    dtypes = dict(
        zip(model._session.input_names, model._session.input_dtypes, strict=True)
    )
    assert dtypes == {
        "store": "tensor(string)",
        "weeks_open": "tensor(int64)",
        "on_promotion": "tensor(bool)",
    }
    for row in exported.rows:
        answer = await model.predict(dict(row))  # type: ignore[arg-type]
        assert isinstance(answer, ChoiceAnswer)
        table = numpy.empty((1, 3), dtype=object)
        table[0] = [row["store"], row["weeks_open"], row["on_promotion"]]
        expected = exported.estimator.predict_proba(table)[0]  # type: ignore[attr-defined]
        for index, label in enumerate(exported.manifest.labels):
            assert answer.probabilities[label] == pytest.approx(
                expected[index], abs=1e-5
            )
        assert answer.explanation is not None
        for effect in answer.explanation.effects:
            changed = dict(row)
            changed[effect.feature] = effect.typical
            table[0] = [
                changed["store"],
                changed["weeks_open"],
                changed["on_promotion"],
            ]
            at_typical = exported.estimator.predict_proba(table)[0]  # type: ignore[attr-defined]
            chosen = exported.manifest.labels.index(str(answer.choice))
            assert effect.prediction_at_typical == pytest.approx(
                at_typical[chosen], abs=1e-5
            )
