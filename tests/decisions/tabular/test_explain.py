"""Tests for the typical-value explanation of tabular decisions."""

from __future__ import annotations

from pathlib import Path

import numpy
import pytest
from pydantic import JsonValue

from tempest_agents.decisions import (
    ChoiceAnswer,
    FeatureSpec,
    NumberAnswer,
    TabularDecisionModel,
)
from tests.decisions.tabular.conftest import ExportedModel


def _matrix(model: ExportedModel, row: dict[str, object]) -> numpy.ndarray:
    names = [feature.name for feature in model.manifest.features]
    return numpy.array([[row[name] for name in names]], dtype=numpy.float32)


def _table(row: dict[str, object]) -> numpy.ndarray:
    table = numpy.empty((1, 3), dtype=object)
    table[0] = [row["store"], row["weekly_sales"], float(bool(row["on_promotion"]))]
    return table


async def test_explanation_matches_manual_recompute(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    exported = stock_classifier
    model = TabularDecisionModel.load(exported.copy_to(tmp_path))
    row = dict(exported.rows[0])
    answer = await model.predict(row)  # type: ignore[arg-type]
    assert isinstance(answer, ChoiceAnswer)
    assert answer.explanation is not None
    assert answer.explanation.method == "typical_value"
    labels = exported.manifest.labels
    chosen = labels.index(str(answer.choice))
    base = exported.estimator.predict_proba(_matrix(exported, row))[0][chosen]  # type: ignore[attr-defined]
    expected: dict[str, tuple[float, float]] = {}
    for feature in exported.manifest.features:
        changed = {**row, feature.name: feature.typical}
        at_typical = exported.estimator.predict_proba(  # type: ignore[attr-defined]
            _matrix(exported, changed)
        )[0][chosen]
        expected[feature.name] = (float(at_typical), float(base - at_typical))
    assert {effect.feature for effect in answer.explanation.effects} == set(expected)
    for effect in answer.explanation.effects:
        at_typical, delta = expected[effect.feature]
        assert effect.prediction_at_typical == pytest.approx(at_typical, abs=1e-5)
        assert effect.delta == pytest.approx(delta, abs=1e-5)
        typical = next(
            f.typical for f in exported.manifest.features if f.name == effect.feature
        )
        assert effect.typical == typical
    magnitudes = [abs(effect.delta) for effect in answer.explanation.effects]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert "not SHAP" in answer.explanation.note
    assert "interaction" in answer.explanation.note
    assert str(answer.choice) in answer.explanation.note


async def test_columns_explanation_skips_features_without_typical(
    store_pipeline: ExportedModel, tmp_path: Path
) -> None:
    exported = store_pipeline
    model = TabularDecisionModel.load(exported.copy_to(tmp_path))
    row = dict(exported.rows[1])
    answer = await model.predict(row)  # type: ignore[arg-type]
    assert isinstance(answer, ChoiceAnswer)
    assert answer.explanation is not None
    assert [e.feature for e in answer.explanation.effects] == sorted(
        ["store", "weekly_sales"],
        key=lambda name: (
            -abs(
                next(e.delta for e in answer.explanation.effects if e.feature == name)  # type: ignore[union-attr]
            )
        ),
    )
    chosen = exported.manifest.labels.index(str(answer.choice))
    base = exported.estimator.predict_proba(_table(row))[0][chosen]  # type: ignore[attr-defined]
    for effect in answer.explanation.effects:
        changed = {**row, effect.feature: effect.typical}
        at_typical = exported.estimator.predict_proba(_table(changed))[0][chosen]  # type: ignore[attr-defined]
        assert effect.delta == pytest.approx(float(base - at_typical), abs=1e-5)


async def test_regression_explanation_in_units(
    demand_regressor: ExportedModel, tmp_path: Path
) -> None:
    exported = demand_regressor
    model = TabularDecisionModel.load(exported.copy_to(tmp_path))
    row = dict(exported.rows[0])
    answer = await model.predict(row)  # type: ignore[arg-type]
    assert isinstance(answer, NumberAnswer)
    assert answer.explanation is not None
    base = float(exported.estimator.predict(_matrix(exported, row))[0])  # type: ignore[attr-defined]
    for effect in answer.explanation.effects:
        changed = {**row, effect.feature: effect.typical}
        at_typical = float(exported.estimator.predict(_matrix(exported, changed))[0])  # type: ignore[attr-defined]
        assert effect.prediction_at_typical == pytest.approx(at_typical, abs=1e-4)
        assert effect.delta == pytest.approx(base - at_typical, abs=1e-4)
    assert "units" in answer.explanation.note


async def test_no_typical_means_no_explanation(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    plain: list[FeatureSpec] = [
        feature.model_copy(update={"typical": None})
        for feature in stock_classifier.manifest.features
    ]
    manifest = stock_classifier.manifest.model_copy(update={"features": plain})
    path = stock_classifier.copy_to(tmp_path)
    (tmp_path / "model.decision.json").write_text(
        manifest.model_dump_json(), encoding="utf-8"
    )
    model = TabularDecisionModel.load(path)
    features: dict[str, JsonValue] = dict(stock_classifier.rows[0])  # type: ignore[arg-type]
    answer = await model.predict(features)
    assert isinstance(answer, ChoiceAnswer)
    assert answer.explanation is None


async def test_explanation_costs_one_batched_run(
    stock_classifier: ExportedModel, tmp_path: Path
) -> None:
    model = TabularDecisionModel.load(stock_classifier.copy_to(tmp_path))
    session = model._session
    calls: list[int] = []
    original = session.run

    def counting(feeds: dict[str, numpy.ndarray], **kwargs: object) -> object:
        calls.append(next(iter(feeds.values())).shape[0])
        return original(feeds, **kwargs)  # type: ignore[arg-type]

    session.run = counting  # type: ignore[method-assign]
    await model.predict(dict(stock_classifier.rows[0]))  # type: ignore[arg-type]
    assert calls == [len(stock_classifier.manifest.features) + 1]


@pytest.mark.parametrize("zipmap", [False, True])
async def test_fixed_batch_of_one_runs_row_by_row(
    stock_classifier: ExportedModel, tmp_path: Path, zipmap: bool
) -> None:
    import warnings

    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType

    from tempest_agents.decisions import decision_model_sha256

    estimator = stock_classifier.estimator
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx_model = to_onnx(
            estimator,
            initial_types=[("X", FloatTensorType([1, 3]))],
            options={id(estimator): {"zipmap": zipmap}},
        )
    path = tmp_path / "model.onnx"
    path.write_bytes(onnx_model.SerializeToString())
    manifest = stock_classifier.manifest.model_copy(
        update={"model_sha256": decision_model_sha256(path)}
    )
    (tmp_path / "model.decision.json").write_text(
        manifest.model_dump_json(), encoding="utf-8"
    )
    model = TabularDecisionModel.load(path)
    output_types = [output.type for output in model._session.raw.get_outputs()]
    assert ("seq(map(string,tensor(float)))" in output_types) is zipmap
    calls: list[int] = []
    original = model._session.run

    def counting(feeds: dict[str, numpy.ndarray], **kwargs: object) -> object:
        calls.append(next(iter(feeds.values())).shape[0])
        return original(feeds, **kwargs)  # type: ignore[arg-type]

    model._session.run = counting  # type: ignore[method-assign]
    row = dict(stock_classifier.rows[0])
    answer = await model.predict(row)  # type: ignore[arg-type]
    assert calls == [1] * (len(manifest.features) + 1)
    assert isinstance(answer, ChoiceAnswer)
    assert answer.explanation is not None
    expected = estimator.predict_proba(_matrix(stock_classifier, row))[0]  # type: ignore[attr-defined]
    for index, label in enumerate(manifest.labels):
        assert answer.probabilities[label] == pytest.approx(expected[index], abs=1e-5)
