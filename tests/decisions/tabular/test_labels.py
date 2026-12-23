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
    decision_model_sha256,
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


def _digit_labelled(
    tmp_path: Path, classes: int, zipmap: bool
) -> tuple[Path, object, numpy.ndarray, list[str]]:
    import warnings

    from skl2onnx import to_onnx
    from sklearn.linear_model import LogisticRegression

    from tempest_agents.decisions import FeatureSpec, TabularManifest

    rng = numpy.random.default_rng(5)
    x = rng.uniform(-1.0, 6.0, (400, 1)).astype(numpy.float32)
    y = numpy.clip(numpy.floor(x[:, 0]), 0, classes - 1).astype(numpy.int64)
    estimator = LogisticRegression(max_iter=2000).fit(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx_model = to_onnx(
            estimator, x[:1], options={id(estimator): {"zipmap": zipmap}}
        )
    path = tmp_path / "model.onnx"
    path.write_bytes(onnx_model.SerializeToString())
    labels = [str(value + 1) for value in range(classes)]
    manifest = TabularManifest(
        task="classification",
        question="rating",
        instructions="Rate it",
        features=[FeatureSpec(name="x", type="number")],
        labels=labels,
        input_layout="matrix",
        model_sha256=decision_model_sha256(path),
    )
    (tmp_path / "model.decision.json").write_text(
        manifest.model_dump_json(), encoding="utf-8"
    )
    grid = numpy.linspace(-1.0, 6.0, 29, dtype=numpy.float32).reshape(-1, 1)
    return path, estimator, grid, labels


@pytest.mark.parametrize("classes", [2, 5])
@pytest.mark.parametrize("zipmap", [False, True])
async def test_digit_labels_over_integer_classes_are_positional(
    tmp_path: Path, classes: int, zipmap: bool
) -> None:
    path, estimator, grid, labels = _digit_labelled(tmp_path, classes, zipmap)
    model = TabularDecisionModel.load(path)
    expected = estimator.predict_proba(grid)  # type: ignore[attr-defined]
    predicted = estimator.predict(grid)  # type: ignore[attr-defined]
    seen: set[str] = set()
    for index, value in enumerate(grid[:, 0]):
        answer = await model.predict({"x": float(value)})
        assert isinstance(answer, ChoiceAnswer)
        for column, label in enumerate(labels):
            assert answer.probabilities[label] == pytest.approx(
                expected[index][column], abs=1e-5
            )
        assert answer.choice == labels[int(predicted[index])]
        seen.add(str(answer.choice))
    assert seen == set(labels)


def _three_string_classes(tmp_path: Path) -> Path:
    """Export a ZipMap-off logistic regression over string classes a/b/c."""
    import warnings

    from skl2onnx import to_onnx
    from sklearn.linear_model import LogisticRegression

    rng = numpy.random.default_rng(0)
    x = rng.normal(size=(300, 2)).astype(numpy.float32)
    y = numpy.where(x[:, 0] > 0.5, "a", numpy.where(x[:, 0] < -0.5, "c", "b"))
    estimator = LogisticRegression().fit(x, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx_model = to_onnx(
            estimator, x[:1], options={id(estimator): {"zipmap": False}}
        )
    path = tmp_path / "model.onnx"
    path.write_bytes(onnx_model.SerializeToString())
    return path


@pytest.mark.parametrize(
    ("labels", "refused"),
    [(["a", "c", "b"], False), (["b", "a", "c"], True)],
)
async def test_zipmap_off_order_check_sees_only_the_predicted_class(
    tmp_path: Path, labels: list[str], refused: bool
) -> None:
    """With ZipMap off a permutation is caught only when it moves the prediction.

    The input predicts ``"a"``. ``["a", "c", "b"]`` keeps ``"a"`` in its
    column, so the swap of ``b``/``c`` passes; ``["b", "a", "c"]`` moves it
    and is refused.
    """
    from tempest_agents.decisions import FeatureSpec, TabularManifest

    path = _three_string_classes(tmp_path)
    manifest = TabularManifest(
        task="classification",
        question="q",
        instructions="Which class?",
        features=[
            FeatureSpec(name="f0", type="number"),
            FeatureSpec(name="f1", type="number"),
        ],
        labels=labels,
        input_layout="matrix",
        model_sha256=decision_model_sha256(path),
    )
    (tmp_path / "model.decision.json").write_text(
        manifest.model_dump_json(), encoding="utf-8"
    )
    model = TabularDecisionModel.load(path)
    if refused:
        with pytest.raises(DecisionBackendError, match="class order"):
            await model.predict({"f0": 2.0, "f1": 0.0})
    else:
        answer = await model.predict({"f0": 2.0, "f1": 0.0})
        assert isinstance(answer, ChoiceAnswer)
        assert answer.choice == "a"
