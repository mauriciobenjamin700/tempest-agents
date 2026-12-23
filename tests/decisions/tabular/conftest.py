"""Tiny scikit-learn models exported to ONNX for the tabular backend tests.

Each model is trained on synthetic data and converted with ``skl2onnx`` once
per test session. Tests copy the file they need into their own temporary
directory before writing a manifest next to it or into it.
"""

from __future__ import annotations

import shutil
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy
import pytest
from sklearn.base import BaseEstimator

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message="Since version 1.10, it is not needed to import "
        "enable_iterative_imputer",
        category=UserWarning,
    )
    import skl2onnx  # noqa: F401

from tempest_agents.decisions import (
    FeatureSpec,
    TabularManifest,
    decision_model_sha256,
    write_decision_manifest,
)


@dataclass
class ExportedModel:
    """An ONNX export, the estimator it came from and its manifest.

    Attributes:
        path (Path): The ``.onnx`` file, shared by the session.
        estimator (BaseEstimator): The fitted scikit-learn estimator.
        manifest (TabularManifest): A manifest that matches the file.
        rows (list[dict[str, object]]): A few feature rows to predict.
    """

    path: Path
    estimator: BaseEstimator
    manifest: TabularManifest
    rows: list[dict[str, object]] = field(default_factory=list)

    def copy_to(self, directory: Path, *, sidecar: bool = True) -> Path:
        """Copy the model and attach its manifest.

        Args:
            directory (Path): Where to put the copy.
            sidecar (bool): Write the manifest as a JSON file next to the
                model; otherwise embed it in the ONNX file.

        Returns:
            Path: The copied ``.onnx`` file.
        """
        target = directory / "model.onnx"
        shutil.copyfile(self.path, target)
        if sidecar:
            sidecar_path = directory / "model.decision.json"
            sidecar_path.write_text(self.manifest.model_dump_json(), encoding="utf-8")
        else:
            write_decision_manifest(target, self.manifest)
        return target


def _save(onnx_model: object, path: Path) -> Path:
    """Write an ONNX ``ModelProto`` to disk.

    Args:
        onnx_model (object): The converted model.
        path (Path): Destination.

    Returns:
        Path: The same path.
    """
    path.write_bytes(onnx_model.SerializeToString())  # type: ignore[attr-defined]
    return path


STOCK_FEATURES: list[FeatureSpec] = [
    FeatureSpec(
        name="sales_last_4_weeks",
        type="number",
        description="Units sold in the last four weeks",
        unit="units",
        typical=100.0,
        minimum=0.0,
    ),
    FeatureSpec(
        name="stock_level",
        type="number",
        description="Units on the shelf",
        unit="units",
        typical=50.0,
        minimum=0.0,
        maximum=1000.0,
    ),
    FeatureSpec(
        name="lead_time_days",
        type="integer",
        description="Days until a reorder arrives",
        unit="days",
        typical=7,
        minimum=0,
    ),
]


def _stock_data() -> tuple[numpy.ndarray, numpy.ndarray]:
    """Synthetic stock rows and whether the stock went down.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: ``X`` as ``float32 [n, 3]`` and
        the ``"down"``/``"up"`` labels.
    """
    rng = numpy.random.default_rng(7)
    n = 400
    sales = rng.uniform(0, 200, n)
    stock = rng.uniform(0, 300, n)
    lead = rng.integers(1, 15, n).astype(float)
    score = 0.03 * sales - 0.02 * stock + 0.2 * lead - 1.0
    labels = numpy.where(score + rng.normal(0, 0.5, n) > 0, "down", "up")
    return numpy.column_stack([sales, stock, lead]).astype(numpy.float32), labels


@pytest.fixture(scope="session")
def stock_classifier(tmp_path_factory: pytest.TempPathFactory) -> ExportedModel:
    """Logistic regression in matrix layout, ZipMap disabled."""
    from skl2onnx import to_onnx
    from sklearn.linear_model import LogisticRegression

    features, labels = _stock_data()
    estimator = LogisticRegression(max_iter=1000).fit(features, labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx_model = to_onnx(
            estimator, features[:1], options={id(estimator): {"zipmap": False}}
        )
    path = _save(onnx_model, tmp_path_factory.mktemp("stock") / "model.onnx")
    manifest = TabularManifest(
        task="classification",
        question="stock_trend",
        instructions="Will the stock go down or up next week?",
        features=STOCK_FEATURES,
        labels=[str(label) for label in estimator.classes_],
        input_layout="matrix",
        model_sha256=decision_model_sha256(path),
    )
    rows: list[dict[str, object]] = [
        {"sales_last_4_weeks": 180.0, "stock_level": 20.0, "lead_time_days": 10},
        {"sales_last_4_weeks": 10.0, "stock_level": 250.0, "lead_time_days": 2},
        {"sales_last_4_weeks": 100.0, "stock_level": 50.0, "lead_time_days": 7},
    ]
    return ExportedModel(path, estimator, manifest, rows)


@pytest.fixture(scope="session")
def boosting_zipmap_classifier(
    tmp_path_factory: pytest.TempPathFactory,
) -> ExportedModel:
    """Histogram gradient boosting in matrix layout, ZipMap left on."""
    from skl2onnx import to_onnx
    from sklearn.ensemble import HistGradientBoostingClassifier

    features, labels = _stock_data()
    estimator = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(
        features, labels
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx_model = to_onnx(estimator, features[:1])
    path = _save(onnx_model, tmp_path_factory.mktemp("boost") / "model.onnx")
    manifest = TabularManifest(
        task="classification",
        question="stock_trend",
        instructions="Will the stock go down or up next week?",
        features=STOCK_FEATURES,
        labels=[str(label) for label in estimator.classes_],
        input_layout="matrix",
        model_sha256=decision_model_sha256(path),
    )
    rows: list[dict[str, object]] = [
        {"sales_last_4_weeks": 180.0, "stock_level": 20.0, "lead_time_days": 10},
        {"sales_last_4_weeks": 10.0, "stock_level": 250.0, "lead_time_days": 2},
    ]
    return ExportedModel(path, estimator, manifest, rows)


STORE_FEATURES: list[FeatureSpec] = [
    FeatureSpec(
        name="store",
        type="category",
        description="Store that sells the item",
        categories=["north", "south", "center"],
        typical="center",
    ),
    FeatureSpec(
        name="weekly_sales",
        type="number",
        description="Units sold last week",
        unit="units",
        typical=25.0,
    ),
    FeatureSpec(
        name="on_promotion",
        type="boolean",
        description="Whether the item is on promotion",
    ),
]


@pytest.fixture(scope="session")
def store_pipeline(tmp_path_factory: pytest.TempPathFactory) -> ExportedModel:
    """Pipeline with a ``ColumnTransformer``, one ONNX input per feature."""
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType, StringTensorType
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    rng = numpy.random.default_rng(3)
    n = 300
    store = rng.choice(["north", "south", "center"], n)
    sales = rng.uniform(0, 50, n)
    promo = rng.integers(0, 2, n).astype(float)
    score = 0.1 * sales + 1.5 * promo - 2.0 + numpy.where(store == "north", 1.0, 0.0)
    labels = numpy.where(score + rng.normal(0, 0.5, n) > 0, "restock", "hold")
    table = numpy.empty((n, 3), dtype=object)
    table[:, 0] = store
    table[:, 1] = sales
    table[:, 2] = promo
    estimator = Pipeline(
        [
            (
                "columns",
                ColumnTransformer(
                    [
                        ("store", OneHotEncoder(handle_unknown="ignore"), [0]),
                        ("numbers", StandardScaler(), [1, 2]),
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    ).fit(table, labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx_model = convert_sklearn(
            estimator,
            initial_types=[
                ("store", StringTensorType([None, 1])),
                ("weekly_sales", FloatTensorType([None, 1])),
                ("on_promotion", FloatTensorType([None, 1])),
            ],
            options={id(estimator): {"zipmap": False}},
        )
    path = _save(onnx_model, tmp_path_factory.mktemp("store") / "model.onnx")
    manifest = TabularManifest(
        task="classification",
        question="restock",
        instructions="Restock the item now or hold?",
        features=STORE_FEATURES,
        labels=[str(label) for label in estimator.classes_],
        input_layout="columns",
        model_sha256=decision_model_sha256(path),
    )
    rows: list[dict[str, object]] = [
        {"store": "north", "weekly_sales": 30.0, "on_promotion": True},
        {"store": "south", "weekly_sales": 5.0, "on_promotion": False},
    ]
    return ExportedModel(path, estimator, manifest, rows)


@pytest.fixture(scope="session")
def demand_regressor(tmp_path_factory: pytest.TempPathFactory) -> ExportedModel:
    """Histogram gradient boosting regressor in matrix layout."""
    from skl2onnx import to_onnx
    from sklearn.ensemble import HistGradientBoostingRegressor

    features, _ = _stock_data()
    target = 0.5 * features[:, 0] - 0.1 * features[:, 1] + 3.0 * features[:, 2]
    estimator = HistGradientBoostingRegressor(max_iter=30, random_state=0).fit(
        features, target
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx_model = to_onnx(estimator, features[:1])
    path = _save(onnx_model, tmp_path_factory.mktemp("demand") / "model.onnx")
    manifest = TabularManifest(
        task="regression",
        question="next_week_demand",
        instructions="How many units will sell next week?",
        features=STOCK_FEATURES,
        unit="units",
        input_layout="matrix",
        model_sha256=decision_model_sha256(path),
    )
    rows: list[dict[str, object]] = [
        {"sales_last_4_weeks": 180.0, "stock_level": 20.0, "lead_time_days": 10},
        {"sales_last_4_weeks": 10.0, "stock_level": 250.0, "lead_time_days": 2},
    ]
    return ExportedModel(path, estimator, manifest, rows)


@pytest.fixture(scope="session")
def integer_class_classifiers(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[bool, ExportedModel]:
    """Logistic regression on ``0``/``1`` classes, labelled by position.

    Returns:
        dict[bool, ExportedModel]: The export with ZipMap off (``False``) and
        on (``True``).
    """
    from skl2onnx import to_onnx
    from sklearn.linear_model import LogisticRegression

    features, labels = _stock_data()
    classes = (labels == "up").astype(numpy.int64)
    estimator = LogisticRegression(max_iter=1000).fit(features, classes)
    exports: dict[bool, ExportedModel] = {}
    for zipmap in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            onnx_model = to_onnx(
                estimator, features[:1], options={id(estimator): {"zipmap": zipmap}}
            )
        path = _save(
            onnx_model, tmp_path_factory.mktemp(f"int_{zipmap}") / "model.onnx"
        )
        manifest = TabularManifest(
            task="classification",
            question="stock_trend",
            instructions="Vai cair ou subir?",
            features=STOCK_FEATURES,
            labels=["queda", "alta"],
            input_layout="matrix",
            model_sha256=decision_model_sha256(path),
        )
        rows: list[dict[str, object]] = [
            {"sales_last_4_weeks": 180.0, "stock_level": 20.0, "lead_time_days": 10},
            {"sales_last_4_weeks": 10.0, "stock_level": 250.0, "lead_time_days": 2},
        ]
        exports[zipmap] = ExportedModel(path, estimator, manifest, rows)
    return exports


TYPED_FEATURES: list[FeatureSpec] = [
    FeatureSpec(
        name="store",
        type="category",
        categories=["north", "south"],
        typical="north",
    ),
    FeatureSpec(name="weeks_open", type="integer", typical=5, minimum=0),
    FeatureSpec(name="on_promotion", type="boolean", typical=False),
]


@pytest.fixture(scope="session")
def typed_columns_pipeline(tmp_path_factory: pytest.TempPathFactory) -> ExportedModel:
    """Pipeline with string, ``int64`` and ``bool`` ONNX inputs."""
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import (
        BooleanTensorType,
        Int64TensorType,
        StringTensorType,
    )
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    rng = numpy.random.default_rng(11)
    n = 300
    store = rng.choice(["north", "south"], n)
    weeks = rng.integers(0, 10, n)
    promo = rng.integers(0, 2, n).astype(bool)
    score = 0.3 * weeks + 1.0 * promo - 1.5 + numpy.where(store == "north", 0.5, 0.0)
    labels = numpy.where(score + rng.normal(0, 0.3, n) > 0, "restock", "hold")
    table = numpy.empty((n, 3), dtype=object)
    table[:, 0] = store
    table[:, 1] = weeks
    table[:, 2] = promo
    estimator = Pipeline(
        [
            (
                "columns",
                ColumnTransformer(
                    [
                        ("store", OneHotEncoder(handle_unknown="ignore"), [0]),
                        ("numbers", StandardScaler(), [1, 2]),
                    ]
                ),
            ),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    ).fit(table, labels)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        onnx_model = convert_sklearn(
            estimator,
            initial_types=[
                ("store", StringTensorType([None, 1])),
                ("weeks_open", Int64TensorType([None, 1])),
                ("on_promotion", BooleanTensorType([None, 1])),
            ],
            options={id(estimator): {"zipmap": False}},
        )
    path = _save(onnx_model, tmp_path_factory.mktemp("typed") / "model.onnx")
    manifest = TabularManifest(
        task="classification",
        question="restock",
        instructions="Restock the item now or hold?",
        features=TYPED_FEATURES,
        labels=[str(label) for label in estimator.classes_],
        input_layout="columns",
        model_sha256=decision_model_sha256(path),
    )
    rows: list[dict[str, object]] = [
        {"store": "north", "weeks_open": 7, "on_promotion": True},
        {"store": "south", "weeks_open": 1, "on_promotion": False},
    ]
    return ExportedModel(path, estimator, manifest, rows)
