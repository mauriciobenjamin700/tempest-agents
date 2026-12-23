"""The manifest that tells the tabular backend what an ONNX model means.

An exported scikit-learn model knows its inputs by position or by name and
its outputs as arrays. The manifest adds what a decision needs: the question
the model answers, each feature's type, unit, allowed values and typical
value, the class labels in the model's order, and the SHA-256 of the file.

It travels inside the ONNX file, as the ``metadata_props`` entry
:data:`MANIFEST_METADATA_KEY` written by :func:`write_decision_manifest`, or
in a JSON file next to the model (``model.onnx`` → ``model.decision.json``).

Export classifiers with ZipMap off (``options={id(model): {"zipmap":
False}}`` in ``skl2onnx``): the probabilities then come out as one
``float`` matrix. A ZipMap output (a list of ``{label: probability}``) is
read too, at the cost of building one dictionary per row.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self

from pydantic import ConfigDict, Field, JsonValue, field_validator, model_validator
from tempest_common.errors import ErrorKindEnum, make_error
from tempest_common.schemas import BaseSchema

from tempest_agents.decisions.schemas import ChoiceQuestion, NumberQuestion

MANIFEST_METADATA_KEY: str = "tempest.decision.manifest"
"""``metadata_props`` key that holds the embedded manifest JSON."""

SIDECAR_SUFFIX: str = ".decision.json"
"""Suffix of the manifest file next to the model (``model.decision.json``)."""

OUTPUT_ROLES: frozenset[str] = frozenset({"label", "probabilities", "value"})
"""Keys accepted in :attr:`TabularManifest.outputs`."""

_SHA256_PATTERN: re.Pattern[str] = re.compile(r"^[0-9a-f]{64}$")

FeatureType = Literal["number", "integer", "boolean", "category"]
"""What kind of value a feature takes."""

FeatureValue = float | int | bool | str
"""A feature value after validation."""


class FeatureValueError(ValueError):
    """A feature value that does not fit its :class:`FeatureSpec`.

    Attributes:
        code (str): The ``INVALID_INPUT`` code to report.
    """

    def __init__(self, code: str, message: str) -> None:
        """Keep the code next to the message.

        Args:
            code (str): The ``INVALID_INPUT`` code to report.
            message (str): What is wrong, naming the feature.
        """
        super().__init__(message)
        self.code: str = code


class FeatureSpec(BaseSchema):
    """One input of a tabular model.

    Attributes:
        name (str): Feature name; the ONNX input name in ``columns`` layout.
        type (FeatureType): ``number``, ``integer``, ``boolean`` or
            ``category``.
        description (str): What the feature means, for the agent.
        unit (str | None): Unit of a numeric feature.
        categories (list[str]): Allowed values of a ``category`` feature.
        typical (JsonValue | None): The value the explanation compares
            against; features without one are left out of it.
        minimum (float | None): Smallest accepted value of a numeric
            feature.
        maximum (float | None): Largest accepted value of a numeric feature.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    type: FeatureType
    description: str = ""
    unit: str | None = None
    categories: list[str] = Field(default_factory=list)
    typical: JsonValue | None = None
    minimum: float | None = None
    maximum: float | None = None

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        """Refuse a spec whose parts contradict each other.

        Returns:
            Self: The spec.

        Raises:
            ValueError: When a category feature has fewer than two or
                repeated categories, a non-category feature has categories
                or bounds that do not apply, the bounds are inverted, or the
                typical value does not fit the spec.
        """
        if self.type == "category":
            if len(self.categories) < 2 or len(set(self.categories)) != len(
                self.categories
            ):
                raise ValueError(
                    f"category feature {self.name!r} needs two or more distinct "
                    "categories"
                )
        elif self.categories:
            raise ValueError(f"feature {self.name!r} is {self.type}, not category")
        numeric = self.type in ("number", "integer")
        if not numeric and (self.minimum is not None or self.maximum is not None):
            raise ValueError(f"feature {self.name!r} is {self.type} and has no bounds")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(f"feature {self.name!r} has minimum above maximum")
        if self.typical is not None:
            self.coerce(self.typical)
        return self

    def coerce(self, value: JsonValue) -> FeatureValue:
        """Check a value against the spec and normalize it.

        An ``integer`` accepts a float with no fractional part; ``number``
        and ``integer`` refuse booleans; ``boolean`` accepts only ``True``
        and ``False``.

        Args:
            value (JsonValue): The value received.

        Returns:
            FeatureValue: The value as the model input expects it.

        Raises:
            FeatureValueError: When the value has the wrong type, is not one
                of the categories, or is outside the bounds.
        """
        if self.type == "category":
            if not isinstance(value, str):
                raise FeatureValueError(
                    "DECISION_FEATURE_TYPE",
                    f"feature {self.name!r} takes a string, got {_kind(value)}",
                )
            if value not in self.categories:
                raise FeatureValueError(
                    "DECISION_FEATURE_CATEGORY",
                    f"feature {self.name!r} does not know category {value!r}; "
                    f"known: {self.categories}",
                )
            return value
        if self.type == "boolean":
            if not isinstance(value, bool):
                raise FeatureValueError(
                    "DECISION_FEATURE_TYPE",
                    f"feature {self.name!r} takes true or false, got {_kind(value)}",
                )
            return value
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise FeatureValueError(
                "DECISION_FEATURE_TYPE",
                f"feature {self.name!r} takes a {self.type}, got {_kind(value)}",
            )
        if not math.isfinite(value):
            raise FeatureValueError(
                "DECISION_FEATURE_TYPE",
                f"feature {self.name!r} takes a finite number, got {value}",
            )
        number: float | int = value
        if self.type == "integer":
            if isinstance(value, float) and not value.is_integer():
                raise FeatureValueError(
                    "DECISION_FEATURE_TYPE",
                    f"feature {self.name!r} takes an integer, got {value}",
                )
            number = int(value)
        if (self.minimum is not None and number < self.minimum) or (
            self.maximum is not None and number > self.maximum
        ):
            raise FeatureValueError(
                "DECISION_FEATURE_RANGE",
                f"feature {self.name!r} is {number}, outside "
                f"[{self.minimum}, {self.maximum}]",
            )
        return number

    def json_schema(self) -> dict[str, JsonValue]:
        """Describe the feature as a JSON Schema property.

        Returns:
            dict[str, JsonValue]: ``type``, ``description`` (with the unit in
            parentheses), and ``enum`` or ``minimum``/``maximum`` when set.
        """
        json_type = {
            "number": "number",
            "integer": "integer",
            "boolean": "boolean",
            "category": "string",
        }[self.type]
        description = self.description
        if self.unit:
            description = f"{description} ({self.unit})" if description else self.unit
        schema: dict[str, JsonValue] = {"type": json_type}
        if description:
            schema["description"] = description
        if self.categories:
            schema["enum"] = list(self.categories)
        if self.minimum is not None:
            schema["minimum"] = self.minimum
        if self.maximum is not None:
            schema["maximum"] = self.maximum
        return schema


def _kind(value: JsonValue) -> str:
    """Name the JSON type of a value for an error message.

    Args:
        value (JsonValue): The value.

    Returns:
        str: ``null``, ``boolean``, ``number``, ``string``, ``array`` or
        ``object``.
    """
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


class TabularManifest(BaseSchema):
    """What a tabular ONNX model answers and how to feed it.

    Attributes:
        schema_version (int): Manifest format version; only ``1`` exists.
        task (Literal["classification", "regression"]): What the model
            outputs.
        question (str): Name of the question the model answers, such as
            ``"stock_trend"``.
        instructions (str): The question in words, for the agent.
        features (list[FeatureSpec]): The inputs, in the order of the
            ``matrix`` columns.
        labels (list[str]): Display names of the classes, mapped by
            position to the model's class order (scikit-learn ``classes_``,
            which is the ONNX probability column order): ``labels[i]`` names
            class ``i``, so a model trained on ``0``/``1`` can answer
            ``["no", "yes"]``. One label per class (classification only).
            Integer-class models are always mapped by position, even when
            labels look like class values (``["1", "2"]`` for ``0``/``1``).
            A string-class model whose labels are its own class names in
            another order (almost certainly a manifest mistake that would
            swap every answer) is caught only partly, at prediction: with
            ZipMap on it is refused; with ZipMap off only when a misplaced
            class is the predicted one (``["a", "c", "b"]`` over ``a``/``b``/
            ``c`` passes while the input predicts ``"a"``).
        unit (str | None): Unit of the predicted value (regression).
        input_layout (Literal["matrix", "columns"]): One ``[n, k]`` input
            with the features in order, or one input per feature named after
            it (what ``skl2onnx`` produces for a ``ColumnTransformer``).
        outputs (dict[str, str]): Output names by role (``label``,
            ``probabilities``, ``value``) when they are not the ``skl2onnx``
            defaults.
        model_sha256 (str | None): SHA-256 of the ``.onnx`` file
            (:func:`decision_model_sha256`), checked before the model is
            opened. Required in a sidecar manifest. Ignored, and cleared by
            :func:`write_decision_manifest`, in an embedded one: a digest
            stored inside the file it hashes cannot detect tampering, since
            whoever edits the model rewrites the manifest too.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    task: Literal["classification", "regression"]
    question: str = Field(min_length=1)
    instructions: str
    features: list[FeatureSpec]
    labels: list[str] = Field(default_factory=list)
    unit: str | None = None
    input_layout: Literal["matrix", "columns"]
    outputs: dict[str, str] = Field(default_factory=dict)
    model_sha256: str | None = None

    @field_validator("model_sha256")
    @classmethod
    def _check_sha(cls, value: str | None) -> str | None:
        """Refuse a digest that is not 64 lowercase hex characters.

        Args:
            value (str | None): The digest, or ``None``.

        Returns:
            str | None: The same digest.

        Raises:
            ValueError: When it is malformed.
        """
        if value is not None and not _SHA256_PATTERN.match(value):
            raise ValueError("model_sha256 must be 64 lowercase hex characters")
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        """Refuse a manifest whose parts contradict each other.

        Returns:
            Self: The manifest.

        Raises:
            ValueError: On no features or repeated names, labels that do not
                fit the task, a category feature in ``matrix`` layout, or an
                unknown output role.
        """
        names = [feature.name for feature in self.features]
        if not names:
            raise ValueError("a manifest needs at least one feature")
        if len(set(names)) != len(names):
            raise ValueError("feature names must be unique")
        if self.task == "classification":
            if len(self.labels) < 2 or len(set(self.labels)) != len(self.labels):
                raise ValueError("classification needs two or more distinct labels")
        elif self.labels:
            raise ValueError("regression has no labels")
        if self.input_layout == "matrix" and any(
            feature.type == "category" for feature in self.features
        ):
            raise ValueError(
                "matrix layout takes numbers only; use columns layout for "
                "category features"
            )
        unknown = sorted(set(self.outputs) - OUTPUT_ROLES)
        if unknown:
            raise ValueError(f"unknown output roles: {unknown}")
        return self

    def features_schema(self) -> dict[str, JsonValue]:
        """Describe the expected ``state`` as a JSON Schema object.

        Every feature is required and no other property is allowed, the
        same rules :meth:`check_features` applies.

        Returns:
            dict[str, JsonValue]: The JSON Schema.
        """
        properties: dict[str, JsonValue] = {
            feature.name: feature.json_schema() for feature in self.features
        }
        return {
            "type": "object",
            "properties": properties,
            "required": [feature.name for feature in self.features],
            "additionalProperties": False,
        }

    def to_question(self) -> ChoiceQuestion | NumberQuestion:
        """Build the question this model answers.

        Returns:
            ChoiceQuestion | NumberQuestion: A single-label choice over the
            labels, or a number question in :attr:`unit`.
        """
        if self.task == "classification":
            return ChoiceQuestion(
                instructions=self.instructions, criteria=list(self.labels)
            )
        return NumberQuestion(instructions=self.instructions, unit=self.unit)

    def check_features(
        self, features: Mapping[str, JsonValue]
    ) -> dict[str, FeatureValue]:
        """Validate one row of features against the manifest.

        Args:
            features (Mapping[str, JsonValue]): Feature values by name.

        Returns:
            dict[str, FeatureValue]: The normalized values, in manifest
            order.

        Raises:
            InvalidInputError: Naming the feature, with code
                ``DECISION_FEATURE_MISSING``, ``DECISION_FEATURE_UNKNOWN``,
                ``DECISION_FEATURE_TYPE``, ``DECISION_FEATURE_CATEGORY`` or
                ``DECISION_FEATURE_RANGE`` (or the class registered for
                ``INVALID_INPUT``).
        """
        known = {feature.name for feature in self.features}
        unknown = sorted(set(features) - known)
        if unknown:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"unknown features: {unknown}",
                code="DECISION_FEATURE_UNKNOWN",
            )
        missing = [
            feature.name for feature in self.features if feature.name not in features
        ]
        if missing:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"missing features: {missing}",
                code="DECISION_FEATURE_MISSING",
            )
        row: dict[str, FeatureValue] = {}
        for feature in self.features:
            try:
                row[feature.name] = feature.coerce(features[feature.name])
            except FeatureValueError as exc:
                raise make_error(
                    ErrorKindEnum.INVALID_INPUT, str(exc), code=exc.code
                ) from None
        return row


_CHUNK_SIZE: int = 1 << 20


def decision_model_sha256(onnx_path: Path) -> str:
    """Compute the SHA-256 of a model file, streamed in chunks.

    This is the value a sidecar manifest's ``model_sha256`` and the
    ``expected_sha256`` of :meth:`TabularDecisionModel.load` hold: the
    digest of the whole file, equal to ``sha256sum``.

    Args:
        onnx_path (Path): The ``.onnx`` file.

    Returns:
        str: 64 lowercase hex characters.

    Raises:
        InvalidInputError: With code ``DECISION_MODEL_FILE`` when the file
            cannot be read (or the class registered for ``INVALID_INPUT``).
    """
    digest = hashlib.sha256()
    try:
        with Path(onnx_path).open("rb") as stream:
            while chunk := stream.read(_CHUNK_SIZE):
                digest.update(chunk)
    except OSError as exc:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"cannot read the model file {onnx_path}: {exc.strerror or exc}",
            code="DECISION_MODEL_FILE",
        ) from exc
    return digest.hexdigest()


def write_decision_manifest(onnx_path: Path, manifest: TabularManifest) -> None:
    """Embed the manifest in the ONNX file, replacing a previous one.

    The manifest is stored as the ``metadata_props`` entry
    :data:`MANIFEST_METADATA_KEY` with ``model_sha256`` cleared: a digest
    kept inside the file it describes cannot detect a change to that file.
    Pin the digest of the final file with ``expected_sha256`` at load
    instead. The file is replaced atomically and keeps its permissions.

    Args:
        onnx_path (Path): The exported ``.onnx`` file.
        manifest (TabularManifest): The manifest to embed.

    Raises:
        InvalidInputError: With code ``DECISION_MODEL_FILE`` when the file
            cannot be read or is not an ONNX model (or the class registered
            for ``INVALID_INPUT``). The file is left untouched.
        ImportError: When ``onnx`` is not installed (extra
            ``decision-tabular``).
    """
    import onnx

    onnx_path = Path(onnx_path)
    try:
        model = onnx.load(str(onnx_path), load_external_data=False)
    except ImportError:
        raise
    except Exception as exc:
        raise make_error(
            ErrorKindEnum.INVALID_INPUT,
            f"{onnx_path} is not an ONNX model: {exc}",
            code="DECISION_MODEL_FILE",
        ) from exc
    kept = [
        entry for entry in model.metadata_props if entry.key != MANIFEST_METADATA_KEY
    ]
    del model.metadata_props[:]
    model.metadata_props.extend(kept)
    item = model.metadata_props.add()
    item.key = MANIFEST_METADATA_KEY
    item.value = manifest.model_copy(update={"model_sha256": None}).model_dump_json()
    handle, temporary = tempfile.mkstemp(
        prefix=f".{onnx_path.name}.", dir=onnx_path.parent
    )
    try:
        with os.fdopen(handle, "wb") as target:
            target.write(model.SerializeToString())
        os.chmod(temporary, stat.S_IMODE(onnx_path.stat().st_mode))
        os.replace(temporary, onnx_path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


__all__: list[str] = [
    "MANIFEST_METADATA_KEY",
    "OUTPUT_ROLES",
    "SIDECAR_SUFFIX",
    "FeatureSpec",
    "FeatureType",
    "FeatureValue",
    "FeatureValueError",
    "TabularManifest",
    "decision_model_sha256",
    "write_decision_manifest",
]
