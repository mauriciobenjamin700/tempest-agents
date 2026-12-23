"""Decision model over a tabular ONNX export (scikit-learn, boosting).

The team trains and exports the model; this backend loads the ``.onnx``
file with its :class:`~tempest_agents.decisions.TabularManifest`, checks
the file digest before ONNX Runtime opens it, validates every request
against the manifest, and runs the model through
``ort_vision_sdk.OrtSession`` off the event loop. ``ort_vision_sdk`` and
``numpy`` are imported on first use (extra ``decision-tabular``).
"""

from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self

from pydantic import JsonValue, ValidationError
from tempest_common.errors import ErrorKindEnum, make_error

from tempest_agents.decisions.errors import DecisionBackendError
from tempest_agents.decisions.schemas import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    NumberAnswer,
    NumberQuestion,
    Question,
)
from tempest_agents.decisions.tabular.explain import (
    explain_by_typical_values,
    typical_value_rows,
)
from tempest_agents.decisions.tabular.manifest import (
    MANIFEST_METADATA_KEY,
    SIDECAR_SUFFIX,
    FeatureValue,
    TabularManifest,
    decision_model_sha256,
)

if TYPE_CHECKING:
    import numpy
    from ort_vision_sdk import OrtSession, ProviderSpec

_MAX_MANIFEST_BYTES: int = 4 << 20
_PROBABILITY_SLACK: float = 1e-6
_TIE: float = 1e-7
_DEFAULT_LABEL_OUTPUTS: tuple[str, ...] = ("label", "output_label")
_DEFAULT_PROBABILITY_OUTPUTS: tuple[str, ...] = ("probabilities", "output_probability")
_DEFAULT_VALUE_OUTPUTS: tuple[str, ...] = ("variable",)
_NUMPY_DTYPES: dict[str, str] = {
    "tensor(float)": "float32",
    "tensor(double)": "float64",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(bool)": "bool",
    "tensor(string)": "object",
}
_CASTS: dict[str, type[float] | type[int] | type[bool]] = {
    "float32": float,
    "float64": float,
    "int64": int,
    "int32": int,
    "bool": bool,
}
_ACCEPTED_DTYPES: dict[str, frozenset[str]] = {
    "number": frozenset({"tensor(float)", "tensor(double)"}),
    "integer": frozenset(
        {"tensor(float)", "tensor(double)", "tensor(int64)", "tensor(int32)"}
    ),
    "boolean": frozenset(
        {
            "tensor(float)",
            "tensor(double)",
            "tensor(int64)",
            "tensor(int32)",
            "tensor(bool)",
        }
    ),
    "category": frozenset({"tensor(string)"}),
}


def _manifest_error(message: str) -> BaseException:
    """Build the error for a manifest that cannot be used.

    Args:
        message (str): What is wrong.

    Returns:
        BaseException: ``INVALID_INPUT`` with code ``DECISION_MANIFEST``.
    """
    return make_error(ErrorKindEnum.INVALID_INPUT, message, code="DECISION_MANIFEST")


def _parse_manifest(text: str, source: str) -> TabularManifest:
    """Parse manifest JSON.

    Args:
        text (str): The JSON.
        source (str): Where it came from, for the message.

    Returns:
        TabularManifest: The manifest.

    Raises:
        InvalidInputError: With code ``DECISION_MANIFEST`` when it is not a
            valid manifest (or the class registered for ``INVALID_INPUT``).
    """
    try:
        return TabularManifest.model_validate_json(text)
    except ValidationError as exc:
        raise _manifest_error(f"invalid manifest in {source}: {exc}") from None


def _read_sidecar(path: Path) -> TabularManifest:
    """Read a manifest JSON file.

    Args:
        path (Path): The file.

    Returns:
        TabularManifest: The manifest.

    Raises:
        InvalidInputError: With code ``DECISION_MANIFEST`` when it cannot be
            read, is too large or is not a valid manifest (or the class
            registered for ``INVALID_INPUT``).
    """
    try:
        if path.stat().st_size > _MAX_MANIFEST_BYTES:
            raise _manifest_error(f"manifest {path} is larger than 4 MiB")
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise _manifest_error(f"cannot read manifest {path}: {exc}") from None
    return _parse_manifest(text, str(path))


@dataclass(frozen=True)
class _Input:
    """How one ONNX input is fed.

    Attributes:
        name (str): ONNX input name.
        dtype (str): NumPy dtype name.
        rank (int): ``1`` for ``[n]``, ``2`` for ``[n, width]``.
        features (tuple[str, ...]): Features that fill it, in column order.
    """

    name: str
    dtype: str
    rank: int
    features: tuple[str, ...]


def _bind_inputs(session: OrtSession, manifest: TabularManifest) -> list[_Input]:
    """Match the manifest features to the session inputs.

    Args:
        session (OrtSession): The open session.
        manifest (TabularManifest): The manifest.

    Returns:
        list[_Input]: One entry per ONNX input.

    Raises:
        InvalidInputError: With code ``DECISION_MANIFEST`` when the layout,
            names, widths or types do not fit the model (or the class
            registered for ``INVALID_INPUT``).
    """
    names = session.input_names
    dtypes = session.input_dtypes
    shapes = session.input_shapes
    if manifest.input_layout == "matrix":
        if len(names) != 1:
            raise _manifest_error(
                f"matrix layout needs one model input, the model has {names}"
            )
        shape = shapes[0]
        width = len(manifest.features)
        if len(shape) != 2 or (isinstance(shape[1], int) and shape[1] != width):
            raise _manifest_error(
                f"the model input has shape {shape}; the manifest lists "
                f"{width} features"
            )
        if dtypes[0] not in ("tensor(float)", "tensor(double)"):
            raise _manifest_error(
                f"matrix layout needs a float input, the model takes {dtypes[0]}"
            )
        return [
            _Input(
                name=names[0],
                dtype=_NUMPY_DTYPES[dtypes[0]],
                rank=2,
                features=tuple(feature.name for feature in manifest.features),
            )
        ]
    by_name = {feature.name: feature for feature in manifest.features}
    if set(names) != set(by_name):
        raise _manifest_error(
            f"columns layout needs one model input per feature; model inputs "
            f"{sorted(names)}, features {sorted(by_name)}"
        )
    bound: list[_Input] = []
    for name, dtype, shape in zip(names, dtypes, shapes, strict=True):
        feature = by_name[name]
        if dtype not in _ACCEPTED_DTYPES[feature.type]:
            raise _manifest_error(
                f"feature {name!r} is {feature.type}; the model input takes {dtype}"
            )
        if len(shape) not in (1, 2) or (
            len(shape) == 2 and isinstance(shape[1], int) and shape[1] != 1
        ):
            raise _manifest_error(
                f"model input {name!r} has shape {shape}; one column expected"
            )
        bound.append(
            _Input(
                name=name,
                dtype=_NUMPY_DTYPES[dtype],
                rank=len(shape),
                features=(name,),
            )
        )
    return bound


def _pick_output(
    available: Sequence[str],
    configured: str | None,
    defaults: Sequence[str],
    role: str,
    *,
    required: bool,
) -> str | None:
    """Find the output that plays a role.

    Args:
        available (Sequence[str]): Session output names.
        configured (str | None): Name given in the manifest.
        defaults (Sequence[str]): ``skl2onnx`` default names to try.
        role (str): The role, for the message.
        required (bool): Whether the model must have it.

    Returns:
        str | None: The output name, or ``None`` when optional and absent.

    Raises:
        InvalidInputError: With code ``DECISION_MANIFEST`` when a configured
            name does not exist or a required output cannot be found (or the
            class registered for ``INVALID_INPUT``).
    """
    if configured is not None:
        if configured not in available:
            raise _manifest_error(
                f"output {configured!r} ({role}) is not one of {list(available)}"
            )
        return configured
    for name in defaults:
        if name in available:
            return name
    if required:
        raise _manifest_error(
            f"cannot find the {role} output among {list(available)}; name it in "
            f'the manifest outputs["{role}"]'
        )
    return None


class TabularDecisionModel:
    """A :class:`~tempest_agents.decisions.DecisionModel` over a tabular ONNX file.

    It answers one question, :attr:`TabularManifest.question`: a classifier
    with a single-label :class:`ChoiceAnswer` over the manifest labels, a
    regressor with a :class:`NumberAnswer`. When features declare a
    ``typical`` value the answer carries a typical-value explanation, at
    the cost of one extra batch row per such feature.

    Attributes:
        manifest (TabularManifest): What the model answers and takes.
    """

    def __init__(self, session: OrtSession, manifest: TabularManifest) -> None:
        """Wrap an open session; prefer :meth:`load`, which checks the file.

        Args:
            session (OrtSession): The session over the model.
            manifest (TabularManifest): Its manifest.

        Raises:
            InvalidInputError: With code ``DECISION_MANIFEST`` when the
                manifest does not fit the model's inputs or outputs (or the
                class registered for ``INVALID_INPUT``).
        """
        self.manifest: TabularManifest = manifest
        self._session: OrtSession = session
        self._inputs: list[_Input] = _bind_inputs(session, manifest)
        self._one_row: bool = any(
            shape and shape[0] == 1 for shape in session.input_shapes
        )
        available = session.output_names
        if manifest.task == "classification":
            self._label_output: str | None = _pick_output(
                available,
                manifest.outputs.get("label"),
                _DEFAULT_LABEL_OUTPUTS,
                "label",
                required=False,
            )
            self._main_output: str = str(
                _pick_output(
                    available,
                    manifest.outputs.get("probabilities"),
                    _DEFAULT_PROBABILITY_OUTPUTS,
                    "probabilities",
                    required=True,
                )
            )
        else:
            self._label_output = None
            defaults = (
                list(available) if len(available) == 1 else _DEFAULT_VALUE_OUTPUTS
            )
            self._main_output = str(
                _pick_output(
                    available,
                    manifest.outputs.get("value"),
                    defaults,
                    "value",
                    required=True,
                )
            )

    @classmethod
    def load(
        cls,
        onnx_path: Path,
        *,
        manifest_path: Path | None = None,
        providers: list[ProviderSpec] | None = None,
        expected_sha256: str | None = None,
    ) -> Self:
        """Check and open an exported model.

        Integrity: pass ``expected_sha256`` (the
        :func:`~tempest_agents.decisions.decision_model_sha256` of the final
        file, kept outside it, e.g. in configuration) — the recommended
        check. A sidecar manifest's ``model_sha256`` is checked too. Both are
        compared with the SHA-256 of the whole file, streamed, before ONNX
        Runtime opens it; the ``model_sha256`` of an embedded manifest is
        ignored. ONNX Runtime then reopens the file by path, so a file
        swapped between the check and the open is not detected. External
        data files (tensors stored next to the model) are not covered by
        ``expected_sha256``.

        The manifest is the sidecar (``manifest_path``, or
        ``<name>.decision.json`` next to the model when it exists) and/or
        the one embedded in the ONNX metadata; when both exist they must be
        equal, ``model_sha256`` aside.

        Synchronous: hashing and opening the session block, so call it at
        startup or through ``asyncio.to_thread``.

        Args:
            onnx_path (Path): The ``.onnx`` file.
            manifest_path (Path | None): A manifest JSON file; defaults to
                the sidecar next to the model, when it exists.
            providers (list[ProviderSpec] | None): ONNX Runtime execution
                providers; ``None`` lets ``ort_vision_sdk`` pick.
            expected_sha256 (str | None): SHA-256 the whole file must have.

        Returns:
            Self: The loaded model.

        Raises:
            InvalidInputError: With code ``DECISION_MODEL_FILE`` when the
                file is missing or not ONNX, ``DECISION_MANIFEST`` when there
                is no manifest, it is invalid, a sidecar has no
                ``model_sha256``, the embedded and the sidecar manifests
                differ or it does not fit the model, and
                ``DECISION_MODEL_SHA256`` when a digest does not match (or
                the class registered for ``INVALID_INPUT``).
            ImportError: When ``ort_vision_sdk`` is not installed (extra
                ``decision-tabular``).
        """
        from ort_vision_sdk import ModelLoadError, OrtSession

        onnx_path = Path(onnx_path)
        if not onnx_path.is_file():
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"model file not found: {onnx_path}",
                code="DECISION_MODEL_FILE",
            )
        sidecar_path = manifest_path
        if sidecar_path is None:
            candidate = onnx_path.with_suffix(SIDECAR_SUFFIX)
            sidecar_path = candidate if candidate.exists() else None
        sidecar = _read_sidecar(sidecar_path) if sidecar_path is not None else None
        if sidecar is not None and sidecar.model_sha256 is None:
            raise _manifest_error(
                f"the manifest {sidecar_path} has no model_sha256; a sidecar "
                "manifest must pin the model file"
            )
        pins = [
            ("expected_sha256", expected_sha256),
            ("the manifest's model_sha256", sidecar.model_sha256 if sidecar else None),
        ]
        if any(pin is not None for _, pin in pins):
            actual = decision_model_sha256(onnx_path)
            for source, pin in pins:
                if pin is not None and pin.lower() != actual:
                    raise make_error(
                        ErrorKindEnum.INVALID_INPUT,
                        f"{onnx_path} has SHA-256 {actual}; {source} is {pin}",
                        code="DECISION_MODEL_SHA256",
                    )
        try:
            session = OrtSession(onnx_path, providers=providers)
        except ModelLoadError as exc:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"ONNX Runtime cannot load {onnx_path}: {exc}",
                code="DECISION_MODEL_FILE",
            ) from exc
        text = session.metadata.get(MANIFEST_METADATA_KEY)
        embedded = (
            _parse_manifest(text, f"{onnx_path} metadata") if text is not None else None
        )
        if (
            embedded is not None
            and sidecar is not None
            and embedded.model_copy(update={"model_sha256": None})
            != sidecar.model_copy(update={"model_sha256": None})
        ):
            raise _manifest_error(
                f"the manifest embedded in {onnx_path} and {sidecar_path} differ"
            )
        manifest = sidecar or embedded
        if manifest is None:
            raise _manifest_error(
                f"no manifest: {onnx_path} embeds none and "
                f"{onnx_path.with_suffix(SIDECAR_SUFFIX)} does not exist"
            )
        return cls(session, manifest)

    async def decide(self, request: DecisionRequest, /) -> DecisionResponse:
        """Answer the model's own question about the features in ``state``.

        Args:
            request (DecisionRequest): ``state`` is the feature object; every
                question must be the manifest's question, asked as a
                single-label choice over the labels (classification) or as a
                number (regression).

        Returns:
            DecisionResponse: One answer per question.

        Raises:
            InvalidInputError: With code ``DECISION_STATE`` when ``state`` is
                not an object, ``DECISION_QUESTION`` when a question is not
                one this model answers, or a ``DECISION_FEATURE_*`` code
                naming the feature (or the class registered for
                ``INVALID_INPUT``).
            DecisionBackendError: When the model fails or its outputs do not
                match the manifest.
        """
        if not isinstance(request.state, dict):
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                "a tabular model takes state as an object of features",
                code="DECISION_STATE",
            )
        for name, question in request.questions.items():
            self._check_question(name, question)
        if not request.questions:
            return DecisionResponse(answers={})
        answer = await self.predict(request.state)
        return DecisionResponse(answers=dict.fromkeys(request.questions, answer))

    async def predict(
        self, features: Mapping[str, JsonValue]
    ) -> ChoiceAnswer | NumberAnswer:
        """Predict from one row of features.

        Args:
            features (Mapping[str, JsonValue]): Every manifest feature by
                name, and nothing else.

        Returns:
            ChoiceAnswer | NumberAnswer: Probabilities per label, or the
            predicted value; with an explanation when features have typical
            values.

        Raises:
            InvalidInputError: With a ``DECISION_FEATURE_*`` code naming the
                feature (or the class registered for ``INVALID_INPUT``).
            DecisionBackendError: When the model fails or its outputs do not
                match the manifest.
        """
        row = self.manifest.check_features(features)
        rows, explained = typical_value_rows(self.manifest, row)
        outputs = await self._run(rows)
        if self.manifest.task == "regression":
            values = self._values(outputs[0], len(rows))
            return NumberAnswer(
                number=values[0],
                explanation=explain_by_typical_values(
                    explained, values, label=None, unit=self.manifest.unit
                ),
            )
        matrix = self._probabilities(outputs[0], len(rows))
        if self._label_output is not None:
            self._check_label_order(matrix[0], outputs[1])
        first = matrix[0]
        chosen = max(range(len(first)), key=first.__getitem__)
        label = self.manifest.labels[chosen]
        return ChoiceAnswer(
            choice=label,
            probabilities=dict(zip(self.manifest.labels, first, strict=True)),
            explanation=explain_by_typical_values(
                explained,
                [probabilities[chosen] for probabilities in matrix],
                label=label,
                unit=None,
            ),
        )

    def _check_question(self, name: str, question: Question) -> None:
        """Refuse a question this model does not answer.

        Args:
            name (str): The question name.
            question (Question): The question.

        Raises:
            InvalidInputError: With code ``DECISION_QUESTION`` (or the class
                registered for ``INVALID_INPUT``).
        """
        manifest = self.manifest
        problem: str | None = None
        if name != manifest.question:
            problem = f"this model answers only {manifest.question!r}"
        elif manifest.task == "regression":
            if not isinstance(question, NumberQuestion):
                problem = (
                    f"it is a {question.type} question; this model answers a number"
                )
        elif not isinstance(question, ChoiceQuestion):
            problem = f"it is a {question.type} question; this model answers a choice"
        elif question.multiple:
            problem = "this model picks a single label"
        elif sorted(question.criteria) != sorted(manifest.labels):
            problem = (
                f"its options {sorted(question.criteria)} are not the model's "
                f"labels {sorted(manifest.labels)}"
            )
        if problem is not None:
            raise make_error(
                ErrorKindEnum.INVALID_INPUT,
                f"cannot answer question {name!r}: {problem}",
                code="DECISION_QUESTION",
            )

    def _feeds(
        self, rows: Sequence[dict[str, FeatureValue]]
    ) -> dict[str, numpy.ndarray]:
        """Build the input arrays for a batch.

        Args:
            rows (Sequence[dict[str, FeatureValue]]): Validated rows.

        Returns:
            dict[str, numpy.ndarray]: Arrays by input name.
        """
        import numpy

        feeds: dict[str, numpy.ndarray] = {}
        for bound in self._inputs:
            cast = _CASTS.get(bound.dtype)
            table = [
                [
                    row[name] if cast is None else cast(row[name])
                    for name in bound.features
                ]
                for row in rows
            ]
            array = numpy.array(table, dtype=bound.dtype)
            feeds[bound.name] = array if bound.rank == 2 else array.reshape(-1)
        return feeds

    async def _run(self, rows: Sequence[dict[str, FeatureValue]]) -> list[object]:
        """Run a batch and return the main output, then the label output.

        Args:
            rows (Sequence[dict[str, FeatureValue]]): Validated rows.

        Returns:
            list[object]: The outputs as ONNX Runtime returned them.

        Raises:
            DecisionBackendError: When ONNX Runtime fails.
        """
        from ort_vision_sdk import InferenceError

        names = [self._main_output]
        if self._label_output is not None:
            names.append(self._label_output)
        batches = [[row] for row in rows] if self._one_row and len(rows) > 1 else [rows]
        results: list[list[object]] = []
        for batch in batches:
            try:
                results.append(
                    list(
                        await self._session.async_run(
                            self._feeds(batch), output_names=names
                        )
                    )
                )
            except InferenceError as exc:
                raise DecisionBackendError(f"the tabular model failed: {exc}") from exc
        if len(results) == 1:
            return results[0]
        return [
            _concatenate([result[index] for result in results])
            for index in range(len(names))
        ]

    def _probabilities(self, output: object, count: int) -> list[list[float]]:
        """Read class probabilities, from a matrix or from ZipMap.

        The manifest labels name the model's classes by position: column
        ``i`` of the probability matrix, or the ``i``-th ZipMap key in class
        order (integers numerically, strings lexicographically, the order
        scikit-learn's ``classes_`` and ``skl2onnx`` use), is ``labels[i]``.

        Args:
            output (object): The probabilities output.
            count (int): Rows in the batch.

        Returns:
            list[list[float]]: One row per batch row, in label order.

        Raises:
            DecisionBackendError: When the model has a different number of
                classes than the manifest has labels, or its class names are
                the labels in another order.
        """
        labels = self.manifest.labels
        rows: list[list[float]] = []
        if isinstance(output, list):
            for item in output:
                if not isinstance(item, dict):
                    raise DecisionBackendError("unexpected probabilities output")
                keys = sorted(item, key=_class_order)
                self._check_class_count(len(keys))
                names = [key for key in keys if isinstance(key, str)]
                if (
                    len(names) == len(keys)
                    and set(names) == set(labels)
                    and names != labels
                ):
                    raise DecisionBackendError(
                        f"the model's classes are {names} in class order; the "
                        f"manifest lists them as {labels}"
                    )
                rows.append([float(item[key]) for key in keys])
        else:
            shape = getattr(output, "shape", None)
            if shape is None or len(shape) != 2:
                raise DecisionBackendError(f"probabilities of shape {shape}")
            self._check_class_count(int(shape[1]))
            rows = [[float(value) for value in line] for line in output.tolist()]  # type: ignore[attr-defined]
        if len(rows) != count:
            raise DecisionBackendError(f"{len(rows)} rows of output for {count} inputs")
        return [[_clamp(value) for value in line] for line in rows]

    def _check_class_count(self, classes: int) -> None:
        """Refuse a model whose class count differs from the label count.

        Args:
            classes (int): Number of classes the model outputs.

        Raises:
            DecisionBackendError: When it is not ``len(labels)``.
        """
        if classes != len(self.manifest.labels):
            raise DecisionBackendError(
                f"the model has {classes} classes and the manifest "
                f"{len(self.manifest.labels)} labels {self.manifest.labels}; "
                "labels name the classes by position"
            )

    def _check_label_order(self, first: Sequence[float], labels_output: object) -> None:
        """Catch labels that are the class names listed in another order.

        Labels map to classes by position, so they may be any names. Only a
        string class output is checked (an integer class is always
        positional). When the predicted class name is itself one of the
        labels, it must be the
        label at the column with the highest probability; otherwise the
        manifest lists the model's own class names out of order.

        Args:
            first (Sequence[float]): Probabilities of the first row.
            labels_output (object): The label output.

        Raises:
            DecisionBackendError: When they disagree.
        """
        ranked = sorted(first, reverse=True)
        if len(ranked) > 1 and ranked[0] - ranked[1] <= _TIE:
            return
        predicted: object = next(iter(labels_output))  # type: ignore[call-overload]
        if not isinstance(predicted, str):
            return
        expected = self.manifest.labels[first.index(ranked[0])]
        if predicted in self.manifest.labels and predicted != expected:
            raise DecisionBackendError(
                f"the model predicts {predicted!r} where the manifest labels say "
                f"{expected!r}; labels must follow the model's class order"
            )

    def _values(self, output: object, count: int) -> list[float]:
        """Read regression values.

        Args:
            output (object): The value output.
            count (int): Rows in the batch.

        Returns:
            list[float]: One value per batch row.

        Raises:
            DecisionBackendError: When the output is not one value per row.
        """
        size = getattr(output, "size", None)
        if size != count:
            raise DecisionBackendError(
                f"{size} values for {count} inputs; a regressor outputs one each"
            )
        return [float(value) for value in output.reshape(-1).tolist()]  # type: ignore[attr-defined]


def _class_order(key: object) -> tuple[int, int, str]:
    """Sort key that puts ZipMap class keys in the model's class order.

    Args:
        key (object): An ``int`` or ``str`` class key.

    Returns:
        tuple[int, int, str]: Integers first, numerically; then strings.
    """
    if isinstance(key, str):
        return (1, 0, key)
    try:
        return (0, operator.index(key), "")  # type: ignore[arg-type]
    except TypeError:
        return (1, 0, str(key))


def _clamp(value: float) -> float:
    """Pull a probability that rounding pushed just outside ``[0, 1]`` back in.

    Args:
        value (float): The probability.

    Returns:
        float: The value, clamped when within ``1e-6`` of the interval;
        unchanged otherwise, so a real defect still fails validation.
    """
    if -_PROBABILITY_SLACK <= value < 0.0:
        return 0.0
    if 1.0 < value <= 1.0 + _PROBABILITY_SLACK:
        return 1.0
    return value


def _concatenate(parts: Sequence[object]) -> object:
    """Join the outputs of one-row runs.

    Args:
        parts (Sequence[object]): Arrays or ZipMap lists, one per run.

    Returns:
        object: One array or list for the whole batch.
    """
    import numpy

    if all(isinstance(part, list) for part in parts):
        return [item for part in parts for item in part]  # type: ignore[attr-defined]
    return numpy.concatenate(list(parts), axis=0)


__all__: list[str] = [
    "TabularDecisionModel",
]
