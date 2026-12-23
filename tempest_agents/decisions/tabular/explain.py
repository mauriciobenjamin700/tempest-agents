"""Typical-value explanation of a tabular prediction.

For each feature with a ``typical`` value, the model is run again with that
one feature set to it and every other feature unchanged. The difference
between the prediction and the prediction at the typical value says how much
that feature, as it is now, pulls the answer. All rows go through the model
in one batch of ``k + 1`` rows: the original and one per explained feature
(one call per row when the model's batch dimension is fixed at 1).

It is an approximation: one feature moves at a time, so interactions between
features are not seen, and it is not SHAP.
"""

from __future__ import annotations

from collections.abc import Sequence

from tempest_agents.decisions.schemas import DecisionExplanation, FeatureEffect
from tempest_agents.decisions.tabular.manifest import (
    FeatureSpec,
    FeatureValue,
    TabularManifest,
)

_NOTE: str = (
    "Approximate: each feature was set alone to its typical value and the "
    "model run again; this is not SHAP and ignores interactions between "
    "features. delta is the prediction minus the prediction at the typical "
    "value, {target}. Effects are sorted by size."
)


def typical_value_rows(
    manifest: TabularManifest, row: dict[str, FeatureValue]
) -> tuple[list[dict[str, FeatureValue]], list[FeatureSpec]]:
    """Build the batch the explanation needs.

    Args:
        manifest (TabularManifest): The model's manifest.
        row (dict[str, FeatureValue]): The validated features.

    Returns:
        tuple[list[dict[str, FeatureValue]], list[FeatureSpec]]: The rows to
        run, the original first and then one per explained feature, and the
        features explained, in the same order.
    """
    rows: list[dict[str, FeatureValue]] = [row]
    explained: list[FeatureSpec] = []
    for feature in manifest.features:
        if feature.typical is None:
            continue
        rows.append({**row, feature.name: feature.coerce(feature.typical)})
        explained.append(feature)
    return rows, explained


def explain_by_typical_values(
    explained: Sequence[FeatureSpec],
    predictions: Sequence[float],
    *,
    label: str | None,
    unit: str | None,
) -> DecisionExplanation | None:
    """Turn the batch predictions into feature effects.

    Args:
        explained (Sequence[FeatureSpec]): The features explained, in batch
            order.
        predictions (Sequence[float]): One prediction per batch row: the
            probability of the chosen label (classification) or the value
            (regression), the original row first.
        label (str | None): The chosen label, for a classification.
        unit (str | None): Unit of the value, for a regression.

    Returns:
        DecisionExplanation | None: Effects sorted by ``abs(delta)``, largest
        first, or ``None`` when no feature has a typical value.
    """
    if not explained:
        return None
    base = predictions[0]
    effects = [
        FeatureEffect(
            feature=feature.name,
            typical=feature.typical,
            prediction_at_typical=at_typical,
            delta=base - at_typical,
        )
        for feature, at_typical in zip(explained, predictions[1:], strict=True)
    ]
    effects.sort(key=lambda effect: abs(effect.delta), reverse=True)
    if label is not None:
        target = f"as the probability of {label!r} (0.10 is 10 percentage points)"
    else:
        target = f"in {unit}" if unit else "in the units of the prediction"
    return DecisionExplanation(
        method="typical_value", effects=effects, note=_NOTE.format(target=target)
    )


__all__: list[str] = [
    "explain_by_typical_values",
    "typical_value_rows",
]
