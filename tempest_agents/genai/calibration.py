"""Choose a decision threshold from labelled scores.

A threshold picked on one kind of data does not have to hold on another: a
moderation model tuned on forum posts may rank support tickets just as well
and still cut them in the wrong place. :func:`choose_threshold` picks the cut
from examples of the data it will be used on. Pure Python, no extra needed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from pydantic import Field
from tempest_common.schemas import BaseSchema

_ROUNDING_SLACK: float = 1e-9
"""Absorbs float error in ``target * positives`` (``0.55 * 100`` > 55)."""


class ThresholdChoice(BaseSchema):
    """A threshold and how it did on the examples it was chosen from.

    Attributes:
        threshold (float): The cut; a score ``>=`` it is flagged.
        sensitivity (float): Fraction of the positives it flags.
        specificity (float | None): Fraction of the negatives it leaves
            alone, or ``None`` when there was no negative example.
        positives (int): Positive examples given.
        negatives (int): Negative examples given.
    """

    threshold: float = Field(description="Scores at or above it are flagged.")
    sensitivity: float = Field(description="Fraction of positives flagged.")
    specificity: float | None = Field(
        description="Fraction of negatives not flagged; null without negatives.",
    )
    positives: int = Field(description="Positive examples given.")
    negatives: int = Field(description="Negative examples given.")


def choose_threshold(
    scores: Sequence[float],
    labels: Sequence[bool],
    *,
    target_sensitivity: float,
) -> ThresholdChoice:
    """Return the highest threshold that flags enough of the positives.

    The rates in the result describe **these examples**, not the data to
    come. With few positives the cut is a rough estimate: even one that
    flags all ``n`` of them only supports "sensitivity is at least 0.90"
    with confidence ``1 - 0.9 ** n``, which takes 22 positives to reach 90%.

    Args:
        scores (Sequence[float]): One score per example, higher meaning
            more likely positive.
        labels (Sequence[bool]): ``True`` for each example that should be
            flagged, aligned with ``scores``.
        target_sensitivity (float): Fraction of the positives to flag, in
            ``(0, 1]``.

    Returns:
        ThresholdChoice: The cut and its observed rates. Tied scores fall
        on the same side of it, so ``sensitivity`` can exceed the target.

    Raises:
        ValueError: When the lengths differ, the target is out of range, a
            score is not finite, or no example is positive.
    """
    if len(scores) != len(labels):
        raise ValueError(f"got {len(scores)} scores for {len(labels)} label(s)")
    if not 0.0 < target_sensitivity <= 1.0:
        raise ValueError(
            f"target_sensitivity must be in (0, 1], got {target_sensitivity}"
        )
    if not all(math.isfinite(score) for score in scores):
        raise ValueError("scores must be finite numbers")
    pairs = list(zip(scores, labels, strict=True))
    positives = sorted((score for score, label in pairs if label), reverse=True)
    negatives = [score for score, label in pairs if not label]
    if not positives:
        raise ValueError("a threshold needs at least one positive example")
    needed = max(1, math.ceil(target_sensitivity * len(positives) - _ROUNDING_SLACK))
    threshold = float(positives[needed - 1])
    return ThresholdChoice(
        threshold=threshold,
        sensitivity=sum(score >= threshold for score in positives) / len(positives),
        specificity=(
            sum(score < threshold for score in negatives) / len(negatives)
            if negatives
            else None
        ),
        positives=len(positives),
        negatives=len(negatives),
    )


__all__: list[str] = [
    "ThresholdChoice",
    "choose_threshold",
]
