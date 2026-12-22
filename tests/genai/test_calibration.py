"""Choosing a score threshold from a few labelled examples."""

from __future__ import annotations

import math

import pytest

from tempest_agents.genai import choose_threshold


class TestChooseThreshold:
    def test_highest_cut_that_reaches_the_target(self) -> None:
        choice = choose_threshold(
            [0.9, 0.7, 0.4, 0.2, 0.6, 0.1, 0.05],
            [True, True, True, True, False, False, False],
            target_sensitivity=0.75,
        )
        assert choice.threshold == 0.4
        assert choice.sensitivity == 0.75
        assert choice.specificity == pytest.approx(2 / 3)
        assert (choice.positives, choice.negatives) == (4, 3)

    def test_tied_scores_fall_on_the_same_side(self) -> None:
        """A cut cannot split a tie, so the observed rates count all of it."""
        choice = choose_threshold(
            [0.8, 0.5, 0.5, 0.5],
            [True, True, True, False],
            target_sensitivity=0.6,
        )
        assert choice.threshold == 0.5
        assert choice.sensitivity == 1.0
        assert choice.specificity == 0.0

    def test_target_product_is_not_rounded_up(self) -> None:
        """``0.55 * 100`` is ``55.00000000000001``; 55 positives are enough."""
        scores = [index / 100 for index in range(100)]
        choice = choose_threshold(scores, [True] * 100, target_sensitivity=0.55)
        assert choice.sensitivity == 0.55

    def test_only_positives_has_no_specificity(self) -> None:
        choice = choose_threshold([0.3, 0.6], [True, True], target_sensitivity=1.0)
        assert choice.threshold == 0.3
        assert choice.specificity is None

    @pytest.mark.parametrize("labels", [[], [False, False]])
    def test_without_a_positive_there_is_no_cut(self, labels: list[bool]) -> None:
        with pytest.raises(ValueError, match="positive"):
            choose_threshold([0.5] * len(labels), labels, target_sensitivity=0.9)

    def test_lengths_must_match(self) -> None:
        with pytest.raises(ValueError, match=r"2 scores.*1 label"):
            choose_threshold([0.1, 0.2], [True], target_sensitivity=0.9)

    @pytest.mark.parametrize("target", [0.0, -0.1, 1.1, math.nan])
    def test_target_out_of_range(self, target: float) -> None:
        with pytest.raises(ValueError, match="target_sensitivity"):
            choose_threshold([0.1], [True], target_sensitivity=target)

    def test_nan_score_is_refused(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            choose_threshold([math.nan], [True], target_sensitivity=0.9)
