"""Check explicit requirement-rejection scores in trimming and optimization.

Positive infinity is a rejected design's rank. Ordering retains that semantic
signal. NaN and negative infinity remain invalid ordinary ranking inputs.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import (
    Box,
    BoxSsoOptions,
    ComponentLayout,
    ComponentSsoOptions,
    DesignEvaluation,
    LeannessPolicy,
    SamplingResult,
    TrimmingOrderMode,
    optimize_box,
    optimize_components,
    trimming_order,
)


def test_explicit_rejection_sorts_with_stable_ties_in_both_orders() -> None:
    """Infinite rejections sort last ascending and first descending, retaining row order."""
    ordered = trimming_order([True, True, True], [np.inf, 2.0, np.inf])
    np.testing.assert_array_equal(ordered, [[1, 0], [0, 2], [2, 1]])


def test_custom_order_receives_and_handles_explicit_rejection_scores() -> None:
    """A supplied ranking function receives the same positive-infinity rejection signal."""
    ordered = trimming_order(
        [True, False, True],
        [np.inf, -1.0, 2.0],
        order_preference=lambda scores: np.argsort(scores, kind="stable"),
    )
    np.testing.assert_array_equal(ordered, [[2], [0]])


@pytest.mark.parametrize("invalid", [np.nan, -np.inf])
def test_undefined_ordinary_scores_still_raise(invalid: float) -> None:
    """Unavailable or invalid ordinary scores cannot enter a trimming order."""
    with pytest.raises(ValueError, match="score"):
        trimming_order([True], [invalid], mode=TrimmingOrderMode.LOW_TO_HIGH)


@pytest.mark.parametrize("component", [False, True])
def test_optimizer_trims_infinite_requirement_rejection(component: bool) -> None:
    """Both optimizers preserve two acceptable rows and remove an explicit rejection."""
    points = np.array([[0.2], [0.4], [0.8]])

    def evaluator(samples: np.ndarray) -> DesignEvaluation:
        """Return finite acceptable measures or the declared positive-infinity rejection."""
        performance = np.where(samples <= 0.5, -1.0, np.inf)
        return DesignEvaluation(performance, -np.ones_like(samples))

    common = {
        "maximum_exploration_iterations": 1,
        "maximum_consolidation_iterations": 0,
        "number_samples": 3,
        "growth_rate": 0.0,
        "adaptive_growth": False,
        "apply_leanness": LeannessPolicy.NEVER,
    }
    if component:
        result = optimize_components(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                **common,
                use_shape_samples_exploration=False,
                use_padding=False,
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    points, np.empty((0, 1)), count, 1
                ),
            ),
        )
        inside = result.candidate_regions[0].classify(points).is_inside
    else:
        result = optimize_box(
            evaluator,
            Box([0], [1]),
            Box([0], [1]),
            options=BoxSsoOptions(**common, sampler=lambda box, count, rng: points),
        )
        inside = result.candidate_box.classify(points)[0]
    np.testing.assert_array_equal(inside, [True, True, False])
    assert result.iterations[0].number_acceptable_designs == 2
