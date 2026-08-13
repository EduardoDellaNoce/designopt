"""Behavioral tests for selective solution-space projections.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from designopt.core import MappingResult
from designopt.solution_spaces.evaluation import EvaluationData
from designopt.solution_spaces.models import Box
from designopt.solution_spaces.plotting import (
    evaluate_selective_projection,
    plot_projection,
)


class ProjectionEvaluator:
    """Return two performance requirements and one physical requirement."""

    def evaluate(self, samples: np.ndarray) -> EvaluationData:
        """Use each coordinate as a requirement deficit."""

        return EvaluationData(samples[:, :2], samples[:, :1])


class ProjectionMapping:
    """Return measures so the plotting facade must apply supplied limits."""

    def response(self, samples: np.ndarray) -> MappingResult:
        """Expose the first coordinate as performance and physical measures."""

        return MappingResult(samples[:, :1], samples[:, :1], None)


def test_custom_sampler_and_active_status_control_projection_labels() -> None:
    """Sampler payloads and independent requirement masks control the projection labels."""

    def sampler(
        box: Box,
        count: int,
        *,
        rng: np.random.Generator,
        value: float,
    ) -> np.ndarray:
        del rng
        assert box.dimension == 3
        return np.full((count, 3), value)

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(3, -0.25), np.full(3, 0.25)),
        Box(-np.ones(3), np.ones(3)),
        desired_pairs=((0, 2),),
        number_samples=5,
        sampling_method=sampler,
        sampling_options={"value": 0.2},
        performance_active=np.array([False, True]),
        physical_feasibility_active=np.array([False]),
        marker_colors_criterion="worst",
        rng=np.random.default_rng(2),
    )

    np.testing.assert_array_equal(projection.samples, 0.2)
    np.testing.assert_array_equal(projection.is_good, False)
    np.testing.assert_array_equal(projection.is_feasible, True)
    np.testing.assert_array_equal(projection.requirement_violated, 2)


def test_projection_plot_exposes_requirement_colors_intervals_and_navigation() -> None:
    """Projection rendering exposes requirement-specific plot controls."""

    (projection,) = evaluate_selective_projection(
        ProjectionEvaluator(),
        Box(np.full(2, -0.25), np.full(2, 0.25)),
        Box(-np.ones(2), np.ones(2)),
        desired_pairs=((0, 1),),
        number_samples=20,
        rng=np.random.default_rng(3),
    )
    figure, axes = plt.subplots()
    artists = plot_projection(
        axes,
        projection,
        axes_labels=("first", "second"),
        requirement_colors=("red", "blue"),
        interval_options={"alpha": 0.4},
        axis_label_options={"fontsize": 9},
        fix_navigation=True,
    )

    assert len(artists) >= 2
    assert axes.get_xlabel() == "first"
    assert axes.get_ylabel() == "second"
    assert not axes.get_navigate()
    assert len(axes.lines) == 4
    assert len(axes.patches) == 1
    plt.close(figure)


def test_bottom_up_mapping_requires_and_applies_measure_limits() -> None:
    """A direct bottom-up mapping input works without a manual adapter."""

    solution = Box(np.full(2, -0.25), np.full(2, 0.25))
    design = Box(-np.ones(2), np.ones(2))
    with np.testing.assert_raises_regex(ValueError, "performance measure limits"):
        evaluate_selective_projection(
            ProjectionMapping(),
            solution,
            design,
            desired_pairs=((0, 1),),
            number_samples=4,
        )

    (projection,) = evaluate_selective_projection(
        ProjectionMapping(),
        solution,
        design,
        desired_pairs=((0, 1),),
        number_samples=4,
        sampling_method=lambda box, count, **options: np.zeros((count, box.dimension)),
        performance_measure_lower_limit=-1.0,
        performance_measure_upper_limit=1.0,
        physical_feasibility_lower_limit=-1.0,
        physical_feasibility_upper_limit=1.0,
    )
    np.testing.assert_array_equal(projection.is_good, True)
    np.testing.assert_array_equal(projection.is_feasible, True)
