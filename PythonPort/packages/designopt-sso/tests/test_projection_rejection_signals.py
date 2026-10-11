"""Check model rejection through inactive requirements and reduced projection evidence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
from matplotlib.figure import Figure

from designopt.core import DesignEvaluation
from designopt.sso import Box
from designopt.sso.plotting import evaluate_selective_projection, plot_projection


@pytest.mark.parametrize("retain_full_evidence", [False, True])
@pytest.mark.parametrize("marker_colors_criterion", ["worst", "random"])
def test_inactive_requirements_preserve_explicit_model_rejection(
    retain_full_evidence: bool, marker_colors_criterion: Literal["worst", "random"]
) -> None:
    """Both deficit groups retain rejection while finite masked violations become neutral."""

    class Evaluator:
        """Return independent performance and physical rejection in controlled rows."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return three row-aligned observations with one finite masked violation."""
            return DesignEvaluation([[np.inf], [-1.0], [2.0]], [[-1.0], [np.inf], [2.0]])

    box = Box([0, 0], [1, 1])
    points = np.array([[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]])
    (projection,) = evaluate_selective_projection(
        Evaluator(),
        box,
        box,
        number_samples=3,
        sampling_method=lambda *args, **kwargs: points,
        performance_active=[False],
        physical_feasibility_active=[False],
        retain_full_evidence=retain_full_evidence,
        marker_colors_criterion=marker_colors_criterion,
    )
    np.testing.assert_array_equal(projection.is_good, [False, True, True])
    np.testing.assert_array_equal(projection.is_feasible, [True, False, True])
    np.testing.assert_array_equal(projection.model_rejected, [True, True, False])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 0, 0])
    assert np.isposinf(projection.score[0])
    np.testing.assert_allclose(projection.score[1:], [-1, -1], atol=1e-12)

    figure = Figure()
    try:
        axes = figure.subplots()
        artists = plot_projection(axes, projection)
        rendered = np.concatenate([np.asarray(artist.get_offsets()) for artist in artists])
        # Tolerant row matching allows a different artist grouping or rendering order.
        matches = np.all(
            np.isclose(rendered[:, None, :], points[None, :, :], rtol=0, atol=1e-12), axis=2
        )
        assert matches.any(axis=0).all()
        assert matches.any(axis=1).all()
    finally:
        figure.clear()


def test_declared_prediction_failure_has_no_ordinary_requirement_category() -> None:
    """A positive validity column identifies model rejection independently of a finite score."""

    def evaluate(samples: np.ndarray) -> DesignEvaluation:
        """Reject prediction validity in the physical group for every controlled design."""
        count = len(samples)
        return DesignEvaluation(
            -np.ones((count, 1)),
            np.tile([-1.0, 1.0], (count, 1)),
            {"raw_physical_feasibility_deficit": -np.ones((count, 1))},
        )

    box = Box([0, 0], [1, 1])
    (projection,) = evaluate_selective_projection(
        evaluate, box, box, number_samples=2, physical_feasibility_active=[False]
    )
    assert np.all(projection.model_rejected)
    assert np.all(projection.is_good)
    assert not np.any(projection.is_feasible)
    assert np.all(projection.requirement_violated == 0)
    np.testing.assert_allclose(projection.score, [-1, -1], atol=1e-12)
