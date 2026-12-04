# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the evaluation allowance of the SciPy B-space search of compensation."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.sso import CompensationOptimizationStep, scipy_compensation_optimizer


class _CountingParabola:
    """Count the calls of a 1D B-space model whose good designs are ``[0.6, 0.8]``."""

    def __init__(self) -> None:
        """Start with no recorded call."""
        self.points: list[FloatArray] = []

    def __call__(self, b_design: FloatArray) -> DesignEvaluation:
        """Record the point and return its deficit with no physical requirement."""
        self.points.append(np.array(b_design, dtype=float))
        deficit = (float(b_design[0]) - 0.7) ** 2 - 0.01
        return DesignEvaluation([[deficit]], np.empty((1, 0)))


def _solve(
    model: _CountingParabola, maximum_evaluations: int | None
) -> CompensationOptimizationStep:
    """Run one B-space search of ``model`` from ``[-0.5]`` inside ``[-1, 1]``."""
    return scipy_compensation_optimizer(
        model,
        np.array([-0.5]),
        np.array([-1.0]),
        np.array([1.0]),
        maximum_evaluations=maximum_evaluations,
    )


def test_compensation_search_stops_at_its_evaluation_allowance() -> None:
    """A binding allowance stops the search; a loose one keeps the uncapped result exactly."""
    # The start -0.5 is far from [0.6, 0.8], so SLSQP needs more than three calls: the start
    # and one finite-difference probe per iteration.
    capped_model = _CountingParabola()
    capped = _solve(capped_model, 3)
    assert len(capped_model.points) <= 3
    stop = capped.optimizer_output
    assert isinstance(stop, Mapping)
    assert stop["success"] is False
    assert stop["message"] == "maximum_evaluations reached"
    assert stop["nfev"] == len(capped_model.points)
    assert any(np.array_equal(capped.design, point) for point in capped_model.points)

    free_model = _CountingParabola()
    free = _solve(free_model, None)
    loose = _solve(_CountingParabola(), 1000)
    assert len(free_model.points) > 3
    np.testing.assert_array_equal(loose.design, free.design)
    np.testing.assert_array_equal(
        loose.evaluation.performance_deficit, free.evaluation.performance_deficit
    )
    assert loose.score == free.score


# A Boolean is not a count, and a search needs at least the call of its initial design.
@pytest.mark.parametrize("allowance", [0, -1, True, 2.5])
def test_compensation_search_rejects_an_invalid_evaluation_allowance(
    allowance: int | float | bool,
) -> None:
    """An allowance that is not a positive integer raises before any model call."""
    model = _CountingParabola()
    with pytest.raises(ValueError, match="maximum_evaluations must be a positive integer"):
        scipy_compensation_optimizer(
            model,
            np.array([-0.5]),
            np.array([-1.0]),
            np.array([1.0]),
            maximum_evaluations=allowance,  # type: ignore[arg-type]
        )
    assert model.points == []
