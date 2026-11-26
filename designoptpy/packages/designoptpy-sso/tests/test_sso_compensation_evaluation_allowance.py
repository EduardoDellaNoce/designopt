# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the evaluation allowance of the SciPy B-space search of compensation.

``scipy_compensation_optimizer(maximum_evaluations=...)`` bounds the calls of
``evaluate_b_space`` in one solve. An exhausted allowance stops SciPy and returns the best
design that the solve evaluated, and an allowance that does not bind changes nothing.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.sso import CompensationOptimizationStep, scipy_compensation_optimizer


class _CountingParabola:
    """Count the calls of a one-coordinate B-space model with a parabolic deficit.

    The performance deficit is ``(x - 0.7)**2 - 0.01``, so the designs in ``[0.6, 0.8]`` are
    good. The model has no physical requirement: its physical-deficit matrix has shape
    ``(1, 0)``.

    Attributes
    ----------
    points : list of numpy.ndarray
        Copy of each evaluated point, in call order.
    """

    def __init__(self) -> None:
        """Start with no recorded call.

        No inputs.

        Returns
        -------
        None
            No return value.
        """
        self.points: list[FloatArray] = []

    def __call__(self, b_design: FloatArray) -> DesignEvaluation:
        """Record the point and return its deficits.

        Parameters
        ----------
        b_design : numpy.ndarray of shape (1,)
            Finite B-space design.

        Returns
        -------
        DesignEvaluation
            Performance deficit ``(x - 0.7)**2 - 0.01`` as a ``(1, 1)`` matrix and an empty
            ``(1, 0)`` physical-deficit matrix.
        """
        self.points.append(np.array(b_design, dtype=float))
        deficit = (float(b_design[0]) - 0.7) ** 2 - 0.01
        return DesignEvaluation([[deficit]], np.empty((1, 0)))


def _solve(
    model: _CountingParabola, maximum_evaluations: int | None
) -> CompensationOptimizationStep:
    """Run one B-space search of ``model`` from ``[-0.5]`` inside ``[-1, 1]``.

    Parameters
    ----------
    model : _CountingParabola
        Counting model of the search.
    maximum_evaluations : int or None
        Allowance of the search; ``None`` sets none.

    Returns
    -------
    CompensationOptimizationStep
        Result of :func:`scipy_compensation_optimizer`.
    """
    return scipy_compensation_optimizer(
        model,
        np.array([-0.5]),
        np.array([-1.0]),
        np.array([1.0]),
        maximum_evaluations=maximum_evaluations,
    )


def test_compensation_search_stops_at_its_evaluation_allowance() -> None:
    """A binding allowance stops at its calls; a loose one keeps the uncapped result exactly.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The start ``-0.5`` is far from the good interval ``[0.6, 0.8]``, so SLSQP needs more than
    three model calls: the start and one finite-difference probe per iteration. With an
    allowance of 3 the search stops before the fourth call and returns one of its evaluated
    points with a failed optimizer output. The result record stores that output, as any SciPy
    result, as a read-only mapping. An allowance of 1000 does not bind, so the design,
    the evaluation, and the score equal those of the search without an allowance bit for bit.

    Regression: the allowance is ignored, or it changes a search that it does not bind.
    """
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


@pytest.mark.parametrize("allowance", [0, -1, True, 2.5])
def test_compensation_search_rejects_an_invalid_evaluation_allowance(
    allowance: int | float | bool,
) -> None:
    """An allowance that is not a positive integer raises before any model call.

    Parameters
    ----------
    allowance : int or float or bool
        Invalid value of ``maximum_evaluations``: zero, a negative count, a Boolean, or a
        fraction.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A Boolean is not a count, and a search needs at least the call of its initial design.

    Regression: an invalid allowance reaches the model or SciPy.
    """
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
