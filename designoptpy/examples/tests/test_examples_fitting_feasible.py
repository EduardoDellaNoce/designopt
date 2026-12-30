# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the evidence that distinguishes fitting, root finding and constrained descent."""

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.point import OptimizationStatus
from examples.optimization_algorithms.tier_05_fitting_and_equations import (
    bounded_least_squares,
    broyden,
    dogbox,
    gauss_newton,
    levenberg_marquardt,
    nonnegative_least_squares,
    powell_hybrid,
    trust_region_reflective,
)
from examples.optimization_algorithms.tier_06_feasible_directions import (
    feasible_directions,
    gradient_projection,
    spectral_projected_gradient,
)


def test_linear_fits_refit_the_free_coefficient() -> None:
    """Clipping alone would leave the second coefficient at one."""
    free = nonnegative_least_squares.run(results_folder=None, show_figures=False)
    bounded = bounded_least_squares.run(results_folder=None, show_figures=False)
    assert free.success and bounded.success
    assert_allclose(free.point, [4, 1])
    assert_allclose(bounded.point, [2, 3])
    assert_allclose(bounded.final_residuals, [0, -2], atol=1e-12)


def test_nonlinear_fits_balance_the_two_conflicting_measurements() -> None:
    """Both step controls must reach the least-squares minimum with nonzero residuals."""
    for result in (
        gauss_newton.run(results_folder=None, show_figures=False),
        levenberg_marquardt.run(results_folder=None, show_figures=False),
    ):
        assert result.success
        assert result.final_residuals is not None
        assert_allclose(result.point, [2, 1], atol=1e-7)
        assert_allclose(result.final_residuals, [1, -1, 0], atol=1e-7)


def test_bounded_trials_continue_after_the_first_contact() -> None:
    """Stopping at the first face would miss the bend or the reflection."""
    rectangular = dogbox.run(results_folder=None, show_figures=False)
    reflective = trust_region_reflective.run(results_folder=None, show_figures=False)
    assert rectangular.success and reflective.success
    assert_allclose(rectangular.history[0].point, [1.4, 0.24])
    assert_allclose(rectangular.point, [2, 0], atol=1e-8)
    assert reflective.history[0].point[0] > 0
    assert_allclose(reflective.point, [-0.1, 1.55])


def test_stationary_residual_is_not_a_root() -> None:
    """A zero derivative alone must never pass the equation check."""
    root, stationary = powell_hybrid.run(results_folder=None, show_figures=False)
    assert root.success and root.residual_norm == 0
    assert stationary.status is OptimizationStatus.RESIDUAL_STATIONARY
    assert not stationary.success
    assert stationary.gradient_norm == 0 and stationary.residual_norm == 1
    direct, inverse = broyden.run(results_folder=None, show_figures=False)
    assert not np.allclose(direct.history[1].point, inverse.history[1].point)
    for result in (direct, inverse):
        assert result.success
        u, v = result.point
        assert_allclose([u + u**2 - 1, v - u**2 - 1], 0, atol=1e-8)


def test_projected_steps_respect_the_limits() -> None:
    """Both projected methods must finish at the closest feasible minimum."""
    projected = gradient_projection.run(results_folder=None, show_figures=False)
    assert projected.success
    assert_allclose(projected.point, [2, 1])
    runs = spectral_projected_gradient.run(results_folder=None, show_figures=False)
    for result in runs.values():
        assert result.success
        assert np.all(result.problem.bounds.contains(result.point_history))
        assert_allclose(result.point, 0, atol=1e-8)
    first, second = runs[2].history[:2]
    assert runs[1].history[1].objective_value < first.objective_value < second.objective_value


def test_both_feasible_directions_reach_the_corner() -> None:
    """The first directions differ, but both complete paths must remain feasible."""
    topkis, zoutendijk = feasible_directions.run(results_folder=None, show_figures=False)
    assert_allclose(topkis.history[0].point, [1, -0.5])
    assert_allclose(zoutendijk.history[0].point, [0.25, 0.25])
    for result in (topkis, zoutendijk):
        assert result.success
        assert np.all(result.problem.bounds.contains(result.point_history))
        assert np.all(result.point_history[:, 1] <= 0.25)
        assert_allclose(result.point, [2.25, 0.25], atol=1e-7)
