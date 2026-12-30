# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check what the integer and conic lessons certify about their candidate designs."""

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.point import OptimizationStatus, OuterApproximationIteration
from examples.optimization_algorithms.tier_15_integer_and_conic import (
    branch_and_bound,
    conic_interior_point,
    nonlinear_branch_and_bound,
    outer_approximation,
    spatial_branch_and_bound,
)


def test_a_feasible_integer_pair_leaves_an_open_gap_without_the_cut() -> None:
    """The first integer pair has optimal cost before the search proves it."""
    short = branch_and_bound.search(max_nodes=2)
    assert short.status is OptimizationStatus.MAX_ITERATIONS and short.feasible
    assert short.objective_value == -5
    assert short.absolute_gap is not None
    assert_allclose(short.absolute_gap, 2 / 3)
    plain, cut = branch_and_bound.run(results_folder=None, show_figures=False)
    for result in (plain, cut):
        assert result.status is OptimizationStatus.OPTIMAL
        assert result.lower_bound == result.objective_value == short.objective_value
    assert cut.global_cuts == 1 and cut.n_iterations == 1


def test_nonlinear_search_needs_convexity_to_certify_the_gap() -> None:
    """A local solve alone must leave the global gap unavailable."""
    checked = nonlinear_branch_and_bound.run(results_folder=None, show_figures=False)
    local = nonlinear_branch_and_bound.run(
        results_folder=None, show_figures=False, assume_convex=False
    )
    for result in (checked, local):
        assert result.feasible
        assert_allclose(result.point, [1, 1])
    assert checked.status is OptimizationStatus.OPTIMAL
    assert checked.lower_bound is not None
    assert_allclose(checked.lower_bound, 0.16, atol=1e-7)
    assert local.status is not OptimizationStatus.OPTIMAL
    assert local.lower_bound is None and local.absolute_gap is None


def test_a_tangent_at_the_best_integer_still_underestimates_its_neighbor() -> None:
    """Even a correct initial design leaves the first master bound below its cost."""
    result = outer_approximation.run(results_folder=None, show_figures=False, start_k=1)
    first = result.history[0]
    assert isinstance(first, OuterApproximationIteration)
    assert first.lower_bound == 2 < first.objective_value
    assert result.status is OptimizationStatus.OPTIMAL
    assert result.lower_bound == result.objective_value == 3
    assert_allclose(result.point, [1, 3])


def test_splitting_the_first_box_finds_zero_before_proving_it() -> None:
    """A zero cost cannot close the search while the lower bound is negative by two."""
    short = spatial_branch_and_bound.run(results_folder=None, show_figures=False, max_boxes=3)
    full = spatial_branch_and_bound.run(results_folder=None, show_figures=False)
    assert short.objective_value == full.objective_value == 0
    assert short.status is OptimizationStatus.MAX_ITERATIONS
    assert short.absolute_gap is not None
    assert_allclose(short.absolute_gap, 2)
    assert full.status is OptimizationStatus.OPTIMAL and full.bound_rigorous
    assert full.absolute_gap is not None and 0 <= full.absolute_gap <= 1e-5


def test_circle_bounds_require_a_feasible_radius() -> None:
    """A small trial circle that misses a point cannot certify the minimum radius."""
    first = conic_interior_point.run(results_folder=None, show_figures=False, max_steps=1)
    assert not first.feasible and first.duality_gap is None
    result = conic_interior_point.run(results_folder=None, show_figures=False)
    assert result.status is OptimizationStatus.OPTIMAL and result.feasible
    assert result.dual_lower_bound is not None
    assert result.dual_lower_bound <= 25 / 8 <= result.objective_value
    radii, dx, dy = result.slack_values.reshape(3, 3).T
    assert_allclose(radii, np.hypot(dx, dy), atol=1e-8, rtol=0)
