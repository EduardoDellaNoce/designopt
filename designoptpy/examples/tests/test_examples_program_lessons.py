# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check pivotal decisions and the known minima in the program lessons."""

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.point import SqpIteration
from examples.optimization_algorithms.tier_07_mathematical_programs import (
    active_set,
    admm,
    quadratic_interior_point,
    simplex,
)
from examples.optimization_algorithms.tier_08_nonlinear_constraints import (
    augmented_lagrangian,
    barrier,
    conservative_mma,
    filter_sqp,
    generalized_reduced_gradient,
    interior_point,
    method_of_moving_asymptotes,
    penalty,
    reduced_hessian_sqp,
    sequential_linear_programming,
    sequential_quadratic_programming,
    trust_region_sqp,
)


def test_programs_continue_past_the_first_blocking_bound() -> None:
    """The first vertex and the first active bound both leave room to improve."""
    linear = simplex.run(results_folder=None, show_figures=False)
    assert linear.success
    assert_allclose(linear.history[0].point, [3, 0])
    assert_allclose(linear.point, [3, 3])
    assert linear.dual_lower_bound == linear.objective_value == 3
    quadratic = active_set.run(results_folder=None, show_figures=False)
    assert quadratic.success
    assert_allclose(quadratic.history[0].point, [4 / 3, 1])
    assert_allclose(quadratic.point, [2, 1])


def test_quadratic_solvers_certify_the_bound() -> None:
    """The last split still violates the bound before polishing."""
    split = admm.run(results_folder=None, show_figures=False)
    assert split.history[-1].point[0] > 1
    for result in (split, quadratic_interior_point.run(results_folder=None, show_figures=False)):
        assert result.success
        assert_allclose(result.point, [1], atol=1e-8)
        assert result.optimality_certificate is not None
        assert result.optimality_certificate.certified


def test_outer_searches_reach_the_circle_from_opposite_sides() -> None:
    """A penalty allows a small excess while the log barrier stays strictly inside."""
    inside = barrier.run(results_folder=None, show_figures=False)
    outside = penalty.run(results_folder=None, show_figures=False)
    augmented = augmented_lagrangian.run(results_folder=None, show_figures=False)
    assert all(step.point @ step.point < 1 for step in inside.history)
    assert 0 < outside.point @ outside.point - 1 <= 1e-6
    assert augmented.inequality_multipliers is not None
    assert_allclose(augmented.inequality_multipliers, [0.5], atol=1e-5)
    for result in (inside, outside, augmented):
        assert result.success
        assert_allclose(result.point, [1, 0], atol=2e-6)


def test_local_models_reach_the_disk_after_different_first_trials() -> None:
    """Only the linear move box reaches the minimum on its first trial."""
    linear = sequential_linear_programming.run(results_folder=None, show_figures=False)
    assert_allclose(linear.history[0].point, [1, 0])
    quadratic = sequential_quadratic_programming.run(results_folder=None, show_figures=False)
    first = quadratic.history[0]
    assert isinstance(first, SqpIteration)
    assert_allclose(first.starting_point + first.search_direction, [1.75, -0.25], atol=1e-6)
    assert 0 < first.step_size < 1
    filtered = filter_sqp.run(results_folder=None, show_figures=False)
    moving = method_of_moving_asymptotes.run(results_folder=None, show_figures=False)
    for trial in (filtered.history[0], moving.history[0]):
        assert np.linalg.norm(trial.point) > 1
    for result in (linear, quadratic, filtered, moving):
        assert result.success
        assert_allclose(result.point, [1, 0], atol=1e-6)


def test_conservative_retry_is_followed_by_a_full_run() -> None:
    """The rejected and accepted trials straddle the true boundary."""
    trials: list[float] = []
    result = conservative_mma.run(results_folder=None, show_figures=False, trials=trials)
    assert trials[1] < 0.5 < trials[0]
    assert_allclose(result.history[0].point, [trials[1]])
    assert result.success
    assert_allclose(result.point, [0.5], atol=1e-6)


def test_interior_steps_follow_the_barrier_minima() -> None:
    """Both full steps must retain a positive gap before the final approach."""
    result = interior_point.run(results_folder=None, show_figures=False)
    assert_allclose([step.point[0] for step in result.history[:2]], [0.5, 0.9])
    assert result.success
    assert 0 < 1 - result.point[0] < 1e-6


def test_equality_steps_reach_the_correct_curves_and_lines() -> None:
    """The tangent prediction alone would miss the parabola by half a unit."""
    curved = generalized_reduced_gradient.run(results_folder=None, show_figures=False)
    assert curved.success
    assert_allclose(curved.history[0].point, [1, 1])
    assert_allclose(curved.point, [1, 1])
    reduced = reduced_hessian_sqp.run(results_folder=None, show_figures=False)
    assert reduced.success
    assert_allclose(reduced.history[0].point, [8, 4])
    assert_allclose(reduced.point, [5, 2.5])
    trust = trust_region_sqp.run(results_folder=None, show_figures=False)
    assert trust.success
    assert_allclose(trust.history[0].point, [4, 3])
    assert_allclose(trust.point, [6, 3])
