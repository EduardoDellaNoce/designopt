# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the first decisions and known minima in the direct search and step control lessons."""

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.point import (
    LimitedMemoryBFGSIteration,
    NelderMeadIteration,
    PowellConjugateDirectionsIteration,
    SubplexIteration,
    TruncatedNewtonIteration,
    TrustRegionIteration,
)
from examples.optimization_algorithms.tier_03_direct_search import (
    nelder_mead,
    pattern_search,
    powell_conjugate_directions,
    subplex,
)
from examples.optimization_algorithms.tier_04_step_control import (
    limited_memory_bfgs,
    truncated_newton,
    trust_region,
    trust_region_dogleg,
    trust_region_lanczos,
    trust_region_sr1,
)


def test_poll_and_expansion_take_different_first_steps_on_the_same_bowl() -> None:
    """The poll must choose the lower of two improvements and the simplex must expand."""
    poll = pattern_search.run(results_folder=None, show_figures=False)
    triangle = nelder_mead.run(results_folder=None, show_figures=False)
    assert_allclose(poll.history[0].point, [-2, 1])
    first = triangle.history[0]
    assert isinstance(first, NelderMeadIteration)
    assert first.operation == "expansion"
    assert_allclose(first.point, [-2.25, 2])
    for result in (poll, triangle):
        assert result.success
        assert_allclose(result.point, [1, 2], atol=1e-6)


def test_powell_replaces_the_horizontal_direction() -> None:
    """The learned diagonal must reach the minimum before the extension probe."""
    result = powell_conjugate_directions.run(results_folder=None, show_figures=False)
    first = result.history[0]
    assert isinstance(first, PowellConjugateDirectionsIteration)
    assert first.replaced_direction == 0
    assert_allclose(first.point, [4, 4])
    assert first.extrapolated_objective is not None
    assert first.extrapolated_objective > first.objective_value
    assert result.success
    assert_allclose(result.point, [4, 4])


def test_subplex_offsets_follow_the_first_cycle() -> None:
    """The movement ranking must reorder the simplex and reverse the z offset."""
    result = subplex.run(results_folder=None, show_figures=False)
    second = result.history[1]
    assert isinstance(second, SubplexIteration)
    assert second.subspaces == ((0, 2, 1),)
    assert_allclose(second.steps, [0.0125, 0.0125, -0.0125])
    assert result.success
    assert_allclose(result.point, [1, 2, 0], atol=1e-6)


def test_valley_runs_limit_memory_or_reject_a_bad_model_step() -> None:
    """Both methods must reach the valley minimum with their illustrated safeguards."""
    limited = limited_memory_bfgs.run(results_folder=None, show_figures=False)
    assert (
        max(
            step.next_memory_size
            for step in limited.history
            if isinstance(step, LimitedMemoryBFGSIteration)
        )
        == 2
    )
    region = trust_region.run(results_folder=None, show_figures=False)
    first = region.history[0]
    assert isinstance(first, TrustRegionIteration)
    assert not first.step_accepted and first.next_trust_radius < first.trust_radius
    assert_allclose(first.point, first.starting_point)
    for result in (limited, region):
        assert result.success
        assert_allclose(result.point, [1, 1], atol=1e-5)


def test_negative_curvature_stops_the_newton_solve_before_the_saddle() -> None:
    """The line search must use the first inner step and reach a box minimum."""
    result = truncated_newton.run(results_folder=None, show_figures=False)
    first = result.history[0]
    assert isinstance(first, TruncatedNewtonIteration)
    assert first.inner_exit == "negative_curvature" and not first.descent_fallback
    assert_allclose(first.point, [-2 / 3, 4 / 3])
    assert result.success
    assert_allclose(result.point, [0, 2])


def test_dogleg_boundary_cuts_the_second_segment() -> None:
    """The first step must pass the Cauchy point and stop before the Newton point."""
    result = trust_region_dogleg.run(results_folder=None, show_figures=False)
    first = result.history[0]
    assert isinstance(first, TrustRegionIteration)
    assert first.step_accepted
    assert_allclose(np.linalg.norm(first.point), first.trust_radius)
    assert 0.8 < first.point[0] < 2
    assert_allclose(first.point[1], 1 - first.point[0] / 4)
    assert result.success
    assert_allclose(result.point, [2, 0.5])


def test_sr1_learns_curvature_from_a_rejected_trial() -> None:
    """The second model must recover the true curvature at the unchanged design."""
    result = trust_region_sr1.run(results_folder=None, show_figures=False)
    first, second = result.history[:2]
    assert isinstance(first, TrustRegionIteration) and isinstance(second, TrustRegionIteration)
    assert not first.step_accepted and second.step_accepted
    assert_allclose(first.starting_point, second.starting_point)
    assert_allclose(second.hessian, [[4]])
    assert result.success
    assert_allclose(result.point, [0], atol=1e-12)


def test_lanczos_distinguishes_the_subspace_minimum_from_the_ball_minimum() -> None:
    """The one-vector diagnostic must stay separate from the complete bowl run."""
    lanczos, dense = trust_region_lanczos.compare_subspaces()
    assert lanczos.subspace_converged and lanczos.ball_optimal is None
    assert dense.ball_optimal
    assert_allclose([lanczos.trial_objective_value, dense.trial_objective_value], [-0.5, -7 / 6])
    result = trust_region_lanczos.run(results_folder=None, show_figures=False)
    assert result.success
    assert_allclose(result.point, [1, 2])
