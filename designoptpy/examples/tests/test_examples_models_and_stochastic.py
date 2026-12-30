# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the model predictions, sampled updates and proximal steps in the lessons."""

import numpy as np
from numpy.testing import assert_allclose

from designoptpy.point import NewuoaIteration, UobyqaIteration
from examples.optimization_algorithms.tier_09_derivative_free_models import (
    bobyqa,
    cobyla,
    cobyqa,
    implicit_filtering,
    lincoa,
    ltmads,
    mesh_adaptive_search,
    newuoa,
    uobyqa,
)
from examples.optimization_algorithms.tier_10_stochastic_and_proximal import (
    adagrad,
    adam,
    amsgrad,
    fista,
    momentum,
    nesterov,
    proximal_gradient,
    rmsprop,
    stochastic_gradient,
)


def test_interpolation_recovers_or_retains_curvature() -> None:
    """A full fit must recover the mixed term, and replacement must preserve known curvature."""
    full = uobyqa.run(results_folder=None, show_figures=False)
    partial = newuoa.run(results_folder=None, show_figures=False)
    assert full.success and partial.success
    assert_allclose(full.point, 0, atol=1e-7)
    assert_allclose(partial.point, [1, 1])
    first, second = full.history[0], partial.history[1]
    assert isinstance(first, UobyqaIteration) and first.model_hessian is not None
    assert isinstance(second, NewuoaIteration) and second.model_hessian is not None
    assert_allclose(first.model_hessian[0, 1], -1)
    assert_allclose(second.model_hessian[0, 0], 4)


def test_constrained_models_reach_the_correct_boundary() -> None:
    """Stopping at the first contact or at the uncorrected tangent would miss these solutions."""
    for result, target in (
        (bobyqa.run(results_folder=None, show_figures=False), [1.4, 0.6]),
        (lincoa.run(results_folder=None, show_figures=False), [0.5, -0.5]),
        (cobyqa.run(results_folder=None, show_figures=False), [1, 0.25]),
    ):
        assert result.success and result.feasible
        assert_allclose(result.history[0].point, target, atol=1e-7)
        assert_allclose(result.point, target, atol=1e-7)
    linear = cobyla.run(results_folder=None, show_figures=False)
    assert linear.success and linear.feasible
    assert_allclose(linear.history[0].point, [2, 1])
    assert 0 <= linear.point[0] <= 2 + 1e-7
    assert_allclose(linear.point[1], 0, atol=1e-7)


def test_mesh_refinement_opens_a_direction_between_axes() -> None:
    """Both illustrated polls must escape the coordinate minimum along the valley."""
    for search in (
        ltmads.run(results_folder=None, show_figures=False),
        mesh_adaptive_search.run(results_folder=None, show_figures=False),
    ):
        assert search.success
        assert_allclose(search.history[2].point, 0)
        x, y = search.history[3].point
        assert x > 0 and 3 * x == 4 * y
        assert_allclose(search.point, [4, 3])


def test_smaller_stencil_leads_to_the_right_hand_trough() -> None:
    """The first two stencils miss a lower value to the left of the start."""
    result = implicit_filtering.run(results_folder=None, show_figures=False)
    assert result.success
    assert_allclose(result.history[0].point, [0.5])
    assert_allclose(result.history[1].point, [0.65])
    offset = result.point[0] - 0.5
    assert 0.1 < offset < 0.15
    assert abs(2 * offset + 0.4 * np.pi * np.cos(10 * np.pi * offset)) < 3e-5
    assert result.objective_value > 0.05**2 - 0.04


def test_mean_batch_loss_can_rise_at_the_full_minimum() -> None:
    """The two losses must move in opposite directions during the illustrated epoch."""
    result = stochastic_gradient.run(results_folder=None, show_figures=False)
    assert result.success
    previous, final = result.history[-2:]
    assert previous.mean_batch_loss < final.mean_batch_loss
    assert previous.objective_value > final.objective_value
    assert_allclose(result.point, [4])


def test_sampled_rules_give_distinct_first_epochs() -> None:
    """The shared sample order must expose the lookahead and moment corrections."""
    # The first two pairs have mean weights 3 and 2.
    for result, first_endpoint in (
        (momentum.run(results_folder=None, show_figures=False), 2.12),
        (nesterov.run(results_folder=None, show_figures=False), 1.88),
        (adagrad.run(results_folder=None, show_figures=False), 0.723607),
        (rmsprop.run(results_folder=None, show_figures=False), 0.906373),
        (adam.run(results_folder=None, show_figures=False), 2.128125),
        (amsgrad.run(results_folder=None, show_figures=False), 2.111503),
    ):
        assert result.success
        assert_allclose(result.history[0].point, first_endpoint, atol=1e-6)
        assert_allclose(result.point, 2, atol=2e-6)


def test_soft_threshold_and_restart_steps() -> None:
    """Thresholding must zero a component, and restarting must discard extrapolation."""
    plain = proximal_gradient.run(results_folder=None, show_figures=False)
    assert plain.success
    assert_allclose(plain.history[0].point, [1, 0])
    assert_allclose(plain.point, [2, 0], atol=3e-6)
    assert_allclose(plain.composite_problem.objective(plain.point), plain.objective_value)
    ordinary, restarted = fista.run(results_folder=None, show_figures=False)
    assert ordinary.success and restarted.success
    before, overshoot, after = restarted.history[11:14]
    assert before.objective_value < overshoot.objective_value
    assert overshoot.restarted
    assert_allclose(after.model_point, overshoot.point)
    assert 1 < after.point[0] < overshoot.point[0] < ordinary.history[13].point[0]
    assert_allclose([ordinary.point[0], restarted.point[0]], 1, atol=1e-6)
