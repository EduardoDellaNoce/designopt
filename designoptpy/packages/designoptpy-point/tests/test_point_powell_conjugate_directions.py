# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Behavior of Powell's bounded cycles and Brent's line minimization."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core.arrays import FloatArray
from designoptpy.point.benchmarks import hock_schittkowski
from designoptpy.point.evaluation import EvaluationOptions, logarithmic_barrier
from designoptpy.point.line_search import BrentOptions, brent_search
from designoptpy.point.methods.powell_conjugate_directions import (
    PowellConjugateDirectionsIteration,
    PowellConjugateDirectionsOptions,
    powell_conjugate_directions,
)
from designoptpy.point.methods.steepest_descent import steepest_descent
from designoptpy.point.problem import Bounds, NonlinearConstraints, OptimizationProblem
from designoptpy.point.results import OptimizationStatus


def test_brent_keeps_the_endpoint_and_clips_both_signs() -> None:
    """A missing endpoint or an unbounded reverse trial would leave the callback domain."""
    calls: list[float] = []

    def linear(point: FloatArray) -> float:
        calls.append(float(point[0]))
        return float(point[0])

    result = brent_search(
        linear,
        [2],
        [2],
        np.inf,
        minimum_step=-np.inf,
        bounds=Bounds(np.array([1.0]), np.array([4.0])),
        options=BrentOptions(retain_history=False),
    )
    assert min(calls) == 1.0 and max(calls) == 4.0
    assert result.n_evaluations == len(calls)
    assert result.converged and result.interval_converged
    assert result.step_size == -0.5
    assert result.iterations == () and result.accepted_trial is not None


def test_brent_fits_a_quadratic_between_the_endpoints() -> None:
    """A golden-only search misses this exact vertex under a short line budget."""
    result = brent_search(
        lambda p: float((p[0] - 0.125) ** 2),
        [0],
        [1],
        1,
        options=BrentOptions(max_iterations=8),
    )
    assert result.converged and result.interval_converged
    assert result.step_size == pytest.approx(0.125, abs=1e-14)
    assert result.iterations[-1] == result.accepted_trial


def test_brent_accepts_the_gradient_solver_callback_protocol() -> None:
    """A bounded gradient solver can use Brent without an adapter."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [1], [-1], [1])
    result = steepest_descent(problem, line_search=brent_search)
    assert_allclose(result.point, [0], atol=1e-8)


def test_powell_reaches_the_hs1_minimum_in_a_finite_box() -> None:
    """Fixed coordinates must stay outside the free direction basis."""
    reference = hock_schittkowski(1)
    problem = OptimizationProblem.from_bounds(
        lambda x: reference.problem.objective(x[:, :2]),
        [*reference.problem.initial_design[0], 5],
        [-3, -1.5, 5],
        [3, 3, 5],
    )
    result = powell_conjugate_directions(problem)
    assert result.status == OptimizationStatus.CONVERGED and result.success
    assert_allclose(result.point, [*reference.design, 5], atol=1e-6)
    assert result.objective_value == pytest.approx(reference.value, abs=1e-10)
    assert result.counts.subproblems >= 2 * result.n_iterations
    for cycle in result.history:
        assert isinstance(cycle, PowellConjugateDirectionsIteration)
        assert np.linalg.matrix_rank(cycle.directions) == 2


def test_powell_replaces_the_direction_of_largest_decrease() -> None:
    """Coordinate descent alone cannot reach this coupled minimum in two sweeps."""
    problem = OptimizationProblem.from_bounds(
        lambda x: (x[:, 0] - x[:, 1]) ** 2 + (x[:, 1] - 1) ** 2,
        [0, 0],
        [-3, -3],
        [3, 3],
    )
    result = powell_conjugate_directions(
        problem, options=PowellConjugateDirectionsOptions(max_iterations=2)
    )
    cycle = result.history[1]
    assert isinstance(cycle, PowellConjugateDirectionsIteration)
    assert cycle.replaced_direction == 0
    assert_allclose(result.point, [1, 1], atol=1e-7)
    assert result.status == OptimizationStatus.MAX_ITERATIONS


def test_powell_requires_more_than_a_decrease_at_the_extrapolated_point() -> None:
    """The extrapolation lowers the start merit but fails Powell's quadratic test."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2 + x[:, 1] ** 2 - 0.5 * x[:, 0] * x[:, 1] - x @ [2, 1.5],
        [0, 0],
        [-3, -3],
        [3, 3],
    )
    result = powell_conjugate_directions(
        problem, options=PowellConjugateDirectionsOptions(max_iterations=1)
    )
    cycle = result.history[0]
    assert isinstance(cycle, PowellConjugateDirectionsIteration)
    assert cycle.extrapolated_objective == pytest.approx(-1)
    assert cycle.replaced_direction is None
    assert_allclose(result.point, [1, 1], atol=1e-7)


def test_partial_line_cannot_certify_a_flat_cycle() -> None:
    """A truncated line or a denied callback leaves the outer cycle incomplete."""
    problem = OptimizationProblem.from_bounds(lambda x: x[:, 0] ** 2, [0], [-1], [1])
    controls = PowellConjugateDirectionsOptions(line_search=BrentOptions(max_iterations=1))
    result = powell_conjugate_directions(problem, options=controls)
    assert result.status == OptimizationStatus.MAX_ITERATIONS and not result.success
    assert result.n_iterations == 0
    result = powell_conjugate_directions(problem, options=replace(controls, max_evaluations=2))
    assert result.status == OptimizationStatus.MAX_EVALUATIONS and not result.success
    assert result.n_iterations == 0 and result.counts.objective == 2


def test_stopped_cycle_keeps_its_accepted_constraint_observation() -> None:
    """Neither a final recheck nor the convergence test may replace the accepted evidence."""
    rows = 0

    def constraint(points: FloatArray) -> FloatArray:
        nonlocal rows
        rows += len(points)
        return np.full((len(points), 1), -float(rows))

    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=constraint),
    )
    result = powell_conjugate_directions(
        problem, options=PowellConjugateDirectionsOptions(stop_callback=lambda cycle: True)
    )
    assert result.status == OptimizationStatus.STOPPED and not result.success
    assert result.final_constraints is not None
    assert_allclose(result.final_constraints.inequality, [[-1]])
    assert rows == result.counts.objective == result.counts.constraints
    assert rows > 1


def test_an_infinite_barrier_cannot_certify_a_flat_cycle() -> None:
    """A failed interior search leaves no finite merit to compare."""
    problem = OptimizationProblem.from_bounds(
        lambda x: x[:, 0] ** 2,
        [0],
        [-1],
        [1],
        constraints=NonlinearConstraints(inequality=lambda x: x[:, :1] + 2),
    )
    result = powell_conjugate_directions(
        problem,
        options=PowellConjugateDirectionsOptions(
            evaluation=EvaluationOptions(
                penalty_constant=1.0, inequality_barrier=logarithmic_barrier
            )
        ),
    )
    assert result.status == OptimizationStatus.NO_FINITE_CANDIDATE and not result.success


def test_powell_rejects_nonfinite_tolerances() -> None:
    """An infinite tolerance would accept the first sweep regardless of progress."""
    with pytest.raises(ValueError, match="objective_tolerance"):
        PowellConjugateDirectionsOptions(objective_tolerance=np.inf)
    with pytest.raises(ValueError, match="step_tolerance"):
        BrentOptions(step_tolerance=np.inf)
