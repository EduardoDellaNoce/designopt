"""Check bounded Nelder-Mead and covariance matrix adaptation evolution strategy (CMA-ES).

Rotated quadratics have known minima and test movement across correlated coordinates.
Fixed dimensions and box boundaries restrict every evaluated design.
Controlled plateaus expose simplex shrink behavior. Population records expose covariance and
sampling results.
Evaluation budgets and retention limits must preserve the actual work and termination cause.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from designopt.point.evaluation import EvaluationOptions
from designopt.point.methods.covariance_matrix_adaptation import (
    CovarianceMatrixAdaptationOptions,
    covariance_matrix_adaptation,
)
from designopt.point.methods.nelder_mead import NelderMeadOptions, nelder_mead
from designopt.point.problem import NonlinearConstraints, OptimizationProblem
from designopt.point.results import IterationRecord, OptimizationResult, OptimizationStatus


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_rotated_quadratic_minimum(method: Callable[..., OptimizationResult]) -> None:
    """Learn correlated curvature and approach a known interior minimum."""

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return a rotated anisotropic quadratic with known zero minimum."""
        centered = points - [0.2, -0.4]
        return (centered[:, 0] + centered[:, 1]) ** 2 + 30 * (centered[:, 0] - centered[:, 1]) ** 2

    problem = OptimizationProblem.from_bounds(
        objective=objective, initial_design=[2.0, 2.0], lower=[-2.0, -2.0], upper=[2.0, 2.0]
    )
    if method is covariance_matrix_adaptation:
        result = method(
            problem,
            options=CovarianceMatrixAdaptationOptions(
                generator=np.random.default_rng(12),
            ),
        )
    else:
        result = method(problem)
    assert result.success
    np.testing.assert_allclose(result.point, [0.2, -0.4], atol=2e-5)
    assert result.objective_value < 1e-9
    assert np.all(np.diff(result.objective_history) <= 1e-12)


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_bounds_and_fixed_coordinate(method: Callable[..., OptimizationResult]) -> None:
    """Every evaluated design respects faces and fixed coordinates."""
    evaluated: list[NDArray[np.float64]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Collect actual designs and minimize at an upper face."""
        evaluated.append(points.copy())
        return (points[:, 0] - 2) ** 2 + points[:, 2] ** 2

    problem = OptimizationProblem.from_bounds(
        objective=objective,
        initial_design=[0.0, 7.0, 1.0],
        lower=[0.0, 7.0, -1.0],
        upper=[1.0, 7.0, 1.0],
    )
    options = (
        CovarianceMatrixAdaptationOptions(generator=np.random.default_rng(3), max_iterations=600)
        if method is covariance_matrix_adaptation
        else NelderMeadOptions()
    )
    result = method(problem, options=options)
    samples = np.vstack(evaluated)
    assert np.all(problem.bounds.contains(samples))
    np.testing.assert_allclose(samples[:, 1], 7.0)
    np.testing.assert_allclose(result.point, [1.0, 7.0, 0.0], atol=2e-4)
    assert result.counts.objective == samples.shape[0]
    assert result.counts.objective_batches == len(evaluated)


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_all_fixed_box_needs_only_one_evaluation(method: Callable[..., OptimizationResult]) -> None:
    """A singleton feasible domain returns its sole design immediately.

    No free coordinate exists, so the solver evaluates the sole feasible design without taking a
    step.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2, initial_design=[2.0], lower=[2.0], upper=[2.0]
    )
    result = method(problem)
    assert result.success
    assert result.counts.objective == 1
    assert result.n_iterations == 0
    assert result.objective_value == pytest.approx(4.0)


@pytest.mark.parametrize("budget", [1, 2, 4, 7, 12])
def test_nelder_mead_evaluation_budget(budget: int) -> None:
    """Initialization, trial choices, and partial shrinks honor row budgets."""
    samples: list[NDArray[np.float64]] = []

    def objective(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """A plateau makes repeated contraction and shrink necessary."""
        samples.append(points.copy())
        return np.ones(points.shape[0])

    problem = OptimizationProblem.from_bounds(
        objective=objective, initial_design=[0.0, 0.0], lower=[-1.0, -1.0], upper=[1.0, 1.0]
    )
    result = nelder_mead(problem, options=NelderMeadOptions(max_evaluations=budget))
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective <= budget
    assert result.counts.objective == np.vstack(samples).shape[0]
    assert not result.success


def test_nelder_mead_reports_expansion_and_shrink_geometry() -> None:
    """Useful expansion and plateau shrinking expose interpretable geometry."""
    expansion_problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] - 0.8) ** 2,
        initial_design=[0.1],
        lower=[0.0],
        upper=[1.0],
    )
    expanding = nelder_mead(expansion_problem, options=NelderMeadOptions(max_iterations=1))
    assert expanding.history[0].operation == "expansion"
    assert expanding.objective_value < expanding.initial_objective_value
    plateau_problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.ones(points.shape[0]),
        initial_design=[0.5],
        lower=[0.0],
        upper=[1.0],
    )
    shrinking = nelder_mead(plateau_problem, options=NelderMeadOptions(max_iterations=1))
    record = shrinking.history[0]
    assert record.operation == "shrink"
    assert np.ptp(record.simplex[:, 0]) < np.ptp(record.starting_simplex[:, 0])
    np.testing.assert_allclose(record.trial_objectives, 1.0)
    with pytest.raises(ValueError):
        record.simplex[0, 0] = 0.0


def test_nelder_mead_boundary_initialization_does_not_collapse() -> None:
    """A corner start explores both free dimensions rather than clipping them away."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - [0.2, 0.7]) ** 2, axis=1),
        initial_design=[1.0, 1.0],
        lower=[0.0, 0.0],
        upper=[1.0, 1.0],
    )
    result = nelder_mead(problem, options=NelderMeadOptions(initial_step=1.0))
    assert result.success
    np.testing.assert_allclose(result.point, [0.2, 0.7], atol=1e-5)


def test_cma_covariance_and_sampling_trace() -> None:
    """Covariance remains positive definite while sampled points respect the box."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: (points[:, 0] + points[:, 1]) ** 2 + 20 * points[:, 1] ** 2,
        initial_design=[0.8, 0.8],
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
    )
    result = covariance_matrix_adaptation(
        problem,
        options=CovarianceMatrixAdaptationOptions(
            generator=np.random.default_rng(9),
            max_iterations=20,
        ),
    )
    for record in result.history:
        assert np.all(np.linalg.eigvalsh(record.covariance) > 0.0)
        np.testing.assert_allclose(record.covariance, record.covariance.T, atol=1e-12)
        assert np.all(problem.bounds.contains(record.population))
        np.testing.assert_allclose(
            record.population_objectives, problem.objective(record.population), atol=1e-12
        )
        assert record.step_size > 0.0
        assert np.all(record.recombination_weights > 0.0)
        assert np.sum(record.recombination_weights) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        result.history[0].covariance[0, 0] = 0.0


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_stop_callback_and_sparse_history(method: Callable[..., OptimizationResult]) -> None:
    """Callbacks see every step while retained history follows its stride."""
    observed: list[int] = []

    def stop(record: IterationRecord) -> bool:
        """Request a stop on the seventh actual step."""
        observed.append(record.iteration)
        return record.iteration == 7

    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 0.3) ** 2, axis=1),
        initial_design=[0.9, 0.8],
        lower=[0.0, 0.0],
        upper=[1.0, 1.0],
    )
    options = (
        CovarianceMatrixAdaptationOptions(
            stop_callback=stop, history_stride=3, generator=np.random.default_rng(2)
        )
        if method is covariance_matrix_adaptation
        else NelderMeadOptions(stop_callback=stop, history_stride=3)
    )
    result = method(problem, options=options)
    assert result.status is OptimizationStatus.STOPPED
    assert result.n_iterations == 7
    assert observed == list(range(1, 8))
    assert [record.iteration for record in result.history] == [1, 3, 6, 7]
    assert not result.success


def test_cma_complete_generation_budget_and_initial_incumbent() -> None:
    """A best initial point is retained and incomplete generations are not sampled.

    Admit generation work as a complete batch. Keep the incumbent (best candidate so far)
    independently of newly sampled
    candidates.
    """
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum(points**2, axis=1),
        initial_design=[0.0, 0.0],
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
    )
    result = covariance_matrix_adaptation(
        problem,
        options=CovarianceMatrixAdaptationOptions(
            population_size=6, max_evaluations=14, generator=np.random.default_rng(1)
        ),
    )
    assert result.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.counts.objective == 13
    assert result.n_iterations == 2
    np.testing.assert_allclose(result.point, [0.0, 0.0], atol=1e-15)
    assert result.objective_value == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("generations", [0, 3])
def test_cma_result_populations_describe_evaluated_designs(generations: int) -> None:
    """Generic population plots receive initial and final evaluated batches."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - 0.2) ** 2, axis=1),
        initial_design=[0.0, 0.0],
        lower=[-1.0, -1.0],
        upper=[1.0, 1.0],
    )
    result = covariance_matrix_adaptation(
        problem,
        options=CovarianceMatrixAdaptationOptions(
            max_iterations=generations, generator=np.random.default_rng(4)
        ),
    )
    np.testing.assert_allclose(result.initial_population, [[0.0, 0.0]])
    np.testing.assert_allclose(result.initial_population_objectives, [0.08], atol=1e-12)
    np.testing.assert_allclose(
        result.final_population_objectives, problem.objective(result.final_population), atol=1e-12
    )
    assert np.all(problem.bounds.contains(result.final_population))
    if generations:
        np.testing.assert_allclose(result.final_population, result.history[-1].population)
    else:
        np.testing.assert_allclose(result.final_population, [[0.0, 0.0]])


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_scalarization_and_zero_iteration_result(method: Callable[..., OptimizationResult]) -> None:
    """Scalarized vector objectives and zero-step requests preserve accounting."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: np.column_stack((points[:, 0] ** 2, (points[:, 0] - 1) ** 2)),
        initial_design=[0.5],
        lower=[0.0],
        upper=[1.0],
    )
    evaluation = EvaluationOptions(scalarizer=lambda values: values[:, 0] + 2 * values[:, 1])
    options = (
        CovarianceMatrixAdaptationOptions(max_iterations=0, evaluation=evaluation)
        if method is covariance_matrix_adaptation
        else NelderMeadOptions(max_iterations=0, evaluation=evaluation)
    )
    result = method(problem, options=options)
    assert result.initial_objective_value == pytest.approx(0.75)
    assert result.n_iterations == 0
    assert result.status is OptimizationStatus.MAX_ITERATIONS
    assert result.objective_value <= result.initial_objective_value


@pytest.mark.parametrize("method", [nelder_mead, covariance_matrix_adaptation])
def test_unsupported_constraints_rejected(method: Callable[..., OptimizationResult]) -> None:
    """Reject constraint types that the selected derivative-free solver does not support."""
    problem = OptimizationProblem.from_bounds(
        objective=lambda points: points[:, 0] ** 2,
        initial_design=[0.0],
        lower=[-1.0],
        upper=[1.0],
        constraints=NonlinearConstraints(inequality=lambda points: points[:, 0] + 0.5),
    )
    with pytest.raises(ValueError, match="constraints"):
        method(problem)


@pytest.mark.parametrize(
    "factory, keywords, error",
    [
        (NelderMeadOptions, {"max_iterations": True}, TypeError),
        (NelderMeadOptions, {"initial_step": 0.0}, ValueError),
        (NelderMeadOptions, {"expansion": 1.0}, ValueError),
        (NelderMeadOptions, {"reflection": np.inf}, ValueError),
        (NelderMeadOptions, {"contraction": 1.0}, ValueError),
        (NelderMeadOptions, {"shrink": np.nan}, ValueError),
        (NelderMeadOptions, {"history_stride": 0}, ValueError),
        (CovarianceMatrixAdaptationOptions, {"population_size": 3}, ValueError),
        (CovarianceMatrixAdaptationOptions, {"population_size": 4.5}, TypeError),
        (CovarianceMatrixAdaptationOptions, {"generator": 4}, TypeError),
        (CovarianceMatrixAdaptationOptions, {"initial_step_size": np.nan}, ValueError),
        (CovarianceMatrixAdaptationOptions, {"objective_tolerance": -1.0}, ValueError),
        (CovarianceMatrixAdaptationOptions, {"stop_callback": False}, TypeError),
    ],
)
def test_invalid_controls(
    factory: Callable[..., object], keywords: dict[str, object], error: type[Exception]
) -> None:
    """Reject controls that would make sampling, geometry, or stopping invalid."""
    with pytest.raises(error, match=next(iter(keywords))):
        factory(**keywords)
