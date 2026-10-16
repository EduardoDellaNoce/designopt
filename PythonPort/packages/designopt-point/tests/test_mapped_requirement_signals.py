"""Preserve raw requirement signals while giving solvers finite callback values.

Inactive negative infinity remains satisfied evidence. Positive infinity rejects a row.
Finite placeholders prevent solver arithmetic from hiding or spreading that rejection.
Cached row evidence prevents final qualification from inventing another observation.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from types import SimpleNamespace

import numpy as np
import pytest

from designopt.core import CallableMapping, MappingResult
from designopt.point import (
    BayesianOptions,
    SamplingOptions,
    optimize_performance_score,
    optimize_quantities_of_interest,
)
from designopt.point.problem import OptimizationProblem
from designopt.point.results import EvaluationCounts, OptimizationResult, OptimizationStatus
from designopt.point.workflow_mapping import _ResponseCache


def test_raw_rejection_cannot_be_hidden_by_custom_mappers() -> None:
    """An invalid row loses to a valid row even when its placeholder objective is smaller.

    The user constraint mapper deliberately reports a satisfaction margin for usable rows.
    The permanent rejection inequality still excludes the raw invalid design.
    """

    def model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Reject x=0 through a physical response, with finite performance everywhere."""
        return np.full((len(points), 1), 100.0), np.where(points == 0.0, np.inf, -1.0)

    def objective(performance: np.ndarray, physical: np.ndarray) -> np.ndarray:
        """Use the performance of usable rows without consuming rejection signals."""
        assert not np.any(np.isposinf(physical))
        return performance[:, 0]

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.5],
        [0.0],
        [1.0],
        objective,
        inequality=lambda performance, physical: np.full((len(performance), 1), -100.0),
        equality=lambda performance, physical: np.zeros((len(performance), 1)),
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [1.0]])),
        response_retention="all",
    )
    np.testing.assert_allclose(result.design, [1.0], atol=1e-12)
    assert result.objective == pytest.approx(100.0, abs=1e-12)
    assert result.optimization.feasible
    assert any(np.any(np.isposinf(record.physical_feasibility)) for record in result.evaluations)


@pytest.mark.parametrize("performance_failure", [True, False])
def test_initial_all_rejected_score_batch_needs_no_score_reduction(
    performance_failure: bool,
) -> None:
    """The performance score is never computed from a row that the raw model rejects.

    Its width is one by contract, so an all-rejected first batch needs no empty reduction.
    """

    def model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Supply rejection through either response group."""
        failed = np.full((len(points), 1), np.inf)
        usable = np.zeros((len(points), 1))
        return (failed, usable) if performance_failure else (usable, failed)

    class Evaluator:
        """Expose the controlled raw responses as signed requirement deficits."""

        def evaluate(self, points: np.ndarray) -> SimpleNamespace:
            """Return both deficit groups with their original sample alignment."""
            performance, physical = model(points)
            return SimpleNamespace(
                performance_deficit=performance,
                physical_feasibility_deficit=physical,
                metadata=None,
            )

    def forbidden_score(values: np.ndarray, *args: object, **kwargs: object) -> np.ndarray:
        """Fail if the adapter tries to derive a score from rejected evidence."""
        raise AssertionError("Rejected model rows do not have a usable objective.")

    result = optimize_performance_score(
        Evaluator(),
        [0.5],
        [0.0],
        [1.0],
        score_good=forbidden_score,
        score_bad=forbidden_score,
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.5]])),
    )
    assert np.isfinite(result.objective)
    assert not result.optimization.feasible
    assert not result.optimization.success
    assert result.optimization.status is OptimizationStatus.INFEASIBLE


def test_quantity_mapper_retains_multiple_columns_for_solver_scalarization() -> None:
    """Two mapped objective columns retain the analytic minimum after linear scalarization.

    Raw model rejection has a smaller placeholder sum and must remain infeasible.
    """
    result = optimize_quantities_of_interest(
        CallableMapping(lambda points: np.where(points == 0.0, np.inf, (points - 0.25) ** 2)),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: np.column_stack((performance[:, 0], performance[:, 0])),
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [0.25], [1.0]])),
    )
    np.testing.assert_allclose(result.design, [0.25], atol=1e-12)
    assert result.objective == pytest.approx(0.0, abs=1e-12)
    assert result.optimization.feasible


def test_unknown_constraint_width_supports_an_initial_empty_usable_batch() -> None:
    """An empty vectorized constraint result declares its columns before all-invalid sampling.

    The rejection column remains sufficient to reject every candidate.
    """
    result = optimize_quantities_of_interest(
        CallableMapping(lambda points: np.full((len(points), 1), np.inf)),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        inequality=lambda performance, physical: np.zeros((len(performance), 2)),
        equality=lambda performance, physical: np.zeros((len(performance), 1)),
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.5]])),
    )
    assert not result.optimization.feasible
    assert result.optimization.status is OptimizationStatus.INFEASIBLE


def test_discovered_constraint_width_skips_rejected_row_mappers() -> None:
    """Previously established mapper widths avoid empty reductions on later rejected rows.

    A supplied solver claims success at the rejected endpoint. Final qualification corrects it.
    """

    def mapper(performance: np.ndarray, physical: np.ndarray) -> float:
        """Use a reduction that has no mathematical value for an empty batch."""
        return float(np.max(performance)) - 10.0

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Establish a usable observation, then return an explicitly rejected endpoint."""
        del options
        problem.objective(np.array([[1.0]]))
        problem.constraints.evaluate(np.array([[1.0]]))
        rejected = np.array([[0.0]])
        objective_value = float(np.asarray(problem.objective(rejected)).reshape(-1)[0])
        constraints = problem.constraints.evaluate(rejected)
        assert np.all(np.isfinite(constraints.inequality))
        return OptimizationResult(
            problem=problem,
            point=rejected[0],
            objective_value=objective_value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="controlled endpoint",
            n_iterations=1,
            counts=EvaluationCounts(),
            feasible=True,
            initial_point=np.array([1.0]),
            initial_objective_value=-9.0,
        )

    result = optimize_quantities_of_interest(
        CallableMapping(lambda points: np.where(points == 0.0, np.inf, points)),
        [1.0],
        [0.0],
        [1.0],
        mapper,
        inequality=mapper,
        equality=mapper,
        solver=solver,
    )
    assert not result.optimization.success
    assert not result.optimization.feasible
    assert result.optimization.status is OptimizationStatus.INFEASIBLE


@pytest.mark.parametrize("invalid", [np.inf, -np.inf, np.nan])
def test_usable_objective_mapper_must_return_finite_values(invalid: float) -> None:
    """A derived nonfinite objective from usable evidence remains a callback error."""
    with pytest.raises(ValueError, match="mapped objective"):
        optimize_quantities_of_interest(
            CallableMapping(lambda points: points),
            [0.5],
            [0.0],
            [1.0],
            lambda performance, physical: np.full(len(performance), invalid),
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.5]])),
        )


def test_performance_score_rejects_an_evaluator_that_returns_measures() -> None:
    """Measures 5 and 6 are raw quantities; scoring them as deficits would invert their meaning."""

    class MeasureEvaluator:
        def evaluate(self, samples: np.ndarray) -> MappingResult:
            return MappingResult(np.array([[5.0], [6.0]])[: len(samples)])

    with pytest.raises(TypeError, match="evaluator"):
        optimize_performance_score(
            MeasureEvaluator(),
            [0.5],
            [0.0],
            [1.0],
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.25], [0.75]])),
        )


def test_inactive_physical_deficit_keeps_raw_evidence_and_weighted_finite_residual() -> None:
    """A weight of two changes the inactive solver placeholder from minus one to minus two.

    The retained physical evidence stays negative infinity and cannot reject the design.
    """

    class Evaluator:
        """Supply a satisfying performance deficit and an inactive physical requirement."""

        def evaluate(self, points: np.ndarray) -> SimpleNamespace:
            """Return sample-aligned signed requirement deficits."""
            return SimpleNamespace(
                performance_deficit=np.full((len(points), 1), -2.0),
                physical_feasibility_deficit=np.full((len(points), 1), -np.inf),
                metadata=None,
            )

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Expose the actual solver constraint values at a manually chosen point."""
        del options
        points = np.array([[0.5]])
        value = float(np.asarray(problem.objective(points)).reshape(-1)[0])
        constraints = problem.constraints.evaluate(points)
        np.testing.assert_allclose(constraints.inequality, [[-2.0, -1.0]], atol=1e-12)
        return OptimizationResult(
            problem=problem,
            point=points[0],
            objective_value=value,
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="controlled endpoint",
            n_iterations=0,
            counts=EvaluationCounts(),
            feasible=True,
            initial_point=points[0],
            initial_objective_value=value,
        )

    result = optimize_performance_score(
        Evaluator(),
        [0.5],
        [0.0],
        [1.0],
        physical_feasibility_weight=2.0,
        solver=solver,
    )
    assert result.optimization.feasible
    assert result.objective == pytest.approx(-2.0, abs=1e-12)
    assert np.all(np.isneginf(result.evaluations[-1].physical_feasibility))


def test_bayesian_global_tolerance_cannot_certify_raw_rejection() -> None:
    """A global tolerance of two cannot certify a selected raw positive-infinity observation.

    The finite rejection placeholder is one. Raw final evidence has stronger meaning than
    a solver tolerance, and final qualification must retain that meaning.
    """
    result = optimize_quantities_of_interest(
        CallableMapping(lambda points: np.full((len(points), 1), np.inf)),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver="bayesian",
        options=BayesianOptions(
            initial_evaluations=1,
            max_iterations=0,
            constraint_tolerance=2.0,
            objective_threshold=2.0,
        ),
    )
    assert not result.optimization.feasible
    assert not result.optimization.success
    assert not result.optimization.useful_completion
    assert result.optimization.status is OptimizationStatus.INFEASIBLE
    selected = result.optimization.selected_observation_index
    assert result.objective == pytest.approx(
        result.optimization.evaluated_objectives[selected], abs=1e-12
    )
    assert result.number_of_evaluations == result.optimization.counts.objective


def test_unique_cached_batch_row_retains_original_observation() -> None:
    """Selecting one uniquely stored coordinate retains its original raw observation."""
    cache = _ResponseCache(
        lambda points: (
            np.arange(1, len(points) + 1, dtype=float).reshape(-1, 1),
            np.empty((len(points), 0)),
            None,
        ),
        np.array([[0.5]]),
        np.array([False]),
        "all",
        None,
    )
    cache.evaluate(np.array([[0.25], [0.75]]))
    selected = cache.evaluate(np.array([[0.75]]))
    np.testing.assert_allclose(selected.performance, [[2.0]], atol=1e-12)
    np.testing.assert_allclose(selected.designs, [[0.75]], atol=1e-12)


def test_ambiguous_cached_duplicate_rows_require_a_new_observation() -> None:
    """A coordinate-only request cannot identify either duplicate noisy observation.

    Evaluate the requested row rather than attaching an arbitrary previous measurement.
    """

    def model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
        """Return different literal measurements for a two-row batch and a later singleton."""
        performance = np.array([[1.0], [2.0]]) if len(points) == 2 else np.array([[3.0]])
        return performance, np.empty((len(points), 0)), None

    cache = _ResponseCache(
        model,
        np.array([[0.5]]),
        np.array([False]),
        "all",
        None,
    )
    cache.evaluate(np.array([[0.5], [0.5]]))
    selected = cache.evaluate(np.array([[0.5]]))
    np.testing.assert_allclose(selected.performance, [[3.0]], atol=1e-12)
