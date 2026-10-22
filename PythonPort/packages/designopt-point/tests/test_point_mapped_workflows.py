"""Check optimization of mapped quantities of interest and requirement performance scores.

Controlled solvers use literal candidate sequences with known best designs.
Raw requirement signals stay in the retained evidence. Solvers receive finite placeholder values.
Inactive negative infinity is satisfied evidence. Positive infinity rejects a row.
Objective and constraint consumers share the latest response without retaining response history.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import CallableMapping, DesignEvaluation, MappingResult
from designopt.point import (
    BayesianOptions,
    SamplingOptions,
    optimize_performance_score,
    optimize_quantities_of_interest,
)
from designopt.point.adapters import ScipyMinimizeOptions
from designopt.point.problem import OptimizationProblem
from designopt.point.results import EvaluationCounts, OptimizationResult, OptimizationStatus


def _sequence_solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
    """Evaluate four analytic candidates and return their known best design."""
    del options
    for value in (0.8, 0.6, 0.4, 0.2):
        problem.objective(np.array([[value]]))
    return OptimizationResult(
        problem=problem,
        point=np.array([0.2]),
        objective_value=0.04,
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled candidates",
        n_iterations=0,
        counts=EvaluationCounts(objective=4),
        initial_point=np.array([0.8]),
        initial_objective_value=0.64,
    )


def test_performance_only_core_mapping_optimizes_through_point_public_api() -> None:
    """A mapping with no physical-feasibility outputs supports a performance-only objective."""
    mapping = CallableMapping(lambda samples: (samples[:, [0]] - 0.25) ** 2)
    result = optimize_quantities_of_interest(
        mapping,
        [0.5],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0], [0.25], [1]])),
    )
    np.testing.assert_allclose(result.design, [0.25], atol=1e-12)
    assert result.objective == pytest.approx(0, abs=1e-12)
    assert all(record.physical_feasibility.shape[1] == 0 for record in result.evaluations)
    assert result.number_of_evaluations == 3


def test_response_method_may_return_a_bare_performance_array() -> None:
    class ArrayMapping:
        def response(self, samples: np.ndarray) -> np.ndarray:
            return (samples[:, [0]] - 0.25) ** 2

    result = optimize_quantities_of_interest(
        ArrayMapping(),
        [0.5],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0], [0.25], [1]])),
    )
    np.testing.assert_allclose(result.design, [0.25], atol=1e-12)
    assert all(record.physical_feasibility.shape[1] == 0 for record in result.evaluations)


def test_scalar_response_and_shaped_empty_batch_are_normalized_at_consumer() -> None:
    """Single-row scalars remain usable response forms."""

    class ScalarMapping:
        """Return a scalar response for controlled one-row objective requests."""

        def response(self, samples: np.ndarray) -> tuple[float, None]:
            """Provide the square of the sole supplied candidate."""
            return float(samples[0, 0] ** 2), None

    result = optimize_quantities_of_interest(
        ScalarMapping(),
        [0.8],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver=_sequence_solver,
    )
    assert result.objective == pytest.approx(0.04, abs=1e-12)
    assert result.evaluations[-1].performance.shape == (1, 1)


def test_quantity_workflow_rejects_a_deficit_response() -> None:
    class DeficitMapping:
        def response(self, samples: np.ndarray) -> DesignEvaluation:
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    with pytest.raises(TypeError, match="MappingResult"):
        optimize_quantities_of_interest(
            DeficitMapping(),
            [0.5],
            [0],
            [1],
            lambda performance, physical: performance[:, 0],
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.25]])),
        )


def test_quantities_of_interest_restores_fixed_variables_in_batch_mapping() -> None:
    """Reduced sample rows reconstruct fixed coordinates before model evaluation."""

    class Mapping:
        def __init__(self) -> None:
            self.samples = []

        def response(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
            self.samples.append(samples.copy())
            return samples[:, [1]], np.empty((samples.shape[0], 0)), None

    mapping = Mapping()
    result = optimize_quantities_of_interest(
        mapping,
        np.array([5.0, 0.0]),
        np.array([5.0, -2.0]),
        np.array([5.0, 2.0]),
        lambda performance, _physical: (performance[:, 0] - 1.0) ** 2,
        fixed_variables=np.array([True, False]),
        solver="sampling",
        options=SamplingOptions(points=np.array([[-1.0], [1.0]])),
    )
    assert_allclose(result.design, np.array([5.0, 1.0]))
    assert_allclose(np.vstack(mapping.samples), [[5.0, -1.0], [5.0, 1.0]], atol=1e-12)
    assert result.number_of_evaluations == 2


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


@pytest.mark.parametrize("policy", ["none", "metrics", "all"])
def test_mapped_response_retention_preserves_result_and_full_work_count(policy: str) -> None:
    """Limiting stored responses preserves mapped outputs and actual evaluation counts."""
    observed: list[np.ndarray] = []

    def model(samples: np.ndarray) -> tuple[np.ndarray, None, np.ndarray]:
        """Return expensive auxiliary evidence for controlled response rows."""
        observed.extend(samples.copy())
        return samples**2, None, np.ones((len(samples), 1000))

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.8],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver=_sequence_solver,
        response_retention=policy,
        maximum_response_records=2,
    )
    np.testing.assert_allclose(result.design, [0.2], atol=1e-12)
    assert result.objective == pytest.approx(0.04, abs=1e-12)
    assert result.number_of_evaluations == len(observed)
    assert result.number_of_evaluations == 4
    assert result.response_retention == policy
    assert len(result.evaluations) <= 2
    if policy == "none":
        assert result.evaluations == ()
    else:
        np.testing.assert_allclose(result.evaluations[-1].designs, [[0.2]], atol=1e-12)
    assert result.responses_truncated == (policy == "all")


def test_mapped_empty_batch_preserves_known_response_width_without_counting_work() -> None:
    """A processed empty model batch preserves its two-output layout."""
    observed: list[int] = []

    def model(samples: np.ndarray) -> tuple[np.ndarray, None]:
        """Return two declared quantities even when no rows were requested."""
        observed.append(len(samples))
        return np.column_stack((samples[:, 0] ** 2, samples[:, 0])), None

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Exercise the empty callback rules before controlled candidate work."""
        del options
        output = problem.objective(np.empty((0, 1)))
        assert np.asarray(output).shape == (0,)
        return _sequence_solver(problem)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.8],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        solver=solver,
        response_retention="all",
    )
    assert result.evaluations[0].performance.shape == (0, 2)
    assert result.evaluations[0].physical_feasibility.shape == (0, 0)
    assert result.number_of_evaluations == sum(observed)
    assert result.number_of_evaluations == 4


def test_exact_last_response_cache_remains_independent_of_no_retention() -> None:
    """Objective and constraint consumers reuse a response even with snapshots off."""
    observed: list[np.ndarray] = []

    def model(samples: np.ndarray) -> np.ndarray:
        """Count all model rows actually received."""
        observed.extend(samples.copy())
        return samples**2

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Consume both mapped channels for the same candidate."""
        del options
        point = np.array([[0.2]])
        problem.objective(point)
        problem.constraints.evaluate(point)
        return _sequence_solver(problem)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.8],
        [0],
        [1],
        lambda performance, physical: performance[:, 0],
        inequality=lambda performance, physical: performance - 1,
        solver=solver,
        response_retention="none",
    )
    assert result.number_of_evaluations == len(observed)
    assert result.number_of_evaluations == 5
    assert result.evaluations == ()


def _stopped_result(
    problem: OptimizationProblem, point: np.ndarray, value: float
) -> OptimizationResult:
    """Return a stopped result at a supplied design and objective value."""
    return OptimizationResult(
        problem=problem,
        point=point,
        objective_value=value,
        status=OptimizationStatus.STOPPED,
        success=False,
        message="controlled requests",
        n_iterations=0,
        counts=EvaluationCounts(),
        initial_point=point,
        initial_objective_value=value,
    )


def test_unique_cached_batch_row_retains_its_original_observation() -> None:
    """A later request for the unique row 0.75 reuses its stored measurement.

    The model returns the row positions 1 and 2 for the batch (0.25, 0.75).
    """
    requested: dict[str, np.ndarray] = {}

    def model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return each row position as its literal measurement."""
        return np.arange(1, len(points) + 1, dtype=float).reshape(-1, 1), np.empty((len(points), 0))

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request a batch and then one of its unique rows."""
        del options
        problem.objective(np.array([[0.25], [0.75]]))
        requested["selected"] = np.asarray(problem.objective(np.array([[0.75]])))
        return _stopped_result(problem, np.array([0.75]), 2.0)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver=solver,
    )
    np.testing.assert_allclose(requested["selected"], [2.0], atol=1e-12)
    assert result.number_of_evaluations == 2


def test_ambiguous_cached_duplicate_rows_require_a_new_observation() -> None:
    """A coordinate cannot identify one of two noisy duplicate observations.

    The batch (0.5, 0.5) returns 1 and 2. The later single request returns the new value 3.
    """
    requested: dict[str, np.ndarray] = {}

    def model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return different literal measurements for a two-row batch and a later singleton."""
        performance = np.array([[1.0], [2.0]]) if len(points) == 2 else np.array([[3.0]])
        return performance, np.empty((len(points), 0))

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request duplicate rows and then their shared coordinate."""
        del options
        problem.objective(np.array([[0.5], [0.5]]))
        requested["selected"] = np.asarray(problem.objective(np.array([[0.5]])))
        return _stopped_result(problem, np.array([0.5]), 3.0)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver=solver,
    )
    np.testing.assert_allclose(requested["selected"], [3.0], atol=1e-12)
    assert result.number_of_evaluations == 3


def test_reordered_cached_rows_keep_their_measurements_with_signed_zero() -> None:
    """Reordered unique rows reuse the measurements 13, 11, 12, and 13.

    Negative zero matches positive zero, so only the first batch of three rows reaches the model.
    """
    requested: dict[str, np.ndarray] = {}

    def model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return literal measurements in request order."""
        return np.array([[11.0], [12.0], [13.0]])[: len(points)], np.empty((len(points), 0))

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request three unique rows and then a reordered selection with a repeated row."""
        del options
        problem.objective(np.array([[0.0, 2.0], [1.0, 3.0], [2.0, 4.0]]))
        requested["reordered"] = np.asarray(
            problem.objective(np.array([[2.0, 4.0], [-0.0, 2.0], [1.0, 3.0], [2.0, 4.0]]))
        )
        return _stopped_result(problem, np.array([0.0, 2.0]), 11.0)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.0, 2.0],
        [-5.0, -5.0],
        [5.0, 5.0],
        lambda performance, physical: performance[:, 0],
        solver=solver,
        response_retention="none",
    )
    np.testing.assert_allclose(requested["reordered"], [13.0, 11.0, 12.0, 13.0], atol=1e-12)
    assert result.number_of_evaluations == 3
    assert result.evaluations == ()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_mapped_retention_limit_rejects_invalid_options_before_model_work(limit: object) -> None:
    """A malformed retention cap is diagnosed before invoking a model."""

    def unexpected(samples: np.ndarray) -> np.ndarray:
        """Reject unintended model invocation."""
        raise AssertionError(f"unexpected rows {len(samples)}")

    with pytest.raises(ValueError, match="maximum_response_records"):
        optimize_quantities_of_interest(
            CallableMapping(unexpected),
            [0.8],
            [0],
            [1],
            lambda p, f: p[:, 0],
            maximum_response_records=limit,
        )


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


def test_performance_score_uses_physical_deficits_as_constraints() -> None:
    """The score workflow returns the best physically feasible sampled design."""

    class Evaluator:
        def evaluate(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
            performance = -samples[:, [0]] - 1.0
            physical = samples[:, [0]] - 0.75
            return performance, physical, None

    result = optimize_performance_score(
        Evaluator(),
        np.array([0.0]),
        np.array([0.0]),
        np.array([1.0]),
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [0.5], [1.0]])),
    )
    assert_allclose(result.design, np.array([0.5]))
    assert result.objective == pytest.approx(-1.5, abs=5e-8)
    # A completed explicit sweep is a budget stop: a usable feasible design, not a success.
    assert result.optimization.feasible and not result.optimization.success
    assert_allclose(
        result.optimization.evaluated_constraints.inequality[:, 0],
        [-0.75, -0.25, 0.25],
        atol=1e-12,
    )
    np.testing.assert_array_equal(
        result.optimization.evaluated_constraints.feasible(), [True, True, False]
    )


class _TableEvaluator:
    """Return one literal row of performance deficits for each design index 0, 1, or 2."""

    def __init__(self, table: np.ndarray) -> None:
        self.table = table

    def evaluate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
        """Select deficit rows by the rounded first coordinate."""
        rows = np.rint(points[:, 0]).astype(int)
        return self.table[rows], np.full((len(points), 1), -1.0), None


@pytest.mark.parametrize(
    ("weight", "deficits", "expected"),
    [
        (np.ones((1, 1, 2)), [[3.0, 4.0], [-4.0, -9.0], [-np.inf, -9.0]], [5.0, -6.0, -9.0]),
        (np.array([[[2.0, 1.0]]]), [[3.0, 8.0], [-1.0, -8.0], [-np.inf, -9.0]], [10.0, -2.0, -9.0]),
    ],
)
def test_default_performance_score_weights_deficits_and_ignores_infinite_margins(
    weight: np.ndarray, deficits: list[list[float]], expected: list[float]
) -> None:
    """Violated rows score the weighted norm of violations. Satisfied rows score the negative
    weighted geometric mean of margins.

    A negative-infinite deficit is an inactive requirement. The weight array can be flattened.
    """
    result = optimize_performance_score(
        _TableEvaluator(np.array(deficits)),
        [0.0],
        [0.0],
        [2.0],
        performance_weight=weight,
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [1.0], [2.0]])),
    )
    # Unit weights: |(3, 4)| = 5, -(4 * 9)**(1/2) = -6, and the inactive row leaves -9.
    # Weights (2, 1): |(6, 8)| = 10 and -(1**2 * 8)**(1/3) = -2.
    np.testing.assert_allclose(result.optimization.evaluated_objectives, expected, atol=1e-12)


def test_default_performance_score_requires_a_performance_requirement() -> None:
    """A score needs at least one performance deficit column."""

    class EmptyEvaluator:
        """Return no performance deficits and one satisfied physical deficit."""

        def evaluate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
            """Return an empty performance group for every row."""
            return np.empty((len(points), 0)), np.full((len(points), 1), -1.0), None

    with pytest.raises(ValueError, match="performance"):
        optimize_performance_score(
            EmptyEvaluator(),
            [0.0],
            [0.0],
            [2.0],
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.0]])),
        )


def test_performance_score_forwards_score_options_to_deficit_to_label_score() -> None:
    """A custom score_bad callback replaces the default aggregation."""

    class Evaluator:
        def evaluate(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
            performance = (samples[:, [0]] - 0.5) ** 2 + 0.1
            physical = samples[:, [0]] - 0.75
            return performance, physical, None

    calls: list[np.ndarray] = []

    def score_bad(violated: np.ndarray, _weights: np.ndarray) -> np.ndarray:
        calls.append(violated.copy())
        return np.sum(violated, axis=1) * 100.0

    result = optimize_performance_score(
        Evaluator(),
        np.array([0.0]),
        np.array([0.0]),
        np.array([1.0]),
        score_bad=score_bad,
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [0.5], [1.0]])),
    )
    assert_allclose(result.design, np.array([0.5]))
    assert calls
    assert result.objective == pytest.approx(10.0, abs=5e-8)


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


@pytest.mark.parametrize("inactive_only", [False, True])
def test_performance_workflow_keeps_inactive_physical_evidence(inactive_only: bool) -> None:
    """Inactive deficits are neutral while an active physical limit remains effective."""

    class Evaluator:
        def evaluate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            physical = np.full((len(points), 1), -np.inf)
            if not inactive_only:
                physical = np.hstack((physical, points[:, :1] - 0.5))
            return (-points[:, :1], physical)

    result = optimize_performance_score(
        Evaluator(),
        [0.25],
        [0.0],
        [1.0],
        physical_feasibility_weight=2.0,
        response_retention="all",
        options=ScipyMinimizeOptions(scipy_options={"maxiter": 50, "ftol": 1e-10}),
    )
    assert result.optimization.success
    np.testing.assert_allclose(result.design, [1.0 if inactive_only else 0.5], atol=1e-6)
    assert all(
        np.all(np.isneginf(record.physical_feasibility[:, 0])) for record in result.evaluations
    )
