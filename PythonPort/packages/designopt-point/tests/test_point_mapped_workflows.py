"""Check optimization of mapped quantities of interest and requirement performance scores.

Controlled solvers use literal candidate sequences with known best designs.
Raw requirement signals stay in the retained evidence. Solvers receive finite placeholder values.
Inactive negative infinity is satisfied evidence. Positive infinity rejects a row.
Objective and constraint consumers share the latest response without retaining response history.
Only an identical request reuses that response; noisy mode never reuses it.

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
    EvaluationBudget,
    GeneticAlgorithmOptions,
    MappedParetoResult,
    ParetoSearchOptions,
    SamplingOptions,
    optimize_performance_score,
    optimize_quantities_of_interest,
    optimize_quantities_of_interest_pareto,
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
    """A mapping with no physical-feasibility outputs supports a performance-only objective.

    The sweep evaluates three rows in one batch. The final check of the selected row 0.25 is a
    new request, so the model evaluates four rows.
    """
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
    assert result.number_of_evaluations == 4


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
    """Reduced sample rows reconstruct fixed coordinates before model evaluation.

    The final check of the selected row [5, 1] is a new request after the two-row sweep.
    """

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
    assert_allclose(np.vstack(mapping.samples), [[5.0, -1.0], [5.0, 1.0], [5.0, 1.0]], atol=1e-12)
    assert result.number_of_evaluations == 3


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


def test_row_subset_of_the_latest_batch_requires_a_new_observation() -> None:
    """Only an identical request reuses the latest response.

    The model returns the row positions 1 and 2 for the batch (0.25, 0.75). The later request
    for the row 0.75 alone is a new request, so the model returns its position 1 again. Its
    record never carries the metadata of the earlier batch.
    """
    requested: dict[str, np.ndarray] = {}

    def model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return each row position as its literal measurement."""
        return np.arange(1, len(points) + 1, dtype=float).reshape(-1, 1), np.empty((len(points), 0))

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request a batch and then one of its rows."""
        del options
        problem.objective(np.array([[0.25], [0.75]]))
        requested["selected"] = np.asarray(problem.objective(np.array([[0.75]])))
        return _stopped_result(problem, np.array([0.75]), 1.0)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver=solver,
    )
    np.testing.assert_allclose(requested["selected"], [1.0], atol=1e-12)
    assert result.number_of_evaluations == 3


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

    The rejection column remains sufficient to reject every candidate. The status names the
    model rejection, and ``solver_status`` keeps the termination of the sampling run: the
    qualification describes the returned design, not the run.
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
    assert result.optimization.status is OptimizationStatus.REJECTED_DESIGN
    assert result.optimization.solver_status is OptimizationStatus.EVALUATIONS_COMPLETED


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
    assert result.optimization.status is OptimizationStatus.REJECTED_DESIGN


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


@pytest.mark.parametrize("noisy", [False, True])
def test_bayesian_global_tolerance_cannot_certify_raw_rejection(noisy: bool) -> None:
    """A global tolerance of two cannot certify a selected raw positive-infinity observation.

    The finite rejection placeholder is one. Raw final evidence has stronger meaning than
    a solver tolerance, and final qualification must retain that meaning. In both modes the
    qualified copy reports REJECTED_DESIGN with the objective positive infinity, in one
    construction. The observation identity stays exact: the index, the selected point, and the
    raw ``evaluated_objectives`` row with its placeholder one. ``solver_status`` keeps the
    threshold stop that the solver reached under its tolerance. Deterministic mode qualifies the
    observation by index without a model row; noisy mode observes the design once more.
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
        noisy_repeat_evaluations=noisy,
    )
    assert not result.optimization.feasible
    assert not result.optimization.success
    assert not result.optimization.useful_completion
    assert result.optimization.status is OptimizationStatus.REJECTED_DESIGN
    assert result.optimization.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
    selected = result.optimization.selected_observation_index
    assert selected == 0
    assert_allclose(result.optimization.point, result.optimization.evaluated_points[selected])
    assert np.isposinf(result.objective)
    assert np.isposinf(result.optimization.objective_value)
    assert result.optimization.evaluated_objectives[selected] == pytest.approx(1.0, abs=0.0)
    if noisy:
        # Noisy mode observes every solver request and the returned design once more.
        counts = result.optimization.counts
        assert result.number_of_evaluations == counts.objective + counts.constraints + 1
        assert result.final_evaluation is not None
    else:
        assert result.number_of_evaluations == result.optimization.counts.objective
        assert result.final_evaluation is None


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
    The rejected selected design has no score, so the reported objective is positive infinity.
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
    assert np.isposinf(result.objective)
    assert np.isposinf(result.optimization.objective_value)
    assert not result.optimization.feasible
    assert not result.optimization.success
    assert result.optimization.status is OptimizationStatus.REJECTED_DESIGN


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
    """Inactive deficits are neutral while an active physical limit remains effective.

    With the active limit, the optimum x = 0.5 lies on the limit. Final qualification uses the
    requirement label deficit <= 0, so a roundoff step beyond the limit reports infeasible.
    """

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
    if inactive_only:
        assert result.optimization.success
    else:
        selected = result.evaluations[-1]
        assert_allclose(selected.designs, [result.design], rtol=0.0, atol=0.0)
        assert result.optimization.feasible is bool(np.all(selected.physical_feasibility <= 0.0))
    np.testing.assert_allclose(result.design, [1.0 if inactive_only else 0.5], atol=1e-6)
    assert all(
        np.all(np.isneginf(record.physical_feasibility[:, 0])) for record in result.evaluations
    )


def test_small_positive_physical_deficit_fails_final_qualification() -> None:
    """A raw physical deficit of 5e-7 passes the solver tolerance 1e-6 but violates its label.

    Requirement satisfaction is deficit <= 0, so the selected design is reported infeasible
    with the qualification status FINAL_FEASIBILITY_FAILED.
    """

    class Evaluator:
        def evaluate(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, None]:
            return np.full((len(points), 1), -1.0), np.full((len(points), 1), 5e-7), None

    result = optimize_performance_score(
        Evaluator(),
        [0.5],
        [0.0],
        [1.0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.5]])),
    )
    assert result.optimization.evaluated_constraints.feasible()[0]
    assert result.optimization.feasible is False
    assert not result.optimization.success
    assert result.optimization.status is OptimizationStatus.FINAL_FEASIBILITY_FAILED
    assert result.objective == pytest.approx(-1.0, abs=1e-12)


def test_mapped_inequality_negative_infinity_needs_a_raw_negative_infinity() -> None:
    """A mapper -inf from the finite measure 0 is invalid arithmetic, not an inactive limit."""
    with pytest.raises(ValueError, match="raw -inf"):
        optimize_quantities_of_interest(
            CallableMapping(lambda points: np.zeros((len(points), 1))),
            [0.5],
            [0.0],
            [1.0],
            lambda performance, physical: performance[:, 0],
            inequality=lambda performance, physical: np.full((len(performance), 1), -np.inf),
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.5]])),
        )


@pytest.mark.parametrize("limit", [10.0, 0.0])
def test_noisy_mode_qualifies_the_returned_design_with_one_fresh_observation(limit: float) -> None:
    """Each model call returns its own call number, so no two observations agree.

    Noisy mode reuses no response: the two identical solver requests observe 1 and 2. The
    returned objective and the final check both come from the last call. The inequality
    ``performance - limit`` passes for the limit 10 and fails for the limit 0.
    """
    calls = [0]

    def model(points: np.ndarray) -> np.ndarray:
        """Return the call number as the measure of every requested row."""
        calls[0] += 1
        return np.full((len(points), 1), float(calls[0]))

    observed: list[float] = []

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request the same design twice and claim a converged feasible endpoint."""
        del options
        point = np.array([[0.5]])
        for _ in range(2):
            observed.append(float(np.asarray(problem.objective(point)).reshape(-1)[0]))
        return OptimizationResult(
            problem=problem,
            point=point[0],
            objective_value=observed[-1],
            status=OptimizationStatus.CONVERGED,
            success=True,
            message="controlled endpoint",
            n_iterations=1,
            counts=EvaluationCounts(),
            feasible=True,
            initial_point=point[0],
            initial_objective_value=observed[0],
        )

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        inequality=lambda performance, physical: performance - limit,
        solver=solver,
        noisy_repeat_evaluations=True,
    )
    assert observed == [1.0, 2.0]
    final = result.final_evaluation
    assert final is not None
    assert final.performance[0, 0] == result.number_of_evaluations
    assert result.objective == final.performance[0, 0]
    passes = limit == 10.0
    assert result.optimization.feasible is passes
    assert result.optimization.success is passes
    assert result.optimization.status is (
        OptimizationStatus.CONVERGED if passes else OptimizationStatus.FINAL_FEASIBILITY_FAILED
    )


@pytest.mark.parametrize("noisy", [False, True])
def test_denied_initial_batch_leaves_qualification_unavailable(noisy: bool) -> None:
    """A budget that denies the initial population adds no qualification model row.

    The genetic algorithm evaluates no design under the zero budget. The workflow then observes
    no design for qualification, in either mode: the objective stays NaN, ``feasible`` stays
    None, and the model receives no row.
    """
    rows: list[int] = []

    def model(points: np.ndarray) -> np.ndarray:
        """Record the requested row count and return a quadratic measure."""
        rows.append(len(points))
        return points[:, [0]] ** 2

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver="genetic-algorithm",
        options=GeneticAlgorithmOptions(population_size=4, rng=1),
        evaluation_budget=EvaluationBudget(total=0),
        noisy_repeat_evaluations=noisy,
    )
    assert sum(rows) == 0
    assert result.number_of_evaluations == 0
    assert np.isnan(result.objective)
    assert result.optimization.status is OptimizationStatus.MAX_EVALUATIONS
    assert result.optimization.feasible is None
    assert result.final_evaluation is None


def test_empty_start_searches_only_the_solver_generated_designs() -> None:
    """An empty start adds no design, so the sweep (0, 0.25, 1) selects 0.25.

    The sweep runs as one batch of three rows, so the first retained response holds exactly
    these three designs and no start row. The default batch size, ceil(sqrt(3)) = 2 rows, would
    split the sweep over two responses.

    An empty start supplies no fixed value, so a fixed variable raises.
    """
    mapping = CallableMapping(lambda samples: (samples[:, [0]] - 0.25) ** 2)
    result = optimize_quantities_of_interest(
        mapping,
        np.empty((0, 1)),
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [0.25], [1.0]]), batch_size=3),
    )
    assert_allclose(result.design, [0.25], atol=1e-12)
    assert_allclose(result.evaluations[0].designs, [[0.0], [0.25], [1.0]], atol=1e-12)
    with pytest.raises(ValueError, match="fixed variables"):
        optimize_quantities_of_interest(
            mapping,
            np.empty((0, 2)),
            [0.0, 0.0],
            [1.0, 1.0],
            lambda performance, physical: performance[:, 0],
            fixed_variables=np.array([True, False]),
        )


def test_mapped_pareto_search_returns_reconstructed_archive_designs() -> None:
    """The fixed coordinate 7 is restored in every archive design of x**2 and (1 - x)**2."""
    result = optimize_quantities_of_interest_pareto(
        CallableMapping(
            lambda points: np.column_stack((points[:, 0] ** 2, (1.0 - points[:, 0]) ** 2))
        ),
        [0.5, 7.0],
        [0.0],
        [1.0],
        lambda performance, physical: performance,
        fixed_variables=np.array([False, True]),
        options=ParetoSearchOptions(population_size=4, max_iterations=1, rng=7),
    )
    assert result.designs.shape[0] > 0
    assert_allclose(result.designs[:, 1], 7.0, atol=0.0)
    assert_allclose(result.designs[:, :1], result.optimization.pareto_designs, atol=0.0)
    assert not np.any(result.rejected)
    assert np.all(result.final_feasible)
    assert_allclose(result.objectives, result.optimization.pareto_objectives, atol=0.0)
    assert result.final_evaluation is not None


def test_noisy_pareto_mode_qualifies_the_archive_with_one_fresh_observation() -> None:
    """Noisy Pareto mode observes the archive once more and reports that observation.

    A first run counts the mapping calls of the seeded search, N. A second run repeats the same
    requests and changes only call N, the fresh archive observation: it adds 10 to the first
    objective column and violates the inequality ``physical <= 0`` in the first archive row. The
    search path is therefore identical. The returned objective rows are the fresh rows, and
    ``final_feasible`` marks only the first row as failed. The failed row withdraws success and
    feasibility with FINAL_FEASIBILITY_FAILED, and
    ``solver_status`` keeps the loop termination.
    """
    calls = [0]
    final_call = [0]

    def model(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return x**2 and (1 - x)**2, changed only on the selected call number."""
        calls[0] += 1
        first = points[:, 0] ** 2
        second = (1.0 - points[:, 0]) ** 2
        violation = np.zeros((len(points), 1))
        if calls[0] == final_call[0]:
            first = first + 10.0
            violation[0, 0] = 1.0
        return np.column_stack((first, second)), violation

    def run() -> MappedParetoResult:
        """Run the seeded noisy Pareto workflow from a reset call counter."""
        calls[0] = 0
        return optimize_quantities_of_interest_pareto(
            CallableMapping(model),
            [0.5],
            [0.0],
            [1.0],
            lambda performance, physical: performance,
            inequality=lambda performance, physical: physical,
            options=ParetoSearchOptions(population_size=4, max_iterations=1, rng=7),
            noisy_repeat_evaluations=True,
        )

    reference = run()
    final_call[0] = calls[0]
    result = run()
    assert np.all(reference.final_feasible)
    assert result.number_of_evaluations == reference.number_of_evaluations
    assert_allclose(
        result.optimization.pareto_designs, reference.optimization.pareto_designs, atol=0.0
    )
    final = result.final_evaluation
    assert final is not None
    assert_allclose(final.designs, result.designs, atol=0.0)
    offset = np.array([10.0, 0.0])
    assert_allclose(result.objectives, result.optimization.pareto_objectives + offset, atol=1e-12)
    assert not np.any(result.rejected)
    assert not result.final_feasible[0]
    assert np.all(result.final_feasible[1:])
    assert not result.optimization.success
    assert result.optimization.feasible is False
    assert result.optimization.status is OptimizationStatus.FINAL_FEASIBILITY_FAILED
    assert result.optimization.solver_status is reference.optimization.status


def test_failed_noisy_threshold_recheck_reports_final_objective_threshold_failed() -> None:
    """A fresh final objective above the sampling threshold withdraws the threshold success.

    Each model call returns its call index. Sampling observes the objective 0, below the
    threshold 0.5, and its constraint request observes call 1. The fresh final observation has
    the objective 2, above the threshold. The status then names the failed recheck,
    FINAL_OBJECTIVE_THRESHOLD_FAILED. The design stays feasible, and ``solver_status``
    keeps the threshold stop of the sampling run.
    """
    calls = [0]

    def model(points: np.ndarray) -> np.ndarray:
        """Return the number of earlier calls as the measure of every requested row."""
        value = float(calls[0])
        calls[0] += 1
        return np.full((len(points), 1), value)

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.25],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.25]]), objective_threshold=0.5),
        noisy_repeat_evaluations=True,
    )
    assert result.objective == pytest.approx(2.0, abs=0.0)
    assert result.optimization.status is OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED
    assert result.optimization.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert not result.optimization.success
    assert result.optimization.feasible is True


def test_deterministic_run_keeps_the_record_that_qualified_the_returned_design() -> None:
    """A deterministic sampling run returns the response of its returned design.

    The sweep (0, 0.25, 1) runs as one batch. The returned design 0.25 is a row subset of that
    batch, so final qualification observes it once more. That one-row record, the fourth model
    row, is ``final_evaluation``; the metrics retention keeps it as the last record.
    """
    result = optimize_quantities_of_interest(
        CallableMapping(lambda samples: (samples[:, [0]] - 0.25) ** 2),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [0.25], [1.0]]), batch_size=3),
    )
    final = result.final_evaluation
    assert final is not None
    assert_allclose(final.designs, [[0.25]], atol=0.0)
    assert_allclose(final.performance, [[0.0]], atol=1e-12)
    assert final is result.evaluations[-1]
    assert result.number_of_evaluations == 4
