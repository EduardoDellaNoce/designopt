# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check optimization of mapped quantities of interest and requirement performance scores.

Cover raw rejection, inactive evidence, response reuse and retention, and final qualification.
"""

from __future__ import annotations

from typing import Literal, NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import CallableMapping, DesignEvaluation, MappingResult
from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
    BayesianOptimizationResult,
    BayesianOptions,
    EvaluationBudget,
    GeneticAlgorithmOptions,
    MappedParetoResult,
    ParetoSearchOptions,
    SamplingOptions,
    SamplingResult,
    optimize_performance_score,
    optimize_quantities_of_interest,
    optimize_quantities_of_interest_pareto,
)
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.results import EvaluationCounts, OptimizationResult, OptimizationStatus


def _sequence_solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
    """Evaluate x**2 at 0.8, 0.6, 0.4, and 0.2, and return the best candidate x = 0.2."""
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
    """A mapping without physical feasibility outputs supports a performance-only objective."""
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
    # Three sweep rows, plus a new final-check request of the selected row 0.25.
    assert result.number_of_evaluations == 4


def test_response_method_may_return_a_bare_performance_array() -> None:
    """A bare performance array from a response method normalizes into usable rows."""

    class ArrayMapping:
        """Return raw shifted-square performance without a response wrapper."""

        def response(self, samples: FloatArray) -> FloatArray:
            """Return the performance column (x - 0.25)**2."""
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


def test_scalar_response_to_one_row_request_normalizes_to_one_column() -> None:
    """A scalar response to a one-row request normalizes into one performance column."""

    class ScalarMapping:
        """Return a scalar response for controlled one-row objective requests."""

        def response(self, samples: FloatArray) -> tuple[float, None]:
            """Return x**2 of the sole requested design as a scalar."""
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
    """The quantity workflow rejects a deficit record where it expects raw measures."""

    class DeficitMapping:
        """Return a deficit record where the quantity workflow requires raw measures."""

        def response(self, samples: FloatArray) -> DesignEvaluation:
            """Return the first coordinate as a performance deficit and no physical deficits."""
            return DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))

    with pytest.raises(TypeError, match="MappingResult"):
        optimize_quantities_of_interest(
            DeficitMapping(),  # type: ignore[arg-type]
            [0.5],
            [0],
            [1],
            lambda performance, physical: performance[:, 0],
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.25]])),
        )


def test_quantities_of_interest_restores_fixed_variables_in_batch_mapping() -> None:
    """Reduced optimizer rows restore the fixed coordinate before every model request."""

    class Mapping:
        """Log full design batches and return the second coordinate."""

        def __init__(self) -> None:
            """Create an empty log of full design batches."""
            self.samples: list[FloatArray] = []

        def response(self, samples: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Log the full designs and return their second coordinate."""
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
    # Two sweep rows, then a new final-check request of the selected row [5, 1].
    assert_allclose(np.vstack(mapping.samples), [[5.0, -1.0], [5.0, 1.0], [5.0, 1.0]], atol=1e-12)
    assert result.number_of_evaluations == 3


def test_quantity_mapper_retains_multiple_columns_for_solver_scalarization() -> None:
    """Two mapped objective columns keep the minimum, and raw rejection stays infeasible."""
    result = optimize_quantities_of_interest(
        # The rejected row x = 0 has the smaller placeholder sum but must stay infeasible.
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
def test_mapped_response_retention_preserves_result_and_full_work_count(
    policy: Literal["none", "metrics", "all"],
) -> None:
    """Response retention limits keep the selected outputs and the actual model-row count."""
    observed: list[FloatArray] = []

    def model(samples: FloatArray) -> tuple[FloatArray, None, FloatArray]:
        """Return x**2 and 1000 auxiliary columns that make retention observable."""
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
    """An empty model batch keeps its two-column response width and adds no counted work."""
    observed: list[int] = []

    def model(samples: FloatArray) -> tuple[FloatArray, None]:
        """Return the columns x**2 and x, also for zero rows, and log the row count."""
        observed.append(len(samples))
        return np.column_stack((samples[:, 0] ** 2, samples[:, 0])), None

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request an empty batch, then run the four controlled candidates."""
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
    """Objective and constraint requests of one design share a response with retention off."""
    observed: list[FloatArray] = []

    def model(samples: FloatArray) -> FloatArray:
        """Log every received model row and return x**2."""
        observed.extend(samples.copy())
        return samples**2

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request the objective and the constraints at x = 0.2, then run the sequence."""
        del options
        point = np.array([[0.2]])
        problem.objective(point)
        assert problem.constraints is not None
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
    # The probe at x = 0.2 costs one shared row; the sequence costs four.
    assert result.number_of_evaluations == 5
    assert result.evaluations == ()


def _stopped_result(
    problem: OptimizationProblem, point: FloatArray, value: float
) -> OptimizationResult:
    """Return a stopped result at the given design and objective value, with zero counts."""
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
    """A row subset of the latest batch is a new request with its own observation."""
    requested: dict[str, FloatArray] = {}

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return each row position, starting at one, as its measurement."""
        return np.arange(1, len(points) + 1, dtype=float).reshape(-1, 1), np.empty((len(points), 0))

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request the batch (0.25, 0.75), then the row 0.75 alone."""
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
    # The batch measures positions 1 and 2; the lone row 0.75 measures position 1 again.
    np.testing.assert_allclose(requested["selected"], [1.0], atol=1e-12)
    assert result.number_of_evaluations == 3


@pytest.mark.parametrize(("cache_size", "model_rows"), [(1, 3), (2, 2)])
def test_larger_response_cache_reuses_an_older_identical_request(
    cache_size: int, model_rows: int
) -> None:
    """A cache of two requests reuses an older identical request; a cache of one does not."""

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request the objective at 0.2 and 0.4, then the constraints at 0.2."""
        del options
        problem.objective(np.array([[0.2]]))
        problem.objective(np.array([[0.4]]))
        assert problem.constraints is not None
        problem.constraints.evaluate(np.array([[0.2]]))
        return _stopped_result(problem, np.array([0.2]), 0.04)

    result = optimize_quantities_of_interest(
        CallableMapping(lambda samples: samples**2),
        [0.8],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        inequality=lambda performance, physical: performance - 1.0,
        solver=solver,
        response_cache_size=cache_size,
    )
    # Requests: objective 0.2, objective 0.4, constraints 0.2, final check 0.2. Size 1 misses
    # the constraint request and reuses it for the check: three rows. Size 2 reuses the first
    # response for both: two rows.
    assert result.number_of_evaluations == model_rows
    assert_allclose(result.design, [0.2], atol=1e-12)
    assert result.objective == pytest.approx(0.04, abs=1e-12)


@pytest.mark.parametrize("option", ["maximum_response_records", "response_cache_size"])
@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_mapped_record_cap_and_cache_size_reject_invalid_values_before_model_work(
    option: str, limit: bool | int | float
) -> None:
    """An invalid retention cap or response-cache size fails before any model call."""

    def unexpected(samples: FloatArray) -> NoReturn:
        """Fail if the model is called."""
        raise AssertionError(f"unexpected rows {len(samples)}")

    with pytest.raises(ValueError, match=option):
        optimize_quantities_of_interest(
            CallableMapping(unexpected),
            [0.8],
            [0],
            [1],
            lambda p, f: p[:, 0],
            **{option: limit},  # type: ignore[arg-type]
        )


def test_raw_rejection_cannot_be_hidden_by_custom_mappers() -> None:
    """Custom mappers cannot hide raw positive-infinity rejection behind a smaller objective."""

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return performance 100 and reject x = 0 with a positive-infinite physical measure."""
        return np.full((len(points), 1), 100.0), np.where(points == 0.0, np.inf, -1.0)

    def objective(performance: FloatArray, physical: FloatArray) -> FloatArray:
        """Return the performance and assert that no rejected row reaches the mapper."""
        assert not np.any(np.isposinf(physical))
        return performance[:, 0]

    result = optimize_quantities_of_interest(
        CallableMapping(model),
        [0.5],
        [0.0],
        [1.0],
        objective,
        # This mapper reports satisfaction everywhere; only raw rejection excludes x = 0.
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


class _ThreeVariableMapping:
    """Map three variables to one performance and two physical measures, and count calls."""

    def __init__(self) -> None:
        """Start with zero counted calls."""
        self.calls = 0

    def response(self, designs: FloatArray) -> MappingResult:
        """Return the performance and physical measures of full design rows."""
        self.calls += 1
        performance = (designs[:, [0]] - 1.0) ** 2 + (designs[:, [2]] - 2.0) ** 2
        physical = np.column_stack((designs[:, 0] + designs[:, 2] - 2.0, designs[:, 0] - 0.5))
        return MappingResult(performance, physical)


def test_combined_constraint_mapper_matches_separate_mappers() -> None:
    """A combined constraint mapper gives the result and model rows of two separate mappers."""
    separate_mapping = _ThreeVariableMapping()
    separate = optimize_quantities_of_interest(
        separate_mapping,
        [0.0, 0.5, 0.0],
        [-5.0, -5.0],
        [5.0, 5.0],
        lambda performance, physical: performance[:, 0],
        inequality=lambda performance, physical: physical[:, :1],
        equality=lambda performance, physical: physical[:, 1:],
        fixed_variables=[False, True, False],
    )
    combined_mapping = _ThreeVariableMapping()
    combined = optimize_quantities_of_interest(
        combined_mapping,
        [0.0, 0.5, 0.0],
        [-5.0, -5.0],
        [5.0, 5.0],
        lambda performance, physical: performance[:, 0],
        combined=lambda performance, physical: (physical[:, :1], physical[:, 1:]),
        fixed_variables=[False, True, False],
    )
    # With x1 fixed, the equality gives x0 = 0.5 and the active inequality x2 = 1.5:
    # objective 0.25 + 0.25 = 0.5. Equal residuals give equal SLSQP paths and model rows.
    assert_allclose(separate.design, [0.5, 0.5, 1.5], atol=1e-5)
    assert separate.objective == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_array_equal(combined.design, separate.design)
    assert combined.objective == separate.objective
    assert combined.optimization.status is separate.optimization.status
    assert combined.number_of_evaluations == separate.number_of_evaluations
    assert combined_mapping.calls == separate_mapping.calls


def test_combined_and_separate_constraint_mappers_cannot_be_mixed() -> None:
    """A combined constraint mapper next to a separate one fails before any model call."""
    mapping = _ThreeVariableMapping()
    message = (
        r"^combined constraint mappers cannot be mixed with separate inequality or equality "
        r"mappers\.$"
    )
    with pytest.raises(ValueError, match=message):
        optimize_quantities_of_interest(
            mapping,
            [0.0, 0.5, 0.0],
            [-5.0, -5.0, -5.0],
            [5.0, 5.0, 5.0],
            lambda performance, physical: performance[:, 0],
            inequality=lambda performance, physical: physical[:, :1],
            combined=lambda performance, physical: (physical[:, :1], None),
        )
    with pytest.raises(ValueError, match=message):
        optimize_quantities_of_interest_pareto(
            mapping,
            [0.0, 0.5, 0.0],
            [-5.0, -5.0, -5.0],
            [5.0, 5.0, 5.0],
            lambda performance, physical: np.column_stack((performance[:, 0], physical[:, 0])),
            equality=lambda performance, physical: physical[:, 1:],
            combined=lambda performance, physical: (None, physical[:, 1:]),
        )
    assert mapping.calls == 0


def test_unknown_constraint_width_supports_an_initial_empty_usable_batch() -> None:
    """An all-rejected first batch still sets the constraint widths and reports rejection."""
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
    # The status qualifies the returned design; solver_status keeps the run termination.
    assert result.optimization.solver_status is OptimizationStatus.EVALUATIONS_COMPLETED


def test_discovered_constraint_width_skips_rejected_row_mappers() -> None:
    """Rejected rows skip mappers of known width; final qualification corrects a false success."""

    def mapper(performance: FloatArray, physical: FloatArray) -> float:
        """Return max(performance) - 10, a reduction without a value for an empty batch."""
        return float(np.max(performance)) - 10.0

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Observe usable x = 1, then claim a converged feasible result at rejected x = 0."""
        del options
        problem.objective(np.array([[1.0]]))
        assert problem.constraints is not None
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
    """A nonfinite mapped objective from usable rows fails as a callback error."""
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
    """A permissive Bayesian tolerance cannot certify a raw positive-infinity observation."""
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
    assert isinstance(result.optimization, BayesianOptimizationResult)
    assert not result.optimization.useful_completion
    assert result.optimization.status is OptimizationStatus.REJECTED_DESIGN
    assert result.optimization.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
    selected = result.optimization.selected_observation_index
    assert selected == 0
    assert_allclose(result.optimization.point, result.optimization.evaluated_points[selected])
    assert np.isposinf(result.objective)
    assert np.isposinf(result.optimization.objective_value)
    # The solver saw the finite rejection placeholder 1, inside its tolerance and threshold 2.
    assert result.optimization.evaluated_objectives[selected] == pytest.approx(1.0, abs=0.0)
    if noisy:
        # Noisy mode observes every solver request and the returned design once more.
        counts = result.optimization.counts
        assert result.number_of_evaluations == counts.objective + counts.constraints + 1
        assert result.final_evaluation is not None
    else:
        # Deterministic mode qualifies the observation by index without a model row.
        assert result.number_of_evaluations == result.optimization.counts.objective
        assert result.final_evaluation is None


def test_performance_score_uses_physical_deficits_as_constraints() -> None:
    """The score workflow returns the best physically feasible sampled design."""

    class Evaluator:
        """Provide a score that prefers larger x and the physical limit x <= 0.75."""

        def evaluate(self, samples: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Return performance deficit -x - 1 and physical deficit x - 0.75."""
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
    # The score prefers larger x, but the physical limit x <= 0.75 makes the row 0.5 best.
    assert_allclose(result.design, np.array([0.5]))
    assert result.objective == pytest.approx(-1.5, abs=5e-8)
    # A completed explicit sweep is a budget stop: a usable feasible design, not a success.
    assert result.optimization.feasible and not result.optimization.success
    assert isinstance(result.optimization, SamplingResult)
    assert result.optimization.evaluated_constraints is not None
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

    def __init__(self, table: FloatArray) -> None:
        """Keep the literal performance-deficit table."""
        self.table = table

    def evaluate(self, points: FloatArray) -> tuple[FloatArray, FloatArray, None]:
        """Select deficit rows by the rounded first coordinate; all physical deficits are -1."""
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
    weight: FloatArray, deficits: list[list[float]], expected: list[float]
) -> None:
    """The default score weights violations and margins and ignores inactive -inf deficits."""
    result = optimize_performance_score(
        _TableEvaluator(np.array(deficits)),
        [0.0],
        [0.0],
        [2.0],
        # The singleton axes of the weight array flatten.
        performance_weight=weight,
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [1.0], [2.0]])),
    )
    # Unit weights: |(3, 4)| = 5, -(4 * 9)**(1/2) = -6, and the inactive row leaves -9.
    # Weights (2, 1): |(6, 8)| = 10 and -(1**2 * 8)**(1/3) = -2.
    assert isinstance(result.optimization, SamplingResult)
    assert result.optimization.evaluated_objectives is not None
    np.testing.assert_allclose(result.optimization.evaluated_objectives, expected, atol=1e-12)


def test_default_performance_score_requires_a_performance_requirement() -> None:
    """Default scoring rejects a response without performance requirement columns."""

    class EmptyEvaluator:
        """Return no performance deficits and one satisfied physical deficit."""

        def evaluate(self, points: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Return an empty performance group and the physical deficit -1 for every row."""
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
    """A custom score_bad callback replaces the default violation aggregation."""

    class Evaluator:
        """Provide positive performance deficits and the physical limit x <= 0.75."""

        def evaluate(self, samples: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Return the violated deficit (x - 0.5)**2 + 0.1 and physical deficit x - 0.75."""
            performance = (samples[:, [0]] - 0.5) ** 2 + 0.1
            physical = samples[:, [0]] - 0.75
            return performance, physical, None

    calls: list[FloatArray] = []

    def score_bad(
        deficits: FloatArray, weights: FloatArray, *args: object, **kwargs: object
    ) -> FloatArray:
        """Log violated rows and score each as 100 times its sum, unlike the default norm."""
        calls.append(deficits.copy())
        return np.sum(deficits, axis=1) * 100.0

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
    # At x = 0.5 the deficit is 0.1, so the injected score is 100 * 0.1 = 10.
    assert result.objective == pytest.approx(10.0, abs=5e-8)


@pytest.mark.parametrize("performance_failure", [True, False])
def test_initial_all_rejected_score_batch_needs_no_score_reduction(
    performance_failure: bool,
) -> None:
    """An all-rejected first score batch calls no score and reports the objective +inf."""

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Put positive-infinity rejection in the performance or the physical measures."""
        failed = np.full((len(points), 1), np.inf)
        usable = np.zeros((len(points), 1))
        return (failed, usable) if performance_failure else (usable, failed)

    class Evaluator:
        """Expose the controlled raw responses as signed requirement deficits."""

        def evaluate(self, points: FloatArray) -> DesignEvaluation:
            """Return both deficit groups with positive infinity kept as rejection."""
            performance, physical = model(points)
            return DesignEvaluation(
                performance_deficit=performance,
                physical_feasibility_deficit=physical,
                metadata=None,
            )

    def forbidden_score(
        deficits: FloatArray, weights: FloatArray, *args: object, **kwargs: object
    ) -> NoReturn:
        """Fail if the workflow scores a rejected row."""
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
    """The score workflow rejects raw measures presented as signed deficits."""

    class MeasureEvaluator:
        """Return raw measures where the score workflow requires signed deficits."""

        def evaluate(self, samples: FloatArray) -> MappingResult:
            """Return a MappingResult of the raw measures 5 and 6."""
            return MappingResult(np.array([[5.0], [6.0]])[: len(samples)])

    with pytest.raises(TypeError, match="evaluator"):
        optimize_performance_score(
            MeasureEvaluator(),  # type: ignore[arg-type]
            [0.5],
            [0.0],
            [1.0],
            solver="sampling",
            options=SamplingOptions(points=np.array([[0.25], [0.75]])),
        )


def test_inactive_physical_deficit_keeps_raw_evidence_and_weighted_finite_residual() -> None:
    """Inactive physical evidence stays -inf; the solver gets a finite weighted placeholder."""

    class Evaluator:
        """Supply a satisfied performance deficit and an inactive physical requirement."""

        def evaluate(self, points: FloatArray) -> DesignEvaluation:
            """Return performance deficit -2 and the inactive physical deficit -inf."""
            return DesignEvaluation(
                performance_deficit=np.full((len(points), 1), -2.0),
                physical_feasibility_deficit=np.full((len(points), 1), -np.inf),
                metadata=None,
            )

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Check the solver constraint values at x = 0.5 and return a feasible result there."""
        del options
        points = np.array([[0.5]])
        value = float(np.asarray(problem.objective(points)).reshape(-1)[0])
        assert problem.constraints is not None
        constraints = problem.constraints.evaluate(points)
        # Weight 2 turns the inactive placeholder -1 into -2; the rejection residual stays -1.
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
    """Inactive deficits stay neutral while an active physical limit stays effective."""

    class Evaluator:
        """Provide score -x, an inactive physical column, and optionally the limit x <= 0.5."""

        def evaluate(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Return the score deficit -x and the physical deficits of the fixture."""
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
        # The optimum lies on the limit, so a roundoff step beyond it reports infeasible.
        assert result.optimization.feasible is bool(np.all(selected.physical_feasibility <= 0.0))
    np.testing.assert_allclose(result.design, [1.0 if inactive_only else 0.5], atol=1e-6)
    assert all(
        np.all(np.isneginf(record.physical_feasibility[:, 0])) for record in result.evaluations
    )


def test_small_positive_physical_deficit_fails_final_qualification() -> None:
    """A physical deficit of 5e-7 inside the solver tolerance fails final qualification."""

    class Evaluator:
        """Provide a satisfied performance deficit and a small positive physical deficit."""

        def evaluate(self, points: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Return performance deficit -1 and physical deficit 5e-7 for every row."""
            return np.full((len(points), 1), -1.0), np.full((len(points), 1), 5e-7), None

    result = optimize_performance_score(
        Evaluator(),
        [0.5],
        [0.0],
        [1.0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.5]])),
    )
    assert isinstance(result.optimization, SamplingResult)
    assert result.optimization.evaluated_constraints is not None
    assert result.optimization.evaluated_constraints.feasible()[0]
    # Final qualification uses the requirement label deficit <= 0, not the solver tolerance.
    assert result.optimization.feasible is False
    assert not result.optimization.success
    assert result.optimization.status is OptimizationStatus.FINAL_FEASIBILITY_FAILED
    assert result.objective == pytest.approx(-1.0, abs=1e-12)


def test_mapped_inequality_negative_infinity_needs_a_raw_negative_infinity() -> None:
    """A mapped -inf residual needs a raw -inf; finite evidence cannot make a limit inactive."""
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
    """Noisy final qualification uses one fresh observation for objective and constraints."""
    calls = [0]

    def model(points: FloatArray) -> FloatArray:
        """Return the call number as the measure of every requested row."""
        calls[0] += 1
        return np.full((len(points), 1), float(calls[0]))

    observed: list[float] = []

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request x = 0.5 twice and claim a converged feasible result there."""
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
    # Noisy mode reuses no response, so identical requests observe 1 and 2.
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


@pytest.mark.parametrize(("tolerance", "passes"), [(None, True), (1e-6, False)])
def test_noisy_final_check_defaults_to_the_solver_tolerance(
    tolerance: float | None, passes: bool
) -> None:
    """The noisy final check uses the solver tolerance unless the caller gives another one."""
    result = optimize_quantities_of_interest(
        CallableMapping(lambda points: np.ones((len(points), 1))),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        # The residual 5e-4 lies between 1e-6 and the Bayesian tolerance 1e-3.
        inequality=lambda performance, physical: performance - (1.0 - 5e-4),
        solver="bayesian",
        options=BayesianOptions(
            initial_evaluations=1, max_iterations=0, constraint_tolerance=1e-3, rng=0
        ),
        noisy_repeat_evaluations=True,
        constraint_tolerance=tolerance,
    )
    assert result.optimization.feasible is passes
    if passes:
        assert result.optimization.status is result.optimization.solver_status
    else:
        assert result.optimization.status is OptimizationStatus.FINAL_FEASIBILITY_FAILED


@pytest.mark.parametrize("noisy", [False, True])
def test_denied_initial_batch_leaves_qualification_unavailable(noisy: bool) -> None:
    """A denied initial batch adds no qualification model row and leaves feasibility unknown."""
    rows: list[int] = []

    def model(points: FloatArray) -> FloatArray:
        """Log the requested row count and return x**2."""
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
    """An empty start adds no design and supplies no value for a fixed variable."""
    mapping = CallableMapping(lambda samples: (samples[:, [0]] - 0.25) ** 2)
    result = optimize_quantities_of_interest(
        mapping,
        np.empty((0, 1)),
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        # One batch of three rows; the default size ceil(sqrt(3)) = 2 would split the sweep.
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
    """Mapped Pareto archive designs restore the fixed coordinate 7."""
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
    """Noisy Pareto qualification reports fresh archive values and flags each failed row."""
    calls = [0]
    final_call = [0]

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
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
    # The second run changes only the last call, the fresh archive observation: it adds 10
    # to the first objective and fails the first row. The search path stays the same.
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


def test_noisy_final_response_rechecks_a_pareto_hypervolume_target() -> None:
    """A fresh archive observation below the hypervolume target withdraws the target success."""
    calls = [0]
    final_call = [0]

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return x**2 and (1 - x)**2, offset only on the selected call number."""
        calls[0] += 1
        first = points[:, 0] ** 2
        if calls[0] == final_call[0]:
            first = first + 10.0
        return np.column_stack((first, (1.0 - points[:, 0]) ** 2)), np.zeros((len(points), 1))

    def run() -> MappedParetoResult:
        """Run the seeded noisy Pareto workflow from a reset call counter."""
        calls[0] = 0
        return optimize_quantities_of_interest_pareto(
            CallableMapping(model),
            [0.5],
            [0.0],
            [1.0],
            lambda performance, physical: performance,
            options=ParetoSearchOptions(
                population_size=4,
                max_iterations=3,
                rng=7,
                hypervolume_reference_point=np.array([2.0, 2.0]),
                hypervolume_target=0.5,
            ),
            noisy_repeat_evaluations=True,
        )

    reference = run()
    assert reference.optimization.success
    assert reference.optimization.status is OptimizationStatus.OBJECTIVE_THRESHOLD
    # The fresh observation adds 10 to the first objective, so every row lies beyond the
    # reference point (2, 2) and the fresh hypervolume is 0.
    final_call[0] = calls[0]
    result = run()
    assert np.all(result.final_feasible)
    assert not result.optimization.success
    assert result.optimization.status is OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED
    assert result.optimization.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.optimization.final_hypervolume == 0.0


def test_failed_noisy_threshold_recheck_reports_final_objective_threshold_failed() -> None:
    """A fresh final objective above the sampling threshold withdraws the threshold success."""
    calls = [0]

    def model(points: FloatArray) -> FloatArray:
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
    # Calls observe 0 (objective, below 0.5), 1 (constraints), and 2 (fresh final check).
    assert result.objective == pytest.approx(2.0, abs=0.0)
    assert result.optimization.status is OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED
    assert result.optimization.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert not result.optimization.success
    assert result.optimization.feasible is True


def test_deterministic_run_keeps_the_record_that_qualified_the_returned_design() -> None:
    """A deterministic run keeps the response record that qualified its returned design."""
    result = optimize_quantities_of_interest(
        CallableMapping(lambda samples: (samples[:, [0]] - 0.25) ** 2),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
        solver="sampling",
        options=SamplingOptions(points=np.array([[0.0], [0.25], [1.0]]), batch_size=3),
    )
    # The design 0.25 is a row subset of the one-batch sweep, so qualification observes it
    # again as the fourth model row.
    final = result.final_evaluation
    assert final is not None
    assert_allclose(final.designs, [[0.25]], atol=0.0)
    assert_allclose(final.performance, [[0.0]], atol=1e-12)
    assert final is result.evaluations[-1]
    assert result.number_of_evaluations == 4


class _CountingBowlEvaluator:
    """Return a bowl performance deficit with minimum (0.3, -0.2) and count model rows."""

    def __init__(self, physical_width: int, reject_above: float = np.inf) -> None:
        """Store the physical width and rejection threshold, and reset the row counter."""
        self.physical_width = physical_width
        self.reject_above = reject_above
        self.rows = 0

    def evaluate(self, samples: FloatArray) -> tuple[FloatArray, FloatArray, None]:
        """Return the bowl deficit, the physical deficits x - 5, and no metadata."""
        self.rows += len(samples)
        performance = np.sum((samples - [0.3, -0.2]) ** 2, axis=1, keepdims=True) - 0.5
        performance[samples[:, 0] > self.reject_above] = np.inf
        physical = np.repeat(samples[:, :1] - 5.0, self.physical_width, axis=1)
        return performance, physical, None


@pytest.mark.parametrize("solver", ["scipy-minimize", "SciPy_Minimize"])
def test_default_solver_omits_the_constant_rejection_inequality(solver: str) -> None:
    """The default solver omits a rejection inequality that is constant near the start."""
    evaluator = _CountingBowlEvaluator(physical_width=0)
    result = optimize_performance_score(
        evaluator, [0.9, 0.9], [-2.0, -2.0], [2.0, 2.0], solver=solver
    )
    assert result.optimization.counts.constraints == 0
    # The first solver request reuses the start observation, so model rows stay within
    # the solver objective rows.
    assert evaluator.rows == result.number_of_evaluations <= result.optimization.counts.objective
    assert result.optimization.feasible
    assert_allclose(result.design, [0.3, -0.2], atol=1e-4)


@pytest.mark.parametrize(
    ("physical_width", "start", "solver", "noisy", "reject_above"),
    [
        (1, [0.9, 0.9], "scipy-minimize", False, np.inf),
        (0, [2.0, 0.9], "scipy-minimize", False, np.inf),
        (0, [0.9, 0.9], "pattern-search", False, np.inf),
        (0, [0.9, 0.9], "scipy-minimize", True, np.inf),
        (0, [0.9, 0.9], "scipy-minimize", False, 0.8),
    ],
)
def test_rejection_inequality_stays_where_it_informs_or_costs_no_row(
    physical_width: int, start: list[float], solver: str, noisy: bool, reject_above: float
) -> None:
    """The rejection inequality stays when any condition of the omission rule fails."""
    evaluator = _CountingBowlEvaluator(physical_width, reject_above)
    # Each case breaks one omission condition: a physical requirement, a start on a bound,
    # another solver, noisy mode, or a rejected start.
    result = optimize_performance_score(
        evaluator,
        start,
        [-2.0, -2.0],
        [2.0, 2.0],
        solver=solver,
        noisy_repeat_evaluations=noisy,
    )
    assert result.optimization.counts.constraints > 0
