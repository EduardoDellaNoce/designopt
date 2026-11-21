# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check optimization of mapped quantities of interest and requirement performance scores.

Controlled solvers use literal candidate sequences with known best designs.
Raw requirement signals stay in the retained evidence. Solvers receive finite placeholder values.
Inactive negative infinity is satisfied evidence. Positive infinity rejects a row.
Objective and constraint consumers share the latest response without retaining response history.
Only an identical request reuses that response; noisy mode never reuses it.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import NoReturn

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designoptpy.core import CallableMapping, DesignEvaluation, MappingResult
from designoptpy.core.arrays import FloatArray
from designoptpy.point import (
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
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.point.problem import OptimizationProblem
from designoptpy.point.results import EvaluationCounts, OptimizationResult, OptimizationStatus


def _sequence_solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
    """Evaluate four analytic candidates and return their known best design.

    Parameters
    ----------
    problem : OptimizationProblem
        Scalar-design problem whose objective is evaluated at four fixed candidates.
        This controlled solver assumes the fixture objective is x**2.
    options : object
        Extra solver keyword arguments accepted for the workflow interface; ignored.

    Returns
    -------
    OptimizationResult
        Stopped result at x = 0.2 with objective 0.04, four objective evaluations,
        initial point 0.8, and no iteration history.

    Notes
    -----
    The controlled scalar requests are 0.8, 0.6, 0.4, and 0.2. Their squared objective is
    smallest at 0.2.
    """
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

    Regression: Performance-only mappings must optimize without physical feasibility measures.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The sweep evaluates three rows in one batch. The final check of the selected row 0.25 is
    a new request, so the model evaluates four rows.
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
    """Optimize a response method that returns only a performance array.

    Regression: A bare response array must normalize into usable performance rows.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The sampled shifted square has its minimum at 0.25; omitted physical responses normalize
    to zero columns.

    Absent physical feasibility measures have zero columns and keep the performance sample count.
    """

    class ArrayMapping:
        """Supply raw shifted-square performance without a response wrapper.

        No constructor inputs. The response method accepts real design rows and returns
        one performance column. This fixture protects bare-array response support.
        """

        def response(self, samples: FloatArray) -> FloatArray:
            """Return a single shifted-square performance column with no wrapper record.

            Parameters
            ----------
            samples : FloatArray
                Sample-major model design rows, including restored fixed coordinates when
                applicable.

            Returns
            -------
            FloatArray
                Numerical result ``(samples[:, [0]] - 0.25) ** 2``.

            Notes
            -----
            The raw response has its minimum at first coordinate 0.25.
            """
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
    """Single-row scalars remain usable response forms.

    Regression: A single-row scalar response must normalize into one performance column.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A scalar from one requested design is one measured value, so its normalized matrix has
    shape (1, 1).
    """

    class ScalarMapping:
        """Return a scalar response for controlled one-row objective requests."""

        def response(self, samples: FloatArray) -> tuple[float, None]:
            """Provide the square of the sole supplied candidate.

            Parameters
            ----------
            samples : FloatArray
                Sample-major model design rows, including restored fixed coordinates when
                applicable.

            Returns
            -------
            tuple[float, None]
                Numerical result ``(float(samples[0, 0] ** 2), None)``.

            Notes
            -----
            The fixture accepts one scalar design per request. Its scalar x**2 result normalizes to
            a single performance matrix entry.
            """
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
    """Reject signed deficit records where the quantity workflow expects raw measures.

    Regression: Quantity workflows must reject deficit records supplied as raw measures.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A DesignEvaluation contains requirement deficits, while the quantity mapper consumes a
    MappingResult of physical measures.

    A deficit encodes requirement satisfaction; treating it as a raw quantity changes its
    physical meaning.
    """

    class DeficitMapping:
        """Supply a deficit record where the quantity workflow requires raw measures.

        No constructor inputs. The response method returns a DesignEvaluation record
        for the supplied design rows. This fixture protects rejection of the wrong response type.
        """

        def response(self, samples: FloatArray) -> DesignEvaluation:
            """Return a deficit record to exercise the raw-measure consumer's type boundary.

            Parameters
            ----------
            samples : FloatArray
                Sample-major model design rows, including restored fixed coordinates when
                applicable.

            Returns
            -------
            DesignEvaluation
                Numerical result ``DesignEvaluation(samples[:, :1], np.empty((len(samples), 0)))``.

            Notes
            -----
            The first coordinate supplies a performance deficit.
            Physical feasibility deficits have zero columns.
            """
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

    Regression: Reduced optimizer coordinates must restore fixed variables before every model
    request.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The final check of the selected row [5, 1] is a new request after the two-row sweep.
    """

    class Mapping:
        """Record full design batches to check fixed-coordinate reconstruction.

        No constructor inputs. The class retains copied batches in samples. The response method
        returns the second design coordinate without physical feasibility measures.
        """

        def __init__(self) -> None:
            """Create an empty local log of full model design batches.

            No explicit inputs.

            Returns
            -------
            None
                No return value. Initialize the local fixture state described above.

            Notes
            -----
            The log belongs to this fixture instance and does not change process-global state.
            """
            self.samples = []

        def response(self, samples: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Record reconstructed full designs and return their second coordinate.

            Parameters
            ----------
            samples : FloatArray
                Sample-major model design rows, including restored fixed coordinates when
                applicable.

            Returns
            -------
            tuple[FloatArray, FloatArray, None]
                Numerical result ``(samples[:, [1]], np.empty((samples.shape[0], 0)), None)``.

            Notes
            -----
            The workflow fixes the first coordinate.
            Physical feasibility measures and response metadata are absent.
            """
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

    Regression: Multiple mapped objective columns must survive scalarization while raw rejection
    remains infeasible.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Raw model rejection has a smaller placeholder sum and must remain infeasible.

    A finite placeholder cannot qualify a rejected model row merely because its scalarized
    value is smaller.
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
    """Limiting stored responses preserves mapped outputs and actual evaluation counts.

    Regression: Response retention limits must not change selected outputs or actual model-row
    counts.

    Parameters
    ----------
    policy : str
        Response retention choice: none, metrics, or all. Cases: ``'none'``, ``'metrics'``,
        ``'all'``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Retention controls stored evidence, while each real model request contributes to the
    work count.
    """
    observed: list[FloatArray] = []

    def model(samples: FloatArray) -> tuple[FloatArray, None, FloatArray]:
        """Return expensive auxiliary evidence for controlled response rows.

        Parameters
        ----------
        samples : FloatArray
            Sample-major model design rows, including restored fixed coordinates when
            applicable.

        Returns
        -------
        tuple[FloatArray, None, FloatArray]
            Numerical result ``(samples ** 2, None, np.ones((len(samples), 1000)))``.

        Notes
        -----
        One performance measure column x**2 determines the objective. A thousand auxiliary columns
        make retention policy observable without changing that measure.
        """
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
    """A processed empty model batch preserves its two-output layout.

    Regression: Empty response batches must retain declared widths without charging sample work.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A zero-row batch can establish two performance columns but contains no evaluated design
    rows.
    """
    observed: list[int] = []

    def model(samples: FloatArray) -> tuple[FloatArray, None]:
        """Return two declared quantities even when no rows were requested.

        Parameters
        ----------
        samples : FloatArray
            Sample-major model design rows, including restored fixed coordinates when
            applicable.

        Returns
        -------
        tuple[FloatArray, None]
            Numerical result ``(np.column_stack((samples[:, 0] ** 2, samples[:, 0])), None)``.

        Notes
        -----
        The two columns x**2 and x preserve their declared width for zero rows; the captured log
        distinguishes row work from callback count.
        """
        observed.append(len(samples))
        return np.column_stack((samples[:, 0] ** 2, samples[:, 0])), None

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Exercise the empty callback rules before controlled candidate work.

        Parameters
        ----------
        problem : OptimizationProblem
            Scalar-design problem whose objective receives an empty request and then
            four fixed candidates. Constraints are not queried.
        options : object
            Extra solver keyword arguments accepted for the workflow interface; ignored.

        Returns
        -------
        OptimizationResult
            The stopped x = 0.2 fixture from _sequence_solver. The empty request adds no
            objective rows to its four-row work count.

        Notes
        -----
        A zero-row objective request must return a zero-length scalar vector before the four
        controlled nonempty requests.
        """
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
    """Objective and constraint consumers reuse a response even with snapshots off.

    Regression: Disabling response history must not disable exact last-request reuse.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Objective and constraint consumers of an identical request share the same last response
    even without saved snapshots.
    """
    observed: list[FloatArray] = []

    def model(samples: FloatArray) -> FloatArray:
        """Count all model rows actually received.

        Parameters
        ----------
        samples : FloatArray
            Sample-major model design rows, including restored fixed coordinates when
            applicable.

        Returns
        -------
        FloatArray
            Numerical result ``samples ** 2``.

        Notes
        -----
        The captured samples count actual model requests; a reused response cannot add rows to
        this log.
        """
        observed.extend(samples.copy())
        return samples**2

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Consume both mapped callbacks for the same candidate.

        Parameters
        ----------
        problem : OptimizationProblem
            Scalar-design problem with objective and nonlinear constraints queried at
            x = 0.2 before the four fixed objective candidates.
        options : object
            Extra solver keyword arguments accepted for the workflow interface; ignored.

        Returns
        -------
        OptimizationResult
            The stopped x = 0.2 fixture from _sequence_solver. Its four-row count covers
            only that sequence; the mapping log separately counts the earlier probe.

        Notes
        -----
        Identical objective and constraint requests at x = 0.2 should share one response before
        the later controlled sequence.
        """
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
    problem: OptimizationProblem, point: FloatArray, value: float
) -> OptimizationResult:
    """Return a stopped result at a supplied design and objective value.

    Parameters
    ----------
    problem : OptimizationProblem
        Problem reference stored in the result; no objective or constraint callback runs.
    point : FloatArray
        One finite design vector; its width matches the controlled numerical model.
    value : float
        Scalar objective value stored unchanged as both the initial and final value.

    Returns
    -------
    OptimizationResult
        Stopped result with identical initial and final points, zero counts and
        iterations, no history, and unavailable feasibility.

    Notes
    -----
    This fixture reports an explicit stop and supplies no independent feasibility claim or
    optimization history.
    """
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

    Regression: A row subset must not reuse a different batch's observation or metadata.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The model returns the row positions 1 and 2 for the batch (0.25, 0.75). The later
    request for the row 0.75 alone is a new request, so the model returns its position 1
    again. Its record never carries the metadata of the earlier batch.
    """
    requested: dict[str, FloatArray] = {}

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return each row position as its literal measurement.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(np.arange(1, len(points) + 1, dtype=float).reshape(-1, 1),
            np.empty((len(points), 0)))``.

        Notes
        -----
        Measurements depend on row position, starting at one, rather than design value. A subset
        request therefore needs its own observation.
        """
        return np.arange(1, len(points) + 1, dtype=float).reshape(-1, 1), np.empty((len(points), 0))

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request a batch and then one of its rows.

        Parameters
        ----------
        problem : OptimizationProblem
            Scalar-design problem whose objective receives the batch (0.25, 0.75) and
            then the single row 0.75. Constraints are not queried.
        options : object
            Extra solver keyword arguments accepted for the workflow interface; ignored.

        Returns
        -------
        OptimizationResult
            Stopped fixture at x = 0.75 with objective one and zero solver counts.
            The mapping log independently counts the three requested rows.

        Notes
        -----
        The initial two-row request measures positions one and two; the later one-row request
        must measure position one again.
        """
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


@pytest.mark.parametrize(("cache_size", "model_rows"), [(1, 3), (2, 2)])
def test_larger_response_cache_reuses_an_older_identical_request(
    cache_size: int, model_rows: int
) -> None:
    """A store of two requests serves a request that repeats the request before the latest one.

    Regression: Prevent a constraint request that repeats an earlier objective request from
    paying a model row when the caller stores more than the latest response.

    Parameters
    ----------
    cache_size : int
        Value of ``response_cache_size``: 1 (default, latest request only) or 2.
    model_rows : int
        Expected number of model rows of the run.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The solver requests the objective at 0.2 and at 0.4, then the constraints at 0.2, and
    returns 0.2. With size 1, the constraint request misses, because 0.4 is the latest request.
    The final check of 0.2 then reuses that new response: three model rows. With size 2, the
    constraint request and the final check reuse the first response: two model rows. The model
    ``x**2`` is deterministic, so the design and the objective 0.04 are the same in both cases.
    """

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request the objective at two designs, then the constraints at the first design.

        Parameters
        ----------
        problem : OptimizationProblem
            Scalar-design problem with the mapped objective and constraints.
        options : object
            Extra solver keyword arguments accepted for the workflow interface; ignored.

        Returns
        -------
        OptimizationResult
            Stopped result at x = 0.2 with objective 0.04 and zero solver counts.
        """
        del options
        problem.objective(np.array([[0.2]]))
        problem.objective(np.array([[0.4]]))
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
    assert result.number_of_evaluations == model_rows
    assert_allclose(result.design, [0.2], atol=1e-12)
    assert result.objective == pytest.approx(0.04, abs=1e-12)


@pytest.mark.parametrize("option", ["maximum_response_records", "response_cache_size"])
@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_mapped_record_cap_and_cache_size_reject_invalid_values_before_model_work(
    option: str, limit: bool | int | float
) -> None:
    """A malformed retention cap or response-cache size is diagnosed before invoking a model.

    Regression: Invalid retention limits and cache sizes must fail before invoking the model.

    Parameters
    ----------
    option : str
        Keyword under test: ``maximum_response_records`` or ``response_cache_size``.
    limit : bool | int | float
        Invalid count: zero, a negative integer, a boolean, or a fractional value. Cases:
        ``0``, ``-1``, ``True``, ``1.5``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Both counts must be positive integers; booleans and fractional values do not specify
    record counts.
    """

    def unexpected(samples: FloatArray) -> NoReturn:
        """Reject unintended model invocation.

        Parameters
        ----------
        samples : FloatArray
            Sample-major model design rows, including restored fixed coordinates when
            applicable.

        Returns
        -------
        NoReturn
            Does not return. Raises AssertionError if this forbidden callback is invoked.

        Notes
        -----
        Malformed retention options must raise before this callback can observe any design row.
        """
        raise AssertionError(f"unexpected rows {len(samples)}")

    with pytest.raises(ValueError, match=option):
        optimize_quantities_of_interest(
            CallableMapping(unexpected),
            [0.8],
            [0],
            [1],
            lambda p, f: p[:, 0],
            **{option: limit},
        )


def test_raw_rejection_cannot_be_hidden_by_custom_mappers() -> None:
    """An invalid row loses to a valid row even when its placeholder objective is smaller.

    Regression: Custom mappers must not conceal positive-infinity model rejection.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The user constraint mapper deliberately reports a satisfaction margin for usable rows.
    The permanent rejection inequality still excludes the raw invalid design.
    """

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Reject x=0 through a physical response, with finite performance everywhere.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(np.full((len(points), 1), 100.0), np.where(points == 0.0,
            np.inf, -1.0))``.

        Notes
        -----
        All performance values are 100. Positive infinity at x = 0 is physical rejection; other
        rows have satisfying residual -1.
        """
        return np.full((len(points), 1), 100.0), np.where(points == 0.0, np.inf, -1.0)

    def objective(performance: FloatArray, physical: FloatArray) -> FloatArray:
        """Use the performance of usable rows without consuming rejection signals.

        Parameters
        ----------
        performance : FloatArray
            Usable sample-major performance measures; rejected rows do not reach the mapper.
        physical : FloatArray
            Aligned usable physical measures, including inactive negative infinity when
            permitted.

        Returns
        -------
        FloatArray
            Numerical result ``performance[:, 0]``.

        Notes
        -----
        Only usable rows may reach the mapper. The wrapper must handle raw positive-infinity
        rejection before invoking this callback.
        """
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


class _ThreeVariableMapping:
    """Map ``(x0, x1, x2)`` to one performance and two physical measures, and count calls.

    The performance is ``(x0 - 1)**2 + (x2 - 2)**2``. The physical measures are
    ``x0 + x2 - 2`` and ``x0 - 0.5``. ``calls`` counts the response calls.
    """

    def __init__(self) -> None:
        """Start with zero counted calls.

        Returns
        -------
        None
            The constructor sets ``calls`` to zero.
        """
        self.calls = 0

    def response(self, designs: FloatArray) -> MappingResult:
        """Return the measures of full design rows.

        Parameters
        ----------
        designs : FloatArray
            Full design rows, shape (n_samples, 3).

        Returns
        -------
        MappingResult
            Performance, shape (n_samples, 1), and physical measures, shape (n_samples, 2).
        """
        self.calls += 1
        performance = (designs[:, [0]] - 1.0) ** 2 + (designs[:, [2]] - 2.0) ** 2
        physical = np.column_stack((designs[:, 0] + designs[:, 2] - 2.0, designs[:, 0] - 0.5))
        return MappingResult(performance, physical)


def test_combined_constraint_mapper_matches_separate_mappers() -> None:
    """One combined constraint mapper gives the result of the two separate mappers.

    Regression: the combined form maps residuals differently or costs extra model rows.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    With ``x1`` fixed at 0.5, the problem minimizes ``(x0 - 1)**2 + (x2 - 2)**2`` subject to
    ``x0 + x2 - 2 <= 0`` and ``x0 - 0.5 = 0``. The equality gives ``x0 = 0.5``, and the active
    inequality then gives ``x2 = 1.5``, objective ``0.25 + 0.25 = 0.5``. Both forms give the
    solver the same residuals, so SLSQP follows the same path with the same model rows.
    """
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
    assert_allclose(separate.design, [0.5, 0.5, 1.5], atol=1e-5)
    assert separate.objective == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_array_equal(combined.design, separate.design)
    assert combined.objective == separate.objective
    assert combined.optimization.status is separate.optimization.status
    assert combined.number_of_evaluations == separate.number_of_evaluations
    assert combined_mapping.calls == separate_mapping.calls


def test_combined_and_separate_constraint_mappers_cannot_be_mixed() -> None:
    """A combined constraint mapper next to a separate one fails before any model call.

    Regression: a separate mapper is silently ignored, or the error comes after model work.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Both entry points share the check, so the scalar and the Pareto workflow raise the same
    error, and the mapping counts zero calls.
    """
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
    """An empty vectorized constraint result declares its columns before all-invalid sampling.

    Regression: An all-rejected initial batch must still establish constraint widths and report
    rejection.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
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

    Regression: Known constraint widths must avoid empty mapper reductions after raw rejection.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A supplied solver claims success at the rejected endpoint. Final qualification corrects
    it.
    """

    def mapper(performance: FloatArray, physical: FloatArray) -> float:
        """Use a reduction that has no mathematical value for an empty batch.

        Parameters
        ----------
        performance : FloatArray
            Usable sample-major performance measures; rejected rows do not reach the mapper.
        physical : FloatArray
            Aligned usable physical measures, including inactive negative infinity when
            permitted.

        Returns
        -------
        float
            Numerical result ``float(np.max(performance)) - 10.0``.

        Notes
        -----
        The maximum requires at least one usable row. Once its width is known, rejected rows
        must bypass this reduction.
        """
        return float(np.max(performance)) - 10.0

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Establish a usable observation, then return an explicitly rejected endpoint.

        Parameters
        ----------
        problem : OptimizationProblem
            Scalar-design problem whose objective and nonlinear constraints are queried
            at usable x = 1 and rejected x = 0.
        options : object
            Extra solver keyword arguments accepted for the workflow interface; ignored.

        Returns
        -------
        OptimizationResult
            Deliberately successful, feasible result at rejected x = 0, with its mapped
            objective placeholder and zero work counts. The wrapper must reject it.

        Notes
        -----
        The first usable observation establishes mapper widths; the deliberately false
        successful endpoint tests independent raw-rejection qualification.
        """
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
    """A derived nonfinite objective from usable evidence remains a callback error.

    Regression: Nonfinite derived objectives from usable rows must fail as callback errors.

    Parameters
    ----------
    invalid : float
        Nonfinite mapped objective value supplied to exercise callback validation. Cases:
        ``np.inf``, ``-np.inf``, ``np.nan``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Usable measurements require finite mapped objectives; infinity cannot manufacture an
    inactive requirement.
    """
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

    Regression: A permissive Bayesian tolerance must not certify raw model rejection.

    Parameters
    ----------
    noisy : bool
        Disable response reuse and request fresh final evidence when true. Cases: ``False``,
        ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The finite rejection placeholder is one. Raw final evidence has stronger meaning than a
    solver tolerance, and final qualification must retain that meaning. In both modes the
    qualified copy reports REJECTED_DESIGN with the objective positive infinity, in one
    construction. The observation identity stays exact: the index, the selected point, and
    the raw ``evaluated_objectives`` row with its placeholder one. ``solver_status`` keeps
    the threshold stop that the solver reached under its tolerance. Deterministic mode
    qualifies the observation by index without a model row; noisy mode observes the design
    once more.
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
    """The score workflow returns the best physically feasible sampled design.

    Regression: Performance scoring must keep physical deficits as separate feasibility evidence.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The scalar score prefers larger x, but physical feasibility x <= 0.75 makes the sampled
    row 0.5 best.
    """

    class Evaluator:
        """Provide competing score and physical-deficit columns for one variable.

        No constructor inputs. The evaluate method returns score -x - 1 and physical
        deficit x - 0.75. This fixture protects physical-deficit constraint enforcement.
        """

        def evaluate(self, samples: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Return performance deficit -x - 1 and physical deficit x - 0.75.

            Parameters
            ----------
            samples : FloatArray
                Sample-major model design rows, including restored fixed coordinates when
                applicable.

            Returns
            -------
            tuple[FloatArray, FloatArray, None]
                Numerical result ``(performance, physical, None)``.

            Notes
            -----
            Smaller performance scores favor larger x, while the physical requirement limits x to at
            most 0.75.
            """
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

    def __init__(self, table: FloatArray) -> None:
        """Keep the supplied literal performance-deficit table for indexed evaluation.

        Parameters
        ----------
        table : FloatArray
            Literal performance-deficit matrix indexed by the rounded first design coordinate.

        Returns
        -------
        None
            No return value. Initialize the local fixture state described above.

        Notes
        -----
        The caller does not mutate the table during the controlled score test.
        """
        self.table = table

    def evaluate(self, points: FloatArray) -> tuple[FloatArray, FloatArray, None]:
        """Select deficit rows by the rounded first coordinate.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        tuple[FloatArray, FloatArray, None]
            Numerical result ``(self.table[rows], np.full((len(points), 1), -1.0), None)``.

        Notes
        -----
        Controlled scalar designs index rows zero through two after rounding; physical residual
        -1 satisfies every supplied row.
        """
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
    """Violated rows score the weighted norm of violations. Satisfied rows score the negative
    weighted geometric mean of margins.

    Regression: Weighted performance scoring must preserve violation norms and ignore inactive
    infinite margins.

    Parameters
    ----------
    weight : FloatArray
        Positive performance weights, including singleton axes that normalization can
        flatten.
    deficits : list[list[float]]
        Literal signed requirement-deficit rows; negative infinity marks inactive
        requirements.
    expected : list[float]
        Independent expected result supplied by the parametrized case.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A negative-infinite deficit is an inactive requirement. The weight array can be
    flattened.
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
    """A score needs at least one performance deficit column.

    Regression: Default scoring must reject a response with no performance requirements.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A zero-column group supplies no norm or geometric mean over requirement deficits.
    """

    class EmptyEvaluator:
        """Return no performance deficits and one satisfied physical deficit."""

        def evaluate(self, points: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Return an empty performance group for every row.

            Parameters
            ----------
            points : FloatArray
                Sample-major numerical design rows with the width required by the controlled model.

            Returns
            -------
            tuple[FloatArray, FloatArray, None]
                Numerical result ``(np.empty((len(points), 0)), np.full((len(points), 1), -1.0),
                None)``.

            Notes
            -----
            The absent performance group keeps zero columns and the physical group has satisfying
            residual -1; no score can aggregate missing requirements.
            """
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
    """A custom score_bad callback replaces the default aggregation.

    Regression: Custom bad-score options must replace the default violation aggregation.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The injected callback multiplies summed positive deficits by 100, giving score ten at x
    = 0.5.
    """

    class Evaluator:
        """Provide positive performance deficits that require the bad-score callback.

        No constructor inputs. The evaluate method returns (x - 0.5)**2 + 0.1 and
        physical deficit x - 0.75. This fixture protects score-option forwarding.
        """

        def evaluate(self, samples: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Return positive shifted-square performance deficits and the physical limit x <= 0.75.

            Parameters
            ----------
            samples : FloatArray
                Sample-major model design rows, including restored fixed coordinates when
                applicable.

            Returns
            -------
            tuple[FloatArray, FloatArray, None]
                Numerical result ``(performance, physical, None)``.

            Notes
            -----
            The performance deficit (x - 0.5)**2 + 0.1 stays positive and therefore selects the bad-
            score callback.
            """
            performance = (samples[:, [0]] - 0.5) ** 2 + 0.1
            physical = samples[:, [0]] - 0.75
            return performance, physical, None

    calls: list[FloatArray] = []

    def score_bad(violated: FloatArray, _weights: FloatArray) -> FloatArray:
        """Record violated rows and score each row as one hundred times its sum.

        Parameters
        ----------
        violated : FloatArray
            Rows of positive performance deficits passed to the injected bad-score policy.
        _weights : FloatArray
            Required score weights; this controlled sum policy does not use them.

        Returns
        -------
        FloatArray
            Numerical result ``np.sum(violated, axis=1) * 100.0``.

        Notes
        -----
        The deliberate scale distinguishes the injected aggregation from the default violation
        norm.
        """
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

    Regression: An all-rejected first score batch must not invoke an empty score reduction.

    Parameters
    ----------
    performance_failure : bool
        Place positive-infinity rejection in performance when true, otherwise in physical
        evidence. Cases: ``True``, ``False``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Its width is one by contract, so an all-rejected first batch needs no empty reduction.
    The rejected selected design has no score, so the reported objective is positive
    infinity.
    """

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Supply rejection through either performance or physical feasibility measures.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(failed, usable) if performance_failure else (usable, failed)``.

        Notes
        -----
        A captured boolean selects whether performance or physical feasibility measures contain
        positive infinity. Either occurrence rejects the complete model row.
        """
        failed = np.full((len(points), 1), np.inf)
        usable = np.zeros((len(points), 1))
        return (failed, usable) if performance_failure else (usable, failed)

    class Evaluator:
        """Expose the controlled raw responses as signed requirement deficits."""

        def evaluate(self, points: FloatArray) -> SimpleNamespace:
            """Return both deficit groups with their original sample alignment.

            Parameters
            ----------
            points : FloatArray
                Sample-major numerical design rows with the width required by the controlled model.

            Returns
            -------
            SimpleNamespace
                Record with aligned performance_deficit and physical_feasibility_deficit matrices
                and metadata set to None.

            Notes
            -----
            The raw performance and physical feasibility measures keep their submitted row count;
            positive infinity is retained as rejection rather than scored.
            """
            performance, physical = model(points)
            return SimpleNamespace(
                performance_deficit=performance,
                physical_feasibility_deficit=physical,
                metadata=None,
            )

    def forbidden_score(
        values: FloatArray, *args: FloatArray | float, **kwargs: FloatArray | float
    ) -> NoReturn:
        """Fail if the adapter tries to derive a score from rejected evidence.

        Parameters
        ----------
        values : FloatArray
            Numerical values consumed by the callback or supplied by the parametrized case.
        args : FloatArray | float
            Additional callback arguments accepted to exercise the injected interface.
        kwargs : FloatArray | float
            Policy keyword values or additional callback arguments supplied by this case.

        Returns
        -------
        NoReturn
            Does not return. Raises AssertionError if this forbidden callback is invoked.

        Notes
        -----
        Rejected raw rows have no meaningful scalar score. This callback always raises if the
        wrapper tries to score them.
        """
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
    """Measures 5 and 6 are raw quantities; scoring them as deficits would invert their
    meaning.

    Regression: Performance workflows must reject raw mapping measures presented as signed deficits.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    MappingResult identifies raw physical measures. A score requires signed deficits whose
    zero boundary means requirement satisfaction.
    """

    class MeasureEvaluator:
        """Return raw measures where the score workflow requires signed deficits.

        No constructor inputs. The evaluate method returns a MappingResult record
        for up to two design rows. This fixture protects response-type rejection.
        """

        def evaluate(self, samples: FloatArray) -> MappingResult:
            """Return raw measure rows five and six where signed deficits are required.

            Parameters
            ----------
            samples : FloatArray
                Sample-major model design rows, including restored fixed coordinates when
                applicable.

            Returns
            -------
            MappingResult
                Numerical result ``MappingResult(np.array([[5.0], [6.0]])[:len(samples)])``.

            Notes
            -----
            This intentionally wrong record type protects the semantic distinction between measures
            and deficits.
            """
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

    Regression: Inactive physical evidence must remain negative infinity while solver residuals stay
    finite.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The retained physical evidence stays negative infinity and cannot reject the design.
    """

    class Evaluator:
        """Supply a satisfying performance deficit and an inactive physical requirement."""

        def evaluate(self, points: FloatArray) -> SimpleNamespace:
            """Return sample-aligned signed requirement deficits.

            Parameters
            ----------
            points : FloatArray
                Sample-major numerical design rows with the width required by the controlled model.

            Returns
            -------
            SimpleNamespace
                Record with aligned performance_deficit and physical_feasibility_deficit matrices
                and metadata set to None.

            Notes
            -----
            Performance -2 is satisfied and physical negative infinity is inactive. The raw inactive
            signal must remain in retained evidence.
            """
            return SimpleNamespace(
                performance_deficit=np.full((len(points), 1), -2.0),
                physical_feasibility_deficit=np.full((len(points), 1), -np.inf),
                metadata=None,
            )

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Expose the actual solver constraint values at a manually chosen point.

        Parameters
        ----------
        problem : OptimizationProblem
            Scalar-design problem whose objective and nonlinear constraints are queried
            at x = 0.5.
        options : object
            Extra solver keyword arguments accepted for the workflow interface; ignored.

        Returns
        -------
        OptimizationResult
            Successful, feasible result at x = 0.5 with the measured objective, zero
            iterations and solver counts, and no saved history.

        Notes
        -----
        The physical weight two changes the finite inactive placeholder to -2; the permanent
        rejection residual remains -1.
        """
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

    Regression: Inactive requirements must remain neutral without suppressing active physical
    limits.

    Parameters
    ----------
    inactive_only : bool
        Omit the active physical limit when true; otherwise keep x <= 0.5 beside the
        inactive column. Cases: ``False``, ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    With the active limit, the optimum x = 0.5 lies on the limit. Final qualification uses
    the requirement label deficit <= 0, so a roundoff step beyond the limit reports
    infeasible.
    """

    class Evaluator:
        """Provide inactive physical requirements and an optional finite constraint.

        No constructor inputs. The class reads inactive_only from the enclosing test. The
        evaluate method returns score -x, an inactive negative-infinity column, and
        optionally x - 0.5.
        """

        def evaluate(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
            """Return score deficit -x and inactive physical evidence with an optional active limit.

            Parameters
            ----------
            points : FloatArray
                Sample-major numerical design rows with the width required by the controlled model.

            Returns
            -------
            tuple[FloatArray, FloatArray]
                Numerical result ``(-points[:, :1], physical)``.

            Notes
            -----
            Negative infinity marks an inactive requirement; the optional finite column imposes x <=
            0.5.
            """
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

    Regression: A small positive physical deficit must fail final requirement qualification.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Requirement satisfaction is deficit <= 0, so the selected design is reported infeasible
    with the qualification status FINAL_FEASIBILITY_FAILED.
    """

    class Evaluator:
        """Provide a physical deficit below solver tolerance but above the physical limit.

        No constructor inputs. The evaluate method returns performance -1 and physical
        deficit 5e-7 per design row. This fixture protects the final physical qualification rule.
        """

        def evaluate(self, points: FloatArray) -> tuple[FloatArray, FloatArray, None]:
            """Return satisfied performance and a physical deficit of 5e-7 for every design.

            Parameters
            ----------
            points : FloatArray
                Sample-major numerical design rows with the width required by the controlled model.

            Returns
            -------
            tuple[FloatArray, FloatArray, None]
                Numerical result ``(np.full((len(points), 1), -1.0), np.full((len(points), 1),
                5e-07), None)``.

            Notes
            -----
            The physical deficit passes a loose solver tolerance but fails the requirement label
            deficit <= 0.
            """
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
    """A mapper -inf from the finite measure 0 is invalid arithmetic, not an inactive limit.

    Regression: Finite raw evidence must not legitimize an invented negative-infinite mapped
    residual.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    An inactive requirement must originate in the raw evidence. Finite measures cannot
    justify a mapper-generated inactive signal.
    """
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

    Regression: Noisy final qualification must use one fresh observation for its objective and
    constraints.

    Parameters
    ----------
    limit : float
        Upper bound on the measured performance in ``performance - limit <= 0``.
        Cases: ``10.0`` permits final feasibility; ``0.0`` rejects it.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Noisy mode reuses no response: the two identical solver requests observe 1 and 2. The
    returned objective and the final check both come from the last call. The inequality
    ``performance - limit`` passes for the limit 10 and fails for the limit 0.
    """
    calls = [0]

    def model(points: FloatArray) -> FloatArray:
        """Return the call number as the measure of every requested row.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.full((len(points), 1), float(calls[0]))``.

        Notes
        -----
        Every call increments a local counter, so repeated coordinates intentionally produce
        different measured values.
        """
        calls[0] += 1
        return np.full((len(points), 1), float(calls[0]))

    observed: list[float] = []

    def solver(problem: OptimizationProblem, **options: object) -> OptimizationResult:
        """Request the same design twice and claim a converged feasible endpoint.

        Parameters
        ----------
        problem : OptimizationProblem
            Scalar-design problem whose objective receives two identical x = 0.5 rows
            in separate requests. Constraints are not queried by this solver.
        options : object
            Extra solver keyword arguments accepted for the workflow interface; ignored.

        Returns
        -------
        OptimizationResult
            Successful, feasible fixture at x = 0.5 with the second measured objective,
            the first measured initial objective, one iteration, and zero solver counts.

        Notes
        -----
        The two identical design requests must receive distinct noisy observations; the wrapper
        then independently qualifies the returned endpoint.
        """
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


@pytest.mark.parametrize(("tolerance", "passes"), [(None, True), (1e-6, False)])
def test_noisy_final_check_defaults_to_the_solver_tolerance(
    tolerance: float | None, passes: bool
) -> None:
    """The final noisy check uses the solver's tolerance unless the caller gives another one.

    Regression: The noisy final observation must not reject, with a stricter default tolerance,
    a residual that the solver's own tolerance accepts.

    Parameters
    ----------
    tolerance : float | None
        Workflow ``constraint_tolerance``. Cases: ``None`` uses the Bayesian tolerance 1e-3;
        ``1e-6`` replaces it for the final observation.
    passes : bool
        Expected final verdict for the residual 5e-4.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The mapping returns one for every design, so the mapped residual ``1 - 0.9995`` is 5e-4 at
    every observation. It lies between 1e-6 and the Bayesian ``constraint_tolerance`` 1e-3.
    The Bayesian verdict accepts it. The default final check then agrees, while the explicit
    tolerance 1e-6 fails the fresh observation with FINAL_FEASIBILITY_FAILED.
    """
    result = optimize_quantities_of_interest(
        CallableMapping(lambda points: np.ones((len(points), 1))),
        [0.5],
        [0.0],
        [1.0],
        lambda performance, physical: performance[:, 0],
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
    """A budget that denies the initial population adds no qualification model row.

    Regression: A denied initial optimization batch must not spend an extra qualification model row.

    Parameters
    ----------
    noisy : bool
        Disable response reuse and request fresh final evidence when true. Cases: ``False``,
        ``True``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The genetic algorithm evaluates no design under the zero budget. The workflow then
    observes no design for qualification, in either mode: the objective stays NaN,
    ``feasible`` stays None, and the model receives no row.
    """
    rows: list[int] = []

    def model(points: FloatArray) -> FloatArray:
        """Record the requested row count and return a quadratic measure.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``points[:, [0]] ** 2``.

        Notes
        -----
        A zero evaluation budget must deny every request before this local log receives any row.
        """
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

    Regression: An empty start must not inject a candidate or invent a fixed coordinate.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The sweep runs as one batch of three rows, so the first retained response holds exactly
    these three designs and no start row. The default batch size, ceil(sqrt(3)) = 2 rows,
    would split the sweep over two responses.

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
    """The fixed coordinate 7 is restored in every archive design of x**2 and (1 - x)**2.

    Regression: Mapped Pareto archives must reconstruct fixed design coordinates.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Archive optimization coordinates omit fixed variables; reconstruction inserts their
    supplied value seven in every returned design.
    """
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

    Regression: Noisy Pareto qualification must report fresh archive values and withdraw failed
    feasibility.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A first run counts the mapping calls of the seeded search, N. A second run repeats the
    same requests and changes only call N, the fresh archive observation. This call adds 10
    to the first objective column and violates the inequality ``physical <= 0`` in the first
    archive row. The search path is therefore identical. The returned objective rows are the
    fresh rows, and ``final_feasible`` marks only the first row as failed. The failed row
    withdraws success and feasibility with FINAL_FEASIBILITY_FAILED. The ``solver_status``
    keeps the loop termination.
    """
    calls = [0]
    final_call = [0]

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return x**2 and (1 - x)**2, changed only on the selected call number.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Numerical result ``(np.column_stack((first, second)), violation)``.

        Notes
        -----
        A local call counter changes only the selected final call, preserving all earlier search
        requests while invalidating one archive row.
        """
        calls[0] += 1
        first = points[:, 0] ** 2
        second = (1.0 - points[:, 0]) ** 2
        violation = np.zeros((len(points), 1))
        if calls[0] == final_call[0]:
            first = first + 10.0
            violation[0, 0] = 1.0
        return np.column_stack((first, second)), violation

    def run() -> MappedParetoResult:
        """Run the seeded noisy Pareto workflow from a reset call counter.

        No explicit inputs.

        Returns
        -------
        MappedParetoResult
            Reconstructed Pareto designs and their fresh mapped qualification evidence.

        Notes
        -----
        Resetting the local counter reproduces the seeded search; the captured final_call
        decides whether its final observation changes.
        """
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


def test_noisy_final_response_rechecks_a_pareto_hypervolume_target() -> None:
    """A fresh archive observation below the hypervolume target withdraws the target success.

    Regression: Prevent a noisy Pareto run from reporting a target success that the returned
    fresh objective rows do not reach.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A first run counts the mapping calls, N, of a seeded search whose initial archive reaches
    the small target 0.5 with the reference point (2, 2). A second run repeats the same requests
    and changes only call N, the fresh archive observation, which adds 10 to the first objective
    column. Every fresh row then lies beyond the reference point, so the fresh hypervolume is 0.
    The rows stay feasible, so the status is FINAL_OBJECTIVE_THRESHOLD_FAILED with success False,
    and ``solver_status`` keeps OBJECTIVE_THRESHOLD.
    """
    calls = [0]
    final_call = [0]

    def model(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return x**2 and (1 - x)**2, offset only on the selected call number.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, 1).

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Performance rows, shape (n_samples, 2), and zero physical rows, shape (n_samples, 1).
        """
        calls[0] += 1
        first = points[:, 0] ** 2
        if calls[0] == final_call[0]:
            first = first + 10.0
        return np.column_stack((first, (1.0 - points[:, 0]) ** 2)), np.zeros((len(points), 1))

    def run() -> MappedParetoResult:
        """Run the seeded noisy Pareto workflow from a reset call counter.

        No explicit inputs.

        Returns
        -------
        MappedParetoResult
            Archive designs, fresh objective rows, and the rechecked search result.
        """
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
    final_call[0] = calls[0]
    result = run()
    assert np.all(result.final_feasible)
    assert not result.optimization.success
    assert result.optimization.status is OptimizationStatus.FINAL_OBJECTIVE_THRESHOLD_FAILED
    assert result.optimization.solver_status is OptimizationStatus.OBJECTIVE_THRESHOLD
    assert result.optimization.final_hypervolume == 0.0


def test_failed_noisy_threshold_recheck_reports_final_objective_threshold_failed() -> None:
    """A fresh final objective above the sampling threshold withdraws the threshold success.

    Regression: A fresh objective above threshold must withdraw noisy threshold success.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each model call returns its call index. Sampling observes the objective 0, below the
    threshold 0.5, and its constraint request observes call 1. The fresh final observation
    has the objective 2, above the threshold. The status then names the failed recheck.
    The design stays feasible, and
    ``solver_status`` keeps the threshold stop of the sampling run.
    """
    calls = [0]

    def model(points: FloatArray) -> FloatArray:
        """Return the number of earlier calls as the measure of every requested row.

        Parameters
        ----------
        points : FloatArray
            Sample-major numerical design rows with the width required by the controlled model.

        Returns
        -------
        FloatArray
            Numerical result ``np.full((len(points), 1), value)``.

        Notes
        -----
        The local counter starts at zero. Repeated requests produce zero, one, and two, making
        the final threshold failure deterministic.
        """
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

    Regression: Deterministic qualification must retain the exact response that certified the
    returned design.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The sweep (0, 0.25, 1) runs as one batch. The returned design 0.25 is a row subset of
    that batch, so final qualification observes it once more. That one-row record, the
    fourth model row, is ``final_evaluation``; the metrics retention keeps it as the last
    record.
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


class _CountingBowlEvaluator:
    """Return one bowl performance deficit and constant physical deficits, and count model rows.

    The performance deficit is ``(x - 0.3)**2 + (y + 0.2)**2 - 0.5``, so the score is smooth near
    the interior minimum (0.3, -0.2). Each physical deficit is ``x - 5``, satisfied in the test
    bounds. Rows with ``x > reject_above`` are rejected with a raw ``+inf`` performance deficit.
    """

    def __init__(self, physical_width: int, reject_above: float = np.inf) -> None:
        """Store the physical width and the rejection threshold, and reset the row counter.

        Parameters
        ----------
        physical_width : int
            Number of physical feasibility deficit columns, zero or more.
        reject_above : float, default=inf
            First-coordinate value above which a row is rejected.

        Returns
        -------
        None
            The constructor initializes the fixture state.
        """
        self.physical_width = physical_width
        self.reject_above = reject_above
        self.rows = 0

    def evaluate(self, samples: FloatArray) -> tuple[FloatArray, FloatArray, None]:
        """Return the bowl deficit, the physical deficits, and no metadata.

        Parameters
        ----------
        samples : FloatArray
            Design rows, shape (n_samples, 2).

        Returns
        -------
        tuple[FloatArray, FloatArray, None]
            Performance deficits, shape (n_samples, 1), and physical deficits, shape
            (n_samples, physical_width).
        """
        self.rows += len(samples)
        performance = np.sum((samples - [0.3, -0.2]) ** 2, axis=1, keepdims=True) - 0.5
        performance[samples[:, 0] > self.reject_above] = np.inf
        physical = np.repeat(samples[:, :1] - 5.0, self.physical_width, axis=1)
        return performance, physical, None


@pytest.mark.parametrize("solver", ["scipy-minimize", "SciPy_Minimize"])
def test_default_solver_omits_the_constant_rejection_inequality(solver: str) -> None:
    """The default solver gets no constraint when the rejection column is constant near the start.

    Regression: Prevent finite differences of a constant rejection column from costing model rows,
    also for another accepted spelling of the solver name, and the omission from skipping the
    final qualification.

    Parameters
    ----------
    solver : str
        Spelling of the default solver name. Cases: ``"scipy-minimize"`` and
        ``"SciPy_Minimize"``, which :func:`solve` selects as the same solver.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Without physical requirements, the rejection column is -1 at every accepted design, so it
    carries no information near the accepted interior start (0.9, 0.9). The solver then calls
    no constraint callback. The workflow observes the start once and the solver's first request
    reuses it, so the model rows do not exceed the objective rows of the solver.
    """
    evaluator = _CountingBowlEvaluator(physical_width=0)
    result = optimize_performance_score(
        evaluator, [0.9, 0.9], [-2.0, -2.0], [2.0, 2.0], solver=solver
    )
    assert result.optimization.counts.constraints == 0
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
    """The rejection inequality stays in every case outside the omission rule.

    Regression: Prevent the omission from removing a constraint that informs the solver or that
    other solvers rely on.

    Parameters
    ----------
    physical_width : int
        Physical deficit columns of the fixture; one column is a physical requirement.
    start : list[float]
        Start design; ``[2.0, 0.9]`` lies on the upper bound of the first coordinate.
    solver : str
        Solver name; pattern search does not estimate a constraint Jacobian.
    noisy : bool
        Noisy mode, in which the start response cannot be reused.
    reject_above : float
        Rejection threshold of the first coordinate; 0.8 rejects the start.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Each case breaks one condition of the omission rule: a physical requirement, a start on a
    bound, another solver, noisy mode, or a rejected start. The solver then keeps a constraint
    source, so it evaluates constraint rows.
    """
    evaluator = _CountingBowlEvaluator(physical_width, reject_above)
    result = optimize_performance_score(
        evaluator,
        start,
        [-2.0, -2.0],
        [2.0, 2.0],
        solver=solver,
        noisy_repeat_evaluations=noisy,
    )
    assert result.optimization.counts.constraints > 0
