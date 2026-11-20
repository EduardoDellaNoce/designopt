# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the per-start evidence that the Bayesian acquisition optimizer records.

Each acquisition iteration optimizes the acquisition from every trial start. The record of the
iteration keeps one ``AcquisitionOptimizerOutput`` per start: the returned design and the
evidence that the optimizer reported (convergence, termination text, iterations, and calls).
Evidence that an optimizer does not report stays unavailable (None).
"""

from collections.abc import Callable

import numpy as np
import pytest
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray
from designoptpy.point import AcquisitionOptimizerOutput
from designoptpy.point.methods.bayesian_optimization import (
    BayesianOptions,
    bayesian_optimization,
)
from designoptpy.point.problem import Bounds, OptimizationProblem
from designoptpy.point.results import BayesianOptimizationResult, OptimizationStatus

type _OptimizerStub = Callable[
    [Callable[[FloatArray], float], FloatArray, Bounds, tuple[dict[str, object], ...]], object
]


def _quadratic(points: FloatArray) -> FloatArray:
    """Return the objective ``(x - 1)**2`` of each design row.

    Parameters
    ----------
    points : FloatArray
        Design rows, shape (n_samples, 1).

    Returns
    -------
    FloatArray
        Objective values, shape (n_samples,), minimum 0 at ``x = 1``.
    """
    return (points[:, 0] - 1.0) ** 2


def _fixed_sampler(bounds: Bounds, count: int, rng: Generator, phase: str) -> FloatArray:
    """Return ``count`` copies of the design 0.4 in both sampling phases.

    Parameters
    ----------
    bounds : Bounds
        Design bounds of the run; the design 0.4 lies inside ``[-2, 2]``.
    count : int
        Number of requested rows.
    rng : Generator
        Random generator of the run; not used.
    phase : str
        ``"initial"`` or ``"trial"``; both phases return the same rows.

    Returns
    -------
    FloatArray
        Design rows, shape (count, 1), all equal to 0.4.
    """
    return np.full((count, 1), 0.4)


def _run_with_stub(optimizer: _OptimizerStub) -> BayesianOptimizationResult:
    """Run one acquisition iteration whose every candidate is the known design 0.4.

    Parameters
    ----------
    optimizer : _OptimizerStub
        Custom acquisition optimizer of the run.

    Returns
    -------
    BayesianOptimizationResult
        Result of the run on ``(x - 1)**2`` over ``[-2, 2]`` with the initial design 0.0, three
        initial evaluations, one iteration, and three trial starts.
    """
    problem = OptimizationProblem.from_bounds(
        objective=_quadratic, initial_design=[0.0], lower=[-2.0], upper=[2.0]
    )
    return bayesian_optimization(
        problem,
        options=BayesianOptions(initial_evaluations=3, max_iterations=1, trial_batch_size=3),
        sampling_function=_fixed_sampler,
        acquisition_optimizer=optimizer,
    )


@pytest.mark.parametrize("retain_trial_points", [True, False])
def test_bayesian_records_one_optimizer_output_per_trial_start(retain_trial_points: bool) -> None:
    """The built-in SLSQP search records its evidence for every trial start, in start order.

    Parameters
    ----------
    retain_trial_points : bool
        Whether the records keep the trial evidence. Cases: ``True``, ``False``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    SLSQP (sequential least squares programming) reports a convergence flag, a termination
    message, an iteration count, and a call count at a finite final value. The solver clips each
    returned design to the bounds to form the candidate, so the clipped output design equals the
    candidate row of the same start. Without retained trial points, the records keep no output,
    as they keep no trial or candidate rows.

    Regression: the per-start optimizer evidence of the default search is dropped or misaligned
    with the starts.
    """
    problem = OptimizationProblem.from_bounds(
        objective=_quadratic, initial_design=[0.0], lower=[-2.0], upper=[2.0]
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(
            initial_evaluations=3,
            max_iterations=2,
            trial_batch_size=3,
            rng=7,
            retain_trial_points=retain_trial_points,
        ),
    )
    assert len(result.history) == 2
    for record in result.history:
        if not retain_trial_points:
            assert record.acquisition_optimizer_outputs == ()
            continue
        assert len(record.acquisition_optimizer_outputs) == 3
        for output, candidate in zip(
            record.acquisition_optimizer_outputs, record.candidate_points, strict=True
        ):
            assert isinstance(output.converged, bool)
            assert isinstance(output.termination, str) and output.termination
            assert output.iterations is not None and output.iterations >= 0
            assert output.acquisition_evaluations is not None
            assert output.acquisition_evaluations >= 1
            assert output.negative_acquisition is not None
            assert np.isfinite(output.negative_acquisition)
            np.testing.assert_array_equal(np.clip(output.design, -2.0, 2.0), candidate)


def test_fixed_bounds_search_keeps_the_unreported_iteration_count_unavailable() -> None:
    """A run whose bounds fix every variable completes and keeps the missing count as None.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    With equal lower and upper bounds, SciPy's SLSQP (sequential least squares programming)
    runs no iteration and its result holds no iteration count. The only design is already
    observed, so the run stops with NO_FEASIBLE_STEP after one record with one output. The
    output keeps the fixed design and stores the absent count as None, not as zero work.

    Regression: recording the built-in optimizer evidence raises ``AttributeError`` for a valid
    run with fixed bounds, or a missing count is reported as a number.
    """
    problem = OptimizationProblem.from_bounds(
        objective=_quadratic, initial_design=[1.0], lower=[1.0], upper=[1.0]
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(initial_evaluations=1, max_iterations=1, trial_batch_size=1),
    )
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert result.n_iterations == 1
    assert len(result.history) == 1
    (output,) = result.history[0].acquisition_optimizer_outputs
    np.testing.assert_array_equal(output.design, [1.0])
    assert output.iterations is None


def _record_stub(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    bounds: Bounds,
    constraints: tuple[dict[str, object], ...],
) -> AcquisitionOptimizerOutput:
    """Return the start with fixed reported evidence.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Negative acquisition; not called.
    start : FloatArray
        Copy of the trial start, shape (1,).
    bounds : Bounds
        Design bounds; not used.
    constraints : tuple[dict[str, object], ...]
        SciPy constraint dictionaries; empty for this problem.

    Returns
    -------
    AcquisitionOptimizerOutput
        The start with value -0.5, no convergence, the text ``"stub limit"``, 7 iterations, and
        11 calls.
    """
    return AcquisitionOptimizerOutput(
        design=start,
        negative_acquisition=-0.5,
        converged=False,
        termination="stub limit",
        iterations=7,
        acquisition_evaluations=11,
    )


def _start_stub(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    bounds: Bounds,
    constraints: tuple[dict[str, object], ...],
) -> FloatArray:
    """Return the start vector itself, without evidence.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Negative acquisition; not called.
    start : FloatArray
        Copy of the trial start, shape (1,).
    bounds : Bounds
        Design bounds; not used.
    constraints : tuple[dict[str, object], ...]
        SciPy constraint dictionaries; empty for this problem.

    Returns
    -------
    FloatArray
        The start, shape (1,).
    """
    return start


def _list_stub(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    bounds: Bounds,
    constraints: tuple[dict[str, object], ...],
) -> list[float]:
    """Return the design 0.4 as a list of numbers.

    Parameters
    ----------
    objective : Callable[[FloatArray], float]
        Negative acquisition; not called.
    start : FloatArray
        Copy of the trial start; not used.
    bounds : Bounds
        Design bounds; not used.
    constraints : tuple[dict[str, object], ...]
        SciPy constraint dictionaries; empty for this problem.

    Returns
    -------
    list[float]
        The array-like design ``[0.4]``.
    """
    return [0.4]


@pytest.mark.parametrize(
    ("optimizer", "expected_evidence"),
    [
        (_record_stub, (-0.5, False, "stub limit", 7, 11)),
        (_start_stub, (None, None, None, None, None)),
        (_list_stub, (None, None, None, None, None)),
    ],
    ids=["record", "start-vector", "list"],
)
def test_custom_optimizer_evidence_is_kept_and_missing_evidence_stays_unavailable(
    optimizer: _OptimizerStub,
    expected_evidence: tuple[float | None, bool | None, str | None, int | None, int | None],
) -> None:
    """A custom optimizer's evidence is kept as returned; a design-only return has no evidence.

    Parameters
    ----------
    optimizer : _OptimizerStub
        Stub optimizer. Cases: a record with evidence, the start vector, the list ``[0.4]``.
    expected_evidence : tuple
        Expected ``negative_acquisition``, ``converged``, ``termination``, ``iterations``, and
        ``acquisition_evaluations`` of every output.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The sampler returns 0.4 in both phases, so the initial observations are 0.0 and 0.4 (exact
    repeats are removed). Every start and every candidate is the known design 0.4, so the run
    stops with NO_FEASIBLE_STEP after one record with three outputs. A design-only optimizer
    reports no evidence. The record keeps it as None, not as nonconvergence or zero work.

    Regression: custom evidence is lost, absent evidence is reported as nonconvergence or zero
    work, or an array-like design that was valid before is rejected.
    """
    result = _run_with_stub(optimizer)
    assert result.status is OptimizationStatus.NO_FEASIBLE_STEP
    assert len(result.history) == 1
    outputs = result.history[0].acquisition_optimizer_outputs
    assert len(outputs) == 3
    for output in outputs:
        np.testing.assert_array_equal(output.design, [0.4])
        evidence = (
            output.negative_acquisition,
            output.converged,
            output.termination,
            output.iterations,
            output.acquisition_evaluations,
        )
        assert evidence == expected_evidence


@pytest.mark.parametrize(
    ("returned", "error", "message"),
    [
        (np.array([0.4, 0.4]), ValueError, "acquisition_optimizer must return one finite design"),
        ({"design": [0.4]}, TypeError, "design vector or an AcquisitionOptimizerOutput"),
    ],
    ids=["length-two-vector", "dict"],
)
def test_custom_optimizer_rejects_a_wrong_design_or_an_unconvertible_value(
    returned: object, error: type[Exception], message: str
) -> None:
    """A design of the wrong length or a value without a real-array form stops the run.

    Parameters
    ----------
    returned : object
        Value that the stub optimizer returns. Cases: a length-two vector, a ``dict``.
    error : type[Exception]
        Expected exception type. Cases: ``ValueError``, ``TypeError``.
    message : str
        Expected part of the error message.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The problem has one variable, so a two-entry vector has the wrong shape and keeps the
    existing shape error. A ``dict`` cannot be converted to a real array, so it raises the type
    error that names both valid return forms.

    Regression: an invalid optimizer return enters a record, or the existing shape error changes.
    """
    with pytest.raises(error, match=message):
        _run_with_stub(lambda objective, start, bounds, constraints: returned)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"design": [np.nan]}, ValueError),
        ({"design": [[0.0]]}, ValueError),
        ({"design": [0.0], "negative_acquisition": np.inf}, ValueError),
        ({"design": [0.0], "converged": 1}, TypeError),
        ({"design": [0.0], "termination": 3}, TypeError),
        ({"design": [0.0], "iterations": -1}, ValueError),
        ({"design": [0.0], "acquisition_evaluations": True}, TypeError),
    ],
    ids=[
        "nonfinite-design",
        "matrix-design",
        "infinite-value",
        "integer-convergence",
        "integer-termination",
        "negative-iterations",
        "boolean-count",
    ],
)
def test_acquisition_optimizer_output_rejects_invalid_evidence(
    fields: dict[str, object], error: type[Exception]
) -> None:
    """The output record rejects a design or evidence of the wrong kind or value.

    Parameters
    ----------
    fields : dict[str, object]
        Keyword arguments of the record. Cases: a NaN design, a matrix design, an infinite
        value, the integer 1 as convergence, the integer 3 as termination, -1 iterations, and
        ``True`` as a call count.
    error : type[Exception]
        Expected exception type: ``ValueError`` for a wrong value, ``TypeError`` for a wrong
        kind.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A design must be one finite vector, and a reported value must be finite. Convergence is a
    boolean and termination a string. Counts are nonnegative integers; a boolean is not a
    count.

    Regression: invalid evidence enters a record.
    """
    with pytest.raises(error):
        AcquisitionOptimizerOutput(**fields)
