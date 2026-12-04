# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the per-start evidence that the Bayesian acquisition optimizer records.

The built-in search is SLSQP (sequential least squares programming). Unreported evidence is None.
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
    """Return the objective ``(x - 1)**2`` of each design row."""
    return (points[:, 0] - 1.0) ** 2


def _fixed_sampler(bounds: Bounds, count: int, rng: Generator, phase: str) -> FloatArray:
    """Return ``count`` copies of the design 0.4 in both sampling phases."""
    return np.full((count, 1), 0.4)


def _run_with_stub(optimizer: _OptimizerStub) -> BayesianOptimizationResult:
    """Run one iteration on ``(x - 1)**2`` over ``[-2, 2]`` with three trial starts."""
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
    """The built-in SLSQP search records its evidence for every trial start, in start order."""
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
            # The solver clips each returned design to the bounds to form the candidate.
            np.testing.assert_array_equal(np.clip(output.design, -2.0, 2.0), candidate)


def test_fixed_bounds_search_keeps_the_unreported_iteration_count_unavailable() -> None:
    """A run with fully fixed bounds completes and keeps the unreported iteration count as None."""
    # With equal bounds, SciPy's SLSQP runs no iteration and its result holds no iteration count.
    problem = OptimizationProblem.from_bounds(
        objective=_quadratic, initial_design=[1.0], lower=[1.0], upper=[1.0]
    )
    result = bayesian_optimization(
        problem,
        options=BayesianOptions(initial_evaluations=1, max_iterations=1, trial_batch_size=1),
    )
    # The only design is already observed, so the run stops after one record with one output.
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
    """Return the start with fixed reported evidence."""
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
    """Return the start vector itself, without evidence."""
    return start


def _list_stub(
    objective: Callable[[FloatArray], float],
    start: FloatArray,
    bounds: Bounds,
    constraints: tuple[dict[str, object], ...],
) -> list[float]:
    """Return the design 0.4 as a list of numbers."""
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
    """A custom optimizer's evidence is kept; a design-only return keeps all evidence as None."""
    # The initial observations are 0.0 and 0.4 (exact repeats are removed). Every start and
    # candidate is the observed design 0.4, so the run stops after one record with three outputs.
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
    """A design of the wrong length or a value with no real-array form stops the run."""
    # The problem has one variable, so a two-entry vector has the wrong shape.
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
    """The output record rejects a design or evidence of the wrong kind or value."""
    with pytest.raises(error):
        AcquisitionOptimizerOutput(**fields)
