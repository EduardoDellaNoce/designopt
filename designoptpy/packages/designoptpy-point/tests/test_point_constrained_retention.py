# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the diagnostic-retention switches of the constrained methods keep the run.

Each switch removes stored evidence only: derivative records, objective decompositions, inner
results, or the whole history. A run with a switch must make the same work and decisions as the
default run, and the stop callback must still see every completed iteration.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal

import numpy as np
import pytest

from designoptpy.point import (
    AugmentedLagrangianIteration,
    AugmentedLagrangianOptions,
    Bounds,
    ConstrainedOptimizationResult,
    MmaIteration,
    MmaOptions,
    NonlinearConstraints,
    OptimizationProblem,
    PenaltyIteration,
    PenaltyOptions,
    SlpIteration,
    SlpOptions,
    SqpIteration,
    SqpOptions,
    augmented_lagrangian,
    method_of_moving_asymptotes,
    penalty_barrier,
    quasi_newton,
    sequential_linear_programming,
    sequential_quadratic_programming,
)
from designoptpy.point.results import IterationRecord

type _Sequential = Literal["slp", "sqp", "mma"]
type _Switch = Literal["retain_derivatives", "retain_evaluations", "history_limit"]


def _recorder(seen: list[IterationRecord]) -> Callable[[IterationRecord], bool]:
    """Return a stop callback that appends each completed record and requests no stop.

    Parameters
    ----------
    seen : list[IterationRecord]
        List that receives the records.

    Returns
    -------
    Callable[[IterationRecord], bool]
        Stop callback that always returns False.
    """

    def observe(record: IterationRecord) -> bool:
        """Append the completed record and request no stop.

        Parameters
        ----------
        record : IterationRecord
            Completed iteration record.

        Returns
        -------
        bool
            Always False.
        """
        seen.append(record)
        return False

    return observe


def _sequential_problem(solver: _Sequential) -> OptimizationProblem:
    """Return ``min (x1 - 1)^2 + (x2 - 1)^2`` subject to ``x1 + x2 - 1 <= 0``.

    Parameters
    ----------
    solver : {"slp", "sqp", "mma"}
        Solver that receives the problem. MMA needs a box away from its asymptotes, so it uses
        [0, 2]^2 and the start [0.2, 0.2]; the others use [-2, 2]^2 and the origin.

    Returns
    -------
    OptimizationProblem
        Problem whose minimizer [0.5, 0.5] lies on the active row.
    """
    lower, start = (0.0, 0.2) if solver == "mma" else (-2.0, 0.0)
    return OptimizationProblem(
        objective=lambda rows: np.sum((rows - 1.0) ** 2, axis=1),
        initial_design=np.full(2, start),
        bounds=Bounds(np.full(2, lower), np.full(2, 2.0)),
        constraints=NonlinearConstraints(inequality=lambda rows: rows[:, 0] + rows[:, 1] - 1.0),
    )


def _run_sequential(
    solver: _Sequential, switch: _Switch | None, seen: list[IterationRecord]
) -> ConstrainedOptimizationResult:
    """Run one sequential method with one retention switch and record every callback record.

    Parameters
    ----------
    solver : {"slp", "sqp", "mma"}
        Method to run.
    switch : {"retain_derivatives", "retain_evaluations", "history_limit"} | None
        Switch to turn off (``history_limit=0`` for the last), or None for the default run.
    seen : list[IterationRecord]
        List that the stop callback appends each completed record to.

    Returns
    -------
    ConstrainedOptimizationResult
        Result of the run.
    """
    observe = _recorder(seen)
    changes: dict[str, bool | int] = (
        {} if switch is None else {switch: 0 if switch == "history_limit" else False}
    )
    problem = _sequential_problem(solver)
    if solver == "slp":
        slp = replace(SlpOptions(stop_callback=observe), **changes)
        return sequential_linear_programming(problem, options=slp)
    if solver == "sqp":
        sqp = replace(SqpOptions(stop_callback=observe), **changes)
        return sequential_quadratic_programming(problem, options=sqp)
    mma = replace(MmaOptions(stop_callback=observe), **changes)
    return method_of_moving_asymptotes(problem, options=mma)


def _assert_same_run(
    result: ConstrainedOptimizationResult,
    default: ConstrainedOptimizationResult,
    seen: list[IterationRecord],
    default_seen: list[IterationRecord],
) -> None:
    """Assert that two runs made the same work, decisions, and callback records.

    Parameters
    ----------
    result, default : ConstrainedOptimizationResult
        Run with a switch and the default run.
    seen, default_seen : list[IterationRecord]
        Records that the stop callback received in each run.

    Returns
    -------
    None
        Assertions raise if the runs differ.
    """
    np.testing.assert_array_equal(result.point, default.point)
    assert result.objective_value == default.objective_value
    assert result.status is default.status
    assert result.message == default.message
    assert result.n_iterations == default.n_iterations
    assert result.counts == default.counts
    assert [record.iteration for record in seen] == [record.iteration for record in default_seen]
    for record, default_record in zip(seen, default_seen, strict=True):
        np.testing.assert_array_equal(record.point, default_record.point)


@pytest.mark.parametrize("solver", ["slp", "sqp", "mma"])
@pytest.mark.parametrize("switch", ["retain_derivatives", "retain_evaluations", "history_limit"])
def test_retention_switches_keep_the_run_of_sequential_methods(
    solver: _Sequential, switch: _Switch
) -> None:
    """A retention switch of SLP, SQP, or MMA removes only its stored evidence.

    Parameters
    ----------
    solver : {"slp", "sqp", "mma"}
        Method under test.
    switch : {"retain_derivatives", "retain_evaluations", "history_limit"}
        Switch turned off; ``history_limit`` is set to 0.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The switches select what a record stores after the iteration has made its decisions, so the
    designs, the counts, and the statuses must be equal. The default run linearizes each
    iteration at the design before it: the previous record's point, or the start for the first
    record. Its stored decomposition comes from the objective call of the record's point.

    Regression: a retention switch changes the run, or a disabled history breaks
    ``n_iterations`` or the stop callback.
    """
    default_seen: list[IterationRecord] = []
    default = _run_sequential(solver, None, default_seen)
    seen: list[IterationRecord] = []
    result = _run_sequential(solver, switch, seen)
    _assert_same_run(result, default, seen, default_seen)
    assert default.history and len(default_seen) == default.n_iterations

    before = default.initial_point
    for record in default.history:
        assert isinstance(record, SlpIteration | SqpIteration | MmaIteration)
        assert record.linearization is not None and record.evaluation is not None
        np.testing.assert_array_equal(record.linearization.point, before)
        assert record.evaluation.objective == record.objective_value
        np.testing.assert_array_equal(record.evaluation.point, record.point)
        before = record.point

    if switch == "history_limit":
        assert result.history == ()
        return
    for record in result.history:
        assert isinstance(record, SlpIteration | SqpIteration | MmaIteration)
        if switch == "retain_evaluations":
            assert record.evaluation is None
            continue
        assert record.linearization is None
        if isinstance(record, SqpIteration):
            assert record.curvature_matrix is None
        if isinstance(record, MmaIteration):
            assert record.positive_coefficients is None
            assert record.negative_coefficients is None
            assert record.constant is not None


def _equality_problem() -> OptimizationProblem:
    """Return ``min (x - 2)^2`` subject to ``x - 1 = 0`` on [-3, 3], started at 0.

    This helper takes no arguments.

    Returns
    -------
    OptimizationProblem
        Problem whose feasible design is x = 1.
    """
    return OptimizationProblem(
        objective=lambda rows: (rows[:, 0] - 2.0) ** 2,
        initial_design=np.zeros(1),
        bounds=Bounds(np.array([-3.0]), np.array([3.0])),
        constraints=NonlinearConstraints(equality=lambda rows: rows[:, :1] - 1.0),
    )


@pytest.mark.parametrize("method", ["augmented_lagrangian", "penalty_barrier"])
@pytest.mark.parametrize("switch", ["retain_inner_results", "history_limit"])
def test_outer_methods_drop_inner_results_without_changing_the_run(
    method: Literal["augmented_lagrangian", "penalty_barrier"],
    switch: Literal["retain_inner_results", "history_limit"],
) -> None:
    """Dropping inner results or the history of an outer method keeps its decisions.

    Parameters
    ----------
    method : {"augmented_lagrangian", "penalty_barrier"}
        Outer method under test; the penalty method uses the inner ``quasi_newton``.
    switch : {"retain_inner_results", "history_limit"}
        Switch turned off; ``history_limit`` is set to 0.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Both outer loops read the inner status from their local inner result, not from the record,
    so a record without its inner result cannot change a decision.

    Regression: dropping inner results changes the outer decisions.
    """

    def run(
        changes: dict[str, bool | int], seen: list[IterationRecord]
    ) -> ConstrainedOptimizationResult:
        """Run the outer method with option changes and record every callback record.

        Parameters
        ----------
        changes : dict[str, bool | int]
            Option fields to replace.
        seen : list[IterationRecord]
            List that the stop callback appends each completed record to.

        Returns
        -------
        ConstrainedOptimizationResult
            Result of the run.
        """
        observe = _recorder(seen)
        if method == "augmented_lagrangian":
            al = replace(AugmentedLagrangianOptions(stop_callback=observe), **changes)
            return augmented_lagrangian(_equality_problem(), options=al)
        penalty = replace(PenaltyOptions(stop_callback=observe), **changes)
        return penalty_barrier(_equality_problem(), base_optimizer=quasi_newton, options=penalty)

    default_seen: list[IterationRecord] = []
    default = run({}, default_seen)
    seen: list[IterationRecord] = []
    result = run({switch: 0 if switch == "history_limit" else False}, seen)
    _assert_same_run(result, default, seen, default_seen)
    assert default.history
    for record in default.history:
        assert isinstance(record, AugmentedLagrangianIteration | PenaltyIteration)
        assert record.inner_result is not None
    if switch == "history_limit":
        assert result.history == ()
    else:
        assert result.history
        for record in result.history:
            assert isinstance(record, AugmentedLagrangianIteration | PenaltyIteration)
            assert record.inner_result is None


def test_retention_switches_reject_non_boolean_values() -> None:
    """A non-Boolean retention switch or a negative record cap raises at construction.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    An integer or a string is not a switch, and a record cap below zero has no meaning.

    Regression: an invalid switch is accepted silently.
    """
    with pytest.raises(TypeError, match="retain_derivatives"):
        SlpOptions(retain_derivatives=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="retain_inner_results"):
        PenaltyOptions(retain_inner_results="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="history_limit"):
        SqpOptions(history_limit=-1)
