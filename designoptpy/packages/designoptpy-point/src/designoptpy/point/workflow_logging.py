# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Record the calls of objective and constraint callbacks.

A logger wraps a callback and keeps each call: its design rows and its returned values. Each
logger instance has its own history, so nested or sequential solver calls do not share records.
A history limit keeps only the newest calls, but the call and row counters keep every call.

The constraint logger keeps the callback layout of its source: a ``combined`` callback stays
combined, and separate ``inequality`` and ``equality`` callbacks stay separate. Some solvers, for
example the SciPy adapters, request one residual group at a time. A logger that acted as one
combined callback would run both separate callbacks for each request, and the solver would count
logger rows instead of user-callback rows. With the same layout, a logged solver calls each user
callback exactly as often as an unlogged one, so logging changes neither the design nor the
counts.

Counting rule: a logger counts a call and its rows before it invokes the callback. A call that
raises still counts, because the model may have done work, and the accounting boundary of a
solver counts it too. A call that raises ``EvaluationBudgetExceededError`` does not count,
because the budget denied it before any model work. The history keeps successful calls only.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point import ObjectiveLogger
>>> logger = ObjectiveLogger(lambda points: points[:, 0] ** 2, history_limit=1)
>>> _ = logger(np.array([[1.0], [2.0]]))
>>> _ = logger(np.array([[3.0]]))
>>> log = logger.history
>>> log.number_of_calls, log.number_of_evaluations, log.truncated
(2, 3, True)
>>> log.samples.tolist(), log.objectives.tolist()
([[3.0]], [[9.0]])
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.validation import validate_integer
from designoptpy.point.problem import NonlinearConstraints, ObjectiveFunction, as_points

if TYPE_CHECKING:
    from collections.abc import Callable

# Residuals that one constraint-callback call returned: (inequality, equality). None marks a
# group that the call did not evaluate, for example the equality group of a separate
# inequality callback.
type ConstraintCallValues = tuple[FloatArray | None, FloatArray | None]


@dataclass(frozen=True, slots=True, eq=False)
class ObjectiveLog(ImmutableArrayRecord):
    """Read-only history of objective calls, one entry per call.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Retained input arrays in call order, each in the layout of its call.
    values : tuple[FloatArray, ...]
        Returned values of each retained call.
    number_of_evaluations : int or None
        Objective rows of every call that the budget permitted, including calls that raised and
        calls that the history limit dropped; None when unrecorded.
    truncated : bool
        Whether the history limit dropped a successful call.
    number_of_calls : int or None
        Number of calls that the budget permitted, with the rule of ``number_of_evaluations``;
        None when unrecorded.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[FloatArray, ...]
    number_of_evaluations: int | None = None
    truncated: bool = False
    number_of_calls: int | None = None

    @property
    def samples(self) -> FloatArray:
        """Retained inputs stacked in call order, shape (n_logged_samples, n_variables).

        An empty history gives shape (0, 0).
        """

        return _stack_history(self.inputs)

    @property
    def objectives(self) -> FloatArray:
        """Retained objective values stacked in call order, shape (n_logged_samples, n_objectives).

        Each scalar or vector output becomes rows that align with :attr:`samples`. An empty history
        gives shape (0, 0).
        """

        normalized: list[FloatArray] = []
        for inputs, values in zip(self.inputs, self.values, strict=True):
            samples = np.asarray(inputs)
            sample_count = 1 if samples.ndim == 1 else samples.shape[0]
            output = np.asarray(values, dtype=np.float64)
            if output.ndim == 0:
                output = output.reshape(1, 1)
            elif output.ndim == 1:
                output = (
                    output.reshape(sample_count, 1)
                    if output.size == sample_count
                    else output.reshape(1, -1)
                )
            normalized.append(output)
        return _stack_history(tuple(normalized))


class ObjectiveLogger:
    """Wrap an objective callback and record each successful call.

    The logger keeps the input and output layout of each call and applies the counting rule of the
    module docstring. Pass the logger as the objective of a problem to log the calls of a solver.
    """

    def __init__(self, objective: ObjectiveFunction, *, history_limit: int | None = None) -> None:
        """Wrap an objective with an optional limit on the retained calls.

        The constructor does not invoke the objective.

        Parameters
        ----------
        objective : ObjectiveFunction
            Callback that takes a real design vector or a design matrix with one sample per row and
            returns real objective values.
        history_limit : int | None
            Nonnegative maximum of retained calls; the newest calls stay. None, the default, retains
            every call, and zero retains none.

        Raises
        ------
        TypeError
            ``objective`` is not callable, or ``history_limit`` is a boolean or is neither an
            integer nor None.
        ValueError
            ``history_limit`` is negative.
        """
        if not callable(objective):
            raise TypeError("objective must be callable.")
        if history_limit is not None:
            history_limit = validate_integer(history_limit, "history_limit", minimum=0)
        self.objective = objective
        self.history_limit = history_limit
        self._number_of_calls = 0
        self._number_of_evaluations = 0
        self._truncated = False
        # Bounded queues keep the newest history_limit calls; an append to a full queue drops
        # the oldest call in constant time. None keeps every call.
        self._inputs: deque[FloatArray] = deque(maxlen=history_limit)
        self._values: deque[FloatArray] = deque(maxlen=history_limit)

    def __call__(self, points: FloatArray) -> FloatArray | float:
        """Evaluate the objective and record the call.

        The callback receives ``points`` in its original layout. The history stores independent
        copies of the input and the output.

        Parameters
        ----------
        points : FloatArray
            Finite design vector, shape (n_variables,), or matrix, shape (n_samples, n_variables).

        Returns
        -------
        FloatArray | float
            Callback values converted to float64, in their original layout; a scalar stays a scalar.

        Raises
        ------
        Exception
            Any error of the callback, unchanged. Complex or nonnumeric output raises before any
            conversion. The consuming evaluator checks the output shape and finiteness.
        """

        # as_points validates the input once and counts its samples; a vector is one sample.
        # The log keeps the original layout of the call.
        validated = as_points(points)
        samples = validated.reshape(np.shape(points))
        rows = validated.shape[0]
        values = _counted_call(
            self, rows, lambda: as_float_array(self.objective(points), name="objective")
        )
        if len(self._inputs) == self._inputs.maxlen:
            # The append below drops the oldest retained call.
            self._truncated = True
        self._inputs.append(samples.copy())
        self._values.append(values.copy())
        return float(values) if values.ndim == 0 else values

    @property
    def history(self) -> ObjectiveLog:
        """Return a read-only snapshot of the retained calls and the counters.

        Later calls of the logger do not change a returned snapshot.
        """

        return ObjectiveLog(
            tuple(self._inputs),
            tuple(self._values),
            self._number_of_evaluations,
            self._truncated,
            self._number_of_calls,
        )

    def reset(self) -> None:
        """Clear the retained calls, the counters, and the truncation flag.

        The objective and the history limit stay, so the logger can start a new history.
        """

        self._inputs.clear()
        self._values.clear()
        self._number_of_calls = 0
        self._number_of_evaluations = 0
        self._truncated = False


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintLog(ImmutableArrayRecord):
    """Read-only history of the calls to the nonlinear constraint callbacks.

    The log keeps one entry per call of a user constraint callback, in call order. A ``combined``
    callback returns both residual groups in one call. A separate ``inequality`` or ``equality``
    callback returns only its own group, so its entry holds None for the other group. The logged
    rows thus have the unit of ``counts.constraints``: the rows that the user callbacks received.

    The group properties stack the entries of one residual group, aligned row by row with the design
    rows that produced them. With separate callbacks, a design that a solver checks against both
    groups appears once in each group and twice in :attr:`samples`.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Retained design rows of each call, in call order.
    values : tuple[tuple[FloatArray | None, FloatArray | None], ...]
        ``(inequality, equality)`` residual matrices of each call, one row per design row of the
        call. None marks a group that the call did not evaluate.
    number_of_evaluations : int or None
        Design rows of every call that the budget permitted, including calls that raised and calls
        that the history limit dropped; None when unrecorded. Each separate callback counts its own
        rows.
    truncated : bool
        Whether the history limit dropped a successful call.
    number_of_calls : int or None
        Number of user-callback calls that the budget permitted, with the rule of
        ``number_of_evaluations``; None when unrecorded.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[ConstraintCallValues, ...]
    number_of_evaluations: int | None = None
    truncated: bool = False
    number_of_calls: int | None = None

    @property
    def samples(self) -> FloatArray:
        """Design rows of every retained call, in call order, shape (n_logged_samples, n_variables).

        An empty history gives shape (0, 0).
        """

        return _stack_history(self.inputs)

    @property
    def inequality_samples(self) -> FloatArray:
        """Design rows of the calls that returned inequalities, aligned with :attr:`inequality`."""

        return _group_history(self.inputs, self.values, "inequality")[0]

    @property
    def inequality(self) -> FloatArray:
        """Inequality residuals of the calls that returned this group, in call order.

        Shape (n_inequality_samples, n_inequalities). A nonpositive value satisfies its inequality
        before any tolerance allowance. A history without this group gives shape (0, 0).
        """

        return _group_history(self.inputs, self.values, "inequality")[1]

    @property
    def equality_samples(self) -> FloatArray:
        """Design rows of the calls that returned equalities, aligned with :attr:`equality`."""

        return _group_history(self.inputs, self.values, "equality")[0]

    @property
    def equality(self) -> FloatArray:
        """Equality residuals of the calls that returned this group, in call order.

        Shape (n_equality_samples, n_equalities). A zero value satisfies its equality before any
        tolerance allowance. A history without this group gives shape (0, 0).
        """

        return _group_history(self.inputs, self.values, "equality")[1]


class ConstraintLogger:
    """Wrap each nonlinear constraint callback with a recorder, with the same callback layout.

    The module docstring explains why the layout stays and states the counting rule. Each recorder
    runs its user callback once per call and retains the design rows and the returned residuals.

    Attributes
    ----------
    constraints : NonlinearConstraints
        User constraint callbacks and their tolerance.
    logged_constraints : NonlinearConstraints
        The same callback layout and tolerance, with each user callback replaced by its recorder.
        Pass this source to a solver to log its calls.
    history_limit : int | None
        Nonnegative maximum of retained calls; None retains every call.
    """

    def __init__(
        self, constraints: NonlinearConstraints, *, history_limit: int | None = None
    ) -> None:
        """Wrap each constraint callback with a recorder and an optional limit on retained calls.

        The constructor invokes no callback.

        Parameters
        ----------
        constraints : NonlinearConstraints
            User constraint callbacks to log.
        history_limit : int | None
            Nonnegative maximum of retained calls; the newest calls stay. None, the default, retains
            every call, and zero retains none.

        Raises
        ------
        TypeError
            ``constraints`` is not ``NonlinearConstraints``, or ``history_limit`` is a boolean or is
            neither an integer nor None.
        ValueError
            ``history_limit`` is negative.
        """
        if not isinstance(constraints, NonlinearConstraints):
            raise TypeError("constraints must be NonlinearConstraints.")
        if history_limit is not None:
            history_limit = validate_integer(history_limit, "history_limit", minimum=0)
        self.constraints = constraints
        self.history_limit = history_limit
        self.logged_constraints = NonlinearConstraints(
            inequality=None if constraints.inequality is None else self._log_inequality,
            equality=None if constraints.equality is None else self._log_equality,
            combined=None if constraints.combined is None else self._log_combined,
            tolerance=constraints.tolerance,
        )
        self._number_of_calls = 0
        self._number_of_evaluations = 0
        self._truncated = False
        # Bounded queues keep the newest history_limit calls; an append to a full queue drops
        # the oldest call in constant time. None keeps every call.
        self._inputs: deque[FloatArray] = deque(maxlen=history_limit)
        self._values: deque[ConstraintCallValues] = deque(maxlen=history_limit)

    def __call__(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evaluate both residual groups through the recorders and return them.

        A combined callback records one call, and separate callbacks record one call each.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables), or one design vector.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Copies of the inequality residuals, shape (n_samples, n_inequalities), and the equality
            residuals, shape (n_samples, n_equalities). An absent group has zero columns. Changes to
            the copies do not alter the history.
        """

        values = self.logged_constraints.evaluate(points)
        return values.inequality.copy(), values.equality.copy()

    def _log_combined(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Run the combined user callback once, record both groups, and return copies of them."""

        rows = as_points(points).shape[0]
        values = _counted_call(self, rows, lambda: self.constraints.evaluate(points))
        self._record(points, (values.inequality, values.equality))
        return values.inequality.copy(), values.equality.copy()

    def _log_inequality(self, points: FloatArray) -> FloatArray:
        """Run only the separate user inequality callback, record its residuals, and return them."""

        rows = as_points(points).shape[0]
        residuals = _counted_call(
            self, rows, lambda: self.constraints.evaluate_group(points, "inequality")
        )
        self._record(points, (residuals.copy(), None))
        return residuals

    def _log_equality(self, points: FloatArray) -> FloatArray:
        """Run only the separate user equality callback, record its residuals, and return them."""

        rows = as_points(points).shape[0]
        residuals = _counted_call(
            self, rows, lambda: self.constraints.evaluate_group(points, "equality")
        )
        self._record(points, (None, residuals.copy()))
        return residuals

    def _record(self, points: FloatArray, values: ConstraintCallValues) -> None:
        """Retain one successful call; the oldest retained call leaves when the history is full.

        A recorder calls this method only after the callback output passed validation, so a failed
        call leaves the history unchanged. ``values`` holds ``(inequality, equality)``, with None
        for a group that the call did not evaluate, as arrays that no other code changes.
        """

        samples = as_points(points)
        if len(self._inputs) == self._inputs.maxlen:
            # The append below drops the oldest retained call.
            self._truncated = True
        self._inputs.append(samples.copy())
        self._values.append(values)

    @property
    def history(self) -> ConstraintLog:
        """Return a read-only snapshot of the retained calls and the counters.

        Later calls of the logger do not change a returned snapshot.
        """

        return ConstraintLog(
            tuple(self._inputs),
            tuple(self._values),
            self._number_of_evaluations,
            self._truncated,
            self._number_of_calls,
        )

    def reset(self) -> None:
        """Clear the retained calls, the counters, and the truncation flag.

        The constraint source and the history limit stay, so the logger can start a new history.
        """

        self._inputs.clear()
        self._values.clear()
        self._number_of_calls = 0
        self._number_of_evaluations = 0
        self._truncated = False


def _counted_call[T](
    logger: ObjectiveLogger | ConstraintLogger, rows: int, call: Callable[[], T]
) -> T:
    """Count one call and its rows, run it, and undo the count after a budget denial.

    The accounting boundary raises ``EvaluationBudgetExceededError`` inside the wrapped callback
    before any model work, so that error removes the count. Every other exception keeps the count,
    as the boundary counts a permitted call that fails.

    Parameters
    ----------
    logger : ObjectiveLogger | ConstraintLogger
        Logger whose call and row counters change.
    rows : int
        Nonnegative number of design rows of the call.
    call : Callable[[], T]
        Callback call with its arguments bound.

    Returns
    -------
    T
        Return value of ``call``.

    Raises
    ------
    Exception
        Any exception of ``call``, unchanged.
    """
    # The results module imports this module, so the error class is imported on use.
    from designoptpy.point.results import EvaluationBudgetExceededError

    logger._number_of_calls += 1
    logger._number_of_evaluations += rows
    try:
        return call()
    except EvaluationBudgetExceededError:
        logger._number_of_calls -= 1
        logger._number_of_evaluations -= rows
        raise


def _stack_history(values: tuple[FloatArray, ...]) -> FloatArray:
    """Stack retained arrays in call order, with each scalar or vector as one row.

    Parameters
    ----------
    values : tuple[FloatArray, ...]
        Retained arrays in call order.

    Returns
    -------
    FloatArray
        Stacked rows, shape (total_rows, n_columns). An empty history gives shape (0, 0), because
        it has no column count.

    Raises
    ------
    ValueError
        The arrays have different column counts.
    """
    if not values:
        return np.empty((0, 0), dtype=np.float64)
    normalized = [np.asarray(value, dtype=np.float64) for value in values]
    normalized = [item.reshape(1, -1) if item.ndim < 2 else item for item in normalized]
    return np.vstack(normalized)


def _group_history(
    inputs: tuple[FloatArray, ...],
    values: tuple[ConstraintCallValues, ...],
    group: Literal["inequality", "equality"],
) -> tuple[FloatArray, FloatArray]:
    """Stack the design rows and residuals of the calls that returned one residual group.

    Parameters
    ----------
    inputs : tuple[FloatArray, ...]
        Design rows of each retained call.
    values : tuple[ConstraintCallValues, ...]
        ``(inequality, equality)`` residuals of each retained call.
    group : {"inequality", "equality"}
        Residual group to stack. Calls whose entry for the group is None are skipped.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Design rows, shape (n_group_samples, n_variables), and residuals, shape
        (n_group_samples, n_group_constraints), aligned row by row. Each has shape (0, 0) when no
        retained call returned the group.
    """
    position = 0 if group == "inequality" else 1
    samples: list[FloatArray] = []
    residuals: list[FloatArray] = []
    for rows, call_values in zip(inputs, values, strict=True):
        group_values = call_values[position]
        if group_values is not None:
            samples.append(rows)
            residuals.append(group_values)
    return _stack_history(tuple(samples)), _stack_history(tuple(residuals))


def _merge_logs[Log: (ObjectiveLog, ConstraintLog)](
    left: Log | None, right: Log | None, *, history_limit: int | None = None
) -> Log | None:
    """Merge the logs of two sequential phases under one history limit.

    Parameters
    ----------
    left, right : ObjectiveLog | ConstraintLog | None
        Logs of the first and second phase, of the same kind, or None for a phase without a log.
    history_limit : int | None
        Nonnegative maximum of retained calls; None keeps every call.

    Returns
    -------
    ObjectiveLog | ConstraintLog | None
        Log of the same kind with the calls in phase order, of which the newest ``history_limit``
        stay. Each counter is the sum of the phase counters, or None when a phase counter is None.
        ``truncated`` is True when either phase or the merged limit dropped a call. None when
        neither phase has a log.

    Raises
    ------
    TypeError, ValueError
        ``history_limit`` is not a nonnegative integer or None.
    """
    if history_limit is not None:
        history_limit = validate_integer(history_limit, "history_limit", minimum=0)
    logs = [log for log in (left, right) if log is not None]
    if not logs:
        return None
    inputs = tuple(value for log in logs for value in log.inputs)
    values = tuple(value for log in logs for value in log.values)
    number = _sum_known_counts([log.number_of_evaluations for log in logs])
    calls = _sum_known_counts([log.number_of_calls for log in logs])
    truncated = any(log.truncated for log in logs)
    if history_limit is not None and len(inputs) > history_limit:
        # Slice from the start index; a negative slice -0 would keep every call.
        first = len(inputs) - history_limit
        inputs, values = inputs[first:], values[first:]
        truncated = True
    return type(logs[0])(inputs, values, number, truncated, calls)


def _sum_known_counts(counts: list[int | None]) -> int | None:
    """Return the sum of phase counts, or None when any count is None."""
    if any(count is None for count in counts):
        return None
    return sum(count for count in counts if count is not None)
