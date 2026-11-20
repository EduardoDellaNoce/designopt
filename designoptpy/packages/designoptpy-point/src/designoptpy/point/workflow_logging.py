# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Record objective and constraint calls in separate logger instances.

The loggers keep exact call layouts, flattened sample rows, and total call and row counts. The
constraint logger keeps the callback layout of its source, so each user callback runs as often with
logging as without it. Retained-call limits discard old records without reducing counters or sharing
state across nested solver calls.

Counting rule: a logger counts a call and its rows before it invokes the callback. A call that
raises still counts, because the model may have done work, and the accounting boundary of a solver
counts it too. A call that raises ``EvaluationBudgetExceededError`` does not count: the budget
denied it before any model work. History keeps successful calls only.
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
    """Exact and flattened objective-call history.

    The log keeps input and output arrays grouped by exact callback call.
    Flattened properties concatenate rows while counts include calls removed by retention limits.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Independently retained input arrays in callback call order.
    values : tuple[FloatArray, ...]
        Responses corresponding to the recorded samples.
    number_of_evaluations : int or None
        Total objective rows of the attempted calls that the budget permitted, including calls
        that raised and calls dropped from retained history; ``None`` when unrecorded.
    truncated : bool
        Whether any successful call was dropped from retained history.
    number_of_calls : int or None
        Number of attempted objective calls that the budget permitted, with the same rule as
        ``number_of_evaluations``; ``None`` when unrecorded.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[FloatArray, ...]
    number_of_evaluations: int | None = None
    truncated: bool = False
    number_of_calls: int | None = None

    @property
    def samples(self) -> FloatArray:
        """All logged inputs concatenated with samples in rows.

        No explicit inputs. It reads ``inputs`` from this ObjectiveLog instance.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_dimensions)
            Inputs from all logged calls, concatenated in call order.
        """

        return _stack_history(self.inputs)

    @property
    def objectives(self) -> FloatArray:
        """All logged objective outputs concatenated with samples in rows.

        No explicit inputs. It reads ``inputs``, ``values`` from this ObjectiveLog instance.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_objectives)
            Objective rows normalized and concatenated in call order.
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
    """Log objective calls after real input/output validation.

    The logger records successful real-valued objective calls without changing their input or
    output layout. It counts every attempted call and its rows before the callback runs, so a
    call that raises still counts. A call that raises ``EvaluationBudgetExceededError`` does not
    count, because the budget denied it before any model work.
    Separate logger instances keep nested solver histories independent.

    Inputs obey :func:`as_points`; the callback keeps its original vector or
    input layout with one sample per row. Output layout and finiteness are validated by the
    consuming evaluator, while this boundary rejects complex and nonnumeric
    values before any conversion. Scalar outputs remain scalar.
    """

    def __init__(self, objective: ObjectiveFunction, *, history_limit: int | None = None) -> None:
        """Wrap an objective with an optional retained-call cap.

        The constructor stores the objective callback and an optional nonnegative latest-call
        cap. None retains all calls, and zero retains none, while counts continue after old
        records are discarded.

        ``history_limit`` keeps the most recent calls; ``None`` retains all.
        Actual evaluated-row counts remain available after records are dropped.

        Parameters
        ----------
        objective : ObjectiveFunction
            Callback accepting a real design vector or sample-major design matrix and returning real
            objective values.
        history_limit : int | None
            Optional nonnegative retained-call cap. None retains all calls; zero retains none.

        Returns
        -------
        None
            The constructor initializes an empty logger with zero evaluated rows. It does not
            invoke the objective.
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
        """Evaluate and retain one exact call without changing its layout.

        The logger validates the input, counts the call and its rows, invokes the callback with
        the original input layout, and validates real output. On success it copies both arrays
        into history and discards the oldest retained call when the cap is exceeded. A call that
        raises keeps its counts and adds no history; a call that raises
        ``EvaluationBudgetExceededError`` removes its counts again, because the budget denied it.

        Parameters
        ----------
        points : FloatArray
            Finite design vector (n_variables,) or matrix (n_samples, n_variables). The logger
            forwards the original layout to the callback.

        Returns
        -------
        FloatArray | float
            Real callback values in their original layout, converted to float64. A scalar remains
            scalar. The logger retains independent copies for history.

        Raises
        ------
        Exception
            Any error of the callback or of the output validation, unchanged.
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
        """Return read-only copies of the exact and flattened history.

        The property returns a read-only record of retained exact calls and the total evaluated
        row count. Copied array storage prevents later logger changes from altering an earlier
        returned log.

        A tuple keeps its entry references fixed.
        Independent array copies also protect numeric values from later changes to the logger.
        These retained arrays and fixed tuple entries form an immutable snapshot.

        No explicit inputs. It reads ``_inputs``, ``_number_of_calls``,
        ``_number_of_evaluations``, ``_truncated``, ``_values`` from this ObjectiveLogger instance.

        Returns
        -------
        ObjectiveLog
            Tuples whose entries cannot be reassigned preserving exact input/output call boundaries;
            flattened ``samples`` and ``objectives`` remain available as properties.
        """

        return ObjectiveLog(
            tuple(self._inputs),
            tuple(self._values),
            self._number_of_evaluations,
            self._truncated,
            self._number_of_calls,
        )

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped objective.

        The method removes retained input and output arrays and resets counts and truncation
        state. It keeps the callback and retention setting so the same logger can start a new
        history.

        No explicit inputs. It reads ``_inputs``, ``_values`` from this ObjectiveLogger instance.

        Returns
        -------
        None
            The method clears retained calls and resets counts and truncation state in place.
        """

        self._inputs.clear()
        self._values.clear()
        self._number_of_calls = 0
        self._number_of_evaluations = 0
        self._truncated = False


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintLog(ImmutableArrayRecord):
    """Exact history of the calls to the nonlinear constraint callbacks.

    The log keeps one entry for each call of a user constraint callback, in call order. Each entry
    holds the design rows of the call and the residual groups that the call returned. A ``combined``
    callback returns both groups in one call. A separate ``inequality`` or ``equality`` callback
    returns only its own group, so its entry holds None for the other group. Thus each entry is one
    user-callback call, and the logged rows have the unit of ``counts.constraints``: the rows that
    the user callbacks received.

    The group properties stack the entries of one residual group. Each residual row then stays
    aligned with the design row that produced it: :attr:`inequality` with
    :attr:`inequality_samples`, and :attr:`equality` with :attr:`equality_samples`. With
    separate callbacks, a design that a solver checks against both groups appears once in each
    group and twice in :attr:`samples`.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Independently retained design rows of each call, in callback call order.
    values : tuple[tuple[FloatArray | None, FloatArray | None], ...]
        ``(inequality, equality)`` residual matrices of each call, with one row per design row
        of the call. None marks a group that the call did not evaluate.
    number_of_evaluations : int or None
        Total design rows of the attempted constraint-callback calls that the budget permitted,
        including calls that raised and calls dropped from retained history; ``None`` when
        unrecorded. Each separate callback counts its own rows.
    truncated : bool
        Whether any successful call was dropped from retained history.
    number_of_calls : int or None
        Number of attempted user-callback calls that the budget permitted, with the same rule
        as ``number_of_evaluations``; ``None`` when unrecorded.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[ConstraintCallValues, ...]
    number_of_evaluations: int | None = None
    truncated: bool = False
    number_of_calls: int | None = None

    @property
    def samples(self) -> FloatArray:
        """All logged design rows of every call, concatenated in call order.

        No explicit inputs. It reads ``inputs`` from this ConstraintLog instance.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_dimensions)
            Design rows of every retained call, whichever residual group the call returned.
        """

        return _stack_history(self.inputs)

    @property
    def inequality_samples(self) -> FloatArray:
        """Design rows of the calls that returned the inequality group, in call order.

        No explicit inputs. It reads ``inputs``, ``values`` from this ConstraintLog instance.

        Returns
        -------
        ndarray of shape (n_inequality_samples, n_dimensions)
            Design rows aligned row by row with :attr:`inequality`.
        """

        return _group_history(self.inputs, self.values, "inequality")[0]

    @property
    def inequality(self) -> FloatArray:
        """Inequality residuals of the calls that returned this group, in call order.

        No explicit inputs. It reads ``inputs``, ``values`` from this ConstraintLog instance.

        Returns
        -------
        ndarray of shape (n_inequality_samples, n_inequalities)
            Residuals aligned row by row with :attr:`inequality_samples`. Nonpositive values
            satisfy an inequality before any tolerance allowance.
        """

        return _group_history(self.inputs, self.values, "inequality")[1]

    @property
    def equality_samples(self) -> FloatArray:
        """Design rows of the calls that returned the equality group, in call order.

        No explicit inputs. It reads ``inputs``, ``values`` from this ConstraintLog instance.

        Returns
        -------
        ndarray of shape (n_equality_samples, n_dimensions)
            Design rows aligned row by row with :attr:`equality`.
        """

        return _group_history(self.inputs, self.values, "equality")[0]

    @property
    def equality(self) -> FloatArray:
        """Equality residuals of the calls that returned this group, in call order.

        No explicit inputs. It reads ``inputs``, ``values`` from this ConstraintLog instance.

        Returns
        -------
        ndarray of shape (n_equality_samples, n_equalities)
            Residuals aligned row by row with :attr:`equality_samples`. Zero values satisfy an
            equality before any tolerance allowance.
        """

        return _group_history(self.inputs, self.values, "equality")[1]


class ConstraintLogger:
    """Callable, instance-local logger of the nonlinear constraint callbacks.

    The logger replaces each user constraint callback with a recorder and keeps the callback layout
    of the source. A ``combined`` callback stays one combined callback, and separate ``inequality``
    and ``equality`` callbacks stay separate. :attr:`logged_constraints` holds these recorders. Each
    recorder runs its user callback once per call and retains the design rows and the returned
    residuals of that call.

    The layout matters because some solvers request one residual group at a time, for example
    the SciPy adapters. A separate callback then runs only for its own group. A logger that
    acted as one combined callback would run both separate callbacks for each request, and the
    solver would count logger rows instead of user-callback rows. Keeping the layout makes a
    logged solver call each user callback exactly as often as an unlogged one, so logging
    changes neither the design nor the counts.

    Separate state provides independent histories for nested or sequential solver calls.
    Each recorder counts the call and its rows before the user callback runs, with the counting
    rule of :class:`ObjectiveLogger`.

    Attributes
    ----------
    constraints : NonlinearConstraints
        User constraint callbacks and their tolerance.
    logged_constraints : NonlinearConstraints
        The same callback layout and tolerance, with each user callback replaced by its
        recorder. Pass this record to a solver to log its calls.
    history_limit : int | None
        Nonnegative cap on the retained calls; None retains every call.
    """

    def __init__(
        self, constraints: NonlinearConstraints, *, history_limit: int | None = None
    ) -> None:
        """Wrap each constraint callback with a recorder, with optional newest-call retention.

        The constructor stores the nonlinear constraint provider and optional nonnegative
        latest-call cap. Zero retains no call. Counters measure every attempted call that the
        budget permitted, also after older records are removed.

        Parameters
        ----------
        constraints : NonlinearConstraints
            User constraint callbacks to log.
        history_limit : int | None
            Nonnegative cap on the retained calls; None, the default, retains every call.

        Returns
        -------
        None
            The constructor initializes wrapped constraint callbacks, empty history, and zero
            evaluated-row counts. It does not invoke any callback.

        Raises
        ------
        TypeError
            ``constraints`` is not ``NonlinearConstraints``, or ``history_limit`` is a Boolean
            or is neither an integer nor None.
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

        The method runs each user callback once: a combined callback records one call, and
        separate callbacks record one call each. An absent group is a zero-column matrix.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables), or one design vector.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Copies of the inequality residuals, shape (n_samples, n_inequalities), and the
            equality residuals, shape (n_samples, n_equalities). Changes to these copies do not
            alter the retained values.
        """

        values = self.logged_constraints.evaluate(points)
        return values.inequality.copy(), values.equality.copy()

    def _log_combined(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Run the combined user callback once and retain both residual groups.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Copies of the validated inequality and equality residual matrices.
        """

        rows = as_points(points).shape[0]
        values = _counted_call(self, rows, lambda: self.constraints.evaluate(points))
        self._record(points, (values.inequality, values.equality))
        return values.inequality.copy(), values.equality.copy()

    def _log_inequality(self, points: FloatArray) -> FloatArray:
        """Run only the separate user inequality callback and retain its residuals.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        ndarray of shape (n_samples, n_inequalities)
            Validated inequality residuals.
        """

        rows = as_points(points).shape[0]
        residuals = _counted_call(
            self, rows, lambda: self.constraints.evaluate_group(points, "inequality")
        )
        self._record(points, (residuals.copy(), None))
        return residuals

    def _log_equality(self, points: FloatArray) -> FloatArray:
        """Run only the separate user equality callback and retain its residuals.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_samples, n_variables).

        Returns
        -------
        ndarray of shape (n_samples, n_equalities)
            Validated equality residuals.
        """

        rows = as_points(points).shape[0]
        residuals = _counted_call(
            self, rows, lambda: self.constraints.evaluate_group(points, "equality")
        )
        self._record(points, (None, residuals.copy()))
        return residuals

    def _record(self, points: FloatArray, values: ConstraintCallValues) -> None:
        """Retain one successful callback call.

        A recorder calls this method only after the callback output passed validation, so a
        failed call leaves the history unchanged. The recorder has already counted the call and
        its rows. The method discards the oldest retained call when the retention cap is
        exceeded; the counters keep every call.

        Parameters
        ----------
        points : FloatArray
            Design rows of the call.
        values : ConstraintCallValues
            ``(inequality, equality)`` residuals of the call, with None for a group that the call
            did not evaluate. The caller passes arrays that no other code changes.

        Returns
        -------
        None
            The method appends retained call evidence and discards oldest records when required.
        """

        samples = as_points(points)
        if len(self._inputs) == self._inputs.maxlen:
            # The append below drops the oldest retained call.
            self._truncated = True
        self._inputs.append(samples.copy())
        self._values.append(values)

    @property
    def history(self) -> ConstraintLog:
        """Return read-only exact and flattened constraint history.

        The property returns the retained exact calls, total evaluated row count, and truncation
        flag as a read-only log. The independent record preserves evidence after the logger changes.

        A tuple keeps its entry references fixed.
        Independent residual copies protect numeric evidence from later changes to the logger.
        These retained arrays and fixed tuple entries form an immutable snapshot.

        No explicit inputs. It reads ``_inputs``, ``_number_of_calls``,
        ``_number_of_evaluations``, ``_truncated``, ``_values`` from this ConstraintLogger
        instance.

        Returns
        -------
        ConstraintLog
            Tuples whose entries cannot be reassigned preserving exact input/residual call
            boundaries, one entry per user-callback call.
        """

        return ConstraintLog(
            tuple(self._inputs),
            tuple(self._values),
            self._number_of_evaluations,
            self._truncated,
            self._number_of_calls,
        )

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped constraints.

        The method removes retained calls and resets counts and truncation state while keeping
        the constraint provider. The cleared state starts a new independent history with the same
        configuration.

        No explicit inputs. It reads ``_inputs``, ``_values`` from this ConstraintLogger instance.

        Returns
        -------
        None
            The method clears retained calls and resets counts and truncation state in place.
        """

        self._inputs.clear()
        self._values.clear()
        self._number_of_calls = 0
        self._number_of_evaluations = 0
        self._truncated = False


def _counted_call[T](
    logger: ObjectiveLogger | ConstraintLogger, rows: int, call: Callable[[], T]
) -> T:
    """Count one callback call and its rows, then run it; undo the count for a budget denial.

    The function adds one call and ``rows`` rows to the counters of ``logger`` before it runs
    ``call``. An exception of ``call`` propagates unchanged. ``EvaluationBudgetExceededError``
    removes the count again, because the accounting boundary raised it inside the wrapped
    callback before any model work. Every other exception keeps the count, as the accounting
    boundary counts a permitted call that fails.

    Parameters
    ----------
    logger : ObjectiveLogger | ConstraintLogger
        Logger whose ``_number_of_calls`` and ``_number_of_evaluations`` counters change.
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
    """Stack logged arrays with one sample per row while preserving an empty history.

    The function converts retained arrays to rows and concatenates them in call order.
    It returns a (0,0) matrix for an empty history because no sample count or output-column count is
    available.

    Parameters
    ----------
    values : tuple[FloatArray, ...]
        Retained arrays in call order. A scalar or vector becomes one row.

    Returns
    -------
    FloatArray
        Stacked rows, shape (total_rows, n_columns), or shape (0, 0) for an empty history.

    Raises
    ------
    ValueError
        The retained arrays have different column counts.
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

    The function skips the calls whose entry for this group is None, because they did not
    evaluate it. It keeps call order, so row ``k`` of the residuals belongs to row ``k`` of the
    design rows.

    Parameters
    ----------
    inputs : tuple[FloatArray, ...]
        Design rows of each retained call.
    values : tuple[ConstraintCallValues, ...]
        ``(inequality, equality)`` residuals of each retained call.
    group : {"inequality", "equality"}
        Residual group to stack.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Stacked design rows, shape (n_group_samples, n_dimensions), and stacked residuals,
        shape (n_group_samples, n_group_constraints). Each is a (0, 0) matrix when no retained
        call returned the group.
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
    """Merge the call logs of two sequential phases under one final retained-call cap.

    The function concatenates the available phase logs in phase order, sums known row and call
    counts, and keeps the newest ``history_limit`` calls. If any available count is None, the
    combined count is None, because a missing count must not become a numeric estimate. It keeps
    truncation evidence from either phase or from the final cap. Objective logs and constraint logs
    follow the same rule, so one function merges both kinds.

    Parameters
    ----------
    left, right : ObjectiveLog | ConstraintLog | None
        Logs of the first and second phase, of the same kind, or None for a phase without a log.
    history_limit : int | None
        Nonnegative cap on the retained calls; None keeps every call.

    Returns
    -------
    ObjectiveLog | ConstraintLog | None
        Merged log of the same kind, or None when neither phase has a log.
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
    """Return the sum of phase counts, or None when any count is unavailable.

    Parameters
    ----------
    counts : list[int | None]
        Nonnegative counts of the phases, or None for an unrecorded count.

    Returns
    -------
    int | None
        The sum, or None when any entry is None.
    """
    if any(count is None for count in counts):
        return None
    return sum(count for count in counts if count is not None)
