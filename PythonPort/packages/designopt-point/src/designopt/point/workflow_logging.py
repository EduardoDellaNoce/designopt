"""Record objective and constraint calls in separate logger instances.

Keep exact call layouts, flattened sample rows, and total evaluated row counts.
Retained-call limits discard old records without reducing counters or sharing state across nested
solver calls.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.problem import (
    ConstraintValues,
    FloatArray,
    NonlinearConstraints,
    ObjectiveFunction,
    _as_real_array,
    as_points,
)


@dataclass(frozen=True, slots=True, eq=False)
class ObjectiveLog(ImmutableArrayRecord):
    """Exact and flattened objective-call history.

    Keep input and output arrays grouped by exact callback call.
    Flattened properties concatenate rows while counts include calls removed by retention limits.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Independently retained input arrays in callback call order.
    values : tuple[FloatArray, ...]
        Responses corresponding to the recorded samples.
    number_of_evaluations : int or None
        Total objective rows, including dropped calls; ``None`` when unrecorded.
    truncated : bool
        Whether any successful call was dropped from retained history.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[FloatArray, ...]
    number_of_evaluations: int | None = None
    truncated: bool = False

    @property
    def samples(self) -> FloatArray:
        """All logged inputs concatenated with samples in rows.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_dimensions)
            Inputs from all logged calls, concatenated in call order.
        """

        return _stack_history(self.inputs)

    @property
    def objectives(self) -> FloatArray:
        """All logged objective outputs concatenated with samples in rows.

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

    Record successful real-valued objective calls without changing their input or output layout.
    Separate logger instances keep nested solver histories independent.

    Inputs obey :func:`as_points`; the callback keeps its original vector or
    input layout with one sample per row. Output layout and finiteness are validated by the
    consuming evaluator, while this boundary rejects complex and nonnumeric
    values before any conversion. Scalar outputs remain scalar.
    """

    def __init__(self, objective: ObjectiveFunction, *, history_limit: int | None = None) -> None:
        """Wrap an objective with an optional retained-call cap.

        Store the objective callback and an optional positive latest-call cap.
        None retains all calls, while counts continue after old records are discarded.

        ``history_limit`` keeps the most recent calls; ``None`` retains all.
        Actual evaluated-row counts remain available after records are dropped.
        """
        if not callable(objective):
            raise TypeError("objective must be callable.")
        _validate_history_limit(history_limit)
        self.objective = objective
        self.history_limit = history_limit
        self._number_of_evaluations = 0
        self._truncated = False
        self._inputs: list[FloatArray] = []
        self._values: list[FloatArray] = []

    def __call__(self, points: FloatArray) -> FloatArray | float:
        """Evaluate and retain one exact call without changing its layout.

        Invoke the callback with the original input layout, validate real output, and copy both
        arrays into history.
        Increment evaluated row counts and discard the oldest retained call when the cap is
        exceeded.
        """

        sample_count = as_points(points).shape[0]
        samples = _as_real_array(points, name="points")
        values = _as_real_array(self.objective(points), name="objective")
        self._inputs.append(samples.copy())
        self._values.append(values.copy())
        self._number_of_evaluations += sample_count
        if self.history_limit is not None and len(self._inputs) > self.history_limit:
            del self._inputs[0]
            del self._values[0]
            self._truncated = True
        return float(values) if values.ndim == 0 else values

    @property
    def history(self) -> ObjectiveLog:
        """Return read-only copies of the exact and flattened history.

        Return a read-only record of retained exact calls and the total evaluated row count.
        Copied array storage prevents later logger changes from altering an earlier returned log.

        A tuple keeps its entry references fixed.
        Independent array copies also protect numeric values from later changes to the logger.
        These retained arrays and fixed tuple entries form an immutable snapshot.

        Returns
        -------
        ObjectiveLog
            Tuples whose entries cannot be reassigned preserving exact input/output call boundaries;
            flattened ``samples`` and ``objectives`` remain available as properties.
        """

        return ObjectiveLog(
            tuple(self._inputs), tuple(self._values), self._number_of_evaluations, self._truncated
        )

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped objective.

        Remove retained input and output arrays and reset counts and truncation state.
        Keep the callback and retention setting so the same logger can start a new history.
        """

        self._inputs.clear()
        self._values.clear()
        self._number_of_evaluations = 0
        self._truncated = False


@dataclass(frozen=True, slots=True, eq=False)
class ConstraintLog(ImmutableArrayRecord):
    """Exact constraint-call history.

    Keep exact constraint calls with their normalized residual records.
    Flattened properties preserve row alignment across retained call boundaries.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Independently retained input arrays in callback call order.
    values : tuple[ConstraintValues, ...]
        Responses corresponding to the recorded samples.
    number_of_evaluations : int or None
        Total boundary rows, including dropped calls; ``None`` when unrecorded.
    truncated : bool
        Whether any successful call was dropped from retained history.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[ConstraintValues, ...]
    number_of_evaluations: int | None = None
    truncated: bool = False

    @property
    def samples(self) -> FloatArray:
        """All logged inputs concatenated with samples in rows.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_dimensions)
            Constraint inputs concatenated in call order.
        """

        return _stack_history(self.inputs)

    @property
    def inequality(self) -> FloatArray:
        """All logged inequality residuals concatenated by call.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_inequalities)
            Logged inequality residuals concatenated in call order.
        """

        return _stack_history(tuple(item.inequality for item in self.values))

    @property
    def equality(self) -> FloatArray:
        """All logged equality residuals concatenated by call.

        Returns
        -------
        ndarray of shape (n_logged_samples, n_equalities)
            Logged equality residuals concatenated in call order.
        """

        return _stack_history(tuple(item.equality for item in self.values))


class ConstraintLogger:
    """Callable, instance-local constraint logger with exact call boundaries.

    Evaluate nonlinear constraints and retain their design rows and residual records per call.
    Separate state provides independent histories for nested or sequential solver calls.
    """

    def __init__(
        self, constraints: NonlinearConstraints, *, history_limit: int | None = None
    ) -> None:
        """Wrap constraints with optional newest-call retention and full row counts.

        Store the nonlinear constraint provider and optional positive latest-call cap.
        Counters measure all successful rows even when older records are removed.
        """
        if not isinstance(constraints, NonlinearConstraints):
            raise TypeError("constraints must be NonlinearConstraints.")
        _validate_history_limit(history_limit)
        self.constraints = constraints
        self.history_limit = history_limit
        self._number_of_evaluations = 0
        self._truncated = False
        self._inputs: list[FloatArray] = []
        self._values: list[ConstraintValues] = []

    def __call__(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evaluate and retain one constraint call.

        Normalize design rows, evaluate both constraint groups, and retain a copied design array and
        residual record.
        Return copied residual arrays so caller changes cannot alter retained values.
        """

        samples = as_points(points)
        values = self.constraints.evaluate(samples)
        self._inputs.append(samples.copy())
        self._values.append(values)
        self._number_of_evaluations += samples.shape[0]
        if self.history_limit is not None and len(self._inputs) > self.history_limit:
            del self._inputs[0]
            del self._values[0]
            self._truncated = True
        return values.inequality.copy(), values.equality.copy()

    @property
    def history(self) -> ConstraintLog:
        """Return read-only exact and flattened constraint history.

        Return the retained exact calls, total evaluated row count, and truncation flag as an
        read-only log.
        The independent record preserves evidence after the logger changes.

        A tuple keeps its entry references fixed.
        Independent residual copies protect numeric evidence from later changes to the logger.
        These retained arrays and fixed tuple entries form an immutable snapshot.

        Returns
        -------
        ConstraintLog
            Tuples whose entries cannot be reassigned preserving exact input/residual call
            boundaries.
        """

        return ConstraintLog(
            tuple(self._inputs), tuple(self._values), self._number_of_evaluations, self._truncated
        )

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped constraints.

        Remove retained calls and reset counts and truncation state while keeping the constraint
        provider.
        The cleared state starts a new independent history with the same configuration.
        """

        self._inputs.clear()
        self._values.clear()
        self._number_of_evaluations = 0
        self._truncated = False


def _validate_history_limit(value: int | None) -> None:
    """Validate an optional positive retained-call budget.

    Require None or a positive nonboolean integer retained-call cap.
    Logger caps preserve at least one call when a finite cap is supplied.
    """
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError("history_limit must be a positive integer or None")


def _stack_history(values: tuple[FloatArray, ...]) -> FloatArray:
    """Stack logged array with one sample per rows while preserving an empty history.

    Convert retained arrays to rows and concatenate them in call order.
    Return a (0,0) matrix for an empty history because no sample count or output-column count is
    available.
    """
    if not values:
        return np.empty((0, 0), dtype=np.float64)
    normalized = [np.asarray(value, dtype=np.float64) for value in values]
    normalized = [item.reshape(1, -1) if item.ndim < 2 else item for item in normalized]
    return np.vstack(normalized)


def _merge_objective_logs(
    left: object | None, right: object | None, *, history_limit: int | None = None
) -> ObjectiveLog | None:
    """Merge sequential objective logs under one final retained-call cap.

    Concatenate available phase objective logs, sum known counts, and apply one final latest-call
    cap.
    If any available count is None, preserve the combined count as unavailable.
    """
    _validate_history_limit(history_limit)
    logs = [log for log in (left, right) if isinstance(log, ObjectiveLog)]
    if not logs:
        return None
    inputs = tuple(value for log in logs for value in log.inputs)
    values = tuple(value for log in logs for value in log.values)
    counts = [log.number_of_evaluations for log in logs]
    number = (
        None
        if any(count is None for count in counts)
        else sum(count for count in counts if count is not None)
    )
    truncated = any(log.truncated for log in logs)
    if history_limit is not None and len(inputs) > history_limit:
        inputs, values = inputs[-history_limit:], values[-history_limit:]
        truncated = True
    return ObjectiveLog(
        inputs,
        values,
        number,
        truncated,
    )


def _merge_constraint_logs(
    left: object | None, right: object | None, *, history_limit: int | None = None
) -> ConstraintLog | None:
    """Merge sequential constraint logs under one final retained-call cap.

    Concatenate available phase constraint logs, sum known counts, and apply one final latest-call
    cap.
    Retain truncation evidence from either phase or from the final merge cap.
    """
    _validate_history_limit(history_limit)
    logs = [log for log in (left, right) if isinstance(log, ConstraintLog)]
    if not logs:
        return None
    inputs = tuple(value for log in logs for value in log.inputs)
    values = tuple(value for log in logs for value in log.values)
    counts = [log.number_of_evaluations for log in logs]
    number = (
        None
        if any(count is None for count in counts)
        else sum(count for count in counts if count is not None)
    )
    truncated = any(log.truncated for log in logs)
    if history_limit is not None and len(inputs) > history_limit:
        inputs, values = inputs[-history_limit:], values[-history_limit:]
        truncated = True
    return ConstraintLog(
        inputs,
        values,
        number,
        truncated,
    )
