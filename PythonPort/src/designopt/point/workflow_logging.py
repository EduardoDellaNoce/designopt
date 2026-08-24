"""Instance-local evaluation logging for point workflows.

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
    as_points,
)


@dataclass(frozen=True, slots=True)
class ObjectiveLog(ImmutableArrayRecord):
    """Exact and flattened objective-call history.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Stored inputs.
    values : tuple[FloatArray, ...]
        Responses corresponding to the recorded samples.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[FloatArray, ...]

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
    """Callable objective logger that keeps its call history in the instance."""

    def __init__(self, objective: ObjectiveFunction) -> None:
        if not callable(objective):
            raise TypeError("objective must be callable.")
        self.objective = objective
        self._inputs: list[FloatArray] = []
        self._values: list[FloatArray] = []

    def __call__(self, points: FloatArray) -> FloatArray | float:
        """Evaluate and retain one exact call without changing its layout."""

        samples = np.asarray(points, dtype=np.float64)
        values = np.asarray(self.objective(points), dtype=np.float64)
        self._inputs.append(samples.copy())
        self._values.append(values.copy())
        return float(values) if values.ndim == 0 else values

    @property
    def history(self) -> ObjectiveLog:
        """Return immutable copies of the exact and flattened history.

        Returns
        -------
        ObjectiveLog
            Immutable tuples preserving exact input/output call boundaries;
            flattened ``samples`` and ``objectives`` remain available as properties.

        """

        return ObjectiveLog(tuple(self._inputs), tuple(self._values))

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped objective."""

        self._inputs.clear()
        self._values.clear()


@dataclass(frozen=True, slots=True)
class ConstraintLog(ImmutableArrayRecord):
    """Exact constraint-call history.

    Attributes
    ----------
    inputs : tuple[FloatArray, ...]
        Stored inputs.
    values : tuple[ConstraintValues, ...]
        Responses corresponding to the recorded samples.
    """

    inputs: tuple[FloatArray, ...]
    values: tuple[ConstraintValues, ...]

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
    """Callable, instance-local constraint logger with exact call boundaries."""

    def __init__(self, constraints: NonlinearConstraints) -> None:
        if not isinstance(constraints, NonlinearConstraints):
            raise TypeError("constraints must be NonlinearConstraints.")
        self.constraints = constraints
        self._inputs: list[FloatArray] = []
        self._values: list[ConstraintValues] = []

    def __call__(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evaluate and retain one constraint call."""

        samples = as_points(points)
        values = self.constraints.evaluate(samples)
        self._inputs.append(samples.copy())
        self._values.append(values)
        return values.inequality.copy(), values.equality.copy()

    @property
    def history(self) -> ConstraintLog:
        """Return immutable exact and flattened constraint history.

        Returns
        -------
        ConstraintLog
            Immutable tuples preserving exact input/residual call boundaries.

        """

        return ConstraintLog(tuple(self._inputs), tuple(self._values))

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped constraints."""

        self._inputs.clear()
        self._values.clear()


def _stack_history(values: tuple[FloatArray, ...]) -> FloatArray:
    """Stack logged sample-major arrays while preserving an empty history."""
    if not values:
        return np.empty((0, 0), dtype=np.float64)
    normalized = [np.asarray(value, dtype=np.float64) for value in values]
    normalized = [item.reshape(1, -1) if item.ndim < 2 else item for item in normalized]
    return np.vstack(normalized)


def _merge_objective_logs(left: object | None, right: object | None) -> ObjectiveLog | None:
    """Merge objective-evaluation logs from sequential workflow stages."""
    if not isinstance(left, ObjectiveLog):
        return right if isinstance(right, ObjectiveLog) else None
    if not isinstance(right, ObjectiveLog):
        return left
    return ObjectiveLog((*left.inputs, *right.inputs), (*left.values, *right.values))


def _merge_constraint_logs(left: object | None, right: object | None) -> ConstraintLog | None:
    """Merge constraint-evaluation logs from sequential workflow stages."""
    if not isinstance(left, ConstraintLog):
        return right if isinstance(right, ConstraintLog) else None
    if not isinstance(right, ConstraintLog):
        return left
    return ConstraintLog((*left.inputs, *right.inputs), (*left.values, *right.values))
