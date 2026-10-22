"""Check that point-optimization records store independent, read-only array snapshots.

A snapshot shares no memory with the caller's arrays and rejects writes, so later caller edits
cannot change a stored record.
Serialization converts object state into saved data; pickle is Python's object serialization
format. A restored record must keep the same protection.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.point import (
    Bounds,
    ConstraintValues,
    GaussianProcess,
    GaussianProcessPrediction,
    LinearConstraints,
    OptimizationProblem,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return the first design coordinate from a batch.

    Pickle stores a function by its importable name, so this fixture stays at module scope.
    """
    return points[:, 0]


def _arrays_in(value: object) -> list[NDArray[Any]]:
    """Collect arrays recursively from one record or immutable container."""
    if isinstance(value, np.ndarray):
        return [value]
    if isinstance(value, Mapping):
        return [array for item in value.values() for array in _arrays_in(item)]
    if isinstance(value, (tuple, list, frozenset)):
        return [array for item in value for array in _arrays_in(item)]
    if is_dataclass(value):
        return [
            array
            for record_field in fields(value)
            for array in _arrays_in(getattr(value, record_field.name))
        ]
    return []


type _RecordWithInputs = tuple[ImmutableArrayRecord, list[NDArray[Any]]]


def _bounds() -> _RecordWithInputs:
    """Return a one-variable box and its caller-owned lower and upper arrays."""
    lower, upper = np.array([0.0]), np.array([1.0])
    return Bounds(lower, upper), [lower, upper]


def _constraint_values() -> _RecordWithInputs:
    """Return one-row residual values and the caller's inequality and equality arrays."""
    inequality, equality = np.array([[0.0]]), np.array([[0.0]])
    return ConstraintValues(inequality, equality), [inequality, equality]


def _linear_constraints() -> _RecordWithInputs:
    """Return one linear inequality row and the caller's matrix and right-hand side."""
    matrix, rhs = np.array([[1.0]]), np.array([1.0])
    return LinearConstraints(1, matrix, rhs), [matrix, rhs]


def _problem() -> _RecordWithInputs:
    """Return a one-variable problem and the caller's start, lower, and upper arrays."""
    start, lower, upper = np.array([[0.25]]), np.array([0.0]), np.array([1.0])
    return OptimizationProblem(_objective, start, Bounds(lower, upper)), [start, lower, upper]


def _gaussian_process() -> _RecordWithInputs:
    """Return a two-sample Gaussian process and the caller's sample and value arrays."""
    points, values = np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
    return GaussianProcess(points, values), [points, values]


def _prediction() -> _RecordWithInputs:
    """Return a one-point surrogate prediction and the caller's mean and deviation arrays."""
    mean, deviation = np.array([0.5]), np.array([0.25])
    return GaussianProcessPrediction(mean, deviation), [mean, deviation]


@pytest.mark.parametrize(
    "build",
    [_bounds, _constraint_values, _linear_constraints, _problem, _gaussian_process, _prediction],
    ids=lambda build: build.__name__.lstrip("_"),
)
def test_records_store_independent_read_only_arrays_before_and_after_pickle(
    build: Callable[[], _RecordWithInputs],
) -> None:
    """Stored arrays reject writes and share no memory with the caller's input arrays."""
    record, caller_arrays = build()
    for stored in (record, pickle.loads(pickle.dumps(record))):
        arrays = _arrays_in(stored)
        assert arrays
        assert all(not array.flags.writeable for array in arrays)
        assert not any(
            np.shares_memory(array, caller) for array in arrays for caller in caller_arrays
        )
