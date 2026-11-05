# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that point-optimization records store independent, read-only array snapshots.

A snapshot shares no memory with the caller's arrays and rejects writes, so later caller edits
cannot change a stored record.
Serialization converts object state into saved data; pickle is Python's object serialization
format. A restored record must keep the same protection.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.point import (
    Bounds,
    ConstraintValues,
    GaussianProcess,
    GaussianProcessPrediction,
    LinearConstraints,
    OptimizationProblem,
)


def _objective(points: FloatArray) -> FloatArray:
    """Return the first design coordinate from a batch.

    Parameters
    ----------
    points : FloatArray
        Sample-major numerical design rows with the width required by the controlled model.

    Returns
    -------
    FloatArray
        Numerical result ``points[:, 0]``.

    Notes
    -----
    Pickle stores a function by its importable name, so this fixture stays at module scope.
    """
    return points[:, 0]


def _arrays_in(value: object) -> list[NDArray[np.generic]]:
    """Collect arrays recursively from one record or immutable container.

    Parameters
    ----------
    value : object
        Record field or nested container, including scalar leaves that contain no arrays.

    Returns
    -------
    list[NDArray[np.generic]]
        Arrays found recursively in record fields, mappings, and immutable or sequence
        containers.

    Notes
    -----
    Dataclass fields and nested container elements can hold arrays of several dtypes. Scalar
    leaves contribute no arrays.
    """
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


type _RecordWithInputs = tuple[ImmutableArrayRecord, list[NDArray[np.generic]]]


def _bounds() -> _RecordWithInputs:
    """Return a one-variable box and its caller-owned lower and upper arrays.

    No explicit inputs.

    Returns
    -------
    _RecordWithInputs
        Constructed immutable record and the caller-owned numerical arrays supplied to its
        constructor.

    Notes
    -----
    The literal [0, 1] box uses separate caller-owned endpoint arrays so aliasing can be
    detected.
    """
    lower, upper = np.array([0.0]), np.array([1.0])
    return Bounds(lower, upper), [lower, upper]


def _constraint_values() -> _RecordWithInputs:
    """Return one-row residual values and the caller's inequality and equality arrays.

    No explicit inputs.

    Returns
    -------
    _RecordWithInputs
        Constructed immutable record and the caller-owned numerical arrays supplied to its
        constructor.

    Notes
    -----
    One inequality and one equality row both contain zero; their independent caller arrays
    expose snapshot ownership.
    """
    inequality, equality = np.array([[0.0]]), np.array([[0.0]])
    return ConstraintValues(inequality, equality), [inequality, equality]


def _linear_constraints() -> _RecordWithInputs:
    """Return one linear inequality row and the caller's matrix and right-hand side.

    No explicit inputs.

    Returns
    -------
    _RecordWithInputs
        Constructed immutable record and the caller-owned numerical arrays supplied to its
        constructor.

    Notes
    -----
    The row x <= 1 has a one-by-one coefficient matrix and one right-hand side, both
    supplied by the caller.
    """
    matrix, rhs = np.array([[1.0]]), np.array([1.0])
    return LinearConstraints(1, matrix, rhs), [matrix, rhs]


def _problem() -> _RecordWithInputs:
    """Return a one-variable problem and the caller's start, lower, and upper arrays.

    No explicit inputs.

    Returns
    -------
    _RecordWithInputs
        Constructed immutable record and the caller-owned numerical arrays supplied to its
        constructor.

    Notes
    -----
    The scalar problem starts at 0.25 inside [0, 1]; a module-level objective keeps the
    fixture pickleable.
    """
    start, lower, upper = np.array([[0.25]]), np.array([0.0]), np.array([1.0])
    return OptimizationProblem(_objective, start, Bounds(lower, upper)), [start, lower, upper]


def _gaussian_process() -> _RecordWithInputs:
    """Return a two-sample Gaussian process and the caller's sample and value arrays.

    No explicit inputs.

    Returns
    -------
    _RecordWithInputs
        Constructed immutable record and the caller-owned numerical arrays supplied to its
        constructor.

    Notes
    -----
    Two scalar observations (0, 0) and (1, 1) supply separate training-point and training-
    value arrays.
    """
    points, values = np.array([[0.0], [1.0]]), np.array([0.0, 1.0])
    return GaussianProcess(points, values), [points, values]


def _prediction() -> _RecordWithInputs:
    """Return a one-point surrogate prediction and the caller's mean and deviation arrays.

    No explicit inputs.

    Returns
    -------
    _RecordWithInputs
        Constructed immutable record and the caller-owned numerical arrays supplied to its
        constructor.

    Notes
    -----
    One mean 0.5 and one standard deviation 0.25 supply distinct caller arrays for
    prediction ownership checks.
    """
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
    """Stored arrays reject writes and share no memory with the caller's input arrays.

    Regression: Record construction and pickle restoration must preserve independent read-only array
    storage.

    Parameters
    ----------
    build : Callable[[], _RecordWithInputs]
        Factory returning an immutable record and the caller arrays used to construct it.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Copying removes caller aliases; immutable reconstruction restores write protection after
    serialization.
    """
    record, caller_arrays = build()
    for stored in (record, pickle.loads(pickle.dumps(record))):
        arrays = _arrays_in(stored)
        assert arrays
        assert all(not array.flags.writeable for array in arrays)
        assert not any(
            np.shares_memory(array, caller) for array in arrays for caller in caller_arrays
        )
