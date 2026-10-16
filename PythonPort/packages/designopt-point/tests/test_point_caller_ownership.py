"""Check that point-optimization records store independent, read-only array snapshots.

A snapshot owns its data and rejects writes, so later caller edits cannot change a stored record.
Serialization converts object state into saved data; pickle is Python's object serialization
format. A restored record must keep the same protection.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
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


@pytest.mark.parametrize(
    "record",
    [
        Bounds(np.array([0.0]), np.array([1.0])),
        ConstraintValues(np.array([[0.0]]), np.array([[0.0]])),
        LinearConstraints(1, np.array([[1.0]]), np.array([1.0])),
        OptimizationProblem(
            _objective, np.array([[0.25]]), Bounds(np.array([0.0]), np.array([1.0]))
        ),
        GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0])),
        GaussianProcessPrediction(np.array([0.5]), np.array([0.25])),
    ],
    ids=lambda record: type(record).__name__,
)
def test_records_store_owning_read_only_arrays_before_and_after_pickle(
    record: ImmutableArrayRecord,
) -> None:
    for stored in (record, pickle.loads(pickle.dumps(record))):
        arrays = _arrays_in(stored)
        assert arrays
        assert all(not array.flags.writeable for array in arrays)
        assert all(array.flags.owndata for array in arrays)
