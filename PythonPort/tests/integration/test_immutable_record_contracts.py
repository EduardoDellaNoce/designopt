"""Check that computational records retain independent, read-only array snapshots.

Exercise nested containers and serialization, the conversion of object state into saved data.
Check caller-owned payloads separately because their ownership remains with the caller.
Independent snapshots prevent later input changes from changing stored results.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import ConvexPolytope, Ellipsoid
from designopt.core.grid import DesignSpaceGridData
from designopt.core.io.workbooks import WorkbookModelData
from designopt.point.methods.bayesian_optimization import GaussianProcess, GaussianProcessPrediction
from designopt.point.problem import (
    Bounds,
    ConstraintValues,
    LinearConstraints,
    OptimizationProblem,
)
from designopt.sso.family.assignment_models import AssignmentScheme
from designopt.sso.family.boxes import BoxCommonality, BoxGrouping, IntervalGrouping
from designopt.sso.family.search_state import CommonDesignResult, OptimizationResult
from designopt.surrogate.gaussian_process import GaussianProcessSurrogate


def _objective(points: FloatArray) -> FloatArray:
    """Return the first design coordinate from a batch.

    Keep this callable fixture, a controlled function supplied to a test, at module scope.
    Pickle can then serialize optimization problems by referring to the function's importable name.
    Serialization converts object state into saved data; pickle is Python's object serialization
    format.
    """

    return points[:, 0]


@dataclass(frozen=True, slots=True)
class _NestedRecord(ImmutableArrayRecord):
    """Store nested snapshot (an independent saved state copy) containers and one payload that
    retains caller ownership."""

    samples: FloatArray
    payload: object
    opaque: object = field(metadata={"immutable": "opaque"})


def _arrays_in(value: object) -> list[NDArray[Any]]:
    """Collect arrays recursively from one record or immutable (cannot be changed) container."""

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


def _concrete_records() -> tuple[ImmutableArrayRecord, ...]:
    """Construct representative immutable (cannot be changed) records from geometry, mapping,
    optimization, and family
    grouping.

    Use small literal arrays to exercise each record family ownership behavior.
    """

    bounds = Bounds(np.array([0.0]), np.array([1.0]))
    assignment = AssignmentScheme((0,))
    return (
        ConvexPolytope(
            points=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            facets=np.array([[0, 1], [1, 2], [2, 0]]),
            equations=np.array([[0.0, -1.0, 0.0], [1.0, 1.0, -1.0], [-1.0, 0.0, 0.0]]),
            measure=0.5,
        ),
        Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)),
        WorkbookModelData(
            np.array([[0.25]]),
            np.array([[1.5]]),
            ("x",),
            ("measure",),
        ),
        DesignSpaceGridData(
            np.array([[0.25]]),
            np.array([[1.5]]),
            np.empty((1, 0)),
        ),
        bounds,
        ConstraintValues(np.array([[0.0]]), np.array([[0.0]])),
        LinearConstraints(1, np.array([[1.0]]), np.array([1.0])),
        OptimizationProblem(_objective, np.array([[0.25]]), bounds),
        GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0])),
        GaussianProcessPrediction(np.array([0.5]), np.array([0.25])),
        CommonDesignResult(
            True,
            np.array([0.5]),
            0.0,
            1,
            lower_bounds=np.array([0.0]),
            upper_bounds=np.array([1.0]),
            certificate={"witnesses": [np.array([0.5])]},
        ),
        OptimizationResult(np.array([0.5]), 0.0),
        IntervalGrouping(assignment, np.array([[0.0], [1.0]])),
        BoxCommonality(
            np.array([[True]]),
            np.array([[0.0]]),
            np.array([[1.0]]),
        ),
        BoxGrouping(assignment, np.array([[[0.0]], [[1.0]]])),
    )


def test_recursive_snapshots_break_aliases_and_reject_nested_mutation() -> None:
    """Verify that views, lists, mappings, and nested arrays cannot mutate a frozen record."""

    source = np.arange(6.0).reshape(3, 2)
    view = source[1:]
    payload = {"history": [view]}
    opaque = {"callback-owned": source}
    record = _NestedRecord(source, payload, opaque)

    source[:] = -1.0
    payload["history"][0][:] = -2.0  # type: ignore[index]
    np.testing.assert_allclose(record.samples, np.arange(6.0).reshape(3, 2), rtol=1e-14, atol=1e-14)
    assert isinstance(record.payload, Mapping)
    history = record.payload["history"]
    assert isinstance(history, tuple)
    nested = history[0]
    assert isinstance(nested, np.ndarray)
    np.testing.assert_allclose(nested, np.array([[2.0, 3.0], [4.0, 5.0]]), rtol=1e-14, atol=1e-14)
    assert not record.samples.flags.writeable
    assert record.samples.flags.owndata
    assert not nested.flags.writeable
    assert nested.flags.owndata
    with pytest.raises(TypeError):
        record.payload["new"] = 1  # type: ignore[index]
    with pytest.raises(ValueError):
        nested[0, 0] = 9.0
    assert record.opaque is opaque


def test_all_migrated_records_store_read_only_arrays_after_pickle() -> None:
    """Verify that concrete arrays remain owning, read-only snapshots after serialization
    (conversion of object state into saved data)."""

    records = _concrete_records()
    for record in records:
        arrays = _arrays_in(record)
        assert arrays, type(record).__name__
        assert all(not array.flags.writeable for array in arrays), type(record).__name__
        assert all(array.flags.owndata for array in arrays), type(record).__name__

    restored = pickle.loads(pickle.dumps(records))
    for record in restored:
        arrays = _arrays_in(record)
        assert arrays, type(record).__name__
        assert all(not array.flags.writeable for array in arrays), type(record).__name__
        assert all(array.flags.owndata for array in arrays), type(record).__name__


def test_explicitly_opaque_fields_retain_constructor_identity() -> None:
    """Verify that documented callback and optimizer payloads remain caller-owned objects."""

    callback_data = {"raw": np.array([1.0])}
    grid = DesignSpaceGridData(
        np.array([[0.0]]),
        np.array([[0.0]]),
        evaluation_data=callback_data,
    )
    optimizer_output = {"raw": np.array([2.0])}
    optimization = OptimizationResult(np.array([0.0]), 0.0, optimizer_output)

    assert grid.evaluation_data is callback_data
    assert optimization.output is optimizer_output


def test_native_gp_training_and_prediction_exposure_is_read_only() -> None:
    """Verify that fitted training state and returned posterior arrays reject external writes."""

    designs = np.array([[0.0], [1.0], [2.0]])
    measures = np.array([0.0, 1.0, 4.0])
    model = GaussianProcessSurrogate(
        optimize_hyperparameters=False,
        standardize=False,
    ).fit(designs, measures)
    designs[:] = -1.0
    measures[:] = -1.0

    assert model.design_samples is not None and model.measures is not None
    np.testing.assert_allclose(
        model.design_samples[:, 0], np.array([0.0, 1.0, 2.0]), rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        model.measures[:, 0], np.array([0.0, 1.0, 4.0]), rtol=1e-14, atol=1e-14
    )
    assert not model.design_samples.flags.writeable
    assert not model.measures.flags.writeable
    with pytest.raises(ValueError):
        model.design_samples[0, 0] = 10.0

    prediction = model.predict(np.array([[0.5], [1.5]]))
    assert not prediction.mean.flags.writeable
    assert prediction.standard_deviation is not None
    assert not prediction.standard_deviation.flags.writeable

    restored_prediction = pickle.loads(pickle.dumps(prediction))
    assert not restored_prediction.mean.flags.writeable
    assert restored_prediction.standard_deviation is not None
    assert not restored_prediction.standard_deviation.flags.writeable

    restored_model = pickle.loads(pickle.dumps(model))
    assert restored_model.design_samples is not None
    assert restored_model.measures is not None
    assert not restored_model.design_samples.flags.writeable
    assert not restored_model.measures.flags.writeable
    np.testing.assert_allclose(restored_model.predict([[0.5]]).mean, prediction.mean[:1])
