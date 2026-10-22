"""Check real and integer array validation and immutable value records.

Array validators convert raw input once at a public boundary. Value records own read-only
snapshots and compare by content.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import MappingResult, snapshot_value
from designopt.core.arrays import (
    ImmutableArrayRecord,
    as_float_array,
    as_integer_array,
    as_samples,
    as_vector,
)
from designopt.core.geometry import Box


@pytest.mark.parametrize("value", [1 + 2j, 1 + 0j, np.complex128(1 + 2j), np.complex128(1)])
def test_real_array_validators_reject_complex_object_entries(value: object) -> None:
    samples = np.array([[2, value]], dtype=object)
    with pytest.raises(ValueError, match="response"):
        as_float_array(samples, name="response", ndim=2)
    with pytest.raises(ValueError, match="design"):
        as_samples(samples, name="design", finite=False)
    with pytest.raises(ValueError, match="step"):
        as_vector(samples[0], name="step", finite=False)


def test_real_object_array_conversion_preserves_values_and_rank() -> None:
    result = as_float_array(np.array([[1, 2.5], [-3, 0]], dtype=object), name="response", ndim=2)
    assert_allclose(result, [[1, 2.5], [-3, 0]], atol=1e-14)
    with pytest.raises(ValueError, match="response"):
        as_float_array(np.array([1, 2.5], dtype=object), name="response", ndim=2)


def test_nan_and_infinity_markers_are_accepted_only_when_the_caller_allows_them() -> None:
    samples = np.array([[np.nan, np.inf, -np.inf]], dtype=object)
    result = as_samples(samples, name="limits", finite=False)
    assert np.isnan(result[0, 0])
    assert np.isposinf(result[0, 1])
    assert np.isneginf(result[0, 2])
    with pytest.raises(ValueError, match="limits"):
        as_samples(samples, name="limits", finite=True)


def test_integer_validator_checks_storage_range_before_cast() -> None:
    """The value 2**63 is one above the int64 maximum and cannot wrap into a negative index."""
    with pytest.raises(ValueError, match="indices"):
        as_integer_array(np.array([2**63], dtype=np.uint64), name="indices")
    with pytest.raises(ValueError, match="indices"):
        as_integer_array([float(2**63)], name="indices")
    assert_array_equal(as_integer_array([0.0, 2.0], name="indices", minimum=0), [0, 2])
    assert_array_equal(
        as_integer_array(np.array([np.iinfo(np.int64).max]), name="indices"),
        [np.iinfo(np.int64).max],
    )


@pytest.mark.parametrize(
    ("value", "options"),
    [
        (["1"], {}),
        ([False], {}),
        ([np.nan], {}),
        ([0.1], {}),
        ([1 + 0j], {}),
        ([[1]], {"ndim": 1}),
        ([-1], {"minimum": 0}),
        ([2], {"maximum": 1}),
        ([-float(2**64)], {}),
    ],
)
def test_integer_validator_rejects_raw_values_outside_declared_contract(
    value: object, options: dict[str, int]
) -> None:
    with pytest.raises(ValueError, match="indices"):
        as_integer_array(value, name="indices", **options)


def test_value_record_equality_compares_shape_content_and_opaque_identity() -> None:
    assert Box([0.0, 1.0], [2.0, 3.0]) == Box([0.0, 1.0], [2.0, 3.0])
    assert Box([0.0, 1.0], [2.0, 3.0]) != Box([0.0, 1.0], [2.0, 4.0])
    assert Box([0.0], [2.0]) != Box([0.0, 0.0], [2.0, 2.0])
    metadata = {"value": 1}
    assert MappingResult([[2.0]], metadata=metadata) == MappingResult([[2.0]], metadata=metadata)
    # Metadata is borrowed by identity, so an equal but separate dictionary differs.
    assert MappingResult([[2.0]], metadata=metadata) != MappingResult(
        [[2.0]], metadata={"value": 1}
    )


@dataclass(frozen=True, slots=True, eq=False)
class NestedEvidence(ImmutableArrayRecord):
    payload: object


def test_value_record_equality_matches_unavailable_nan_markers_exactly() -> None:
    assert NestedEvidence({"factor": float("nan"), "values": np.array([np.nan, 2.0])}) == (
        NestedEvidence({"factor": float("nan"), "values": np.array([np.nan, 2.0])})
    )
    assert NestedEvidence(np.array([np.nan, 2.0])) != NestedEvidence(np.array([np.nan, 3.0]))
    assert NestedEvidence(np.array([np.nan, 2.0])) != NestedEvidence(np.array([2.0, np.nan]))


def test_recursive_snapshot_owns_nested_containers_and_object_array_values() -> None:
    source = {"items": [np.array([1.0, 2.0])], "flags": {"ready"}}
    record = NestedEvidence(source)
    source["items"][0][0] = 7.0
    restored = pickle.loads(pickle.dumps(record))
    assert restored == NestedEvidence({"items": [np.array([1.0, 2.0])], "flags": {"ready"}})
    assert isinstance(restored.payload, Mapping)
    items = restored.payload["items"]
    with pytest.raises(ValueError):
        items[0][0] = 5.0
    object_array = np.empty(1, dtype=object)
    object_array[0] = [3.0]
    frozen = snapshot_value(object_array)
    object_array[0].append(4.0)
    assert_allclose(frozen[0], [3.0], atol=1e-12)
    # A structured element is a numpy.void record; its object field must be copied too.
    structured = np.zeros(1, dtype=[("payload", object), ("value", np.float64)])
    structured[0]["payload"] = [5.0]
    frozen_structured = snapshot_value(structured)
    structured[0]["payload"].append(6.0)
    assert isinstance(frozen_structured, np.ndarray)
    assert_allclose(frozen_structured[0]["payload"], [5.0], atol=1e-12)
