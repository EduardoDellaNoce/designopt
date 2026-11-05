# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check real and integer array validation and immutable value records.

Array validators convert raw input once at a public boundary. Value records own read-only
snapshots and compare by content.
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import ArrayLike

from designoptpy.core import MappingResult, snapshot_value
from designoptpy.core.arrays import (
    ImmutableArrayRecord,
    as_float_array,
    as_integer_array,
    as_samples,
    as_vector,
)
from designoptpy.core.geometry import Box


@pytest.mark.parametrize("value", [1 + 2j, 1 + 0j, np.complex128(1 + 2j), np.complex128(1)])
def test_real_array_validators_reject_complex_object_entries(
    value: complex | np.complex128,
) -> None:
    """Check real array validators reject complex object entries.

    Parameters
    ----------
    value : complex | numpy.complex128
        Raw input value supplied by the stated valid or invalid parameterized case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Complex values remain outside the real domain even when their imaginary part is zero.

    Regression: Real validators must reject complex object entries before casting.
    """
    samples = np.array([[2, value]], dtype=object)
    with pytest.raises(ValueError, match="response"):
        as_float_array(samples, name="response", ndim=2)
    with pytest.raises(ValueError, match="design"):
        as_samples(samples, name="design", finite=False)
    with pytest.raises(ValueError, match="step"):
        as_vector(samples[0], name="step", finite=False)


def test_real_object_array_conversion_preserves_values_and_rank() -> None:
    """Check real object array conversion preserves values and rank.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    A 2-by-2 real object array converts unchanged, but a rank-one array cannot satisfy ndim=2.

    Regression: Real object arrays must retain values and obey their declared rank.
    """
    result = as_float_array(np.array([[1, 2.5], [-3, 0]], dtype=object), name="response", ndim=2)
    assert_allclose(result, [[1, 2.5], [-3, 0]], atol=1e-14)
    with pytest.raises(ValueError, match="response"):
        as_float_array(np.array([1, 2.5], dtype=object), name="response", ndim=2)


def test_nan_and_infinity_markers_are_accepted_only_when_the_caller_allows_them() -> None:
    """Check NaN and infinity markers are accepted only when the caller allows them.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The permissive path preserves NaN and signed infinities; the finite path rejects the same data.

    Regression: Nonfinite array markers must be accepted only under the caller's explicit policy.
    """
    samples = np.array([[np.nan, np.inf, -np.inf]], dtype=object)
    result = as_samples(samples, name="limits", finite=False)
    assert np.isnan(result[0, 0])
    assert np.isposinf(result[0, 1])
    assert np.isneginf(result[0, 2])
    with pytest.raises(ValueError, match="limits"):
        as_samples(samples, name="limits", finite=True)


def test_integer_validator_checks_storage_range_before_cast() -> None:
    """Check integer validator checks storage range before cast.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    The value 2**63 is one above the int64 maximum and cannot wrap into a negative index.

    Regression: Integer validation must reject range overflow before a narrowing cast.
    """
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
    value: ArrayLike, options: dict[str, int]
) -> None:
    """Check integer validator rejects raw values outside declared contract.

    Parameters
    ----------
    value : ArrayLike
        Raw input value supplied by the stated valid or invalid parameterized case.
    options : dict[str, int]
        Parameterized option mapping or control value for the stated validation case.

    Returns
    -------
    None
        No value.

    Notes
    -----
    String, Boolean, nonfinite, fractional, and complex values are invalid. Rank and explicit
    minimum and maximum bounds apply before returning indices.

    Regression: Integer validation must reject raw type, rank, range, and integrality violations.
    """
    with pytest.raises(ValueError, match="indices"):
        as_integer_array(value, name="indices", **options)


def test_value_record_equality_compares_shape_content_and_opaque_identity() -> None:
    """Check value record equality compares shape content and opaque identity.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Equal independent bounds compare equal. Changed bounds or dimensions differ. Borrowed metadata
    compares by identity, so equal separate dictionaries differ.

    Regression: Value-record equality must retain shape, contents, and opaque-field identity rules.
    """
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
    """Store an owned snapshot of a controlled nested payload.

    Parameters
    ----------
    payload : object
        Nested arrays, mappings, sequences, sets, or scalar leaves to snapshot.

    Notes
    -----
    Matching NaN markers compare equal at matching positions. Nested mutable values become
    independent immutable snapshots, including after serialization.
    """

    payload: object


def test_value_record_equality_matches_unavailable_nan_markers_exactly() -> None:
    """Check value record equality matches unavailable NaN markers exactly.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Matching unavailable markers are equal, but changing another value or moving the NaN changes the
    record.

    Regression: NaN snapshot markers must compare by position without hiding other content changes.
    """
    assert NestedEvidence({"factor": float("nan"), "values": np.array([np.nan, 2.0])}) == (
        NestedEvidence({"factor": float("nan"), "values": np.array([np.nan, 2.0])})
    )
    assert NestedEvidence(np.array([np.nan, 2.0])) != NestedEvidence(np.array([np.nan, 3.0]))
    assert NestedEvidence(np.array([np.nan, 2.0])) != NestedEvidence(np.array([2.0, np.nan]))


def test_recursive_snapshot_owns_nested_containers_and_object_array_values() -> None:
    """Check recursive snapshot owns nested containers and object array values.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Mutating caller lists and arrays must not reach the snapshot. Restored nested arrays remain
    read-only, including objects stored inside structured fields.

    Regression: Recursive snapshots must own nested object-array and structured-array payloads.
    """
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
