# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check real and integer array validation, index conversion, and immutable value records."""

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
    IndexBaseDirection,
    as_float_array,
    as_integer_array,
    as_samples,
    as_vector,
    convert_index_base,
)
from designoptpy.core.geometry import Box


@pytest.mark.parametrize("value", [1 + 2j, 1 + 0j, np.complex128(1 + 2j), np.complex128(1)])
def test_real_array_validators_reject_complex_object_entries(
    value: complex | np.complex128,
) -> None:
    """Real array validators reject complex object entries, also with a zero imaginary part."""
    samples = np.array([[2, value]], dtype=object)
    with pytest.raises(ValueError, match="response"):
        as_float_array(samples, name="response", ndim=2)
    with pytest.raises(ValueError, match="design"):
        as_samples(samples, name="design", finite=False)
    with pytest.raises(ValueError, match="step"):
        as_vector(samples[0], name="step", finite=False)


def test_real_object_array_conversion_preserves_values_and_rank() -> None:
    """Real object arrays convert with unchanged values and must match the declared rank."""
    result = as_float_array(np.array([[1, 2.5], [-3, 0]], dtype=object), name="response", ndim=2)
    assert_allclose(result, [[1, 2.5], [-3, 0]], atol=1e-14)
    with pytest.raises(ValueError, match="response"):
        as_float_array(np.array([1, 2.5], dtype=object), name="response", ndim=2)


def test_nan_and_infinity_markers_are_accepted_only_when_the_caller_allows_them() -> None:
    """NaN and infinity markers pass only when the caller allows nonfinite values."""
    samples = np.array([[np.nan, np.inf, -np.inf]], dtype=object)
    result = as_samples(samples, name="limits", finite=False)
    assert np.isnan(result[0, 0])
    assert np.isposinf(result[0, 1])
    assert np.isneginf(result[0, 2])
    with pytest.raises(ValueError, match="limits"):
        as_samples(samples, name="limits", finite=True)


def test_integer_validator_checks_storage_range_before_cast() -> None:
    """Integer validation rejects int64 overflow before a narrowing cast can wrap it."""
    with pytest.raises(ValueError, match="indices"):
        # 2**63 is one above the int64 maximum; a cast would wrap it to a negative index.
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
    """Integer validation rejects raw values of the wrong type, rank, range, or integrality."""
    with pytest.raises(ValueError, match="indices"):
        as_integer_array(value, name="indices", **options)


def test_value_record_equality_compares_shape_content_and_opaque_identity() -> None:
    """Value records compare shape and content by value and opaque metadata by identity."""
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
    """Store an owned snapshot of a nested payload for equality and ownership checks."""

    payload: object


def test_value_record_equality_matches_unavailable_nan_markers_exactly() -> None:
    """Value-record equality matches NaN markers by position and still sees other changes."""
    assert NestedEvidence({"factor": float("nan"), "values": np.array([np.nan, 2.0])}) == (
        NestedEvidence({"factor": float("nan"), "values": np.array([np.nan, 2.0])})
    )
    assert NestedEvidence(np.array([np.nan, 2.0])) != NestedEvidence(np.array([np.nan, 3.0]))
    assert NestedEvidence(np.array([np.nan, 2.0])) != NestedEvidence(np.array([2.0, np.nan]))


def test_recursive_snapshot_owns_nested_containers_and_object_array_values() -> None:
    """Recursive snapshots own nested containers, object arrays, and structured object fields."""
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


_U = np.nan  # an unavailable destination position
# Selects the full positions 0, 2, and 4; the full position 1 has no subset position.
_FIVE = [True, False, True, False, True]
# Selects the full positions 0, 2, 4, 7, and 8. The subset positions [3, 2, 0, 1, 4]
# sort the negative values ascending, so they map to [7, 4, 0, 2, 8] in that order.
_NEGATIVE = np.array([-4, 1, -2, 6, -5, 2, 8, -9, -1, 2, 3]) < 0


@pytest.mark.parametrize(
    ("is_in_subset", "index_query", "direction", "positions", "mask"),
    [
        (_FIVE, [[0], [2]], "subset-to-full", [[0], [4]], [[1], [0], [0], [0], [1]]),
        (_FIVE, [[0], [1], [4]], "full-to-subset", [[0], [_U], [2]], [[1], [0], [1]]),
        (
            _NEGATIVE,
            [[3], [2], [0], [1], [4]],
            "subset-to-full",
            [[7], [4], [0], [2], [8]],
            [[1], [0], [1], [0], [1], [0], [0], [1], [1], [0], [0]],
        ),
        (_NEGATIVE, [[2]], "full-to-subset", [[1]], [[0], [1], [0], [0], [0]]),
        (_FIVE, [[0, 2]], "subset-to-full", [[0, 4]], [[1, 0], [0, 0], [0, 0], [0, 0], [0, 1]]),
        # An empty subset makes every full position unavailable and has no mask rows.
        ([False, False], [[0], [1]], "full-to-subset", [[_U], [_U]], np.zeros((0, 1))),
        (
            _FIVE,
            [[True], [True], [False], [False], [True]],
            "full-to-subset",
            [[0], [_U], [2]],
            [[1], [0], [1]],
        ),
        (_FIVE, [0, 2], "subset-to-full", [0, 4], [1, 0, 0, 0, 1]),
        (
            _NEGATIVE,
            [3, 2, 0, 1, 4],
            "subset-to-full",
            [7, 4, 0, 2, 8],
            [1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0],
        ),
    ],
    ids=[
        "subset-to-full",
        "full-to-subset-outside",
        "sorted-subset-order",
        "full-position-of-a-negative-value",
        "one-row-of-two-queries",
        "empty-subset",
        "boolean-full-query",
        "one-dimensional",
        "one-dimensional-sorted-subset-order",
    ],
)
def test_index_conversion_maps_both_directions_and_marks_outside_positions(
    is_in_subset: ArrayLike,
    index_query: ArrayLike,
    direction: str,
    positions: ArrayLike,
    mask: ArrayLike,
) -> None:
    """Index conversion keeps order and repetitions and marks positions outside the subset."""
    converted, destination_mask = convert_index_base(is_in_subset, index_query, direction)
    assert converted.dtype == np.float64
    assert_array_equal(converted, positions)
    assert destination_mask.dtype == np.bool_
    assert_array_equal(destination_mask, np.asarray(mask, dtype=np.bool_))


def test_boolean_index_queries_pad_shorter_columns() -> None:
    """Boolean query columns pad to the longest column with unavailable entries."""
    # The subset holds the full positions 0, 2, and 3. The columns select the subset
    # positions {0, 1}, {0}, and none, so the longest column has two positions.
    positions, mask = convert_index_base(
        [True, False, True, True],
        [[True, True, False], [True, False, False], [False, False, False]],
        IndexBaseDirection.SUBSET_TO_FULL,
    )
    assert_array_equal(positions, [[0, 0, _U], [2, _U, _U]])
    assert_array_equal(
        mask,
        [[True, True, False], [False, False, False], [True, False, False], [False, False, False]],
    )


@pytest.mark.parametrize(
    ("is_in_subset", "index_query", "direction", "error", "token"),
    [
        # A matrix mask has no unique reading order; a numeric mask is not a selection.
        ([[True, False], [False, True]], [[0]], "subset-to-full", ValueError, "is_in_subset"),
        ([1, 0, 1], [[0]], "subset-to-full", ValueError, "is_in_subset"),
        (np.zeros(0, dtype=bool), [[0]], "subset-to-full", ValueError, "is_in_subset"),
        # The _FIVE subset has three entries: position 3 and a two-row query do not fit.
        (_FIVE, [[3]], "subset-to-full", ValueError, "outside the source list"),
        (_FIVE, [[True], [False]], "subset-to-full", ValueError, "3 rows"),
        # The choice-name rule keeps spaces, so this text names no direction.
        (_FIVE, [[0]], "subset to full", ValueError, "direction"),
        (_FIVE, [[0]], 1.0, TypeError, "direction"),
    ],
    ids=[
        "matrix-mask",
        "numeric-mask",
        "empty-mask",
        "position-outside",
        "boolean-row-count",
        "direction-with-spaces",
        "float-direction",
    ],
)
def test_index_conversion_rejects_invalid_masks_queries_and_directions(
    is_in_subset: ArrayLike,
    index_query: ArrayLike,
    direction: str | float,
    error: type[Exception],
    token: str,
) -> None:
    """Index conversion rejects ambiguous masks, queries that do not fit, and unknown directions."""
    with pytest.raises(error, match=token):
        convert_index_base(is_in_subset, index_query, direction)  # type: ignore[arg-type]
