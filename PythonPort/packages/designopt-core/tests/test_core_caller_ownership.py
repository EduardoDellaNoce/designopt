"""Check that records and operations leave caller-owned arrays, payloads, and streams unchanged.

A record stores an independent, read-only snapshot of each array it receives. Later caller edits
therefore cannot change a stored result. A field marked opaque keeps the caller's object, because
the caller owns that payload. Serialization converts object state into saved data; pickle is
Python's object serialization format.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import logging
import pickle
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.evaluation import measure_to_deficit
from designopt.core.geometry import ConvexPolytope, Ellipsoid
from designopt.core.grid import DesignSpaceGridData
from designopt.core.io import RunArchive, WorkbookModelData


@dataclass(frozen=True, slots=True)
class _NestedRecord(ImmutableArrayRecord):
    """Store nested snapshot containers and one payload that retains caller ownership."""

    samples: FloatArray
    payload: object
    opaque: object = field(metadata={"immutable": "opaque"})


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


def test_recursive_snapshots_break_aliases_and_reject_nested_mutation() -> None:
    """Verify that views, lists, mappings, and nested arrays cannot mutate a frozen record."""
    source = np.arange(6.0).reshape(3, 2)
    view = source[1:]
    payload = {"history": [view]}
    opaque = {"callback-owned": source}
    record = _NestedRecord(source, payload, opaque)

    source[:] = -1.0
    payload["history"][0][:] = -2.0
    assert_allclose(record.samples, np.arange(6.0).reshape(3, 2), rtol=1e-14, atol=1e-14)
    assert isinstance(record.payload, Mapping)
    history = record.payload["history"]
    assert isinstance(history, tuple)
    nested = history[0]
    assert isinstance(nested, np.ndarray)
    assert_allclose(nested, np.array([[2.0, 3.0], [4.0, 5.0]]), rtol=1e-14, atol=1e-14)
    assert not record.samples.flags.writeable
    assert not np.shares_memory(record.samples, source)
    assert not nested.flags.writeable
    assert not np.shares_memory(nested, source)
    with pytest.raises(TypeError):
        record.payload["new"] = 1  # type: ignore[index]
    with pytest.raises(ValueError):
        nested[0, 0] = 9.0
    assert record.opaque is opaque


@pytest.mark.parametrize(
    ("record_type", "array_fields", "other_fields"),
    [
        (
            ConvexPolytope,
            {
                "points": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                "facets": [[0, 1], [1, 2], [2, 0]],
                "equations": [[0.0, -1.0, 0.0], [1.0, 1.0, -1.0], [-1.0, 0.0, 0.0]],
            },
            {"measure": 0.5},
        ),
        (
            Ellipsoid,
            {"center": [0.0, 0.0], "semi_axes": [1.0, 1.0], "rotation": [[1.0, 0.0], [0.0, 1.0]]},
            {},
        ),
        (
            WorkbookModelData,
            {"design_samples": [[0.25]], "measure_samples": [[1.5]]},
            {"design_variable_names": ("x",), "measure_names": ("measure",)},
        ),
        (
            DesignSpaceGridData,
            {"points_evaluated": [[0.25]], "function_values": [[1.5]]},
            {},
        ),
    ],
    ids=["ConvexPolytope", "Ellipsoid", "WorkbookModelData", "DesignSpaceGridData"],
)
def test_records_keep_independent_read_only_arrays_before_and_after_pickle(
    record_type: type[ImmutableArrayRecord],
    array_fields: dict[str, list[list[float]] | list[float]],
    other_fields: dict[str, object],
) -> None:
    """Caller edits after construction must not reach the stored arrays, also after pickle."""
    sources = {name: np.array(value) for name, value in array_fields.items()}
    expected = {name: source.copy() for name, source in sources.items()}
    record = record_type(**sources, **other_fields)
    for source in sources.values():
        source[...] = 7
    for stored in (record, pickle.loads(pickle.dumps(record))):
        assert all(not array.flags.writeable for array in _arrays_in(stored))
        for name, source in sources.items():
            array = getattr(stored, name)
            assert not np.shares_memory(array, source)
            assert_array_equal(array, expected[name])


def test_grid_evaluation_data_retains_the_callback_payload_identity() -> None:
    """Verify that the documented callback payload remains a caller-owned object."""
    callback_data = {"raw": np.array([1.0])}
    grid = DesignSpaceGridData(np.array([[0.0]]), np.array([[0.0]]), evaluation_data=callback_data)
    assert grid.evaluation_data is callback_data


def test_automatic_normalization_does_not_mutate_readonly_template() -> None:
    """Verify that reusing an automatic template computes new factors for each request.

    NaN entries request an automatic factor. The upper limits 4 and 8 give factors 4 and 8.
    """
    factor = np.array([np.nan, 2.0])
    factor.setflags(write=False)
    _, first = measure_to_deficit([[1.0, 2.0]], upper_limit=[4.0, 4.0], normalization_factor=factor)
    _, second = measure_to_deficit(
        [[1.0, 2.0]], upper_limit=[8.0, 4.0], normalization_factor=factor
    )
    assert np.isnan(factor[0])
    assert_allclose(first, [4, 2])
    assert_allclose(second, [8, 2])


def test_logger_only_archive_does_not_redirect_console(tmp_path: Path) -> None:
    """Verify that an archive can capture a selected logger without process-wide stream changes."""
    logger = logging.Logger("logger-only-archive", level=logging.INFO)
    stdout = sys.stdout
    with RunArchive("logger", root=tmp_path, logger=logger, capture_console=False) as archive:
        assert sys.stdout is stdout
        logger.info("saved marker")
        path = archive.path
    assert path is not None
    assert "saved marker" in (path / "Console Output.txt").read_text(encoding="utf-8")
