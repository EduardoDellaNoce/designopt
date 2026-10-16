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
from numpy.testing import assert_allclose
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
    assert record.samples.flags.owndata
    assert not nested.flags.writeable
    assert nested.flags.owndata
    with pytest.raises(TypeError):
        record.payload["new"] = 1  # type: ignore[index]
    with pytest.raises(ValueError):
        nested[0, 0] = 9.0
    assert record.opaque is opaque


@pytest.mark.parametrize(
    "record",
    [
        ConvexPolytope(
            points=np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            facets=np.array([[0, 1], [1, 2], [2, 0]]),
            equations=np.array([[0.0, -1.0, 0.0], [1.0, 1.0, -1.0], [-1.0, 0.0, 0.0]]),
            measure=0.5,
        ),
        Ellipsoid(np.zeros(2), np.ones(2), np.eye(2)),
        WorkbookModelData(np.array([[0.25]]), np.array([[1.5]]), ("x",), ("measure",)),
        DesignSpaceGridData(np.array([[0.25]]), np.array([[1.5]]), np.empty((1, 0))),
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
