# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that records and operations leave caller-owned arrays, payloads, and streams unchanged.

A record stores an independent, read-only snapshot of each array it receives. Later caller edits
therefore cannot change a stored result. A field marked opaque keeps the caller's object, because
the caller owns that payload. Serialization converts object state into saved data; pickle is
Python's object serialization format.
"""

from __future__ import annotations

import logging
import pickle
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord
from designoptpy.core.evaluation import measure_to_deficit
from designoptpy.core.geometry import ConvexPolytope, Ellipsoid
from designoptpy.core.grid import DesignSpaceGridData
from designoptpy.core.io import RunArchive, WorkbookModelData


@dataclass(frozen=True, slots=True)
class _NestedRecord(ImmutableArrayRecord):
    """Store owned array and container snapshots beside one borrowed payload.

    Parameters
    ----------
    samples : FloatArray
        Real sample matrix copied into read-only storage.
    payload : object
        Controlled acyclic container copied recursively by ``ImmutableArrayRecord``.
    opaque : object
        Caller-owned object retained by identity, including any nested mutable values.

    Notes
    -----
    The ownership regression contrasts recursive copying with explicitly borrowed metadata.
    """

    samples: FloatArray
    payload: object
    opaque: object = field(metadata={"immutable": "opaque"})


def _arrays_in(value: object) -> list[NDArray[np.generic]]:
    """Collect arrays recursively from a record or supported nested container.

    Parameters
    ----------
    value : object
        Controlled immutable record, nested container, array, or scalar leaf to inspect.

    Returns
    -------
    list[NDArray[numpy.generic]]
        List of array objects reached through mappings, sequences, sets, and dataclass fields.

    Notes
    -----
    An array is a terminal value; traversal does not inspect its elements or arbitrary object
    attributes. Inputs are small acyclic fixture structures.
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


def test_recursive_snapshots_break_aliases_and_reject_nested_mutation() -> None:
    """Check recursive snapshots break aliases and reject nested mutation.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that views, lists, mappings, and nested arrays cannot mutate a frozen record.

    Regression: Nested snapshots must not retain mutable aliases to caller arrays and containers.
    """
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
    other_fields: dict[str, float | tuple[str, ...]],
) -> None:
    """Check records keep independent read only arrays before and after pickle.

    Parameters
    ----------
    record_type : type[ImmutableArrayRecord]
        Immutable record class selected for the source-alias and serialization check.
    array_fields : dict[str, list[list[float]] | list[float]]
        Constructor array values whose independent immutable snapshots are checked.
    other_fields : dict[str, float | tuple[str, ...]]
        Nonarray constructor fields required by the selected record class.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Caller edits after construction must not reach the stored arrays, also after pickle.

    Regression: Record arrays must remain independent and read-only after serialization.
    """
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


def test_grid_function_metadata_retains_the_callback_payload_identity() -> None:
    """Check grid evaluation data retains the callback payload identity.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that the documented callback payload remains a caller-owned object.

    Regression: Grid records must retain borrowed callback metadata by identity.
    """
    callback_data = {"raw": np.array([1.0])}
    grid = DesignSpaceGridData(
        np.array([[0.0]]), np.array([[0.0]]), function_metadata=callback_data
    )
    assert grid.function_metadata is callback_data


def test_automatic_normalization_does_not_mutate_readonly_template() -> None:
    """Check automatic normalization does not mutate readonly template.

    No input arguments.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that reusing an automatic template computes new factors for each request.

    NaN entries request an automatic factor. The upper limits 4 and 8 give factors 4 and 8.

    Regression: Automatic normalization must not write into a caller-owned read-only template.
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
    """Check logger only archive does not redirect console.

    Parameters
    ----------
    tmp_path : Path
        Pytest-owned temporary directory for fixture files and generated output.

    Returns
    -------
    None
        No value.

    Notes
    -----
    Verify that an archive can capture a selected logger without process-wide stream changes.

    Regression: Logger-only archive capture must not redirect the process console.
    """
    logger = logging.Logger("logger-only-archive", level=logging.INFO)
    stdout = sys.stdout
    with RunArchive("logger", root=tmp_path, logger=logger, capture_console=False) as archive:
        assert sys.stdout is stdout
        logger.info("saved marker")
        path = archive.path
    assert path is not None
    assert "saved marker" in (path / "Console Output.txt").read_text(encoding="utf-8")
