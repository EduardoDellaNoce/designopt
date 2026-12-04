# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the writer and the strict reader of the run results file, ``Results.json``."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from designoptpy.core import RequirementSpace
from designoptpy.core.geometry import Box
from designoptpy.core.io import (
    RUN_RESULTS_FILE,
    RUN_RESULTS_SCHEMA,
    read_run_results,
    write_run_results,
)


def test_run_results_file_round_trips_nonfinite_and_unavailable_values(tmp_path: Path) -> None:
    """NaN, infinities, unavailable values, and enumeration values round-trip exactly."""
    path = write_run_results(
        tmp_path,
        run_name="round-trip",
        elapsed_seconds=0.25,
        settings={"seed": 4, "limit": None},
        results={
            # Strict JSON has no NaN or infinity token, so the writer must tag these values.
            "values": np.array([1.5, np.nan, np.inf, -np.inf]),
            "flags": [True, False],
            "nested": {"space": RequirementSpace.OMEGA_2},
        },
    )
    assert path == tmp_path / RUN_RESULTS_FILE
    document = read_run_results(path)
    assert set(document) == {
        "schema",
        "run_name",
        "implementation",
        "elapsed_seconds",
        "settings",
        "results",
    }
    assert document["schema"] == RUN_RESULTS_SCHEMA
    assert document["run_name"] == "round-trip"
    assert document["implementation"] == "DesignOptPy"
    assert document["elapsed_seconds"] == 0.25
    assert document["settings"] == {"seed": 4, "limit": None}
    results = document["results"]
    assert isinstance(results, dict)
    values = results["values"]
    assert isinstance(values, list)
    assert values[0] == 1.5
    assert isinstance(values[1], float) and math.isnan(values[1])
    assert values[2:] == [math.inf, -math.inf]
    assert results["flags"] == [True, False]
    assert results["nested"] == {"space": "Omega2"}


@pytest.mark.parametrize(
    ("results", "error", "message"),
    [
        (
            {"sphere": {"box": Box(np.zeros(2), np.ones(2))}},
            TypeError,
            "results.sphere.box has unsupported type Box",
        ),
        ({"items": [1, object()]}, TypeError, r"results.items\[1\] has unsupported type object"),
        ({"tag": {"state": "unavailable"}}, ValueError, "reserved key state"),
    ],
)
def test_run_results_writer_rejects_values_without_a_json_form(
    tmp_path: Path, results: dict[str, object], error: type[Exception], message: str
) -> None:
    """A value without a JSON form or with a reserved key raises and writes no file."""
    with pytest.raises(error, match=message):
        write_run_results(
            tmp_path, run_name="rejected", elapsed_seconds=0.0, settings={}, results=results
        )
    # The writer builds the whole document first, so no temporary file remains either.
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("text", "message"),
    [
        # Python's json module accepts NaN, but strict JSON (RFC 8259) has no such token.
        ('{"values": [NaN]}', "non-JSON token NaN"),
        (
            # float() reads 1e999 as infinity, but the writer writes infinity only as a tag.
            '{"schema": "designopt.run-results/1", "run_name": "x", '
            '"implementation": "DesignOptPy", "elapsed_seconds": 0.0, "settings": {}, '
            '"results": {"value": 1e999}}',
            "number 1e999 outside the float64 range",
        ),
        (
            '{"schema": "other/1", "run_name": "x", "implementation": "DesignOptPy", '
            '"elapsed_seconds": 0.0, "settings": {}, "results": {}}',
            "unsupported run results schema: other/1",
        ),
    ],
)
def test_run_results_reader_rejects_bare_nonfinite_tokens_and_other_schemas(
    tmp_path: Path, text: str, message: str
) -> None:
    """The reader rejects a bare ``NaN``, an out-of-range number, and another schema."""
    path = tmp_path / RUN_RESULTS_FILE
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_run_results(path)


def test_write_run_results_accepts_only_plain_json_file_names(tmp_path: Path) -> None:
    """The writer accepts only a plain ``.json`` file name inside the run folder."""
    arguments: dict[str, object] = {
        "run_name": "study",
        "elapsed_seconds": 0.0,
        "settings": {},
        "results": {},
    }
    names = (
        "x/y.json",
        "x\\y.json",
        "../y.json",
        "/y.json",
        # A drive-relative name has no separator; only the colon rule rejects it.
        "D:y.json",
        "C:\\y.json",
        "\\\\server\\share\\y.json",
        "y.txt",
        ".json",
    )
    for name in names:
        with pytest.raises(ValueError, match=r"plain \.json file name"):
            write_run_results(tmp_path, file_name=name, **arguments)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []
    path = write_run_results(
        tmp_path,
        file_name="checkpoint-product-1.json",
        **arguments,  # type: ignore[arg-type]
    )
    assert path == tmp_path / "checkpoint-product-1.json"
    assert read_run_results(path)["run_name"] == "study"
