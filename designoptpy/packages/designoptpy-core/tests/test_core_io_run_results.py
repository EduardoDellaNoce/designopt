# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the structured results file of a run folder, ``Results.json``.

The writer turns ``None`` and nonfinite floats into tagged objects, so the file is strict
JSON. The reader turns the tags back and rejects files that a writer of the format does not
produce.
"""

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
    """Tagged NaN, infinities, unavailable values, and enumeration values read back exactly.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary run folder that receives ``Results.json``.

    Returns
    -------
    None
        Failed assertions report a regression.

    Notes
    -----
    Strict JSON has no NaN, infinity, or missing-value marker. The writer tags each of them,
    so the reader must return NaN, both infinities, and ``None`` in their places. An
    enumeration member writes its text value, ``"Omega2"``. The integer seed stays an
    integer, and the envelope holds the six required keys.

    Regression: NaN written as ``null``, unavailable written as zero, or enumeration objects
    written as their representation.
    """
    path = write_run_results(
        tmp_path,
        run_name="round-trip",
        elapsed_seconds=0.25,
        settings={"seed": 4, "limit": None},
        results={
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
    """A value without a JSON form or a reserved key raises and leaves no file.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary run folder that must stay empty.
    results : dict[str, object]
        Results with one rejected value: a ``Box``, a plain ``object()``, or a mapping that
        uses the reserved key ``state``.
    error : type[Exception]
        Expected exception type.
    message : str
        Regular expression of the expected message, with the key path of the value.

    Returns
    -------
    None
        Failed assertions report a regression.

    Notes
    -----
    The writer builds the whole document before it opens a file, so a rejected value creates
    neither ``Results.json`` nor a temporary file.

    Regression: silent placeholders in a saved results file.
    """
    with pytest.raises(error, match=message):
        write_run_results(
            tmp_path, run_name="rejected", elapsed_seconds=0.0, settings={}, results=results
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"values": [NaN]}', "non-JSON token NaN"),
        (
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
    """The reader rejects the bare token ``NaN``, an overflowing number, and another schema.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary folder that holds the file to read.
    text : str
        File content: non-strict JSON with a bare ``NaN``, a valid envelope whose result
        holds the untagged number ``1e999``, or a full envelope with the schema
        ``"other/1"``.
    message : str
        Regular expression of the expected ``ValueError`` message.

    Returns
    -------
    None
        Failed assertions report a regression.

    Notes
    -----
    Python's ``json`` module accepts ``NaN`` by default, but strict JSON (RFC 8259) has no
    such token, and the format writes a tag instead. ``1e999`` is a strict JSON number, but
    ``float`` turns it into infinity without a call of ``parse_constant``. A writer of the
    format writes an infinity only as a tag, so the reader must not return infinity for it.

    Regression: accepting non-strict JSON or another format as run results, or silently
    reading an untagged out-of-range number as infinity.
    """
    path = tmp_path / RUN_RESULTS_FILE
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_run_results(path)


def test_write_run_results_accepts_only_plain_json_file_names(tmp_path: Path) -> None:
    """The writer takes a plain ``.json`` name for another results file, and nothing else.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary run folder.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A name with a separator or a Windows drive prefix would write outside the run folder, and a
    name with another suffix would not be a results file, so both raise before any file exists.
    The drive-relative name ``D:y.json`` has no separator, so only the colon rule rejects it. The
    rule is the same on every system, so this test needs no Windows machine. A plain name writes
    that file with the envelope of ``Results.json``.

    Regression: a path in ``file_name`` escapes the run folder, for example through a drive
    prefix, or the default name is the only one that the writer accepts.
    """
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
