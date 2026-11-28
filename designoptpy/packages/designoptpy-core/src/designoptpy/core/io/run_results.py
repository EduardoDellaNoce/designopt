# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Write and read the structured results file of a run folder, ``Results.json``.

Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete (lesson code in
designopt-examples, no library component). This contract can change in DesignOptPy alone.

A lesson or an example writes its settings and numerical outcomes into one strict JSON file
in its run folder. The file has a fixed envelope: a schema name, the run name, the
implementation, the elapsed time, and two objects, ``settings`` and ``results``. JSON has no
NaN, no infinity, and no separate marker for a missing value, so the file writes them as tagged
objects.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Final

import numpy as np

from designoptpy.core.input_limits import InputLimits
from designoptpy.core.io.outputs import staged_output_files

#: File name of the structured results file inside a run folder.
RUN_RESULTS_FILE: Final = "Results.json"
#: Schema name in the ``schema`` key of every results file of this format.
RUN_RESULTS_SCHEMA: Final = "designopt.run-results/1"

type RunResultsValue = (
    bool | int | float | str | list[RunResultsValue] | dict[str, RunResultsValue] | None
)
"""A JSON-shaped value of a results file before writing or after reading.

``None`` is an unavailable value and a float can be NaN or infinite. The writer turns both
into tagged objects; the reader turns the tags back.
"""

_IMPLEMENTATION: Final = "DesignOptPy"
_ENVELOPE_KEYS: Final = (
    "schema",
    "run_name",
    "implementation",
    "elapsed_seconds",
    "settings",
    "results",
)
_STATE_KEY: Final = "state"
_NONFINITE_NAMES: Final = {
    "nan": math.nan,
    "positive_infinity": math.inf,
    "negative_infinity": -math.inf,
}


def _nonfinite_tag(value: float) -> dict[str, RunResultsValue]:
    """Return the tag of one NaN or infinite float.

    Parameters
    ----------
    value : float
        NaN, positive infinity, or negative infinity.

    Returns
    -------
    dict[str, RunResultsValue]
        ``{"state": "nonfinite", "value": name}`` with the name ``"nan"``,
        ``"positive_infinity"``, or ``"negative_infinity"``.
    """
    if math.isnan(value):
        name = "nan"
    elif value > 0.0:
        name = "positive_infinity"
    else:
        name = "negative_infinity"
    return {"state": "nonfinite", "value": name}


def _encoded_value(value: object, path: str) -> RunResultsValue:
    """Convert one supplied value to its strict-JSON form with tags.

    Parameters
    ----------
    value : object
        Value to write: ``None``, a Boolean, an integer, a float, text, an enumeration member,
        a mapping with text keys, a list or tuple, or a NumPy array of Boolean, integer, or
        floating type. NumPy scalars of these types are accepted too.
    path : str
        Key path of ``value`` in the document, such as ``results.sphere.box``. Error messages
        name it.

    Returns
    -------
    RunResultsValue
        The value with ``None`` replaced by the unavailable tag and each NaN or infinity by
        its nonfinite tag. Integers stay integers and floats stay floats. Enumeration members
        become their values, tuples and arrays become nested lists.

    Raises
    ------
    TypeError
        If a value or an array type has no JSON form, or a mapping key is not text.
    ValueError
        If a mapping holds the reserved key ``state``.

    Notes
    -----
    ``bool`` is a subclass of ``int`` in Python, so the Boolean test comes first. An
    enumeration member that is also text, such as a ``StrEnum`` member, is tested before text,
    so the file holds its value and never its representation.
    """
    if value is None:
        return {"state": "unavailable"}
    if isinstance(value, Enum):
        return _encoded_value(value.value, path)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else _nonfinite_tag(number)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, Mapping):
        encoded: dict[str, RunResultsValue] = {}
        for key, item in value.items():
            name = key.value if isinstance(key, Enum) else key
            if not isinstance(name, str):
                raise TypeError(
                    f"run results key at {path} must be text; received {type(key).__name__}"
                )
            name = str(name)
            if name == _STATE_KEY:
                raise ValueError(
                    f"run results mapping at {path} uses the reserved key {_STATE_KEY}"
                )
            encoded[name] = _encoded_value(item, f"{path}.{name}")
        return encoded
    if isinstance(value, (list, tuple)):
        return [_encoded_value(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, np.ndarray):
        kinds = (np.bool_, np.integer, np.floating)
        if not any(np.issubdtype(value.dtype, kind) for kind in kinds):
            raise TypeError(f"run results value at {path} has unsupported array type {value.dtype}")
        return _encoded_value(value.tolist(), path)
    raise TypeError(f"run results value at {path} has unsupported type {type(value).__name__}")


def write_run_results(
    folder: str | Path,
    *,
    run_name: str,
    elapsed_seconds: float,
    settings: Mapping[str, object],
    results: Mapping[str, object],
    file_name: str = RUN_RESULTS_FILE,
) -> Path:
    """Write a results file, by default ``Results.json``, into an existing run folder.

    Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete (lesson code in
    designopt-examples, no library component). This contract can change in DesignOptPy alone.

    The function builds the whole document first. It then writes the text to a temporary file
    beside the destination and replaces the results file with it. A second call therefore
    replaces the file atomically: a reader sees the old file or the new file, never a partial
    one. A rejected value or file name raises before any file is created.

    Parameters
    ----------
    folder : str or pathlib.Path
        Existing run folder, for example ``RunArchive.path``.
    run_name : str
        Nonempty run name, by convention the script stem, which is also the name of the
        run-folder parent.
    elapsed_seconds : float
        Finite, nonnegative run time in seconds up to the write.
    settings : Mapping[str, object]
        Settings of the run. Accepted values, recursively: ``None`` (unavailable), Booleans,
        integers, floats (also NaN and infinities), text, enumeration members (written as their
        values), mappings with text keys, lists, tuples, and NumPy arrays or scalars of Boolean,
        integer, or floating type.
    results : Mapping[str, object]
        Results of the run, with the same accepted values as ``settings``.
    file_name : str, default="Results.json"
        Plain file name of the results file in ``folder`` (``RUN_RESULTS_FILE`` by default),
        for example ``"checkpoint-product-1.json"`` for an intermediate file of a run. It ends
        in ``.json``, has a nonempty stem, and contains none of ``/``, ``\\``, and ``:``. On
        Windows, both slashes separate folders and a colon starts a drive prefix, so each of
        them could place the file outside ``folder``. The rule is the same on every system.

    Returns
    -------
    pathlib.Path
        Path of the written results file.

    Raises
    ------
    FileNotFoundError
        If ``folder`` is not an existing directory.
    TypeError
        If ``run_name`` is not text, ``elapsed_seconds`` is not a real number, ``settings`` or
        ``results`` is not a mapping, a value has no JSON form, or a mapping key is not text.
        The message names the key path of the value, for example
        ``run results value at results.sphere.box has unsupported type Box``.
    ValueError
        If ``run_name`` is empty, ``elapsed_seconds`` is negative or not finite, a mapping
        holds the reserved key ``state``, ``file_name`` is not a plain ``.json`` file name, or
        the results file exists as a directory or a symbolic link.
    OSError
        If the file cannot be written. The temporary file is removed and a previous
        ``Results.json`` stays unchanged.

    Notes
    -----
    The document is one JSON object with the keys ``schema`` (``"designopt.run-results/1"``),
    ``run_name``, ``implementation`` (``"DesignOptPy"``), ``elapsed_seconds``, ``settings``,
    and ``results``. The text is strict JSON (RFC 8259) in UTF-8 with two-space indentation,
    sorted keys, and one final newline. Non-ASCII text is escaped.

    A tagged value keeps NaN apart from an unavailable value, which strict JSON cannot do with
    numbers alone. ``None`` becomes ``{"state": "unavailable"}``; NaN and the infinities become
    ``{"state": "nonfinite", "value": "nan" | "positive_infinity" | "negative_infinity"}``.
    The key ``state`` is reserved for these two tags. Integers are written without a fraction
    and floats with a fraction or an exponent, so a reader keeps the two kinds apart.
    Rejecting unknown objects keeps the file truthful: an object without a JSON form is never
    written as a placeholder. Live objects, such as evaluators or figures, therefore stay out
    of the file; write their numerical outcomes instead.
    """
    destination_folder = Path(folder)
    if not destination_folder.is_dir():
        raise FileNotFoundError(f"run results folder is not an existing directory: {folder}")
    if not isinstance(run_name, str):
        raise TypeError(f"run_name must be text; received {type(run_name).__name__}")
    if not run_name:
        raise ValueError("run_name must not be empty")
    if isinstance(elapsed_seconds, (bool, np.bool_)) or not isinstance(
        elapsed_seconds, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"elapsed_seconds must be a real number; received {type(elapsed_seconds).__name__}"
        )
    elapsed = float(elapsed_seconds)
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ValueError(f"elapsed_seconds must be finite and nonnegative; received {elapsed}")
    for name, value in (("settings", settings), ("results", results)):
        if not isinstance(value, Mapping):
            raise TypeError(f"{name} must be a mapping; received {type(value).__name__}")
    # A plain name keeps the file inside the run folder. Both separators count on Windows, and a
    # colon there starts a drive prefix ("D:x.json" lies in the current folder of drive D).
    if (
        not isinstance(file_name, str)
        or not file_name.endswith(".json")
        or file_name == ".json"
        or any(character in file_name for character in "/\\:")
    ):
        raise ValueError("file_name must be a plain .json file name")
    document: dict[str, RunResultsValue] = {
        "schema": RUN_RESULTS_SCHEMA,
        "run_name": run_name,
        "implementation": _IMPLEMENTATION,
        "elapsed_seconds": elapsed,
        "settings": _encoded_value(settings, "settings"),
        "results": _encoded_value(results, "results"),
    }
    text = json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination = destination_folder / file_name
    with staged_output_files((destination,)) as (staged,):
        staged.write_text(text, encoding="utf-8", newline="\n")
    return destination


def _reject_constant(token: str) -> float:
    """Reject the bare JSON extensions ``NaN``, ``Infinity``, and ``-Infinity``.

    Parameters
    ----------
    token : str
        The token that the JSON parser found.

    Returns
    -------
    float
        Never returns.

    Raises
    ------
    ValueError
        Always. Strict JSON has no such token; the format writes a tag instead.
    """
    raise ValueError(f"run results file holds the non-JSON token {token}; expected a tag")


def _finite_number(text: str) -> float:
    """Parse one JSON number with a fraction or an exponent, and reject an overflow.

    Parameters
    ----------
    text : str
        Text of a JSON number that has a fraction or an exponent, such as ``"1.5"`` or
        ``"1e999"``.

    Returns
    -------
    float
        The finite float64 value of ``text``.

    Raises
    ------
    ValueError
        If the value lies outside the float64 range, such as ``1e999``. ``float`` would
        return an infinity, and a file of the format holds an infinity only as a tag.
    """
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(
            f"run results file holds the number {text} outside the float64 range; "
            "expected a finite number or a tag"
        )
    return value


def _decoded_value(value: object, path: str) -> RunResultsValue:
    """Replace the tags of one parsed JSON value with ``None``, NaN, and infinities.

    Parameters
    ----------
    value : object
        Value that ``json.loads`` returned: a dict, list, text, Boolean, integer, float, or
        ``None`` for a JSON ``null``.
    path : str
        Key path of ``value`` in the document, for the error messages.

    Returns
    -------
    RunResultsValue
        The value with ``{"state": "unavailable"}`` as ``None`` and each nonfinite tag as
        NaN, positive infinity, or negative infinity. Arrays stay nested lists.

    Raises
    ------
    ValueError
        If the value holds a JSON ``null``, a nonfinite tag with an unknown name, or another
        object with the key ``state``. Neither writer of the format produces them.
    """
    if value is None:
        raise ValueError(f"run results file holds null at {path}; expected a tag")
    if isinstance(value, dict):
        if _STATE_KEY in value:
            keys = set(value)
            state = value[_STATE_KEY]
            if keys == {_STATE_KEY} and state == "unavailable":
                return None
            if keys == {_STATE_KEY, "value"} and state == "nonfinite":
                name = value["value"]
                if isinstance(name, str) and name in _NONFINITE_NAMES:
                    return _NONFINITE_NAMES[name]
            raise ValueError(f"run results file holds an unknown tag at {path}")
        return {str(key): _decoded_value(item, f"{path}.{key}") for key, item in value.items()}
    if isinstance(value, list):
        return [_decoded_value(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError(f"run results file holds an unsupported value at {path}")


def read_run_results(
    path: str | Path, *, input_limits: InputLimits | None = None
) -> dict[str, RunResultsValue]:
    """Read a ``Results.json`` file and return its document with the tags decoded.

    Not yet in DesignOptRs: the DesignOptRs counterpart is incomplete (lesson code in
    designopt-examples, no library component). This contract can change in DesignOptPy alone.

    Parameters
    ----------
    path : str or pathlib.Path
        Results file to read, for example ``run_folder / RUN_RESULTS_FILE``.
    input_limits : InputLimits, optional
        Limits for untrusted input. Only ``maximum_file_bytes`` applies. ``None`` uses the
        default ``InputLimits()``, 50 MiB.

    Returns
    -------
    dict[str, RunResultsValue]
        The document: ``schema``, ``run_name``, ``implementation``, ``elapsed_seconds``,
        ``settings``, and ``results``. Each unavailable tag is ``None`` and each nonfinite tag
        is NaN or an infinity. Arrays are nested lists; convert them with ``numpy.asarray``.

    Raises
    ------
    OSError
        If the file cannot be read, such as ``FileNotFoundError``.
    ValueError
        If the file is larger than ``maximum_file_bytes``, is not UTF-8 strict JSON (also for
        the bare tokens ``NaN``, ``Infinity``, and ``-Infinity``), holds a number outside the
        float64 range (such as ``1e999``), is not an object, lacks an envelope key
        (``run results file lacks the key <name>``), names another schema
        (``unsupported run results schema: <value>``), has ``settings`` or ``results`` that
        is not an object, or holds a JSON ``null`` or a malformed tag.

    Notes
    -----
    The reader accepts only what a writer of the format produces. A file in another format is
    therefore never read as run results, and a missing value never reads as zero. A number
    outside the float64 range would parse as an infinity, but a writer writes an infinity
    only as a tag, so such a number raises instead of reading as infinity. The size is
    checked before the file is read, and the read stops after ``maximum_file_bytes + 1``
    bytes, so a file that grows during the read is rejected too.
    """
    limits = InputLimits() if input_limits is None else input_limits
    source = Path(path)
    if source.stat().st_size > limits.maximum_file_bytes:
        raise ValueError("run results file exceeds maximum_file_bytes")
    with source.open("rb") as stream:
        data = stream.read(limits.maximum_file_bytes + 1)
    if len(data) > limits.maximum_file_bytes:
        raise ValueError("run results file exceeds maximum_file_bytes")
    parsed: object = json.loads(
        data.decode("utf-8"), parse_constant=_reject_constant, parse_float=_finite_number
    )
    if not isinstance(parsed, dict):
        raise ValueError("run results file must hold one JSON object")
    if "schema" not in parsed:
        raise ValueError("run results file lacks the key schema")
    if parsed["schema"] != RUN_RESULTS_SCHEMA:
        raise ValueError(f"unsupported run results schema: {parsed['schema']}")
    for key in _ENVELOPE_KEYS:
        if key not in parsed:
            raise ValueError(f"run results file lacks the key {key}")
    for key in ("settings", "results"):
        if not isinstance(parsed[key], dict):
            raise ValueError(f"run results key {key} must hold an object")
    return {str(key): _decoded_value(item, str(key)) for key, item in parsed.items()}
