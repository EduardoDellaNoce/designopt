# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run reproducible batches of solution space studies.

A batch runs one study per case. A case (:class:`BatchCase`) has an ``id``, an optional
``reference_id`` that names the case it is compared with, and its own options.
:func:`run_batch` and :func:`iter_batch` call any function once per case.
:func:`batch_sso_stochastic_analysis` and :func:`iter_batch_sso_stochastic_analysis` run box or
component solution space optimization (SSO) once per case. The module also prepares the data of
the batch figures without Matplotlib (:func:`batch_box_metric_series`,
:func:`batch_component_metric_series`, and :func:`sensitivity_selections`), and summarizes
replicate outcomes (:func:`descriptive_statistics` and :func:`paired_difference_statistics`).

Common random numbers
---------------------
Every case receives a separate full copy of one starting random generator, built once from the
batch ``rng``. Giving compared cases the same random stream is called common random numbers
(CRN). A full copy (:func:`designoptpy.core.sampling.copy_generator`) also copies the seed
sequence, so samplers that spawn child generators, such as Latin hypercube sampling, also start
equal. Matched starts remove the variation of the initial samples from a comparison. They do not
make later draws equal when cases consume random numbers differently. The SSO options hold no
random state, so a case cannot set its own generator.

CRN can correlate the outcomes of two cases in one replicate. The variance of a paired difference
``a - b`` is ``var(a) + var(b) - 2 cov(a, b)``. It is smaller than the sum of the two variances
only when the covariance is positive. A shared random state does not guarantee this: outcomes
that respond to the shared draws in opposite directions have negative covariance, and their
difference varies more than either outcome. A pair made from two different replicates loses the
covariance term, so :func:`paired_difference_statistics` takes pairs from one replicate each.

Batch tables
------------
A batch table has exact ``id`` and ``reference_id`` columns. Every other column is an option. An
SSO batch table names its options with the field names of :class:`BoxSsoOptions` or
:class:`ComponentSsoOptions`, plus ``<field>_options`` for the keywords of a configured function.
A configured function is an option field that holds a callable, such as ``sampler`` or
``trimmer``. The runner wraps it in a closure: a nested function that keeps the bound keywords
and applies them on every call. Names are compared exactly, and an unknown column raises an error
before any model work. Cases and fixed options that Python code constructs use the same names.
The table cells follow the DesignOptPy spreadsheet literal grammar of
:func:`designoptpy.core.io.parse_spreadsheet_value`.

Table cells
-----------
After the literal grammar, the SSO batch runner applies these cell rules.
:func:`sso_stochastic_options` applies the same rules to a mapping, where ``None`` is blank.

- A blank cell inherits the fixed option. ``[]`` sets an optional field to ``None`` and replaces
  the fixed value; it fails for a field without a ``None`` setting.
- A finite whole number becomes an integer. A matrix with one row or one column, such as
  ``[100 200]``, or a one-row cell, such as ``{2,4}``, becomes a vector.
- ``Inf`` means no limit only for ``maximum_function_evaluations``,
  ``maximum_exploration_evaluations``, ``maximum_consolidation_evaluations``,
  ``maximum_trimming_passes``, ``maximum_sampler_evaluations``, and ``maximum_reused_samples``.
  Every other option rejects it. ``-Inf`` and ``NaN`` fail for every option.
- Enumerated text, such as ``Omega2`` for ``requirement_space`` or ``volume`` for
  ``growth_adaptation``, names a member value under the choice-name rule of
  :mod:`designoptpy.core.choices`. A Boolean is ``true`` or ``false``; a number is not a Boolean.
- A ``<field>_options`` cell holds name-value pairs: one row of alternating names and values,
  ``{'mode','score-ascending'}``, or one name and one value per row,
  ``{'passes','full';'slack',0.1}``. The names are the exact keywords of the configured function.
  A name that is a field of the option record is always that field, so the component field
  ``measure_options`` holds a :class:`~designoptpy.sso.regions.MeasureOptions`.
  A nested configured function takes its keywords from ``<keyword>_options`` inside the cell,
  such as ``cut_cost_options`` inside ``trimmer_options``; the sampler keywords are named
  ``sampling_method_options``.
- A text cell cannot name a function, so a configured-function column, such as ``trimmer``, works
  only from Python. ``growth_adaptation`` is the exception: its three policy names select the
  built-in policies. Callback options cannot set ``controls``, a work cap, ``geometry_work``,
  ``retain_diagnostics``, or ``rng``; set these with their own columns or ``fixed_options``.

Parallel cases
--------------
With ``workers`` above one, up to ``workers`` cases run at the same time on worker threads. Each
case still receives its own generator copy, so a case that shares no state with other cases gives
the same result as in the serial loop. The records arrive in case order: a record that finishes
early waits in memory until every earlier record is yielded. The earliest failing case in case
order raises after the running cases finish, and no later case starts. Progress messages of
concurrent cases interleave, and wall-clock diagnostics grow under contention. Python threads
share the global interpreter lock (GIL), so threads save time only when the work runs in code
that releases the lock, such as compiled models, external solvers, or large NumPy operations.
Pure-Python work gains nothing.
"""

from __future__ import annotations

import csv
import math
import re
import warnings
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from datetime import date, time, timedelta
from enum import StrEnum
from functools import wraps
from numbers import Real
from pathlib import Path
from typing import Any, Protocol, cast
from zipfile import ZipFile

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluator, RequirementSpace
from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.core.input_limits import InputLimits
from designoptpy.core.io import (
    iter_bounded_worksheet_rows,
    load_opendocument_workbook,
    parse_spreadsheet_value,
    preflight_workbook_worksheets,
    validate_workbook_archive,
)
from designoptpy.core.sampling import copy_generator
from designoptpy.core.validation import validate_integer

from ._component_orchestration import optimize_components, postprocess_components
from ._component_trimming import (
    balanced_component_choice,
    choose_component_trim_result,
    preserve_viable_cut_cost,
    trim_components,
)
from .box import (
    box_measure_volume,
    growth_rate_adaptation_linear,
    growth_rate_adaptation_volume,
    growth_rate_adaptation_volume_conservative,
    optimize_box,
    postprocess_box,
    sample_box,
    trim_box,
    trimming_order,
)
from .models import (
    BoxOptimizationResult,
    BoxRunMetrics,
    BoxSsoOptions,
    ComponentOptimizationResult,
    ComponentRunMetrics,
    ComponentSsoOptions,
    GrowthAdaptationStrategy,
    LeannessPolicy,
    OptimizationPhase,
    Schedule,
    SsoTerminationReason,
    TrimmingOrderMode,
    TrimmingPasses,
)
from .regions import ComponentLayout, sample_individual_feasible


@dataclass(frozen=True, slots=True, eq=False)
class BatchCase(ImmutableArrayRecord):
    """One batch case: an identifier, an optional reference, and the case options.

    The record keeps read-only copies of its fields, so later changes to the caller's objects
    do not change the case.

    Attributes
    ----------
    id : str
        Case identifier, nonempty text. A batch requires unique identifiers.
    reference_id : str
        ``id`` of the case that this case is compared with. Empty text means no reference.
    options : Mapping[str, object]
        Option names (text) and values. The values are not validated until a runner builds the
        options. A ``None`` value is a blank cell and inherits the fixed option.
    from_table : bool, default=False
        True when :func:`read_batch_cases` made the case. The SSO batch runner then applies the
        table cell rules of the module docstring to the values. False means Python values, which
        the runner uses unchanged. The option names are the same in both cases.

    Raises
    ------
    ValueError
        If ``id`` is not text or is blank.
    TypeError
        If ``reference_id`` is not text, ``options`` is not a mapping, or an option name is not
        text.
    """

    id: str
    reference_id: str
    options: Mapping[str, object]
    from_table: bool = False

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies; the class docstring states the rules."""
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("batch case id must not be empty")
        if not isinstance(self.reference_id, str):
            raise TypeError("batch case reference_id must be a string")
        if not isinstance(self.options, Mapping):
            raise TypeError("batch case options must be a mapping")
        if any(not isinstance(name, str) for name in self.options):
            raise TypeError("batch case option names must be strings")
        ImmutableArrayRecord.__post_init__(self)


class CaseEvaluatorFactory(Protocol):
    """Function that creates a new evaluator for one batch case.

    The batch runner always calls the factory with the case. A factory that does not need
    case data ignores its argument, for example ``lambda _case: MyEvaluator()``.
    """

    def __call__(self, case: BatchCase) -> DesignEvaluator:
        """Return a new design evaluator for ``case``.

        Parameters
        ----------
        case : BatchCase
            Batch case that the evaluator serves.

        Returns
        -------
        DesignEvaluator
            Evaluator that this case alone uses. The batch runner raises ``TypeError`` for a
            result that does not implement ``DesignEvaluator``.
        """


@dataclass(frozen=True, slots=True, eq=False)
class BatchRun(ImmutableArrayRecord):
    """One case of :func:`iter_batch` and the result of its runner.

    Attributes
    ----------
    case : BatchCase
        Case that produced the result.
    result : object
        Value that the runner returned for ``case``.
    """

    case: BatchCase
    result: object


@dataclass(frozen=True, slots=True, eq=False)
class BatchResult(ImmutableArrayRecord):
    """Results of :func:`run_batch`.

    Attributes
    ----------
    runs : tuple[BatchRun, ...]
        One run per case, in case order.
    """

    runs: tuple[BatchRun, ...]


SsoResult = BoxOptimizationResult | ComponentOptimizationResult
SsoMetrics = BoxRunMetrics | ComponentRunMetrics


@dataclass(frozen=True, slots=True, eq=False)
class BatchSsoResult(ImmutableArrayRecord):
    """Results of :func:`batch_sso_stochastic_analysis`, one entry per case in case order.

    Attributes
    ----------
    cases : tuple[BatchCase, ...]
        Cases in input order.
    solution_spaces : tuple[object, ...]
        Final solution space of each case: a box for box SSO, or a tuple of component regions
        for component SSO.
    metrics : tuple[BoxRunMetrics | ComponentRunMetrics, ...]
        Metrics of each case.
    optimization_results : tuple[BoxOptimizationResult | ComponentOptimizationResult, ...]
        Complete optimization result of each case. Its ``options`` field holds the options
        that ran.
    """

    cases: tuple[BatchCase, ...]
    solution_spaces: tuple[object, ...]
    metrics: tuple[SsoMetrics, ...]
    optimization_results: tuple[SsoResult, ...]


@dataclass(frozen=True, slots=True, eq=False)
class BatchSsoRun(ImmutableArrayRecord):
    """One completed SSO case of :func:`iter_batch_sso_stochastic_analysis`.

    Attributes
    ----------
    case : BatchCase
        Case that produced the result.
    solution_space : object
        Final box, or tuple of component regions.
    metrics : BoxRunMetrics or ComponentRunMetrics
        Summaries calculated from the complete optimization result.
    optimization_result : BoxOptimizationResult or ComponentOptimizationResult or None
        Complete optimization result. ``None`` when the iterator keeps metrics only
        (``retain_optimization_results=False``); later sample-level analysis of the case is
        then not possible.
    executed_options : BoxSsoOptions or ComponentSsoOptions
        Options that the case ran with: the fixed and case options, after
        :class:`BatchCaseLimits` when the batch has limits. The record keeps them also when it
        keeps metrics only, so a comparison can always state what ran.
    """

    case: BatchCase
    solution_space: object
    metrics: SsoMetrics
    optimization_result: SsoResult | None
    executed_options: BoxSsoOptions | ComponentSsoOptions


class CaseLimitsWarning(UserWarning):
    """Warn that :class:`BatchCaseLimits` changed what a case executes.

    Batch SSO issues this warning when the limits change the executed options of at least one
    case, and when they make two cases with different declared options execute equal options.
    Equal executed options cannot show the effect of the declared difference.
    """


@dataclass(frozen=True, slots=True)
class BatchCaseLimits:
    """Common limits on the executed options of every batch case.

    The limits reduce the work of a whole batch study, for example for a tutorial or a quick
    check. Fixed options cannot do this, because case options override them; the limits take
    precedence over both. Tradeoff: a reduced batch is cheaper, but it can give lower-quality
    regions than the declared settings.

    Attributes
    ----------
    sample_count : int or None, default=None
        Positive integer. Each entry of the exploration and consolidation schedules of every
        case, and ``number_samples``, is multiplied by one common factor,
        ``min(1, sample_count / largest)``, rounded down, and kept at least one. ``largest`` is
        the largest schedule entry over all cases and both phases. ``None`` sets no limit.
    maximum_iterations : int or None, default=None
        Nonnegative cap on each phase iteration limit of each case. ``None`` sets no limit.
    maximum_function_evaluations : int or None, default=None
        Nonnegative cap on the total evaluation cap (``maximum_function_evaluations``) of each
        case. ``None`` sets no limit.

    Raises
    ------
    ValueError
        If ``sample_count`` is not a positive integer or ``None``, or another limit is not a
        nonnegative integer or ``None``. A Boolean is not an integer here.

    Notes
    -----
    One common factor keeps the ratios between the declared sample counts before rounding, so
    a reduced study still compares the cases at their declared relative sizes. A factor per
    case would make every case equal in size. Rounding down and the minimum of one sample can
    still change a ratio.
    """

    sample_count: int | None = None
    maximum_iterations: int | None = None
    maximum_function_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Validate the limits; the class docstring states their domains."""
        for name, minimum in (
            ("sample_count", 1),
            ("maximum_iterations", 0),
            ("maximum_function_evaluations", 0),
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < minimum
            ):
                qualifier = "a positive" if minimum == 1 else "a nonnegative"
                raise ValueError(f"{name} must be {qualifier} integer or None")


def _number_text(value: float) -> str:
    """Return the shortest decimal text that reads back to ``value``, without an exponent.

    For example, 12.0 gives ``"12"``, 0.5 gives ``"0.5"``, and 1e-7 gives ``"0.0000001"``.
    """
    return np.format_float_positional(value, trim="-")


def _identifier(value: object, name: str, row_number: int) -> str:
    """Return the text of one ``id`` or ``reference_id`` cell.

    Parameters
    ----------
    value : object
        Cell value: text from a delimited-text file, or a workbook value.
    name : str
        ``"id"`` or ``"reference_id"``, for the error message.
    row_number : int
        One-based table row, for the error message.

    Returns
    -------
    str
        Text without surrounding white space, the :func:`_number_text` form of a finite
        number, or empty text for an absent cell.

    Raises
    ------
    ValueError
        If the cell is a Boolean, a nonfinite number, or another value type.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(float(value)):
        return _number_text(float(value))
    raise ValueError(
        f"batch table row {row_number} has an invalid {name} cell {value!r}; an identifier is "
        "text or a finite number"
    )


def _workbook_cell_value(cell: object) -> object:
    """Return the value of one batch worksheet cell, and reject error and date cells.

    Parameters
    ----------
    cell : object
        OpenPyXL cell, read with ``values_only=False``, or an empty cell.

    Returns
    -------
    object
        The cell value: ``None``, text, a number, or a Boolean.

    Raises
    ------
    ValueError
        If the cell holds an Excel error value, such as ``#N/A``, or a date or time.

    Notes
    -----
    In value-only mode, an error cell gives its error text, such as ``"#N/A"``, which a
    reader cannot tell apart from typed text. The cell type ``"e"`` identifies the error.
    """
    value = getattr(cell, "value", None)
    if getattr(cell, "data_type", None) == "e" or isinstance(value, (date, time, timedelta)):
        coordinate = getattr(cell, "coordinate", "?")
        raise ValueError(
            f"batch worksheet cell {coordinate} holds an error or date value {value!r}; use "
            "text, a number, or a Boolean"
        )
    return value


def _parse_value(value: object, *, limits: InputLimits) -> object:
    """Parse one option cell; a blank cell gives ``None``, which inherits the fixed option.

    Parameters
    ----------
    value : object
        Raw cell value from the delimited-text reader or the workbook reader.
    limits : InputLimits
        Text-length, literal-depth, and literal-element limits for the parsed value.

    Returns
    -------
    object
        ``None`` for an empty or white-space-only cell. Otherwise the value of
        :func:`designoptpy.core.io.parse_spreadsheet_value`.
    """
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    return parse_spreadsheet_value(value, limits=limits)


def _csv_rows(
    path: Path,
    limits: InputLimits,
    delimiter: str,
) -> tuple[list[str], list[dict[str, object]]]:
    """Read a delimited-text batch table into headers and row mappings.

    The file rules are those of :func:`read_batch_cases` (Notes).

    Parameters
    ----------
    path : Path
        Existing delimited-text file.
    limits : InputLimits
        Column, row, cell, and text-length limits. The row and cell counts include the header.
    delimiter : str
        One field separator character, such as a comma or a tab.

    Returns
    -------
    tuple[list[str], list[dict[str, object]]]
        Header names in file order and one ``{header: cell text}`` mapping per data row.

    Raises
    ------
    ValueError
        If a limit is exceeded or a row width differs from the header width.
    """
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter=delimiter)
        headers = list(reader.fieldnames or [])
        if len(headers) > limits.maximum_columns:
            raise ValueError(
                f"batch CSV contains {len(headers):,} columns; the configured limit is "
                f"{limits.maximum_columns:,}"
            )
        if any(len(header) > limits.maximum_string_length for header in headers):
            raise ValueError(
                "batch CSV header exceeds the configured "
                f"{limits.maximum_string_length:,}-character cell limit"
            )
        if len(headers) > limits.maximum_cells:
            raise ValueError("batch CSV header exceeds maximum_cells")
        rows: list[dict[str, object]] = []
        for index, row in enumerate(reader, start=2):
            if index > limits.maximum_rows:
                raise ValueError(
                    f"batch CSV exceeds the configured {limits.maximum_rows:,}-row limit"
                )
            if index * len(headers) > limits.maximum_cells:
                raise ValueError("batch CSV exceeds maximum_cells")
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"batch CSV row {index} has a different width from its headers")
            values = cast(dict[str, object], row)
            for value in values.values():
                if isinstance(value, str) and len(value) > limits.maximum_string_length:
                    raise ValueError(
                        f"batch CSV cell contains {len(value):,} characters; the configured "
                        f"limit is {limits.maximum_string_length:,}"
                    )
            rows.append(values)
        return headers, rows


# The delimiter of each text suffix whose delimiter is fixed. ``.txt`` and ``.dat`` detect it.
_TEXT_TABLE_DELIMITERS = {".csv": ",", ".tsv": "\t"}
_DETECTED_TEXT_SUFFIXES = frozenset({".txt", ".dat"})
_WORKBOOK_TABLE_SUFFIXES = frozenset({".xlsx", ".xlsm", ".xltx", ".xltm", ".ods"})
# Delimiter candidates of the header detection, in tie order. A space is never a delimiter.
_DELIMITER_CANDIDATES = ("\t", ";", ",", "|")
_UNSUPPORTED_BATCH_FORMAT = (
    "batch tables must be delimited text (.csv, .tsv, .txt, .dat) or workbooks "
    "(.xlsx, .xlsm, .xltx, .xltm, .ods); save a .xls or .xlsb workbook as .xlsx"
)


def _validate_delimiter(delimiter: object) -> str | None:
    """Return an explicit batch-table delimiter after its kind and value checks.

    Parameters
    ----------
    delimiter : object
        ``None`` or one character.

    Returns
    -------
    str | None
        The unchanged delimiter.

    Raises
    ------
    TypeError
        If ``delimiter`` is neither text nor ``None``.
    ValueError
        If the text is not one ASCII character, or is a double quote, a carriage return, a line
        feed, or NUL. These characters cannot separate fields, because the CSV rules give them
        another meaning.
    """
    if delimiter is None:
        return None
    if not isinstance(delimiter, str):
        raise TypeError("delimiter must be a one-character string or None")
    if len(delimiter) != 1 or not delimiter.isascii() or delimiter in '"\r\n\0':
        raise ValueError(
            "delimiter must be one ASCII character other than a double quote, a line break, or NUL"
        )
    return delimiter


def _detect_delimiter(path: Path) -> str:
    """Return the delimiter of a ``.txt`` or ``.dat`` batch table from its header line.

    The detection rule is in the Notes of :func:`read_batch_cases`. The scan reads the whole
    header line; the file-size limit of :func:`read_batch_cases` bounds it.

    Parameters
    ----------
    path : Path
        Existing delimited-text file.

    Returns
    -------
    str
        Tab, semicolon, comma, or vertical bar.

    Raises
    ------
    ValueError
        If no candidate occurs outside double quotes in the header line, or the file is not
        valid UTF-8.
    """
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = stream.readline().rstrip("\r\n")
    counts = dict.fromkeys(_DELIMITER_CANDIDATES, 0)
    quoted = False
    for character in header:
        if character == '"':
            quoted = not quoted
        elif not quoted and character in counts:
            counts[character] += 1
    # max keeps the first of equal counts, which is the tie order of the candidates.
    best = max(_DELIMITER_CANDIDATES, key=counts.__getitem__)
    if counts[best] == 0:
        raise ValueError(
            "cannot detect the delimiter of the batch table header; separate the header names "
            "with a tab, semicolon, comma, or vertical bar, or pass delimiter"
        )
    return best


def _unread_sheet_titles(path: Path, limits: InputLimits) -> tuple[str, ...]:
    """Return the titles of the workbook sheets that the batch reader does not read.

    The batch reader reads ``worksheets[0]`` of OpenPyXL, which lists the sheets in workbook
    order and leaves out chart sheets. The function reads the sheet titles and relationship
    types from ``xl/workbook.xml`` and ``xl/_rels/workbook.xml.rels``, keeps the first sheet
    that is not a chart sheet, and returns the titles of the other sheets. It checks the
    archive limits first, so that no member expands beyond them.

    Parameters
    ----------
    path : Path
        Existing ``.xlsx``, ``.xlsm``, ``.xltx``, or ``.xltm`` file.
    limits : InputLimits
        Archive member, expanded-byte, and compression-ratio limits.

    Returns
    -------
    tuple[str, ...]
        Titles of the other sheets, in workbook order. A title equal to the kept title is not
        listed. An empty tuple when the archive or its workbook metadata cannot be read; the
        complete preflight then raises its own error for that workbook.

    Notes
    -----
    OpenPyXL also leaves out a sheet without a relationship or without its XML member. Such a
    sheet is kept here when it comes first, and the preflight then raises the same error as a
    preflight of every sheet. So the kept sheet is either the sheet that the reader reads, or a
    sheet whose check fails in both cases.
    """
    relationship_id = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    try:
        validate_workbook_archive(path, limits)
        from defusedxml.ElementTree import parse

        with ZipFile(path) as archive:
            with archive.open("xl/_rels/workbook.xml.rels") as stream:
                relationship_types = {
                    node.attrib.get("Id", ""): node.attrib.get("Type", "")
                    for node in parse(stream).getroot()
                }
            with archive.open("xl/workbook.xml") as stream:
                sheets = [
                    node
                    for node in parse(stream).getroot().iter()
                    if node.tag.rsplit("}", 1)[-1] == "sheet"
                ]
    except (ImportError, OSError, KeyError, ValueError, SyntaxError):
        # The complete preflight reads the same parts first and reports the error.
        return ()
    kept = next(
        (
            sheet.attrib.get("name", "")
            for sheet in sheets
            if "chartsheet" not in relationship_types.get(sheet.attrib.get(relationship_id, ""), "")
        ),
        None,
    )
    return tuple(title for sheet in sheets if (title := sheet.attrib.get("name", "")) != kept)


class _BatchWorkbook(Protocol):
    """Define the workbook members that the batch reader uses.

    An OpenPyXL workbook and a :class:`designoptpy.core.io.OpenDocumentWorkbook` both have
    them, so one row loop reads both formats.
    """

    @property
    def worksheets(self) -> Sequence[Any]:
        """Return the OpenPyXL or OpenDocument sheets in workbook order."""

    def close(self) -> None:
        """Release the workbook."""


def _workbook_rows(
    path: Path,
    limits: InputLimits,
) -> tuple[list[str], list[dict[str, object]]]:
    """Read the first sheet of a workbook batch table and close the workbook.

    The reader uses the cached result of each formula and never evaluates a formula. It reads
    cell objects, so that the cell type identifies error cells. Before OpenPyXL loads an
    Office Open XML workbook, the preflight checks the archive, the shared strings, and the XML
    of the first worksheet only, because the reader never loads the other sheets. For an
    OpenDocument spreadsheet (``.ods``), :func:`designoptpy.core.io.load_opendocument_workbook`
    checks every sheet, because its parser builds every sheet when it opens the file.

    Parameters
    ----------
    path : Path
        Existing ``.xlsx``, ``.xlsm``, ``.xltx``, ``.xltm``, or ``.ods`` file.
    limits : InputLimits
        Worksheet, column, row, cell, and text-length limits.

    Returns
    -------
    tuple[list[str], list[dict[str, object]]]
        Header names from the first row and one ``{header: cell value}`` mapping per later
        row. An empty sheet gives two empty lists. An empty header cell gives empty text.

    Raises
    ------
    ImportError
        If the optional ``openpyxl`` dependency is absent, or, for ``.ods``, python-calamine or
        ``defusedxml``.
    ValueError
        If a limit of the archive or of the first worksheet is exceeded, a row width differs
        from the header width, a header cell is not text, or a cell holds an error value
        or a date. An ``.ods`` workbook also raises when its preflight fails for any sheet.
    """
    workbook: _BatchWorkbook
    if path.suffix.casefold() == ".ods":
        opendocument = load_opendocument_workbook(path, limits)
        worksheet_info = opendocument.worksheet_info
        workbook = opendocument
    else:
        try:
            from openpyxl import load_workbook
        except ImportError as error:
            raise ImportError(
                "Excel batch input requires the optional dependency: "
                "pip install 'designoptpy-core[io]'"
            ) from error
        # Only the first worksheet is read, so the XML of the other sheets is not checked.
        worksheet_info = preflight_workbook_worksheets(
            path, limits, skip_worksheets=_unread_sheet_titles(path, limits)
        )
        workbook = cast(_BatchWorkbook, load_workbook(path, read_only=True, data_only=True))
    try:
        # A saved window state must not choose the study cases, so the first sheet is read.
        worksheet = workbook.worksheets[0]
        info = next((item for item in worksheet_info if item.title == worksheet.title), None)
        values = iter(
            iter_bounded_worksheet_rows(worksheet, limits=limits, values_only=False, info=info)
        )
        try:
            first = [_workbook_cell_value(cell) for cell in next(values)]
        except StopIteration:
            return [], []
        if any(value is not None and not isinstance(value, str) for value in first):
            raise ValueError("batch table headers must be text cells")
        headers = ["" if value is None else str(value) for value in first]
        if len(headers) > limits.maximum_columns:
            raise ValueError(
                f"batch worksheet contains {len(headers):,} columns; the configured limit is "
                f"{limits.maximum_columns:,}"
            )
        if any(len(header) > limits.maximum_string_length for header in headers):
            raise ValueError(
                "batch worksheet header exceeds the configured "
                f"{limits.maximum_string_length:,}-character cell limit"
            )
        rows: list[dict[str, object]] = []
        for cells in values:
            if len(cells) != len(headers):
                raise ValueError("batch worksheet rows must match the header column count")
            row = [_workbook_cell_value(cell) for cell in cells]
            for value in row:
                if isinstance(value, str) and len(value) > limits.maximum_string_length:
                    raise ValueError(
                        f"batch worksheet cell contains {len(value):,} characters; the "
                        f"configured limit is {limits.maximum_string_length:,}"
                    )
            rows.append(dict(zip(headers, row, strict=True)))
        return headers, rows
    finally:
        workbook.close()


def read_batch_cases(
    filename: str | Path,
    *,
    limits: InputLimits | None = None,
    delimiter: str | None = None,
) -> tuple[BatchCase, ...]:
    """Read cases from a delimited-text or workbook batch table.

    The file suffix, compared without letter case, selects the reader:

    ======================================  ====================================================
    Suffix                                  Reader and delimiter when ``delimiter`` is ``None``
    ======================================  ====================================================
    ``.csv``                                delimited text, comma
    ``.tsv``                                delimited text, tab
    ``.txt``, ``.dat``                      delimited text, detected from the header line
    ``.xlsx``, ``.xlsm``, ``.xltx``,        Office Open XML workbook, first worksheet
    ``.xltm``
    ``.ods``                                OpenDocument spreadsheet, first sheet in document
                                            order
    ======================================  ====================================================

    Every other suffix raises ``ValueError``; save a legacy ``.xls`` or binary ``.xlsb``
    workbook as ``.xlsx``. ``.xltx`` and ``.xltm`` are Excel templates in the archive format of
    ``.xlsx`` and ``.xlsm``. Reading ``.xlsm`` and ``.xltm`` runs no macros, and a formula cell
    gives its cached result.

    Parameters
    ----------
    filename : str or pathlib.Path
        Batch table with a suffix of the table above. Workbook support requires the optional
        ``io`` dependencies (``designoptpy-sso[io]``).
    limits : InputLimits or None, default=None
        Limits for the file bytes, rows, columns, cells, text, and option literals. The row
        and cell counts include the header. ``None`` selects ``InputLimits()``.
    delimiter : str or None, default=None
        One ASCII character other than a double quote, a carriage return, a line feed, or NUL.
        It replaces the suffix rule for every delimited-text suffix. ``None`` uses the suffix
        rule.

    Returns
    -------
    tuple of BatchCase
        Cases in row order, with ``from_table=True``. A blank option cell becomes ``None``.
        The ``id`` and ``reference_id`` cells lose surrounding white space; a blank
        ``reference_id`` means no reference. A numeric identifier cell of a workbook gives the
        shortest decimal text that reads back to the same number, without an exponent: 12
        gives ``"12"`` and 1e-7 gives ``"0.0000001"``.

    Raises
    ------
    TypeError
        If ``delimiter`` is neither text nor ``None``, or ``limits`` is not ``InputLimits``.
        Both are checked before any file access.
    ValueError
        If the suffix is unsupported; ``delimiter`` is not a valid character or is given for a
        workbook; the delimiter of a ``.txt`` or ``.dat`` header cannot be detected; a limit is
        exceeded; a row width differs from the header width; a header is blank, repeated, or
        not a text cell; the exact ``id`` and ``reference_id`` headers are absent; an ``id`` is
        blank; an identifier cell is a Boolean or a nonfinite number; or a workbook cell holds
        an error value or a date.
    ImportError
        If workbook input is requested without the optional ``io`` dependencies.

    Notes
    -----
    Delimited text is decoded as UTF-8, and a leading byte order mark is removed. The
    comma-separated values (CSV) rules apply with the selected delimiter: a double quote quotes
    a field, a doubled quote inside it is one quote, and rows are rectangular.

    Delimiter detection (``.txt`` and ``.dat`` without ``delimiter``) reads the header line,
    the text before the first carriage return or line feed. It counts tab, semicolon, comma,
    and vertical bar outside double-quoted text, where a double quote toggles the quoted state.
    The character with the largest count wins; a tie selects the earlier one in that order. The
    header holds only names, so a comma inside a matrix literal of a data row cannot change the
    choice. Every valid header holds at least one delimiter, between ``id`` and
    ``reference_id``. A space is never a delimiter, because a matrix literal such as ``[1 2]``
    holds spaces and a space-separated table cannot hold a blank cell.

    The headers ``id`` and ``reference_id`` are compared exactly, so ``ID`` is an option
    column, not the identifier. Every other header is an option name. The runner checks those
    names later: :func:`batch_sso_stochastic_analysis` rejects a name that the selected SSO
    option record does not define, and :func:`run_batch` passes every name to its runner.
    Repeated identifiers and references that name no case raise when a batch starts.
    """

    path = Path(filename)
    resource_limits = InputLimits() if limits is None else limits
    if not isinstance(resource_limits, InputLimits):
        raise TypeError("limits must be InputLimits or None")
    explicit = _validate_delimiter(delimiter)
    if path.is_file() and path.stat().st_size > resource_limits.maximum_file_bytes:
        raise ValueError(
            f"batch input is {path.stat().st_size:,} bytes; the configured limit is "
            f"{resource_limits.maximum_file_bytes:,} bytes"
        )
    suffix = path.suffix.casefold()
    if suffix in _TEXT_TABLE_DELIMITERS or suffix in _DETECTED_TEXT_SUFFIXES:
        resolved = (
            explicit
            if explicit is not None
            else _TEXT_TABLE_DELIMITERS.get(suffix) or _detect_delimiter(path)
        )
        headers, rows = _csv_rows(path, resource_limits, resolved)
    elif suffix in _WORKBOOK_TABLE_SUFFIXES:
        if explicit is not None:
            raise ValueError(
                "delimiter applies only to delimited text tables (.csv, .tsv, .txt, .dat)"
            )
        headers, rows = _workbook_rows(path, resource_limits)
    else:
        raise ValueError(_UNSUPPORTED_BATCH_FORMAT)
    if any(not header.strip() for header in headers):
        raise ValueError("batch table headers must not be blank")
    if len(set(headers)) != len(headers):
        raise ValueError("batch table headers must be unique")
    required = {"id", "reference_id"}
    if not required.issubset(headers):
        raise ValueError("batch table must contain exact id and reference_id columns")
    option_names = [name for name in headers if name not in required]
    cases: list[BatchCase] = []
    for row_number, row in enumerate(rows, start=2):
        identifier = _identifier(row["id"], "id", row_number)
        if not identifier:
            raise ValueError(f"batch table row {row_number} has an empty id")
        cases.append(
            BatchCase(
                identifier,
                _identifier(row["reference_id"], "reference_id", row_number),
                {
                    name: _parse_value(row.get(name), limits=resource_limits)
                    for name in option_names
                },
                from_table=True,
            )
        )
    return tuple(cases)


def _validate_batch_cases(cases: object) -> tuple[BatchCase, ...]:
    """Validate a batch-case sequence before any run starts.

    Parameters
    ----------
    cases : object
        Sequence of ``BatchCase`` records. Text is rejected.

    Returns
    -------
    tuple[BatchCase, ...]
        The cases in input order.

    Raises
    ------
    TypeError
        If ``cases`` is not a sequence or an item is not a ``BatchCase``.
    ValueError
        If case IDs repeat or a nonempty ``reference_id`` names no case.
    """

    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence):
        raise TypeError("cases must be a sequence of BatchCase instances")
    processed = tuple(cases)
    for index, case in enumerate(processed):
        if not isinstance(case, BatchCase):
            raise TypeError(f"cases[{index}] must be a BatchCase instance")
    identifiers = [case.id for case in processed]
    known = set(identifiers)
    if len(known) != len(identifiers):
        raise ValueError("cases must have unique ids")
    if any(case.reference_id and case.reference_id not in known for case in processed):
        raise ValueError("case reference_id must identify an existing case")
    return processed


def _create_evaluator(
    factory: CaseEvaluatorFactory,
    case: BatchCase,
) -> DesignEvaluator:
    """Call the factory with the case and require a design evaluator result.

    Raises
    ------
    TypeError
        If the factory result does not implement ``DesignEvaluator``. A failure of the factory
        itself propagates unchanged.
    """

    evaluator = factory(case)
    if not isinstance(evaluator, DesignEvaluator):
        raise TypeError("evaluator_factory must return a DesignEvaluator")
    return evaluator


def _run_cases_in_order[ResultT](
    run_case: Callable[[int, np.random.Generator], ResultT],
    count: int,
    baseline: np.random.Generator,
    workers: int,
) -> Iterator[ResultT]:
    """Run batch cases on worker threads and yield their results in case order.

    The module docstring (Parallel cases) states the ordering and failure behavior. At most
    ``workers`` cases are submitted at one time. The calling thread makes each generator copy
    before it submits the case, so every case starts from the state of ``baseline``, as in the
    serial loop. Closing the iterator early waits for the running cases.

    Parameters
    ----------
    run_case : callable
        Function that runs the case with the given zero-based index and generator and returns
        its record. It raises the failure of its case.
    count : int
        Nonnegative number of cases.
    baseline : numpy.random.Generator
        Common starting generator. Each case receives a full copy.
    workers : int
        Number of worker threads, at least two.

    Yields
    ------
    ResultT
        The record of each case, in index order.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running: deque[Future[ResultT]] = deque()
        submitted = 0
        while submitted < count or running:
            while submitted < count and len(running) < workers:
                running.append(pool.submit(run_case, submitted, copy_generator(baseline)))
                submitted += 1
            yield running.popleft().result()


def iter_batch(
    cases: Sequence[BatchCase],
    runner: Callable[..., object],
    *,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: CaseEvaluatorFactory | None = None,
    rng: np.random.Generator | int | None = None,
    workers: int = 1,
) -> Iterator[BatchRun]:
    """Run any function once per case and yield each result as it completes.

    For each case, the runner receives the keywords ``evaluator`` and ``rng`` plus the merged
    options: ``fixed_options``, overridden by the nonblank options of the case. The option
    values are used unchanged; the SSO table cell rules do not apply.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    runner : Callable[..., object]
        Function called once per case with ``evaluator``, ``rng``, and the merged options.
    fixed_options : Mapping[str, object] | None, default=None
        Options of every case. ``None`` gives none.
    evaluator_factory : CaseEvaluatorFactory | None, default=None
        Factory that creates the evaluator of each case. ``None`` passes ``evaluator=None``.
    rng : numpy.random.Generator | int | None, default=None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``; see the module docstring (Common random numbers). A
        supplied Generator does not advance. An integer seed reproduces the starts across
        calls. ``None`` draws fresh operating-system entropy once for the whole batch.
    workers : int, default=1
        Number of threads that run cases at the same time, at least 1. The default runs the
        cases one after the other on the calling thread. A larger value requires a factory and
        a runner that are safe for concurrent calls; see the module docstring (Parallel cases).

    Yields
    ------
    BatchRun
        One runner result paired with its case, in input order.

    Raises
    ------
    TypeError
        If ``cases`` is not a sequence of ``BatchCase``, a factory result is not a
        ``DesignEvaluator``, or ``workers`` is not an integer.
    ValueError
        If case identifiers repeat, a ``reference_id`` names no case, or ``workers`` is below
        one.

    Notes
    -----
    Creating the iterator does no work. The first advancement validates the cases. Each
    advancement then runs one case, and the iterator keeps no completed result, so a caller
    that releases each record bounds the memory. Runner progress stays live. A failure keeps
    its exception type and receives a note with the case ID.
    """

    processed = _validate_batch_cases(cases)
    worker_count = validate_integer(workers, "workers", minimum=1)
    fixed = {} if fixed_options is None else dict(fixed_options)
    baseline = np.random.default_rng(rng)

    def run_case(index: int, generator: np.random.Generator) -> BatchRun:
        """Run case ``index`` with its generator copy; a failure gets a note with the case ID."""
        case = processed[index]
        options = {
            **fixed,
            **{name: value for name, value in case.options.items() if value is not None},
        }
        try:
            evaluator = (
                None if evaluator_factory is None else _create_evaluator(evaluator_factory, case)
            )
            return BatchRun(case, runner(evaluator=evaluator, rng=generator, **options))
        except Exception as error:
            error.add_note(f"batch case ID: {case.id}")
            raise

    if worker_count == 1:
        for index in range(len(processed)):
            completed = run_case(index, copy_generator(baseline))
            yield completed
            del completed
    else:
        yield from _run_cases_in_order(run_case, len(processed), baseline, worker_count)


def batch_sso_stochastic_analysis(
    cases: Sequence[BatchCase] | str | Path,
    evaluator: DesignEvaluator,
    initial_design: object,
    design_space_lower: ArrayLike,
    design_space_upper: ArrayLike,
    *,
    component_layout: ComponentLayout | None = None,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: CaseEvaluatorFactory | None = None,
    box_optimizer: Callable[..., BoxOptimizationResult] = optimize_box,
    box_postprocessor: Callable[[BoxOptimizationResult], BoxRunMetrics] = postprocess_box,
    component_optimizer: Callable[..., ComponentOptimizationResult] = optimize_components,
    component_postprocessor: Callable[[ComponentOptimizationResult], ComponentRunMetrics] = (
        postprocess_components
    ),
    input_limits: InputLimits | None = None,
    rng: np.random.Generator | int | None = None,
    case_limits: BatchCaseLimits | None = None,
    workers: int = 1,
) -> BatchSsoResult:
    """Run box or component solution space optimization (SSO) per case and keep all results.

    This is the collecting form of :func:`iter_batch_sso_stochastic_analysis`, which documents
    every parameter, error, and warning. The two give the same cases, spaces, and metrics.
    This form keeps every complete optimization result until it returns. To process each case
    as it completes, or to keep metrics only, use the iterator.

    Parameters
    ----------
    cases : sequence of BatchCase or str or pathlib.Path
        Constructed cases, or the path of a batch table.
    evaluator : DesignEvaluator
        Evaluator of every case without ``evaluator_factory``.
    initial_design : object
        Initial design for the optimizer.
    design_space_lower, design_space_upper : array-like, shape (n_variables,)
        Design space bounds.
    component_layout : ComponentLayout or None, default=None
        A layout selects component SSO; ``None`` selects box SSO.
    fixed_options : mapping or None, default=None
        Options of every case, overridden by the nonblank case options.
    evaluator_factory : CaseEvaluatorFactory or None, default=None
        Factory of one evaluator per case.
    box_optimizer, component_optimizer : callable
        Optimizer of the selected workflow. The defaults are :func:`optimize_box` and
        :func:`~designoptpy.sso.optimize_components`.
    box_postprocessor, component_postprocessor : callable
        Function that converts an optimization result into its metrics. The defaults are
        :func:`postprocess_box` and :func:`~designoptpy.sso.postprocess_components`.
    input_limits : InputLimits or None, default=None
        Limits for a batch table path.
    rng : numpy.random.Generator or int or None, default=None
        Source of the common starting generator.
    case_limits : BatchCaseLimits or None, default=None
        Common limits on the executed options of every case. ``None`` applies no limit.
    workers : int, default=1
        Number of threads that run cases at the same time.

    Returns
    -------
    BatchSsoResult
        Cases, final solution spaces, metrics, and complete optimization results, in case
        order.
    """
    processed: list[BatchCase] = []
    solutions: list[object] = []
    metrics: list[SsoMetrics] = []
    optimization_results: list[SsoResult] = []
    for completed in iter_batch_sso_stochastic_analysis(
        cases,
        evaluator,
        initial_design,
        design_space_lower,
        design_space_upper,
        component_layout=component_layout,
        fixed_options=fixed_options,
        evaluator_factory=evaluator_factory,
        box_optimizer=box_optimizer,
        box_postprocessor=box_postprocessor,
        component_optimizer=component_optimizer,
        component_postprocessor=component_postprocessor,
        input_limits=input_limits,
        rng=rng,
        case_limits=case_limits,
        workers=workers,
    ):
        processed.append(completed.case)
        solutions.append(completed.solution_space)
        metrics.append(completed.metrics)
        optimization_results.append(cast(SsoResult, completed.optimization_result))
    return BatchSsoResult(
        tuple(processed), tuple(solutions), tuple(metrics), tuple(optimization_results)
    )


def run_batch(
    cases: Sequence[BatchCase],
    runner: Callable[..., object],
    *,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: CaseEvaluatorFactory | None = None,
    rng: np.random.Generator | int | None = None,
    workers: int = 1,
) -> BatchResult:
    """Run any function once per case and keep every result.

    This is the collecting form of :func:`iter_batch`, which documents every parameter and
    error. This form keeps every result until it returns; to process each case as it
    completes, use the iterator.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    runner : callable
        Function called once per case with ``evaluator``, ``rng``, and the merged options.
    fixed_options : mapping or None, default=None
        Options of every case, overridden by the nonblank case options.
    evaluator_factory : CaseEvaluatorFactory or None, default=None
        Factory of one evaluator per case. ``None`` passes ``evaluator=None``.
    rng : numpy.random.Generator or int or None, default=None
        Source of the common starting generator.
    workers : int, default=1
        Number of threads that run cases at the same time.

    Returns
    -------
    BatchResult
        Runner results paired with their cases, in input order.
    """
    return BatchResult(
        tuple(
            iter_batch(
                cases,
                runner,
                fixed_options=fixed_options,
                evaluator_factory=evaluator_factory,
                rng=rng,
                workers=workers,
            )
        )
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DescriptiveStatistics(ImmutableArrayRecord):
    """Summary of finite scalar observations, with unavailable observations counted apart.

    Attributes
    ----------
    count : int
        Number of available finite observations.
    missing : int
        Number of unavailable observations (``None``).
    mean : float or None
        Arithmetic mean of the available observations. ``None`` without an observation.
    sample_variance : float or None
        Unbiased sample variance with the divisor ``count - 1``. ``None`` below two
        observations.
    standard_error : float or None
        Standard error of the mean, ``sqrt(sample_variance) / sqrt(count)``. It assumes
        independent observations. ``None`` below two observations.
    minimum, maximum : float or None
        Smallest and largest available observation. ``None`` without an observation.

    Notes
    -----
    With fewer than two observations no variation can be estimated, so the variance and the
    standard error are ``None``, not zero.
    """

    count: int
    missing: int
    mean: float | None
    sample_variance: float | None
    standard_error: float | None
    minimum: float | None
    maximum: float | None


def _statistical_observation(value: object) -> float | None:
    """Return an optional observation as a float, which can be NaN or infinite, or ``None``.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number. NumPy integer and floating scalars are
        real numbers.
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("statistical observations must be real numbers or None")
    return float(value)


def descriptive_statistics(values: Iterable[float | None]) -> DescriptiveStatistics:
    """Return the count, mean, sample variance, standard error, and range of observations.

    ``None`` is an unavailable observation, such as a failed run: it adds one to ``missing``
    and takes no part in the estimates.

    Parameters
    ----------
    values : Iterable[float | None]
        Observations in any order, each a finite real number or ``None``.

    Returns
    -------
    DescriptiveStatistics
        ``count`` and ``missing`` always. ``mean``, ``minimum``, and ``maximum`` from one
        available observation, ``sample_variance`` and ``standard_error`` from two. An
        estimate that the observations cannot identify is ``None``.

    Raises
    ------
    TypeError
        If an observation is a Boolean or not a real number.
    ValueError
        If an observation is NaN or infinite, or the observations span more than the float64
        range allows: a centered difference, the scaled central moment, the mean, or the
        variance overflows, or a positive variance underflows to zero.

    Notes
    -----
    NaN in an outcome is a defect, not a missing run, so it raises instead of being skipped.

    The function updates the mean and the central sum of squares once per observation
    (Welford's recurrence). It centers every value at the first observation, so a small
    spread around a large offset keeps its digits. It stores the central sum divided by the
    square of the largest update so far, and restores that scale only after the division by
    ``count - 1``, so no intermediate sum overflows.

    Examples
    --------
    >>> summary = descriptive_statistics([1e9 + 1, 1e9 + 2, 1e9 + 3, None])
    >>> summary.count, summary.missing, summary.mean, summary.sample_variance
    (3, 1, 1000000002.0, 1.0)
    """
    count = 0
    missing = 0
    origin: float | None = None
    centered_mean = 0.0
    moment_scale = 0.0
    scaled_m2 = 0.0
    minimum = math.inf
    maximum = -math.inf
    for item in values:
        value = _statistical_observation(item)
        if value is None:
            missing += 1
            continue
        if not math.isfinite(value):
            raise ValueError("statistical observations must be finite or unavailable")
        count += 1
        if origin is None:
            origin = value
        centered = value - origin
        delta = centered - centered_mean
        centered_mean += delta / count
        remainder = centered - centered_mean
        if not all(math.isfinite(part) for part in (centered, delta, centered_mean, remainder)):
            raise ValueError("statistical centered differences exceed the floating-point range")
        # Welford adds delta * remainder to the central sum. Store that sum divided by a common
        # squared scale, and rescale it when a larger update arrives.
        update_scale = max(abs(delta), abs(remainder))
        if update_scale > moment_scale:
            ratio = moment_scale / update_scale
            scaled_m2 = (scaled_m2 * ratio) * ratio
            moment_scale = update_scale
        if moment_scale > 0.0:
            scaled_m2 += (delta / moment_scale) * (remainder / moment_scale)
        minimum = min(minimum, value)
        maximum = max(maximum, value)
        if not math.isfinite(scaled_m2):
            raise ValueError("statistical moments exceed the floating-point range")
    mean = None if origin is None else origin + centered_mean
    # Divide before restoring the squared scale: the unscaled central sum need not fit in float64.
    variance = (moment_scale * (scaled_m2 / (count - 1))) * moment_scale if count >= 2 else None
    if (mean is not None and not math.isfinite(mean)) or (
        variance is not None
        and (
            not math.isfinite(variance)
            or variance < 0.0
            or (variance == 0.0 and minimum != maximum)
        )
    ):
        raise ValueError(
            "statistical mean or sample variance is not representable without overflow or "
            "positive-variance underflow"
        )
    return DescriptiveStatistics(
        count=count,
        missing=missing,
        mean=mean,
        sample_variance=variance,
        standard_error=None if variance is None else math.sqrt(variance) / math.sqrt(count),
        minimum=minimum if count > 0 else None,
        maximum=maximum if count > 0 else None,
    )


def paired_difference_statistics(
    pairs: Iterable[tuple[float | None, float | None]],
) -> DescriptiveStatistics:
    """Return the statistics of the paired differences ``case - reference``.

    Each pair holds the outcomes of one case and of its reference from the same replicate, so
    the pairing keeps the covariance term of common random numbers (see the module
    docstring). A pair with an unavailable member gives an unavailable difference, which adds
    one to ``missing``.

    Parameters
    ----------
    pairs : Iterable[tuple[float | None, float | None]]
        ``(case, reference)`` pairs, one per replicate. Each member is a finite real number or
        ``None``.

    Returns
    -------
    DescriptiveStatistics
        :func:`descriptive_statistics` of the differences ``case - reference``.

    Raises
    ------
    TypeError
        If a member is a Boolean or not a real number.
    ValueError
        If a member is NaN or infinite, checked for every pair before any difference is
        summarized, or if :func:`descriptive_statistics` rejects the differences, for example
        a difference that overflows to infinity.
    """
    differences: list[float | None] = []
    for case_value, reference_value in pairs:
        case = _statistical_observation(case_value)
        reference = _statistical_observation(reference_value)
        if any(value is not None and not math.isfinite(value) for value in (case, reference)):
            raise ValueError("paired observations must be finite or unavailable")
        differences.append(None if case is None or reference is None else case - reference)
    return descriptive_statistics(differences)


# Configured-function fields that accept bound keywords through "<field>_options".
_CONFIGURED_FUNCTIONS = frozenset(
    {
        "sampler",
        "padding_sampler",
        "growth_adaptation",
        "geometry_change",
        "trimming_orderer",
        "leanness_orderer",
        "trimmer",
        "measure",
        "candidate_sampler",
        "cut_cost",
        "component_choice",
        "optimal_choice",
    }
)


_DEFAULT_BOX_CALLBACKS: Mapping[str, object] = {
    "sampler": sample_box,
    "growth_adaptation": growth_rate_adaptation_volume,
    "trimming_orderer": trimming_order,
    "leanness_orderer": trimming_order,
    "trimmer": trim_box,
    "measure": box_measure_volume,
}

_DEFAULT_COMPONENT_CALLBACKS: Mapping[str, object] = {
    "padding_sampler": sample_box,
    "growth_adaptation": growth_rate_adaptation_volume,
    "trimming_orderer": trimming_order,
    "leanness_orderer": trimming_order,
    "trimmer": trim_components,
    "candidate_sampler": sample_individual_feasible,
    "cut_cost": preserve_viable_cut_cost,
    "component_choice": balanced_component_choice,
    "optimal_choice": choose_component_trim_result,
}

_NESTED_CALLBACK_DEFAULTS: Mapping[str, object] = {
    "sampler": sample_box,
    "measure": box_measure_volume,
    "cut_cost": preserve_viable_cut_cost,
    "component_choice": balanced_component_choice,
    "optimal_choice": choose_component_trim_result,
    "candidate_sampler": sample_individual_feasible,
}

# Keywords inside a configured-function options value that hold the options of a nested
# configured function, and the keyword of that nested function. Each name is
# "<keyword>_options". The sampler keyword is the exception: the samplers name their options
# sampling_method_options.
_NESTED_CALLBACK_OPTIONS = {
    "sampling_method_options": "sampler",
    "measure_options": "measure",
    "cut_cost_options": "cut_cost",
    "component_choice_options": "component_choice",
    "optimal_choice_options": "optimal_choice",
    "candidate_sampler_options": "candidate_sampler",
}

# The workflow passes these values to callbacks. Batch callback options cannot set them,
# so one source owns each work cap and the random generator. Each value names the SSO option
# or call argument that sets the corresponding value.
_WORKFLOW_CALLBACK_VALUES: Mapping[str, str] = {
    "controls": "the SSO cap options",
    "maximum_passes": "maximum_trimming_passes",
    "maximum_evaluations": "maximum_sampler_evaluations",
    "maximum_padding": "maximum_padding",
    "geometry_work": "geometry_work",
    "retain_diagnostics": "save_trimming_diagnostics",
    "rng": "the rng argument of the optimizer or batch call",
}

# Work caps for which an infinite value means "no limit" (None in the option records).
_UNLIMITED_WHEN_INFINITE = frozenset(
    {
        "maximum_function_evaluations",
        "maximum_exploration_evaluations",
        "maximum_consolidation_evaluations",
        "maximum_trimming_passes",
        "maximum_sampler_evaluations",
        "maximum_reused_samples",
    }
)

# Text options and the enumeration whose exact member value each one names.
_ENUMERATED_OPTIONS: Mapping[str, type[StrEnum]] = {
    "requirement_space": RequirementSpace,
    "apply_leanness": LeannessPolicy,
    "trimming_passes": TrimmingPasses,
    "trimming_order": TrimmingOrderMode,
    "leanness_order": TrimmingOrderMode,
}

# Canonical text values of growth_adaptation and the built-in policy that each one names. The
# texts are the DesignOptRs GrowthAdaptation names, so one table cell selects the same policy
# in both implementations.
_GROWTH_ADAPTATION_POLICIES: Mapping[str, GrowthAdaptationStrategy] = {
    "linear": growth_rate_adaptation_linear,
    "volume": growth_rate_adaptation_volume,
    "volume-conservative": growth_rate_adaptation_volume_conservative,
}


class _SetNone:
    """Mark a table cell ``[]``, which sets an optional option field to ``None``.

    A blank cell is ``None`` and inherits the fixed option, while ``[]`` replaces the fixed
    value with ``None``. The two meanings must stay distinct until the fixed and the case
    options are merged, so :func:`_options_from_table` returns this marker for ``[]`` and
    :func:`_build_options` resolves it.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        """Return ``"[]"``, the table text that the marker stands for."""
        return "[]"


_SET_NONE = _SetNone()


def _accepted_option_names(option_type: type[BoxSsoOptions | ComponentSsoOptions]) -> set[str]:
    """Return the init fields of ``option_type`` and ``<field>_options`` of its functions."""
    names = {field.name for field in fields(option_type) if field.init}
    return names | {f"{name}_options" for name in names & _CONFIGURED_FUNCTIONS}


def _options_from_table[OptionsT: (BoxSsoOptions, ComponentSsoOptions)](
    columns: Mapping[str, object],
    option_type: type[OptionsT],
) -> dict[str, object]:
    """Check the option names of one table row and apply the table cell rules to its values.

    The function checks every name before it converts a value, so an unknown name fails also
    when its cell is blank. Names are compared exactly, and no name has an alias.

    Parameters
    ----------
    columns : mapping
        Option names and parsed cell values. A ``None`` value is a blank cell.
    option_type : type[BoxSsoOptions] | type[ComponentSsoOptions]
        Option record that the values configure.

    Returns
    -------
    dict[str, object]
        The same names, in input order, for :func:`_build_options`. A blank cell stays
        ``None``, a cell ``[]`` becomes the :class:`_SetNone` marker, and every other value goes
        through :func:`_table_value`.

    Raises
    ------
    ValueError
        If a name is not an option of ``option_type``. The message lists every unknown name.
    """
    accepted = _accepted_option_names(option_type)
    unknown = sorted(name for name in columns if name not in accepted)
    if unknown:
        raise ValueError(f"unknown batch table columns for {option_type.__name__}: {unknown}")
    converted: dict[str, object] = {}
    for name, value in columns.items():
        if value is None:
            converted[name] = None
        elif isinstance(value, np.ndarray) and value.size == 0:
            converted[name] = _SET_NONE
        else:
            converted[name] = _table_value(value)
    return converted


def _table_value(value: object) -> object:
    """Convert one parsed spreadsheet value to the form that the SSO option records expect.

    The spreadsheet literal parser reads every number as a float, every ``[...]`` literal as a
    two-dimensional matrix, and every ``{...}`` literal as a list of rows. Option records need
    integer counts, one-dimensional schedules, and flat lists. The function applies these
    rules, recursively, to every value inside a container:

    - A finite whole float becomes the equal ``int``. Other floats stay unchanged.
    - A numeric array with one row or one column, or with one dimension, becomes a tuple of
      converted entries, so ``[2 4]`` and ``[2;4]`` both give ``(2, 4)``. Other nonempty
      arrays stay unchanged.
    - An empty array inside a container becomes ``None``.
    - A list of one row, the parsed form of ``{a,b}``, becomes the flat list ``[a, b]``. A
      list of several rows keeps its rows, so ``{'a',1;'b',2}`` gives ``[['a', 1], ['b', 2]]``.
    - A tuple that holds one tuple becomes the flat tuple of its converted entries, because a
      ``BatchCase`` stores the cell ``{2,4}`` as the read-only copy ``((2.0, 4.0),)``.
    - Other lists and tuples keep their type, and a mapping keeps its keys; their items
      convert. Every other value stays unchanged.

    Every rule keeps the meaning of the cell: a whole float and its integer compare equal, and a
    vector keeps its entries in order.
    """
    if isinstance(value, float):
        return int(value) if value.is_integer() else value
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        if value.ndim == 1 or (value.ndim == 2 and min(value.shape) == 1):
            return tuple(_table_value(entry.item()) for entry in value.reshape(-1))
        return value
    if isinstance(value, Mapping):
        return {key: _table_value(item) for key, item in value.items()}
    if isinstance(value, list):
        rows = [item for item in value if isinstance(item, list)]
        if value and len(rows) == len(value):
            if len(rows) == 1:
                return [_table_value(item) for item in rows[0]]
            return [[_table_value(item) for item in row] for row in rows]
        return [_table_value(item) for item in value]
    if isinstance(value, tuple):
        if len(value) == 1 and isinstance(value[0], tuple):
            return tuple(_table_value(item) for item in value[0])
        return tuple(_table_value(item) for item in value)
    return value


def _admits_none(option_type: type[BoxSsoOptions | ComponentSsoOptions], name: str) -> bool:
    """Return whether the declared type of field ``name`` of ``option_type`` includes ``None``."""
    declared = next(item.type for item in fields(option_type) if item.name == name)
    return re.search(r"\bNone\b", str(declared)) is not None


def _enum_value(name: str, value: object) -> object:
    """Convert the infinity, enumeration, and policy-name values of the table cell rules.

    Positive infinity of a work cap in :data:`_UNLIMITED_WHEN_INFINITE` becomes ``None`` (no
    limit). Text of an enumerated option becomes the member that it names, and a
    ``growth_adaptation`` text becomes the policy of :data:`_GROWTH_ADAPTATION_POLICIES`. Every
    other value stays unchanged, so the option record rejects ``-inf``, NaN, and infinity for
    another option.

    Parameters
    ----------
    name : str
        Option field name.
    value : object
        Option value.

    Returns
    -------
    object
        The converted value, or ``value`` unchanged when no rule applies.

    Raises
    ------
    ValueError
        If a text value names no member of its enumeration, or a ``growth_adaptation`` text
        names none of the three policies.
    TypeError
        If a ``growth_adaptation`` value is neither text, a callable, nor ``None``.
    """
    if name in _UNLIMITED_WHEN_INFINITE and isinstance(value, Real) and value == np.inf:
        return None
    enumeration = _ENUMERATED_OPTIONS.get(name)
    if enumeration is not None and isinstance(value, str):
        return parse_choice(value, enumeration, name=name)
    if name == "growth_adaptation" and not (value is None or callable(value)):
        if not isinstance(value, str):
            names = "'linear', 'volume', or 'volume-conservative'"
            raise TypeError(f"growth_adaptation must be callable, None, or the text {names}")
        return _GROWTH_ADAPTATION_POLICIES[
            parse_choice(value, _GROWTH_ADAPTATION_POLICIES, name="growth_adaptation")
        ]
    return value


def _build_options[OptionsT: (BoxSsoOptions, ComponentSsoOptions)](
    option_type: type[OptionsT],
    fixed: Mapping[str, object],
    specific: Mapping[str, object],
) -> OptionsT:
    """Merge fixed and case options, bind configured functions, and build one option record.

    A case value replaces the fixed value of the same name. A blank (``None``) case value keeps
    the fixed value, or the option default without a fixed value. The :class:`_SetNone` marker
    replaces the fixed value with ``None``. A ``<field>_options`` entry binds its keywords to
    the configured function with :func:`_configure_callback`; without a function in the
    options, the built-in default function of that field receives them. A given component
    ``padding_sampler`` is also bound as the ``sampler`` keyword of the candidate sampler,
    unless the candidate-sampler options set ``sampler`` themselves or are positional.

    Parameters
    ----------
    option_type : type[BoxSsoOptions] | type[ComponentSsoOptions]
        Option record to construct.
    fixed : Mapping[str, object]
        Options applied to every case.
    specific : Mapping[str, object]
        Case options that override ``fixed``.

    Returns
    -------
    BoxSsoOptions | ComponentSsoOptions
        Validated option record of ``option_type``.

    Raises
    ------
    ValueError
        If an option name is unknown, ``[]`` sets a field that has no ``None`` setting,
        nonempty ``<field>_options`` meet a field without a function and without a built-in
        default, configured function options set a value that the workflow passes, or an
        option validator rejects a value.
    TypeError
        If options are given for a value that cannot be called, or an option validator
        rejects a value. An invalid option value raises ``ValueError`` or ``TypeError``,
        depending on the option and the value.
    """
    accepted = {field.name for field in fields(option_type) if field.init}
    combined = {
        **fixed,
        **{
            name: value
            for name, value in specific.items()
            if value is not None or name not in fixed
        },
    }
    values: dict[str, object] = {}
    unknown: list[str] = []
    callback_options: dict[str, object] = {}
    candidate_inherits_padding = False
    for name, value in combined.items():
        callback_name = name.removesuffix("_options")
        # A field of the record takes precedence over the keyword rule of a function.
        if (
            name not in accepted
            and name.endswith("_options")
            and callback_name in _CONFIGURED_FUNCTIONS
        ):
            if callback_name not in accepted:
                unknown.append(name)
            elif value is not _SET_NONE:
                callback_options[callback_name] = value
            continue
        if name not in accepted:
            unknown.append(name)
        elif value is _SET_NONE:
            if not _admits_none(option_type, name):
                raise ValueError(f"{name} has no None setting, so a table cell [] cannot set it")
            values[name] = None
        elif value is not None:
            values[name] = _enum_value(name, value)
    if unknown:
        raise ValueError(f"unsupported batch SSO options: {sorted(unknown)}")
    defaults = (
        _DEFAULT_COMPONENT_CALLBACKS
        if option_type is ComponentSsoOptions
        else _DEFAULT_BOX_CALLBACKS
    )
    for callback_name in callback_options:
        if callback_name in defaults:
            values.setdefault(callback_name, defaults[callback_name])
    if option_type is ComponentSsoOptions and "candidate_sampler" in callback_options:
        values.setdefault("candidate_sampler", sample_individual_feasible)
    if option_type is ComponentSsoOptions and "padding_sampler" in values:
        candidate_options = callback_options.get("candidate_sampler")
        candidate_keywords = _callback_keywords(
            candidate_options, callback_name="candidate_sampler"
        )
        if candidate_keywords is not None and "sampler" not in candidate_keywords:
            candidate_keywords["sampler"] = values["padding_sampler"]
            callback_options["candidate_sampler"] = candidate_keywords
            values.setdefault("candidate_sampler", sample_individual_feasible)
            candidate_inherits_padding = True
        elif candidate_options is None:
            callback_options["candidate_sampler"] = {"sampler": values["padding_sampler"]}
            values.setdefault("candidate_sampler", sample_individual_feasible)
            candidate_inherits_padding = True
    callback_order = sorted(
        callback_options,
        key=lambda name: {
            "padding_sampler": 0,
            "sampler": 0,
            "candidate_sampler": 1,
            "trimmer": 2,
        }.get(name, 1),
    )
    for callback_name in callback_order:
        raw_options = callback_options[callback_name]
        callback = values.get(callback_name)
        if callback is None:
            if raw_options:
                raise ValueError(
                    f"{callback_name}_options needs its configured function: Python has no "
                    "built-in function that takes these options"
                )
            continue
        if (
            callback_name == "candidate_sampler"
            and candidate_inherits_padding
            and isinstance(raw_options, Mapping)
        ):
            raw_options = {**raw_options, "sampler": values["padding_sampler"]}
        values[callback_name] = _configure_callback(
            callback,
            raw_options,
            callback_name=callback_name,
        )
    return option_type(**cast(dict[str, Any], values))


def sso_stochastic_options(
    solution_space_type: str,
    options: Mapping[str, object] | None = None,
    **keywords: object,
) -> BoxSsoOptions | ComponentSsoOptions:
    """Build validated solution space optimization (SSO) options from batch-table names.

    The names and values follow the batch table and table cell rules of the module docstring.
    For example, ``5.0`` sets an integer count, an empty array (the parsed cell ``[]``) sets a
    field to ``None``, and the text ``volume`` of ``growth_adaptation`` selects
    :func:`~designoptpy.sso.growth_rate_adaptation_volume`. Each ``<field>_options`` value is
    bound to its configured function in a closure, so an option cell is never ignored.

    Parameters
    ----------
    solution_space_type : {"box", "component"}
        Option record to build, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    options : mapping or None, default=None
        Option names and values. A ``None`` value is blank and keeps the option default, as an
        empty batch cell does. Use ``"off"``, not ``None``, to disable ``logging_level``
        records.
    **keywords : object
        Option values that replace equal names in ``options``, with the same ``None`` rule.

    Returns
    -------
    BoxSsoOptions or ComponentSsoOptions
        Validated option record.

    Raises
    ------
    ValueError
        If ``solution_space_type`` is not ``"box"`` or ``"component"``, an option name is
        unknown, ``<field>_options`` are given for a field without a function and without a
        built-in default (such as ``geometry_change``), configured-function options set a
        value that the workflow passes, or an option validator rejects a value.
    TypeError
        If options are given for a value that cannot be called, or an option validator
        rejects a value. An invalid option value raises ``ValueError`` or ``TypeError``,
        depending on the option and the value.

    Examples
    --------
    >>> options = sso_stochastic_options(
    ...     "box", {"maximum_iterations": 5.0, "growth_adaptation": "Volume"},
    ...     maximum_function_evaluations=float("inf"))
    >>> options.maximum_iterations, options.maximum_function_evaluations
    (5, None)
    >>> options.growth_adaptation.__name__
    'growth_rate_adaptation_volume'
    """

    supplied = {**dict(options or {}), **keywords}
    mode = parse_choice(solution_space_type, ("box", "component"), name="solution_space_type")
    if mode == "box":
        return _build_options(BoxSsoOptions, {}, _options_from_table(supplied, BoxSsoOptions))
    return _build_options(
        ComponentSsoOptions, {}, _options_from_table(supplied, ComponentSsoOptions)
    )


def _callback_keywords(
    raw_options: object,
    *,
    callback_name: str = "callback",
) -> dict[str, object] | None:
    """Return the keywords of a configured-function options value.

    Three forms name keywords. A mapping maps names to values. A flat sequence alternates names
    and values, such as ``("passes", "full", "slack", 0.1)``; the one-row table cell
    ``{'passes','full','slack',0.1}`` gives this form after :func:`_table_value`. A sequence of
    rows holds exactly one name and one value per row, such as the table cell
    ``{'passes','full';'slack',0.1}``. A later repeated name replaces the earlier one.

    Parameters
    ----------
    raw_options : object
        Options in one of the forms above.
    callback_name : str, default="callback"
        Configured function name used in error messages.

    Returns
    -------
    dict[str, object] | None
        Keywords with their values, or ``None`` when ``raw_options`` has none of the forms.
        Each name stays exactly as given. The text values of ``passes`` and ``mode`` become
        :class:`TrimmingPasses` and :class:`TrimmingOrderMode` members. For
        ``candidate_sampler``, ``maximum_batches`` is a positive integer, and
        ``maximum_refill_batch_size`` is a positive integer or ``None`` (no cap), which
        infinity also gives.

    Raises
    ------
    ValueError
        If an option sets a value that the workflow passes to callbacks, such as a work cap
        or the random generator; the message names the SSO option to use. If a ``passes`` or
        ``mode`` text names no member. If a candidate-sampler ``maximum_batches`` is infinite,
        ``None``, or below one, or a ``maximum_refill_batch_size`` is below one.
    TypeError
        If a candidate-sampler cap is not an integer, for example ``2.5``, ``-inf``, or NaN.

    Notes
    -----
    These checks reject a wrong value before model work, instead of at the first call of the
    configured function. ``maximum_batches`` has no unlimited setting, because a rejection
    sampler without a batch cap need not end on an empty region;
    ``maximum_sampler_evaluations`` caps the total proposal count.
    """

    def item(name: str, value: object) -> tuple[str, object]:
        """Check one keyword and convert its value under the rules of the enclosing function."""
        if name in _WORKFLOW_CALLBACK_VALUES:
            raise ValueError(
                f"{callback_name} options cannot set {name!r}: the workflow passes it to the "
                f"callback; set {_WORKFLOW_CALLBACK_VALUES[name]} instead"
            )
        if name == "passes" and isinstance(value, str):
            value = parse_choice(value, TrimmingPasses, name=f"{callback_name} options passes")
        elif name == "mode" and isinstance(value, str):
            value = parse_choice(value, TrimmingOrderMode, name=f"{callback_name} options mode")
        elif callback_name == "candidate_sampler" and name == "maximum_batches":
            if value is None or (isinstance(value, Real) and math.isinf(float(value))):
                raise ValueError(
                    "candidate_sampler_options maximum_batches must be a finite positive "
                    "integer: DesignOptPy has no unlimited batch count, and "
                    "maximum_sampler_evaluations caps the proposals"
                )
            value = validate_integer(value, "candidate_sampler_options maximum_batches", minimum=1)
        elif callback_name == "candidate_sampler" and name == "maximum_refill_batch_size":
            if not isinstance(value, bool) and isinstance(value, Real) and value == math.inf:
                value = None
            elif value is not None:
                value = validate_integer(
                    value, "candidate_sampler_options maximum_refill_batch_size", minimum=1
                )
        return name, value

    pairs: list[tuple[object, object]] | None = None
    if isinstance(raw_options, Mapping):
        pairs = list(raw_options.items())
    elif isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)):
        options = tuple(raw_options)
        rows = [
            row
            for row in options
            if isinstance(row, Sequence) and not isinstance(row, (str, bytes))
        ]
        if (
            options
            and len(rows) == len(options)
            and all(len(row) == 2 and isinstance(row[0], str) for row in rows)
        ):
            pairs = [(row[0], row[1]) for row in rows]
        elif (
            len(rows) == len(options) == 1
            and len(rows[0]) % 2 == 0
            and all(isinstance(name, str) for name in rows[0][::2])
        ):
            pairs = list(zip(rows[0][::2], rows[0][1::2], strict=True))
        elif len(options) % 2 == 0 and all(isinstance(name, str) for name in options[::2]):
            pairs = list(zip(options[::2], options[1::2], strict=True))
    if pairs is None:
        return None
    # A later repeated name replaces the earlier one before the checks, so only the kept value
    # must be valid.
    kept = {str(name): value for name, value in pairs}
    return dict(item(name, value) for name, value in kept.items())


def _configure_callback(
    callback: object,
    raw_options: object,
    *,
    callback_name: str = "callback",
) -> object:
    """Return a closure that applies bound options on every call of a configured function.

    The keyword forms of :func:`_callback_keywords` bind keywords. A bound keyword replaces a
    workflow keyword of the same name, such as ``passes`` or ``slack``. A nested
    ``<keyword>_options`` entry binds its own options to the nested function, or to the
    built-in default of that keyword. A sequence that is not a keyword form is appended to the
    positional arguments.

    Parameters
    ----------
    callback : object
        Configured function to wrap.
    raw_options : object
        ``None`` or an empty sequence (no binding), a keyword form, or a positional sequence.
    callback_name : str, default="callback"
        Configured function name, for error messages.

    Returns
    -------
    object
        ``callback`` unchanged without options; otherwise a wrapper with the same name and
        documentation.

    Raises
    ------
    TypeError
        If options are given for a value that cannot be called, or ``raw_options`` is neither
        a mapping nor a sequence.
    ValueError
        If an option sets a value that the workflow passes.
    """

    if raw_options is None or (
        isinstance(raw_options, Sequence)
        and not isinstance(raw_options, (str, bytes))
        and len(raw_options) == 0
    ):
        return callback
    if not callable(callback):
        raise TypeError("callback options require a callable callback")
    configured_callback = cast(Callable[..., object], callback)

    def bind_nested(mapping: dict[str, object]) -> dict[str, object]:
        """Bind each nested ``<keyword>_options`` entry of ``mapping`` in place; return ``mapping``.

        The entry is removed, and its target function, the one in ``mapping`` or the default of
        :data:`_NESTED_CALLBACK_DEFAULTS`, is replaced by a wrapper that binds the options.
        """
        for options_name, target_name in _NESTED_CALLBACK_OPTIONS.items():
            if options_name not in mapping:
                continue
            nested_options = mapping.pop(options_name)
            nested_callback = mapping.get(
                target_name,
                _NESTED_CALLBACK_DEFAULTS[target_name],
            )
            mapping[target_name] = _configure_callback(
                nested_callback,
                nested_options,
                callback_name=target_name,
            )
        return mapping

    keywords = _callback_keywords(raw_options, callback_name=callback_name)
    if keywords is not None:
        keywords = bind_nested(keywords)

        @wraps(configured_callback)
        def configured_keywords(*args: object, **kwargs: object) -> object:
            """Call the configured function; bound keywords replace equal workflow keywords."""
            return configured_callback(*args, **{**kwargs, **keywords})

        return configured_keywords
    if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)):
        options = tuple(raw_options)

        @wraps(configured_callback)
        def configured_positional(*args: object, **kwargs: object) -> object:
            """Call the configured function with ``options`` after the workflow arguments."""
            return configured_callback(*args, *options, **kwargs)

        return configured_positional
    raise TypeError("callback options must be a mapping or a sequence")


def _scaled_schedule(schedule: Schedule, scale: float) -> Schedule:
    """Return a sample schedule with each entry scaled, rounded down, and at least one.

    Parameters
    ----------
    schedule : int or tuple of int
        Positive sample counts of one phase.
    scale : float
        Common factor in ``(0, 1]``.

    Returns
    -------
    int or tuple of int
        ``max(1, floor(entry * scale))`` for each entry, in the input form.
    """
    if isinstance(schedule, int):
        return max(1, math.floor(schedule * scale))
    return tuple(max(1, math.floor(entry * scale)) for entry in schedule)


def _resolved_case_options(
    options: BoxSsoOptions | ComponentSsoOptions,
) -> BoxSsoOptions | ComponentSsoOptions:
    """Return equivalent options with explicit phase schedules and phase iteration limits.

    The resolved form states what each phase executes, so case limits can cap it and two
    cases can be compared by their executed settings. The result has ``maximum_iterations=None``
    and runs the same way as ``options``.
    """
    exploration, consolidation = options.phase_iterations()
    return replace(
        options,
        exploration_samples=options._phase_schedule(OptimizationPhase.EXPLORATION),
        consolidation_samples=options._phase_schedule(OptimizationPhase.CONSOLIDATION),
        maximum_iterations=None,
        maximum_exploration_iterations=exploration,
        maximum_consolidation_iterations=consolidation,
    )


def _apply_case_limits(
    options: Sequence[BoxSsoOptions | ComponentSsoOptions],
    limits: BatchCaseLimits,
    case_ids: Sequence[str],
) -> list[BoxSsoOptions | ComponentSsoOptions]:
    """Apply common batch case limits and warn when they change or equalize cases.

    The function resolves every case (:func:`_resolved_case_options`) and then applies the
    limits that :class:`BatchCaseLimits` defines. The rebuilt options are validated again.

    Parameters
    ----------
    options : sequence of BoxSsoOptions or ComponentSsoOptions
        Validated options of every case, in case order.
    limits : BatchCaseLimits
        Common limits.
    case_ids : sequence of str
        Case identifiers, in case order, for the warning messages.

    Returns
    -------
    list of BoxSsoOptions or ComponentSsoOptions
        Executed options of every case, in case order.

    Warns
    -----
    CaseLimitsWarning
        When the limits change the executed settings of a case, and when they make two cases
        with different resolved options execute equal options.

    Notes
    -----
    ``number_samples`` also scales, so the executed options state the limited values
    everywhere. The evaluation cap never changes the iteration limits, so the two caps act
    independently.
    """
    effective = [_resolved_case_options(item) for item in options]
    scale = 1.0
    if limits.sample_count is not None:
        largest = 1
        for item in effective:
            for phase in (OptimizationPhase.EXPLORATION, OptimizationPhase.CONSOLIDATION):
                schedule = item._phase_schedule(phase)
                largest = max(largest, schedule if isinstance(schedule, int) else max(schedule))
        scale = min(1.0, limits.sample_count / largest)
    executed: list[BoxSsoOptions | ComponentSsoOptions] = []
    for item in effective:
        # Start from the resolved values. Each active limit replaces only its own settings.
        number_samples = item.number_samples
        exploration_samples = item.exploration_samples
        consolidation_samples = item.consolidation_samples
        maximum_exploration_iterations = item.maximum_exploration_iterations
        maximum_consolidation_iterations = item.maximum_consolidation_iterations
        maximum_function_evaluations = item.maximum_function_evaluations
        if limits.sample_count is not None:
            number_samples = _scaled_schedule(item.number_samples, scale)
            exploration_samples = _scaled_schedule(
                item._phase_schedule(OptimizationPhase.EXPLORATION), scale
            )
            consolidation_samples = _scaled_schedule(
                item._phase_schedule(OptimizationPhase.CONSOLIDATION), scale
            )
        if limits.maximum_iterations is not None:
            exploration, consolidation = item.phase_iterations()
            maximum_exploration_iterations = min(exploration, limits.maximum_iterations)
            maximum_consolidation_iterations = min(consolidation, limits.maximum_iterations)
        if limits.maximum_function_evaluations is not None:
            current = item.maximum_function_evaluations
            maximum_function_evaluations = (
                limits.maximum_function_evaluations
                if current is None
                else min(current, limits.maximum_function_evaluations)
            )
        executed.append(
            replace(
                item,
                number_samples=number_samples,
                exploration_samples=exploration_samples,
                consolidation_samples=consolidation_samples,
                maximum_exploration_iterations=maximum_exploration_iterations,
                maximum_consolidation_iterations=maximum_consolidation_iterations,
                maximum_function_evaluations=maximum_function_evaluations,
            )
        )
    changed = [
        case_id
        for case_id, before, after in zip(case_ids, effective, executed, strict=True)
        if before != after
    ]
    if changed:
        warnings.warn(
            f"case_limits changed the executed settings of cases {', '.join(changed)}. "
            "BatchSsoRun.executed_options records the settings that ran.",
            CaseLimitsWarning,
            stacklevel=3,
        )
    # Group the cases that execute equal options: compare each case with the first case of
    # each group. Only two cases of one group can execute equal settings from different
    # declared options.
    groups: list[list[int]] = []
    for index, record in enumerate(executed):
        group = next((group for group in groups if executed[group[0]] == record), None)
        if group is None:
            groups.append([index])
        else:
            group.append(index)
    equal_pairs = [
        f"{case_ids[first]} and {case_ids[second]}"
        for first, second in sorted(
            (first, second)
            for group in groups
            for position, first in enumerate(group)
            for second in group[position + 1 :]
            if effective[first] != effective[second]
        )
    ]
    if equal_pairs:
        warnings.warn(
            f"case_limits made these cases execute equal settings: {'; '.join(equal_pairs)}. "
            "Their comparison cannot show the effect of their declared differences.",
            CaseLimitsWarning,
            stacklevel=3,
        )
    return executed


def iter_batch_sso_stochastic_analysis(
    cases: Sequence[BatchCase] | str | Path,
    evaluator: DesignEvaluator,
    initial_design: object,
    design_space_lower: ArrayLike,
    design_space_upper: ArrayLike,
    *,
    component_layout: ComponentLayout | None = None,
    fixed_options: Mapping[str, object] | None = None,
    evaluator_factory: CaseEvaluatorFactory | None = None,
    box_optimizer: Callable[..., BoxOptimizationResult] = optimize_box,
    box_postprocessor: Callable[[BoxOptimizationResult], BoxRunMetrics] = postprocess_box,
    component_optimizer: Callable[..., ComponentOptimizationResult] = optimize_components,
    component_postprocessor: Callable[[ComponentOptimizationResult], ComponentRunMetrics] = (
        postprocess_components
    ),
    input_limits: InputLimits | None = None,
    rng: np.random.Generator | int | None = None,
    retain_optimization_results: bool = True,
    case_limits: BatchCaseLimits | None = None,
    workers: int = 1,
) -> Iterator[BatchSsoRun]:
    """Run box or component solution space optimization (SSO) per case and yield each case.

    For each case, the function builds the options from ``fixed_options`` and the case
    options, runs the optimizer, and computes the metrics. Every case starts from its own
    copy of one generator (see the module docstring, Common random numbers).

    Parameters
    ----------
    cases : sequence of BatchCase or str or pathlib.Path
        Constructed cases, or the path of a batch table that :func:`read_batch_cases` reads
        with its suffix rule. To pass an explicit ``delimiter``, call ``read_batch_cases``
        first. The table, the constructed cases, and ``fixed_options`` use the option names of
        the module docstring (Batch tables).
    evaluator : DesignEvaluator
        Evaluator of every case without ``evaluator_factory``.
    initial_design : object
        Initial design for the optimizer.
    design_space_lower, design_space_upper : array-like, shape (n_variables,)
        Design space bounds.
    component_layout : ComponentLayout or None, default=None
        A layout selects component SSO; ``None`` selects box SSO.
    fixed_options : mapping or None, default=None
        Options of every case, overridden by the nonblank case options.
    evaluator_factory : CaseEvaluatorFactory or None, default=None
        Factory of one evaluator per case. ``None`` shares ``evaluator`` among the cases.
    box_optimizer : callable, default=optimize_box
        Optimizer of box SSO.
    box_postprocessor : callable, default=postprocess_box
        Function that converts a box optimization result into its metrics.
    component_optimizer : callable, default=optimize_components
        Optimizer of component SSO.
    component_postprocessor : callable, default=postprocess_components
        Function that converts a component optimization result into its metrics.
    input_limits : InputLimits or None, default=None
        Limits for a batch table path; see :func:`read_batch_cases`. Unused for constructed
        cases.
    rng : numpy.random.Generator or int or None, default=None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. A supplied Generator does not advance. An integer seed
        reproduces the starts across calls. ``None`` draws fresh operating-system entropy once
        for the whole batch.
    retain_optimization_results : bool, default=True
        True keeps the complete optimization result in each record. False keeps only the
        final space, the metrics, and the executed options, so later sample-level analysis is
        not possible. The search and the metrics do not change.
    case_limits : BatchCaseLimits or None, default=None
        Common limits on the executed options of every case. ``None`` applies no limit.
    workers : int, default=1
        Number of threads that run cases at the same time, at least 1. The default runs the
        cases one after the other on the calling thread. A larger value requires
        ``evaluator_factory``; see Notes. Example of the gain: eight box cases with a model
        that releases the GIL for 20 ms per call took 3.4 s serially and 2.1 s with four
        workers; with a cheap NumPy model, four workers gave no gain.

    Yields
    ------
    BatchSsoRun
        One completed case, in input order.

    Raises
    ------
    TypeError
        If ``retain_optimization_results`` is not Boolean, ``case_limits`` is not
        ``BatchCaseLimits`` or ``None``, ``evaluator`` or a factory result is not a
        ``DesignEvaluator``, ``workers`` is not an integer, or an option value has a wrong
        type.
    ValueError
        If the cases, the table, the bounds, or the options are invalid, an option name is
        unknown, ``workers`` is below one, or ``workers`` is above one without
        ``evaluator_factory``.

    Warns
    -----
    CaseLimitsWarning
        When ``case_limits`` changes the executed options of a case, or makes two cases with
        different options execute equal options.

    Notes
    -----
    Creating the iterator does no work. The first advancement checks the arguments, builds
    and validates the options of every case, and applies ``case_limits`` to all cases
    together, all before any model work. Each advancement then runs one case, and the
    iterator keeps no completed result. Optimizer progress stays live. A failure keeps its
    exception type, receives a note with the case ID, and stops the iterator.

    With ``workers`` above one, the factory, the optimizer, the postprocessor, and the
    evaluator of each case run on worker threads (see the module docstring, Parallel cases).
    The factory must give each case its own evaluator, because an evaluator can keep state:
    a :class:`~designoptpy.sso.evaluation.CompensationEvaluator` with ``append_new_closest``
    changes its store in every call. A factory that returns one shared evaluator declares
    that this evaluator is safe for concurrent calls. Progress messages carry no case ID, and
    the wall-clock diagnostics (iteration timings and the ``time_elapsed`` metrics) grow under
    contention.
    """

    if not isinstance(retain_optimization_results, bool):
        raise TypeError("retain_optimization_results must be Boolean")
    if case_limits is not None and not isinstance(case_limits, BatchCaseLimits):
        raise TypeError("case_limits must be BatchCaseLimits or None")
    worker_count = validate_integer(workers, "workers", minimum=1)
    if worker_count > 1 and evaluator_factory is None:
        raise ValueError(
            "workers above 1 require evaluator_factory, so that each case has its own "
            "evaluator; to share a thread-safe evaluator, pass a factory that returns it"
        )

    processed = _validate_batch_cases(
        read_batch_cases(cases, limits=input_limits) if isinstance(cases, (str, Path)) else cases
    )
    if not isinstance(evaluator, DesignEvaluator):
        raise TypeError("evaluator must implement the DesignEvaluator protocol")
    fixed = dict(fixed_options or {})
    design_space = Box(
        np.asarray(design_space_lower, dtype=float),
        np.asarray(design_space_upper, dtype=float),
    )
    prepared_options: list[BoxSsoOptions | ComponentSsoOptions] = []
    for case in processed:
        try:
            # Table cells follow the spreadsheet cell rules. Constructed cases keep Python values.
            prepared: BoxSsoOptions | ComponentSsoOptions
            if component_layout is None:
                prepared = _build_options(
                    BoxSsoOptions,
                    fixed,
                    _options_from_table(case.options, BoxSsoOptions)
                    if case.from_table
                    else case.options,
                )
            else:
                prepared = _build_options(
                    ComponentSsoOptions,
                    fixed,
                    _options_from_table(case.options, ComponentSsoOptions)
                    if case.from_table
                    else case.options,
                )
        except (TypeError, ValueError) as error:
            error.add_note(f"batch case ID: {case.id}")
            raise
        prepared_options.append(prepared)
    # The limits act on all cases together, after every case option is valid.
    if case_limits is not None:
        prepared_options = _apply_case_limits(
            prepared_options, case_limits, [case.id for case in processed]
        )
    baseline = np.random.default_rng(rng)

    def run_case(index: int, generator: np.random.Generator) -> BatchSsoRun:
        """Optimize and postprocess case ``index``; a failure gets a note with the case ID."""
        case, prepared = processed[index], prepared_options[index]
        try:
            current_evaluator = (
                evaluator
                if evaluator_factory is None
                else _create_evaluator(evaluator_factory, case)
            )
            if component_layout is None:
                box_result = box_optimizer(
                    current_evaluator,
                    initial_design,
                    design_space,
                    options=cast(BoxSsoOptions, prepared),
                    rng=generator,
                )
                completed = BatchSsoRun(
                    case,
                    box_result.candidate_box,
                    box_postprocessor(box_result),
                    box_result if retain_optimization_results else None,
                    prepared,
                )
                del box_result
            else:
                component_result = component_optimizer(
                    current_evaluator,
                    initial_design,
                    design_space,
                    component_layout,
                    options=cast(ComponentSsoOptions, prepared),
                    rng=generator,
                )
                completed = BatchSsoRun(
                    case,
                    component_result.candidate_regions,
                    component_postprocessor(component_result),
                    component_result if retain_optimization_results else None,
                    prepared,
                )
                del component_result
        except Exception as error:
            error.add_note(f"batch case ID: {case.id}")
            raise
        return completed

    if worker_count == 1:
        for index in range(len(processed)):
            completed = run_case(index, copy_generator(baseline))
            yield completed
            del completed
    else:
        yield from _run_cases_in_order(run_case, len(processed), baseline, worker_count)


class BatchPlotFamily(StrEnum):
    """Figure family that the batch plotters draw.

    The plotters of :mod:`designoptpy.sso.batch_plotting` take a collection of these values,
    or their text under the choice-name rule of :mod:`designoptpy.core.choices`, in
    ``plot_families``.

    - ``individual``: the single-run views of each drawn case.
    - ``comparison``: the cross-run views ``PerformanceComparison-Evaluations``,
      ``PerformanceComparison-Cost``, and ``PerformanceComparisonFinal``.
    - ``sensitivity``: the one-option views
      ``OptionSensitivity/<option>/<reference ID>/Sensitivity``.
    """

    INDIVIDUAL = "individual"
    COMPARISON = "comparison"
    SENSITIVITY = "sensitivity"


class BatchSeriesStatus(StrEnum):
    """Availability of the comparison series of one batch run.

    - ``available``: at least one retained iteration has finite values of all three
      metrics: the measure, the sample purity, and the cumulative evaluations.
    - ``processed-unavailable``: the run retained iterations, but no iteration has finite
      values of all three metrics.
    - ``unavailable``: the run retained no history (zero iterations).

    The status describes the evidence, not the quality of the run. A missing value is not a
    zero: a zero measure is a measured value, while a NaN measure is no measurement, so a run
    without retained history is ``unavailable``, not a run with a zero measure. The batch
    plotters leave out only ``unavailable`` runs, because they have nothing to draw. A
    ``processed-unavailable`` run keeps its row and name, and its nonfinite values draw
    nothing.
    """

    AVAILABLE = "available"
    PROCESSED_UNAVAILABLE = "processed-unavailable"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MetricAvailability(ImmutableArrayRecord):
    """Finite-value masks of the three comparison series of one batch run.

    An entry is True where the series value is finite. False marks a missing or undefined
    value: NaN, or plus or minus infinity. A mask keeps missing evidence apart from a measured
    zero.

    Attributes
    ----------
    measure : BoolArray
        Shape ``(n_iterations,)``. Mask of :attr:`BatchMetricSeries.measure`.
    purity : BoolArray
        Shape ``(n_iterations,)``. Mask of :attr:`BatchMetricSeries.purity`.
    evaluations : BoolArray
        Shape ``(n_iterations,)``. Mask of :attr:`BatchMetricSeries.evaluations`.
    """

    measure: BoolArray
    purity: BoolArray
    evaluations: BoolArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BatchMetricSeries(ImmutableArrayRecord):
    """Comparison series of one batch run: measure, sample purity, and cumulative evaluations.

    The batch plotters draw these values. Each array has one entry per retained iteration, in
    iteration order. A nonfinite value keeps its position, so the three arrays stay aligned.

    Attributes
    ----------
    id : str
        Case ID, or ``"box"`` for the box run of a component batch.
    measure : FloatArray
        Shape ``(n_iterations,)``. Measure of the sampled candidate region before trimming, in
        the units of the configured measure function. With a normalization, each value is
        divided by it, and the series is dimensionless (1 means "as large as the box").
    purity : FloatArray
        Shape ``(n_iterations,)``. Sample purity of each iteration: the fraction of acceptable
        samples, an estimate in ``[0, 1]``.
    evaluations : FloatArray
        Shape ``(n_iterations,)``. Cumulative evaluation count of each iteration, as float64.
    availability : MetricAvailability
        Finite-value masks of the three series.
    status : BatchSeriesStatus
        Availability of the series.
    run_status : SsoTerminationReason or None
        Primary termination reason of the run (``termination_reason`` of an optimization
        result), such as ``iteration-limit``. ``None`` for precomputed metrics, which hold no
        termination reason.
    """

    id: str
    measure: FloatArray
    purity: FloatArray
    evaluations: FloatArray
    availability: MetricAvailability
    status: BatchSeriesStatus
    run_status: SsoTerminationReason | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BatchMetricSeriesResult(ImmutableArrayRecord):
    """Comparison series of the selected runs of a batch, with the measure normalization.

    Attributes
    ----------
    series : tuple[BatchMetricSeries, ...]
        One series per selected case, in case order.
    box_series : BatchMetricSeries or None
        Series of the box run of a component batch, with the ID ``"box"`` and the same
        normalization as the case series; ``None`` without a box run.
    normalization : float or None
        Positive finite divisor of every measure, or ``None`` when the measures stay raw.
    """

    series: tuple[BatchMetricSeries, ...]
    box_series: BatchMetricSeries | None
    normalization: float | None


def _check_case_ids(cases: Sequence[BatchCase]) -> None:
    """Require batch cases with unique exact IDs; an empty sequence is valid.

    Raises
    ------
    TypeError
        If an entry is not a ``BatchCase``.
    ValueError
        If two case IDs are equal.
    """
    if any(not isinstance(case, BatchCase) for case in cases):
        raise TypeError("cases must contain BatchCase instances")
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("cases must have unique IDs")


def _selected_positions(
    cases: Sequence[BatchCase], case_ids: Sequence[str] | None
) -> tuple[int, ...]:
    """Return the positions of the cases that ``case_ids`` selects, in case order.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases with unique IDs.
    case_ids : Sequence[str] or None
        Exact IDs of the selected cases, in any order; a repeated ID selects its case once.
        ``None`` selects every case.

    Returns
    -------
    tuple[int, ...]
        Zero-based case positions in increasing order. The request order does not reorder
        the cases.

    Raises
    ------
    TypeError
        If ``case_ids`` is a string, or an entry is not a string.
    ValueError
        If ``case_ids`` is empty or names an ID that no case has. The message lists each
        unknown ID once, in request order.
    """
    if case_ids is None:
        return tuple(range(len(cases)))
    if isinstance(case_ids, str):
        raise TypeError("case_ids must be a sequence of strings, not a string")
    requested = tuple(case_ids)
    if any(not isinstance(value, str) for value in requested):
        raise TypeError("case_ids must contain only strings")
    if not requested:
        raise ValueError("case_ids must name at least one case; pass None to select every case")
    known = {case.id for case in cases}
    unknown = [value for value in dict.fromkeys(requested) if value not in known]
    if unknown:
        raise ValueError(f"unknown case_ids: {', '.join(unknown)}")
    chosen = set(requested)
    return tuple(index for index, case in enumerate(cases) if case.id in chosen)


def _run_metrics(value: object) -> tuple[BoxRunMetrics, SsoTerminationReason | None]:
    """Return the metrics and the primary termination reason of one batch run.

    Parameters
    ----------
    value : object
        Precomputed ``BoxRunMetrics`` or ``ComponentRunMetrics``, or a box or component
        optimization result.

    Returns
    -------
    tuple of (BoxRunMetrics, SsoTerminationReason or None)
        The metrics, computed with :func:`postprocess_box` or :func:`postprocess_components`
        for an optimization result, and its ``termination_reason``. Precomputed metrics hold
        no termination reason, so the reason is ``None`` for them.

    Raises
    ------
    TypeError
        If ``value`` is neither metrics nor an optimization result.
    """
    if isinstance(value, BoxRunMetrics):
        return value, None
    if isinstance(value, ComponentOptimizationResult):
        return postprocess_components(value), value.termination_reason
    if isinstance(value, BoxOptimizationResult):
        return postprocess_box(value), value.termination_reason
    raise TypeError("results must contain run metrics or optimization results")


def _metric_series(
    identifier: str,
    metrics: BoxRunMetrics,
    normalization: float | None,
    run_status: SsoTerminationReason | None,
) -> BatchMetricSeries:
    """Return the comparison series of one run.

    Parameters
    ----------
    identifier : str
        Case ID, or ``"box"`` for the box run.
    metrics : BoxRunMetrics
        Run metrics; ``measure_before_trim``, ``purity``, and ``cumulative_evaluations``
        are read.
    normalization : float or None
        Positive finite divisor of the measure, or ``None`` for raw measures.
    run_status : SsoTerminationReason or None
        Primary termination reason of the run, or ``None`` when it is not known.

    Returns
    -------
    BatchMetricSeries
        The three series, their finite-value masks, and the status.

    Raises
    ------
    ValueError
        If the three histories have different lengths.
    """
    measure = np.asarray(metrics.measure_before_trim, dtype=float)
    if normalization is not None:
        measure = measure / normalization
    purity = np.asarray(metrics.purity, dtype=float)
    evaluations = np.asarray(metrics.cumulative_evaluations, dtype=float)
    if not measure.shape == purity.shape == evaluations.shape:
        raise ValueError(f"metric histories of case {identifier} must have equal lengths")
    availability = MetricAvailability(
        measure=np.isfinite(measure),
        purity=np.isfinite(purity),
        evaluations=np.isfinite(evaluations),
    )
    if measure.size == 0:
        status = BatchSeriesStatus.UNAVAILABLE
    elif np.any(availability.measure & availability.purity & availability.evaluations):
        status = BatchSeriesStatus.AVAILABLE
    else:
        status = BatchSeriesStatus.PROCESSED_UNAVAILABLE
    return BatchMetricSeries(
        id=identifier,
        measure=measure,
        purity=purity,
        evaluations=evaluations,
        availability=availability,
        status=status,
        run_status=run_status,
    )


def batch_box_metric_series(
    cases: Sequence[BatchCase],
    results: Sequence[BoxRunMetrics | BoxOptimizationResult],
    *,
    case_ids: Sequence[str] | None = None,
) -> BatchMetricSeriesResult:
    """Return the comparison series of a box batch without drawing a figure.

    The function prepares the data that
    :func:`designoptpy.sso.batch_plotting.plot_batch_box_metrics` draws for the same inputs:
    for each selected case, the measure before trimming, the sample purity, and the cumulative
    evaluations of every retained iteration. It runs no model and draws no random number.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases with unique exact IDs. An empty batch gives an empty result.
    results : Sequence[BoxRunMetrics | BoxOptimizationResult]
        One run per case, in case order. An optimization result is converted with
        :func:`postprocess_box`, and its ``termination_reason`` becomes ``run_status``.
    case_ids : Sequence[str] or None, default=None
        Exact IDs of the cases to return; ``None`` returns every case. The result keeps the
        case order, whatever the request order; a repeated ID selects its case once.

    Returns
    -------
    BatchMetricSeriesResult
        The series of the selected cases, ``box_series=None``, and ``normalization=None``:
        the measures stay in the units of the configured measure function.

    Raises
    ------
    ValueError
        If ``cases`` and ``results`` differ in length, two case IDs are equal, ``case_ids``
        is empty or names an unknown ID, or the three histories of a selected case differ
        in length.
    TypeError
        If an entry of ``cases`` is not a ``BatchCase``, a selected run is neither metrics
        nor an optimization result, or ``case_ids`` is a string or holds a value that is not
        a string.

    See Also
    --------
    batch_component_metric_series : The same series for a component batch, with a box measure.

    Notes
    -----
    A nonfinite value is False in its mask (:class:`MetricAvailability`); it does not raise.
    The length check runs on the full batch, before the selection, so selecting fewer cases
    does not repair a misaligned batch. A ``reference_id`` that names no case is accepted,
    because the series do not use it.
    """
    if len(cases) != len(results):
        raise ValueError("cases and metrics must have equal length")
    _check_case_ids(cases)
    selected = _selected_positions(cases, case_ids)
    series: list[BatchMetricSeries] = []
    for index in selected:
        metrics, run_status = _run_metrics(results[index])
        series.append(_metric_series(cases[index].id, metrics, None, run_status))
    return BatchMetricSeriesResult(series=tuple(series), box_series=None, normalization=None)


def _box_measure_normalization(
    box_metrics: BoxRunMetrics | None,
    box_measure_stage: str,
    box_measure_comparison: float | None,
) -> float | None:
    """Return the divisor of the measures of a component batch.

    Parameters
    ----------
    box_metrics : BoxRunMetrics or None
        Metrics of the box run, or ``None``.
    box_measure_stage : str
        ``"last_sampled_before_trim"`` or ``"final_returned"``.
    box_measure_comparison : float or None
        Explicit box measure, or ``None``.

    Returns
    -------
    float or None
        ``box_measure_comparison`` when given; else the last measure before trimming of the
        box run (stage ``"last_sampled_before_trim"``) or its ``final_measure``
        (``"final_returned"``); ``None`` without a box run and without an explicit value.

    Raises
    ------
    ValueError
        If the stage is unknown (checked first, also with an explicit value), the selected
        box measure is unavailable, or the divisor is not finite and positive.
    """
    box_measure_stage = parse_choice(
        box_measure_stage, ("last_sampled_before_trim", "final_returned"), name="box_measure_stage"
    )
    if box_measure_comparison is not None:
        normalization = float(box_measure_comparison)
    elif box_metrics is None:
        if box_measure_stage == "final_returned":
            raise ValueError("final returned box measure is unavailable; supply box_result")
        return None
    elif box_measure_stage == "last_sampled_before_trim":
        if box_metrics.measure_before_trim.size == 0:
            raise ValueError(
                "box_result has no retained measure history; supply box_measure_comparison"
            )
        normalization = float(box_metrics.measure_before_trim[-1])
    else:
        if box_metrics.final_measure is None:
            raise ValueError(
                "final returned box measure is unavailable; supply box_measure_comparison"
            )
        normalization = float(box_metrics.final_measure)
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError("box_measure_comparison must be finite and positive")
    return normalization


def batch_component_metric_series(
    cases: Sequence[BatchCase],
    results: Sequence[ComponentRunMetrics | ComponentOptimizationResult],
    *,
    case_ids: Sequence[str] | None = None,
    box_result: BoxRunMetrics | BoxOptimizationResult | None = None,
    box_measure_stage: str = "last_sampled_before_trim",
    box_measure_comparison: float | None = None,
) -> BatchMetricSeriesResult:
    """Return the comparison series of a component batch without drawing a figure.

    The function prepares the data that
    :func:`designoptpy.sso.batch_plotting.plot_batch_component_metrics` draws for the same
    inputs, with the series rules of :func:`batch_box_metric_series`. With a box measure, it
    divides every measure, that of the box run included, by the box measure, so 1 means "as
    large as the box". It runs no model and draws no random number.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases with unique exact IDs. An empty batch gives an empty ``series``.
    results : Sequence[ComponentRunMetrics | ComponentOptimizationResult]
        One run per case, in case order. An optimization result is converted with
        :func:`postprocess_components`, and its ``termination_reason`` becomes ``run_status``.
    case_ids : Sequence[str] or None, default=None
        Exact IDs of the cases to return; ``None`` returns every case. The result keeps the
        case order; a repeated ID selects its case once.
    box_result : BoxRunMetrics | BoxOptimizationResult | None, default=None
        Box run of the same problem. Its series is ``box_series``.
    box_measure_stage : str, default="last_sampled_before_trim"
        ``"last_sampled_before_trim"`` divides by the last measure before trimming of the box
        run, the sampled geometry. ``"final_returned"`` divides by its ``final_measure``, the
        measure of the returned box after final leanness.
    box_measure_comparison : float or None, default=None
        Explicit box measure in the units of the configured measure function. It takes
        precedence over the box measure of ``box_result``.

    Returns
    -------
    BatchMetricSeriesResult
        The series of the selected cases, the box series (``None`` without ``box_result``),
        and the divisor (``None`` when the measures stay raw: no ``box_result`` and no
        ``box_measure_comparison``). A normalized measure is dimensionless.

    Raises
    ------
    ValueError
        If ``cases`` and ``results`` differ in length or two case IDs are equal; if
        ``box_measure_stage`` is unknown (checked also with ``box_measure_comparison``); if the
        stage ``"final_returned"`` has no ``box_result`` and no ``box_measure_comparison``, or
        the box run has no ``final_measure``; if the default stage meets a box run without
        retained measure history; if the divisor is not finite and positive; if ``case_ids``
        is empty or names an unknown ID; or if the three histories of a run differ in length.
    TypeError
        If an entry of ``cases`` is not a ``BatchCase``, a run is neither metrics nor an
        optimization result, or ``case_ids`` is a string or holds a value that is not a string.

    See Also
    --------
    batch_box_metric_series : Masks and the case selection rule.

    Notes
    -----
    Example: a component measure of 20 becomes 1 against a sampled box measure of 20, or 4
    against a returned box measure of 5. The sample purity is a fraction, not a measure, so it
    is never divided. A box run without retained history is accepted with
    ``box_measure_comparison``, or with ``"final_returned"`` and a ``final_measure``; its
    series is then ``unavailable``.
    """
    if len(cases) != len(results):
        raise ValueError("cases and metrics must have equal length")
    _check_case_ids(cases)
    box = None if box_result is None else _run_metrics(box_result)
    normalization = _box_measure_normalization(
        None if box is None else box[0], box_measure_stage, box_measure_comparison
    )
    selected = _selected_positions(cases, case_ids)
    series: list[BatchMetricSeries] = []
    for index in selected:
        metrics, run_status = _run_metrics(results[index])
        series.append(_metric_series(cases[index].id, metrics, normalization, run_status))
    return BatchMetricSeriesResult(
        series=tuple(series),
        box_series=None if box is None else _metric_series("box", box[0], normalization, box[1]),
        normalization=normalization,
    )


class OptionValueSource(StrEnum):
    """Source of the option values of a sensitivity selection.

    - ``executed``: the options that each run used, after the batch case limits
      (``BatchSsoRun.executed_options``, or the options passed to the optimizer).
    - ``declared``: the option values of the batch cases (``BatchCase.options``). They can
      differ from the options that ran, for example when case limits cap a setting.
    """

    EXECUTED = "executed"
    DECLARED = "declared"


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SensitivitySelection(ImmutableArrayRecord):
    """Runs that show the effect of one numeric option against one reference case.

    Attributes
    ----------
    reference_index : int
        Zero-based position of the reference case in the given cases.
    reference_id : str
        ID of the reference case.
    option_name : str
        Option whose effect the selection shows.
    value_source : OptionValueSource
        Source of the option values: ``executed`` or ``declared``.
    related_indices : IntArray
        Shape ``(n_related,)``. Positions of the reference and of every case that names it as
        reference and has a finite real value of the option, sorted by that value (stable for
        ties). These runs can also change other options (the ``All`` group).
    related_values : FloatArray
        Shape ``(n_related,)``. Option values of the related cases, in the same order.
    individual_indices : IntArray
        Shape ``(n_individual,)``, at least 2. Positions of the reference and of the related
        cases that differ from it in this option alone, sorted by value (the ``Individual``
        group).
    individual_values : FloatArray
        Shape ``(n_individual,)``. Option values of the individual cases, in the same order.
    """

    reference_index: int
    reference_id: str
    option_name: str
    value_source: OptionValueSource
    related_indices: IntArray
    related_values: FloatArray
    individual_indices: IntArray
    individual_values: FloatArray


def _same_value(left: object, right: object) -> bool:
    """Return whether two option values have the same shape and elements, NaN matching NaN.

    Values that NumPy cannot compare fall back to ``==``. NumPy compares a Boolean as a
    number, so ``True`` equals ``1``.
    """
    try:
        return bool(np.array_equal(cast(Any, left), cast(Any, right), equal_nan=True))
    except TypeError:
        return left == right


def _numeric_scalar(value: object) -> float | None:
    """Return a finite real non-Boolean ``value`` as a float, and ``None`` for anything else."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def _single_entry(schedule: Schedule) -> Schedule:
    """Return ``c`` for the schedule ``(c,)`` and any other schedule unchanged.

    A run gives ``(c,)`` and ``c`` the same samples, so the two forms must compare equal.
    """
    if isinstance(schedule, tuple) and len(schedule) == 1:
        return schedule[0]
    return schedule


def _executed_option_value(
    options: BoxSsoOptions | ComponentSsoOptions, name: str
) -> tuple[bool, object]:
    """Return whether an executed options record holds an option name, and its value.

    Parameters
    ----------
    options : BoxSsoOptions or ComponentSsoOptions
        Options that one run used.
    name : str
        Declared option name of a batch case.

    Returns
    -------
    tuple of (bool, object)
        ``(False, None)`` when ``name`` is not a field of ``type(options)``, such as the box
        ``measure_options`` keyword name. Otherwise ``(True, value)`` with the executed value
        of the table in :func:`sensitivity_selections`.

    Notes
    -----
    The table differs on purpose in three rows from
    :meth:`~designoptpy.sso.models.CommonSsoOptions.effective_options`, because the reference
    vectors of the selection follow it. ``number_samples`` restates the common schedule also
    when it has several entries. A one-entry schedule reads as its integer. ``growth_rate`` is
    the requested rate: the sensitivity view shows a clipped start through the recorded first
    exploration growth rate instead, and labels the axis "before clipping".
    """
    if name not in {item.name for item in fields(options)}:
        return False, None
    if name == "maximum_iterations":
        return True, sum(options.phase_iterations())
    if name == "maximum_exploration_iterations":
        return True, options.phase_iterations()[0]
    if name == "maximum_consolidation_iterations":
        return True, options.phase_iterations()[1]
    exploration = _single_entry(options._phase_schedule(OptimizationPhase.EXPLORATION))
    consolidation = _single_entry(options._phase_schedule(OptimizationPhase.CONSOLIDATION))
    if name == "exploration_samples":
        return True, exploration
    if name == "consolidation_samples":
        return True, consolidation
    if name == "number_samples":
        same = _same_value(exploration, consolidation)
        return True, exploration if same else _single_entry(options.number_samples)
    return True, getattr(options, name)


def _checked_executed_options(
    executed_options: Sequence[BoxSsoOptions | ComponentSsoOptions] | None, count: int
) -> tuple[BoxSsoOptions | ComponentSsoOptions, ...] | None:
    """Return the executed options as a tuple of ``count`` records, or ``None`` for ``None``.

    Raises
    ------
    ValueError
        If the number of records differs from ``count``.
    TypeError
        If a record is neither ``BoxSsoOptions`` nor ``ComponentSsoOptions``.
    """
    if executed_options is None:
        return None
    records = tuple(executed_options)
    if len(records) != count:
        raise ValueError("executed_options must have one entry per case")
    if any(not isinstance(record, BoxSsoOptions | ComponentSsoOptions) for record in records):
        raise TypeError("executed_options must contain BoxSsoOptions or ComponentSsoOptions")
    return records


def sensitivity_selections(
    cases: Sequence[BatchCase],
    *,
    executed_options: Sequence[BoxSsoOptions | ComponentSsoOptions] | None = None,
) -> tuple[SensitivitySelection, ...]:
    """Select the runs that show the effect of each numeric option, one reference at a time.

    For each reference case and each option name, the function returns the related runs and
    the runs that change this option alone. The sensitivity views of
    :mod:`designoptpy.sso.batch_plotting` draw these selections. The function draws no figure,
    runs no model, and draws no random number.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases with unique exact IDs. ``reference_id`` links a case to its reference; a
        case can be its own reference. A ``reference_id`` that names no case forms no group.
    executed_options : Sequence[BoxSsoOptions | ComponentSsoOptions] or None, default=None
        Options that each case ran with, aligned with ``cases``, such as
        ``BatchSsoRun.executed_options``. ``None`` reads the declared case options.

    Returns
    -------
    tuple[SensitivitySelection, ...]
        Groups in first-appearance order of their reference IDs, then option names in the
        order of their first appearance in the case options. Empty for an empty batch. Indices
        are zero-based positions in ``cases``, and values are finite float64 numbers.

    Raises
    ------
    TypeError
        If an entry of ``cases`` is not a ``BatchCase``, or a record of ``executed_options``
        is neither ``BoxSsoOptions`` nor ``ComponentSsoOptions``.
    ValueError
        If two case IDs are equal, or ``executed_options`` does not have one record per case.

    Notes
    -----
    The selection follows these rules:

    1. The option names are the union of the declared option names of all cases.
    2. A group is a distinct ``reference_id`` that equals the ID of a case. IDs compare
       exactly, as the batch runner compares them.
    3. The reference value must be a finite real number that is not a Boolean.
    4. The related runs are the reference and the cases of the group with a finite real value.
    5. The individual runs are the reference and the related runs whose value differs from the
       reference value while every other option name matches the reference. A missing name
       differs from a present one. Values compare exactly, with NaN equal to NaN.
    6. Each group is sorted by option value; ties keep the case order.
    7. A selection exists only when the individual group has two or more runs. The related runs
       alone cannot separate the effect of the option from the effects of the other options
       that they change. Two individual runs always have two distinct values.

    Value source: with ``executed_options``, an option name that is a field of every executed
    record is held. Every case then has it, with its executed value, and the selection has
    ``value_source="executed"``. Any other name, such as a ``<field>_options`` keyword name
    that is not a field, keeps the declared presence and value and ``value_source="declared"``.
    The executed values state what ran:

    - ``maximum_iterations``: the sum of
      :meth:`~designoptpy.sso.models.CommonSsoOptions.phase_iterations`;
    - ``maximum_exploration_iterations`` and ``maximum_consolidation_iterations``: its entries;
    - ``exploration_samples`` and ``consolidation_samples``: the phase schedule, or
      ``number_samples`` when the phase has none;
    - ``number_samples``: the common phase schedule when the two are equal, else its value;
    - any other field: its value, so ``growth_rate`` is the requested rate before clipping.

    A one-entry schedule ``(c,)`` reads ``c``, also before the ``number_samples`` comparison.
    The iteration and schedule rows agree with rules 1 to 3 of
    :meth:`~designoptpy.sso.models.CommonSsoOptions.effective_options`; that method also clips
    ``growth_rate`` and restates only a constant common count in ``number_samples``.

    Executed values attribute an effect only to settings that ran. Example: cases with a
    declared ``maximum_iterations`` of 40 and 20 under a batch iteration cap of 3 both run
    3 + 3 iterations. Their executed totals are both 6, so no selection shows an effect of
    ``maximum_iterations`` that the cap removed.
    """
    _check_case_ids(cases)
    executed = _checked_executed_options(executed_options, len(cases))
    if not cases:
        return ()
    names = tuple(dict.fromkeys(name for case in cases for name in case.options))
    held = {
        name: executed is not None
        and all(_executed_option_value(record, name)[0] for record in executed)
        for name in names
    }

    def read(index: int, name: str) -> tuple[bool, object]:
        """Return the presence and value of ``name`` in case ``index``: executed if held."""
        if executed is not None and held[name]:
            return True, _executed_option_value(executed[index], name)[1]
        return name in cases[index].options, cases[index].options.get(name)

    table = [{name: read(index, name) for name in names} for index in range(len(cases))]
    by_id = {case.id: index for index, case in enumerate(cases)}
    selections: list[SensitivitySelection] = []
    for reference_id in dict.fromkeys(case.reference_id for case in cases):
        reference_index = by_id.get(reference_id)
        if reference_index is None:
            continue
        reference = table[reference_index]
        derived = [
            index
            for index, case in enumerate(cases)
            if case.reference_id == reference_id and index != reference_index
        ]
        # The option names in which each derived case differs from the reference, by
        # presence or by value. A case varies one option alone when no other name is here.
        differences = {
            index: {
                name
                for name in names
                if table[index][name][0] != reference[name][0]
                or not _same_value(table[index][name][1], reference[name][1])
            }
            for index in derived
        }
        for name in names:
            if _numeric_scalar(reference[name][1]) is None:
                continue
            # The finite real values of the related runs: the reference first, then the
            # derived cases in case order. A stable sort keeps that order for ties.
            values = {
                index: number
                for index in (reference_index, *derived)
                if (number := _numeric_scalar(table[index][name][1])) is not None
            }
            related = sorted(values, key=values.__getitem__)
            individual = sorted(
                (
                    index
                    for index in values
                    if index == reference_index
                    or (
                        not _same_value(table[index][name][1], reference[name][1])
                        and differences[index] <= {name}
                    )
                ),
                key=values.__getitem__,
            )
            if len(individual) < 2:
                # No run changes this option alone, so no view can show its effect.
                continue
            selections.append(
                SensitivitySelection(
                    reference_index=reference_index,
                    reference_id=cases[reference_index].id,
                    option_name=name,
                    value_source=(
                        OptionValueSource.EXECUTED if held[name] else OptionValueSource.DECLARED
                    ),
                    related_indices=np.asarray(related, dtype=np.int64),
                    related_values=np.asarray([values[index] for index in related], dtype=float),
                    individual_indices=np.asarray(individual, dtype=np.int64),
                    individual_values=np.asarray(
                        [values[index] for index in individual], dtype=float
                    ),
                )
            )
    return tuple(selections)
