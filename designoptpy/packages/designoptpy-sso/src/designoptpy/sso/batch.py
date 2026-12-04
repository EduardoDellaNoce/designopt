# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run reproducible batches of solution space studies.

Batch tables use exact ``id`` and ``reference_id`` columns to identify cases. Every remaining
column is an option.
An SSO batch table names its options with the field names of the typed solution space
optimization (SSO) option record, :class:`BoxSsoOptions` or :class:`ComponentSsoOptions`, plus
``<field>_options`` for the keywords of a configured function. Names are compared exactly, and
an unknown column raises an error before any model work. Cases and fixed options that Python code
constructs use the same names. The table cells follow the DesignOptPy spreadsheet literal grammar
of :func:`designoptpy.core.io.parse_spreadsheet_value`.
Every case receives a separate full copy of one starting random generator, built from the batch
``rng``. Giving compared cases the same random stream is called common random numbers; matched
starts therefore support controlled comparisons. Matching initial states does not ensure
identical later draws when cases consume randomness differently. The SSO options hold no random
state, so a case cannot set its own generator.
A typed options object stores validated named fields instead of unrestricted option keys.

Table cells
-----------
After the literal grammar, the batch runner applies these cell rules.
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

The module also prepares the data of the batch figures without Matplotlib:
:func:`batch_box_metric_series` and :func:`batch_component_metric_series` return the plotted
measure, purity, and evaluation series with finite-value masks and an availability status.
:func:`sensitivity_selections` returns the runs of each one-option sensitivity view, with the
option values that ran (``executed``) or the values of the cases (``declared``).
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
    """One named batch-analysis row and its case-specific options.

    ``reference_id`` links a test case to a reference for comparison plots; an
    empty string means no reference.  Option values have already been parsed
    from spreadsheet text but are not validated until options are built.

    Attributes
    ----------
    id : str
        Stable case identifier.
    reference_id : str
        Identifier of the comparison reference case; empty means none.
    options : Mapping[str, object]
        Case option names and parsed values, not yet validated. A ``None`` value is a blank
        cell and inherits the fixed option.
    from_table : bool
        True when :func:`read_batch_cases` parsed this case. The SSO batch runner then applies
        the table cell rules of :func:`_options_from_table` to the option values: whole numbers
        become integers, one-row or one-column matrices become vectors, and ``[]`` sets an
        optional field to ``None``. False means Python values, which the runner uses unchanged.
        The option names are the same in both cases.
    """

    id: str
    reference_id: str
    options: Mapping[str, object]
    from_table: bool = False

    def __post_init__(self) -> None:
        """Validate constructor fields, normalize their values, and copy changeable data.

        No call-time inputs.

        The method reads ``id``, ``reference_id``, and ``options`` from this case.
        The case identifier is nonempty text. The reference identifier is text and may be
        empty. Options form a mapping with string keys. Independent read-only copies keep
        caller changes from changing the recorded case.

        Returns
        -------
        None
            No return value.
        """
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
    """Factory creating a fresh evaluator for one batch case.

    The batch runner always calls the factory with the case. A factory that does not need
    case data ignores its argument, for example ``lambda _case: MyEvaluator()``.
    """

    def __call__(self, case: BatchCase) -> DesignEvaluator:
        """Return a fresh design evaluator configured for ``case``.

        Parameters
        ----------
        case : BatchCase
            Batch case that the evaluator serves.

        Returns
        -------
        DesignEvaluator
            New evaluator that this case alone uses. The batch runner raises ``TypeError``
            for a result that does not implement ``DesignEvaluator``.
        """


@dataclass(frozen=True, slots=True, eq=False)
class BatchRun(ImmutableArrayRecord):
    """A generic runner result paired with its source case.

    Attributes
    ----------
    case : BatchCase
        Input case that produced this run.
    result : object
        Result returned by the batch runner for ``case``.
    """

    case: BatchCase
    result: object


@dataclass(frozen=True, slots=True, eq=False)
class BatchResult(ImmutableArrayRecord):
    """Results returned by :func:`run_batch`.

    Attributes
    ----------
    runs : tuple[BatchRun, ...]
        Ordered runs retained for downstream processing.
    """

    runs: tuple[BatchRun, ...]


SsoResult = BoxOptimizationResult | ComponentOptimizationResult
SsoMetrics = BoxRunMetrics | ComponentRunMetrics


@dataclass(frozen=True, slots=True, eq=False)
class BatchSsoResult(ImmutableArrayRecord):
    """Full batch output: cases, solution spaces, metrics, and optimization results.

    All tuple fields are aligned by case order.  ``solution_spaces`` contains
    boxes for box solution space optimization (SSO) and region tuples for component SSO.

    Attributes
    ----------
    cases : tuple[BatchCase, ...]
        Ordered cases retained for downstream processing.
    solution_spaces : tuple[object, ...]
        One box per box SSO case, or one region tuple per component SSO case,
        aligned with case order.
    metrics : tuple[SsoMetrics, ...]
        Processed metrics aligned with the batch cases.
    optimization_results : tuple[SsoResult, ...]
        Ordered optimization results retained for downstream processing.
    """

    cases: tuple[BatchCase, ...]
    solution_spaces: tuple[object, ...]
    metrics: tuple[SsoMetrics, ...]
    optimization_results: tuple[SsoResult, ...]


@dataclass(frozen=True, slots=True, eq=False)
class BatchSsoRun(ImmutableArrayRecord):
    """One completed solution space optimization (SSO) case delivered by an iterator.

    Attributes
    ----------
    case : BatchCase
        Case that produced the result.
    solution_space : object
        Final box or tuple of component regions.
    metrics : BoxRunMetrics or ComponentRunMetrics
        Scientific summaries calculated from the complete optimization result.
    optimization_result : BoxOptimizationResult or ComponentOptimizationResult or None
        Complete trace by default. Explicit metrics-only streaming returns ``None``.
    executed_options : BoxSsoOptions or ComponentSsoOptions
        Options that the case ran with: the fixed and case options, after
        :class:`BatchCaseLimits` when the batch received limits. The record keeps them also
        with metrics-only streaming, so a comparison can always state what ran.

    Notes
    -----
    The iterator retains no collection of completed traces. Store this record when
    later random access is needed. Discarding the trace preserves its final space
    and summaries, but removes later sample-level analysis for that case.
    """

    case: BatchCase
    solution_space: object
    metrics: SsoMetrics
    optimization_result: SsoResult | None
    executed_options: BoxSsoOptions | ComponentSsoOptions


class CaseLimitsWarning(UserWarning):
    """Warn that batch case limits changed what a case executes.

    Batch SSO issues this warning in two situations. In the first, :class:`BatchCaseLimits`
    changes the executed options of at least one case. In the second, the limits make two
    cases with different declared options execute equal options. Equal executed options
    cannot show the effect of the declared difference, so a comparison of those cases needs
    care.
    """


@dataclass(frozen=True, slots=True)
class BatchCaseLimits:
    """Common limits on the executed options of every batch case.

    The limits reduce the work of a whole batch study, for example a quick tutorial run.
    They keep the declared ratios between the sample counts of the cases. They take
    precedence over the fixed and the case options. ``None`` sets no limit.

    Attributes
    ----------
    sample_count : int or None, default=None
        Positive integer. The limit multiplies every phase sample count of every case by one
        common factor. A phase sample count is each entry of the exploration and
        consolidation schedules. The factor is ``min(1, sample_count / largest)``. The
        product is rounded down and kept at least one. ``largest`` is the largest phase
        sample count over all cases and phases.
    maximum_iterations : int or None, default=None
        Nonnegative integer cap on each resolved phase iteration limit.
    maximum_function_evaluations : int or None, default=None
        Nonnegative integer cap on the total evaluation cap of each case.

    Raises
    ------
    ValueError
        If ``sample_count`` is not a positive integer or ``None``, or another limit is not a
        nonnegative integer or ``None``.

    Notes
    -----
    One common factor keeps the ratios between the declared sample counts before rounding,
    so a reduced study still compares the cases at their declared relative sizes. Rounding
    down and the minimum of one row can still change a ratio.
    """

    sample_count: int | None = None
    maximum_iterations: int | None = None
    maximum_function_evaluations: int | None = None

    def __post_init__(self) -> None:
        """Require integer limits in their documented ranges.

        No call-time inputs.

        The method reads ``sample_count``, ``maximum_iterations``, and
        ``maximum_function_evaluations``.
        Each limit may be None. Otherwise sample count is a positive non-Boolean integer;
        iteration and function-evaluation caps are nonnegative non-Boolean integers.
        None leaves the corresponding case-table limit unspecified.

        Returns
        -------
        None
            No return value.
        """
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
    """Return the shortest decimal text that reads back to a number, without an exponent.

    Parameters
    ----------
    value : float
        Number of a numeric workbook cell.

    Returns
    -------
    str
        Positional decimal text with trailing zeros and a trailing decimal point removed, for
        example ``"12"`` for 12.0, ``"0.5"`` for 0.5, and ``"0.0000001"`` for 1e-7.

    Notes
    -----
    NumPy gives the shortest digits that read back to the same float64 value (``unique=True``)
    and writes them without an exponent. The Rust ``f64`` display rule of DesignOptRs gives the
    same text, so a numeric identifier or text cell names the same thing in both readers.
    """
    return np.format_float_positional(value, trim="-")


def _identifier(value: object, name: str, row_number: int) -> str:
    """Return the text of one ``id`` or ``reference_id`` cell with the shared cell-text rule.

    Parameters
    ----------
    value : object
        Cell value: text from a comma-separated values (CSV) file, or a workbook value.
    name : str
        ``"id"`` or ``"reference_id"``, used in the error message.
    row_number : int
        One-based table row, used in the error message.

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
    DesignOptRs rejects the same cells.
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
    """Parse one spreadsheet value, mapping blank cells/strings to ``None``.

    A blank cell means "not given" for this case, so the case inherits the fixed option.

    Parameters
    ----------
    value : object
        Raw cell value from the comma-separated values (CSV) reader or the workbook reader.
    limits : InputLimits
        Text-length, literal-depth, and literal-element limits for the parsed value.

    Returns
    -------
    object
        ``None`` for an empty or whitespace-only cell. Otherwise the value converted by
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

    The file is decoded as UTF-8. A leading byte order mark (BOM), which some spreadsheet
    programs write, is removed. The comma-separated values (CSV) rules apply with the given
    delimiter: a double quote quotes a field, and a doubled quote inside it is one quote.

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

    Parameters
    ----------
    path : Path
        Existing delimited-text file, decoded as UTF-8 with an optional byte order mark.

    Returns
    -------
    str
        The candidate character, tab, semicolon, comma, or vertical bar, that occurs most
        often outside double quotes in the header line. A tie selects the earlier character in
        that order.

    Raises
    ------
    ValueError
        If no candidate occurs outside double quotes in the header line, or the file is not
        valid UTF-8.

    Notes
    -----
    The header line is the text before the first carriage return or line feed. The scan reads
    the whole line; the file-size limit of :func:`read_batch_cases` already bounds it. A double
    quote toggles a quoted state, so a doubled quote inside quoted text changes nothing.

    Theory: the header holds names only, so a comma or a semicolon inside a matrix literal of a
    data row cannot affect the choice. Every valid table has the two headers ``id`` and
    ``reference_id``, so its header holds at least one delimiter. DesignOptRs applies the same
    rule to the same bytes.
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

    The batch reader reads the first worksheet of OpenPyXL, ``worksheets[0]``. OpenPyXL lists
    the sheets in workbook order and leaves out chart sheets, which hold no cells. The function
    reads the sheet titles and their relationship types from ``xl/workbook.xml`` and
    ``xl/_rels/workbook.xml.rels``. It keeps the first sheet that is not a chart sheet and
    returns the titles of the other sheets. The archive limits are checked first, so that no
    member expands beyond them.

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
        """Return the sheets in workbook order; the reader reads the first.

        No call-time inputs.

        Returns
        -------
        Sequence[Any]
            OpenPyXL worksheets or OpenDocument worksheets.
        """

    def close(self) -> None:
        """Release the workbook.

        No call-time inputs.

        Returns
        -------
        None
            No return value.
        """


def _workbook_rows(
    path: Path,
    limits: InputLimits,
) -> tuple[list[str], list[dict[str, object]]]:
    """Read the first sheet of a workbook batch table and close the workbook.

    The reader uses the cached result of each formula and never evaluates a formula. It reads
    cell objects, so that the cell type identifies error cells. Before OpenPyXL loads an
    Office Open XML workbook, the preflight checks the archive, the shared strings, and the XML
    of the first worksheet. It does not check the other sheets, because the reader never loads
    them. An OpenDocument spreadsheet (``.ods``) is read with
    :func:`designoptpy.core.io.load_opendocument_workbook`, whose preflight checks every sheet,
    because its parser builds every sheet when it opens the file. The reader then uses the
    first sheet in document order.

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

    Every other suffix raises ``ValueError``; a legacy ``.xls`` or binary ``.xlsb`` workbook
    must be saved as ``.xlsx``. ``.xltx`` and ``.xltm`` are Excel templates in the archive
    format of ``.xlsx`` and ``.xlsm``. Reading ``.xlsm`` and ``.xltm`` runs no macros.

    Parameters
    ----------
    filename : str or pathlib.Path
        Batch table with a suffix of the table above. Workbook support requires the package's
        optional ``io`` dependency.
    limits : InputLimits or None, optional
        Limits for table or workbook bytes, rows, columns, cells, text, and option literals.
        ``None`` selects ``InputLimits()``.
    delimiter : str or None, optional
        One ASCII character other than a double quote, a carriage return, a line feed, or NUL.
        It replaces the suffix rule for every delimited-text suffix. ``None``, the default,
        uses the suffix rule. A workbook suffix with a delimiter raises ``ValueError``.

    Returns
    -------
    tuple of BatchCase
        Cases in source-row order. Empty option cells become ``None`` and inherit
        fixed run policies. The ``id`` and ``reference_id`` cells are stripped of surrounding
        whitespace; a blank ``id`` rejects, and a blank ``reference_id`` means no reference.
        A numeric identifier cell of a workbook gives the shortest decimal text that reads back
        to the same number, without an exponent: 12 gives ``"12"`` and 1e-7 gives
        ``"0.0000001"``. Row/cell limits include the header in both CSV and Excel. The literal
        depth and element limits bound each parsed option value.

    Raises
    ------
    TypeError
        If ``delimiter`` is neither a string nor ``None``, or ``limits`` is not
        ``InputLimits``. Both are checked before any file access.
    ValueError
        If the suffix is unsupported, ``delimiter`` is not a valid character or is given for a
        workbook, the delimiter of a ``.txt`` or ``.dat`` header cannot be detected, a header
        is blank, repeated, or not a text cell, or the exact ``id`` and ``reference_id``
        headers are absent. If an identifier cell is a Boolean or a nonfinite number. If a
        workbook cell holds an error value or a date.
    ImportError
        If workbook input is requested without the optional ``io`` dependencies.

    Notes
    -----
    Delimiter detection (``.txt`` and ``.dat`` without ``delimiter``): the reader decodes the
    file as UTF-8, removes a leading byte order mark, and takes the header line, the text
    before the first carriage return or line feed. It counts tab, semicolon, comma, and
    vertical bar outside double-quoted text, where a double quote toggles the quoted state.
    The character with the largest count wins; a tie selects the earlier one in that order. A
    header without any of them raises ``ValueError``. A space is never a delimiter, because a
    matrix literal such as ``[1 2]`` holds spaces and a space-separated table cannot hold a
    blank cell. The rule reads only the header, which holds names, so a comma inside a matrix
    literal of a data row cannot change the choice. After the delimiter is known, every
    delimited table follows the CSV rules: a double quote quotes a field, a doubled quote is
    one quote, rows are rectangular, and the same limits apply.

    The headers ``id`` and ``reference_id`` are compared exactly, so ``ID`` is an option
    column, not the identifier. Every other header is an option name. The batch runner checks
    those names later: :func:`batch_sso_stochastic_analysis` rejects a name that the selected
    SSO option record does not define, and :func:`run_batch` passes every name to its runner.
    Repeated ids and references that name no case raise when a batch starts.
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
    """Construct and validate a batch-case sequence before any run starts.

    Parameters
    ----------
    cases : object
        Candidate sequence of ``BatchCase`` records. A string is rejected.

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

    Factory failures propagate unchanged.

    Parameters
    ----------
    factory : CaseEvaluatorFactory
        Function that receives one case and returns its isolated evaluator.
    case : BatchCase
        Case passed to ``factory``.

    Returns
    -------
    DesignEvaluator
        Evaluator returned by ``factory``.

    Raises
    ------
    TypeError
        If the factory result does not implement ``DesignEvaluator``.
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

    At most ``workers`` cases run or wait for their turn at one time. The calling thread makes
    each generator copy before it submits the case, so every case starts from the state of
    ``baseline``, as in the serial loop.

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

    Raises
    ------
    Exception
        The failure of the earliest case in index order that fails. The cases that already
        run finish before the error leaves the iterator; no later case starts.

    Notes
    -----
    A later case can finish first. Its record then waits in memory until every earlier case
    is yielded. Closing the iterator early also waits for the running cases.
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
    """Yield generic cases with isolated evaluators and identical random-generator starts.

    ``case.options`` overrides ``fixed_options``.  ``runner`` is called with
    keyword arguments ``evaluator`` and ``rng`` plus the merged options.  Each case receives
    a full copy of one starting random number generator (RNG) built from ``rng``.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases in execution and output order.
    runner : Callable[..., object]
        Function called once per case with ``evaluator``, ``rng``, and the merged option keywords.
    fixed_options : Mapping[str, object] | None
        Options applied to every batch case before case-specific overrides.
    evaluator_factory : CaseEvaluatorFactory | None
        Optional factory that creates an evaluator per case. It receives the current case.
    rng : numpy.random.Generator | int | None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. Each case receives a full copy of that generator, made
        with ``designoptpy.core.sampling.copy_generator``, so every case starts from the same
        state and a supplied Generator does not advance.
        An integer seed reproduces the starts across invocations. None draws fresh
        operating-system entropy once for the whole batch.
    workers : int, default=1
        Number of threads that run cases at the same time. The default 1 runs the cases one
        after the other on the calling thread. A larger value runs up to ``workers`` cases
        at once on worker threads; see Notes.

    Yields
    ------
    BatchRun
        One complete runner output paired with its case, in input order.

    Raises
    ------
    TypeError
        If cases or evaluator factories violate their input or result contracts, or
        ``workers`` is not an integer.
    ValueError
        If case identifiers are empty or duplicated, or ``workers`` is below one.

    Notes
    -----
    Creating the iterator performs no work. First advancement validates all case
    identifiers. Each later advancement executes one case. Store yielded records
    for random access, or process and release them to bound retained results.
    Runner progress occurs during execution. A failure preserves its exception
    type and receives a note identifying its case.

    With ``workers`` above one, the factory and the runner run on worker threads, and they
    must be safe for concurrent calls. Each case still gets its own generator copy, so a
    runner that keeps no shared state returns the same result as in the serial loop. The
    records still arrive in input order, and the earliest failing case in input order
    raises. Progress messages of concurrent cases interleave, and wall-clock diagnostics grow
    under contention. Python threads share the global interpreter lock (GIL), so threads
    save time only when the runner spends its time in code that releases the lock, such as
    compiled models or external solvers. A pure-Python runner gains nothing.
    """

    processed = _validate_batch_cases(cases)
    worker_count = validate_integer(workers, "workers", minimum=1)
    fixed = {} if fixed_options is None else dict(fixed_options)
    baseline = np.random.default_rng(rng)

    def run_case(index: int, generator: np.random.Generator) -> BatchRun:
        """Create the evaluator of one case, run the runner, and pair the output with its case.

        Parameters
        ----------
        index : int
            Zero-based case index in input order.
        generator : numpy.random.Generator
            Full copy of the common starting generator for this case.

        Returns
        -------
        BatchRun
            The runner output paired with its case.

        Raises
        ------
        Exception
            A failure of the factory or the runner, with a note that names the case.
        """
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
    """Run reproducible box or component solution space optimization (SSO) batches.

    Parameters
    ----------
    cases : sequence of BatchCase or path-like
        Constructed cases or a batch table accepted by :func:`read_batch_cases`. A table,
        constructed cases, and ``fixed_options`` use the option field names of the selected SSO
        workflow, and an unknown name raises ``ValueError`` before any model work. A table path
        uses the suffix rule of :func:`read_batch_cases`. Call ``read_batch_cases`` first to
        pass an explicit ``delimiter``.
    evaluator : DesignEvaluator
        Shared evaluator; ``evaluator_factory`` can create isolated instances.
    initial_design : object
        Initial design forwarded to the selected optimizer.
    design_space_lower, design_space_upper : array-like, shape (n_variables,)
        Full design-domain bounds.
    component_layout : ComponentLayout or None
        A layout selects component SSO; otherwise the function runs box SSO.
    fixed_options : mapping or None
        Options applied before each case's nonblank overrides.
    evaluator_factory : callable or None
        Factory that receives each case and creates its isolated evaluator.
    box_optimizer, component_optimizer : callable
        Optimizers for the selected box or component workflow.
    box_postprocessor, component_postprocessor : callable
        Functions that convert full optimization results into scientific metric summaries.
    input_limits : InputLimits or None
        Limits for input comma-separated values (CSV) or workbook tables.
    rng : numpy.random.Generator | int | None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. Each case receives a full copy of that generator, made
        with ``designoptpy.core.sampling.copy_generator``, so every case starts from the same
        state and a supplied Generator does not advance.
        An integer seed reproduces the starts across invocations. None draws fresh
        operating-system entropy once for the whole batch.
    case_limits : BatchCaseLimits or None, default=None
        Common limits on the executed options of every case; see
        :func:`iter_batch_sso_stochastic_analysis`. Each optimization result keeps the
        executed options in its ``options`` field. ``None`` applies no limit.
    workers : int, default=1
        Number of threads that run cases at the same time; see
        :func:`iter_batch_sso_stochastic_analysis`. The default runs the cases one after the
        other.

    Returns
    -------
    BatchSsoResult
        Aligned cases, final spaces, metrics, and all full optimization traces.

    Raises
    ------
    TypeError
        If the evaluator or an injected factory violates the evaluator protocol, or
        ``case_limits`` is not ``BatchCaseLimits`` or ``None``.
    ValueError
        If cases, bounds, or options are invalid. All options are checked before execution.

    Warns
    -----
    CaseLimitsWarning
        When ``case_limits`` changes the executed settings of a case, and when it makes two
        cases with different options execute equal options.

    Notes
    -----
    Every case option is validated before model work. Every case starts from a separate
    full copy of one random number generator (RNG) built from ``rng``. A full copy
    (``designoptpy.core.sampling.copy_generator``) keeps the seed sequence as well as the bit
    state. Samplers such as Latin-hypercube sampling spawn child generators from the seed
    sequence, so those draws match too. Matched starts control initial sampling variation,
    not later random-draw sequences. Pass an integer ``rng`` to reproduce the starts across
    batch invocations.
    Optimizer progress remains live.
    This aggregate retains all completed traces for later scientific analysis.
    Use :func:`iter_batch_sso_stochastic_analysis` to process cases immediately or
    explicitly retain only metrics. That choice changes retained evidence, not
    search thoroughness. Failures keep their original type and gain a case note.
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
    """Run generic batch cases and retain every complete result.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Ordered cases. Nonblank case options override fixed options.
    runner : callable
        Receives ``evaluator``, ``rng``, and merged option keywords for each case.
    fixed_options : mapping or None
        Options supplied to every case before its own overrides.
    evaluator_factory : callable or None
        Factory that receives each case and produces its evaluator.
    rng : numpy.random.Generator | int | None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. Each case receives a full copy of that generator, made
        with ``designoptpy.core.sampling.copy_generator``, so every case starts from the same
        state and a supplied Generator does not advance.
        An integer seed reproduces the starts across invocations. None draws fresh
        operating-system entropy once for the whole batch.
    workers : int, default=1
        Number of threads that run cases at the same time; see :func:`iter_batch`. The
        default runs the cases one after the other.

    Returns
    -------
    BatchResult
        Complete results paired with their cases in input order.

    Raises
    ------
    TypeError
        If cases or evaluator factories violate their input or result contracts.
    ValueError
        If case identifiers are empty or duplicated.

    Notes
    -----
    This aggregate keeps all traces until return. Use :func:`iter_batch` to
    process completed cases immediately. Both paths preserve live runner progress
    and attach case identifiers to failures without changing exception types.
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
        Standard error of the mean, ``sqrt(sample_variance) / sqrt(count)``. ``None`` below
        two observations.
    minimum, maximum : float or None
        Smallest and largest available observation. ``None`` without an observation.

    Notes
    -----
    The sample standard deviation is ``sqrt(sample_variance)``. With fewer than two
    observations no variation can be estimated, so the variance and the standard error are
    ``None``, not zero.
    """

    count: int
    missing: int
    mean: float | None
    sample_variance: float | None
    standard_error: float | None
    minimum: float | None
    maximum: float | None


def _statistical_observation(value: object) -> float | None:
    """Check one optional observation and return it as a float or ``None``.

    Parameters
    ----------
    value : object
        ``None`` or a real number. NumPy integer and floating scalars are real numbers.

    Returns
    -------
    float or None
        ``float(value)``, which can be NaN or infinite, or ``None`` for an unavailable value.

    Raises
    ------
    TypeError
        If ``value`` is a Boolean or not a real number.
    """
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("statistical observations must be real numbers or None")
    return float(value)


def descriptive_statistics(values: Iterable[float | None]) -> DescriptiveStatistics:
    """Return the count, mean, sample variance, standard error, and range of observations.

    ``None`` is an unavailable observation: it adds one to ``missing`` and takes no part in
    the estimates. Every other value must be a finite real number.

    Parameters
    ----------
    values : Iterable[float | None]
        Observations in any order, each a finite real number or ``None``. The numerical
        domain is finite float64 values.

    Returns
    -------
    DescriptiveStatistics
        ``count`` and ``missing`` always. ``mean``, ``minimum``, and ``maximum`` from one
        available observation, ``sample_variance`` and ``standard_error`` from two. An
        estimate that the observations cannot identify is ``None``.

    Raises
    ------
    TypeError
        If an observation is a Boolean or not a real number
        (``statistical observations must be real numbers or None``).
    ValueError
        If an observation is NaN or infinite (``statistical observations must be finite or
        unavailable``). Also, with the messages ``statistical centered differences exceed
        the floating-point range``, ``statistical moments exceed the floating-point range``,
        and ``statistical mean or sample variance is not representable without overflow or
        positive-variance underflow``, if the observations span more than the float64 range
        allows.

    Notes
    -----
    NaN in an outcome is a defect, not a missing run, so it raises instead of being skipped.

    The divisor ``count - 1`` gives the unbiased estimate of the variance of one outcome.
    The standard error estimates the uncertainty of the mean of ``count`` independent
    observations.

    The function updates the mean and the central sum of squares once per observation
    (Welford's recurrence). It centers every value at the first observation, so a small
    spread around a large offset keeps its digits: ``[1e9 + 1, 1e9 + 2, 1e9 + 3]`` gives the
    variance 1.0 exactly. It stores the central sum divided by the square of the largest
    update seen so far and restores that scale only after the division by ``count - 1``, so
    no intermediate sum overflows. DesignOptRs ``descriptive_statistics`` uses the same steps
    and messages.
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

    Each pair holds the outcome of one case and of its reference from the same replicate.
    A pair with an unavailable member gives an unavailable difference, so it adds one to
    ``missing``. The differences go to :func:`descriptive_statistics`.

    Parameters
    ----------
    pairs : Iterable[tuple[float | None, float | None]]
        ``(case, reference)`` pairs, one per replicate. Each member is a finite real number or
        ``None``.

    Returns
    -------
    DescriptiveStatistics
        Statistics of the available differences ``case - reference``.

    Raises
    ------
    TypeError
        If a member is a Boolean or not a real number.
    ValueError
        If a member is NaN or infinite (``paired observations must be finite or
        unavailable``), checked for every pair before any difference is summarized, or if
        :func:`descriptive_statistics` rejects the differences, for example a difference
        that overflows to infinity.

    Notes
    -----
    Pairing keeps the covariance reduction that common random numbers can give. Both
    outcomes of a replicate start from the same random state, so they can be correlated. The
    variance of their difference is ``var(a) + var(b) - 2 cov(a, b)``. It is smaller than the
    sum of the two variances only when the paired outcomes have positive covariance. A shared
    random state does not guarantee this: outcomes that respond to the shared draws in
    opposite directions have negative covariance, and their difference varies more than
    either outcome. A pair must never be matched with the outcome of another replicate,
    because that removes the covariance term. DesignOptRs ``paired_difference_statistics``
    has the same contract.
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

    A blank cell is ``None`` and inherits the fixed option. The empty matrix ``[]`` instead
    replaces the fixed value with "no value". The two meanings must stay distinct until the
    fixed and the case options are merged, so :func:`_options_from_table` returns this marker
    for ``[]`` and :func:`_build_options` resolves it.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        """Return the table text that the marker stands for.

        No call-time inputs.

        Returns
        -------
        str
            ``"[]"``.
        """
        return "[]"


_SET_NONE = _SetNone()


def _accepted_option_names(option_type: type[BoxSsoOptions | ComponentSsoOptions]) -> set[str]:
    """Return the option names that a batch table or option mapping can use.

    Parameters
    ----------
    option_type : type[BoxSsoOptions] | type[ComponentSsoOptions]
        Option record of the selected workflow.

    Returns
    -------
    set of str
        Every init field of ``option_type``, and ``<field>_options`` for each configured-function
        field of ``option_type``.
    """
    names = {field.name for field in fields(option_type) if field.init}
    return names | {f"{name}_options" for name in names & _CONFIGURED_FUNCTIONS}


def _options_from_table[OptionsT: (BoxSsoOptions, ComponentSsoOptions)](
    columns: Mapping[str, object],
    option_type: type[OptionsT],
) -> dict[str, object]:
    """Check the option names of one table row and apply the table cell rules to its values.

    The function checks every name before it converts a value, so an unknown name fails also
    when its cell is blank. Names are compared exactly: letter case, spaces, and punctuation
    count, and no name has an alias. The accepted names are the init fields of
    ``option_type`` and ``<field>_options`` for each of its configured-function fields.

    Parameters
    ----------
    columns : mapping
        Option names and parsed cell values. A ``None`` value is a blank cell.
    option_type : type[BoxSsoOptions] | type[ComponentSsoOptions]
        Option record that the values configure.

    Returns
    -------
    dict[str, object]
        The same names, in input order, with converted values for :func:`_build_options`.
        A blank cell stays ``None``. A cell ``[]`` becomes a marker that sets the field to
        ``None``. Every other value goes through :func:`_table_value`.

    Raises
    ------
    ValueError
        If a name is not an option of ``option_type``. The message lists every unknown name.

    Notes
    -----
    A blank cell and ``[]`` differ. A blank cell gives no value, so the case inherits the fixed
    option. ``[]`` gives the value "none", so it replaces the fixed option. For a work cap,
    such as ``maximum_iterations``, ``None`` selects the automatic or unlimited setting. A field
    that has no ``None`` setting rejects ``[]`` when :func:`_build_options` resolves it.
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
    integer counts, one-dimensional schedules, and flat lists. The function applies these rules,
    recursively, to every value inside a container:

    - A finite whole float becomes the equal ``int``. Other floats stay unchanged.
    - A numeric array with one row or one column becomes a tuple of converted entries, so
      ``[2 4]`` and ``[2;4]`` both give ``(2, 4)``. A one-dimensional array gives the same.
    - An array with more than one row and more than one column stays unchanged.
    - An empty array inside a container becomes ``None``, the Python form of "no value".
    - A list of rows with one row, the parsed form of ``{a,b}``, becomes the flat list
      ``[a, b]``. A list of several rows keeps its rows, so ``{'a',1;'b',2}`` gives
      ``[['a', 1], ['b', 2]]``.
    - A tuple that holds one tuple becomes the flat tuple of its converted entries. This is
      the same rule for the read-only copy of a cell: a ``BatchCase`` stores ``{2,4}`` as
      ``((2.0, 4.0),)``, which gives the schedule ``(2, 4)``.
    - Other lists and tuples keep their type; a mapping keeps its keys. Their items convert.
    - Text, Booleans, integers, callables, and other objects stay unchanged.

    Parameters
    ----------
    value : object
        Parsed cell value, or an item inside one.

    Returns
    -------
    object
        The converted value.

    Notes
    -----
    Every rule keeps the meaning of the cell. A whole float and its integer compare equal, and a
    vector keeps its entries in order. Integer conversion lets one cell set an iteration limit, a
    sample count, or a callback keyword that validates an integer.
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
    """Return whether an option field has a ``None`` ("no value") setting.

    Parameters
    ----------
    option_type : type[BoxSsoOptions] | type[ComponentSsoOptions]
        Option record that defines the field.
    name : str
        Init field name of ``option_type``.

    Returns
    -------
    bool
        True when the declared field type includes ``None``.
    """
    declared = next(item.type for item in fields(option_type) if item.name == name)
    return re.search(r"\bNone\b", str(declared)) is not None


def _enum_value(name: str, value: object) -> object:
    """Convert table-style option values to the typed values of the option records.

    An infinite value of a work cap in :data:`_UNLIMITED_WHEN_INFINITE` becomes ``None``, which
    means "no limit" in the option records. Text of an enumerated option becomes the member that
    it names. The text ``linear``, ``volume``, or ``volume-conservative`` of
    ``growth_adaptation`` becomes the built-in policy of :data:`_GROWTH_ADAPTATION_POLICIES`.
    Text matches under the choice-name rule of :mod:`designoptpy.core.choices`.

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
        names none of the three policies. ``"omega1"`` names ``Omega1`` and ``"Volume"`` names
        ``volume``, but ``"volume conservative"`` names no policy.
    TypeError
        If a ``growth_adaptation`` value is neither text, a callable, nor ``None``, such as a
        number, a Boolean, or a cell.

    Notes
    -----
    Only positive infinity means "no limit". Negative infinity and NaN stay unchanged, and the
    option record rejects them. Infinity for any other option also stays unchanged; the record
    rejects it, because a finite setting is required there.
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
    """Merge, normalize, bind configured functions, and validate one typed option object.

    The names are the option field names, plus ``<field>_options`` for keywords of a configured
    function. A name that is a field of the option record is always that field, so the
    component field ``measure_options`` holds a :class:`~designoptpy.sso.regions.MeasureOptions`,
    while ``measure_options`` of a box record binds keywords to the box ``measure`` function.
    A case value replaces the fixed value of the same name. A blank (``None``) case
    value keeps the fixed value, or the option default when no fixed value exists. The ``[]``
    marker of :func:`_options_from_table` replaces the fixed value with ``None``. A
    ``<field>_options`` entry binds its keywords to the configured function (sampler, trimmer,
    or factory) with :func:`_configure_callback`; a component padding sampler is also bound
    into the default candidate sampler.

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
        configured function options set a value that the workflow passes, or an option
        validator rejects a value.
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

    The names are the columns of a batch table: the field names of :class:`BoxSsoOptions` or
    :class:`ComponentSsoOptions`, plus ``<field>_options`` for the keywords of a configured
    function. Names are compared exactly, and an unknown name raises an error. The values follow
    the table cell rules of a batch table, so ``5.0`` sets an integer count and ``[]`` sets a
    field to ``None``. Configured function ``<field>_options`` values are saved in closures,
    keeping the algorithm interface consistent with Python calling conventions and avoiding
    ignored option cells. ``candidate_factories`` accepts a domain-to-region factory or a tuple
    of component factories. Bind geometric configuration on those factories; each returned
    candidate owns its initialization and trimming methods. ``growth_adaptation`` accepts a
    callable or the text ``linear``, ``volume``, or ``volume-conservative``. Choice values
    follow the choice-name rule of :mod:`designoptpy.core.choices`. The text
    selects :func:`~designoptpy.sso.growth_rate_adaptation_linear`,
    :func:`~designoptpy.sso.growth_rate_adaptation_volume`, or
    :func:`~designoptpy.sso.growth_rate_adaptation_volume_conservative`, the same policies as
    the DesignOptRs names. ``growth_adaptation_options`` then binds keywords, such as
    ``minimum_growth_exponent``, to the selected policy.
    A closure is a nested function that retains configuration from its enclosing function.
    It applies saved options each time the algorithm calls the configured function.

    Parameters
    ----------
    solution_space_type : {"box", "component"}
        Option subclass to construct, matched under the choice-name rule of
        :mod:`designoptpy.core.choices`.
    options : mapping, optional
        Base option names and values. A ``None`` value is blank and keeps the option
        default, as an empty batch cell does. Use ``"off"``, not ``None``, to disable
        ``logging_level`` records.
    **keywords : object
        Values overriding duplicate keys in ``options``, with the same blank ``None`` rule.

    Returns
    -------
    BoxSsoOptions or ComponentSsoOptions
        Fully validated option object with configured function options captured in
        closures.

    Raises
    ------
    ValueError
        If ``solution_space_type`` is not ``"box"`` or ``"component"``. If an option name is
        unknown. If configured function options set a value that the workflow passes. If an
        option validator rejects a value.
    TypeError
        If options are given for a value that cannot be called, or an option validator
        rejects a value. An invalid option value raises ``ValueError`` or ``TypeError``,
        depending on the option and the value.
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
        Each name stays exactly as given; it must be a keyword of the configured function. The
        text values of ``passes`` and ``mode`` become :class:`TrimmingPasses` and
        :class:`TrimmingOrderMode` members. For ``candidate_sampler``, the two portable caps
        are checked: ``maximum_batches`` is a positive integer, and
        ``maximum_refill_batch_size`` is a positive integer or ``None``, where infinity also
        gives ``None`` (no cap).

    Raises
    ------
    ValueError
        If an option sets a value that the workflow passes to callbacks, such as a work cap
        or the random generator. The message names the option and the SSO option to use. If
        a ``passes`` or ``mode`` text is not exactly a member value. If a candidate-sampler
        ``maximum_batches`` is infinite, ``None``, or below one, or a
        ``maximum_refill_batch_size`` is below one.
    TypeError
        If a candidate-sampler cap is not an integer, for example ``2.5``, ``-inf``, or NaN.

    Notes
    -----
    The early conversion of ``passes`` and ``mode`` rejects a wrong value before model work,
    instead of at the first trimming call. The candidate-sampler caps are checked early for
    the same reason. The two caps have the same meaning in DesignOptRs. ``maximum_batches``
    (proposal batches per component, default 1000) has no unlimited setting, because a
    rejection sampler without a batch cap need not end on an empty region. The total proposal
    count has its own cap, ``maximum_sampler_evaluations``. ``maximum_refill_batch_size``
    ``None`` means that one batch holds the requested row count, so infinity in a table cell
    means no cap, as for the other work caps.
    """

    def item(name: str, value: object) -> tuple[str, object]:
        """Check one keyword and convert its enumerated text value.

        Parameters
        ----------
        name : str
            Keyword name of the configured function.
        value : object
            Value paired with ``name``.

        Returns
        -------
        tuple[str, object]
            ``name`` and its value, with an enumerated text value converted to its member.

        Raises
        ------
        ValueError
            If the workflow passes ``name`` itself, an enumerated text value names no member,
            or a candidate-sampler cap is outside its domain.
        TypeError
            If a candidate-sampler cap is not an integer.
        """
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
    """Create a nested function that retains option values for later calls.

    The workflow calls the supplied function during execution; this makes it a callback. The
    enclosing wrapper retains options for later calls, a closure.

    A mapping, a name/value sequence, or rows of name/value pairs bind keyword options (see
    :func:`_callback_keywords`). A bound option replaces a workflow
    keyword of the same name, such as ``passes`` or ``slack``. Options cannot set a value
    that the workflow passes, such as ``controls``, a work cap, or ``rng``. A sequence that is
    not name/value pairs is appended to the positional arguments.

    Parameters
    ----------
    callback : object
        Configured function to wrap.
    raw_options : object
        ``None`` or an empty sequence (no binding), a mapping, a name/value sequence, or a
        positional sequence.
    callback_name : str, default="callback"
        Configured function name used in error messages.

    Returns
    -------
    object
        ``callback`` unchanged when there are no options; otherwise a wrapper with the same
        name and documentation that applies the bound options on every call.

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
        """Recursively bind option values for configured functions owned by configured functions.

        Parameters
        ----------
        mapping : dict[str, object]
            Option mapping in which a nested configured function and its keyword options are bound.

        Returns
        -------
        dict[str, object]
            ``mapping``, changed in place: each nested ``<keyword>_options`` entry is removed,
            and its target configured function is replaced by a wrapper that binds those options.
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
            """Invoke the configured function; bound options replace equal workflow keywords.

            Parameters
            ----------
            *args : object
                Positional arguments supplied by the workflow at call time.
            **kwargs : object
                Workflow keywords; a bound option of the same name replaces one.

            Returns
            -------
            object
                Value returned by the configured function.
            """
            return configured_callback(*args, **{**kwargs, **keywords})

        return configured_keywords
    if isinstance(raw_options, Sequence) and not isinstance(raw_options, (str, bytes)):
        options = tuple(raw_options)

        @wraps(configured_callback)
        def configured_positional(*args: object, **kwargs: object) -> object:
            """Append an explicitly positional configured function option sequence.

            Parameters
            ----------
            *args : object
                Positional arguments supplied by the batch algorithm at call time.
            **kwargs : object
                Keywords forwarded unchanged to the configured function.

            Returns
            -------
            object
                Value returned by the configured function after appending ``options``.
            """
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
    cases can be compared by their executed settings.

    Parameters
    ----------
    options : BoxSsoOptions or ComponentSsoOptions
        Validated case options.

    Returns
    -------
    BoxSsoOptions or ComponentSsoOptions
        Options of the same type with ``exploration_samples``, ``consolidation_samples``,
        and both phase iteration limits explicit, and ``maximum_iterations=None``. The run
        behavior does not change.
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

    The function resolves every case first (:func:`_resolved_case_options`). It then applies
    the limits of :class:`BatchCaseLimits`. The sample limit is one factor,
    ``min(1, sample_count / largest)``, applied to every phase schedule entry of every case,
    rounded down and at least one. The iteration limit caps each phase iteration limit. The
    evaluation limit caps the total evaluation cap. Options are validated again when they
    are rebuilt.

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
    One factor for the whole batch keeps the ratios between the declared sample counts
    before rounding. A factor per case would make every case equal in size. The number of
    samples ``number_samples`` scales with the same factor, so the executed options state
    the limited values everywhere. Evaluation caps never change the iteration limits, so the
    iteration cap and the evaluation cap act independently.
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
    """Yield reproducible box or component solution space optimization (SSO) analyses.

    Parameters
    ----------
    cases : sequence of BatchCase or path-like
        Constructed cases or a batch table accepted by :func:`read_batch_cases`. A table,
        constructed cases, and ``fixed_options`` use the option field names of the selected SSO
        workflow, and an unknown name raises ``ValueError`` before any model work. A table path
        uses the suffix rule of :func:`read_batch_cases`. Call ``read_batch_cases`` first to
        pass an explicit ``delimiter``.
    evaluator : DesignEvaluator
        Shared evaluator; ``evaluator_factory`` can create isolated instances.
    initial_design : object
        Initial design forwarded to the selected optimizer.
    design_space_lower, design_space_upper : array-like, shape (n_variables,)
        Full design-domain bounds.
    component_layout : ComponentLayout, optional
        Supplying a layout selects component SSO; omission selects box SSO.
    fixed_options : mapping, optional
        Options applied to every case before case-specific overrides.
    evaluator_factory : callable, optional
        Factory that receives each case and creates its isolated evaluator.
        When omitted, the shared ``evaluator`` instance is reused.
    box_optimizer : callable
        Box-SSO optimizer used when ``component_layout`` is omitted.
    box_postprocessor : callable
        Converts each box optimization result to its batch metrics.
    component_optimizer : callable
        Component-SSO optimizer used when ``component_layout`` is supplied.
    component_postprocessor : callable
        Converts each component optimization result to its batch metrics.
    input_limits : InputLimits or None, optional
        Limits used only when ``cases`` is a comma-separated values (CSV) or workbook path.
    rng : numpy.random.Generator | int | None
        Source of the common starting generator, converted once by
        ``numpy.random.default_rng``. Each case receives a full copy of that generator, made
        with ``designoptpy.core.sampling.copy_generator``, so every case starts from the same
        state and a supplied Generator does not advance.
        An integer seed reproduces the starts across invocations. None draws fresh
        operating-system entropy once for the whole batch.
    retain_optimization_results : bool, default=True
        If true, each record includes the full optimization trace. Explicit ``False``
        retains final spaces and metrics while yielding ``None`` for the trace. Optimization
        and postprocessing still use complete evidence and unchanged options.
    case_limits : BatchCaseLimits or None, default=None
        Common limits on the executed options of every case. They are one ratio-preserving
        sample factor, a cap on each phase iteration limit, and a cap on the total
        evaluation cap. The limits take precedence over the fixed and case options. ``None``
        applies no limit.
    workers : int, default=1
        Number of threads that run cases at the same time. The default 1 runs the cases one
        after the other on the calling thread. A larger value runs up to ``workers`` cases
        at once on worker threads and requires ``evaluator_factory``; see Notes.

    Yields
    -------
    BatchSsoRun
        One completed case, final space, metrics, executed options, and optionally its full
        trace.

    Raises
    ------
    TypeError
        If the retention flag is not Boolean, ``case_limits`` is not ``BatchCaseLimits`` or
        ``None``, an evaluator violates its protocol, or ``workers`` is not an integer.
    ValueError
        If cases, bounds, or options are invalid, ``workers`` is below one, or ``workers``
        is above one without ``evaluator_factory``. Options are checked on first advancement.

    Warns
    -----
    CaseLimitsWarning
        On first advancement, when ``case_limits`` changes the executed settings of a case,
        and when it makes two cases with different options execute equal options.

    Notes
    -----
    First advancement validates every case's options before any model work. With
    ``case_limits``, it then resolves every case, applies the limits to all cases together,
    and validates the executed options, also before any model work. A reduced batch that
    keeps the declared sample ratios suits tutorials and quick checks. Fixed options cannot
    do this, because case options override them. The reduction is cheaper and can give
    lower-quality regions than the declared settings.
    Subsequent advancement runs one case. Completed traces are not accumulated.
    Every case receives a full copy (``designoptpy.core.sampling.copy_generator``) of one
    starting random number generator (RNG) built from ``rng``, so all cases start from the
    same state. Giving compared cases the same random stream is called common random
    numbers. Matched starts do not guarantee identical later draws when cases consume
    randomness differently. Pass an integer ``rng`` to reproduce the starts across batch
    invocations.
    Retain yielded records for later sample-level analysis, or retain only metrics
    for comparison plots. Metrics-only retention removes later trace analysis;
    it does not reduce search thoroughness or change the optimized result.
    Optimizer progress remains live. Failures receive case notes and stop the iterator.

    With ``workers`` above one, the factory, the optimizer, the postprocessor, and the
    evaluator of each case run on worker threads. The factory must give each case its own
    evaluator, because an evaluator can keep state: a :class:`CompensationEvaluator` with
    ``append_new_closest`` changes its store in every call. A factory that returns one
    shared evaluator declares that this evaluator is safe for concurrent calls. Each case
    still gets its own generator copy and its own evaluator, so its result equals the
    serial result. The records still arrive in input order, and the earliest failing case in
    input order raises after the running cases finish. Progress messages of concurrent cases
    interleave without a case identifier, and the wall-clock diagnostics (iteration timings
    and the ``time_elapsed`` metrics) grow under contention. Python threads share the global
    interpreter lock (GIL), so threads save time only when the evaluator spends its time in
    code that releases the lock, such as compiled models, external solvers, or large NumPy
    operations. A pure-Python evaluator gains nothing. Example: eight box cases with a model
    that releases the lock for 20 ms per call took 3.4 s serially and 2.1 s with four
    workers; with a cheap NumPy model, four workers gave no gain.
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
        """Create the evaluator of one case, optimize, postprocess, and build its record.

        Parameters
        ----------
        index : int
            Zero-based case index in input order.
        generator : numpy.random.Generator
            Full copy of the common starting generator for this case.

        Returns
        -------
        BatchSsoRun
            The completed case record.

        Raises
        ------
        Exception
            A failure of the factory, the optimizer, or the postprocessor, with a note that
            names the case.
        """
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

    - ``individual``: the single-run views of each drawn case.
    - ``comparison``: the cross-run views ``PerformanceComparison-Evaluations``,
      ``PerformanceComparison-Cost``, and ``PerformanceComparisonFinal``.
    - ``sensitivity``: the one-option views
      ``OptionSensitivity/<option>/<reference ID>/Sensitivity``.

    The plotters of :mod:`designoptpy.sso.batch_plotting` take a collection of these values,
    or their text (choice-name rule of :mod:`designoptpy.core.choices`), in ``plot_families``.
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
    zero: a zero measure is a measured value, while a NaN measure is no measurement. The
    batch plotters leave out only ``unavailable`` runs, because they have nothing to draw. A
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
    value: NaN, or plus or minus infinity. A mask keeps missing evidence apart from a numeric
    zero, so a reader never takes an unmeasured value for a measured zero.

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
        Shape ``(n_iterations,)``. Sample purity of each iteration: the fraction of good
        samples, an estimate in ``[0, 1]``.
    evaluations : FloatArray
        Shape ``(n_iterations,)``. Cumulative evaluation count of each iteration, as float64.
    availability : MetricAvailability
        Finite-value masks of the three series.
    status : BatchSeriesStatus
        ``unavailable`` for zero iterations; ``processed-unavailable`` when no iteration has
        finite values of all three series; otherwise ``available``.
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
    """Require batch cases with unique exact IDs.

    Parameters
    ----------
    cases : Sequence[BatchCase]
        Batch cases; an empty sequence is valid.

    Returns
    -------
    None
        No return value.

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
    :func:`designoptpy.sso.batch_plotting.plot_batch_box_metrics` draws for the same inputs.
    For each selected case, it returns the measure before trimming, the sample purity, and the
    cumulative evaluations of every retained iteration, with finite-value masks and an
    availability status. It runs no model and draws no random number.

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
        the measures stay in the units of the configured measure function. The purity lies
        in ``[0, 1]``, and the counts are float64.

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
    The statuses of :class:`BatchSeriesStatus` keep missing evidence apart from zero: a run
    without retained history is ``unavailable``, not a run with a zero measure. A nonfinite
    value (NaN or plus or minus infinity) is False in its mask; it does not raise. The count
    check runs on the full batch, before the selection, so selecting fewer cases does not
    repair a misaligned batch. IDs compare exactly. A ``reference_id`` that names no case is
    accepted, because the series do not use it.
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
    divides every measure, the box run's included, by that measure, so 1 means "as large as
    the box". It runs no model and draws no random number.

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
    batch_box_metric_series : Statuses, masks, and the case selection rule.

    Notes
    -----
    Example: a component measure of 20 becomes 1 against a sampled box measure of 20, or 4
    against a returned box measure of 5. The sample purity always belongs to the sampled
    geometry, so it is never divided. A box run without retained history is accepted with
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
    """Compare scalar or array option values, treating aligned NaNs as equal.

    Parameters
    ----------
    left, right : object
        Option values.

    Returns
    -------
    bool
        True when the values have the same shape and elements, NaN matching NaN. Values that
        NumPy cannot compare fall back to ``==``. NumPy compares a Boolean as a number, so
        ``True`` equals ``1``.
    """
    try:
        return bool(np.array_equal(cast(Any, left), cast(Any, right), equal_nan=True))
    except TypeError:
        return left == right


def _numeric_scalar(value: object) -> float | None:
    """Return a finite numeric scalar, or ``None`` when unsupported.

    Parameters
    ----------
    value : object
        Option value.

    Returns
    -------
    float | None
        The value for a finite real number that is not a Boolean; otherwise ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    result = float(value)
    return result if np.isfinite(result) else None


def _single_entry(schedule: Schedule) -> Schedule:
    """Return a one-entry sample schedule as its integer.

    Parameters
    ----------
    schedule : Schedule
        Sample count or tuple of per-iteration sample counts.

    Returns
    -------
    Schedule
        ``c`` for ``(c,)``; any other schedule unchanged. A run gives ``(c,)`` and ``c`` the
        same samples, so the two forms must compare equal.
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
        ``(False, None)`` when ``name`` is not a field of ``type(options)``, such as a
        ``<field>_options`` keyword name that is not a field. Otherwise ``(True, value)`` with
        the executed value:

        - ``maximum_iterations``: ``sum(options.phase_iterations())``, the total that runs;
        - ``maximum_exploration_iterations`` and ``maximum_consolidation_iterations``: the
          entries of ``options.phase_iterations()``;
        - ``exploration_samples`` and ``consolidation_samples``: the phase schedule, or
          ``number_samples`` when the phase has none;
        - ``number_samples``: the common phase schedule when the two phase schedules are equal,
          else ``options.number_samples``;
        - any other field: its value.

        A one-entry schedule is its integer, also before the ``number_samples`` comparison, so
        ``(20,)`` and ``20`` count as equal schedules.

    Notes
    -----
    The iteration and schedule rows agree with rules 1 to 3 of
    :meth:`CommonSsoOptions.effective_options`. Three rows differ on purpose, because the
    reference vectors of the selection follow this table:

    - ``number_samples`` restates the common schedule also when it has several entries; rule 4
      restates only one constant count.
    - A one-entry schedule ``(20,)`` reads ``20``; ``effective_options()`` keeps the stored form.
    - ``growth_rate`` is the requested rate. ``effective_options()`` clips it under adaptive
      growth, but the sensitivity view shows a clipped start through the recorded first
      exploration growth rate instead, and labels the axis "before clipping".

    A component ``measure_options`` is a field, so it is held; a box ``measure_options`` is the
    keyword mapping of the box ``measure`` function, so it is not held.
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
    """Return validated executed options, one record per case.

    Parameters
    ----------
    executed_options : Sequence[BoxSsoOptions | ComponentSsoOptions] or None
        Executed options aligned with the cases, or ``None``.
    count : int
        Number of cases.

    Returns
    -------
    tuple of options records, or None
        The records in case order, or ``None`` when none were given.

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

    - ``maximum_iterations``: the sum of :meth:`CommonSsoOptions.phase_iterations`;
    - ``maximum_exploration_iterations`` and ``maximum_consolidation_iterations``: its entries;
    - ``exploration_samples`` and ``consolidation_samples``: the phase schedule, or
      ``number_samples`` when the phase has none;
    - ``number_samples``: the common phase schedule when the two are equal, else its value;
    - any other field: its value, so ``growth_rate`` is the requested rate before clipping.

    A one-entry schedule ``(c,)`` reads ``c``, also before the ``number_samples`` comparison.
    The iteration and schedule rows agree with rules 1 to 3 of
    :meth:`CommonSsoOptions.effective_options`; that method also clips ``growth_rate`` and
    restates only a constant common count in ``number_samples``.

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
        """Return the presence and value of an option name in one case.

        Parameters
        ----------
        index : int
            Case position.
        name : str
            Option name.

        Returns
        -------
        tuple of (bool, object)
            ``(True, executed value)`` for a held name; otherwise the declared presence and
            value (``None`` when absent).
        """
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
