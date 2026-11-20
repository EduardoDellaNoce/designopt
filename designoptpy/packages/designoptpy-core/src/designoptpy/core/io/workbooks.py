# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Read bounded Excel and OpenDocument workbook data into design and measure matrices.

The readers validate archive metadata and worksheet coordinates before they load cell rows.
Coordinate checks limit rectangular expansion even when worksheet dimension metadata is
absent or incorrect. An Office Open XML workbook (``.xlsx``) is read with OpenPyXL. An
OpenDocument spreadsheet (``.ods``) is read with python-calamine after its own preflight
(:func:`preflight_opendocument_worksheets`). OpenPyXL, python-calamine, and safe XML
(Extensible Markup Language) parsing are optional dependencies loaded when workbook
operations need them.

Notes
-----
An OpenDocument spreadsheet compresses repetition: one row element can stand for many rows,
and one cell element for many cells. A short file can therefore describe a very large grid.
Only a scan of the XML can bound what the parser builds, so the OpenDocument preflight counts
every repeated position before the parser runs. It counts positions without the parser caps,
so no reader returns a sheet that the parser truncated without an error.
"""

from __future__ import annotations

import io
import posixpath
import re
import zlib
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, time, timedelta
from importlib import import_module
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

# Import only the exception and the handler base class here; defusedxml.sax parses every
# OpenDocument XML part.
from xml.sax import SAXParseException  # nosec B406
from xml.sax.handler import ContentHandler  # nosec B406
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_float_array
from designoptpy.core.input_limits import InputLimits

if TYPE_CHECKING:
    from xml.sax.xmlreader import AttributesImpl  # nosec B406

    from python_calamine import CalamineSheet, CalamineWorkbook


class _Worksheet(Protocol):
    """Define the worksheet methods that the reader needs from an OpenPyXL worksheet.

    OpenPyXL is the Python library that reads Excel workbooks. A supplied object needs the
    listed methods, without inheriting from an OpenPyXL class. This capability-based
    interface uses structural typing through a Python protocol.
    """

    def iter_rows(self, *, values_only: bool) -> Iterable[Sequence[object]]:
        """Yield worksheet rows containing scalar cell values.

        Parameters
        ----------
        values_only : bool
            Request resolved cell values instead of OpenPyXL cell objects.

        Yields
        ------
        sequence of object
            Values for one worksheet row in column order.
        """


class _Workbook(Protocol):
    """Define the workbook members that the reader needs from an OpenPyXL workbook.

    OpenPyXL is the Python library that reads Excel workbooks. A supplied object needs the
    listed members, without inheriting from an OpenPyXL class. This capability-based
    interface uses structural typing through a Python protocol.

    Attributes
    ----------
    worksheets : sequence of _Worksheet
        Available worksheets in workbook order. The reader selects one or more sheets.
    """

    worksheets: Sequence[_Worksheet]

    def close(self) -> None:
        """Release the workbook and its backing archive, if present.

        No input arguments. The method reads resource ownership from the implementing workbook
        instance.

        Returns
        -------
        None
            Release resources without producing table data. The reader calls this method
            after success or failure, so injected workbooks must support cleanup too.
        """


@dataclass(frozen=True, slots=True, eq=False)
class WorkbookModelData(ImmutableArrayRecord):
    """Store workbook design and measure matrices with their column names.

    Each row pairs one design with its measures. NaN marks missing or unparseable numeric cells.

    Parameters
    ----------
    design_samples, measure_samples : array_like
        Two-dimensional floating-point matrices. They may contain NaN for blank or
        unparseable cells.
    design_variable_names, measure_names : tuple of str
        Column names with lengths matching the corresponding matrices.

    Raises
    ------
    ValueError
        If matrices contain complex values, their row counts differ, or names do not match
        column counts.

    Notes
    -----
    Store independent read-only array copies. Each row must pair a design with its measures;
    matching name counts keep column metadata aligned. NaN preserves unavailable cells.

    Row diagnostics: five read-only properties report the data rows that hold a nonfinite
    value. A nonfinite value is NaN, positive infinity, or negative infinity.
    :attr:`invalid_design_rows` and :attr:`invalid_measure_rows` list the rows with at least
    one nonfinite design or measure value. :attr:`complete_rows` lists the rows that are finite
    in every column. :attr:`invalid_design_rows_by_column` and
    :attr:`invalid_measure_rows_by_column` list the nonfinite rows of each column, in the order
    of :attr:`design_variable_names` and :attr:`measure_names`. Each list holds ascending
    zero-based data-row indices: index 0 is the first row after the header row, when there is
    one. The properties compute the lists from the stored matrices, so they cannot disagree
    with them, and they never change the matrices.

    Theory: a model fit uses only complete rows, because one nonfinite value leaves the
    design or its response undefined. This rule is complete-case filtering. The complete rows
    therefore tell, before any fit, which rows a fit will use. The per-column lists locate the
    empty or unparseable cells that made a row invalid, so a reader can correct the workbook.
    """

    design_samples: FloatArray
    measure_samples: FloatArray
    design_variable_names: tuple[str, ...]
    measure_names: tuple[str, ...]

    @property
    def invalid_design_rows(self) -> IntArray:
        """Return the data rows with at least one nonfinite design value.

        No input arguments. The property reads ``design_samples``.

        Returns
        -------
        numpy.ndarray of int64
            Ascending zero-based data-row indices, shape ``(n_invalid,)``. NaN and both
            infinities count as nonfinite. A design matrix with zero columns or zero rows
            gives an empty array. Each call returns a new array.
        """
        finite = np.isfinite(self.design_samples).all(axis=1)
        return np.flatnonzero(~finite).astype(np.int64)

    @property
    def invalid_measure_rows(self) -> IntArray:
        """Return the data rows with at least one nonfinite measure value.

        No input arguments. The property reads ``measure_samples``.

        Returns
        -------
        numpy.ndarray of int64
            Ascending zero-based data-row indices, shape ``(n_invalid,)``. NaN and both
            infinities count as nonfinite. A measure matrix with zero columns or zero rows
            gives an empty array. Each call returns a new array.
        """
        finite = np.isfinite(self.measure_samples).all(axis=1)
        return np.flatnonzero(~finite).astype(np.int64)

    @property
    def complete_rows(self) -> IntArray:
        """Return the data rows that are finite in every design and every measure column.

        No input arguments. The property reads ``design_samples`` and ``measure_samples``.

        Returns
        -------
        numpy.ndarray of int64
            Ascending zero-based data-row indices, shape ``(n_complete,)``. These are the rows
            that complete-case filtering keeps. With zero measure columns, they are the rows
            with a finite design. With zero rows, the array is empty. Each call returns a new
            array.
        """
        finite = np.isfinite(self.design_samples).all(axis=1) & np.isfinite(
            self.measure_samples
        ).all(axis=1)
        return np.flatnonzero(finite).astype(np.int64)

    @property
    def invalid_design_rows_by_column(self) -> tuple[IntArray, ...]:
        """Return, for each design column, the data rows whose value is nonfinite.

        No input arguments. The property reads ``design_samples``.

        Returns
        -------
        tuple of numpy.ndarray of int64
            One array per design column, in the order of ``design_variable_names``. Each array
            holds ascending zero-based data-row indices whose value is NaN or infinite. A
            design matrix with zero columns gives an empty tuple. Each call returns new arrays.
        """
        nonfinite = ~np.isfinite(self.design_samples)
        return tuple(
            np.flatnonzero(nonfinite[:, column]).astype(np.int64)
            for column in range(nonfinite.shape[1])
        )

    @property
    def invalid_measure_rows_by_column(self) -> tuple[IntArray, ...]:
        """Return, for each measure column, the data rows whose value is nonfinite.

        No input arguments. The property reads ``measure_samples``.

        Returns
        -------
        tuple of numpy.ndarray of int64
            One array per measure column, in the order of ``measure_names``. Each array holds
            ascending zero-based data-row indices whose value is NaN or infinite. A measure
            matrix with zero columns gives an empty tuple. Each call returns new arrays.
        """
        nonfinite = ~np.isfinite(self.measure_samples)
        return tuple(
            np.flatnonzero(nonfinite[:, column]).astype(np.int64)
            for column in range(nonfinite.shape[1])
        )

    def __post_init__(self) -> None:
        """Validate sample matrices and require one name per column.

        No input arguments. The method reads ``design_samples``, ``measure_samples``,
        ``design_variable_names``, and ``measure_names`` from this record.

        Returns
        -------
        None
            The method stores independent, read-only real matrices of shapes
            ``(n_samples, n_design)`` and ``(n_samples, n_measure)``, with corresponding name
            tuples. Invalid ranks, complex data, unequal row counts, or name-count mismatches
            raise ``ValueError``.

        Notes
        -----
        Rows pair designs with measures, and names identify columns. NaN denotes unavailable
        cells. This record does not reject signed infinities or validate individual name types.
        """
        design = as_float_array(self.design_samples, name="design_samples", ndim=2)
        measure = as_float_array(self.measure_samples, name="measure_samples", ndim=2)
        if design.ndim != 2 or measure.ndim != 2:
            raise ValueError("workbook samples must be two-dimensional")
        if design.shape[0] != measure.shape[0]:
            raise ValueError(
                "workbook design and measure row counts must match: "
                f"{design.shape[0]} design rows, {measure.shape[0]} measure rows"
            )
        if len(self.design_variable_names) != design.shape[1]:
            raise ValueError("design names must match the design column count")
        if len(self.measure_names) != measure.shape[1]:
            raise ValueError("measure names must match the measure column count")
        object.__setattr__(self, "design_samples", design)
        object.__setattr__(self, "measure_samples", measure)
        ImmutableArrayRecord.__post_init__(self)


def read_workbook_model_data(
    filename: str | Path,
    *,
    quantity_columns: Integral | Sequence[object] = (),
    has_header: bool,
    limits: InputLimits | None = None,
    workbook_loader: Callable[..., object] | None = None,
) -> WorkbookModelData:
    """Read paired design and measure samples from a one- or two-sheet ``.xlsx`` or ``.ods`` file.

    Explicit column selection separates designs from measures. Checks before workbook loading
    and bounded row iteration limit workbook expansion.

    Parameters
    ----------
    filename : path_like
        Path to an Excel ``.xlsx`` workbook or an OpenDocument ``.ods`` spreadsheet. The
        suffix ``.ods``, in any letter case, selects the OpenDocument reader; every other path
        is an Office Open XML workbook. The default loaders require an existing file. A
        supplied loader receives this path.
    quantity_columns : int or sequence of int, optional
        In one-sheet mode, unique measure-column indices starting at zero for the first
        column. Ignored when two worksheets are present.
    has_header : bool
        Treat the first row of each sheet as names. Missing names become ``Column1``,
        ``Column2``, and so on.
    limits : InputLimits or None, optional
        File, archive, worksheet, and cell-text limits. ``None`` selects ``InputLimits()``.
    workbook_loader : callable or None, optional
        Function that loads a workbook with the keyword arguments ``filename``,
        ``read_only=True``, and ``data_only=True``. It returns an object exposing
        ``worksheets`` and ``close()``. The reader closes that object after success or
        failure. ``None`` uses OpenPyXL for ``.xlsx`` and :func:`load_opendocument_workbook`
        for ``.ods``. A supplied loader replaces the default loader for both formats.

    Returns
    -------
    WorkbookModelData
        Design/measure matrices and their column names. Its row diagnostics
        ``invalid_design_rows``, ``invalid_measure_rows``, ``complete_rows``,
        ``invalid_design_rows_by_column``, and ``invalid_measure_rows_by_column`` report the
        data rows with nonfinite values, as zero-based indices that skip the header row.

    Raises
    ------
    ImportError
        If optional OpenPyXL or safe XML parsing support is unavailable or incomplete. For an
        ``.ods`` path without python-calamine or defusedxml, the message is
        ``OpenDocument workbooks (.ods) require the optional dependency: pip install
        'designoptpy-core[io]'``.
    TypeError
        If has_header, quantity_columns, limits, or workbook_loader has an unsupported type.
    ValueError
        If workbook metadata, resource limits, sheet counts, row pairing, or column selection
        is invalid, or an ``.ods`` file fails its preflight or cannot be parsed.

    Notes
    -----
    In one-sheet mode, ``quantity_columns`` contains unique measure-column indices starting at
    zero for the first column; all remaining columns are design variables. With two sheets, the
    first sheet contains designs and the second measures. Every cell is converted
    independently to ``float``:

    - real numbers keep their value;
    - Python Booleans become 1.0 or 0.0;
    - numeric text is parsed by Python ``float`` (including ``inf`` and ``nan``);
    - complex, unparseable, or empty cells become ``NaN``.

    Trailing wholly blank rows are removed, and short rows are padded with ``NaN``.

    Without a supplied loader, the function imports OpenPyXL or python-calamine only when it is
    called. Install the ``designoptpy-core[io]`` extra to enable them. A supplied loader controls
    workbook creation at the file-reading boundary. Existing files still receive archive and
    coordinate checks: :func:`preflight_workbook_worksheets` for an ``.xlsx`` path and
    :func:`preflight_opendocument_worksheets` for an ``.ods`` path. The default ``.ods`` loader
    runs that preflight on the bytes that it parses, so it needs no second preflight.

    The reader closes the workbook after success or failure. Checked worksheet extents prevent
    misleading dimension metadata from truncating values or expanding sparse cells without limits.
    """

    selected_columns = _validate_quantity_columns(quantity_columns)
    if not isinstance(has_header, bool):
        raise TypeError("has_header must be boolean")
    resource_limits = InputLimits() if limits is None else limits
    if not isinstance(resource_limits, InputLimits):
        raise TypeError("limits must be InputLimits or None")
    if workbook_loader is not None and not callable(workbook_loader):
        raise TypeError("workbook_loader must be callable or None")
    path = Path(filename)
    if path.is_file() and path.stat().st_size > resource_limits.maximum_file_bytes:
        raise ValueError(
            f"workbook is {path.stat().st_size:,} bytes; the configured limit is "
            f"{resource_limits.maximum_file_bytes:,} bytes"
        )
    opendocument = path.suffix.casefold() == ".ods"
    worksheet_info: tuple[WorksheetXMLInfo, ...]
    if opendocument and workbook_loader is None:
        # The loader checks the bytes that it parses, so its records replace a preflight.
        opendocument_workbook = load_opendocument_workbook(path, resource_limits)
        worksheet_info = opendocument_workbook.worksheet_info
        workbook = cast(_Workbook, opendocument_workbook)
    else:
        preflight = (
            preflight_opendocument_worksheets if opendocument else preflight_workbook_worksheets
        )
        worksheet_info = preflight(path, resource_limits) if path.is_file() else ()
        if workbook_loader is None:
            try:
                openpyxl = import_module("openpyxl")
            except ImportError as error:
                raise ImportError(
                    "Excel workbook support requires the optional 'designoptpy-core[io]' extra"
                ) from error
            load_workbook_object = openpyxl.__dict__.get("load_workbook")
            if not callable(load_workbook_object):
                raise ImportError("the installed OpenPyXL package does not expose load_workbook")
            load_workbook = cast(Callable[..., object], load_workbook_object)
        else:
            load_workbook = workbook_loader
        workbook = cast(
            _Workbook,
            load_workbook(filename=path, read_only=True, data_only=True),
        )
    try:
        worksheets = tuple(workbook.worksheets)
        if len(worksheets) not in {1, 2}:
            raise ValueError(f"workbooks must contain one or two sheets; found {len(worksheets)}")
        if len(worksheets) == 2:
            design, design_names = _read_numeric_sheet(
                worksheets[0],
                has_header=has_header,
                limits=resource_limits,
                info=worksheet_info[0] if worksheet_info else None,
            )
            measure, measure_names = _read_numeric_sheet(
                worksheets[1],
                has_header=has_header,
                limits=resource_limits,
                info=worksheet_info[1] if worksheet_info else None,
            )
            return WorkbookModelData(design, measure, design_names, measure_names)

        complete, names = _read_numeric_sheet(
            worksheets[0],
            has_header=has_header,
            limits=resource_limits,
            info=worksheet_info[0] if worksheet_info else None,
        )
        if selected_columns and max(selected_columns) >= complete.shape[1]:
            raise ValueError("quantity_columns contains an index outside the workbook column range")
        measure_indices = np.asarray(selected_columns, dtype=np.int64)
        design_indices = np.setdiff1d(
            np.arange(complete.shape[1], dtype=np.int64),
            measure_indices,
            assume_unique=True,
        )
        return WorkbookModelData(
            complete[:, design_indices],
            complete[:, measure_indices],
            tuple(names[index] for index in design_indices),
            tuple(names[index] for index in measure_indices),
        )
    finally:
        workbook.close()


def validate_workbook_archive(path: Path, limits: InputLimits) -> None:
    """Validate the ZIP archive metadata of an Excel workbook before loading cells.

    An Excel Open XML workbook (XLSX) is a ZIP archive of XML (Extensible Markup Language)
    members.

    Parameters
    ----------
    path : pathlib.Path
        Existing workbook container.
    limits : InputLimits
        Member, expanded-byte and compression-ratio limits.

    Returns
    -------
    None
        Return after all members satisfy the limits.

    Raises
    ------
    ValueError
        If the ZIP is unreadable or any archive member violates a limit.
    """

    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
    except (BadZipFile, OSError) as error:
        raise ValueError(f"workbook is not a readable XLSX ZIP archive: {path}") from error
    validate_archive_members(members, limits)


class _ArchiveLimits(Protocol):
    """Define read-only ZIP file archive limits required by workbook consumers."""

    @property
    def maximum_archive_members(self) -> int:
        """Read the permitted number of ZIP archive entries.

        No input arguments.

        Returns
        -------
        int
            Positive member-count limit supplied by the archive policy. The consumer
            compares this count before reading entry contents.
        """
        ...

    @property
    def maximum_archive_expanded_bytes(self) -> int:
        """Read the permitted total size of uncompressed ZIP archive entries.

        No input arguments.

        Returns
        -------
        int
            Positive byte limit supplied by the archive policy. The consumer sums declared
            uncompressed sizes before decompressing entries.
        """
        ...

    @property
    def maximum_archive_compression_ratio(self) -> float:
        """Read the permitted expansion ratio for one ZIP archive entry.

        No input arguments.

        Returns
        -------
        float
            Positive finite limit on uncompressed bytes divided by compressed bytes. The
            consumer rejects excessive expansion before loading entry contents.
        """
        ...


def validate_archive_members(members: Sequence[ZipInfo], limits: _ArchiveLimits) -> None:
    """Reject duplicate, encrypted, oversized, or overcompressed ZIP archive entries.

    Parameters
    ----------
    members : sequence of zipfile.ZipInfo
        Information about files contained in the ZIP file archive to validate before loading
        cell data.
    limits : archive-limit policy
        Member count, expanded bytes and per-member compression ratio limits.

    Returns
    -------
    None
        Return after all entries satisfy the limits.

    Raises
    ------
    ValueError
        If duplicate, encrypted, oversized or overcompressed entries occur.

    Notes
    -----
    The checks read only the declared metadata, before any member is decompressed. The
    compression ratio of a member is its declared uncompressed size divided by its compressed
    size. An empty member has no ratio and passes; a nonempty member with a compressed size
    of zero has an unbounded ratio and is rejected. Worksheet coordinate and XML (Extensible
    Markup Language) validation is separate; use :func:`preflight_workbook_worksheets` for
    complete checks before workbook loading.
    """
    if len(members) > limits.maximum_archive_members:
        raise ValueError(
            f"workbook contains {len(members):,} archive members; the configured limit is "
            f"{limits.maximum_archive_members:,}"
        )
    names = [member.filename for member in members]
    if len(names) != len(set(names)):
        raise ValueError("workbook contains duplicate archive members")
    expanded = sum(member.file_size for member in members)
    if expanded > limits.maximum_archive_expanded_bytes:
        raise ValueError(
            f"workbook declares {expanded:,} expanded bytes; the configured limit is "
            f"{limits.maximum_archive_expanded_bytes:,}"
        )
    for member in members:
        if member.flag_bits & 0x1:
            raise ValueError(f"workbook archive member is encrypted: {member.filename}")
        if member.file_size == 0:
            continue
        if member.compress_size == 0:
            raise ValueError(
                f"workbook archive member has an unbounded compression ratio: {member.filename}"
            )
        ratio = member.file_size / member.compress_size
        if ratio > limits.maximum_archive_compression_ratio:
            raise ValueError(
                f"workbook archive member {member.filename!r} has compression ratio "
                f"{ratio:.1f}; configured limit is {limits.maximum_archive_compression_ratio:.1f}"
            )


@dataclass(frozen=True, slots=True)
class WorksheetXMLInfo:
    """Store validated worksheet extents and diagnostics for stored formula results.

    A formula cache is the result saved by a spreadsheet program; this reader does not
    recalculate formulas.

    Parameters
    ----------
    title : str
        Workbook-visible worksheet name.
    archive_member : str
        Extensible Markup Language (XML) member path in the workbook archive: the worksheet
        part of an Excel Open XML workbook (XLSX), or ``content.xml`` for every sheet of an
        OpenDocument spreadsheet (``.ods``).
    maximum_row, maximum_column : int
        Header-inclusive extent from declared dimensions and actual coordinates.
    uncached_formula_coordinates : frozenset[str]
        Cell coordinates containing formulas without a nonempty cached value. Consumers
        decide which formulas require numeric cached results.
    formula_coordinates : frozenset[str], optional
        Every formula cell, including cells with cached values. Readers following the field
        rules validate cached result types when a field requires real numeric data.
    error_coordinates : frozenset[str], optional
        Cells that hold an error result, such as ``#DIV/0!``: an XLSX cell whose type
        attribute ``t`` is ``e``, or an OpenDocument cell with ``calcext:value-type="error"``.
        The field means the same for both formats.

    Notes
    -----
    Every coordinate is an A1 coordinate in uppercase, such as ``B12``.
    """

    title: str
    archive_member: str
    maximum_row: int
    maximum_column: int
    uncached_formula_coordinates: frozenset[str]
    formula_coordinates: frozenset[str] = frozenset()
    error_coordinates: frozenset[str] = frozenset()


# An Excel cell coordinate: column letters, then a row number without a leading zero.
_CELL_COORDINATE = re.compile(r"([A-Za-z]+)([1-9][0-9]*)")
# Upper bound of the local-name cache of one XML part. A valid part has a few distinct tags,
# so the bound only limits the memory that a crafted part with many distinct tags can use.
_MAXIMUM_CACHED_TAGS = 256


def _local_name(tag: str, cache: dict[str, str]) -> str:
    """Return the XML element name without its namespace, with a cache per XML part.

    Parameters
    ----------
    tag : str
        Element tag as the parser reports it, such as ``{namespace}row``.
    cache : dict of str to str
        Local names already found in this part. The function adds new names until the cache
        holds ``_MAXIMUM_CACHED_TAGS`` entries.

    Returns
    -------
    str
        The part after the last ``}``, such as ``row``.

    Notes
    -----
    A worksheet repeats a few tags, such as ``row``, ``c``, and ``v``, for every cell. The
    cache replaces the string split of each repeated tag by one dictionary lookup.
    """
    name = cache.get(tag)
    if name is None:
        name = tag.rsplit("}", 1)[-1]
        if len(cache) < _MAXIMUM_CACHED_TAGS:
            cache[tag] = name
    return name


def _xml_coordinate(value: str, limits: InputLimits, row_digits: int) -> tuple[int, int]:
    """Decode a bounded Excel Open XML (XLSX) cell coordinate without allocating a grid.

    XML means Extensible Markup Language.

    Parameters
    ----------
    value : str
        Cell coordinate with a letter column and positive row number, such as ``B12``,
        without a sheet name.
    limits : InputLimits
        Hard row and column limits, enforced while decoding to avoid creating arbitrarily
        large integers from malicious coordinate attributes.
    row_digits : int
        Digit count of ``limits.maximum_rows``. The caller computes it once per worksheet.

    Returns
    -------
    tuple of int
        Row and column positions starting at one for the first row or column.

    Raises
    ------
    ValueError
        If the syntax is invalid or the coordinate exceeds its row or column limit.

    Notes
    -----
    The function decodes column letters as a base-26 positional value. It checks bounds during
    decoding, before constructing a rectangular worksheet or an arbitrarily large row integer.
    """
    match = _CELL_COORDINATE.fullmatch(value)
    if match is None:
        raise ValueError("worksheet contains an invalid cell coordinate")
    row_text = match.group(2)
    if len(row_text) > row_digits:
        raise ValueError("worksheet exceeds maximum_rows")
    row = int(row_text)
    if row > limits.maximum_rows:
        raise ValueError("worksheet exceeds maximum_rows")
    column = 0
    for character in match.group(1).upper():
        column = 26 * column + ord(character) - ord("A") + 1
        if column > limits.maximum_columns:
            raise ValueError("worksheet exceeds maximum_columns")
    return row, column


def _xml_cell_coordinate(row: int, column: int) -> str:
    """Encode a validated cell position as an Excel cell coordinate, such as ``B12``.

    Parameters
    ----------
    row, column : int
        Positive row and column positions, starting at one.

    Returns
    -------
    str
        Column letters in bijective base 26 (``A`` to ``Z``, then ``AA``), followed by the
        row number.
    """
    letters: list[str] = []
    while column:
        column, remainder = divmod(column - 1, 26)
        letters.append(chr(ord("A") + remainder))
    return "".join(reversed(letters)) + str(row)


def _check_sheet_extent(rows: int, columns: int, limits: InputLimits) -> None:
    """Reject worksheet extents above the row, column, or cell budgets, including header rows.

    Parameters
    ----------
    rows, columns : int
        Nonnegative rectangular extent, header row included.
    limits : InputLimits
        Row, column, and cell budgets.

    Returns
    -------
    None
        Return when the rectangular extent meets every budget. No data is loaded or changed.

    Raises
    ------
    ValueError
        If ``rows``, ``columns``, or their product ``rows * columns`` exceeds its budget.
        The product counts the empty cells inside the rectangle.
    """
    if rows > limits.maximum_rows:
        raise ValueError("worksheet exceeds maximum_rows")
    if columns > limits.maximum_columns:
        raise ValueError("worksheet exceeds maximum_columns")
    if rows * columns > limits.maximum_cells:
        raise ValueError("worksheet exceeds maximum_cells")


def preflight_workbook_worksheets(
    filename: str | Path, limits: InputLimits, *, skip_worksheets: Iterable[str] = ()
) -> tuple[WorksheetXMLInfo, ...]:
    """Validate archive metadata, cell text, and coordinates before OpenPyXL loads cell objects.

    Actual cell coordinates bound expansion independently of the declared worksheet dimensions.
    Shared-string and inline rich-text runs count together as one resolved cell text value.

    Parameters
    ----------
    filename : path_like
        Existing Excel Open XML workbook (XLSX)/macro-enabled Excel Open XML workbook (XLSM)
        ZIP container.
    limits : InputLimits
        File, archive, row, column, cell and text limits. Row and cell budgets include
        headers and empty cells in the rectangular worksheet extent.
    skip_worksheets : iterable of str, default=()
        Titles of worksheets that the caller will not read. Their XML is not checked and they
        have no returned metadata. The archive and the shared-string table are still checked,
        because the workbook shares them with the other worksheets.

    Returns
    -------
    tuple of WorksheetXMLInfo
        Worksheet metadata in workbook order. Actual coordinates expand missing or
        understated dimension metadata; no worksheet values are loaded into cell objects or
        arrays.

    Raises
    ------
    TypeError
        If ``limits`` is not an :class:`InputLimits`.
    ValueError
        If archive or XML (Extensible Markup Language) metadata are invalid, or a configured
        limit is exceeded. Also if a numeric formula cell has a nonempty cached value that is
        not a finite number.
    ImportError
        If the optional safe XML parser from ``designoptpy-core[io]`` is absent.
    OSError
        If the file cannot be read.

    Notes
    -----
    The function streams text entries before OpenPyXL creates its shared-string table or cell
    objects. XML parsing still uses the archive byte limits. Phonetic annotations are excluded
    because they do not form the resolved cell value. The bounded row iterator checks resolved
    values again after loading.
    """
    if not isinstance(limits, InputLimits):
        raise TypeError("limits must be InputLimits")
    path = Path(filename)
    skipped = frozenset(skip_worksheets)
    if path.stat().st_size > limits.maximum_file_bytes:
        raise ValueError("workbook exceeds maximum_file_bytes")
    validate_workbook_archive(path, limits)
    try:
        from defusedxml.common import DefusedXmlException
        from defusedxml.ElementTree import ParseError, iterparse, parse
    except ImportError as error:
        raise ImportError("safe workbook XML parsing requires 'designoptpy-core[io]'") from error
    result: list[WorksheetXMLInfo] = []
    try:
        with ZipFile(path) as archive:
            shared_members = {"xl/sharedStrings.xml"} & set(archive.namelist())
            if "[Content_Types].xml" in archive.namelist():
                with archive.open("[Content_Types].xml") as stream:
                    for node in parse(stream).getroot():
                        if node.attrib.get("ContentType", "").endswith("sharedStrings+xml"):
                            shared_members.add(node.attrib.get("PartName", "").lstrip("/"))
            for shared_member in sorted(shared_members):
                if shared_member not in archive.namelist():
                    raise ValueError("shared-string relationship does not name contained XML")
                with archive.open(shared_member) as stream:
                    entry_length = phonetic_depth = 0
                    table = None
                    local_names: dict[str, str] = {}
                    for event, node in iterparse(stream, events=("start", "end")):
                        tag = _local_name(node.tag, local_names)
                        if event == "start":
                            if table is None:
                                table = node
                            if tag == "si":
                                entry_length = 0
                            elif tag == "rPh":
                                phonetic_depth += 1
                        elif tag == "rPh":
                            phonetic_depth -= 1
                        elif tag == "t":
                            if not phonetic_depth:
                                entry_length += len(node.text or "")
                                if entry_length > limits.maximum_string_length:
                                    raise ValueError("workbook cell exceeds maximum_string_length")
                            node.clear()
                        elif tag == "si" and table is not None:
                            table.clear()
            with archive.open("xl/_rels/workbook.xml.rels") as stream:
                relations = {
                    node.attrib["Id"]: (node.attrib.get("Target", ""), node.attrib.get("Type", ""))
                    for node in parse(stream).getroot()
                    if node.attrib.get("TargetMode") != "External"
                }
            with archive.open("xl/workbook.xml") as stream:
                workbook_xml = parse(stream).getroot()
            sheets = [
                node for node in workbook_xml.iter() if node.tag.rsplit("}", 1)[-1] == "sheet"
            ]
            for sheet in sheets:
                if sheet.attrib.get("name") in skipped:
                    continue
                identifier = sheet.attrib.get(
                    "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", ""
                )
                target, relationship_type = relations.get(identifier, ("", ""))
                if relationship_type and not relationship_type.endswith("/worksheet"):
                    continue
                member = posixpath.normpath(
                    target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target)
                )
                if not member.startswith("xl/") or member not in archive.namelist():
                    raise ValueError("worksheet relationship does not name contained XML")
                rows = columns = row_index = column_index = produced = 0
                cell_text_length = phonetic_depth = 0
                uncached: set[str] = set()
                formulas: set[str] = set()
                errors: set[str] = set()
                row_digits = len(str(limits.maximum_rows))
                local_names = {}
                # Every change of the extent is checked at once, so an unchanged extent has
                # already passed _check_sheet_extent and needs no second check.
                with archive.open(member) as stream:
                    for event, node in iterparse(stream, events=("start", "end")):
                        tag = _local_name(node.tag, local_names)
                        if event == "start":
                            if tag == "dimension":
                                reference = node.attrib.get("ref", "")
                                if reference:
                                    end_row, end_column = _xml_coordinate(
                                        reference.split(":")[-1], limits, row_digits
                                    )
                                    if end_row > rows or end_column > columns:
                                        rows, columns = max(rows, end_row), max(columns, end_column)
                                        _check_sheet_extent(rows, columns, limits)
                            elif tag == "c":
                                cell_text_length = 0
                            elif tag == "rPh":
                                phonetic_depth += 1
                            elif tag == "row":
                                try:
                                    row_index = int(node.attrib.get("r", row_index + 1))
                                except ValueError as error:
                                    raise ValueError(
                                        "worksheet contains an invalid row coordinate"
                                    ) from error
                                if row_index < 1:
                                    raise ValueError("worksheet contains an invalid row coordinate")
                                column_index = 0
                                if row_index > rows:
                                    rows = row_index
                                    _check_sheet_extent(rows, columns, limits)
                        elif tag == "rPh":
                            phonetic_depth -= 1
                        elif tag == "c":
                            coordinate = node.attrib.get("r")
                            if coordinate is not None:
                                cell_row, column_index = _xml_coordinate(
                                    coordinate, limits, row_digits
                                )
                            else:
                                cell_row, column_index = row_index, column_index + 1
                                if cell_row < 1:
                                    raise ValueError("worksheet contains a cell outside a row")
                                coordinate = _xml_cell_coordinate(cell_row, column_index)
                            produced += 1
                            if cell_row > rows or column_index > columns:
                                rows, columns = max(rows, cell_row), max(columns, column_index)
                                _check_sheet_extent(rows, columns, limits)
                            if produced > limits.maximum_cells:
                                raise ValueError("worksheet exceeds maximum_cells")
                            children = {
                                _local_name(child.tag, local_names): child for child in node
                            }
                            if node.attrib.get("t") == "e":
                                errors.add(coordinate.upper())
                            if "f" in children:
                                formulas.add(coordinate.upper())
                            cached = children.get("v")
                            cached_text = "" if cached is None else (cached.text or "").strip()
                            if "f" in children and cached_text and node.attrib.get("t", "n") == "n":
                                try:
                                    cached_numeric = float(cached_text)
                                except ValueError:
                                    cached_numeric = np.nan
                                if not np.isfinite(cached_numeric):
                                    location = coordinate or "implicit coordinate"
                                    raise ValueError(
                                        f"worksheet formula at {location} requires "
                                        "a finite numeric cache; recalculate and save the workbook"
                                    )
                            if "f" in children and (
                                "v" not in children or not (children["v"].text or "").strip()
                            ):
                                uncached.add(coordinate.upper())
                            node.clear()
                        elif tag == "t":
                            if not phonetic_depth:
                                cell_text_length += len(node.text or "")
                            if cell_text_length > limits.maximum_string_length:
                                raise ValueError("workbook cell exceeds maximum_string_length")
                        elif tag == "row":
                            node.clear()
                result.append(
                    WorksheetXMLInfo(
                        sheet.attrib.get("name", ""),
                        member,
                        rows,
                        columns,
                        frozenset(uncached),
                        frozenset(formulas),
                        frozenset(errors),
                    )
                )
    except (KeyError, ParseError, DefusedXmlException) as error:
        raise ValueError("workbook contains invalid or missing XML metadata") from error
    return tuple(result)


def iter_bounded_worksheet_rows(
    worksheet: _Worksheet,
    *,
    limits: InputLimits,
    values_only: bool = True,
    info: WorksheetXMLInfo | None = None,
) -> Iterable[tuple[object, ...]]:
    """Yield worksheet rows while enforcing row, column, and cell limits.

    Bound the rectangular extent before retaining each row, including empty cells within that
    extent.

    Parameters
    ----------
    worksheet : worksheet-like
        OpenPyXL worksheet or supplied object exposing ``iter_rows``.
    limits : InputLimits
        Maximum row/cell counts, including headers, and maximum cell text length.
    values_only : bool, optional
        False preserves styled OpenPyXL cells; True yields resolved values.
    info : WorksheetXMLInfo or None, optional
        Metadata checked before loading cells. Read-only dimensions are reset to avoid
        truncation by understated metadata, and the validated column extent is requested.

    Yields
    ------
    tuple of object
        One bounded row. An excess row is rejected before it is retained.

    Raises
    ------
    ValueError
        If a declared extent, produced extent or cell text exceeds a limit.
    """
    if info is not None:
        _check_sheet_extent(info.maximum_row, info.maximum_column, limits)
        reset = getattr(worksheet, "reset_dimensions", None)
        if callable(reset):
            reset()
    else:
        declared_rows = getattr(worksheet, "max_row", None)
        declared_columns = getattr(worksheet, "max_column", None)
        _check_sheet_extent(
            declared_rows if isinstance(declared_rows, int) else 0,
            declared_columns if isinstance(declared_columns, int) else 0,
            limits,
        )
    kwargs: dict[str, object] = {"values_only": values_only}
    if info is not None and info.maximum_column:
        kwargs["max_col"] = info.maximum_column
    iterator = cast(Callable[..., Iterable[Sequence[object]]], worksheet.iter_rows)(**kwargs)
    width = cells = 0
    for index, row in enumerate(iterator, start=1):
        width = max(width, len(row))
        cells += len(row)
        _check_sheet_extent(index, width, limits)
        if cells > limits.maximum_cells:
            raise ValueError("worksheet exceeds maximum_cells")
        for cell in row:
            value = cell if values_only else getattr(cell, "value", None)
            if isinstance(value, str) and len(value) > limits.maximum_string_length:
                raise ValueError("workbook cell exceeds maximum_string_length")
        yield tuple(row)


def _validate_quantity_columns(value: object) -> tuple[int, ...]:
    """Require unique, nonnegative, measure-column indices starting at zero for the first column.

    Parameters
    ----------
    value : int or sequence of int
        One column index or a sequence of indices. Booleans are not indices.

    Returns
    -------
    tuple of int
        Built-in integer indices in their supplied order.

    Raises
    ------
    TypeError
        If ``value`` is text or neither an integer nor a sequence.
    ValueError
        If an entry is a Boolean, not an integer, negative, or repeated.
    """
    if isinstance(value, bool):
        raise ValueError("quantity_columns must contain nonnegative integer indices")
    if isinstance(value, Integral):
        value = (value,)
    if isinstance(value, (str, bytes)):
        raise TypeError("quantity_columns must be a sequence of integers")
    if not isinstance(value, Sequence):
        raise TypeError("quantity_columns must be an integer or sequence of integers")
    columns = tuple(value)
    validated: list[int] = []
    for item in columns:
        if isinstance(item, bool) or not isinstance(item, Integral):
            raise ValueError("quantity_columns must contain nonnegative integer indices")
        column = int(item)
        if column < 0:
            raise ValueError("quantity_columns must contain nonnegative integer indices")
        validated.append(column)
    if len(set(validated)) != len(validated):
        raise ValueError("quantity_columns must not contain duplicates")
    return tuple(validated)


# Cell types that _cell_to_float converts with float() or to NaN, without other rules. Booleans,
# text, NumPy numbers, and other types keep the per-cell conversion.
_PLAIN_NUMERIC_CELL_TYPES: frozenset[type] = frozenset((int, float, type(None)))


def _read_numeric_sheet(
    worksheet: _Worksheet,
    *,
    has_header: bool,
    limits: InputLimits,
    info: WorksheetXMLInfo | None = None,
) -> tuple[FloatArray, tuple[str, ...]]:
    """Read bounded worksheet rows into a rectangular numeric matrix and its column names.

    Parameters
    ----------
    worksheet : worksheet-like
        Read-only worksheet or supplied object yielding one row at a time through
        ``iter_rows``.
    has_header : bool
        Treat the first row as names rather than numeric samples.
    limits : InputLimits
        Maximum rows, columns, cells, and cell text length. Row and cell counts include
        headers.
    info : WorksheetXMLInfo or None
        Validated coordinate extent used to recover absent/understated metadata.

    Returns
    -------
    data, names : tuple
        Numeric matrix with one sample per row and one name per column. Trailing wholly
        blank rows are removed; short rows are padded with NaN cells. An empty or wholly
        blank sheet gives a ``(0, 0)`` matrix and no names. Missing or empty header names
        become ``Column1``, ``Column2``, and so on.

    Raises
    ------
    ValueError
        If declared or produced worksheet data exceed a limit.

    Notes
    -----
    Retain bounded rows, remove wholly blank trailing rows, then allocate one rectangular array.
    Padding short rows with NaN preserves column alignment. Parse each cell independently so an
    unparseable cell does not discard another column's numeric values. A row of only Python
    ``int``, ``float``, and empty cells converts in one array call with the same values.
    """
    rows = list(iter_bounded_worksheet_rows(worksheet, limits=limits, info=info))
    while rows and all(value is None for value in rows[-1]):
        rows.pop()
    if not rows:
        return np.empty((0, 0), dtype=np.float64), ()
    width = max(len(row) for row in rows)
    if width > limits.maximum_columns:
        raise ValueError(
            f"worksheet contains {width:,} columns; the configured limit is "
            f"{limits.maximum_columns:,}"
        )
    if len(rows) * width > limits.maximum_cells:
        raise ValueError(
            f"worksheet contains {len(rows) * width:,} cells; the configured limit is "
            f"{limits.maximum_cells:,}"
        )
    if has_header:
        # iter_bounded_worksheet_rows already rejected every text cell above the length limit.
        names = tuple(
            str(value) if value is not None and str(value) else f"Column{index + 1}"
            for index, value in enumerate(rows[0] + (None,) * (width - len(rows[0])))
        )
        data_rows = rows[1:]
    else:
        names = tuple(f"Column{index + 1}" for index in range(width))
        data_rows = rows
    data = np.full((len(data_rows), width), np.nan, dtype=np.float64)
    for row_index, row in enumerate(data_rows):
        if all(type(value) in _PLAIN_NUMERIC_CELL_TYPES for value in row):
            # A row of exact int, float, and None cells converts in one call. NumPy gives the
            # values of float(value), NaN for None, and the same OverflowError for an integer
            # above the float64 range.
            data[row_index, : len(row)] = np.array(row, dtype=np.float64)
            continue
        for column_index, value in enumerate(row):
            data[row_index, column_index] = _cell_to_float(
                value,
                maximum_text_length=limits.maximum_string_length,
            )
    return data, names


def _cell_to_float(value: object, *, maximum_text_length: int) -> float:
    """Convert a cell to a floating-point value. NaN results when the value cannot be parsed.

    Converting an accepted cell value to the required numeric type is coercion. A failed
    conversion produces the unavailable-value marker NaN, meaning not-a-number.

    Parameters
    ----------
    value : object
        Resolved cell value from the worksheet reader. A supplied worksheet loader can
        produce any type.
    maximum_text_length : int
        Largest accepted text length in characters.

    Returns
    -------
    float
        ``float(value)`` for a Python Boolean (1.0 or 0.0), a Python ``int`` or ``float``, or
        a NumPy number. For text, the value that Python ``float`` parses after white space is
        removed, which includes ``inf`` and ``nan``. NaN for an empty cell, unparseable text,
        or another type, such as a date or a NumPy Boolean. Every complex number gives NaN:
        a Python ``complex`` and every NumPy complex type, such as ``numpy.complex64``.

    Raises
    ------
    ValueError
        If a text cell is longer than ``maximum_text_length``.
    TypeError
        If ``float`` rejects a NumPy number, such as a ``numpy.timedelta64`` value.

    Notes
    -----
    A worksheet cell holds one real value. ``float`` of a NumPy complex number keeps only its
    real part and drops the imaginary part with a warning. The reader therefore marks every
    complex form as unavailable before conversion, so no complex cell becomes a real number.
    """
    if value is None:
        return np.nan
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.number)) and not isinstance(
        value, (complex, np.complexfloating)
    ):
        return float(value)
    if isinstance(value, str):
        if len(value) > maximum_text_length:
            raise ValueError(
                f"workbook cell contains {len(value):,} characters; the configured limit is "
                f"{maximum_text_length:,}"
            )
        try:
            return float(value.strip())
        except ValueError:
            return np.nan
    return np.nan


# --- OpenDocument spreadsheets (.ods) -------------------------------------------------------

# The exact bytes of the ``mimetype`` member of an OpenDocument spreadsheet. The template media
# type (``...spreadsheet-template``) differs, so a template is rejected.
_OPENDOCUMENT_MEDIA_TYPE = b"application/vnd.oasis.opendocument.spreadsheet"
_OPENDOCUMENT_IMPORT_ERROR = (
    "OpenDocument workbooks (.ods) require the optional dependency: "
    "pip install 'designoptpy-core[io]'"
)
# The spreadsheet grid of the shared parser: positions at or beyond these zero-based limits are
# dropped by the parser with a log warning only, so the preflight rejects them.
_GRID_ROWS = 1_048_576
_GRID_COLUMNS = 16_384
# The cell attributes that make the parser store a cell. A cell with none of them is blank.
_OCCUPYING_ATTRIBUTES = frozenset(
    {
        "office:value-type",
        "office:value",
        "office:string-value",
        "office:date-value",
        "office:time-value",
        "office:boolean-value",
        "table:formula",
    }
)
_CELL_ELEMENTS = frozenset({"table:table-cell", "table:covered-table-cell"})
# A repeat or space count: ASCII digits only.
_DECIMAL_COUNT = re.compile(r"[0-9]+", re.ASCII)
# A cell fill: "#" and six hexadecimal digits in any letter case.
_FILL_TEXT = re.compile(r"#[0-9A-Fa-f]{6}", re.ASCII)
# The longest parent chain of one cell style that the fill resolution follows.
_MAXIMUM_STYLE_CHAIN = 16

type OpenDocumentValue = str | float | bool | date | time | timedelta | None
"""A cell value of an OpenDocument sheet: text, a number, a Boolean, a date or time, or blank."""
type _CellType = Literal["n", "s", "b", "d", "e"]


@dataclass(frozen=True, slots=True)
class OpenDocumentCell:
    """Store one cell of an OpenDocument sheet with an OpenPyXL-like type code.

    Attributes
    ----------
    value : str | float | bool | datetime.date | datetime.time | datetime.timedelta | None
        Cell value from the parser. A number is a ``float``, also a whole number (``100``
        gives ``100.0``). ``None`` is a blank cell, an empty text cell, or a formula without a
        saved result. An error cell holds its text, such as ``"#DIV/0!"``.
    data_type : {"n", "s", "b", "d", "e"}
        OpenPyXL cell type code: ``"n"`` for a number or a blank cell, ``"s"`` for text,
        ``"b"`` for a Boolean, ``"d"`` for a date, time, or duration, and ``"e"`` for an error
        cell.
    coordinate : str
        A1 coordinate of the cell, such as ``B12``.
    fill_color : str | None, default=None
        Background color as ``#rrggbb`` in lowercase, or ``None`` without a resolved fill.
        Only a workbook loaded with this sheet in ``fill_worksheets`` resolves fills.

    Notes
    -----
    The type codes are the OpenPyXL codes, so the batch and X-Ray rules for error and date
    cells apply to both formats unchanged. OpenDocument has no error value type. A program
    that saves an error result writes it as text with ``calcext:value-type="error"``, and the
    preflight marks such cells, so their type is ``"e"``.
    """

    value: OpenDocumentValue
    data_type: _CellType
    coordinate: str
    fill_color: str | None = None


@dataclass(frozen=True, slots=True)
class _FillRuns:
    """Store resolved cell fills of one sheet as runs, without one entry per position.

    Attributes
    ----------
    rows : tuple[tuple[int, int, tuple[tuple[int, int, str], ...]], ...]
        One entry per row element with at least one filled cell: the zero-based first row,
        the row after the last, and the column runs ``(first column, column after the last,
        "#rrggbb")``. Row entries and column runs are in increasing order and do not overlap.

    Notes
    -----
    A repeated row or cell stands for many positions. Runs keep the memory proportional to
    the XML elements, not to the positions that they describe.
    """

    rows: tuple[tuple[int, int, tuple[tuple[int, int, str], ...]], ...] = ()

    def at(self, row: int, column: int) -> str | None:
        """Return the fill of one zero-based position, or ``None``.

        Parameters
        ----------
        row, column : int
            Zero-based position.

        Returns
        -------
        str | None
            ``#rrggbb`` fill text, or ``None`` when no run covers the position.
        """
        index = bisect_right(self.rows, (row, _GRID_ROWS * 2)) - 1
        if index < 0:
            return None
        first, stop, runs = self.rows[index]
        if not first <= row < stop:
            return None
        run = bisect_right(runs, (column, _GRID_COLUMNS * 2)) - 1
        if run < 0:
            return None
        start, end, color = runs[run]
        return color if start <= column < end else None


@dataclass(frozen=True, slots=True)
class _OpenDocumentScan:
    """Store the result of one OpenDocument preflight.

    Attributes
    ----------
    worksheets : tuple[WorksheetXMLInfo, ...]
        One record per sheet in document order.
    error_positions : tuple[frozenset[tuple[int, int]], ...]
        Zero-based ``(row, column)`` positions of the error cells of each sheet.
    fills : Mapping[str, _FillRuns]
        Resolved fills of each requested sheet that exists, keyed by its title.
    """

    worksheets: tuple[WorksheetXMLInfo, ...]
    error_positions: tuple[frozenset[tuple[int, int]], ...]
    fills: Mapping[str, _FillRuns]


def _decimal_count(attributes: AttributesImpl, name: str) -> int:
    """Return a repeat or space count attribute, 1 when it is absent.

    Parameters
    ----------
    attributes : xml.sax.xmlreader.AttributesImpl
        Attributes of one element, keyed by their qualified names.
    name : str
        Qualified attribute name, such as ``table:number-rows-repeated``.

    Returns
    -------
    int
        The count, at least 1.

    Raises
    ------
    ValueError
        If the text is not a decimal integer of ASCII digits with a value of at least 1.
        Python refuses to convert more than 4,300 digits; such a count is also invalid.
    """
    text = attributes.get(name)
    if text is None:
        return 1
    try:
        count = int(text) if _DECIMAL_COUNT.fullmatch(text) else 0
    except ValueError:
        count = 0
    if count < 1:
        raise ValueError(f"the .ods workbook has an invalid {name} value '{text}'")
    return count


class _StyleCollector(ContentHandler):
    """Collect the table-cell styles of an OpenDocument part as a streaming handler.

    A style is a ``style:style`` element with ``style:family="table-cell"`` inside
    ``office:automatic-styles`` or, when ``include_common`` is true, ``office:styles``. Each
    style records its optional ``style:parent-style-name`` and the optional
    ``fo:background-color`` of its ``style:table-cell-properties`` child. The first definition
    of a name wins.
    """

    def __init__(
        self, styles: dict[str, tuple[str | None, str | None]], *, include_common: bool
    ) -> None:
        """Start a collector that adds styles to a shared mapping.

        Parameters
        ----------
        styles : dict[str, tuple[str | None, str | None]]
            Mapping from a style name to its parent name and background text. The collector
            adds new names only.
        include_common : bool
            True also collects the common styles of ``office:styles``.

        Returns
        -------
        None
            No return value.
        """
        super().__init__()
        self.styles = styles
        self._sections = (
            {"office:automatic-styles", "office:styles"}
            if include_common
            else {"office:automatic-styles"}
        )
        self._section_depth = 0
        self._style: str | None = None
        self._parent: str | None = None
        self._background: str | None = None

    def startElement(self, name: str, attrs: AttributesImpl) -> None:  # noqa: N802
        """Open a style section, a cell style, or its cell properties.

        Parameters
        ----------
        name : str
            Qualified element name.
        attrs : xml.sax.xmlreader.AttributesImpl
            Element attributes keyed by qualified name.

        Returns
        -------
        None
            No return value.
        """
        if name in self._sections:
            self._section_depth += 1
        elif self._section_depth and name == "style:style":
            if attrs.get("style:family") == "table-cell":
                self._style = attrs.get("style:name")
                self._parent = attrs.get("style:parent-style-name")
                self._background = None
        elif self._style is not None and name == "style:table-cell-properties":
            background = attrs.get("fo:background-color")
            if background is not None:
                self._background = background

    def endElement(self, name: str) -> None:  # noqa: N802
        """Store a completed cell style or close a style section.

        Parameters
        ----------
        name : str
            Qualified element name.

        Returns
        -------
        None
            No return value.
        """
        if name in self._sections:
            self._section_depth -= 1
        elif name == "style:style" and self._style is not None:
            self.styles.setdefault(self._style, (self._parent, self._background))
            self._style = None


class _ContentScan(ContentHandler):
    """Scan ``content.xml`` once and bound every sheet before the parser builds cells.

    The handler sees the qualified element and attribute names, such as ``table:table-row``,
    as the shared parser does, so a rebound namespace prefix cannot hide a sheet from it.
    It applies contract rules 4 to 11 of :func:`preflight_opendocument_worksheets` and raises
    ``ValueError`` at the first violation, before the scan reads further.
    """

    def __init__(self, limits: InputLimits, fill_worksheets: frozenset[str]) -> None:
        """Start a scan with its limits and the sheets whose fills are needed.

        Parameters
        ----------
        limits : InputLimits
            Row, column, cell, text, and expanded-byte limits.
        fill_worksheets : frozenset[str]
            Titles of the sheets whose styled cells are recorded for fill resolution. An
            empty set records no style and no style run.

        Returns
        -------
        None
            No return value.
        """
        super().__init__()
        self.limits = limits
        self.fill_worksheets = fill_worksheets
        self.styles: dict[str, tuple[str | None, str | None]] = {}
        self._styles = (
            _StyleCollector(self.styles, include_common=False) if fill_worksheets else None
        )
        self.worksheets: list[WorksheetXMLInfo] = []
        self.error_positions: list[frozenset[tuple[int, int]]] = []
        self.style_runs: dict[str, list[tuple[int, int, int, int, str]]] = {}
        self._titles: set[str] = set()
        self._completed_cells = 0
        self._text_total = 0
        self._depth = 0
        self._title: str | None = None
        self._table_depth = 0

    def _start_sheet(self, attrs: AttributesImpl) -> None:
        """Begin one sheet after the name checks of rule 4.

        Parameters
        ----------
        attrs : xml.sax.xmlreader.AttributesImpl
            Attributes of the ``table:table`` element.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the table lies inside another table, has no name, or repeats a name.
        """
        if self._title is not None:
            raise ValueError(
                "the .ods workbook has a table inside a table; "
                "the reader supports plain sheets only"
            )
        title = attrs.get("table:name")
        if not title:
            raise ValueError("the .ods workbook has a sheet without a name")
        if title in self._titles:
            raise ValueError(f"the .ods workbook has two sheets named '{title}'")
        self._titles.add(title)
        self._title = title
        self._table_depth = self._depth
        self._row_position = self._row_start = self._row_repeat = self._column = 0
        self._in_row = False
        self._row_depth = 0
        self._cell_depth = 0
        self._rows = self._columns = 0
        self._uncached: set[str] = set()
        self._formulas: set[str] = set()
        self._errors: set[tuple[int, int]] = set()
        self._runs: list[tuple[int, int, int, int, str]] | None = (
            [] if title in self.fill_worksheets else None
        )

    def _occupy(self, column: int, columns: int) -> None:
        """Extend the sheet extent by one occupied cell and check rules 8 and 9.

        Parameters
        ----------
        column : int
            Zero-based first column of the cell.
        columns : int
            Column repeat count of the cell.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If a position lies beyond the grid, or the extent exceeds a limit.
        """
        last_row = self._row_start + self._row_repeat - 1
        last_column = column + columns - 1
        if last_row >= _GRID_ROWS or last_column >= _GRID_COLUMNS:
            raise ValueError(
                f"the .ods sheet '{self._title}' has a value beyond row 1,048,576 or column 16,384"
            )
        rows = max(self._rows, last_row + 1)
        width = max(self._columns, last_column + 1)
        if (rows, width) != (self._rows, self._columns):
            self._rows, self._columns = rows, width
            _check_sheet_extent(rows, width, self.limits)
            if self._completed_cells + rows * width > self.limits.maximum_cells:
                raise ValueError("workbook sheets exceed maximum_cells together")

    def _add_text(self, length: int) -> None:
        """Add characters to the current cell text and check the cell limit.

        Parameters
        ----------
        length : int
            Nonnegative number of characters.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the cell text exceeds ``maximum_string_length``.
        """
        self._cell_text += length
        if self._cell_text > self.limits.maximum_string_length:
            raise ValueError("workbook cell exceeds maximum_string_length")

    def _add_total(self, length: int) -> None:
        """Add text of all repeated positions to the workbook total and check its limit.

        Parameters
        ----------
        length : int
            Nonnegative number of characters, already multiplied by the positions.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the total exceeds ``maximum_archive_expanded_bytes``.
        """
        self._text_total += length
        if self._text_total > self.limits.maximum_archive_expanded_bytes:
            raise ValueError("workbook text exceeds maximum_archive_expanded_bytes")

    def _start_cell(self, attrs: AttributesImpl) -> None:
        """Count one cell element of a row: rules 5, 6, 10, and 11.

        Parameters
        ----------
        attrs : xml.sax.xmlreader.AttributesImpl
            Attributes of the cell element.

        Returns
        -------
        None
            No return value.
        """
        start = self._column
        columns = _decimal_count(attrs, "table:number-columns-repeated")
        self._cell_start, self._cell_columns = start, columns
        self._cell_depth = self._depth
        self._measuring = False
        self._annotation_depth = 0
        names = attrs.getNames()
        if any(name in _OCCUPYING_ATTRIBUTES for name in names):
            self._occupy(start, columns)
            positions = self._row_repeat * columns
            rows = range(self._row_start, self._row_start + self._row_repeat)
            formula = attrs.get("table:formula")
            if formula is not None:
                # The parser keeps a copy of the formula text for every position.
                self._add_total(len(formula) * positions)
                coordinates = {
                    _xml_cell_coordinate(row + 1, column + 1)
                    for row in rows
                    for column in range(start, start + columns)
                }
                self._formulas.update(coordinates)
                if "office:value-type" not in names:
                    self._uncached.update(coordinates)
            if attrs.get("calcext:value-type") == "error":
                self._errors.update(
                    (row, column) for row in rows for column in range(start, start + columns)
                )
            string_value = attrs.get("office:string-value")
            self._cell_text = 0
            if string_value is not None:
                self._add_text(len(string_value))
                self._add_total(len(string_value) * positions)
            elif attrs.get("office:value-type") == "string":
                self._measuring = True
                self._paragraphs = 0
        style = attrs.get("table:style-name")
        if self._runs is not None and style is not None:
            self._runs.append((self._row_start, self._row_repeat, start, columns, style))

    def startElement(self, name: str, attrs: AttributesImpl) -> None:  # noqa: N802
        """Handle one start element of ``content.xml``.

        Parameters
        ----------
        name : str
            Qualified element name.
        attrs : xml.sax.xmlreader.AttributesImpl
            Element attributes keyed by qualified name.

        Returns
        -------
        None
            No return value.
        """
        self._depth += 1
        if self._styles is not None and self._title is None:
            self._styles.startElement(name, attrs)
        if name == "table:table":
            self._start_sheet(attrs)
        elif self._title is None:
            return
        elif self._cell_depth:
            if not self._measuring:
                return
            if name == "office:annotation":
                self._annotation_depth += 1
            elif self._annotation_depth:
                return
            elif name == "text:p":
                self._paragraphs += 1
                if self._paragraphs > 1:
                    self._add_text(1)
            elif name == "text:s":
                self._add_text(_decimal_count(attrs, "text:c"))
        elif name == "table:table-row":
            if not self._in_row:
                self._in_row = True
                self._row_depth = self._depth
                self._row_start = self._row_position
                self._row_repeat = _decimal_count(attrs, "table:number-rows-repeated")
                self._column = 0
        elif name in _CELL_ELEMENTS and self._in_row:
            self._start_cell(attrs)

    def characters(self, content: str) -> None:
        """Count the text of a measured string cell outside its annotations.

        Parameters
        ----------
        content : str
            Character data.

        Returns
        -------
        None
            No return value.
        """
        if (
            self._title is not None
            and self._cell_depth
            and self._measuring
            and not self._annotation_depth
        ):
            self._add_text(len(content))

    def endElement(self, name: str) -> None:  # noqa: N802
        """Handle one end element of ``content.xml``.

        Parameters
        ----------
        name : str
            Qualified element name.

        Returns
        -------
        None
            No return value.
        """
        depth = self._depth
        self._depth -= 1
        if self._styles is not None and self._title is None:
            self._styles.endElement(name)
        if self._title is None:
            return
        if self._cell_depth:
            if depth == self._cell_depth:
                if self._measuring:
                    self._add_total(self._cell_text * self._row_repeat * self._cell_columns)
                self._column = self._cell_start + self._cell_columns
                self._cell_depth = 0
                self._measuring = False
            elif name == "office:annotation" and self._measuring:
                self._annotation_depth -= 1
        elif name == "table:table-row" and self._in_row and depth == self._row_depth:
            self._in_row = False
            self._row_position = self._row_start + self._row_repeat
        elif name == "table:table" and depth == self._table_depth:
            self._finish_sheet()

    def _finish_sheet(self) -> None:
        """Store the record of the completed sheet and add its rectangle to the total.

        No call-time inputs.

        Returns
        -------
        None
            No return value.
        """
        assert self._title is not None
        self.worksheets.append(
            WorksheetXMLInfo(
                self._title,
                "content.xml",
                self._rows,
                self._columns,
                frozenset(self._uncached),
                frozenset(self._formulas),
                frozenset(
                    _xml_cell_coordinate(row + 1, column + 1) for row, column in self._errors
                ),
            )
        )
        self.error_positions.append(frozenset(self._errors))
        if self._runs is not None:
            self.style_runs[self._title] = self._runs
        self._completed_cells += self._rows * self._columns
        self._title = None


def _parse_part(archive: ZipFile, member: str, handler: ContentHandler) -> None:
    """Stream one XML member of an OpenDocument archive through a SAX handler.

    Parameters
    ----------
    archive : zipfile.ZipFile
        Archive that passed the member checks.
    member : str
        Member name, such as ``content.xml``.
    handler : xml.sax.handler.ContentHandler
        Handler that receives qualified element names.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If the member is not well-formed XML, holds a document type declaration, or the
        handler rejects its content.

    Notes
    -----
    The Simple API for XML (SAX) parser streams the part without building a tree. Namespace
    processing is off, so the handler sees qualified names such as ``table:table``, as the
    shared parser does. ``forbid_dtd=True`` rejects any document type declaration, which also
    blocks every entity definition.
    """
    from defusedxml import sax as defensive_sax
    from defusedxml.common import DefusedXmlException

    try:
        with archive.open(member) as stream:
            defensive_sax.parse(stream, handler, forbid_dtd=True)
    except DefusedXmlException as error:
        raise ValueError(
            f"the .ods workbook member {member} declares a document type, which the reader rejects"
        ) from error
    except SAXParseException as error:
        raise ValueError(f"the .ods workbook member {member} is not well-formed XML") from error


class _EncryptionScan(ContentHandler):
    """Detect a ``manifest:encryption-data`` element in ``META-INF/manifest.xml``."""

    def __init__(self) -> None:
        """Start a scan that has found no encryption.

        No call-time inputs.

        Returns
        -------
        None
            No return value.
        """
        super().__init__()
        self.encrypted = False

    def startElement(self, name: str, attrs: AttributesImpl) -> None:  # noqa: N802
        """Mark the package as encrypted at a ``manifest:encryption-data`` element.

        Parameters
        ----------
        name : str
            Qualified element name.
        attrs : xml.sax.xmlreader.AttributesImpl
            Element attributes. Unused.

        Returns
        -------
        None
            No return value.
        """
        del attrs
        if name == "manifest:encryption-data":
            self.encrypted = True


def _style_fill(name: str, styles: Mapping[str, tuple[str | None, str | None]]) -> str | None:
    """Resolve the background fill of one cell style through its parent chain (rule 13).

    Parameters
    ----------
    name : str
        Style name of the cell, from ``table:style-name``.
    styles : Mapping[str, tuple[str | None, str | None]]
        Parent name and background text of each table-cell style.

    Returns
    -------
    str | None
        ``#rrggbb`` in lowercase, or ``None`` for no fill: the first style of the chain that
        holds ``fo:background-color`` holds ``transparent`` or another value, a name is
        missing or repeated (a cycle), or the chain holds more than 16 styles.
    """
    visited: set[str] = set()
    current: str | None = name
    while current is not None:
        if current in visited or len(visited) == _MAXIMUM_STYLE_CHAIN or current not in styles:
            return None
        visited.add(current)
        parent, background = styles[current]
        if background is not None:
            return background.lower() if _FILL_TEXT.fullmatch(background) else None
        current = parent
    return None


def _fill_runs(
    runs: Sequence[tuple[int, int, int, int, str]],
    styles: Mapping[str, tuple[str | None, str | None]],
    extent: tuple[int, int],
) -> _FillRuns:
    """Resolve the style runs of one sheet into fill runs inside its extent.

    Parameters
    ----------
    runs : Sequence[tuple[int, int, int, int, str]]
        ``(first row, row repeat, first column, column repeat, style name)`` of each styled
        cell element, in document order.
    styles : Mapping[str, tuple[str | None, str | None]]
        Collected table-cell styles.
    extent : tuple[int, int]
        Rows and columns of the sheet extent. Positions outside it get no fill.

    Returns
    -------
    _FillRuns
        Runs of the positions with a resolved fill.
    """
    rows, columns = extent
    resolved: dict[str, str | None] = {}
    blocks: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
    for first_row, row_repeat, first_column, column_repeat, style in runs:
        stop_row = min(first_row + row_repeat, rows)
        stop_column = min(first_column + column_repeat, columns)
        if first_row >= stop_row or first_column >= stop_column:
            continue
        if style not in resolved:
            resolved[style] = _style_fill(style, styles)
        color = resolved[style]
        if color is not None:
            blocks.setdefault((first_row, stop_row), []).append((first_column, stop_column, color))
    return _FillRuns(tuple((first, stop, tuple(cells)) for (first, stop), cells in blocks.items()))


def _read_bounded_bytes(path: Path, limits: InputLimits) -> bytes:
    """Read a whole workbook file once, bounded by ``maximum_file_bytes``.

    Parameters
    ----------
    path : pathlib.Path
        Workbook file.
    limits : InputLimits
        Source of the file-size limit.

    Returns
    -------
    bytes
        The file content.

    Raises
    ------
    OSError
        If the file cannot be read, such as ``FileNotFoundError``.
    ValueError
        If the file is larger than ``maximum_file_bytes``, also when it grows during the read.
    """
    if path.stat().st_size > limits.maximum_file_bytes:
        raise ValueError("workbook exceeds maximum_file_bytes")
    with path.open("rb") as stream:
        data = stream.read(limits.maximum_file_bytes + 1)
    if len(data) > limits.maximum_file_bytes:
        raise ValueError("workbook exceeds maximum_file_bytes")
    return data


def _preflight_opendocument_bytes(
    data: bytes, limits: InputLimits, *, fill_worksheets: Iterable[str] = ()
) -> _OpenDocumentScan:
    """Apply the OpenDocument archive and sheet checks to the bytes of one file.

    Parameters
    ----------
    data : bytes
        Complete file content.
    limits : InputLimits
        Archive, row, column, cell, and text limits.
    fill_worksheets : Iterable[str], default=()
        Titles of the sheets whose fills are resolved. A title without a sheet is ignored.

    Returns
    -------
    _OpenDocumentScan
        Sheet records, error positions, and the fills of the requested sheets.

    Raises
    ------
    ImportError
        If ``defusedxml`` is absent.
    ValueError
        If a check of :func:`preflight_opendocument_worksheets` fails.
    """
    try:
        import_module("defusedxml.sax")
    except ImportError as error:
        raise ImportError(_OPENDOCUMENT_IMPORT_ERROR) from error
    try:
        return _scan_opendocument_archive(data, limits, frozenset(fill_worksheets))
    except (BadZipFile, EOFError, zlib.error) as error:
        raise ValueError("the .ods workbook is not a readable ZIP archive") from error


def _scan_opendocument_archive(
    data: bytes, limits: InputLimits, requested: frozenset[str]
) -> _OpenDocumentScan:
    """Run the checks of :func:`_preflight_opendocument_bytes` on an archive.

    Parameters
    ----------
    data : bytes
        Complete file content.
    limits : InputLimits
        Archive, row, column, cell, and text limits.
    requested : frozenset[str]
        Titles of the sheets whose fills are resolved.

    Returns
    -------
    _OpenDocumentScan
        Sheet records, error positions, and fills.

    Raises
    ------
    zipfile.BadZipFile, EOFError, zlib.error
        If the archive or a member cannot be read.
    ValueError
        If a check fails.
    """
    with ZipFile(io.BytesIO(data)) as archive:
        validate_archive_members(archive.infolist(), limits)
        members = set(archive.namelist())
        if "mimetype" not in members or archive.read("mimetype") != _OPENDOCUMENT_MEDIA_TYPE:
            raise ValueError(
                "an .ods workbook must declare the media type "
                "application/vnd.oasis.opendocument.spreadsheet in its mimetype member"
            )
        for member in ("META-INF/manifest.xml", "content.xml"):
            if member not in members:
                raise ValueError(f"the .ods workbook has no {member} member")
        encryption = _EncryptionScan()
        _parse_part(archive, "META-INF/manifest.xml", encryption)
        if encryption.encrypted:
            raise ValueError("the .ods workbook is encrypted; save it without a password")
        scan = _ContentScan(limits, requested)
        _parse_part(archive, "content.xml", scan)
        if not scan.worksheets:
            raise ValueError("the .ods workbook has no sheet")
        styles = scan.styles
        if scan.style_runs and "styles.xml" in members:
            # A name found in content.xml wins, so the common styles only add new names.
            _parse_part(archive, "styles.xml", _StyleCollector(styles, include_common=True))
    extents = {item.title: (item.maximum_row, item.maximum_column) for item in scan.worksheets}
    return _OpenDocumentScan(
        tuple(scan.worksheets),
        tuple(scan.error_positions),
        {
            title: _fill_runs(runs, styles, extents[title])
            for title, runs in scan.style_runs.items()
        },
    )


def preflight_opendocument_worksheets(
    filename: str | Path, limits: InputLimits
) -> tuple[WorksheetXMLInfo, ...]:
    """Check an OpenDocument spreadsheet (``.ods``) before any parser builds its cells.

    The function reads the file once, applies the archive checks, scans ``content.xml`` as a
    stream, and returns one record per sheet in document order. No cell value is created.

    Parameters
    ----------
    filename : str | pathlib.Path
        Existing ``.ods`` file.
    limits : InputLimits
        File, archive, row, column, cell, and text limits.

    Returns
    -------
    tuple[WorksheetXMLInfo, ...]
        One record per sheet: its title, ``archive_member="content.xml"``, its extent, and
        the A1 coordinates of its uncached formula, formula, and error cells.

    Raises
    ------
    TypeError
        If ``limits`` is not an :class:`InputLimits`.
    ValueError
        If a check below fails. The messages are shared with DesignOptRs.
    ImportError
        If the optional ``defusedxml`` parser of ``designoptpy-core[io]`` is absent.
    OSError
        If the file cannot be read.

    Notes
    -----
    Behavior, in check order:

    1. One read. The file is read once into memory, bounded by ``maximum_file_bytes``. The
       loader checks and parses the same bytes, so a file that changes during the read
       cannot pass with one content and parse another.
    2. Archive. The shared ZIP member checks (:func:`validate_archive_members`) apply first.
       The member ``mimetype`` must hold exactly
       ``application/vnd.oasis.opendocument.spreadsheet``; a template or another type fails.
       The members ``META-INF/manifest.xml`` and ``content.xml`` must exist, and the manifest
       must hold no ``manifest:encryption-data`` element (a password-protected package).
       Every XML part is streamed with ``defusedxml`` and ``forbid_dtd=True``.
    3. Sheets. Each ``table:table`` element of ``content.xml`` is one sheet, named by
       ``table:name``. A sheet without a name, two sheets with one name, a table inside a
       table, and a file without a sheet are errors.
    4. Positions. Every ``table:table-row`` element of a sheet, also inside row groups and
       header rows, advances the row position by ``table:number-rows-repeated`` (default 1).
       Every ``table:table-cell`` and ``table:covered-table-cell`` element of a row advances
       the column position by ``table:number-columns-repeated`` (default 1). A count must be
       a decimal integer of at least 1.
    5. Occupied cells. A cell is occupied when it has ``office:value-type``,
       ``office:value``, ``office:string-value``, ``office:date-value``,
       ``office:time-value``, ``office:boolean-value``, or ``table:formula``. Other cells,
       also styled ones, are blank.
    6. Extent. The extent of a sheet is ``1 +`` the last row and ``1 +`` the last column of
       an occupied position, repeats included, counted from cell A1; both are 0 without an
       occupied cell. An occupied position at zero-based row 1,048,576 or column 16,384 or
       later raises, whatever the limits are, because the parser would drop it silently.
    7. Limits. Per sheet, the extent must meet ``maximum_rows``, ``maximum_columns``, and
       ``maximum_cells`` (rows times columns). The sum of the sheet rectangles must meet
       ``maximum_cells`` too, because the parser builds every sheet when it opens the file.
       This sum rule is stricter than the XLSX rule, whose reader loads one sheet at a time.
    8. Text. The text of an occupied cell is ``office:string-value`` when present. For
       ``office:value-type="string"`` without it, the text is the character data outside
       ``office:annotation`` elements, plus ``text:c`` (default 1) spaces for each
       ``text:s``, plus one line feed for each ``text:p`` after the first. Each cell text
       must meet ``maximum_string_length``. The total over all sheets, counted once per
       repeated position, must meet ``maximum_archive_expanded_bytes`` characters; the total
       also counts each ``table:formula`` text once per position, because the parser keeps a
       copy of it for every position.
    9. Formula and error cells. A cell with ``table:formula`` is a formula cell; without
       ``office:value-type`` it has no saved result (uncached). A cell with
       ``calcext:value-type="error"`` is an error cell. Each repeated position counts.

    Theory: the repeat attributes compress a grid, so only a scan of the XML can bound what
    the parser builds. The set of occupied cells holds every cell that the parser stores, so
    the bounds hold for its result. The scan compares qualified names, such as
    ``table:table-row``, as the parser does, so a namespace prefix bound to another URI
    cannot hide a sheet from the scan. Limit: formulas are not recalculated, and column
    default styles, row styles, and conditional formats are not resolved.
    """
    if not isinstance(limits, InputLimits):
        raise TypeError("limits must be InputLimits")
    data = _read_bounded_bytes(Path(filename), limits)
    return _preflight_opendocument_bytes(data, limits).worksheets


def _opendocument_value(raw: object, *, error: bool) -> tuple[OpenDocumentValue, _CellType]:
    """Convert one parser value into a cell value and an OpenPyXL type code (rule 12).

    Parameters
    ----------
    raw : object
        Value of the python-calamine grid: ``str`` (``""`` for blank), ``float``, ``int``,
        ``bool``, or a date or time object.
    error : bool
        True when the preflight marked the position as an error cell.

    Returns
    -------
    tuple[OpenDocumentValue, _CellType]
        ``(value, data_type)``. Blank and empty text give ``(None, "n")``; an error cell
        keeps its text, also ``""``, with ``"e"``.
    """
    if error:
        return (raw if isinstance(raw, str) else str(raw)), "e"
    if isinstance(raw, str):
        return (None, "n") if raw == "" else (raw, "s")
    if isinstance(raw, bool):
        return raw, "b"
    if isinstance(raw, (int, float)):
        return float(raw), "n"
    if isinstance(raw, (date, time, timedelta)):
        return raw, "d"
    raise ValueError(f"the .ods parser returned an unsupported {type(raw).__name__} value")


class OpenDocumentWorksheet:
    """Read the rows of one parsed OpenDocument sheet like a read-only OpenPyXL worksheet.

    Attributes
    ----------
    title : str
        Sheet name.

    Notes
    -----
    The worksheet converts the parser rows of its sheet at the first ``iter_rows`` call, so a
    sheet that no reader reads creates no Python objects. ``max_row`` and ``max_column`` give
    the parser grid from cell A1 to its last valued cell, which can be smaller than the
    preflight extent of :attr:`OpenDocumentWorkbook.worksheet_info`.
    """

    def __init__(
        self,
        workbook: OpenDocumentWorkbook,
        title: str,
        error_positions: frozenset[tuple[int, int]],
        fills: _FillRuns,
    ) -> None:
        """Bind one sheet of a loaded workbook.

        Parameters
        ----------
        workbook : OpenDocumentWorkbook
            Owning workbook, which holds the parser.
        title : str
            Sheet name.
        error_positions : frozenset[tuple[int, int]]
            Zero-based positions of the error cells.
        fills : _FillRuns
            Resolved fills, empty when the sheet was not requested.

        Returns
        -------
        None
            No return value.
        """
        self.title = title
        self._workbook = workbook
        self._errors = error_positions
        self._fills = fills
        self._sheet: CalamineSheet | None = None
        self._rows: list[list[object]] | None = None

    def _parser_sheet(self) -> CalamineSheet:
        """Return the parser sheet, loaded once.

        No call-time inputs.

        Returns
        -------
        python_calamine.CalamineSheet
            Sheet of the parser workbook.

        Raises
        ------
        ValueError
            If the workbook is closed.
        """
        self._workbook._require_open()
        if self._sheet is None:
            self._sheet = self._workbook._parser.get_sheet_by_name(self.title)
        return self._sheet

    @property
    def max_row(self) -> int:
        """Return the number of rows of the parser grid from cell A1.

        No call-time inputs.

        Returns
        -------
        int
            Nonnegative row count; 0 for a sheet without valued cells.
        """
        end = self._parser_sheet().end
        return 0 if end is None else end[0] + 1

    @property
    def max_column(self) -> int:
        """Return the number of columns of the parser grid from cell A1.

        No call-time inputs.

        Returns
        -------
        int
            Nonnegative column count; 0 for a sheet without valued cells.
        """
        end = self._parser_sheet().end
        return 0 if end is None else end[1] + 1

    def iter_rows(
        self, *, values_only: bool, max_col: int | None = None
    ) -> Iterator[tuple[OpenDocumentValue | OpenDocumentCell, ...]]:
        """Return an iterator over the rows of the parser grid from cell A1.

        Parameters
        ----------
        values_only : bool
            True yields the plain values (an error cell gives its text, as OpenPyXL does).
            False yields :class:`OpenDocumentCell` objects with type codes and fills.
        max_col : int | None, default=None
            With a count, each row holds exactly this many entries, padded with blank cells.
            ``None`` keeps the width of the parser grid.

        Returns
        -------
        Iterator[tuple[OpenDocumentValue | OpenDocumentCell, ...]]
            One tuple per grid row, in row order.

        Raises
        ------
        ValueError
            If the workbook is closed or ``max_col`` is negative.
        """
        if max_col is not None and max_col < 0:
            raise ValueError("max_col must be nonnegative or None")
        sheet = self._parser_sheet()
        if self._rows is None:
            self._rows = cast(list[list[object]], sheet.to_python(skip_empty_area=False))
        return self._iter_rows(self._rows, values_only=values_only, max_col=max_col)

    def _iter_rows(
        self, rows: list[list[object]], *, values_only: bool, max_col: int | None
    ) -> Iterator[tuple[OpenDocumentValue | OpenDocumentCell, ...]]:
        """Yield converted rows of the cached parser grid.

        Parameters
        ----------
        rows : list[list[object]]
            Parser grid rows.
        values_only : bool
            True yields values; False yields cells.
        max_col : int | None
            Exact row width, or ``None`` for the grid width.

        Yields
        ------
        tuple[OpenDocumentValue | OpenDocumentCell, ...]
            One converted row.
        """
        for row_index, raw_row in enumerate(rows):
            width = len(raw_row) if max_col is None else max_col
            entries: list[OpenDocumentValue | OpenDocumentCell] = []
            for column_index in range(width):
                raw = raw_row[column_index] if column_index < len(raw_row) else ""
                value, kind = _opendocument_value(
                    raw, error=(row_index, column_index) in self._errors
                )
                if values_only:
                    entries.append(value)
                else:
                    entries.append(
                        OpenDocumentCell(
                            value,
                            kind,
                            _xml_cell_coordinate(row_index + 1, column_index + 1),
                            self._fills.at(row_index, column_index),
                        )
                    )
            yield tuple(entries)


class OpenDocumentWorkbook:
    """Hold one parsed OpenDocument spreadsheet with an OpenPyXL-like interface.

    Attributes
    ----------
    worksheets : tuple[OpenDocumentWorksheet, ...]
        Sheets in document order.
    sheetnames : list[str]
        Sheet names in document order.
    worksheet_info : tuple[WorksheetXMLInfo, ...]
        Preflight records of the sheets, in document order.

    Notes
    -----
    The types satisfy the worksheet and workbook protocols of this module, so the bounded row
    iterator and the row code of the readers work unchanged. This adapter buys one
    conversion of the parser values and one place for the error and fill rules, instead of a
    copy in each reader. Call :meth:`close` to release the parser workbook; a read after it
    raises ``ValueError``.
    """

    def __init__(self, parser: CalamineWorkbook, scan: _OpenDocumentScan) -> None:
        """Bind a parser workbook to its preflight scan.

        Parameters
        ----------
        parser : python_calamine.CalamineWorkbook
            Open parser workbook of the checked bytes.
        scan : _OpenDocumentScan
            Preflight result of the same bytes.

        Returns
        -------
        None
            No return value.
        """
        self._parser = parser
        self._closed = False
        self.worksheet_info = scan.worksheets
        self.sheetnames = [item.title for item in scan.worksheets]
        self.worksheets = tuple(
            OpenDocumentWorksheet(self, item.title, errors, scan.fills.get(item.title, _FillRuns()))
            for item, errors in zip(scan.worksheets, scan.error_positions, strict=True)
        )

    def _require_open(self) -> None:
        """Raise ``ValueError`` after :meth:`close`.

        No call-time inputs.

        Returns
        -------
        None
            No return value.
        """
        if self._closed:
            raise ValueError("the .ods workbook is closed")

    def __getitem__(self, title: str) -> OpenDocumentWorksheet:
        """Return the sheet with one name.

        Parameters
        ----------
        title : str
            Exact sheet name.

        Returns
        -------
        OpenDocumentWorksheet
            The named sheet.

        Raises
        ------
        KeyError
            If no sheet has this name.
        """
        for worksheet in self.worksheets:
            if worksheet.title == title:
                return worksheet
        raise KeyError(f"Worksheet {title} does not exist.")

    def close(self) -> None:
        """Release the parser workbook. A second call does nothing.

        No call-time inputs.

        Returns
        -------
        None
            No return value.
        """
        if not self._closed:
            self._closed = True
            self._parser.close()


def load_opendocument_workbook(
    filename: str | Path, limits: InputLimits, *, fill_worksheets: Iterable[str] = ()
) -> OpenDocumentWorkbook:
    """Check and parse an OpenDocument spreadsheet (``.ods``) from one read of its bytes.

    The function imports python-calamine and ``defusedxml``, reads the bounded file bytes once,
    applies :func:`preflight_opendocument_worksheets` to them, parses the same bytes with
    python-calamine, and resolves the cell fills of the requested sheets.

    Parameters
    ----------
    filename : str | pathlib.Path
        Existing ``.ods`` file.
    limits : InputLimits
        File, archive, row, column, cell, and text limits.
    fill_worksheets : Iterable[str], default=()
        Titles of the sheets whose cells get :attr:`OpenDocumentCell.fill_color`. A title
        without a sheet is ignored, so the caller keeps its own missing-sheet message.

    Returns
    -------
    OpenDocumentWorkbook
        Parsed workbook. The caller closes it.

    Raises
    ------
    ImportError
        If python-calamine or ``defusedxml`` is absent:
        ``OpenDocument workbooks (.ods) require the optional dependency: pip install
        'designoptpy-core[io]'``.
    TypeError
        If ``limits`` is not an :class:`InputLimits`.
    ValueError
        If the preflight fails, or the parser rejects the file:
        ``the .ods workbook cannot be parsed: <detail>``. The parser rejects, for example,
        white space between the cells of a row.
    OSError
        If the file cannot be read.

    Notes
    -----
    Values follow the parser grid from cell A1 (see :class:`OpenDocumentCell`): a float,
    percentage, or currency cell gives a ``float``; a Boolean a ``bool``; a date or time a
    ``date``, ``datetime``, ``time``, or ``timedelta``; nonempty text a ``str``; a blank
    cell, an empty text, or a formula without a saved result ``None``; and an error cell its
    text with the type ``"e"``.

    Fills: the cell-style names of ``office:automatic-styles`` in ``content.xml`` come first,
    then the common and automatic styles of the optional ``styles.xml``; a name found in
    ``content.xml`` wins. A cell with ``table:style-name`` follows the
    ``style:parent-style-name`` chain until a style holds ``fo:background-color`` on its
    ``style:table-cell-properties``. ``#`` with six hexadecimal digits is the fill;
    ``transparent`` or another value is no fill. A missing name, a cycle, or more than 16
    styles give no fill. Column default styles, row styles, conditional formats, and default
    styles are not resolved, as the XLSX fill reader does not resolve their counterparts. A
    position gets a fill only inside the sheet extent.

    Theory: python-calamine 0.9.1 bundles calamine 0.37.0, the parser of DesignOptRs, so both
    implementations parse a file with the same code. That parser builds every sheet when it
    opens the file, so the preflight bounds every sheet, also those that no reader reads.
    """
    try:
        python_calamine = import_module("python_calamine")
        import_module("defusedxml.sax")
    except ImportError as error:
        raise ImportError(_OPENDOCUMENT_IMPORT_ERROR) from error
    if not isinstance(limits, InputLimits):
        raise TypeError("limits must be InputLimits")
    data = _read_bounded_bytes(Path(filename), limits)
    scan = _preflight_opendocument_bytes(data, limits, fill_worksheets=fill_worksheets)
    try:
        parser = cast(
            "CalamineWorkbook", python_calamine.CalamineWorkbook.from_filelike(io.BytesIO(data))
        )
    except python_calamine.CalamineError as error:
        raise ValueError(f"the .ods workbook cannot be parsed: {error}") from error
    if list(parser.sheet_names) != [item.title for item in scan.worksheets]:
        parser.close()
        raise ValueError("the .ods workbook cannot be parsed: its sheets differ from the preflight")
    return OpenDocumentWorkbook(parser, scan)
