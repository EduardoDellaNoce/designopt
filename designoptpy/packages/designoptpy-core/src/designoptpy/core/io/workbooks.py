# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Read bounded Excel and OpenDocument workbooks into design and measure matrices.

A workbook file is untrusted input, and a small file can describe a very large grid. The
readers therefore check a file before a parser builds its cells, and they check the rows
again while they read them. Each check compares a count with one field of
:class:`~designoptpy.core.InputLimits`.

Formats and parsers:

- An Office Open XML workbook (``.xlsx``) is a ZIP archive of XML (Extensible Markup
  Language) parts, one part per worksheet. OpenPyXL, the Python library for Excel files,
  reads it.
- An OpenDocument spreadsheet (``.ods``) is a ZIP archive with one ``content.xml`` part for
  all sheets. python-calamine reads it, and :class:`OpenDocumentWorkbook` gives it the
  OpenPyXL interface that the readers use.
- OpenPyXL, python-calamine, and the safe XML parser defusedxml are optional dependencies,
  installed with the ``designoptpy-core[io]`` extra. A reader imports them only when it needs
  them.

Archive checks read only the declared ZIP metadata, before any member is decompressed. They
bound the member count, the total expanded size, and the compression ratio of each member:
its expanded size divided by its compressed size. A very high ratio marks a ZIP bomb, a small
archive that expands to an enormous size.

Extent: the extent of a sheet is the rectangle from cell A1 to the last row and the last
column that hold a cell, header row included. The row, column, and cell limits apply to the
extent, so the empty cells inside the rectangle count too. Worksheet dimension metadata can
be absent or understated, so the ``.xlsx`` preflight takes the larger of the declared
dimension and the actual cell coordinates. It decodes each coordinate with bounds checks, so
a crafted coordinate cannot create a huge integer.

OpenDocument repetition: one row element can stand for many rows
(``table:number-rows-repeated``), and one cell element for many cells
(``table:number-columns-repeated``). Each row and column that an element stands for is a
position. A cell is occupied when it has one of the value or formula attributes that make
the parser store it; other cells, also styled ones, are blank. The extent of an ``.ods``
sheet ends at its last occupied position. Only a scan of the XML can bound what the parser
builds, so the OpenDocument preflight counts every position before the parser runs. The
parser builds every sheet when it opens the file, so the preflight bounds every sheet, also
the sheets that no reader reads. The parser drops positions beyond its grid with only a log
warning; the preflight raises for them instead, so no reader returns a truncated sheet
without an error. The scan compares qualified names, such as ``table:table-row``, as the
parser does, so a namespace prefix bound to another URI cannot hide a sheet from it.

Formula cells: the readers never recalculate formulas. They read the formula cache, the
result that the spreadsheet program saved with the formula. A formula without a saved result
is uncached. An error cell holds an error result, such as ``#DIV/0!``. The preflights record
the formula, uncached-formula, and error cells of each sheet in :class:`WorksheetXMLInfo`.

Complete rows: a model fit uses only the rows that are finite in every column, because one
nonfinite value (NaN or an infinity) leaves the design or its response undefined. This rule
is complete-case filtering. :class:`WorkbookModelData` reports, before any fit, which rows a
fit will use, and it locates the empty or unparseable cells that made the other rows invalid.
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
    """Worksheet methods that the readers use, as a structural protocol.

    A supplied worksheet needs only these methods; it does not have to inherit from an OpenPyXL
    class.
    """

    def iter_rows(self, *, values_only: bool) -> Iterable[Sequence[object]]:
        """Yield the rows in order; ``values_only=True`` gives cell values, not cell objects."""


class _Workbook(Protocol):
    """Workbook members that the readers use, as a structural protocol.

    Attributes
    ----------
    worksheets : sequence of _Worksheet
        Worksheets in workbook order.
    """

    worksheets: Sequence[_Worksheet]

    def close(self) -> None:
        """Release the workbook and its file.

        The readers call this method after success and after failure, so a supplied workbook must
        support it in both cases.
        """


@dataclass(frozen=True, slots=True, eq=False)
class WorkbookModelData(ImmutableArrayRecord):
    """Store paired design and measure matrices read from a workbook, with their column names.

    Row ``i`` of both matrices belongs to one sample: a design and its measures. NaN marks a
    blank or unparseable cell. The row diagnostics (:attr:`complete_rows` and the ``invalid_*``
    properties) report data-row indices: zero-based, ascending, ``int64``, with index 0 for the
    first row after the header row, when there is one. They are computed from the stored matrices
    at each call, as new arrays, so they always agree with the matrices. The module docstring
    explains complete-case filtering.

    Attributes
    ----------
    design_samples : numpy.ndarray
        Read-only ``float64`` copy, shape ``(n_samples, n_design)``.
    measure_samples : numpy.ndarray
        Read-only ``float64`` copy, shape ``(n_samples, n_measure)``.
    design_variable_names, measure_names : tuple of str
        One name per column of the matching matrix. The names are not type-checked.

    Raises
    ------
    ValueError
        If a matrix is not two-dimensional or holds complex values, the row counts differ, or
        a name count differs from its column count. Infinities are accepted.
    """

    design_samples: FloatArray
    measure_samples: FloatArray
    design_variable_names: tuple[str, ...]
    measure_names: tuple[str, ...]

    @property
    def invalid_design_rows(self) -> IntArray:
        """Data rows with at least one nonfinite design value."""
        finite = np.isfinite(self.design_samples).all(axis=1)
        return np.flatnonzero(~finite).astype(np.int64)

    @property
    def invalid_measure_rows(self) -> IntArray:
        """Data rows with at least one nonfinite measure value."""
        finite = np.isfinite(self.measure_samples).all(axis=1)
        return np.flatnonzero(~finite).astype(np.int64)

    @property
    def complete_rows(self) -> IntArray:
        """Data rows that are finite in every design and every measure column.

        These are the rows that complete-case filtering keeps. With zero measure columns, they are
        the rows with a finite design.
        """
        finite = np.isfinite(self.design_samples).all(axis=1) & np.isfinite(
            self.measure_samples
        ).all(axis=1)
        return np.flatnonzero(finite).astype(np.int64)

    @property
    def invalid_design_rows_by_column(self) -> tuple[IntArray, ...]:
        """Nonfinite data rows of each design column, in the order of :attr:`design_variable_names`.

        Zero design columns give an empty tuple.
        """
        nonfinite = ~np.isfinite(self.design_samples)
        return tuple(
            np.flatnonzero(nonfinite[:, column]).astype(np.int64)
            for column in range(nonfinite.shape[1])
        )

    @property
    def invalid_measure_rows_by_column(self) -> tuple[IntArray, ...]:
        """Nonfinite data rows of each measure column, in the order of :attr:`measure_names`.

        Zero measure columns give an empty tuple.
        """
        nonfinite = ~np.isfinite(self.measure_samples)
        return tuple(
            np.flatnonzero(nonfinite[:, column]).astype(np.int64)
            for column in range(nonfinite.shape[1])
        )

    def __post_init__(self) -> None:
        """Store read-only real copies of the matrices; the class docstring states the checks."""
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

    With two sheets, the first sheet holds the designs and the second the measures, row by row.
    With one sheet, ``quantity_columns`` selects the measure columns, and the other columns are
    the design variables. The file passes the preflight of its format before the cells are read
    (see the module docstring), and the rows are read with :func:`iter_bounded_worksheet_rows`.
    The reader closes the workbook after success and after failure.

    Parameters
    ----------
    filename : path_like
        Path of an ``.xlsx`` workbook or an ``.ods`` spreadsheet. The suffix ``.ods``, in any
        letter case, selects the OpenDocument reader; every other path is read as ``.xlsx``.
    quantity_columns : int or sequence of int, default=()
        One-sheet mode: unique, zero-based indices of the measure columns. A two-sheet
        workbook requires an empty selection, because its second sheet holds the measures.
    has_header : bool
        Read the first row of each sheet as column names. A missing or empty name becomes
        ``Column1``, ``Column2``, and so on, by column position.
    limits : InputLimits or None, default=None
        File, archive, worksheet, and cell-text limits. None uses ``InputLimits()``.
    workbook_loader : callable or None, default=None
        Function called as ``workbook_loader(filename=path, read_only=True, data_only=True)``
        for both formats. It returns an object with ``worksheets`` and ``close()``. None uses
        OpenPyXL for ``.xlsx`` and :func:`load_opendocument_workbook` for ``.ods``. The default
        loaders need an existing file. With a supplied loader, an existing file still passes the
        preflight of its format; a missing file is not checked.

    Returns
    -------
    WorkbookModelData
        Design and measure matrices with their column names. Each cell is converted on its own:

        - a real number keeps its value, and a Python Boolean becomes 1.0 or 0.0;
        - text is parsed by Python ``float`` after white space is removed, so ``inf`` and
          ``nan`` are accepted;
        - an empty cell, unparseable text, a complex number, or another type, such as a date or
          a NumPy Boolean, becomes NaN.

        Trailing rows that are completely blank are removed, and short rows are padded with NaN.

    Raises
    ------
    ImportError
        If OpenPyXL or defusedxml is missing or incomplete for an ``.xlsx`` path, or
        python-calamine or defusedxml is missing for an ``.ods`` path. The ``.ods`` message is
        ``OpenDocument workbooks (.ods) require the optional dependency: pip install
        'designoptpy-core[io]'``.
    TypeError
        If ``has_header``, ``quantity_columns``, ``limits``, or ``workbook_loader`` has an
        unsupported type, or a cell holds a NumPy number that ``float`` rejects, such as a
        ``numpy.timedelta64`` with a unit.
    ValueError
        If the file fails its preflight or a limit, cannot be parsed, has another sheet count
        than one or two, or ``quantity_columns`` is invalid, outside the column range, or not
        empty for a two-sheet workbook.
    OverflowError
        If an integer cell lies outside the float64 range.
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
            if selected_columns:
                raise ValueError(
                    "quantity_columns must be empty for a two-sheet workbook; "
                    "its second sheet holds the measures"
                )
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
    """Check the ZIP metadata of an ``.xlsx`` workbook with :func:`validate_archive_members`.

    Parameters
    ----------
    path : pathlib.Path
        Workbook file.
    limits : InputLimits
        Source of the member-count, expanded-size, and compression-ratio limits.

    Raises
    ------
    ValueError
        If the file is not a readable ZIP archive (also a missing file), or a member violates
        a limit.
    """

    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
    except (BadZipFile, OSError) as error:
        raise ValueError(f"workbook is not a readable XLSX ZIP archive: {path}") from error
    validate_archive_members(members, limits)


class _ArchiveLimits(Protocol):
    """Read-only archive limits that :func:`validate_archive_members` needs, as a protocol."""

    @property
    def maximum_archive_members(self) -> int:
        """Largest number of archive members."""
        ...

    @property
    def maximum_archive_expanded_bytes(self) -> int:
        """Largest total of the declared expanded member sizes, in bytes."""
        ...

    @property
    def maximum_archive_compression_ratio(self) -> float:
        """Largest expanded-to-compressed size ratio of one member."""
        ...


def validate_archive_members(members: Sequence[ZipInfo], limits: _ArchiveLimits) -> None:
    """Reject duplicate, encrypted, oversized, or overcompressed ZIP archive members.

    The checks read only the declared metadata, before any member is decompressed. An empty
    member has no compression ratio and passes. A nonempty member with a compressed size of zero
    has an unbounded ratio and is rejected. This function does not check sheet coordinates or
    XML; :func:`preflight_workbook_worksheets` does.

    Parameters
    ----------
    members : sequence of zipfile.ZipInfo
        Metadata of the archive members.
    limits : InputLimits or another object with the three archive limits
        ``maximum_archive_members``, ``maximum_archive_expanded_bytes``, and
        ``maximum_archive_compression_ratio``.

    Raises
    ------
    ValueError
        If there are too many members, two members share a name, the total expanded size is
        too large, or a member is encrypted or overcompressed.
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
    """Store the checked extent of one sheet and the coordinates of its formula and error cells.

    The module docstring defines the extent, the formula cache, and error cells. Every coordinate
    is an uppercase A1 coordinate, such as ``B12``.

    Attributes
    ----------
    title : str
        Sheet name, as the workbook shows it.
    archive_member : str
        XML member of the archive: the worksheet part of an ``.xlsx`` workbook, or
        ``content.xml`` for every sheet of an ``.ods`` spreadsheet.
    maximum_row, maximum_column : int
        Extent of the sheet, header row included. An ``.ods`` sheet without an occupied cell
        has the extent 0 by 0.
    uncached_formula_coordinates : frozenset[str]
        Formula cells without a saved result. The caller decides which formulas need one.
    formula_coordinates : frozenset[str], default=frozenset()
        Every formula cell, also those with a saved result. A reader that needs real numbers can
        check the type of these results.
    error_coordinates : frozenset[str], default=frozenset()
        Error cells: an ``.xlsx`` cell with the type attribute ``t="e"``, or an ``.ods`` cell
        with ``calcext:value-type="error"``.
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
    """Return the XML element name without its namespace, such as ``row`` for ``{namespace}row``.

    A worksheet repeats a few tags for every cell, so ``cache`` replaces the string split of a
    repeated tag by one dictionary lookup. The cache stops growing at ``_MAXIMUM_CACHED_TAGS``.
    """
    name = cache.get(tag)
    if name is None:
        name = tag.rsplit("}", 1)[-1]
        if len(cache) < _MAXIMUM_CACHED_TAGS:
            cache[tag] = name
    return name


def _xml_coordinate(value: str, limits: InputLimits, row_digits: int) -> tuple[int, int]:
    """Decode an ``.xlsx`` cell coordinate, such as ``B12``, into one-based ``(row, column)``.

    The column letters are a base-26 number. Each bound is checked during decoding, so a crafted
    coordinate cannot create a huge integer. ``row_digits`` is the digit count of
    ``limits.maximum_rows``, computed once per worksheet by the caller.

    Raises
    ------
    ValueError
        If the syntax is invalid, or the row or column exceeds its limit.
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
    """Encode a one-based position as an A1 coordinate: bijective base-26 letters, then the row."""
    letters: list[str] = []
    while column:
        column, remainder = divmod(column - 1, 26)
        letters.append(chr(ord("A") + remainder))
    return "".join(reversed(letters)) + str(row)


def _check_sheet_extent(rows: int, columns: int, limits: InputLimits) -> None:
    """Reject an extent above the row, column, or cell limit; the header row counts.

    Raises
    ------
    ValueError
        If ``rows``, ``columns``, or ``rows * columns`` exceeds its limit.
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
    """Check an ``.xlsx`` workbook before OpenPyXL builds any cell object.

    The function checks the file size and the archive (:func:`validate_workbook_archive`), then
    streams the shared-string table and each worksheet part. It bounds the extent from the
    declared dimension and the actual cell coordinates (see the module docstring), counts the
    cells, and bounds the text of each cell. A cell text joins the shared-string or inline
    rich-text runs that form its value; phonetic annotations are not part of the value and do
    not count. :func:`iter_bounded_worksheet_rows` checks the loaded values again.

    Parameters
    ----------
    filename : path_like
        Existing ``.xlsx`` or ``.xlsm`` (macro-enabled) workbook.
    limits : InputLimits
        File, archive, row, column, cell, and text limits.
    skip_worksheets : iterable of str, default=()
        Titles of the worksheets that the caller will not read. Their XML is not checked, and
        they get no record. The archive and the shared-string table are still checked, because
        all worksheets share them.

    Returns
    -------
    tuple of WorksheetXMLInfo
        One record per checked worksheet, in workbook order. Chart sheets get no record.

    Raises
    ------
    TypeError
        If ``limits`` is not an :class:`~designoptpy.core.InputLimits`.
    ValueError
        If the archive or the XML metadata is invalid, a limit is exceeded, or a numeric
        formula cell has a nonempty saved result that is not a finite number.
    ImportError
        If defusedxml, from ``designoptpy-core[io]``, is missing.
    OSError
        If the file cannot be read.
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
    """Yield the rows of a worksheet and reject a row as soon as it exceeds a limit.

    The function first checks the extent of ``info``, or the ``max_row`` and ``max_column`` of
    the worksheet without ``info``. It then counts the rows, the width, and the cells that the
    worksheet produces, and the length of each text cell, before it yields each row. This is a
    generator, so every check runs during the iteration, starting at the first row request.

    Parameters
    ----------
    worksheet : _Worksheet
        OpenPyXL worksheet or another object with ``iter_rows``.
    limits : InputLimits
        Row, column, cell, and text limits. Rows and cells include the header row.
    values_only : bool, default=True
        True yields cell values; False yields the cell objects of the worksheet.
    info : WorksheetXMLInfo or None, default=None
        Checked extent from a preflight. With it, the function resets the dimension metadata
        of a read-only OpenPyXL worksheet, which can be understated and would truncate rows,
        and requests exactly ``info.maximum_column`` columns.

    Yields
    ------
    tuple of object
        One row.

    Raises
    ------
    ValueError
        If the checked extent, the produced rows, or a cell text exceeds a limit.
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
    """Return the measure-column indices as a tuple of built-in integers, in the given order.

    Raises
    ------
    TypeError
        If ``value`` is text, or neither an integer nor a sequence.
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
    """Read the bounded rows of one sheet into a ``float64`` matrix and its column names.

    The cells are converted by the rules of :func:`read_workbook_model_data`, each on its own, so
    an unparseable cell does not discard the values of other columns. A sheet that is empty or
    completely blank gives a ``(0, 0)`` matrix and no names. A row of only Python ``int``,
    ``float``, and ``None`` cells converts in one array call with the same values.

    Raises
    ------
    ValueError
        If the sheet exceeds a limit.
    OverflowError
        If an integer cell lies outside the float64 range.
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
    """Convert one cell value to ``float`` by the cell rules of :func:`read_workbook_model_data`.

    Every complex form gives NaN before conversion, because ``float`` of a NumPy complex number
    keeps the real part and drops the imaginary part with only a warning.

    Raises
    ------
    ValueError
        If a text cell is longer than ``maximum_text_length``.
    TypeError
        If ``float`` rejects a NumPy number, such as a ``numpy.timedelta64`` with a unit.
    OverflowError
        If an integer lies outside the float64 range.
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
    """Store one cell of an OpenDocument sheet with an OpenPyXL cell type code.

    The type codes are the OpenPyXL codes, so code written for OpenPyXL cells reads these cells
    unchanged. OpenDocument has no error value type: a program that saves an error result writes
    it as text with ``calcext:value-type="error"``, and the preflight records such cells.

    Attributes
    ----------
    value : str | float | bool | datetime.date | datetime.time | datetime.timedelta | None
        Cell value. A number, percentage, or currency cell gives a ``float``, also for a whole
        number (``100`` gives ``100.0``). A date or time cell gives a ``date``, ``datetime``,
        ``time``, or ``timedelta``. ``None`` is a blank cell, an empty text cell, or a formula
        without a saved result. An error cell holds its text, such as ``"#DIV/0!"``.
    data_type : {"n", "s", "b", "d", "e"}
        ``"n"`` for a number or a blank cell, ``"s"`` for text, ``"b"`` for a Boolean, ``"d"``
        for a date, time, or duration, and ``"e"`` for an error cell.
    coordinate : str
        A1 coordinate of the cell, such as ``B12``.
    fill_color : str | None, default=None
        Background color as lowercase ``#rrggbb``, or None without a resolved fill. Only a
        sheet listed in ``fill_worksheets`` of :func:`load_opendocument_workbook` has fills.
    """

    value: OpenDocumentValue
    data_type: _CellType
    coordinate: str
    fill_color: str | None = None


@dataclass(frozen=True, slots=True)
class _FillRuns:
    """Store the resolved fills of one sheet as runs, not as one entry per position.

    A repeated row or cell stands for many positions, so runs keep the memory proportional to
    the XML elements.

    Attributes
    ----------
    rows : tuple[tuple[int, int, tuple[tuple[int, int, str], ...]], ...]
        One entry per row element with a filled cell: the zero-based first row, the row after
        the last, and the column runs ``(first column, column after the last, "#rrggbb")``.
        Entries and runs are increasing and do not overlap.
    """

    rows: tuple[tuple[int, int, tuple[tuple[int, int, str], ...]], ...] = ()

    def at(self, row: int, column: int) -> str | None:
        """Return the ``#rrggbb`` fill of one zero-based position, or None when no run covers it."""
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
        One record per sheet, in document order.
    error_positions : tuple[frozenset[tuple[int, int]], ...]
        Zero-based ``(row, column)`` positions of the error cells of each sheet.
    fills : Mapping[str, _FillRuns]
        Resolved fills of each requested sheet that exists, by title.
    """

    worksheets: tuple[WorksheetXMLInfo, ...]
    error_positions: tuple[frozenset[tuple[int, int]], ...]
    fills: Mapping[str, _FillRuns]


def _decimal_count(attributes: AttributesImpl, name: str) -> int:
    """Return a repeat or space count attribute, or 1 when it is absent (checks 4 and 7).

    Raises
    ------
    ValueError
        If the text is not ASCII decimal digits with a value of at least 1. Python refuses to
        convert more than 4,300 digits, so such a count is invalid too.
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
    """Collect the table-cell styles of an OpenDocument part with a streaming SAX handler.

    A style is a ``style:style`` element with ``style:family="table-cell"`` inside
    ``office:automatic-styles`` or, with ``include_common``, also ``office:styles``. Each style
    records its optional ``style:parent-style-name`` and the optional ``fo:background-color`` of
    its ``style:table-cell-properties`` child. The first definition of a name wins, so the
    collector only adds new names to the shared ``styles`` mapping.
    """

    def __init__(
        self, styles: dict[str, tuple[str | None, str | None]], *, include_common: bool
    ) -> None:
        """Start a collector that adds to ``styles``: name to (parent name, background text)."""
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
        """Open a style section, a cell style, or its cell properties."""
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
        """Store a completed cell style or close a style section."""
        if name in self._sections:
            self._section_depth -= 1
        elif name == "style:style" and self._style is not None:
            self.styles.setdefault(self._style, (self._parent, self._background))
            self._style = None


class _ContentScan(ContentHandler):
    """Scan ``content.xml`` once, as a SAX handler, and bound every sheet before the parser runs.

    The handler applies checks 3 to 8 of :func:`preflight_opendocument_worksheets` and raises
    ``ValueError`` at the first violation, before it reads further. With ``fill_worksheets``, it
    also collects the cell styles and the styled cell runs of those sheets.
    """

    def __init__(self, limits: InputLimits, fill_worksheets: frozenset[str]) -> None:
        """Start a scan with its limits and the titles of the sheets whose fills are needed."""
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
        """Begin one sheet after the name checks (check 3).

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
        """Extend the extent by one occupied cell element (checks 5 and 6).

        Raises
        ------
        ValueError
            If a position lies beyond the parser grid, or the extent exceeds a limit.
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
        """Add characters to the current cell text (check 7).

        Raises
        ------
        ValueError
            If the cell text exceeds ``maximum_string_length``.
        """
        self._cell_text += length
        if self._cell_text > self.limits.maximum_string_length:
            raise ValueError("workbook cell exceeds maximum_string_length")

    def _add_total(self, length: int) -> None:
        """Add text, already multiplied by its positions, to the workbook total (check 7).

        Raises
        ------
        ValueError
            If the total exceeds ``maximum_archive_expanded_bytes``.
        """
        self._text_total += length
        if self._text_total > self.limits.maximum_archive_expanded_bytes:
            raise ValueError("workbook text exceeds maximum_archive_expanded_bytes")

    def _start_cell(self, attrs: AttributesImpl) -> None:
        """Count one cell element: positions, occupancy, text, and formula and error cells.

        These are checks 4 to 8 for one cell element; :meth:`_occupy` applies checks 5 and 6.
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
        """Handle one start element of ``content.xml``."""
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
        """Count the text of a measured string cell outside its annotations."""
        if (
            self._title is not None
            and self._cell_depth
            and self._measuring
            and not self._annotation_depth
        ):
            self._add_text(len(content))

    def endElement(self, name: str) -> None:  # noqa: N802
        """Handle one end element of ``content.xml``."""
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
        """Store the record of the completed sheet and add its rectangle to the cell total."""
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

    SAX (Simple API for XML) streams the part without building a tree. Namespace processing is
    off, so the handler sees qualified names, such as ``table:table``, as the parser does.
    ``forbid_dtd=True`` rejects any document type declaration, which also blocks every entity
    definition.

    Raises
    ------
    ValueError
        If the member is not well-formed XML, holds a document type declaration, or the
        handler rejects its content.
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
        """Start a scan that has found no encryption."""
        super().__init__()
        self.encrypted = False

    def startElement(self, name: str, attrs: AttributesImpl) -> None:  # noqa: N802
        """Mark the package as encrypted at a ``manifest:encryption-data`` element."""
        del attrs
        if name == "manifest:encryption-data":
            self.encrypted = True


def _style_fill(name: str, styles: Mapping[str, tuple[str | None, str | None]]) -> str | None:
    """Resolve the fill of one cell style by the fill rule of :func:`load_opendocument_workbook`.

    Returns
    -------
    str or None
        Lowercase ``#rrggbb``, or None for no fill.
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
    """Resolve the styled cell runs of one sheet into fill runs inside its extent.

    ``runs`` holds ``(first row, row repeat, first column, column repeat, style name)`` per
    styled cell element, in document order. ``extent`` is ``(rows, columns)``; positions outside
    it get no fill.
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
    """Apply checks 2 to 8 of :func:`preflight_opendocument_worksheets` to the bytes of one file.

    ``fill_worksheets`` names the sheets whose fills are resolved; a title without a sheet is
    ignored.

    Raises
    ------
    ImportError
        If defusedxml is missing.
    ValueError
        If a check fails, or the bytes are not a readable ZIP archive.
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
    """Run the checks of :func:`_preflight_opendocument_bytes` on the archive in ``data``.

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
    """Check an ``.ods`` spreadsheet before any parser builds its cells.

    The module docstring defines positions, occupied cells, and the extent, and explains why the
    scan is necessary. Each check raises ``ValueError`` at the first violation. Checks 1 and 2
    run first, in this order; check 2 also parses the manifest. Checks 3 to 8 then run together
    in one streamed pass over ``content.xml``, in document order, so a sheet or limit error can
    come before malformed XML later in the part:

    1. One read. The file is read once into memory, bounded by ``maximum_file_bytes``.
       :func:`load_opendocument_workbook` checks and parses the same bytes, so a file that
       changes during the read cannot pass with one content and be parsed with another.
    2. Archive. :func:`validate_archive_members` applies. The member ``mimetype`` must hold
       exactly ``application/vnd.oasis.opendocument.spreadsheet``, so a template fails. The
       members ``META-INF/manifest.xml`` and ``content.xml`` must exist, and the manifest must
       hold no ``manifest:encryption-data`` element (a password-protected file). Every XML part
       is streamed by defusedxml with ``forbid_dtd=True``.
    3. Sheets. Each ``table:table`` element of ``content.xml`` is one sheet, named by
       ``table:name``. A sheet without a name, two sheets with one name, a table inside a
       table, and a file without a sheet are errors.
    4. Positions. Every ``table:table-row`` element, also inside row groups and header rows,
       advances the row by ``table:number-rows-repeated`` (default 1). Every
       ``table:table-cell`` and ``table:covered-table-cell`` element of a row advances the
       column by ``table:number-columns-repeated`` (default 1). A count must be a decimal
       integer of at least 1. The occupying attributes are ``office:value-type``,
       ``office:value``, ``office:string-value``, ``office:date-value``,
       ``office:time-value``, ``office:boolean-value``, and ``table:formula``.
    5. Grid. An occupied position at zero-based row 1,048,576 or column 16,384 or later
       raises, whatever the limits are, because the parser would drop it.
    6. Limits. The extent of each sheet must meet ``maximum_rows``, ``maximum_columns``, and
       ``maximum_cells``. The sum of the extent rectangles of all sheets must meet
       ``maximum_cells`` too, because the parser builds every sheet. This sum rule is stricter
       than the ``.xlsx`` rule, whose reader loads one sheet at a time.
    7. Text. The text of an occupied cell is its ``office:string-value``, if present. For
       ``office:value-type="string"`` without it, the text is the character data outside
       ``office:annotation`` elements, plus ``text:c`` (default 1) spaces for each ``text:s``,
       plus one line feed for each ``text:p`` after the first. Each cell text must meet
       ``maximum_string_length``. The text total over all sheets, counted once per position,
       must meet ``maximum_archive_expanded_bytes`` characters. The total also counts each
       ``table:formula`` text once per position, because the parser keeps a copy for every
       position.
    8. Formula and error cells. A cell with ``table:formula`` is a formula cell; without
       ``office:value-type`` it is uncached. A cell with ``calcext:value-type="error"`` is an
       error cell. Each position of a repeated cell counts.

    Parameters
    ----------
    filename : str or pathlib.Path
        Existing ``.ods`` file.
    limits : InputLimits
        File, archive, row, column, cell, and text limits.

    Returns
    -------
    tuple[WorksheetXMLInfo, ...]
        One record per sheet in document order, with ``archive_member="content.xml"``.

    Raises
    ------
    TypeError
        If ``limits`` is not an :class:`~designoptpy.core.InputLimits`.
    ValueError
        If a check fails.
    ImportError
        If defusedxml, from ``designoptpy-core[io]``, is missing.
    OSError
        If the file cannot be read.
    """
    if not isinstance(limits, InputLimits):
        raise TypeError("limits must be InputLimits")
    data = _read_bounded_bytes(Path(filename), limits)
    return _preflight_opendocument_bytes(data, limits).worksheets


def _opendocument_value(raw: object, *, error: bool) -> tuple[OpenDocumentValue, _CellType]:
    """Convert one parser value to a cell value and type code (see :class:`OpenDocumentCell`).

    ``raw`` is a value of the python-calamine grid: ``str`` (``""`` for blank), ``float``,
    ``int``, ``bool``, or a date or time object. ``error`` is True when the preflight recorded
    the position as an error cell; the cell then keeps its text, also ``""``, with type ``"e"``.

    Raises
    ------
    ValueError
        If the parser returns another type.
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

    The worksheet converts the parser rows of its sheet at the first :meth:`iter_rows` call, so a
    sheet that no reader reads creates no Python objects. ``max_row`` and ``max_column`` give the
    parser grid from cell A1 to its last valued cell. This grid can be smaller than the extent in
    :attr:`OpenDocumentWorkbook.worksheet_info`.

    Attributes
    ----------
    title : str
        Sheet name.
    """

    def __init__(
        self,
        workbook: OpenDocumentWorkbook,
        title: str,
        error_positions: frozenset[tuple[int, int]],
        fills: _FillRuns,
    ) -> None:
        """Bind one sheet of a loaded workbook to its error positions and its fills."""
        self.title = title
        self._workbook = workbook
        self._errors = error_positions
        self._fills = fills
        self._sheet: CalamineSheet | None = None
        self._rows: list[list[object]] | None = None

    def _parser_sheet(self) -> CalamineSheet:
        """Return the parser sheet, loaded once.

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
        """Number of rows of the parser grid from cell A1; 0 without valued cells."""
        end = self._parser_sheet().end
        return 0 if end is None else end[0] + 1

    @property
    def max_column(self) -> int:
        """Number of columns of the parser grid from cell A1; 0 without valued cells."""
        end = self._parser_sheet().end
        return 0 if end is None else end[1] + 1

    def iter_rows(
        self, *, values_only: bool, max_col: int | None = None
    ) -> Iterator[tuple[OpenDocumentValue | OpenDocumentCell, ...]]:
        """Return an iterator over the rows of the parser grid from cell A1, in row order.

        Parameters
        ----------
        values_only : bool
            True yields plain values; an error cell gives its text, as in OpenPyXL. False yields
            :class:`OpenDocumentCell` objects with type codes and fills.
        max_col : int or None, default=None
            Exact row width; rows are padded with blank cells. None keeps the parser grid width.

        Returns
        -------
        Iterator[tuple[OpenDocumentValue | OpenDocumentCell, ...]]
            One tuple per grid row.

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
        """Yield the converted rows of the cached parser grid."""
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
    """Hold one parsed OpenDocument spreadsheet behind an OpenPyXL-like interface.

    The workbook and its sheets satisfy the worksheet and workbook protocols of this module, so
    :func:`iter_bounded_worksheet_rows` and :func:`read_workbook_model_data` read them unchanged.
    This adapter converts the parser values once and keeps the error and fill rules in one
    place. Call :meth:`close` to release the parser; a read after it raises ``ValueError``.

    Attributes
    ----------
    worksheets : tuple[OpenDocumentWorksheet, ...]
        Sheets in document order.
    sheetnames : list[str]
        Sheet names in document order.
    worksheet_info : tuple[WorksheetXMLInfo, ...]
        Preflight records of the sheets, in document order.
    """

    def __init__(self, parser: CalamineWorkbook, scan: _OpenDocumentScan) -> None:
        """Bind an open parser workbook to the preflight scan of the same bytes."""
        self._parser = parser
        self._closed = False
        self.worksheet_info = scan.worksheets
        self.sheetnames = [item.title for item in scan.worksheets]
        self.worksheets = tuple(
            OpenDocumentWorksheet(self, item.title, errors, scan.fills.get(item.title, _FillRuns()))
            for item, errors in zip(scan.worksheets, scan.error_positions, strict=True)
        )

    def _require_open(self) -> None:
        """Raise ``ValueError`` after :meth:`close`."""
        if self._closed:
            raise ValueError("the .ods workbook is closed")

    def __getitem__(self, title: str) -> OpenDocumentWorksheet:
        """Return the sheet with the exact name ``title``.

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
        """Release the parser workbook. A second call does nothing."""
        if not self._closed:
            self._closed = True
            self._parser.close()


def load_opendocument_workbook(
    filename: str | Path, limits: InputLimits, *, fill_worksheets: Iterable[str] = ()
) -> OpenDocumentWorkbook:
    """Check and parse an ``.ods`` spreadsheet from one read of its bytes.

    The function reads the bounded file bytes once, applies the checks of
    :func:`preflight_opendocument_worksheets` to them, and parses the same bytes with
    python-calamine. :class:`OpenDocumentCell` states the resulting values and type codes.

    Fills of the sheets in ``fill_worksheets`` are resolved by this rule. The cell styles of
    ``office:automatic-styles`` in ``content.xml`` come first, then the common and automatic
    styles of the optional ``styles.xml``; a name found in ``content.xml`` wins. A cell with
    ``table:style-name`` follows the ``style:parent-style-name`` chain to the first style whose
    ``style:table-cell-properties`` hold ``fo:background-color``. ``#`` with six hexadecimal
    digits is the fill; ``transparent`` or another value is no fill. A missing name, a cycle,
    or a chain of more than 16 styles gives no fill. Column default styles, row styles,
    conditional formats, and default styles are not resolved. Only positions inside the extent
    get a fill.

    Parameters
    ----------
    filename : str or pathlib.Path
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
        If python-calamine or defusedxml is missing:
        ``OpenDocument workbooks (.ods) require the optional dependency: pip install
        'designoptpy-core[io]'``.
    TypeError
        If ``limits`` is not an :class:`~designoptpy.core.InputLimits`.
    ValueError
        If a preflight check fails, or the parser rejects the file:
        ``the .ods workbook cannot be parsed: <detail>``. The parser rejects, for example,
        white space between the cells of a row.
    OSError
        If the file cannot be read.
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
