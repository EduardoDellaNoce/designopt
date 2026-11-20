# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Read bounded Excel workbook data into design and measure matrices.

The reader validates archive metadata and worksheet coordinates before it loads cell rows.
Coordinate checks limit rectangular expansion even when worksheet dimension metadata is
absent or incorrect.
OpenPyXL and safe XML (Extensible Markup Language) parsing are optional dependencies loaded
when workbook operations need them.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from importlib import import_module
from numbers import Integral
from pathlib import Path
from typing import Protocol, cast
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray, as_float_array
from designoptpy.core.input_limits import InputLimits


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
    """Read paired design and measure samples from a one- or two-sheet ``.xlsx`` workbook.

    Explicit column selection separates designs from measures. Checks before workbook loading
    and bounded row iteration limit workbook expansion.

    Parameters
    ----------
    filename : path_like
        Path to an Excel ``.xlsx`` workbook. The default OpenPyXL loader requires an
        existing file. A supplied loader receives this path.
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
        failure. ``None`` uses OpenPyXL.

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
        If optional OpenPyXL or safe XML parsing support is unavailable or incomplete.
    TypeError
        If has_header, quantity_columns, limits, or workbook_loader has an unsupported type.
    ValueError
        If workbook metadata, resource limits, sheet counts, row pairing, or column selection
        is invalid.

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

    Without a supplied loader, the function imports OpenPyXL only when it is called. Install the
    ``designoptpy-core[io]`` extra to enable it. A supplied loader controls workbook creation at
    the file-reading boundary. Existing files still receive archive and coordinate checks.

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
    worksheet_info = preflight_workbook_worksheets(path, resource_limits) if path.is_file() else ()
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
            raise ValueError(
                f"Excel workbooks must contain one or two sheets; found {len(worksheets)}"
            )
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
        Extensible Markup Language (XML) member path in the Excel Open XML workbook (XLSX)
        archive.
    maximum_row, maximum_column : int
        Header-inclusive extent from declared dimensions and actual coordinates.
    uncached_formula_coordinates : frozenset[str]
        Cell coordinates containing formulas without a nonempty cached value. Consumers
        decide which formulas require numeric cached results.
    formula_coordinates : frozenset[str], optional
        Every formula cell, including cells with cached values. Readers following the field
        rules validate cached result types when a field requires real numeric data.
    """

    title: str
    archive_member: str
    maximum_row: int
    maximum_column: int
    uncached_formula_coordinates: frozenset[str]
    formula_coordinates: frozenset[str] = frozenset()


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
