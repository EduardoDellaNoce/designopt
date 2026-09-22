"""Optional Excel workbook ingestion for model-training data.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields
from importlib import import_module
from itertools import islice
from numbers import Integral, Real
from pathlib import Path
from typing import Protocol, cast
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.resources import ResourceBudgetPolicy


class _Worksheet(Protocol):
    """Subset of the OpenPyXL worksheet API consumed by this module."""

    def iter_rows(self, *, values_only: bool) -> Iterable[Sequence[object]]:
        """Yield worksheet rows as scalar cell values.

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
    """Subset of the OpenPyXL workbook API consumed by this module."""

    worksheets: Sequence[_Worksheet]

    def close(self) -> None:
        """Close the workbook and any backing archive."""


@dataclass(frozen=True, slots=True)
class WorkbookReadLimits:
    """Bound workbook bytes and materialized worksheet data.

    Parameters
    ----------
    maximum_file_bytes : int
        Maximum compressed workbook file size when the input path exists.
    maximum_rows : int
        Maximum rows read from one worksheet, including its optional header.
    maximum_columns : int
        Maximum columns read from one worksheet.
    maximum_cells : int
        Maximum row-column cells read from one worksheet.
    maximum_cell_text_length : int
        Maximum characters accepted from one text cell.
    maximum_archive_members : int
        Maximum members in the XLSX ZIP container.
    maximum_archive_expanded_bytes : int
        Maximum sum of declared uncompressed member sizes.
    maximum_archive_compression_ratio : float
        Maximum expanded-to-compressed ratio of one member.
    """

    maximum_file_bytes: int = 50 * 1024 * 1024
    maximum_rows: int = 200_000
    maximum_columns: int = 1024
    maximum_cells: int = 5_000_000
    maximum_cell_text_length: int = 1_000_000
    maximum_archive_members: int = 2_048
    maximum_archive_expanded_bytes: int = 200 * 1024 * 1024
    maximum_archive_compression_ratio: float = 200.0

    def __post_init__(self) -> None:
        """Validate every workbook limit as a positive integer."""
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "maximum_archive_compression_ratio":
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise TypeError(f"{item.name} must be a positive finite number")
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{item.name} must be a positive finite number")
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{item.name} must be a positive integer")
            if value <= 0:
                raise ValueError(f"{item.name} must be a positive integer")

    @classmethod
    def from_policy(cls, policy: ResourceBudgetPolicy) -> WorkbookReadLimits:
        """Adapt the shared resource vocabulary to workbook-specific limits.

        Parameters
        ----------
        policy : ResourceBudgetPolicy
            Explicit shared policy supplied at a public workflow boundary.

        Returns
        -------
        WorkbookReadLimits
            Narrow immutable policy consumed by workbook and CSV readers.
        """

        if not isinstance(policy, ResourceBudgetPolicy):
            raise TypeError("policy must be ResourceBudgetPolicy")
        return cls(
            maximum_file_bytes=policy.maximum_file_bytes,
            maximum_rows=policy.maximum_rows,
            maximum_columns=policy.maximum_columns,
            maximum_cells=policy.maximum_cells,
            maximum_cell_text_length=policy.maximum_string_length,
            maximum_archive_members=policy.maximum_archive_members,
            maximum_archive_expanded_bytes=policy.maximum_archive_expanded_bytes,
            maximum_archive_compression_ratio=policy.maximum_archive_compression_ratio,
        )


@dataclass(frozen=True, slots=True)
class WorkbookModelData(ImmutableArrayRecord):
    """Numeric design and measure matrices loaded from an Excel workbook.

    Parameters
    ----------
    design_samples, measure_samples : array_like
        Two-dimensional floating-point matrices. They may contain NaN for
        blank or unparseable cells.
    design_variable_names, measure_names : tuple of str
        Column names with lengths matching the corresponding matrices.
    """

    design_samples: FloatArray
    measure_samples: FloatArray
    design_variable_names: tuple[str, ...]
    measure_names: tuple[str, ...]

    def __post_init__(self) -> None:
        """Coerce sample matrices and validate their column-name counts."""
        design = np.asarray(self.design_samples, dtype=np.float64)
        measure = np.asarray(self.measure_samples, dtype=np.float64)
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
    has_header: bool = True,
    limits: WorkbookReadLimits | ResourceBudgetPolicy | None = None,
) -> WorkbookModelData:
    """Read model data from a one- or two-sheet ``.xlsx`` workbook.

    Parameters
    ----------
    filename : path_like
        Existing Excel ``.xlsx`` workbook accepted by OpenPyXL.
    quantity_columns : int or sequence of int, optional
        In one-sheet mode, unique zero-based measure columns. Ignored when two
        worksheets are present.
    has_header : bool, default=True
        Treat the first row of each sheet as names. Missing names become
        ``Column1``, ``Column2``, and so on.
    limits : WorkbookReadLimits or ResourceBudgetPolicy or None, optional
        Resource policy. ``None`` selects conservative default limits.

    Returns
    -------
    WorkbookModelData
        Design/measure matrices and their column names.

    Raises
    ------
    ImportError
        If the optional OpenPyXL dependency is unavailable or incomplete.
    ValueError
        If the workbook has other than one or two sheets or column selection is
        invalid.

    Notes
    -----
    In one-sheet mode, ``quantity_columns`` contains unique zero-based
    quantity-of-interest columns; all remaining columns are design variables.
    With two sheets, the first sheet contains designs and the second measures.
    Every cell is converted independently to ``float`` and unparseable or
    empty values become ``NaN``.

    OpenPyXL is imported only when this function is called. Install the
    ``designopt-core[io]`` extra to enable it.
    """

    selected_columns = _validate_quantity_columns(quantity_columns)
    if not isinstance(has_header, bool):
        raise TypeError("has_header must be boolean")
    resource_limits = (
        WorkbookReadLimits.from_policy(limits)
        if isinstance(limits, ResourceBudgetPolicy)
        else WorkbookReadLimits()
        if limits is None
        else limits
    )
    if not isinstance(resource_limits, WorkbookReadLimits):
        raise TypeError("limits must be WorkbookReadLimits, ResourceBudgetPolicy, or None")
    path = Path(filename)
    if path.is_file() and path.stat().st_size > resource_limits.maximum_file_bytes:
        raise ValueError(
            f"workbook is {path.stat().st_size:,} bytes; the configured limit is "
            f"{resource_limits.maximum_file_bytes:,} bytes"
        )
    if path.is_file():
        _validate_workbook_archive(path, resource_limits)
    try:
        openpyxl = import_module("openpyxl")
    except ImportError as error:
        raise ImportError(
            "Excel workbook support requires the optional 'designopt-core[io]' extra"
        ) from error
    load_workbook_object = openpyxl.__dict__.get("load_workbook")
    if not callable(load_workbook_object):
        raise ImportError("the installed OpenPyXL package does not expose load_workbook")
    load_workbook = cast(Callable[..., object], load_workbook_object)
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
                worksheets[0], has_header=has_header, limits=resource_limits
            )
            measure, measure_names = _read_numeric_sheet(
                worksheets[1], has_header=has_header, limits=resource_limits
            )
            return WorkbookModelData(design, measure, design_names, measure_names)

        complete, names = _read_numeric_sheet(
            worksheets[0], has_header=has_header, limits=resource_limits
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


def _validate_workbook_archive(path: Path, limits: WorkbookReadLimits) -> None:
    """Reject encrypted, oversized, or suspicious XLSX ZIP metadata."""

    try:
        with ZipFile(path) as archive:
            members = archive.infolist()
    except (BadZipFile, OSError) as error:
        raise ValueError(f"workbook is not a readable XLSX ZIP archive: {path}") from error
    _validate_archive_members(members, limits)


class _ArchiveLimits(Protocol):
    """Read-only ZIP metadata limits shared by workbook consumers."""

    @property
    def maximum_archive_members(self) -> int:
        """Maximum ZIP entries."""
        ...

    @property
    def maximum_archive_expanded_bytes(self) -> int:
        """Maximum sum of uncompressed entry sizes."""
        ...

    @property
    def maximum_archive_compression_ratio(self) -> float:
        """Maximum expanded-to-compressed ratio of one entry."""
        ...


def _validate_archive_members(members: Sequence[ZipInfo], limits: _ArchiveLimits) -> None:
    """Reject duplicate, encrypted, oversized, or overcompressed ZIP entries.

    Consumers call this before loading workbook data, then perform their own
    schema-specific XML and worksheet validation.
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


def _validate_quantity_columns(value: object) -> tuple[int, ...]:
    """Validate unique nonnegative zero-based measure-column indices."""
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


def _read_numeric_sheet(
    worksheet: _Worksheet,
    *,
    has_header: bool,
    limits: WorkbookReadLimits,
) -> tuple[FloatArray, tuple[str, ...]]:
    """Read one worksheet into a rectangular numeric matrix and column names.

    Trailing completely blank rows are removed. Short rows are padded with
    blank cells, which become NaN.
    """
    declared_rows = getattr(worksheet, "max_row", None)
    declared_columns = getattr(worksheet, "max_column", None)
    if isinstance(declared_rows, int) and declared_rows > limits.maximum_rows:
        raise ValueError(
            f"worksheet declares {declared_rows:,} rows; the configured limit is "
            f"{limits.maximum_rows:,}"
        )
    if isinstance(declared_columns, int) and declared_columns > limits.maximum_columns:
        raise ValueError(
            f"worksheet declares {declared_columns:,} columns; the configured limit is "
            f"{limits.maximum_columns:,}"
        )
    if (
        isinstance(declared_rows, int)
        and isinstance(declared_columns, int)
        and declared_rows * declared_columns > limits.maximum_cells
    ):
        raise ValueError(
            f"worksheet declares {declared_rows * declared_columns:,} cells; the configured "
            f"limit is {limits.maximum_cells:,}"
        )
    rows: list[tuple[object, ...]] = []
    width = 0
    for row in islice(worksheet.iter_rows(values_only=True), limits.maximum_rows + 1):
        width = max(width, len(row))
        if width > limits.maximum_columns or (len(rows) + 1) * width > limits.maximum_cells:
            raise ValueError("worksheet exceeds configured column or cell limits")
        rows.append(tuple(row))
    if len(rows) > limits.maximum_rows:
        raise ValueError(f"worksheet exceeds the configured {limits.maximum_rows:,}-row limit")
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
        for value in rows[0]:
            if isinstance(value, str) and len(value) > limits.maximum_cell_text_length:
                raise ValueError(
                    f"workbook cell contains {len(value):,} characters; the configured limit "
                    f"is {limits.maximum_cell_text_length:,}"
                )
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
        for column_index, value in enumerate(row):
            data[row_index, column_index] = _cell_to_float(
                value,
                maximum_text_length=limits.maximum_cell_text_length,
            )
    return data, names


def _cell_to_float(value: object, *, maximum_text_length: int) -> float:
    """Convert one spreadsheet cell to float, returning NaN when unparseable."""
    if value is None:
        return np.nan
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.number)) and not isinstance(value, complex):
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
