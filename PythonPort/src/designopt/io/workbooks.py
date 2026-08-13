"""Optional Excel workbook ingestion for model-training data.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from importlib import import_module
from numbers import Integral
from pathlib import Path
from typing import Protocol, cast

import numpy as np

from designopt.core._arrays import FloatArray


class _Worksheet(Protocol):
    """Subset of the OpenPyXL worksheet API consumed by this module."""

    def iter_rows(self, *, values_only: bool) -> Iterable[Sequence[object]]:
        """Iterate worksheet rows as scalar values."""


class _Workbook(Protocol):
    """Subset of the OpenPyXL workbook API consumed by this module."""

    worksheets: Sequence[_Worksheet]

    def close(self) -> None:
        """Close the workbook and any backing archive."""


@dataclass(frozen=True, slots=True)
class WorkbookModelData:
    """Numeric design and measure matrices loaded from an Excel workbook."""

    design_samples: FloatArray
    measure_samples: FloatArray
    design_variable_names: tuple[str, ...]
    measure_names: tuple[str, ...]

    def __post_init__(self) -> None:
        design = np.asarray(self.design_samples, dtype=np.float64)
        measure = np.asarray(self.measure_samples, dtype=np.float64)
        if design.ndim != 2 or measure.ndim != 2:
            raise ValueError("workbook samples must be two-dimensional")
        if len(self.design_variable_names) != design.shape[1]:
            raise ValueError("design names must match the design column count")
        if len(self.measure_names) != measure.shape[1]:
            raise ValueError("measure names must match the measure column count")
        object.__setattr__(self, "design_samples", design)
        object.__setattr__(self, "measure_samples", measure)


def read_workbook_model_data(
    filename: str | Path,
    *,
    quantity_columns: Integral | Sequence[object] = (),
    has_header: bool = True,
) -> WorkbookModelData:
    """Read model data from a one- or two-sheet ``.xlsx`` workbook.

    In one-sheet mode, ``quantity_columns`` contains unique zero-based
    quantity-of-interest columns; all remaining columns are design variables.
    With two sheets, the first sheet contains designs and the second measures.
    Every cell is converted independently to ``float`` and unparseable or
    empty values become ``NaN``.

    OpenPyXL is imported only when this function is called. Install the
    ``designopt[excel]`` extra to enable it.
    """

    selected_columns = _validate_quantity_columns(quantity_columns)
    if not isinstance(has_header, bool):
        raise TypeError("has_header must be boolean")
    try:
        openpyxl = import_module("openpyxl")
    except ImportError as error:
        raise ImportError(
            "Excel workbook support requires the optional 'designopt[excel]' extra"
        ) from error
    load_workbook_object = openpyxl.__dict__.get("load_workbook")
    if not callable(load_workbook_object):
        raise ImportError("the installed OpenPyXL package does not expose load_workbook")
    load_workbook = cast(Callable[..., object], load_workbook_object)
    workbook = cast(
        _Workbook,
        load_workbook(filename=Path(filename), read_only=True, data_only=True),
    )
    try:
        worksheets = tuple(workbook.worksheets)
        if len(worksheets) not in {1, 2}:
            raise ValueError(
                f"Excel workbooks must contain one or two sheets; found {len(worksheets)}"
            )
        if len(worksheets) == 2:
            design, design_names = _read_numeric_sheet(worksheets[0], has_header=has_header)
            measure, measure_names = _read_numeric_sheet(worksheets[1], has_header=has_header)
            return WorkbookModelData(design, measure, design_names, measure_names)

        complete, names = _read_numeric_sheet(worksheets[0], has_header=has_header)
        if selected_columns and max(selected_columns) >= complete.shape[1]:
            raise ValueError(
                "quantity_columns contains an index outside the workbook column range"
            )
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


def _validate_quantity_columns(value: object) -> tuple[int, ...]:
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
) -> tuple[FloatArray, tuple[str, ...]]:
    rows = [tuple(row) for row in worksheet.iter_rows(values_only=True)]
    while rows and all(value is None for value in rows[-1]):
        rows.pop()
    if not rows:
        return np.empty((0, 0), dtype=np.float64), ()
    width = max(len(row) for row in rows)
    rectangular = [row + (None,) * (width - len(row)) for row in rows]
    if has_header:
        names = tuple(
            str(value) if value is not None and str(value) else f"Column{index + 1}"
            for index, value in enumerate(rectangular[0])
        )
        data_rows = rectangular[1:]
    else:
        names = tuple(f"Column{index + 1}" for index in range(width))
        data_rows = rectangular
    data = np.full((len(data_rows), width), np.nan, dtype=np.float64)
    for row_index, row in enumerate(data_rows):
        for column_index, value in enumerate(row):
            data[row_index, column_index] = _cell_to_float(value)
    return data, names


def _cell_to_float(value: object) -> float:
    if value is None:
        return np.nan
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, np.number)) and not isinstance(value, complex):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return np.nan
    return np.nan
