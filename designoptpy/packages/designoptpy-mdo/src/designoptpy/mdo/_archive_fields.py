# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate numerical fields shared by multidisciplinary design optimization archives."""

from __future__ import annotations

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.io import RunResultsValue

type _Data = dict[str, RunResultsValue]


def _fields(value: RunResultsValue) -> _Data:
    if not isinstance(value, dict):
        raise ValueError("Expected an MDO record.")
    return value


def _items(value: RunResultsValue) -> list[RunResultsValue]:
    if not isinstance(value, list):
        raise ValueError("Expected a sequence of MDO data.")
    return value


def _text(value: RunResultsValue) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Expected nonempty text.")
    return value


def _names(value: RunResultsValue) -> tuple[str, ...]:
    return tuple(_text(item) for item in _items(value))


def _flag(value: RunResultsValue) -> bool:
    if not isinstance(value, bool):
        raise ValueError("Expected a boolean verdict.")
    return value


def _count(value: RunResultsValue) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer count.")
    return value


def _number(value: RunResultsValue) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Expected a number.")
    return float(value)


def _nonnegative(value: RunResultsValue) -> float:
    number = _number(value)
    if not np.isfinite(number) or number < 0:
        raise ValueError("Expected a finite nonnegative duration or tolerance.")
    return number


def _vector(value: RunResultsValue) -> FloatArray:
    return np.asarray([_number(x) for x in _items(value)], dtype=float)


def _indices(value: RunResultsValue) -> IntArray:
    return np.asarray([_count(x) for x in _items(value)], dtype=np.int64)


def _matrix(value: RunResultsValue, rows: int, width: int | None = None) -> FloatArray:
    entries = _items(value)
    if len(entries) != rows:
        raise ValueError("MDO record row counts disagree.")
    if not entries:
        return np.empty((0, width or 0))
    array = np.stack([_vector(row) for row in entries])
    if width is not None and array.shape[1] != width:
        raise ValueError("MDO record column counts disagree.")
    return array
