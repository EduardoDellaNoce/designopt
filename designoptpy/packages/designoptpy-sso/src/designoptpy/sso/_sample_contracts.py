# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate samples, binary labels, and trimming indices for solution space optimization (SSO).

Each matrix row is one sample. Labels have one entry per row, and trimming indices are zero based.
Validation rejects invalid shapes or values before geometry uses them.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, as_float_array, as_samples


def _points(value: ArrayLike, dimension: int, name: str = "samples") -> FloatArray:
    """Convert points to a finite matrix with the required number of columns.

    Each row is one sample.

    Converting an accepted input form to the required numeric array type is coercion. Validation
    rejects invalid values before later calculations.

    Parameters
    ----------
    value : array-like
        Real point matrix with one sample per row, including a shaped empty batch.
    dimension : int
        Required number of design coordinates per row.
    name : str
        Parameter name to include in validation errors.

    Returns
    -------
    FloatArray
        Finite real matrix with shape ``(n_samples, dimension)``.

    Raises
    ------
    ValueError
        If points are NaN or infinite, nonreal, or have incompatible axes.
    """
    # as_samples already requires a finite real matrix, so only the width remains to check.
    points = as_samples(value, name=name)
    if points.shape[1] != dimension:
        raise ValueError(f"{name} must have shape (n_samples, {dimension})")
    return points


def _binary_labels(value: ArrayLike, count: int, name: str = "is_inside") -> BoolArray:
    """Validate Boolean labels or real numeric zero and one labels before converting them.

    Parameters
    ----------
    value : array-like
        Boolean or finite real binary label vector.
    count : int
        Required number of entries, including zero for processed empty rows.
    name : str
        Parameter name to include in validation errors.

    Returns
    -------
    BoolArray
        Aligned Boolean vector with shape ``(count,)``.

    Raises
    ------
    ValueError
        If NaN, text, complex, nonbinary, or misaligned labels would otherwise
        silently become membership evidence.
    """
    raw = np.asarray(value)
    # A Boolean array is binary by its type, so only numeric labels need a value check.
    if (
        raw.shape != (count,)
        or raw.dtype.kind not in "biuf"
        or (raw.dtype.kind != "b" and not np.all((raw == 0) | (raw == 1)))
    ):
        raise ValueError(f"{name} must contain one binary entry per sample")
    return np.asarray(raw, dtype=bool)


def _trim_inputs(
    samples: ArrayLike, mask: ArrayLike, order: ArrayLike, dimension: int | None, mask_name: str
) -> tuple[FloatArray, BoolArray, np.ndarray]:
    """Validate the samples, binary labels, and zero-based removal order of a trimmer.

    Parameters
    ----------
    samples : array-like
        Finite real point matrix with one sample per row.
    mask : array-like
        One binary label per sample row.
    order : array-like
        Zero-based integer sample indices in one vector or one order per
        matrix column. Empty integer or ordinary empty arrays are accepted.
    dimension : int or None
        Required point width, or ``None`` when the caller has no declared width.
    mask_name : str
        Label parameter name to include in validation errors.

    Returns
    -------
    points, labels, removal : tuple of numpy.ndarray
        Validated points, Boolean labels, and integer removal indices.

    Raises
    ------
    ValueError
        If samples, labels, or order indices violate their alignment or domain.
    """
    points = as_float_array(samples, name="samples")
    raw_mask, raw_order = np.asarray(mask), np.asarray(order)
    if (
        np.iscomplexobj(points)
        or points.ndim != 2
        or (dimension is not None and points.shape[1] != dimension)
    ):
        raise ValueError("samples must be a finite real matrix with the layout dimension")
    points = np.asarray(points, dtype=float)
    if np.any(~np.isfinite(points)):
        raise ValueError("samples must be finite")
    labels = _binary_labels(raw_mask, points.shape[0], mask_name)
    if raw_order.ndim not in (1, 2) or (raw_order.size and raw_order.dtype.kind not in "iu"):
        raise ValueError("order must contain zero-based integer sample indices")
    removal = np.asarray(raw_order, dtype=int)
    if np.any((removal < 0) | (removal >= points.shape[0])):
        raise ValueError("order must contain valid nonnegative sample indices")
    return points, labels, removal
