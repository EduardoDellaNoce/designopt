# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select the training designs near a requirement limit for a boundary-band refit.

A deficit is the signed, normalized requirement margin of
``designoptpy.core.evaluation.measure_to_deficit``. A deficit at or below zero satisfies the
requirement. For the requirement ``L <= y <= U`` with the normalization factor ``s`` and unit
weights, the deficit is ``max((L - y) / s, (y - U) / s)``. Inside the limits, its absolute
value is ``min(|y - L|, |y - U|) / s``: the normalized distance from the nearest limit.
Outside the limits, it is the normalized violation.

The absolute deficit of a design is the absolute value of its largest deficit. A design is
good exactly when its largest deficit is at most zero. The absolute deficit is therefore the
normalized distance of the design from a label change in its worst-case requirement. For one
requirement column, it is ``|deficit|``. A signed infinite deficit marks a rejected design or a
design without an active requirement. It has no distance from a limit, so it is an input error.

The boundary band holds the designs whose absolute deficit is at most a band width. Why a
refit on them helps: a least-squares fit gives every training design the same weight, also the
designs far from every limit. A predicted label depends only on the predicted boundaries, where
the prediction crosses a limit. A model that cannot follow the response everywhere can still
place its boundaries correctly, but a fit to all designs trades boundary accuracy for small
residuals far from the limits. A refit on the band is a weighted least-squares fit with weight
one inside the band and zero outside it. This is called a *local fit*: it spends the shape of
the model on the region that decides the labels. A wide band admits far designs again.

Too few designs in the band make the refit poorly determined: a least-squares fit can then pass
through every design, and its shape between them is arbitrary. The selection is therefore
widened to a minimum count of the designs nearest to a limit.

Every operation of the selection (absolute value, row maximum, stable sort, and maximum) is
exact in floating point, so the selection has no rounding error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord
from designoptpy.core.validation import validate_integer

__all__ = ["BoundaryBandSelection", "select_boundary_band"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BoundaryBandSelection(ImmutableArrayRecord):
    """Training designs that a boundary-band refit selects, and why.

    :func:`select_boundary_band` returns this record. Arrays have one entry per training
    design, in the row order of the deficits.

    Attributes
    ----------
    band : float
        Requested band width: the largest absolute deficit inside the band. Finite and
        positive.
    minimum_count : int
        Requested smallest number of selected designs, at least 1.
    absolute_deficit : ndarray of shape (n_samples,)
        Absolute deficit of each design, in ``[0, +inf)`` (see the module docstring).
    is_selected : ndarray of bool, shape (n_samples,)
        True for each design that the refit uses.
    design_count : int
        Number of selected designs, in ``[0, n_samples]``.
    largest_deficit : float or None
        Largest absolute deficit among the selected designs. It exceeds ``band`` only when the
        selection is widened. None when no design is selected, which happens only for zero
        designs.
    is_widened : bool
        True when fewer than ``minimum_count`` designs lie in the band. The selection then
        holds the ``min(minimum_count, n_samples)`` designs nearest to a limit. Zero designs
        give True.
    """

    band: float
    minimum_count: int
    absolute_deficit: FloatArray
    is_selected: BoolArray
    design_count: int
    largest_deficit: float | None
    is_widened: bool


def select_boundary_band(
    deficits: ArrayLike,
    *,
    band: float = 0.1,
    minimum_count: int = 20,
) -> BoundaryBandSelection:
    """Select the designs whose absolute deficit lies in a band, widened to a minimum count.

    The function selects every design with an absolute deficit at most ``band`` (an inclusive
    band). When fewer than ``minimum_count`` designs lie in the band, it sorts the absolute
    deficits with a stable sort, so equal values keep their row order. It then selects the
    first ``min(minimum_count, n_samples)`` designs of that order, which include the band.

    Parameters
    ----------
    deficits : array_like of shape (n_samples,) or (n_samples, n_requirements)
        Finite real deficits of the finite training rows of the model, one row per design,
        for example from ``measure_to_deficit``. A vector is one requirement column. Zero
        rows are valid.
    band : float, default=0.1
        Largest absolute deficit inside the band. Finite and positive.
    minimum_count : int, default=20
        Smallest number of selected designs, at least 1. The default suits a quadratic in
        three variables: its 10 coefficients get twice as many designs.

    Returns
    -------
    BoundaryBandSelection
        The selection and its inputs.

    Raises
    ------
    TypeError
        If ``band`` is a Boolean or not a real number, or if ``minimum_count`` is not an
        integer.
    ValueError
        If ``band`` is not finite or not positive, or ``minimum_count`` is below 1. If
        ``deficits`` is not a real array of rank 1 or 2, has zero requirement columns, or
        holds NaN or an infinite value. The controls are checked first.

    Examples
    --------
    >>> import numpy as np
    >>> selection = select_boundary_band(
    ...     np.array([[-0.05], [0.2], [-0.08], [0.1], [-0.4]]), band=0.1, minimum_count=2
    ... )
    >>> selection.is_selected.tolist(), selection.design_count, selection.largest_deficit
    ([True, False, True, True, False], 3, 0.1)
    >>> selection.is_widened
    False
    """
    if isinstance(band, (bool, np.bool_)) or not isinstance(
        band, (int, float, np.integer, np.floating)
    ):
        raise TypeError("band must be a real number")
    band_value = float(band)
    if not np.isfinite(band_value) or band_value <= 0.0:
        raise ValueError("band must be positive and finite")
    minimum = validate_integer(minimum_count, "minimum_count", minimum=1)
    raw = np.asarray(deficits)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number) or raw.ndim not in (1, 2):
        raise ValueError(
            "deficits must be a real array of shape (n_samples,) or (n_samples, n_requirements)"
        )
    # A one-dimensional input is one requirement column.
    matrix = np.asarray(raw, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.shape[1] == 0:
        raise ValueError("deficits must have at least one requirement column")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("deficits must be finite")
    n_samples = matrix.shape[0]

    # Step 1: the absolute value of the largest deficit of each row. For one requirement
    # column it is the normalized distance of the design from its nearest limit.
    absolute_deficit = (
        np.abs(np.max(matrix, axis=1)) if n_samples else np.zeros(0, dtype=np.float64)
    )
    # Step 2: the inclusive band.
    is_selected = absolute_deficit <= band_value
    # Step 3: too few designs in the band widen the selection to the designs nearest to a
    # limit. The stable sort keeps the row order of equal values, and every band value is at
    # most every other value, so the band designs are among the first designs of the order.
    is_widened = int(np.count_nonzero(is_selected)) < minimum
    if is_widened:
        order = np.argsort(absolute_deficit, kind="stable")
        is_selected[order[: min(minimum, n_samples)]] = True
    design_count = int(np.count_nonzero(is_selected))
    largest_deficit = float(np.max(absolute_deficit[is_selected])) if design_count else None
    return BoundaryBandSelection(
        band=band_value,
        minimum_count=minimum,
        absolute_deficit=absolute_deficit,
        is_selected=is_selected,
        design_count=design_count,
        largest_deficit=largest_deficit,
        is_widened=is_widened,
    )
