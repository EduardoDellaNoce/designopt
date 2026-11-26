# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Select the training designs that lie near a requirement limit for a boundary-band refit.

Behavior: :func:`select_boundary_band` receives the requirement deficits of evaluated
training designs. A deficit is the signed, normalized requirement margin of
``designoptpy.core.evaluation.measure_to_deficit``; a deficit at or below zero satisfies the
requirement. The function selects every design whose absolute deficit is at most a band.
When fewer than a minimum number of designs lie in the band, it widens the selection to the
designs nearest to a limit. It returns the selection as a :class:`BoundaryBandSelection`
record, so a caller can inspect which designs a refit uses and why.

Theory: a surrogate fitted by least squares gives every training design the same weight,
also the designs far from every limit. A predicted label depends only on the predicted
boundaries, where the prediction crosses a limit. A model that cannot follow the response
everywhere can still place its predicted boundaries correctly, but a fit to all designs
trades boundary accuracy for small residuals far from the limits. A refit on the designs
near a limit is a weighted least-squares fit with weight one inside the band and zero
outside it. This is called a *local fit*: it spends the model's shape on the region that
decides the labels. The minimum count keeps the refit well determined: with too few designs
a least-squares fit can pass through every design, and its shape between them is arbitrary.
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
    """Record which training designs a boundary-band refit selects, and why.

    :func:`select_boundary_band` returns this record. Arrays have one entry per training
    design, in the row order of the deficits.

    Parameters
    ----------
    band : float
        Requested band: the largest absolute deficit of a design inside the band. Finite and
        positive.
    minimum_count : int
        Requested smallest number of selected designs. Positive.
    absolute_deficit : ndarray of shape (n_samples,)
        Absolute value of the largest deficit of each design, in ``[0, +inf)``. For one
        requirement column it is ``|deficit|``.
    is_selected : ndarray of bool, shape (n_samples,)
        True for each design that the refit uses.
    design_count : int
        Number of True entries of ``is_selected``, in ``[0, n_samples]``.
    largest_deficit : float or None
        Largest absolute deficit among the selected designs. It exceeds ``band`` only when
        the selection is widened. None when no design is selected, which happens only for
        zero designs.
    is_widened : bool
        True when fewer than ``minimum_count`` designs lie in the band, so the selection
        holds the ``min(minimum_count, n_samples)`` designs nearest to a limit instead.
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

    The function computes the absolute deficit of each design: the absolute value of the
    largest deficit of its row. It selects every design with an absolute deficit at most
    ``band`` (an inclusive band). When fewer than ``minimum_count`` designs lie in the band,
    it widens the selection: it sorts the absolute deficits in ascending order with a stable
    sort, so equal values keep their row order, and selects the first
    ``min(minimum_count, n_samples)`` designs of that order. With fewer designs than
    ``minimum_count``, every design is selected.

    Parameters
    ----------
    deficits : array_like of shape (n_samples,) or (n_samples, n_requirements)
        Finite real deficits of the evaluated training designs, one row per design. A
        one-dimensional input is one requirement column. Pass the deficits of the finite
        training rows of the model, for example from ``measure_to_deficit``.
    band : float, default=0.1
        Largest absolute deficit of a design inside the band. Finite and positive.
    minimum_count : int, default=20
        Smallest number of selected designs. A positive integer.

    Returns
    -------
    BoundaryBandSelection
        The band, the minimum count, the absolute deficits, the selection mask, the number
        of selected designs, the largest selected absolute deficit (None without a selected
        design), and whether the selection was widened.

    Raises
    ------
    TypeError
        If ``band`` is a Boolean or not a real number, or if ``minimum_count`` is not an
        integer (``validate_integer``).
    ValueError
        If ``band`` is not finite or not positive, if ``minimum_count`` is below one, if
        ``deficits`` is not a real array of rank one or two, if it has zero requirement
        columns, or if it holds NaN or an infinite value. The controls are checked first.

    Notes
    -----
    Absolute deficit. For the requirement ``L <= y <= U`` with the normalization factor
    ``s``, the deficit is ``max((L - y) / s, (y - U) / s)``, so its absolute value is
    ``min(|y - L|, |y - U|) / s`` inside the limits: the distance from the nearest limit,
    divided by the normalization factor. Outside the limits it is the normalized violation.

    Several requirements. A design is good exactly when its largest deficit is at most
    zero. The absolute value of the largest deficit is therefore the normalized distance of
    the design from its predicted label change in the worst-case requirement. This rule
    gives ``|deficit|`` for one column.

    Finite input. A signed infinite deficit marks a rejected design or a design without an
    active requirement. It has no distance from a limit, so it is an input error, not a
    ranked value.

    Zero designs. Shape ``(0, m)`` with ``m >= 1`` is valid. The result has an empty mask,
    ``design_count = 0``, ``largest_deficit = None``, and ``is_widened = True``, because
    zero designs are fewer than the minimum.

    Theory: a least-squares refit on the selected designs is a weighted fit with weight one
    inside the band and zero outside it, a *local fit*. It moves the predicted boundaries
    toward the true limits when the model class cannot follow the response far from them.
    A wide band admits far designs again. The minimum count keeps the refit well
    determined: a quadratic in three variables has 10 coefficients, so 20 designs give
    twice as many observations as coefficients. Every operation of the selection (absolute
    value, row maximum, stable sort, and maximum) is exact in floating point, so the
    outputs are exact functions of the inputs.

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
