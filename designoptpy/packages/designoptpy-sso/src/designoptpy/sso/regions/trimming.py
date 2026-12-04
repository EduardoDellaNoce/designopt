# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Settings of trimming proposals and the checks of proposal inputs.

Trimming cuts one sample, the target row, out of a candidate region. A trimming proposal
is one candidate cut and its removal mask: the Boolean column that marks the sample rows that the
cut removes. A region proposes several cuts for one target. Component trimming ranks the
proposals and applies the selected ones.

Preferred keep rows are the samples that a cut should retain. They guide the cut placement, but
they are not a guarantee. A proposal need not remove its target, and it can remove keep rows.
Inspect both in the removal mask before selecting a cut.

The anchor of each cut starts at the target. It then moves toward the nearest allowed evidence
on the retained side, and at most up to that evidence. The trimming slack is the fraction of
this displacement that the anchor does not move: zero moves the full distance, and one leaves
the anchor at the target. The cut boundary belongs to the region, so slack one retains the
target. Variable normalization divides each coordinate by a sample span, so that equal
fractions of each variable range have equal weight.

:class:`PlanarTrimmingOptions` configures planar cuts, and :class:`CornerTrimmingOptions`
configures corner cuts. :func:`~designoptpy.sso.regions.planar.planar_trimming_candidates` and
:func:`~designoptpy.sso.regions.corner.corner_removal_candidates` describe how each cut is built
and how many candidates each mode examines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.validation import validate_integer

from ..geometry_policy import GeometryUnavailableError
from .base import _binary_labels


@dataclass(frozen=True, slots=True)
class PlanarTrimmingOptions:
    """Settings of planar trimming proposals.

    Planar, bounding-box, and convex-hull regions store this record and pass it to
    :func:`~designoptpy.sso.regions.planar.planar_trimming_candidates`.

    Parameters
    ----------
    reference_designs : str, default="keep"
        Rows that set the cut normals. The centroid of the keep rows is always added.
        ``"all"``: every row except the target, keep rows or not. ``"keep"``: the keep rows.
        ``"boundary"`` and ``"boundary-center"``: one keep row at each coordinate minimum and
        maximum; the two modes select the same references. ``"center"``: only the centroid.
        Tradeoff: more references cost more work and can find a better cut.
        :func:`~designoptpy.sso.regions.planar.planar_trimming_candidates` gives the candidate
        count of each mode.
    trimming_slack : float, default=0.5
        Fraction in [0, 1] of the anchor displacement that is not applied.
    consider_only_keep_in_slack : bool, default=True
        True: only keep rows limit the anchor displacement. False: every retained-side row
        limits it, so the target itself can prevent its removal.
    normalize_variables : bool, default=True
        True divides each coordinate by the span of the keep rows; a zero span uses one.
        This can change the normals and the selected cut.
    tolerance : float | None, default=None
        Finite and nonnegative, in normalized projection units. A row whose projection beyond
        the target plane is at most this value can limit the anchor displacement. None selects
        the pairwise rounding allowance of the planar membership test. The tolerance selects
        the limiting rows, so it can change the anchors and the removal masks. The removal
        masks replay the membership test of the region on the resulting cuts.
    maximum_candidates : int | None, default=None
        Largest candidate count of one proposal call, at least 0. None sets no cap. The count
        is the number of references plus one for the centroid, before equal normals merge. A
        larger count raises :class:`~designoptpy.sso.geometry_policy.GeometryUnavailableError`
        with status ``work-limit`` before any distance work. A call without a keep row returns
        zero proposals before the check. Component trimming records the error as an
        incomplete search.

    Raises
    ------
    TypeError
        ``reference_designs`` is not text, a switch is not a Boolean, or
        ``maximum_candidates`` is neither None nor an integer (a Boolean is not an integer).
    ValueError
        ``reference_designs`` is unknown, ``trimming_slack`` is outside [0, 1], ``tolerance``
        is negative or not finite, or ``maximum_candidates`` is negative.
    """

    reference_designs: str = "keep"
    trimming_slack: float = 0.5
    consider_only_keep_in_slack: bool = True
    normalize_variables: bool = True
    tolerance: float | None = None
    maximum_candidates: int | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        mode = parse_choice(
            self.reference_designs,
            ("all", "keep", "boundary", "boundary-center", "center"),
            name="reference_designs",
        )
        object.__setattr__(self, "reference_designs", mode)
        _validate_slack(self.trimming_slack)
        for name in ("consider_only_keep_in_slack", "normalize_variables"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        if self.tolerance is not None and (
            isinstance(self.tolerance, bool)
            or not np.isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise ValueError("tolerance must be finite and nonnegative or None")
        _validate_candidate_cap(self)


@dataclass(frozen=True, slots=True)
class CornerTrimmingOptions:
    """Settings of corner trimming proposals.

    Corner-removal regions store this record and pass it to
    :func:`~designoptpy.sso.regions.corner.corner_removal_candidates`. A corner cut removes an
    open orthant: the set that extends from the anchor in one selected direction on every
    coordinate axis. An orientation is the choice of these directions.

    Parameters
    ----------
    corners_to_test : str, default="all"
        ``"all"`` tests all ``2**dimension`` orientations. ``"away"`` tests one orientation,
        away from the centroid of the keep rows. Tradeoff: ``"away"`` is cheaper, but it can
        miss an orientation with less keep-row loss.
        :func:`~designoptpy.sso.regions.corner.corner_removal_candidates` compares the modes.
    trimming_slack : float, default=0.5
        Fraction in [0, 1] of the anchor displacement that is not applied.
    consider_only_keep_in_slack : bool, default=True
        True: only keep rows limit the anchor displacement. False: every row outside the open
        orthant limits it too, so the target itself can prevent its removal.
    normalize_variables : bool, default=True
        True divides each coordinate by the span of all supplied rows; a zero span uses one.
        This can change the limiting faces and the selected cut.
    use_vectorized_operations : bool, default=False
        False loops over the coordinates and keeps a running maximum of the sample-by-corner
        distances. True builds sample-by-corner-by-coordinate temporary arrays, so its memory
        grows with the dimension too. Both give the same masks and cuts.
    maximum_candidates : int | None, default=None
        Largest orientation count of one proposal call, at least 0. None sets no cap. The
        count is ``2**dimension`` for ``"all"`` and one for ``"away"``. A larger count raises
        :class:`~designoptpy.sso.geometry_policy.GeometryUnavailableError` with status
        ``work-limit`` before the orientation table is built, so an exponential search is
        refused before allocation. For example, 1024 permits ``"all"`` through ten
        coordinates. A call without a keep row returns zero proposals before the check.
        Component trimming records the error as an incomplete search.

    Raises
    ------
    TypeError
        ``corners_to_test`` is not text, a switch is not a Boolean, or ``maximum_candidates``
        is neither None nor an integer (a Boolean is not an integer).
    ValueError
        ``corners_to_test`` is unknown, ``trimming_slack`` is outside [0, 1], or
        ``maximum_candidates`` is negative.
    """

    corners_to_test: str = "all"
    trimming_slack: float = 0.5
    consider_only_keep_in_slack: bool = True
    normalize_variables: bool = True
    use_vectorized_operations: bool = False
    maximum_candidates: int | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        mode = parse_choice(self.corners_to_test, ("all", "away"), name="corners_to_test")
        object.__setattr__(self, "corners_to_test", mode)
        _validate_slack(self.trimming_slack)
        for name in (
            "consider_only_keep_in_slack",
            "normalize_variables",
            "use_vectorized_operations",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        _validate_candidate_cap(self)


def _validate_candidate_cap(options: PlanarTrimmingOptions | CornerTrimmingOptions) -> None:
    """Check ``maximum_candidates`` and store it as a built-in integer.

    Raises
    ------
    TypeError
        The cap is neither None nor a Python or NumPy integer. A Boolean is not an integer.
    ValueError
        The cap is negative.
    """
    if options.maximum_candidates is not None:
        object.__setattr__(
            options,
            "maximum_candidates",
            validate_integer(options.maximum_candidates, "maximum_candidates", minimum=0),
        )


def _check_candidate_count(count: int, maximum_candidates: int | None, work: str) -> None:
    """Refuse a proposal call whose candidate count exceeds the optional cap.

    Parameters
    ----------
    count : int
        Nonnegative number of planar candidates or corner orientations that the call examines.
    maximum_candidates : int | None
        Validated nonnegative cap, or None for no cap.
    work : str
        Start of the error message, which names the count, such as
        ``"corner trimming needs 2**3 orientations"``. The caller formats the count, so an
        exponential count can use power notation.

    Raises
    ------
    GeometryUnavailableError
        ``count`` exceeds ``maximum_candidates`` (status ``work-limit``). This is a work
        limit, not a :class:`~designoptpy.sso.regions.base.TrimmingGeometryUnavailableError`.

    Notes
    -----
    Python refuses the decimal text of an integer above its digit limit (4300 digits by
    default) with a ``ValueError``. The message then names such a cap by its bit length, so
    every cap failure gives the work-limit error.
    """
    if maximum_candidates is not None and count > maximum_candidates:
        try:
            cap_text = f"={maximum_candidates}"
        except ValueError:
            cap_text = f" (an integer of {maximum_candidates.bit_length()} bits)"
        raise GeometryUnavailableError(
            f"{work}, above maximum_candidates{cap_text}", status="work-limit"
        )


def _validate_slack(value: float) -> None:
    """Require a trimming slack in [0, 1].

    Raises
    ------
    ValueError
        ``value`` is a Boolean, not finite, or outside [0, 1].
    """
    if isinstance(value, bool) or not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("trimming_slack must lie in [0, 1]")


def _proposal_inputs(
    samples: ArrayLike, remove_index: int, is_keep: ArrayLike
) -> tuple[FloatArray, BoolArray]:
    """Validate the rows, target row, and keep mask of one trimming proposal.

    Parameters
    ----------
    samples : array_like
        Nonempty finite matrix with one sample per row.
    remove_index : int
        Zero-based index of the target row.
    is_keep : array_like
        One binary entry per row. All entries can be false; the proposal functions then
        return zero proposals.

    Returns
    -------
    tuple[FloatArray, BoolArray]
        The ``float64`` sample matrix and the Boolean keep mask.

    Raises
    ------
    TypeError
        The target index is not an integer.
    ValueError
        The rows, the keep mask, or the target index is invalid.
    """
    points = as_float_array(samples, name="samples", ndim=2)
    keep = _binary_labels(is_keep, points.shape[0], "is_keep")
    if points.shape[0] == 0 or np.any(~np.isfinite(points)):
        raise ValueError("samples must be a nonempty finite matrix")
    remove_index = validate_integer(remove_index, "remove_index", minimum=0)
    if remove_index >= points.shape[0]:
        raise ValueError("remove_index is outside the sample rows")
    return points, keep
