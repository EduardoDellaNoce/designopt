# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Store read-only trimming proposal settings and validate proposal inputs.

Region objects store these settings. The planar and corner region modules use them to construct
sample-based cut proposals. Each proposal returns one geometry description and one removal-mask
column. Rows identify affected samples.
Component coordinators rank the resulting candidates.
A proposal need not remove its target or preserve every preferred keep row.
Inspect target removal and preferred-row loss before selecting a cut.
The proposal functions validate their keyword settings by constructing these records.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import BoolArray, FloatArray, as_float_array
from designoptpy.core.validation import validate_integer

from ..geometry_policy import GeometryUnavailableError
from .base import _binary_labels


@dataclass(frozen=True, slots=True)
class PlanarTrimmingOptions:
    """Validated settings used by planar, box, and hull removal proposals.

    These settings choose reference rows and displacement limits.
    Each reference direction can define a different retained half-space.
    The keep labels supply preferred evidence, not a guarantee that every row survives.
    Inspect the returned removal masks before selecting a proposal.

    Parameters
    ----------
    reference_designs : str
        ``all`` uses every row except the target, including nonkeep rows.
        ``keep`` uses preferred keep rows, the default. ``boundary`` and
        ``boundary-center`` use kept coordinate extrema. ``center`` uses only
        their centroid. Every mode appends that centroid, so the two boundary
        spellings currently select the same references.
        See :func:`~designoptpy.sso.regions.planar.planar_trimming_candidates`
        for candidate-count bounds.
    trimming_slack : float
        Fraction in [0, 1], default 0.5. Zero reaches the nearest allowed
        retained-side projection; 0.5 uses half that displacement; one leaves
        the anchor at the target, which the inclusive plane retains.
    consider_only_keep_in_slack : bool
        If true, only preferred keep rows limit displacement, default true.
        If false, other rows, including the target, can prevent its removal.
    normalize_variables : bool
        If true, scale by kept-row spans, default true. Equal fractions of
        nonzero variable ranges then have equal weight. A zero span uses
        physical scale one. This can change normals and selected geometry.
    tolerance : float | None
        Nonnegative proposal tolerance in normalized projection units. Rows whose projection
        beyond the target plane is at most this value may limit the anchor displacement.
        None selects the pairwise rounding allowance of the planar membership test. The
        tolerance selects references only; it does not move anchors or change removal masks,
        which replay the membership test of the region.
    maximum_candidates : int | None
        Optional cap on the candidate count of one proposal call, default ``None`` (no cap).
        The count is the number of reference rows that ``reference_designs`` selects, plus
        one for the keep centroid, before equal normals merge: ``n - 1`` for ``all``, the keep
        count for ``keep``, the distinct kept rows at a coordinate minimum or maximum for the
        boundary modes, and zero for ``center``. A call without a keep row returns zero
        proposals before the check. A count above the cap raises
        :class:`~designoptpy.sso.geometry_policy.GeometryUnavailableError` with status
        ``work-limit`` before any distance work. Zero is valid and rejects every call that
        reaches the check. Component trimming records the error as an incomplete search.
    """

    reference_designs: str = "keep"
    trimming_slack: float = 0.5
    consider_only_keep_in_slack: bool = True
    normalize_variables: bool = True
    tolerance: float | None = None
    maximum_candidates: int | None = None

    def __post_init__(self) -> None:
        """Normalize the reference selector and reject invalid proposal settings.

        No call-time inputs.

        The method reads ``reference_designs``, ``trimming_slack``, Boolean proposal flags,
        optional tolerance, and the optional candidate cap. It normalizes the selector to a
        documented reference mode. Slack lies in [0, 1], a supplied tolerance is finite and
        nonnegative, and a supplied cap is a nonnegative integer. These settings select
        proposals; construction does not evaluate their retained-region measures.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            ``reference_designs`` is not text, a switch is not Boolean, or
            ``maximum_candidates`` is neither ``None`` nor an integer (a Boolean is not an
            integer).
        ValueError
            The selector is unknown, the slack is outside ``[0, 1]``, the tolerance is
            negative or not finite, or ``maximum_candidates`` is negative.
        """
        if not isinstance(self.reference_designs, str):
            raise TypeError("reference_designs must be str")
        mode = self.reference_designs.casefold().replace("_", "-")
        if mode not in {"all", "keep", "boundary", "boundary-center", "center"}:
            raise ValueError("reference_designs has an unsupported value")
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
    """Validated settings used by corner-removal proposals.

    These settings choose corner directions and displacement limits.
    An orthant extends from an anchor in one selected direction on every coordinate axis.
    The centroid is the coordinate-wise mean of the kept samples.

    Parameters
    ----------
    corners_to_test : str
        ``all`` tests ``2**dimension`` orientations, the default. ``away`` tests
        one orientation selected from the target and kept centroid. The cheaper
        restricted search can miss an alternative with less preferred-row loss.
    trimming_slack : float
        Fraction in [0, 1], default 0.5. Zero reaches each allowed limiting face
        or sample bound; 0.5 uses half that displacement; one leaves the anchor
        at the target, which the open corner retains.
    consider_only_keep_in_slack : bool
        If true, only preferred keep rows limit displacement, default true.
        If false, other rows, including the target, can prevent its removal.
    normalize_variables : bool
        If true, scale by all supplied spans, default true. Equal fractions of
        nonzero variable ranges then have equal weight when selecting limiting
        faces. A zero span uses working scale one. Geometry can change.
    use_vectorized_operations : bool, default=False
        If False, loop over the coordinates and keep a running maximum of the
        sample-by-corner distances, so no temporary array has a coordinate axis.
        If True, use sample-by-corner-by-coordinate temporary arrays.
        Both give the same masks and cuts and retain sample-by-corner distances and removal
        masks. The direct :func:`~designoptpy.sso.regions.corner.corner_removal_candidates`
        helper has the same default.
    maximum_candidates : int | None
        Optional cap on the orientation count of one proposal call, default ``None`` (no
        cap). The count is ``2**dimension`` for ``all`` and one for ``away``. A call without a
        keep row returns zero proposals before the check. A count above the cap raises
        :class:`~designoptpy.sso.geometry_policy.GeometryUnavailableError` with status
        ``work-limit`` before the orientation table is built, so an exponential enumeration
        can be refused before allocation. Zero is valid and rejects every call that reaches
        the check. For example, a cap of 1024 permits the complete search through ten
        coordinates. Component trimming records the error as an incomplete search.
    """

    corners_to_test: str = "all"
    trimming_slack: float = 0.5
    consider_only_keep_in_slack: bool = True
    normalize_variables: bool = True
    use_vectorized_operations: bool = False
    maximum_candidates: int | None = None

    def __post_init__(self) -> None:
        """Normalize the corner selector and reject invalid proposal settings.

        No call-time inputs.

        The method reads ``corners_to_test``, ``trimming_slack``, Boolean proposal flags, and
        the optional orientation cap. It normalizes the selector to all or away. Slack lies in
        [0, 1], and a supplied cap is a nonnegative integer. The controls define which corner
        cuts to consider without changing membership evidence.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            ``corners_to_test`` is not text, a switch is not Boolean, or
            ``maximum_candidates`` is neither ``None`` nor an integer (a Boolean is not an
            integer).
        ValueError
            The selector is unknown, the slack is outside ``[0, 1]``, or
            ``maximum_candidates`` is negative.
        """
        if not isinstance(self.corners_to_test, str):
            raise TypeError("corners_to_test must be str")
        mode = self.corners_to_test.casefold().replace("_", "-")
        if mode not in {"all", "away"}:
            raise ValueError("corners_to_test must be all or away")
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
    """Check the optional proposal candidate cap and store it as a built-in integer.

    Parameters
    ----------
    options : PlanarTrimmingOptions or CornerTrimmingOptions
        Record whose ``maximum_candidates`` field is checked and normalized in place.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    TypeError
        ``maximum_candidates`` is neither ``None`` nor a Python or NumPy integer. A Boolean is
        not an integer.
    ValueError
        ``maximum_candidates`` is a negative integer.
    """
    if options.maximum_candidates is not None:
        object.__setattr__(
            options,
            "maximum_candidates",
            validate_integer(options.maximum_candidates, "maximum_candidates", minimum=0),
        )


def _check_candidate_count(count: int, maximum_candidates: int | None, work: str) -> None:
    """Refuse a proposal call whose enumeration exceeds the optional candidate cap.

    Parameters
    ----------
    count : int
        Nonnegative number of candidates (planar references) or orientations (corners) that
        the call would examine.
    maximum_candidates : int or None
        Validated nonnegative cap, or ``None`` for no cap.
    work : str
        Start of the error message that names the count, such as
        ``"planar trimming needs 4 candidates"`` or ``"corner trimming needs 2**3 orientations"``.
        The caller formats the count, so an exponential count can use power notation. The
        message ends with the cap, such as ``", above maximum_candidates=3"``.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    GeometryUnavailableError
        ``count`` exceeds ``maximum_candidates`` (status ``work-limit``). This is a work limit,
        not a :class:`~designoptpy.sso.regions.base.TrimmingGeometryUnavailableError`.

    Notes
    -----
    Python refuses the decimal text of an integer above its digit limit (4300 digits by
    default) with a ``ValueError``. A cap that large is named by its bit length instead, so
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
    """Require a finite real interpolation fraction in the closed unit interval.

    Parameters
    ----------
    value : float
        Trimming slack. Zero moves the cut fully toward the nearest allowed kept-side limit,
        and one leaves the cut at the removed target; see ``trimming_slack`` in the options.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    ValueError
        If ``value`` is a Boolean, not finite, or outside ``[0, 1]``.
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
        One binary entry per row. All entries may be false; the proposal functions then
        return zero proposals.

    Returns
    -------
    tuple of numpy.ndarray and numpy.ndarray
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
