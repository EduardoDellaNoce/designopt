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

from designopt.core.arrays import BoolArray, FloatArray, as_float_array
from designopt.core.validation import validate_integer

from .base import _binary_labels


@dataclass(frozen=True, slots=True)
class PlanarTrimmingOptions:
    """Validated settings used by planar, box, and hull removal proposals.

    These settings choose reference rows, displacement limits, and the proposal-count budget.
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
        See :func:`~designopt.sso.regions.planar.planar_trimming_candidates`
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
        Proposal-count budget, checked before reference arrays are built. None
        permits any proposal count.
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

        The method reads ``reference_designs``, ``trimming_slack``, ``maximum_candidates``,
        Boolean proposal flags, and optional tolerance. It normalizes the selector to a
        documented reference mode. Slack lies in [0, 1], a supplied candidate cap is
        positive, and a supplied tolerance is finite and nonnegative. These settings select
        proposals; construction does not evaluate their retained-region measures.

        Returns
        -------
        None
            No return value.
        """
        if not isinstance(self.reference_designs, str):
            raise TypeError("reference_designs must be str")
        mode = self.reference_designs.casefold().replace("_", "-")
        if mode not in {"all", "keep", "boundary", "boundary-center", "center"}:
            raise ValueError("reference_designs has an unsupported value")
        object.__setattr__(self, "reference_designs", mode)
        _validate_slack(self.trimming_slack)
        if self.maximum_candidates is not None:
            object.__setattr__(
                self,
                "maximum_candidates",
                validate_integer(self.maximum_candidates, "maximum_candidates", minimum=1),
            )
        for name in ("consider_only_keep_in_slack", "normalize_variables"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        if self.tolerance is not None and (
            isinstance(self.tolerance, bool)
            or not np.isfinite(self.tolerance)
            or self.tolerance < 0
        ):
            raise ValueError("tolerance must be finite and nonnegative or None")


@dataclass(frozen=True, slots=True)
class CornerTrimmingOptions:
    """Validated settings used by corner-removal proposals.

    These settings choose corner directions, displacement limits, and the orthant enumeration
    budget.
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
        If False, process one corner at a time with smaller coordinate workspace.
        If True, use sample-by-corner-by-coordinate temporary arrays.
        Both give the same masks and cuts and retain sample-by-corner distances and removal
        masks. The direct :func:`~designopt.sso.regions.corner.corner_removal_candidates`
        helper has the same default.
    maximum_candidates : int | None
        Optional orthant enumeration cap; None permits any candidate count.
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

        The method reads ``corners_to_test``, ``trimming_slack``, optional
        ``maximum_candidates``, and Boolean proposal flags. It normalizes the selector to all
        or away. Slack lies in [0, 1] and a supplied candidate cap is positive. The controls
        define which corner cuts to consider without changing membership evidence.

        Returns
        -------
        None
            No return value.
        """
        if not isinstance(self.corners_to_test, str):
            raise TypeError("corners_to_test must be str")
        mode = self.corners_to_test.casefold().replace("_", "-")
        if mode not in {"all", "away"}:
            raise ValueError("corners_to_test must be all or away")
        object.__setattr__(self, "corners_to_test", mode)
        _validate_slack(self.trimming_slack)
        if self.maximum_candidates is not None:
            object.__setattr__(
                self,
                "maximum_candidates",
                validate_integer(self.maximum_candidates, "maximum_candidates", minimum=1),
            )
        for name in (
            "consider_only_keep_in_slack",
            "normalize_variables",
            "use_vectorized_operations",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")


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
