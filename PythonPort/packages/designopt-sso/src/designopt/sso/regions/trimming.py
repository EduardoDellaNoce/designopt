"""Construct sample-based cuts with read-only proposal settings.

Each proposal returns one geometry description and one removal-mask column. Rows identify affected
samples.
Region objects store the proposal settings. Component coordinators rank the resulting candidates.
Planar and corner cuts use retained sample geometry to position proposed boundaries.
Removal masks report affected sample rows before the coordinator chooses a proposal.
A proposal need not remove its target or preserve every preferred keep row.
Inspect target removal and preferred-row loss before selecting a cut.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from designopt.core.arrays import BoolArray, FloatArray, as_float_array

from ._planar_geometry import _weighted_terms, unit_directions
from .base import TrimmingGeometryUnavailableError, _binary_labels

if TYPE_CHECKING:
    from .corner import CornerCut
    from .planar import PlanarCut


@dataclass(frozen=True, slots=True)
class TrimmingWorkPlan:
    """Check proposal dimensions and peak array allocation estimates before constructing proposals.

    Attributes
    ----------
    sample_rows, dimension, proposal_columns : int
        Controlled input rows, variables and proposal count.
    peak_work_bytes : int
        Conservative owned peak bytes for directions, masks, distances and
        intermediate arrays. Input storage and caller configured function allocations are
        excluded. Scalar and vectorized corner engines have different peaks.
    """

    sample_rows: int
    dimension: int
    proposal_columns: int
    peak_work_bytes: int

    def __post_init__(self) -> None:
        """Require nonnegative integer dimensions and owned allocation estimates."""
        for name in ("sample_rows", "dimension", "proposal_columns", "peak_work_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

    @classmethod
    def for_corner(
        cls, rows: int, dimension: int, columns: int, vectorized: bool
    ) -> TrimmingWorkPlan:
        """Estimate corner arrays before constructing any combinations of corner directions.

        Parameters
        ----------
        rows, dimension, columns : int
            Nonnegative sample, variable and direction counts resolved by the executor.
        vectorized : bool
            Whether the owned distance tensor spans every proposal simultaneously.

        Returns
        -------
        TrimmingWorkPlan
            Conservative peak estimate using overflow-safe Python arithmetic.
        """
        for name, value in (("rows", rows), ("dimension", dimension), ("columns", columns)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(vectorized, bool):
            raise TypeError("vectorized must be bool")
        retained = rows * columns * 32 + columns * dimension * 65
        transient = rows * (columns if vectorized else 1) * dimension * 32
        return cls(rows, dimension, columns, retained + transient)

    @classmethod
    def for_planar(cls, rows: int, dimension: int, columns: int) -> TrimmingWorkPlan:
        """Estimate planar references, dense score columns and owned temporaries.

        Parameters
        ----------
        rows, dimension, columns : int
            Nonnegative validated sample, variable and reference counts.

        Returns
        -------
        TrimmingWorkPlan
            Conservative owned peak-array estimate; external allocations excluded.
        """
        for name, value in (("rows", rows), ("dimension", dimension), ("columns", columns)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        return cls(
            rows,
            dimension,
            columns,
            rows * columns * 40 + (12 * rows + 16 * columns) * dimension * 8,
        )

    def enforce(self, maximum_candidates: int | None, maximum_work_bytes: int | None) -> None:
        """Enforce the configured proposal-count and owned-byte caps.

        Parameters
        ----------
        maximum_candidates, maximum_work_bytes : int or None
            Optional positive caps in proposals and bytes, respectively.

        Raises
        ------
        ValueError
            Planned proposals or owned peak bytes exceed a configured cap.
        """
        if maximum_candidates is not None and self.proposal_columns > maximum_candidates:
            raise ValueError("trimming proposals exceed maximum_candidates")
        if maximum_work_bytes is not None and self.peak_work_bytes > maximum_work_bytes:
            raise ValueError("trimming proposals exceed maximum_work_bytes")


@dataclass(frozen=True, slots=True)
class PlanarTrimmingOptions:
    """Validated settings used by planar, box, and hull removal proposals.

    These settings choose reference rows, displacement limits, and work admission.
    Each reference direction can define a different retained half-space.
    Keep labels supply preferred evidence, not a guarantee that every row survives.
    Inspect the returned removal masks before selecting a proposal.

    Parameters
    ----------
    reference_designs : str
        ``all`` uses every row except the target, including nonkeep rows.
        ``keep`` uses preferred keep rows, the default. ``boundary`` and
        ``boundary-center`` use kept coordinate extrema. ``center`` uses only
        their centroid. Every mode appends that centroid, so the two boundary
        spellings currently select the same references.
        See :func:`planar_trimming_candidates` for candidate-count bounds.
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
        Nonnegative distance offset; None selects a scale-aware offset.
    maximum_candidates, maximum_work_bytes : int | None
        Proposal-count and conservative owned-array byte caps. None retains
        unrestricted planar proposal generation.
    """

    reference_designs: str = "keep"
    trimming_slack: float = 0.5
    consider_only_keep_in_slack: bool = True
    normalize_variables: bool = True
    tolerance: float | None = None
    maximum_candidates: int | None = None
    maximum_work_bytes: int | None = None

    def __post_init__(self) -> None:
        """Normalize the reference selector and reject invalid proposal settings."""
        if not isinstance(self.reference_designs, str):
            raise TypeError("reference_designs must be str")
        mode = self.reference_designs.casefold().replace("_", "-")
        if mode not in {"all", "keep", "boundary", "boundary-center", "center"}:
            raise ValueError("reference_designs has an unsupported value")
        object.__setattr__(self, "reference_designs", mode)
        _validate_slack(self.trimming_slack)
        for name in ("maximum_candidates", "maximum_work_bytes"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer or None")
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

    These settings choose corner directions, displacement limits, and array admission.
    An orthant extends from an anchor in one selected direction on every coordinate axis.
    The centroid is the coordinate-wise mean of the kept samples. A mebibyte (MiB) is 1,048,576
    bytes.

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
        Both retain sample-by-corner distances and removal masks.
        The direct :func:`corner_removal_candidates` helper separately defaults to True.
    maximum_candidates : int | None
        Optional orthant enumeration cap; None permits any candidate count.
    maximum_work_bytes : int | None
        Estimated work-array allocation cap; default 256 MiB, None removes it.
    """

    corners_to_test: str = "all"
    trimming_slack: float = 0.5
    consider_only_keep_in_slack: bool = True
    normalize_variables: bool = True
    use_vectorized_operations: bool = False
    maximum_candidates: int | None = None
    maximum_work_bytes: int | None = 256 * 1024**2

    def __post_init__(self) -> None:
        """Normalize the corner selector and reject invalid proposal settings."""
        if not isinstance(self.corners_to_test, str):
            raise TypeError("corners_to_test must be str")
        mode = self.corners_to_test.casefold().replace("_", "-")
        if mode not in {"all", "away"}:
            raise ValueError("corners_to_test must be all or away")
        object.__setattr__(self, "corners_to_test", mode)
        _validate_slack(self.trimming_slack)
        for name in ("maximum_candidates", "maximum_work_bytes"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer or None")
        for name in (
            "consider_only_keep_in_slack",
            "normalize_variables",
            "use_vectorized_operations",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")


def _validate_slack(value: float) -> None:
    """Require a finite real interpolation fraction in the closed unit interval."""
    if isinstance(value, bool) or not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("trimming_slack must lie in [0, 1]")


def _trimming_frame(points: FloatArray) -> tuple[FloatArray, int]:
    """Return finite working coordinates and their common binary scale.

    Parameters
    ----------
    points : FloatArray
        Finite sample-major physical coordinates.

    Returns
    -------
    tuple of numpy.ndarray and int
        Working points and exponent E, with physical points equal to work * 2**E.
        Ordinary coordinates retain E=0.

    Raises
    ------
    TrimmingGeometryUnavailableError
        A common rescaling would lose a nonzero coordinate.

    A power-of-two rescaling preserves directions and anchor interpolation.
    Use it only when spans or mean accumulation can overflow. This keeps the
    scientific normalization choices separate from numerical representation.
    """
    maximum = float(np.max(np.abs(points)))
    with np.errstate(over="ignore"):
        widths = np.max(points, axis=0) - np.min(points, axis=0)
    if np.all(np.isfinite(widths)) and maximum <= np.finfo(float).max / points.shape[0]:
        return points, 0
    exponent = int(np.frexp(maximum)[1])
    working = np.ldexp(points, -exponent)
    if np.any((points != 0.0) & (working == 0.0)):
        raise TrimmingGeometryUnavailableError("trimming coordinates lose finite information")
    return working, exponent


def planar_cut_candidates(
    remove: object,
    keep: object,
    *,
    slack: float = 0.5,
) -> tuple[PlanarCut, ...]:
    """Construct separating planes from a rejected point toward retained references.

    Parameters
    ----------
    remove : object
        One finite rejected vector with shape ``(dimension,)``.
    keep : object
        Finite retained reference matrix with shape ``(n_keep, dimension)``.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[PlanarCut, ...]
        Candidate separating half-spaces. Costs are assigned independently by
        the configured cut-ranking strategy.

    Raises
    ------
    TrimmingGeometryUnavailableError
        A common coordinate scale cannot preserve nonzero finite input values.

    Notes
    -----
    Wide coordinates use a common power-of-two scale before differences and
    means. The normal-to-scale ratio preserves the physical half-space.
    Each retained row and the retained centroid define a direction from the rejected point.
    The anchor interpolates along that direction. A proposal can exclude other retained rows;
    selection must examine the resulting geometry.
    """

    from .planar import PlanarCut

    rejected = as_float_array(remove, name="remove")
    retained = as_float_array(keep, name="keep")
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if not 0 <= slack <= 1:
        raise ValueError("slack must lie in [0, 1]")
    if retained.shape[0] == 0:
        return ()
    frame, coordinate_exponent = _trimming_frame(np.vstack((rejected[None, :], retained)))
    rejected, retained = frame[0], frame[1:]
    center = np.mean(retained, axis=0)
    references = np.vstack((retained, center[None, :]))
    scale = np.ptp(retained, axis=0)
    scale = np.where(scale != 0, scale, np.ldexp(1.0, -coordinate_exponent))
    cuts: list[PlanarCut] = []
    for reference in references:
        normal = reference - rejected
        if not np.any(normal != 0):
            continue
        anchor = np.ldexp(rejected * slack + reference * (1 - slack), coordinate_exponent)
        cuts.append(PlanarCut(anchor, normal, scale))
    return tuple(cuts)


def corner_cut_candidates(
    remove: object,
    keep: object,
    *,
    away_only: bool = True,
    slack: float = 0.5,
) -> tuple[CornerCut, ...]:
    """Construct open corner cuts anchored between the rejected point and kept centroid.

    An orthant extends from its anchor in one selected direction on every coordinate axis.

    Parameters
    ----------
    remove : object
        One finite rejected vector with shape ``(dimension,)``.
    keep : object
        Finite retained reference matrix with shape ``(n_keep, dimension)``.
    away_only : bool
        If true, generate only the corner directed away from the retained-row
        centroid; otherwise enumerate every orthant direction.
    slack : float
        Interpolation fraction between rejected and retained boundary evidence.

    Returns
    -------
    tuple[CornerCut, ...]
        Candidate removed orthants. Costs are assigned independently by the
        configured cut-ranking strategy.

    Raises
    ------
    TrimmingGeometryUnavailableError
        A common coordinate scale cannot preserve nonzero finite input values.

    Notes
    -----
    Wide coordinates use a common power-of-two scale before the centroid and
    anchor interpolation. The resulting physical anchor keeps the same slack.
    Direction flags select the removed open orthant. Its boundary remains included.
    """

    from .corner import CornerCut

    rejected = as_float_array(remove, name="remove")
    retained = as_float_array(keep, name="keep")
    if rejected.ndim != 1 or retained.ndim != 2 or retained.shape[1] != rejected.size:
        raise ValueError("remove/keep dimensions differ")
    if retained.shape[0] == 0:
        return ()
    frame, coordinate_exponent = _trimming_frame(np.vstack((rejected[None, :], retained)))
    rejected, retained = frame[0], frame[1:]
    center = np.mean(retained, axis=0)
    anchor = np.ldexp(rejected * slack + center * (1 - slack), coordinate_exponent)
    directions: tuple[BoolArray, ...]
    if away_only:
        directions = (rejected >= center,)
    else:
        from .corner import all_corner_directions

        directions = all_corner_directions(rejected.size)
    return tuple(CornerCut(anchor, direction) for direction in directions)


def planar_trimming_candidates(
    samples: object,
    remove_index: int,
    is_keep: object,
    *,
    reference_designs: str = "keep",
    trimming_slack: float = 0.5,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    tolerance: float | None = None,
    maximum_candidates: int | None = None,
    maximum_work_bytes: int | None = None,
) -> tuple[BoolArray, tuple[PlanarCut, ...]]:
    """Construct planar removal masks and cuts from labeled samples.

    Parameters
    ----------
    samples : object
        Values with samples on the first axis.
    remove_index : int
        Zero-based index of the target row proposed for removal. Removal is
        not guaranteed; inspect its entries in the returned mask.
    is_keep : object
        One Boolean entry per sample. True identifies preferred keep evidence,
        not a guarantee of survival under every proposed cut.
    reference_designs : str
        ``all`` uses all n rows except the target. ``keep``, the default, uses
        preferred keep rows. ``boundary`` and ``boundary-center`` use kept
        coordinate minima/maxima. ``center`` uses only their centroid, the
        coordinate-wise mean. Every mode appends that centroid. See the table
        below for candidate counts and search breadth.
    trimming_slack : float
        Fraction in [0, 1], default 0.5. Zero uses the full allowed displacement
        to limiting retained-side evidence; 0.5 uses half; one leaves the anchor
        at the target. This is not interpolation to the centroid.
    consider_only_keep_in_slack : bool
        If true, only preferred keep rows limit plane displacement, default
        true. Otherwise every retained-side row may limit it. The target itself
        can then limit displacement and remain retained.
    normalize_variables : bool
        If true, divide planar distances by the retained rows' per-variable
        spans before constructing and positioning the cuts, default true.
        Equal fractions of nonzero ranges receive equal weight. This can change
        normals, ranking, and retained geometry. A zero span uses physical scale
        one; normalization is a scientific weighting choice as well as scaling.
    tolerance : float | None
        Nonnegative numerical tolerance. If ``None``, use a default based on the numeric scale.

    maximum_candidates, maximum_work_bytes : int | None
        Optional proposal-count and owned peak-array byte caps, checked before
        generating reference arrays. None retains the current unrestricted default.

    Returns
    -------
    tuple[BoolArray, tuple[PlanarCut, ...]]
        Removal matrix with shape ``(n_samples, n_cuts)`` and aligned planar cuts.
        True marks a removed sample, whether preferred keep evidence or the
        target. Inspect target removal and preferred-row loss for each column.
        Coincident references can produce zero columns without an arithmetic failure.

    Raises
    ------
    TrimmingGeometryUnavailableError
        Finite arithmetic cannot preserve proposal coordinates or directions.
    ValueError
        Samples, settings, or planned work exceed their input requirements.

    Notes
    -----
    A common binary scale prevents overflow in wide coordinate differences and
    means. Binary factors then form normalized directions and slack distances.
    This representation preserves the selected variable normalization and
    reference policy. Unavailable arithmetic cannot mean an empty proposal.
    Normals point from the target toward reference rows. For each normal,
    limiting evidence supplies the nearest allowed retained-side projection,
    with the configured distance offset. Anchor displacement is that allowed
    distance times ``1 - trimming_slack``. If no limiting projection is
    available, displacement is zero. Slack one leaves the target on the plane;
    inclusive planar membership retains it. Other allowed evidence can also
    prevent target removal. Positive projected deficits mark removal.

    The reference modes have these candidate-count upper bounds. Here n is the
    sample count, k is the preferred keep count, and d is the dimension.

    ================= ============================== =====================
    Mode              References before centroid     Candidate upper bound
    ================= ============================== =====================
    all               Every row except target        n
    keep              Preferred keep rows            k + 1
    boundary          Kept coordinate extrema        min(2*d, k) + 1
    boundary-center   Kept coordinate extrema        min(2*d, k) + 1
    center            None                           1
    ================= ============================== =====================

    Coordinate extrema select one row attaining each kept minimum or maximum.
    They do not enumerate a complete geometric boundary. The centroid is always
    appended, so both boundary spellings currently use the same evidence.
    Coincident references can reduce the actual count. More references require
    more sample-by-proposal comparisons and can reveal a different retained
    half-space. Restricted modes save work but can miss useful cuts. Even all
    examines only these sample-derived directions, not every possible plane.
    """

    from .planar import PlanarCut

    points = as_float_array(samples, name="samples", ndim=2)
    keep = _binary_labels(is_keep, points.shape[0], "is_keep")
    if points.ndim != 2 or points.shape[0] == 0 or np.any(~np.isfinite(points)):
        raise ValueError("samples must be a nonempty finite matrix")
    if keep.shape != (points.shape[0],) or not np.any(keep):
        raise ValueError("is_keep must select at least one sample")
    if (
        not isinstance(remove_index, int)
        or isinstance(remove_index, bool)
        or remove_index < 0
        or remove_index >= points.shape[0]
    ):
        raise ValueError("remove_index is outside the sample rows")
    if not 0 <= trimming_slack <= 1:
        raise ValueError("trimming_slack must lie in [0, 1]")
    if not isinstance(consider_only_keep_in_slack, bool) or not isinstance(
        normalize_variables, bool
    ):
        raise TypeError("slack and normalization switches must be bool")

    settings = PlanarTrimmingOptions(
        reference_designs,
        trimming_slack,
        consider_only_keep_in_slack,
        normalize_variables,
        tolerance,
        maximum_candidates,
        maximum_work_bytes,
    )
    mode = settings.reference_designs
    reference_count = (
        points.shape[0] - 1
        if mode == "all"
        else int(np.count_nonzero(keep))
        if mode == "keep"
        else min(2 * points.shape[1], int(np.count_nonzero(keep)))
        if mode in {"boundary", "boundary-center"}
        else 0
    ) + 1
    plan = TrimmingWorkPlan.for_planar(points.shape[0], points.shape[1], reference_count)
    plan.enforce(maximum_candidates, maximum_work_bytes)
    points, coordinate_exponent = _trimming_frame(points)
    retained = points[keep]
    scale = np.ptp(retained, axis=0) if normalize_variables else np.ones(points.shape[1])
    zero_scale = np.ldexp(1.0, -coordinate_exponent) if normalize_variables else 1.0
    scale = np.where(scale != 0, scale, zero_scale)
    mode = reference_designs.casefold().replace("_", "-")
    if mode == "all":
        references = np.delete(points, remove_index, axis=0)
    elif mode == "keep":
        references = retained
    elif mode in {"boundary", "boundary-center"}:
        boundary = np.unique(
            np.concatenate((np.argmin(retained, axis=0), np.argmax(retained, axis=0)))
        )
        references = retained[boundary]
    elif mode == "center":
        references = np.empty((0, points.shape[1]))
    else:
        raise ValueError(
            "reference_designs must be all, keep, boundary, boundary-center, or center"
        )
    references = np.vstack((references, np.mean(retained, axis=0)))
    remove = points[remove_index]
    terms, _ = _weighted_terms(
        references, np.broadcast_to(remove, references.shape), np.ones(remove.size), scale
    )
    normals = unit_directions(terms[np.any(terms != 0.0, axis=1)])
    if points.shape[1] == 1:
        normals = np.unique(np.sign(normals), axis=0)
    if normals.shape[0] == 0:
        return np.empty((points.shape[0], 0), dtype=bool), ()

    terms, exponents = _weighted_terms(
        np.broadcast_to(remove, points.shape), points, np.ones(remove.size), scale
    )
    projection_exponent = int(np.max(exponents))
    distance = np.ldexp(terms, exponents[:, None] - projection_exponent)
    dot_product = distance @ normals.T
    if tolerance is None:
        maximum = float(np.max(np.abs(distance))) if distance.size else 0.0
        offset = 10 * abs(float(np.spacing(maximum)))
    else:
        offset = float(tolerance)
        if not np.isfinite(offset):
            raise ValueError("tolerance must be finite or None")
        # Unnormalized working distances carry the common coordinate scale.
        with np.errstate(over="ignore", under="ignore"):
            offset = float(
                np.ldexp(
                    offset,
                    -projection_exponent - (coordinate_exponent if not normalize_variables else 0),
                )
            )
    dot_product -= offset
    anchors = np.broadcast_to(remove, (normals.shape[0], remove.size)).copy()
    if trimming_slack < 1:
        allowed = dot_product <= 0
        if consider_only_keep_in_slack:
            allowed &= keep[:, None]
        allowed_distance = np.where(allowed, -dot_product, np.inf)
        slack_per_plane = np.min(allowed_distance, axis=0)
        slack_per_plane = np.where(np.isfinite(slack_per_plane), slack_per_plane, 0.0)
        displacement = (1 - trimming_slack) * slack_per_plane
        dot_product += displacement
        # Form the displacement through binary factors before applying its
        # exponent. A large projection can multiply a small coordinate scale.
        a, a_exp = np.frexp(normals)
        b, b_exp = np.frexp(scale)
        c, c_exp = np.frexp(displacement[:, None])
        with np.errstate(over="ignore", under="ignore"):
            shift = np.ldexp(a * b * c, a_exp + b_exp + c_exp + projection_exponent)
            anchors += shift
    with np.errstate(over="ignore", under="ignore"):
        anchors = np.ldexp(anchors, coordinate_exponent)
        physical_normals = (
            np.ldexp(normals, -coordinate_exponent) if normalize_variables else normals
        )
    if np.any(~np.isfinite(anchors)) or np.any((normals != 0.0) & (physical_normals == 0.0)):
        raise TrimmingGeometryUnavailableError("planar trimming arithmetic is unavailable")
    cuts = tuple(
        PlanarCut(anchor, normal, scale)
        for anchor, normal in zip(anchors, physical_normals, strict=True)
    )
    # Physical normals and working scales encode the original physical plane.
    return np.asarray(dot_product > 0, dtype=bool), cuts


def corner_removal_candidates(
    samples: object,
    remove_index: int,
    is_keep: object,
    *,
    corners_to_test: str = "all",
    trimming_slack: float = 0.5,
    consider_only_keep_in_slack: bool = True,
    normalize_variables: bool = True,
    use_vectorized_operations: bool = True,
    maximum_candidates: int | None = None,
    maximum_work_bytes: int | None = 256 * 1024**2,
) -> tuple[BoolArray, tuple[CornerCut, ...]]:
    """Construct corner-removal masks and cuts from labeled samples.

    An orthant extends from its anchor in one selected direction on every coordinate axis.
    Vectorized operations calculate many candidate distances together as arrays. A mebibyte (MiB) is
    1,048,576 bytes.

    Parameters
    ----------
    samples : object
        Values with samples on the first axis.
    remove_index : int
        Zero-based index of the target row proposed for removal. Removal is
        not guaranteed; inspect its entries in the returned mask.
    is_keep : object
        One Boolean entry per sample. True identifies preferred keep evidence,
        not a guarantee of survival under every proposed cut.
    corners_to_test : str
        ``all`` tests ``2**dimension`` orientations, the default. ``away`` tests
        one orientation away from the kept centroid, the coordinate-wise mean.
        See the table below for the search and work tradeoff.
    trimming_slack : float
        Fraction in [0, 1], default 0.5. Zero uses the full allowed displacement
        on each limiting face, capped by sample bounds; 0.5 uses half. One
        leaves the anchor at the target. This is not centroid interpolation.
    consider_only_keep_in_slack : bool
        If true, only preferred keep rows limit corner displacement, default
        true. Otherwise every row outside the open corner may limit it. The
        target itself can then block displacement on a face and remain retained.
    normalize_variables : bool
        If true, divide corner distances by each variable's full sample span
        when determining limiting dimensions and slack, default true. Equal
        fractions of nonzero ranges receive equal weight. This can change
        limiting faces and retained geometry. A zero span uses working scale one.
    use_vectorized_operations : bool, default=True
        If True, use arrays with axes (samples, corners, coordinates). Coordinate workspace
        grows as their product. If False, process one corner at a time.
        Both retain sample-by-corner distances and masks. This direct helper defaults
        to True; :class:`CornerTrimmingOptions` and corner regions default to False.
    maximum_candidates : int | None
        Optional orthant enumeration cap; None permits any candidate count.
    maximum_work_bytes : int | None
        Estimated work-array cap in bytes; default 256 MiB, None removes it.

    Returns
    -------
    tuple[BoolArray, tuple[CornerCut, ...]]
        Removal matrix with shape ``(n_samples, n_cuts)`` and aligned corner cuts.
        True marks a removed sample. Inspect target removal and preferred-row
        loss for each column; neither outcome is guaranteed by the input labels.

    Raises
    ------
    TrimmingGeometryUnavailableError
        Finite arithmetic cannot preserve proposal coordinates or anchors.
    ValueError
        Samples, settings, or planned work exceed their input requirements.

    Notes
    -----
    A common binary scale prevents overflow before calculating distances and
    slack. It preserves the selected corner search and normalization policy.
    Unavailable arithmetic cannot mean an ordinary proposal that removes no rows.
    Each sample's largest signed coordinate distance identifies its limiting
    face. For each axis, choose the nearest allowed evidence on that limiting
    face, capped by the corresponding full-sample bound. Move the anchor by
    that displacement times ``1 - trimming_slack``. Thus zero uses the full
    allowance and 0.5 uses half; neither means centroid interpolation.
    Slack one leaves the target at the anchor. Strict corner inequalities retain
    that target and every boundary face. Other allowed evidence can also prevent
    target removal. Preferred keep labels guide placement without certifying
    that every preferred row survives.

    ======= ================================== =====================
    Mode    Orientations                       Candidate count
    ======= ================================== =====================
    all     Every Boolean direction            2**dimension
    away    One direction away from centroid   1
    ======= ================================== =====================

    All exhausts orientations for this anchor construction, not every possible
    corner placement. Its count grows exponentially with dimension. Away saves
    distance work and memory but can miss an orientation with a better retained
    region or less preferred-row loss. Resource caps apply before enumeration.
    """

    from .corner import CornerCut

    points = as_float_array(samples, name="samples", ndim=2)
    keep = _binary_labels(is_keep, points.shape[0], "is_keep")
    if points.ndim != 2 or points.shape[0] == 0 or np.any(~np.isfinite(points)):
        raise ValueError("samples must be a nonempty finite matrix")
    if keep.shape != (points.shape[0],) or not np.any(keep):
        raise ValueError("is_keep must select at least one sample")
    if (
        not isinstance(remove_index, int)
        or isinstance(remove_index, bool)
        or remove_index < 0
        or remove_index >= points.shape[0]
    ):
        raise ValueError("remove_index is outside the sample rows")
    if not 0 <= trimming_slack <= 1:
        raise ValueError("trimming_slack must lie in [0, 1]")
    if not all(
        isinstance(value, bool)
        for value in (
            consider_only_keep_in_slack,
            normalize_variables,
            use_vectorized_operations,
        )
    ):
        raise TypeError("corner trimming switches must be bool")

    for name, value in (
        ("maximum_candidates", maximum_candidates),
        ("maximum_work_bytes", maximum_work_bytes),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer or None")
    mode = corners_to_test.casefold().replace("_", "-")
    if mode not in {"all", "away"}:
        raise ValueError("corners_to_test must be all or away")
    candidate_count = 2 ** points.shape[1] if mode == "all" else 1
    plan = TrimmingWorkPlan.for_corner(
        points.shape[0], points.shape[1], candidate_count, use_vectorized_operations
    )
    plan.enforce(maximum_candidates, maximum_work_bytes)
    points, coordinate_exponent = _trimming_frame(points)
    remove = points[remove_index]
    if mode == "all":
        from .corner import all_corner_directions

        directions = np.asarray(all_corner_directions(points.shape[1]), dtype=bool)
    else:
        directions = (remove >= np.mean(points[keep], axis=0))[None, :]
    sign = np.where(directions, -1.0, 1.0)
    lower = np.min(points, axis=0)
    upper = np.max(points, axis=0)
    scale = upper - lower if normalize_variables else np.ones(points.shape[1])
    scale = np.where(scale != 0, scale, 1.0)
    anchors = np.broadcast_to(remove, directions.shape).copy()

    def distances(current_anchors: FloatArray) -> tuple[FloatArray, np.ndarray]:
        """Return cut distances and their limiting dimensions.

        Parameters
        ----------
        current_anchors : FloatArray
            Corner anchor coordinates with one anchor per row.

        Returns
        -------
        tuple[FloatArray, np.ndarray]
            Per-sample/cut distances and limiting-dimension indices.
        """
        if not use_vectorized_operations:
            distances_by_cut = []
            dimensions_by_cut = []
            for anchor, cut_sign in zip(current_anchors, sign, strict=True):
                per_cut = (points - anchor) * cut_sign / scale
                distances_by_cut.append(np.max(per_cut, axis=1))
                dimensions_by_cut.append(np.argmax(per_cut, axis=1))
            return np.column_stack(distances_by_cut), np.column_stack(dimensions_by_cut)
        per_dimension = (
            (points[:, None, :] - current_anchors[None, :, :])
            * sign[None, :, :]
            / scale[None, None, :]
        )
        return np.max(per_dimension, axis=2), np.argmax(per_dimension, axis=2)

    maximum_distance, limiting_dimension = distances(anchors)
    if trimming_slack < 1:
        slack_to_bound = (upper - remove) * (sign > 0) + (remove - lower) * (sign < 0)
        allowed_sample = maximum_distance >= 0
        if consider_only_keep_in_slack:
            allowed_sample &= keep[:, None]
        allowed_slack = np.empty(directions.shape, dtype=float)
        for candidate in range(directions.shape[0]):
            for dimension in range(points.shape[1]):
                relevant = allowed_sample[:, candidate] & (
                    limiting_dimension[:, candidate] == dimension
                )
                available = (
                    float(np.min(maximum_distance[relevant, candidate])) * scale[dimension]
                    if np.any(relevant)
                    else np.inf
                )
                allowed_slack[candidate, dimension] = min(
                    available,
                    slack_to_bound[candidate, dimension],
                )
        allowed_slack = np.where(np.isfinite(allowed_slack), allowed_slack, 0.0)
        anchors = remove + (1 - trimming_slack) * allowed_slack * sign
        maximum_distance, _ = distances(anchors)
    with np.errstate(over="ignore", under="ignore"):
        anchors = np.ldexp(anchors, coordinate_exponent)
    if np.any(~np.isfinite(anchors)):
        raise TrimmingGeometryUnavailableError("corner trimming arithmetic is unavailable")
    cuts = tuple(
        CornerCut(anchor, direction) for anchor, direction in zip(anchors, directions, strict=True)
    )
    return np.asarray(maximum_distance < 0, dtype=bool), cuts
