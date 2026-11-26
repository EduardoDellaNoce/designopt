# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct convex hulls and classify points by facets or linear programming.

A facet is a hull boundary face. Facet construction requires points spanning every coordinate
direction. Linear programming tests barycentric weights: nonnegative point weights that sum to
one. This also supports lower-dimensional convex sets.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_integer_array,
    as_samples,
    as_vector,
)
from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.validation import validate_integer

# Target number of query-facet-coordinate differences held at once by the facet projections.
# A block of 65,536 float64 values (512 KiB) stays in a typical processor cache. A block holds
# at least one query row, so a row with more differences than this target forms its own block.
_PROJECTION_BLOCK_ELEMENTS = 1 << 16

# Largest number of query-facet entries in one batch of facet membership without a variant
# score. Each float64 matrix of a batch (projections, allowances, deficits) then needs at most
# 16 MiB. The cap bounds temporary storage only; every deficit is a property of its own query
# row and facet, so labels and scores do not depend on it.
_MEMBERSHIP_BATCH_ENTRIES = 1 << 21

# Reference point of a facet: the mean of its vertices ("center") or its first indexed vertex
# ("vertex"). Both name a point on the facet plane, so they differ only in rounding.
type FacePointPreference = Literal["center", "vertex"]


@overload
def _local_facet_projections(
    queries: FloatArray,
    references: FloatArray,
    normals: FloatArray,
    hull_extent: None,
    *,
    row_offset: int = 0,
) -> tuple[FloatArray, None]:
    """Project local point differences onto facet normals for this typed result form.

    Parameters
    ----------
    queries : numpy.ndarray
        Finite coordinates of shape ``(n_queries, n_dimensions)``.
    references, normals : numpy.ndarray
        Finite facet reference points and normals of shape ``(n_facets, n_dimensions)``.
    hull_extent : None
        Skip rounding allowances for explicit-tolerance or plane-placement calculations.
    row_offset : int, default=0
        Global row number of the first query row, added to the row named in an error.

    Returns
    -------
    projections : numpy.ndarray
        Finite signed dot products of shape ``(n_queries, n_facets)``.
    tolerances : None
        No allowance is calculated in this overload.

    Notes
    -----
    Sum coordinate products in fixed order to keep each projection independent of batch size.
    Nonunit normals scale projections by their lengths. Nonfinite computed values raise
    ``ValueError``. The implementation describes the rounding scale and supported magnitudes.
    """
    ...


@overload
def _local_facet_projections(
    queries: FloatArray,
    references: FloatArray,
    normals: FloatArray,
    hull_extent: FloatArray,
    *,
    row_offset: int = 0,
) -> tuple[FloatArray, FloatArray]:
    """Project local point differences onto facet normals for this typed result form.

    Parameters
    ----------
    queries : numpy.ndarray
        Finite coordinates of shape ``(n_queries, n_dimensions)``.
    references, normals : numpy.ndarray
        Finite facet reference points and normals of shape ``(n_facets, n_dimensions)``.
    hull_extent : numpy.ndarray
        Nonnegative widths of shape ``(n_dimensions,)``. Infinite widths are accepted as
        inputs but can produce a rejected nonfinite allowance.
    row_offset : int, default=0
        Global row number of the first query row, added to the row named in an error.

    Returns
    -------
    projections : numpy.ndarray
        Finite signed dot products of shape ``(n_queries, n_facets)``.
    tolerances : numpy.ndarray
        Finite rounding allowances of shape ``(n_queries, n_facets)``.

    Notes
    -----
    Sum coordinate products in fixed order to keep each projection independent of batch size.
    Nonunit normals scale projections by their lengths. Nonfinite computed values raise
    ``ValueError``. The implementation describes the rounding scale and supported magnitudes.
    """
    ...


def _local_facet_projections(
    queries: FloatArray,
    references: FloatArray,
    normals: FloatArray,
    hull_extent: FloatArray | None,
    *,
    row_offset: int = 0,
) -> tuple[FloatArray, FloatArray | None]:
    """Project point differences onto facet normals and estimate local floating-point error.

    Parameters
    ----------
    queries : numpy.ndarray
        Finite query coordinates with shape ``(n_queries, n_dimensions)``.
    references, normals : numpy.ndarray
        Matrices with shape ``(n_facets, n_dimensions)``. Each reference belongs to its
        facet; each normal defines that facet's projection direction.
    hull_extent : numpy.ndarray or None
        Nonnegative coordinate widths with one value per dimension. An infinite width is
        accepted; the allowance check then reports it. ``None`` skips the rounding
        allowances, for a caller that does not use them: an explicit tolerance or a plane
        placement.
    row_offset : int, default=0
        Global row number of the first query row. A caller that passes one batch of a larger
        query matrix gives the batch start, so an error names the row of the larger matrix.

    Returns
    -------
    projections : numpy.ndarray
        Signed projections of shape ``(n_queries, n_facets)``.
    tolerances : numpy.ndarray or None
        Local rounding allowances of shape ``(n_queries, n_facets)``, or ``None`` when
        ``hull_extent`` is ``None``. Allowances use ``max(10, d + 2)`` floating-point spacings at
        the larger local projected magnitude, for ``d`` dimensions.

    Raises
    ------
    ValueError
        If a projection is not finite, or, when ``hull_extent`` is given, a rounding allowance
        is not finite. The two cases have distinct messages. Each message names the facet and
        the query row, counted from ``row_offset``.

    Notes
    -----
    A facet normal is perpendicular to the boundary face. With a unit normal, its dot product
    with a point difference gives the signed scalar projection onto the normal direction. A
    nonunit normal scales that value by its length. Local differences keep the error estimate
    independent of a common coordinate translation.

    The allowance is the forward error bound of a dot product: the rounding error of
    ``sum(d_i * n_i)``, with rounded differences ``d_i``, is at most ``gamma_(d+1)`` times
    ``L = sum(|d_i| * |n_i|)``, with ``gamma_n = n * u / (1 - n * u)`` and the unit roundoff
    ``u = eps / 2``. The spacing of ``L`` exceeds ``u * L``, so ``max(10, d + 2)`` spacings
    exceed ``gamma_(d+1) * L`` for every practical dimension: a point exactly on a facet plane
    stays inside. A fixed factor of ten covers only ``d <= 8``; the floor 10 keeps the earlier
    labels there. Each facet uses its own scale, so a long facet of an anisotropic hull does not
    relax the test of a short facet.
    The facet term ``|n| @ ptp(points)`` keeps a positive scale for a query on the facet
    reference, where the difference is zero.

    The projection adds the coordinate products ``d_i * n_i`` one coordinate at a time, in
    coordinate order. A matrix product can choose its summation order from the array size,
    for example in blocked kernels. Its rounding can then depend on the other rows of the
    call. The fixed order makes each rounded projection a property of its own query row and
    facet. A stored point therefore gets the same projection when it defines a plane position
    and when it is classified later, in any batch.

    The loop runs over the coordinates only. Each pass forms the coordinate products
    ``(q_i - p_i) * n_i`` for every query row and facet at once and adds them, which is
    vectorization: one NumPy operation replaces a Python loop over facets. Every projection
    still receives the same operations in the same order, so the rounded values equal those of
    a loop over facets. :func:`_facet_projection_block` performs these passes, and
    :func:`_facet_projection_range` uses it for the plane placement. The allowance sums
    ``|d_i| * |n_i|`` with the NumPy sum along the coordinate axis. That sum adds contiguous
    values pairwise but adds strided values one after another, so its rounding depends on the
    memory layout. The products are therefore stored in row-major (C) order first. The
    allowance then does not depend on the layout of the queries, references, or normals. The
    function processes query rows in blocks of about 65,536 differences. A block always holds
    at least one query row, so one row with more facet-coordinate differences forms its own
    block. The block bounds the temporary memory and stays in a typical processor cache, so the
    repeated passes over the coordinates read cached data. A nonfinite value is reported at the
    first facet in facet order, as a loop over facets would report it.

    Supported numeric domain: ordinary engineering magnitudes in double precision. A
    difference ``q - p`` that overflows gives an infinite or NaN projection. The function then
    raises instead of returning a NaN score and a false label. The allowance can be infinite or
    NaN while the projection is finite. ``|q - p| @ |n|`` can overflow, and an infinite hull
    width times a zero normal component gives NaN. Only the automatic tolerance uses the
    allowance. A caller with an explicit tolerance therefore passes ``None``, and its finite
    deficit gives a correct label.
    """

    n_queries, n_dimensions = queries.shape
    projections = np.zeros((n_queries, references.shape[0]), dtype=np.float64)
    tolerances = None if hull_extent is None else np.empty_like(projections)
    if hull_extent is not None:
        # The facet term |n| @ ptp(points) of each facet; an overflow reaches the check below.
        with np.errstate(over="ignore", invalid="ignore"):
            # Row-major products give the same sum order for every input layout.
            facet_magnitudes = np.sum(np.multiply(np.abs(normals), hull_extent, order="C"), axis=1)
    # A block of query rows holds one difference per row, facet, and coordinate. The block
    # size bounds this temporary memory; it does not change any computed value.
    block_rows = max(1, _PROJECTION_BLOCK_ELEMENTS // max(1, references.size))
    # max(10, d + 2) spacings bound the rounding error gamma_(d+1) of each projection.
    rounding_factor = float(max(10, n_dimensions + 2))
    reference_columns = np.ascontiguousarray(references.T)
    normal_columns = np.ascontiguousarray(normals.T)
    for start in range(0, n_queries, block_rows):
        rows = slice(start, start + block_rows)
        projections[rows] = _facet_projection_block(
            queries[rows], reference_columns, normal_columns
        )
        if tolerances is not None:
            # An overflowing difference gives inf or NaN; the checks below report it.
            with np.errstate(over="ignore", invalid="ignore"):
                # differences[q, f, i] = queries[q, i] - references[f, i]
                differences = queries[rows, None, :] - references[None, :, :]
                # The allowance can overflow, or give 0 * inf = NaN; the check below
                # reports it.
                # Row-major products give the same sum order for every input layout.
                projected_magnitudes = np.sum(
                    np.multiply(np.abs(differences), np.abs(normals), order="C"), axis=2
                )
                local_scale = np.maximum(projected_magnitudes, facet_magnitudes)
                # Scale-aware tolerance protects boundary membership; tiny keeps a zero scale
                # positive.
                tolerances[rows] = rounding_factor * np.abs(
                    np.spacing(np.maximum(local_scale, np.finfo(np.float64).tiny))
                )
    _require_finite_projections(projections, tolerances, row_offset=row_offset)
    return projections, tolerances


def _require_finite_projections(
    projections: FloatArray, tolerances: FloatArray | None, *, row_offset: int = 0
) -> None:
    """Raise for the first facet, in facet order, with a nonfinite projection or allowance.

    Parameters
    ----------
    projections : numpy.ndarray
        Signed projections of shape ``(n_queries, n_facets)``.
    tolerances : numpy.ndarray or None
        Rounding allowances of the same shape, or ``None`` when the caller forms none.
    row_offset : int, default=0
        Global row number of the first row, added to the row named in an error.

    Returns
    -------
    None
        The call returns only when projections and any supplied allowances are finite.
        No array is changed. Otherwise it raises the first ordered diagnostic below.

    Raises
    ------
    ValueError
        At the first facet with a nonfinite value. A nonfinite projection of that facet is
        reported before a nonfinite allowance. The message names the facet and its first
        failing query row, counted from ``row_offset``.

    Notes
    -----
    This is the report order of a loop over facets that checks each facet's projections and
    then its allowances. The diagnostic therefore does not depend on the vectorized evaluation.
    """

    projection_failed = ~np.isfinite(projections)
    tolerance_failed = (
        np.zeros_like(projection_failed) if tolerances is None else ~np.isfinite(tolerances)
    )
    failed_facets = np.flatnonzero(np.any(projection_failed | tolerance_failed, axis=0))
    if failed_facets.size == 0:
        return
    facet = int(failed_facets[0])
    if np.any(projection_failed[:, facet]):
        query = row_offset + int(np.flatnonzero(projection_failed[:, facet])[0])
        raise ValueError(
            f"facet {facet} projection of query {query} is not finite, "
            "outside the supported numeric domain"
        )
    query = row_offset + int(np.flatnonzero(tolerance_failed[:, facet])[0])
    raise ValueError(
        f"facet {facet} rounding allowance of query {query} is not "
        "finite, outside the supported numeric domain; rescale the coordinates or "
        "pass an explicit tolerance"
    )


def _facet_projection_block(
    queries: FloatArray,
    reference_columns: FloatArray,
    normal_columns: FloatArray,
) -> FloatArray:
    """Project one block of query rows onto every facet in fixed coordinate order.

    Parameters
    ----------
    queries : numpy.ndarray
        Finite query coordinates of shape ``(n_rows, n_dimensions)``.
    reference_columns, normal_columns : numpy.ndarray
        Facet reference points and normals, transposed to shape ``(n_dimensions, n_facets)``,
        so each coordinate is one contiguous row.

    Returns
    -------
    numpy.ndarray
        Projections ``sum_i (q_i - p_i) * n_i`` of shape ``(n_rows, n_facets)``. An
        overflowing difference gives an infinite or NaN entry without a warning; the caller
        checks the entries.

    Notes
    -----
    Each pass forms the products of one coordinate for every row and facet and adds them to
    the running sums, starting from zero, in coordinate order. This is the fixed summation
    order that :func:`_local_facet_projections` describes. A pass reads contiguous coordinate
    rows and needs no array of all differences.
    """
    projections = np.zeros((queries.shape[0], reference_columns.shape[1]), dtype=np.float64)
    term = np.empty_like(projections)
    with np.errstate(over="ignore", invalid="ignore"):
        for coordinate in range(queries.shape[1]):
            # term[q, f] = (queries[q, i] - references[f, i]) * normals[f, i]
            np.subtract(queries[:, coordinate, np.newaxis], reference_columns[coordinate], out=term)
            term *= normal_columns[coordinate]
            projections += term
    return projections


def _facet_projection_range(
    queries: FloatArray,
    references: FloatArray,
    normals: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Return the smallest and largest projection of the query rows at each facet.

    Parameters
    ----------
    queries : numpy.ndarray
        Finite coordinates of shape ``(n_queries, n_dimensions)``, ``n_queries >= 1``.
    references, normals : numpy.ndarray
        Finite facet reference points and normals of shape ``(n_facets, n_dimensions)``.

    Returns
    -------
    smallest, largest : numpy.ndarray
        Column minimum and maximum, shape ``(n_facets,)``, of the projections of
        :func:`_local_facet_projections` without allowances.

    Raises
    ------
    ValueError
        If a projection is not finite, with the message of :func:`_local_facet_projections`.

    Notes
    -----
    A plane placement needs only the extreme projection of each facet. This function reduces
    each block of query rows at once, so it holds one block instead of the complete
    query-by-facet matrix. Each projection is a property of its own row and facet, so the
    blockwise extremes equal those of the complete matrix. When a block holds a nonfinite
    projection, the complete computation repeats and raises, so the message names the first
    failing facet and its first failing row over all rows.
    """
    block_rows = max(1, _PROJECTION_BLOCK_ELEMENTS // max(1, references.size))
    reference_columns = np.ascontiguousarray(references.T)
    normal_columns = np.ascontiguousarray(normals.T)
    smallest = np.full(references.shape[0], np.inf)
    largest = np.full(references.shape[0], -np.inf)
    for start in range(0, queries.shape[0], block_rows):
        block = _facet_projection_block(
            queries[start : start + block_rows], reference_columns, normal_columns
        )
        if not np.all(np.isfinite(block)):
            # The complete computation raises the ordered diagnostic of all rows.
            _local_facet_projections(queries, references, normals, None)
        np.minimum(smallest, np.min(block, axis=0), out=smallest)
        np.maximum(largest, np.max(block, axis=0), out=largest)
    return smallest, largest


class HullConsistencyError(ValueError):
    """Report hull facets that disagree with their points by more than the rounding allowance.

    :class:`ConvexPolytope` raises this error when an equation does not pass through its facet
    vertices, or when a point lies outside a facet. :func:`convex_hull` also raises it when Qhull
    stops with an error.

    Qhull computes facets in floating-point arithmetic. :func:`convex_hull` places every facet
    plane at the outermost point, so no point lies outside a facet. For a nearly degenerate
    point set, the rounded facet normal can still leave a facet vertex farther inside its plane
    than the allowance. A caller that computes the hull from its own points can therefore report
    the hull as unavailable. A caller that supplies the equations has supplied invalid hull data.
    The error is a ``ValueError``.
    """


@dataclass(frozen=True, slots=True, eq=False)
class ConvexPolytope(ImmutableArrayRecord):
    """Store a full-dimensional convex hull and its outward facet equations.

    A point lies inside when it satisfies every facet inequality. The caller must supply the
    complete facet set of the hull, as :func:`convex_hull` does. Construction checks only that
    each facet agrees with the points; it does not check that the facets close the hull.

    Parameters
    ----------
    points : array_like
        Finite hull-generator points with shape ``(n_points, n_dimensions)``.
    facets : array_like of int
        Vertex indices starting at zero for the first point, with one row per facet
        (boundary face). The rows must contain every facet of the hull.
    equations : array_like
        Outward hyperplane coefficients ``[normal, offset]``. Interior points satisfy
        ``point @ normal + offset <= 0``.
    measure : float
        Nonnegative length, area, volume, or higher-dimensional hypervolume, in ``[0, +inf]``.
        ``+inf`` means that the measure exceeds the float64 range; the facets stay valid.

    Raises
    ------
    HullConsistencyError
        If a facet vertex has a residual larger in magnitude than the allowance below, or any
        point has a positive residual larger than the allowance.
    ValueError
        If the arrays do not describe facets of the point dimension, a normal is zero, or the
        measure is negative or NaN.

    Notes
    -----
    The residual of a point ``x`` on a facet is ``x @ normal + offset``. A facet vertex has a
    zero residual and an interior point a negative residual, up to rounding. The allowance is
    ``64 * eps`` times the largest of ``|x| @ |normal|``, ``|offset|``, and
    ``|normal| @ ptp(points)``. Qhull computes each facet from coordinate differences across
    the hull, so its rounding error grows with the hull extent ``ptp(points)``. Without the
    extent term, a point at the coordinate origin would get a zero allowance. The residual
    arithmetic alone rounds by at most about ``2 * (d + 1) * u`` times this largest magnitude,
    with ``u = eps / 2``, so the allowance leaves room for the facet error of Qhull up to about
    60 dimensions. This check validates the facets; it does not decide membership.

    Classification measures each facet projection from the facet's first vertex. These local
    differences keep the rounding independent of a common translation of all coordinates. The
    classification plane lies at the larger of two outward projections from that vertex. The
    first is the position of the stored plane, ``-(vertex @ normal + offset)``. The second is
    the largest projection of a stored point. Every stored point therefore classifies inside
    by construction, also with zero tolerance and in any batch, because each projection adds
    its coordinate products in a fixed order. The two positions differ by at most the
    allowance, because the checks above bound both residuals.

    The measure does not take part in classification. Facet validation and the measure are
    therefore separate: the measure of finite points can overflow, for example the volume
    ``1e360 / 720`` of the six-dimensional simplex with edges ``1e60``, while every facet is
    representable. Such a polytope stores ``measure=+inf``, as :func:`box_measure` returns
    ``+inf`` for a box volume above the float64 range.

    The checks are local: each facet plane must pass through its own vertices and keep every
    stored point inside. A facet set with a missing facet passes these checks, because each
    remaining plane is still correct. Classification then accepts points beyond the missing
    facet, so the region can be larger than the hull or unbounded. A full completeness check
    would have to recompute the hull, which repeats the Qhull work of :func:`convex_hull`.
    Construct the polytope with :func:`convex_hull`, or supply facets from a complete hull
    computation.
    """

    points: FloatArray
    facets: IntArray
    equations: FloatArray
    measure: float
    # Outward projection of each classification plane from the facet's first vertex.
    _plane_projections: FloatArray = field(init=False, repr=False, compare=False)
    # First vertex of each facet, the reference point of its local projections.
    _facet_references: FloatArray = field(init=False, repr=False, compare=False)
    # Coordinate range ptp(points), the facet scale of the automatic tolerance.
    _extent: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate hull data and place classification planes before copying the arrays.

        No input arguments. The method reads ``points``, ``facets``, ``equations``, and
        ``measure`` from this hull record.

        Returns
        -------
        None
            The method stores independent, read-only points ``(n_points, dimension)``, facet
            indices ``(n_facets, dimension)``, equations ``(n_facets, dimension + 1)``, and one
            classification-plane projection per facet.

        Raises
        ------
        ValueError
            If arrays are not finite and dimensionally consistent, indices are invalid, a
            normal is zero, or ``measure`` is NaN or negative. A measure of ``+inf`` is
            accepted: it states a volume above the floating-point range.
        HullConsistencyError
            If facet vertices disagree with their equations or a hull point lies outside a
            declared plane beyond the floating-point allowance.

        Notes
        -----
        Facet equations use outward normals. Local projections place classification planes at
        least as far outward as every stored point. The consistency check allows arithmetic
        rounding; classification uses local plane positions without that allowance. These
        checks do not recompute volume or prove that a manually supplied hull is complete.
        """
        points = as_samples(self.points)
        facets = as_integer_array(
            self.facets, name="facets", ndim=2, minimum=0, maximum=points.shape[0] - 1
        )
        equations = as_samples(self.equations, name="equations")
        if equations.shape[1] != points.shape[1] + 1 or facets.shape[0] != equations.shape[0]:
            raise ValueError("facet arrays are inconsistent with hull dimension")
        if points.shape[1] == 0 or facets.shape[0] == 0 or facets.shape[1] != points.shape[1]:
            raise ValueError("facets must be nonempty simplices matching hull dimension")
        normals = equations[:, :-1]
        offsets = equations[:, -1]
        if np.any(np.max(np.abs(normals), axis=1) == 0.0):
            raise ValueError("equations must have nonzero facet normals")
        extent = np.ptp(points, axis=0)
        # One row per point and one column per facet: the residual x @ normal + offset.
        residuals = points @ normals.T + offsets
        # A residual carries rounding error at the magnitude of the facet arithmetic. The hull
        # extent bounds that magnitude, so a point near the coordinate origin keeps an allowance.
        allowance = (
            64.0
            * np.finfo(float).eps
            * np.maximum(
                np.maximum(np.abs(points) @ np.abs(normals).T, np.abs(normals) @ extent),
                np.abs(offsets),
            )
        )
        facet_columns = np.arange(facets.shape[0])
        vertex_entries = (facets, facet_columns[:, None])
        if np.any(np.abs(residuals[vertex_entries]) > allowance[vertex_entries]):
            raise HullConsistencyError("equations must agree with their facet vertices")
        if np.any(residuals > allowance):
            raise HullConsistencyError("equations must orient every hull point inward")
        # +inf records a measure above the float64 range; the facets do not depend on it.
        if np.isnan(self.measure) or self.measure < 0.0:
            raise ValueError("measure must be nonnegative and not NaN")
        # Place each classification plane at the stored plane or at the outermost stored point,
        # whichever lies farther out along the normal. Projections start at the first vertex.
        # The placement uses only the projections, so no rounding allowance is formed.
        references = points[facets[:, 0]]
        _, largest_projections = _facet_projection_range(points, references, normals)
        plane_projections = np.maximum(largest_projections, -residuals[facets[:, 0], facet_columns])
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "facets", facets)
        object.__setattr__(self, "equations", equations)
        object.__setattr__(self, "_plane_projections", plane_projections)
        # Every classification reuses these invariants of the stored points.
        object.__setattr__(self, "_facet_references", references)
        object.__setattr__(self, "_extent", extent)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def dimension(self) -> int:
        """Return the coordinate dimension, which this full-dimensional hull also spans.

        No input arguments.

        Returns
        -------
        int
            Number of coordinates in each hull point.
        """

        return int(self.points.shape[1])

    @property
    def inward_normals(self) -> FloatArray:
        """Negate the outward normals to return inward facet normals.

        No input arguments.

        Returns
        -------
        numpy.ndarray
            Matrix of shape ``(n_facets, dimension)`` obtained by reversing the outward
            normals stored in :attr:`equations`.
        """

        return -self.equations[:, :-1]

    def facet_deficits(
        self,
        samples: ArrayLike,
        *,
        tolerance: float | None = None,
    ) -> FloatArray:
        """Return the tolerance-adjusted deficit of every sample at every facet.

        For each facet, the method subtracts its first vertex and takes the dot product with
        its outward normal, perpendicular to that face. It then subtracts the projection of the
        classification plane, described in the class notes. For a unit normal, the result is
        the signed outward distance from the plane. Nonunit normals scale it by their length.
        The method subtracts the facet tolerance to get the facet deficit.

        Parameters
        ----------
        samples : array_like
            Query points stored with one sample per row.
        tolerance : float, optional
            Nonnegative absolute facet tolerance in projection units. If omitted, a facet-wise
            floating-point tolerance is derived from local hull extent and query-to-facet
            differences, independent of the coordinate origin.

        Returns
        -------
        numpy.ndarray
            Matrix of shape ``(n_samples, n_facets)`` of ``projection - plane - facet_tolerance``.
            A zero or negative entry means the sample satisfies that facet. Pass the matrix to
            :class:`~designoptpy.core.evaluation.DeficitScoringPolicy` for an aggregate score
            over all facets.

        Raises
        ------
        ValueError
            If the samples are not finite, their width differs from :attr:`dimension`,
            ``tolerance`` is negative or not finite, or a facet projection is not finite. With
            an omitted tolerance, also if the rounding allowance of a facet projection is not
            finite. An explicit tolerance does not use that allowance.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match hull dimension")
        normals = self.equations[:, :-1]
        if tolerance is None:
            # The automatic tolerance scales with the hull extent. An infinite extent reaches
            # the owned allowance error.
            projection, facet_tolerance = _local_facet_projections(
                points, self._facet_references, normals, self._extent
            )
            projection -= self._plane_projections
            projection -= facet_tolerance
        else:
            if not np.isfinite(tolerance) or tolerance < 0.0:
                raise ValueError("tolerance must be nonnegative and finite")
            # An explicit tolerance uses no rounding allowance, so none is formed or checked.
            projection, _ = _local_facet_projections(points, self._facet_references, normals, None)
            projection -= self._plane_projections
            projection -= tolerance
        return projection

    def classify(
        self,
        samples: ArrayLike,
        *,
        tolerance: float | None = None,
    ) -> tuple[BoolArray, FloatArray]:
        """Classify sample points by their signed facet projections.

        The method computes the facet deficits of :meth:`facet_deficits`. A point lies inside
        when every facet deficit is zero or negative.

        Parameters
        ----------
        samples : array_like
            Query points stored with one sample per row.
        tolerance : float, optional
            Nonnegative absolute facet tolerance in projection units. If omitted, a facet-wise
            floating-point tolerance is derived from local hull extent and query-to-facet
            differences, independent of the coordinate origin.

        Returns
        -------
        inside : numpy.ndarray
            Inclusive hull-membership labels.
        score : numpy.ndarray
            Maximum facet deficit, ``max(projection - plane - facet_tolerance)``. A
            nonpositive score means inside, for an inferred and an explicit tolerance alike;
            a positive score means outside.

        Raises
        ------
        ValueError
            If the samples are not finite, their width differs from :attr:`dimension`,
            ``tolerance`` is negative or not finite, or a facet projection is not finite. With
            an omitted tolerance, also if the rounding allowance of a facet projection is not
            finite.
        """

        # The deficit includes the tolerance, so the score sign agrees with the label.
        deficits = self.facet_deficits(samples, tolerance=tolerance)
        score = np.max(deficits, axis=1)
        # Every deficit of a row is nonpositive exactly when its largest deficit is.
        inside = np.asarray(score <= 0.0, dtype=np.bool_)
        return inside, score

    def classify_linear_programming(
        self,
        samples: ArrayLike,
        *,
        tolerance: float = 1e-9,
        options: Mapping[str, object] | None = None,
        hull_vertices_only: bool = False,
    ) -> tuple[BoolArray, FloatArray]:
        """Test whether nonnegative point weights summing to one can reconstruct each query.

        These barycentric coordinates describe a convex combination of the hull points.

        Parameters
        ----------
        samples : array_like
            Query points stored with one sample per row and ``dimension`` columns.
        tolerance : float, default=1e-9
            Nonnegative feasibility tolerance passed to the HiGHS solver, bounded below by
            ``1e-10``.
        options : mapping, optional
            Dictionary-like keyword/value options for SciPy ``linprog``. A supplied
            primal-feasibility tolerance (allowed error in satisfying constraints) is
            preserved.
        hull_vertices_only : bool, default=False
            Use only the facet vertices of this polytope as generators, which the stored
            facets already identify. The tradeoff is that of
            :func:`is_in_convex_hull_linear_programming`.

        Returns
        -------
        inside : numpy.ndarray
            Boolean membership vector, true when a nonnegative barycentric representation
            was found.
        score : numpy.ndarray
            Categorical values ``-1`` for feasible, ``1`` for infeasible, and NaN when the
            solver returns another status. NaN is inconclusive; it does not prove that the
            query is outside the hull.

        Raises
        ------
        ValueError
            As for :func:`is_in_convex_hull_linear_programming`.
        """

        generators = self.points[np.unique(self.facets)] if hull_vertices_only else self.points
        return is_in_convex_hull_linear_programming(
            generators, samples, tolerance=tolerance, options=options
        )


def compute_affine_rank(points: ArrayLike) -> int | None:
    """Return the number of independent directions that a point set spans.

    The affine rank is the dimension of the smallest affine subspace (a point, a line, a plane,
    and so on) that contains every point. A full-dimensional convex hull needs points whose
    affine rank equals their coordinate count.

    Parameters
    ----------
    points : array_like
        Finite real coordinate matrix of shape ``(n_points, n_dimensions)``, one point per row,
        with ``n_dimensions >= 1``. Zero rows are allowed.

    Returns
    -------
    int or None
        The affine rank, an integer in ``[0, n_dimensions]``. ``None`` means that the rank is
        unavailable, because an offset or a singular value exceeds the float64 range. ``None``
        is never a rank of zero.

    Raises
    ------
    ValueError
        If ``points`` is not real, not finite, not two-dimensional, or has no column.

    Notes
    -----
    Steps:

    1. No point: the rank is 0.
    2. One coordinate: the length ``max - min`` decides. An infinite length is unavailable.
       Otherwise the rank is 1 when ``min < max`` and 0 when all points are equal. No tolerance
       is needed.
    3. More coordinates: form the offsets ``x_i - x_0`` from the first row and their singular
       values ``s``. A nonfinite offset or singular value is unavailable. The rank is the count
       of ``s_k > s_max * (max(n_points, n_dimensions) * eps)``, with the machine epsilon
       ``eps = numpy.finfo(numpy.float64).eps``.

    Theory: the offsets from any one point span the directions of the affine subspace, so the
    affine rank equals the matrix rank of the offsets. The singular value decomposition (SVD)
    computes the singular values with a rounding error of about ``eps * s_max`` times a factor
    that grows with the matrix size. A smaller singular value describes a direction that the
    arithmetic cannot tell apart from zero, so it does not count. The tolerance is the default
    of ``numpy.linalg.matrix_rank``. Its small factor ``max(n_points, n_dimensions) * eps`` is
    formed first, so a finite ``s_max`` cannot overflow the product.

    Limits:

    - Finite offsets can give an infinite singular value. For example, the row ``(0, 0)``, ten
      rows ``(8e307, 0)``, and the row ``(0, 8e307)`` have finite offsets, but the first
      singular value ``sqrt(10) * 8e307`` exceeds the float64 range. The rank would come out
      too low, so the function returns ``None`` instead.
    - The tolerance grows with the row count, so repeated points can lower the rank of a thin
      set. At the tolerance boundary, the choice of the first row can also change the result.
    - The coordinates are not scaled. Coordinates with strongly different units can hide a
      small independent direction. Scale the coordinates first when their units differ.

    Examples
    --------
    >>> compute_affine_rank([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    1
    >>> compute_affine_rank([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    2
    >>> compute_affine_rank([[-1e308], [1e308]]) is None
    True
    """

    samples = as_samples(points, name="points")
    n_points, dimension = samples.shape
    if dimension == 0:
        raise ValueError("points must have at least one coordinate")
    if n_points == 0:
        return 0
    if dimension == 1:
        # The length max - min can overflow; the check below reports it as unavailable.
        with np.errstate(over="ignore", invalid="ignore"):
            length = float(np.max(samples) - np.min(samples))
        if not np.isfinite(length):
            return None
        return 1 if length > 0.0 else 0
    # An offset or a singular value above the float64 range makes the rank unavailable.
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = samples - samples[0]
        if not np.all(np.isfinite(offsets)):
            return None
        singular = np.linalg.svd(offsets, compute_uv=False)
    if not np.all(np.isfinite(singular)):
        return None
    largest = float(np.max(singular))
    # The small factor comes first, so a finite largest singular value cannot overflow.
    tolerance = largest * (max(n_points, dimension) * np.finfo(np.float64).eps)
    return int(np.count_nonzero(singular > tolerance))


def convex_hull(points: ArrayLike) -> ConvexPolytope:
    """Construct a convex hull whose points span all coordinate directions.

    SciPy Qhull supplies facets and volume. One-dimensional hulls use the endpoint extrema.

    Parameters
    ----------
    points : array_like
        Nonempty finite sample matrix spanning all its coordinate directions.

    Returns
    -------
    ConvexPolytope
        Hull facets, outward equations, and measure. One-dimensional input uses the extrema
        as facets; higher dimensions use SciPy/Qhull. The measure is ``+inf`` when it
        exceeds the float64 range.

    Raises
    ------
    ValueError
        If points are empty or confined to an affine space with fewer independent directions
        than coordinate columns. The rank test is :func:`compute_affine_rank` on the unique
        rows; the message states the rank. Also if that rank is unavailable, because the point
        offsets exceed the float64 range.
    HullConsistencyError
        If Qhull cannot construct a nondegenerate hull, or its facets fail the
        :class:`ConvexPolytope` checks. Rounding in the facet computation causes both failures
        for points that pass the rank test. Also if, above three coordinates, a removed
        zero-volume facet has no kept facet with the same equation (see the Notes).

    Notes
    -----
    Qhull rounds each facet normal, so a point can lie slightly outside the plane through the
    facet vertices. Nearly coplanar points show this most. This function keeps the Qhull normal
    and sets each offset to ``-max(points @ normal)``. The plane then passes through the
    outermost point, and every point satisfies ``point @ normal + offset <= 0`` exactly in the
    arithmetic that :class:`ConvexPolytope` repeats. The plane moves outward only by the Qhull
    rounding, so membership changes only for points that close to a facet.

    Above three coordinates, Qhull returns a triangulated boundary: each facet is a simplex of
    ``d`` points. A boundary face with more than ``d`` vertices, such as a cubic face of a
    four-dimensional box, is split into several simplices. Some of these simplices can have
    zero ``(d - 1)``-dimensional volume, because their ``d`` vertices lie in a subspace of
    dimension ``d - 2`` or less. Such a simplex is a zero-volume facet, also called a
    degenerate facet. The function removes it: it forms the edges ``v_k - v_0`` from the first
    vertex of each facet, divides each edge by its length, and keeps the facet only when these
    unit edges have rank ``d - 1``. :func:`find_facet_reference_point_normal` uses the same
    edge and rank decision, so these checks pass for every kept facet. The measure stays the
    Qhull measure. The triangulation of a face, and with it the facet count, is not part of
    the contract.

    Theory: a facet defines a unique supporting hyperplane only when its edges span ``d - 1``
    directions. Unit edges make the decision depend on the angles between the edges, not on
    their lengths, so a long and thin valid facet stays. A zero-volume simplex lies in its face,
    and the other simplices of the face still cover that face. Qhull gives every simplex of one
    face the plane of the face, so each removed equation row repeats a kept row. The hull set,
    its measure, and its membership therefore stay the same. The function checks this plane
    guard: if a removed row equals no kept row in every entry, it raises
    :class:`HullConsistencyError`, because the kept facets would then miss a supporting plane.
    In one to three coordinates no facet is removed.
    """

    samples = as_samples(points)
    if samples.shape[0] == 0 or samples.shape[1] == 0:
        raise ValueError("points must be nonempty")
    dimension = samples.shape[1]
    # The unique rows keep repeated points from lowering the rank of a thin set.
    rank = compute_affine_rank(np.unique(samples, axis=0))
    if rank is None:
        raise ValueError("point offsets exceed the float64 range; rescale the coordinates")
    if rank < dimension:
        raise ValueError(f"points must span their ambient dimension; their affine rank is {rank}")
    if dimension == 1:
        lower_index = int(np.argmin(samples[:, 0]))
        upper_index = int(np.argmax(samples[:, 0]))
        lower, upper = samples[lower_index, 0], samples[upper_index, 0]
        facets = np.asarray([[lower_index], [upper_index]], dtype=np.int64)
        equations = np.asarray([[-1.0, lower], [1.0, -upper]], dtype=np.float64)
        return ConvexPolytope(samples, facets, equations, float(upper - lower))
    # SciPy loads on the first hull, so importing the geometry package stays light. The
    # except clause below needs QhullError in this scope.
    from scipy.spatial import ConvexHull as ScipyConvexHull
    from scipy.spatial import QhullError

    try:
        # Differences from the first point keep the Qhull arithmetic local to the hull.
        hull = ScipyConvexHull(samples - samples[0])
    except QhullError as error:
        raise HullConsistencyError("unable to construct a nondegenerate convex hull") from error
    equations = np.asarray(hull.equations, dtype=np.float64).copy()
    # offset = -max(points @ normal) places each plane at the outermost point.
    equations[:, -1] = -np.max(samples @ equations[:, :-1].T, axis=0)
    facets = np.asarray(hull.simplices, dtype=np.int64)
    if dimension > 3:
        # Qhull splits a face with more than d vertices into simplices. Some of them can span
        # fewer than d - 1 directions: zero-volume facets without a unique plane. Remove them
        # with the rank decision of find_facet_reference_point_normal, which then accepts
        # every kept facet.
        edge_failed, rank_failed, _ = _unit_facet_edges(samples[facets])
        removed = edge_failed | rank_failed
        if np.any(removed):
            # Plane guard: each removed row must repeat the plane of a kept facet. Otherwise the
            # hull would lose a supporting plane, and classification would accept points beyond
            # it. Equal tuples of floats compare every entry exactly.
            kept_planes = {tuple(plane) for plane in equations[~removed].tolist()}
            if any(tuple(plane) not in kept_planes for plane in equations[removed].tolist()):
                raise HullConsistencyError(
                    "a zero-volume hull facet has no kept facet in its plane"
                )
            facets = facets[~removed]
            equations = equations[~removed]
    # A zero-volume facet adds no volume, so the Qhull measure holds for the kept facets.
    return ConvexPolytope(samples, facets, equations, float(hull.volume))


def compute_convex_hull(points: ArrayLike) -> tuple[IntArray, float]:
    """Construct a full-dimensional hull and return its facet indices and geometric measure.

    Parameters
    ----------
    points : array_like
        Full-dimensional generator points.

    Returns
    -------
    facet_indices : numpy.ndarray
        Vertex indices starting at zero for the first point, with one row per facet
        (boundary face). Above three coordinates, every facet has unit-edge rank ``d - 1``,
        because :func:`convex_hull` removes the zero-volume facets. The edge and rank checks of
        :func:`find_facet_reference_point_normal` therefore pass for every facet.
    measure : float
        Hull length, area, volume, or hypervolume; ``+inf`` above the float64 range.

    Raises
    ------
    ValueError, HullConsistencyError
        As for :func:`convex_hull`.

    Notes
    -----
    This entry point returns a plain tuple with the facet indices and the measure of the hull
    that :func:`convex_hull` builds. Index zero selects the first point.
    """

    hull = convex_hull(points)
    return hull.facets.copy(), hull.measure


def _face_point_preference(value: str) -> FacePointPreference:
    """Validate a facet reference-point choice and return its canonical value.

    Parameters
    ----------
    value : str
        ``"center"`` or ``"vertex"``. Letter case is folded and ``_`` reads as ``-``.

    Returns
    -------
    FacePointPreference
        The canonical choice, ``"center"`` or ``"vertex"``.

    Raises
    ------
    ValueError
        If the folded value is neither ``"center"`` nor ``"vertex"``.
    """

    preference = value.casefold().replace("_", "-")
    if preference == "center":
        return "center"
    if preference == "vertex":
        return "vertex"
    raise ValueError("face_point_preference must be 'center' or 'vertex'")


def find_facet_reference_point_normal(
    facet_vertices: ArrayLike,
    facet_indices: ArrayLike,
    *,
    face_point_preference: FacePointPreference = "center",
) -> tuple[FloatArray, FloatArray]:
    """Return a reference point and a unit normal for each indexed facet.

    The normal direction is unspecified until an interior reference determines its orientation.

    Parameters
    ----------
    facet_vertices : array_like
        Available vertices with ``n_dimensions`` columns.
    facet_indices : array_like of int
        Index matrix starting at zero for the first vertex with exactly ``n_dimensions``
        vertices per facet.
    face_point_preference : {"center", "vertex"}, default="center"
        Whether the reference point is each facet centroid (mean vertex position) or its
        first indexed vertex.

    Returns
    -------
    reference_points, normals : numpy.ndarray
        One reference point and unit normal per facet. Normal signs are arbitrary; use
        :func:`find_convex_hull_facet_normal_inside` when inward orientation is required.

    Raises
    ------
    ValueError
        If indices or the reference preference are invalid, or a facet is degenerate. Also if
        an edge is zero or not finite, or a reference point or normal is not finite.

    Notes
    -----
    Edge differences from the first facet vertex span the facet. Each edge is first divided
    by its Euclidean norm. The rank test then measures the angles between the edges, which
    decide whether the normal direction is well defined. Edge lengths do not affect it, so a
    valid facet with one edge of length 1e10 and another of length 1e-10 passes. The singular
    value decomposition (SVD) of the unit edges identifies a vector perpendicular to every
    edge. Normalizing this vector gives a unit normal. A full-rank facet has exactly one such
    direction, with either sign allowed.

    Each edge is divided by its largest absolute entry before its Euclidean norm is taken.
    The scaled entries lie in ``[-1, 1]``, so the squares cannot overflow or underflow, and an
    edge of length 1e200 or 1e-200 gets a unit direction.

    The facet center is ``sum(x / n)`` over the ``n`` facet vertices. Dividing before summing
    keeps the center finite for vertices near the float64 limit, where ``sum(x) / n`` can
    overflow. Supported numeric domain: finite vertices. An edge difference that overflows
    raises as a degenerate facet.
    """

    vertices = as_samples(facet_vertices)
    indices = as_integer_array(
        facet_indices,
        name="facet_indices",
        ndim=2,
        minimum=0,
        maximum=vertices.shape[0] - 1,
    )
    if indices.ndim != 2 or indices.shape[1] != vertices.shape[1]:
        raise ValueError("facet_indices must have one vertex per ambient dimension")
    if np.any(indices < 0) or np.any(indices >= vertices.shape[0]):
        raise ValueError("facet_indices contain an invalid zero-based vertex index")
    preference = _face_point_preference(face_point_preference)
    facet_points = vertices[indices]
    if preference == "vertex":
        reference = facet_points[:, 0]
    else:
        # Divide before summing, so the center of vertices near the float64 limit stays finite.
        reference = np.sum(facet_points / indices.shape[1], axis=1)
    nonfinite_reference = np.flatnonzero(~np.all(np.isfinite(reference), axis=1))
    if nonfinite_reference.size:
        raise ValueError(f"facet {int(nonfinite_reference[0])} reference point is not finite")
    dimension = vertices.shape[1]
    n_facets = indices.shape[0]
    if dimension == 1:
        return np.asarray(reference, dtype=np.float64), np.ones((n_facets, 1), dtype=np.float64)
    # The steps act on all facets at once. A stacked linear-algebra call decomposes each
    # facet's matrix separately, so every rank and normal equals that of a loop over facets.
    # convex_hull removes facets with the same edge and rank decision.
    edge_failed, rank_failed, unit_edges = _unit_facet_edges(facet_points)
    usable = np.flatnonzero(~edge_failed)
    full_rank = ~rank_failed[usable]
    _, _, right = np.linalg.svd(unit_edges[full_rank], full_matrices=True)
    candidates = right[:, -1, :]
    magnitudes = _vector_lengths(candidates)
    normal_failed = np.zeros(n_facets, dtype=np.bool_)
    normal_failed[usable[full_rank]] = ~np.isfinite(magnitudes) | (
        magnitudes <= np.finfo(float).eps
    )
    failed = np.flatnonzero(edge_failed | rank_failed | normal_failed)
    if failed.size:
        # Report the first failing facet with the first check that it fails, as a loop over
        # the facets in order would.
        row = int(failed[0])
        if edge_failed[row]:
            raise ValueError(f"facet {row} is degenerate: an edge is zero or not finite")
        if rank_failed[row]:
            raise ValueError(f"facet {row} is degenerate")
        raise ValueError(f"facet {row} does not define a finite nonzero normal")
    normals = np.asarray(candidates / magnitudes[:, np.newaxis], dtype=np.float64)
    return np.asarray(reference, dtype=np.float64), normals


def _unit_facet_edges(facet_points: FloatArray) -> tuple[BoolArray, BoolArray, FloatArray]:
    """Return the unit edges of each facet and flag facets that span too few directions.

    Parameters
    ----------
    facet_points : numpy.ndarray
        Finite stacked facet vertices of shape ``(n_facets, d, d)`` with ``d >= 2``. Row ``f``
        holds the ``d`` vertices of facet ``f``, one vertex per row.

    Returns
    -------
    edge_failed : numpy.ndarray
        Boolean flags of shape ``(n_facets,)``. True where an edge is zero or not finite.
    rank_failed : numpy.ndarray
        Boolean flags of shape ``(n_facets,)``. True where the unit edges have a rank below
        ``d - 1``. False where ``edge_failed`` is true, because such a facet has no unit edges.
    unit_edges : numpy.ndarray
        Unit edges of shape ``(n_usable, d - 1, d)`` of the facets without an edge failure, in
        facet order.

    Notes
    -----
    The edges of a facet are the differences ``v_k - v_0`` from its first vertex ``v_0``. Each
    edge is divided by its largest absolute entry and then by its Euclidean norm. The scaled
    entries lie in ``[-1, 1]``, so the squares cannot overflow or underflow. An edge difference
    that overflows gives an infinite entry, which counts as an edge failure.

    A facet defines a unique supporting hyperplane only when its edges span ``d - 1``
    directions. Unit edges make the rank decision depend on the angles between the edges, not
    on their lengths, so a long and thin valid facet passes. The rank is that of
    ``numpy.linalg.matrix_rank``: the count of singular values above
    ``max(d - 1, d) * eps * s_max``, with the machine epsilon ``eps`` and the largest singular
    value ``s_max`` of the facet's unit edges.
    """
    # An overflowing edge difference gives an infinite entry; the edge check reports it.
    with np.errstate(over="ignore", invalid="ignore"):
        edges = facet_points[:, 1:] - facet_points[:, :1]
    edge_scales = np.max(np.abs(edges), axis=2)
    edge_failed = np.any(~np.isfinite(edge_scales) | (edge_scales == 0.0), axis=1)
    usable = np.flatnonzero(~edge_failed)
    # Divide by the largest entry first, so the squared length cannot overflow or underflow.
    # Unit edges make the rank test depend on edge angles, not on edge lengths.
    scaled_edges = edges[usable] / edge_scales[usable, :, np.newaxis]
    unit_edges = scaled_edges / np.linalg.norm(scaled_edges, axis=2)[:, :, np.newaxis]
    rank_failed = np.zeros(facet_points.shape[0], dtype=np.bool_)
    rank_failed[usable] = np.linalg.matrix_rank(unit_edges) < facet_points.shape[2] - 1
    return edge_failed, rank_failed, unit_edges


def _vector_lengths(vectors: FloatArray) -> FloatArray:
    """Return the Euclidean length of each row of a stack of vectors.

    Parameters
    ----------
    vectors : numpy.ndarray
        Real vectors of shape ``(n_vectors, n_coordinates)``, one per row.

    Returns
    -------
    numpy.ndarray
        Square root of the dot product of each row with itself, shape ``(n_vectors,)``.

    Notes
    -----
    The stacked matrix product evaluates each row with the same dot-product routine as
    ``numpy.linalg.norm`` of that row alone, so each length has the same bits as a loop over
    the rows. ``numpy.linalg.norm(vectors, axis=1)`` sums the squares in another order and
    can differ in the last bit.
    """
    return np.asarray(
        np.sqrt(np.matmul(vectors[:, np.newaxis, :], vectors[:, :, np.newaxis])[:, 0, 0]),
        dtype=np.float64,
    )


def find_convex_hull_facet_normal_inside(
    points: ArrayLike,
    *,
    face_point_preference: FacePointPreference = "center",
) -> tuple[FloatArray, FloatArray, IntArray, float, FloatArray]:
    """Construct a hull and return its facet reference points and inward unit normals.

    The function also returns the facet offsets that place each facet plane at the outermost
    input point.

    Parameters
    ----------
    points : array_like
        Full-dimensional hull generator points.
    face_point_preference : {"center", "vertex"}, default="center"
        Reference point of each facet. ``"center"`` gives the mean of the facet vertices,
        computed as ``sum(x / d)`` over the ``d`` vertices. ``"vertex"`` gives the first
        indexed vertex, the row ``points[facet_indices[f, 0]]``. The value is checked before
        any hull work, with the rule of :func:`find_facet_reference_point_normal`.

    Returns
    -------
    facet_points, inward_normals : numpy.ndarray
        One reference point (the chosen point of ``face_point_preference``) and oriented unit
        normal per facet.
    facet_indices : numpy.ndarray
        Hull-facet vertex indices starting at zero for the first vertex.
    measure : float
        Hull measure in the input coordinate units; ``+inf`` above the float64 range.
    facet_offsets : numpy.ndarray
        Nonnegative outward plane shift of each facet in projection units,
        ``max(0, max over input points x of -(x - p) @ n)`` for facet reference ``p`` and
        inward normal ``n``. Pass it as ``facet_offset`` to
        :func:`is_in_convex_hull_with_facet_normal`.

    Raises
    ------
    ValueError
        If ``face_point_preference`` is neither ``"center"`` nor ``"vertex"``, before any hull
        work.
    ValueError, HullConsistencyError
        As for :func:`convex_hull` and :func:`find_facet_reference_point_normal`.

    Notes
    -----
    The mean of full-dimensional hull generators lies inside their convex hull. The function
    compares each facet normal with the vector from that mean to the facet reference. It
    reverses outward-pointing normals, so nonnegative projections identify the inward
    half-space.
    The mean is computed as ``sum(x / n)``, so it stays finite for points near the float64
    limit.

    Hull construction and normal computation round, so an input point can lie slightly
    outside its own facet plane. The offset moves each plane outward to the outermost input
    point. This is the plane placement of a classifier that must accept its own evidence. For
    a valid hull the offsets are at the rounding level, so the classified set stays one convex
    polytope close to the exact hull. The offsets use the fixed-order projection of the
    classifier, so every input point classifies inside for any nonnegative tolerance.

    Both reference-point choices name a point on the same facet plane. The normals come from
    the facet edges, and the point mean lies strictly inside the hull, so the normals, their
    orientation, the facet indices, and the measure do not depend on the choice. The choice
    changes only the rounding. A vertex reference is an input row, so the plane passes exactly
    through that row. A center reference is rounded by the division and the sum, but it lies
    in the middle of the facet, so nearby queries have smaller distances ``|q - p|``.
    The offsets and the inferred tolerance of :func:`is_in_convex_hull_with_facet_normal` use
    the reference point. The inferred tolerance depends on it in two ways: through the
    distances ``|q - p|``, and, by default, through the range ``ptp(facet_points)`` of the
    reference points. Vertex references are hull vertices, so their range is at most the hull
    range; center references usually have a smaller range. Pass
    ``coordinate_range=numpy.ptp(points, axis=0)`` to remove the second effect. Labels can
    therefore differ between the choices only for queries within the rounding allowance of a
    facet plane.
    """

    preference = _face_point_preference(face_point_preference)
    samples = as_samples(points)
    indices, measure = compute_convex_hull(samples)
    facet_points, normals = find_facet_reference_point_normal(
        samples, indices, face_point_preference=preference
    )
    # Divide before summing, so the center of points near the float64 limit stays finite.
    center = np.sum(samples / samples.shape[0], axis=0)
    outward = np.einsum("ij,ij->i", facet_points - center, normals) > 0
    normals[outward] *= -1
    # Place each facet plane at the outermost input point along its outward direction. The
    # placement uses only the projections, so no rounding allowance is formed. The largest
    # outward shift is the negated smallest inward projection.
    smallest_inward, _ = _facet_projection_range(samples, facet_points, normals)
    facet_offsets = np.maximum(0.0, -smallest_inward)
    return facet_points, normals, indices, measure, facet_offsets


def is_in_convex_hull_with_facet_normal(
    facet_points: ArrayLike,
    inward_normals: ArrayLike,
    query_points: ArrayLike,
    *,
    tolerance: float | None = None,
    facet_offset: ArrayLike | None = None,
    coordinate_range: ArrayLike | None = None,
    compute_variant_score: bool = False,
    variant_score_policy: DeficitScoringPolicy | None = None,
    membership_batch_size: int | None = None,
) -> tuple[BoolArray, FloatArray]:
    """Classify points against inward-oriented facet reference points and normals.

    Local point differences make the tolerance independent of the coordinate origin.

    A facet normal is perpendicular to its boundary face. With an inward unit normal, the dot
    product with a point difference gives its signed scalar projection. Nonunit normals scale
    this value by their length. Nonnegative values lie on the allowed side of the face, called
    its inward half-space, subject to tolerance. For facet reference ``p``, inward normal
    ``n``, offset ``o``, and tolerance ``t``, the deficit of query ``q`` is
    ``-(q - p) @ n - o - t``.

    Parameters
    ----------
    facet_points, inward_normals : array_like
        Equally shaped finite matrices ``(n_facets, n_dimensions)`` with one reference point and
        inward normal per facet, ``n_facets >= 1`` and ``n_dimensions >= 1``. Every normal row
        must have a nonzero entry.
    query_points : array_like
        Finite query matrix ``(n_queries, n_dimensions)`` with one sample per row. Zero rows are
        allowed.
    tolerance : float, optional
        Nonnegative finite projection tolerance; inferred from local hull geometry and
        query-to-facet differences when omitted.
    facet_offset : array_like, optional
        Nonnegative finite outward shift of each facet plane in projection units, one value
        per facet. ``None`` shifts no plane. :func:`find_convex_hull_facet_normal_inside`
        returns the offsets that place each plane at the outermost hull point; with them,
        every hull point classifies inside for any tolerance.
    coordinate_range : array_like, optional
        One finite nonnegative range per coordinate, the width ``w`` of the inferred tolerance
        in the Notes. ``None`` (default) uses the range ``ptp(facet_points)`` of the facet
        reference points. A caller that knows the hull points passes their range, so the
        allowance does not depend on which reference points the facets happen to use. It
        applies only to the inferred tolerance, so it cannot be combined with ``tolerance``.
    compute_variant_score : bool, default=False
        Score the facet deficit matrix with ``variant_score_policy`` instead of taking the
        maximum facet deficit. Labels do not change.
    variant_score_policy : DeficitScoringPolicy, optional
        Weights and scorers of the variant score, used only when ``compute_variant_score`` is
        true. ``None`` selects ``DeficitScoringPolicy()``: inside rows score the negative
        weighted geometric mean of their facet margins, and outside rows the Euclidean norm of
        their positive facet deficits. A weight vector needs one weight per facet.
    membership_batch_size : int, optional
        Positive maximum number of query rows per deficit batch. Each batch forms its own
        deficit matrix, with one value per batch row and facet. The variant policy scores
        each batch separately, so a custom scorer must score each row from its own deficits.
        ``None`` (default) gives the variant policy every row in one call. Labels and scores do
        not depend on the batch size.

    Returns
    -------
    inside : numpy.ndarray
        Boolean membership labels of shape ``(n_queries,)``.
    score : numpy.ndarray
        Maximum tolerance-adjusted facet deficit, or the variant aggregate score, shape
        ``(n_queries,)``. Each deficit is the negative inward projection minus the facet offset
        and its applicable tolerance. A nonpositive maximum deficit means inside.

    Raises
    ------
    TypeError
        If ``variant_score_policy`` is neither ``DeficitScoringPolicy`` nor ``None``, or if
        ``membership_batch_size`` is a Boolean or not an integer.
    ValueError
        If the arrays are not finite, the facet matrices differ in shape, or the query width
        differs. Also if ``tolerance`` is negative or not finite, or ``facet_offset`` is not
        one nonnegative finite value per facet. Also if there is no facet or no coordinate, a
        normal row is zero, ``coordinate_range`` is not one finite nonnegative value per
        coordinate or is combined with ``tolerance``, or ``membership_batch_size`` is below
        one. Also if a facet projection is not finite. This error replaces a NaN score and a
        false label for a query-to-facet difference that overflows. With an omitted tolerance,
        also if the rounding allowance of a facet projection is not finite; an explicit
        tolerance does not use that allowance. Also if a deficit is not finite, for example
        when a large offset and tolerance overflow. The projection, allowance, and deficit
        messages name the facet and the query row of ``query_points``. The variant policy also
        raises ``ValueError`` for invalid weights or scorer results.

    Notes
    -----
    The inferred tolerance of facet ``f`` and query ``q`` is
    ``max(10, d + 2) * spacing(max(|q - p_f| @ |n_f|, |n_f| @ w, tiny))`` for ``d``
    dimensions, the coordinate range ``w`` (``coordinate_range``, or ``ptp(facet_points)``), and
    the smallest positive normal float64 ``tiny``. It bounds the rounding error of the dot
    product ``(q - p_f) @ n_f``, the forward error bound ``gamma_(d+1)`` of a dot product with
    rounded differences. The term ``|n_f| @ w`` covers the rounding of the facet data and keeps
    the allowance positive at the reference point. Each facet uses its own projected scale. A
    point beyond the rounding error of a short facet is therefore outside, also when another
    hull coordinate is much wider. The local difference ``q - p_f`` keeps the tolerance
    independent of a common translation.
    An explicit ``tolerance`` is absolute and has the units of the projection. It replaces the
    inferred tolerance, so the function does not form the inferred tolerance and does not
    require it to be finite. A finite deficit then gives a correct label also when the
    reference range or ``|q - p_f| @ |n_f|`` overflows.

    A facet offset moves a plane outward. A hull computed in floating point can leave a hull
    point slightly outside its own facet plane; the offset restores that point to the inside.
    The projection adds its coordinate products in a fixed order, so a hull point gets the
    projection that defined its offset in every batch.

    Batches: the function processes the queries in consecutive row batches of at most
    ``membership_batch_size`` rows. Without the variant score, a batch also holds at most
    ``max(1, 2**21 // n_facets)`` rows, about ``2**21`` query-facet entries or 16 MiB per
    float64 matrix. This automatic cap bounds the temporary storage of a large call. With the
    variant score, only ``membership_batch_size`` bounds the batches, so the scorer receives
    every row in one call by default. Every deficit uses the fixed-order projection of its
    own query row and facet, so no deficit depends on the other rows of a call. The built-in
    scorers score each row from its own deficits. Labels and scores are therefore the same
    for every batch size; this is batch independence. With several batches, an error names
    the first failing facet of the first failing batch. Zero query rows give empty labels
    and scores; the variant policy then scores a ``(0, n_facets)`` matrix.
    """

    if variant_score_policy is not None and not isinstance(
        variant_score_policy, DeficitScoringPolicy
    ):
        raise TypeError("variant_score_policy must be DeficitScoringPolicy or None")
    references = as_samples(facet_points)
    normals = as_samples(inward_normals)
    queries = as_samples(query_points)
    if references.shape != normals.shape or queries.shape[1] != references.shape[1]:
        raise ValueError("facet and query dimensions are incompatible")
    n_facets, n_dimensions = references.shape
    if facet_offset is None:
        offsets = np.zeros(n_facets, dtype=np.float64)
    else:
        offsets = as_vector(facet_offset, name="facet_offset", size=n_facets)
        if np.any(offsets < 0.0):
            raise ValueError("facet_offset must be nonnegative")
    if tolerance is not None and (tolerance < 0 or not np.isfinite(tolerance)):
        raise ValueError("tolerance must be finite and nonnegative")
    # Without a facet or a coordinate, and with a zero normal, no half-space is defined.
    if n_facets == 0 or n_dimensions == 0:
        raise ValueError(
            "facet_points must contain at least one facet with at least one coordinate"
        )
    if np.any(np.all(normals == 0.0, axis=1)):
        raise ValueError("inward_normals must have a nonzero entry in every row")
    supplied_range: FloatArray | None = None
    if coordinate_range is not None:
        supplied_range = as_vector(coordinate_range, name="coordinate_range", size=n_dimensions)
        if np.any(supplied_range < 0.0):
            raise ValueError("coordinate_range must be nonnegative")
        if tolerance is not None:
            raise ValueError(
                "coordinate_range applies only to the automatic tolerance; omit it with an "
                "explicit tolerance"
            )
    batch_limit = (
        None
        if membership_batch_size is None
        else validate_integer(membership_batch_size, "membership_batch_size", minimum=1)
    )
    policy: DeficitScoringPolicy | None = None
    if compute_variant_score:
        policy = DeficitScoringPolicy() if variant_score_policy is None else variant_score_policy
    # The automatic tolerance uses the supplied range, or else the range of the facet
    # references; an explicit tolerance does not use it. An overflow of the reference range
    # reaches the owned allowance error instead of a RuntimeWarning.
    if supplied_range is None:
        with np.errstate(over="ignore"):
            extent = np.ptp(references, axis=0)
    else:
        extent = supplied_range

    n_queries = queries.shape[0]
    batch_rows = n_queries if batch_limit is None else min(batch_limit, n_queries)
    if policy is None:
        # Without the variant score, the cap bounds the temporary storage of one batch.
        batch_rows = min(batch_rows, max(1, _MEMBERSHIP_BATCH_ENTRIES // n_facets))
    batch_rows = max(batch_rows, 1)
    inside = np.empty(n_queries, dtype=np.bool_)
    score = np.empty(n_queries, dtype=np.float64)
    # Zero query rows form one empty batch, so the variant policy still scores a
    # (0, n_facets) matrix.
    batch_starts = range(0, n_queries, batch_rows) if n_queries > 0 else range(1)
    tolerance_value: FloatArray | float
    for start in batch_starts:
        batch = slice(start, start + batch_rows)
        if tolerance is None:
            projection, tolerance_value = _local_facet_projections(
                queries[batch], references, normals, extent, row_offset=start
            )
        else:
            # An explicit tolerance uses no rounding allowance, so none is formed or checked.
            projection, _ = _local_facet_projections(
                queries[batch], references, normals, None, row_offset=start
            )
            tolerance_value = tolerance
        # Shift each plane outward by its offset before the tolerance applies. Only a large
        # offset and tolerance can overflow here; the check below reports it.
        with np.errstate(over="ignore"):
            deficits = -projection - offsets - tolerance_value
        _require_finite_deficits(deficits, row_offset=start)
        if policy is None:
            inside[batch] = np.all(deficits <= 0, axis=1)
            score[batch] = np.max(deficits, axis=1)
        else:
            inside[batch], score[batch] = policy.score(deficits)
    return inside, score


def _require_finite_deficits(deficits: FloatArray, *, row_offset: int) -> None:
    """Raise for the first facet, in facet order, with a nonfinite deficit.

    Parameters
    ----------
    deficits : numpy.ndarray
        Facet deficits of shape ``(n_rows, n_facets)`` of one query batch.
    row_offset : int
        Global row number of the first batch row, added to the row named in the error.

    Returns
    -------
    None
        The call returns only when every deficit is finite. No array is changed.

    Raises
    ------
    ValueError
        At the first facet with a nonfinite deficit. The message names the facet and its first
        failing query row, counted from ``row_offset``.

    Notes
    -----
    The projections, allowances, offsets, and tolerance are finite when this check runs. A
    deficit ``-projection - offset - tolerance`` can still overflow to ``-inf``. A label from it
    would hide an arithmetic failure, so the function raises instead.
    """
    failed = ~np.isfinite(deficits)
    failed_facets = np.flatnonzero(np.any(failed, axis=0))
    if failed_facets.size == 0:
        return
    facet = int(failed_facets[0])
    query = row_offset + int(np.flatnonzero(failed[:, facet])[0])
    raise ValueError(
        f"facet {facet} deficit of query {query} is not finite, outside the supported numeric "
        "domain; rescale the coordinates or reduce the offsets and the tolerance"
    )


def is_in_convex_hull_linear_programming(
    hull_points: ArrayLike,
    query_points: ArrayLike,
    *,
    tolerance: float = 1e-9,
    options: Mapping[str, object] | None = None,
    hull_vertices_only: bool = False,
) -> tuple[BoolArray, FloatArray]:
    """Classify points by solving for convex-combination weights of the hull points.

    Nonnegative point weights that sum to one are barycentric weights. They express a point as
    a convex combination of the hull points, including in lower-dimensional convex sets.

    Parameters
    ----------
    hull_points, query_points : array_like
        Finite hull generators and queries, one sample per row, with equal widths.
    tolerance : float, default=1e-9
        Nonnegative linear-feasibility tolerance.
    options : mapping, optional
        Options forwarded to SciPy's HiGHS solver.
    hull_vertices_only : bool, default=False
        First reduce the generators to the vertices of their convex hull, found with
        :func:`convex_hull`, and solve each program with these columns only. The generators
        must then span their ambient dimension. The vertices describe the same convex set
        with fewer columns, so each program is smaller: 200 queries against 2000 generators in
        five dimensions ran about 3.5 times faster on the development machine, including the
        hull computation. Tradeoff: the
        solver works on another program, so a query within the feasibility tolerance of the
        hull boundary can change its label, and an inconclusive solver status (NaN score) can
        appear or disappear. The default keeps every generator.

    Returns
    -------
    inside : numpy.ndarray
        True when the solver finds nonnegative weights representing the query.
        False for infeasible or inconclusive solver outcomes.
    score : numpy.ndarray
        Categorical ``-1`` for feasible, ``1`` for infeasible, and NaN for another solver
        status. NaN is inconclusive; it does not prove that the query is outside the hull.

    Raises
    ------
    ValueError
        If the hull has no point or no column, a point is not finite, the widths differ, or
        ``tolerance`` is negative or not finite. With ``hull_vertices_only``, also as for
        :func:`convex_hull`, for example if the generators do not span their ambient dimension.

    Notes
    -----
    Generators may form a segment, plane, or a single point in the space of the supplied
    coordinates. Facet construction is not required. Each query solves one feasibility linear
    program: find ``w >= 0`` with ``sum_j w_j * (p_j - p_0) = q - p_0`` and
    ``sum_j w_j = 1``. Subtracting the first point ``p_0`` makes the constraints independent of
    the coordinate origin. Solver options are fixed for the operation, and the feasibility
    tolerance is bounded below by 1e-10. A supplied ``primal_feasibility_tolerance`` option
    takes precedence over ``tolerance``.
    """

    # SciPy optimization loads on the first linear-programming test.
    from scipy.optimize import linprog

    generators = as_samples(hull_points, name="hull_points")
    queries = as_samples(query_points, name="query_points")
    if generators.shape[0] == 0 or generators.shape[1] == 0:
        raise ValueError("hull_points must contain at least one nonempty point")
    if queries.shape[1] != generators.shape[1]:
        raise ValueError("query_points width must match hull_points")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be nonnegative and finite")
    if hull_vertices_only:
        # Points inside the hull add columns but no new convex combinations.
        generators = generators[np.unique(convex_hull(generators).facets)]
    # Subtract the reference first so the constraints are independent of the coordinate
    # origin.
    origin = generators[0]
    equality_matrix = np.vstack(((generators - origin).T, np.ones(generators.shape[0])))
    objective = np.zeros(generators.shape[0])
    solver_options = dict(options or {})
    solver_options.setdefault("primal_feasibility_tolerance", max(tolerance, 1e-10))
    inside = np.zeros(queries.shape[0], dtype=np.bool_)
    score = np.full(queries.shape[0], np.nan, dtype=np.float64)
    for index, point in enumerate(queries):
        result = linprog(
            objective,
            A_eq=equality_matrix,
            b_eq=np.concatenate((point - origin, [1.0])),
            bounds=(0.0, None),
            method="highs",
            options=solver_options,
        )
        if result.success:
            inside[index], score[index] = True, -1.0
        elif result.status == 2:
            score[index] = 1.0
    return inside, score
