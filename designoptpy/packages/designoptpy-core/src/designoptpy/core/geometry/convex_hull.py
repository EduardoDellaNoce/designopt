# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct convex hulls and classify points by facets or by linear programming.

Terms
-----
The convex hull of a point set is the smallest convex set that contains it. A facet is a
boundary face of a full-dimensional hull in ``d`` coordinates; here every facet is a simplex of
``d`` vertices. Its equation ``[normal, offset]`` has an outward normal, perpendicular to the
facet, and inside points satisfy ``x @ normal + offset <= 0``. The affine rank of a point set
is the dimension of the smallest affine subspace (a point, a line, a plane, and so on) that
contains it. A full-dimensional hull needs an affine rank of ``d``.

Two membership tests
--------------------
The facet test projects the point difference ``q - p`` from a facet reference point ``p`` onto
the facet normal. The facet deficit is the outward part of that projection beyond the plane,
minus a tolerance. A point is inside when every facet deficit is zero or negative. This test
needs the facets of a full-dimensional hull.

The linear-programming test asks whether the query is a convex combination of the hull points:
whether nonnegative weights that sum to one, the barycentric coordinates, reconstruct it. Each
query solves one feasibility linear program. This test needs no facets, so it also works for
a lower-dimensional set such as a segment, a plane, or a single point.

Hull construction
-----------------
SciPy Qhull computes the facets in floating-point arithmetic, so a rounded facet normal can
leave a point slightly outside the plane through the facet vertices. :func:`convex_hull` keeps
each Qhull normal and moves the plane to the outermost point. This plane placement makes the
classifier accept every point that defined the hull. The plane moves only by the Qhull
rounding, so the labels change only for points that close to a facet.

Above three coordinates, Qhull returns a triangulated boundary. A boundary face with more than
``d`` vertices, such as a cubic face of a four-dimensional box, is split into simplices, and
some of them can have zero ``(d - 1)``-dimensional volume. Such a zero-volume (degenerate)
facet defines no unique supporting plane, so :func:`convex_hull` removes it. The decision uses
the rank of the unit edges ``(v_k - v_0) / |v_k - v_0|`` of the facet: unit edges make the
rank depend on the angles between the edges, not on their lengths, so a long and thin valid
facet stays. The other simplices of the face still cover it, and Qhull gives every simplex of
one face the plane of the face. A removed facet therefore repeats the equation of a kept
facet, and the hull, its measure, and its membership stay the same. A plane guard checks this
and raises :class:`HullConsistencyError` when a removed equation matches no kept equation.

Facet projections
-----------------
Every projection uses the local difference ``q - p``, so it does not depend on a common
translation of the coordinates. It adds the coordinate products ``(q_i - p_i) * n_i`` one
coordinate at a time, in coordinate order. A matrix product can choose its summation order
from the array size, so its rounding could depend on the other rows of the call. The fixed
order makes each rounded projection a property of its own query and facet. A stored point
then gets the same projection when it places a plane and when it is classified later, in any
batch. Labels and scores therefore do not depend on how the queries are split into batches:
this is batch independence.

Without an explicit tolerance, the facet test infers a rounding allowance for each query and
facet. It is a forward error bound of the dot product ``(q - p) @ n``, a small multiple of the
floating-point spacing at the larger of two magnitudes: the projected query magnitude
``|q - p| @ |n|`` and the projected hull extent ``|n| @ w``. The extent term covers the
rounding of the facet data and keeps the allowance positive at the reference point. Each
facet uses its own scale, so a long facet of an anisotropic hull does not relax the test of a
short facet. :func:`is_in_convex_hull_with_facet_normal` states the formula.

Supported numeric domain: ordinary engineering magnitudes in double precision. A projection or
an inferred allowance that is not finite raises ValueError that names the facet and the query
row, instead of returning a NaN score and a false label.
:func:`is_in_convex_hull_with_facet_normal` also rejects a deficit that is not finite. An
explicit tolerance uses no allowance, so it gives a correct label also where the allowance
would overflow.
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
from designoptpy.core.choices import parse_choice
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
    """Return the projections without allowances (``hull_extent=None``)."""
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
    """Return the projections and their rounding allowances."""
    ...


def _local_facet_projections(
    queries: FloatArray,
    references: FloatArray,
    normals: FloatArray,
    hull_extent: FloatArray | None,
    *,
    row_offset: int = 0,
) -> tuple[FloatArray, FloatArray | None]:
    """Return the facet projections of the queries and, optionally, their rounding allowances.

    Parameters
    ----------
    queries : numpy.ndarray
        Finite coordinates with shape ``(n_queries, n_dimensions)``.
    references, normals : numpy.ndarray
        Finite facet reference points and normals with shape ``(n_facets, n_dimensions)``.
    hull_extent : numpy.ndarray or None
        Nonnegative coordinate widths ``w``, one per dimension. An infinite width is accepted, and
        the allowance check reports it. None forms no allowance, for an explicit tolerance or a
        plane placement.
    row_offset : int, default=0
        Row number of the first query in a larger query matrix, used in error messages.

    Returns
    -------
    projections : numpy.ndarray
        Projections ``(q - p) @ n`` with shape ``(n_queries, n_facets)``, added in coordinate
        order. A nonunit normal scales them by its length.
    tolerances : numpy.ndarray or None
        Allowances ``max(10, d + 2) * spacing(max(|q - p| @ |n|, |n| @ w, tiny))`` with the same
        shape, or None when ``hull_extent`` is None.

    Raises
    ------
    ValueError
        A projection, or a formed allowance, is not finite. The message names the facet and the
        query row, as :func:`_require_finite_projections` orders them.

    Notes
    -----
    The rounding error of ``sum(d_i * n_i)`` with rounded differences ``d_i`` is at most
    ``gamma_(d+1) * L``, with ``L = sum(|d_i| * |n_i|)``, ``gamma_n = n * u / (1 - n * u)``, and
    the unit roundoff ``u = eps / 2``. The spacing of ``L`` exceeds ``u * L``, so
    ``max(10, d + 2)`` spacings exceed ``gamma_(d+1) * L`` for every practical dimension, and a
    point exactly on a facet plane stays inside.

    The allowance sums ``|d_i| * |n_i|`` with the NumPy sum, whose order depends on the memory
    layout, so the products are stored in row-major order first. The queries are processed in
    blocks of about 65,536 differences, at least one query row each. A block bounds the temporary
    memory and stays in a typical processor cache. It does not change any value.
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
    """Raise for the first facet, in facet order, with a projection or allowance that is not finite.

    Within that facet, a projection failure is reported before an allowance failure. The message
    names the facet and its first failing query row, counted from ``row_offset``. This is the
    report order of a loop over facets, so it does not depend on the vectorized evaluation.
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
    """Project one block of query rows onto every facet, in coordinate order.

    Parameters
    ----------
    queries : numpy.ndarray
        Finite query coordinates with shape ``(n_rows, n_dimensions)``.
    reference_columns, normal_columns : numpy.ndarray
        Facet reference points and normals, transposed to shape ``(n_dimensions, n_facets)``, so
        that each coordinate is one contiguous row.

    Returns
    -------
    numpy.ndarray
        Projections ``sum_i (q_i - p_i) * n_i`` with shape ``(n_rows, n_facets)``. An overflowing
        difference gives an infinite or NaN entry without a warning; the caller checks it.

    Notes
    -----
    Each pass forms the products of one coordinate for every row and facet and adds them to the
    running sums. Every projection receives the same operations in the same order as in a loop
    over facets, so the rounded values are equal. A pass needs no array of all differences.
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
        Finite coordinates with shape ``(n_queries, n_dimensions)``, at least one row.
    references, normals : numpy.ndarray
        Finite facet reference points and normals with shape ``(n_facets, n_dimensions)``.

    Returns
    -------
    smallest, largest : numpy.ndarray
        Column minimum and maximum, with shape ``(n_facets,)``, of the projections of
        :func:`_local_facet_projections`.

    Raises
    ------
    ValueError
        A projection is not finite, with the message of :func:`_local_facet_projections` over all
        rows.

    Notes
    -----
    A plane placement needs only the extreme projection of each facet. Reducing each block of rows
    at once holds one block instead of the complete query-by-facet matrix. Each projection
    depends only on its own row and facet, so the blockwise extremes equal those of the complete
    matrix.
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
    """Hull facets disagree with their points by more than the rounding allowance.

    :class:`ConvexPolytope` raises it when an equation does not pass through its facet vertices,
    or when a point lies outside a facet. :func:`convex_hull` also raises it when Qhull fails or a
    removed zero-volume facet has no kept facet in its plane. It is a ``ValueError``.

    For a nearly degenerate point set, a rounded facet normal can leave a facet vertex farther from
    its plane than the allowance. A caller that computes the hull from its own points can therefore
    report the hull as unavailable. A caller that supplies the equations has supplied invalid hull
    data.
    """


@dataclass(frozen=True, slots=True, eq=False)
class ConvexPolytope(ImmutableArrayRecord):
    """Full-dimensional convex hull with its outward facet equations.

    A point is inside when it satisfies every facet inequality. Construction checks that each
    facet agrees with the points, and places the classification planes so that every stored point
    classifies inside, also with zero tolerance and in any batch. The arrays are independent,
    read-only copies.

    Parameters
    ----------
    points : array_like
        Finite hull-generator points with shape ``(n_points, n_dimensions)``, at least one
        column.
    facets : array_like of int
        Zero-based vertex indices with shape ``(n_facets, n_dimensions)``, one row per facet, at
        least one row. The rows must hold every facet of the hull; see Notes.
    equations : array_like
        Outward facet equations ``[normal, offset]`` with shape ``(n_facets, n_dimensions + 1)``.
        Inside points satisfy ``point @ normal + offset <= 0``. Every normal is nonzero.
    measure : float
        Length, area, volume, or hypervolume, in ``[0, +inf]``. ``+inf`` means that the measure
        exceeds the float64 range; the facets stay valid.

    Raises
    ------
    HullConsistencyError
        A facet vertex has a residual larger in magnitude than the allowance, or a point has a
        positive residual larger than the allowance.
    ValueError
        The arrays are not finite or do not describe facets of the point dimension, an index is
        invalid, a normal is zero, or the measure is negative or NaN.

    Notes
    -----
    The residual of a point ``x`` on a facet is ``x @ normal + offset``. The allowance is
    ``64 * eps`` times the largest of ``|x| @ |normal|``, ``|offset|``, and
    ``|normal| @ ptp(points)``. Qhull computes each facet from coordinate differences across the
    hull, so its rounding error grows with the hull extent ``ptp(points)``; without that term, a
    point at the origin would get a zero allowance. The residual arithmetic alone rounds by at most
    about ``2 * (d + 1) * u`` times this magnitude, with ``u = eps / 2``, so the allowance leaves
    room for the Qhull error up to about 60 dimensions. The check validates the facets; it does not
    decide membership.

    Each classification plane lies at the farther of the stored plane and the largest projection
    of a stored point, measured from the first vertex of the facet. The two positions differ by at
    most the allowance.

    The checks are local, so they do not detect a missing facet: each remaining plane is still
    correct. Classification would then accept points beyond the missing facet, and the region
    could be larger than the hull or unbounded. A completeness check would repeat the Qhull work,
    so construct the polytope with :func:`convex_hull` or from a complete hull computation. The
    measure is not checked against the facets, because it can overflow while every facet is
    representable: the six-dimensional simplex with edges ``1e60`` has volume ``1e360 / 720``.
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
        """Validate the hull, place the classification planes, and store read-only copies.

        The class docstring states the domains, the checks, and the plane placement.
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
        """Number of coordinates, which this full-dimensional hull also spans."""

        return int(self.points.shape[1])

    @property
    def inward_normals(self) -> FloatArray:
        """Inward facet normals: the negated outward normals of :attr:`equations`."""

        return -self.equations[:, :-1]

    def facet_deficits(
        self,
        samples: ArrayLike,
        *,
        tolerance: float | None = None,
    ) -> FloatArray:
        """Return the deficit of every sample at every facet.

        The deficit is the projection from the first vertex of the facet onto its outward
        normal, minus the projection of the classification plane, minus the tolerance. For a
        unit normal, the projection is the signed outward distance.

        Parameters
        ----------
        samples : array_like
            Finite query points with one sample per row and ``dimension`` columns.
        tolerance : float, optional
            Nonnegative, finite absolute tolerance in projection units. None infers a rounding
            allowance for each sample and facet, as in :func:`is_in_convex_hull_with_facet_normal`,
            with the hull extent ``ptp(points)`` as the coordinate range.

        Returns
        -------
        numpy.ndarray
            Matrix with shape ``(n_samples, n_facets)``. A zero or negative entry means that the
            sample satisfies that facet.
            :class:`~designoptpy.core.evaluation.DeficitScoringPolicy` can aggregate it into one
            score per sample.

        Raises
        ------
        ValueError
            The samples are not finite, their width differs from :attr:`dimension`,
            ``tolerance`` is negative or not finite, a facet projection is not finite, or, with
            an inferred tolerance, an allowance is not finite.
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
        """Classify points by their facet deficits.

        Parameters
        ----------
        samples : array_like
            Finite query points with one sample per row and ``dimension`` columns.
        tolerance : float, optional
            As for :meth:`facet_deficits`.

        Returns
        -------
        inside : numpy.ndarray
            Inclusive membership: True when every facet deficit is zero or negative.
        score : numpy.ndarray
            Largest facet deficit of each row. The deficit includes the tolerance, so a nonpositive
            score means inside and a positive score means outside.

        Raises
        ------
        ValueError
            As for :meth:`facet_deficits`.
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
        """Classify points with the linear-programming test against the hull points.

        The method form of :func:`is_in_convex_hull_linear_programming`, which documents the
        parameters, results, and errors.

        Parameters
        ----------
        hull_vertices_only : bool, default=False
            Use only the facet vertices of this polytope as generators. The stored facets
            already name them, so no hull computation runs. The tradeoff is that of
            :func:`is_in_convex_hull_linear_programming`.
        """

        generators = self.points[np.unique(self.facets)] if hull_vertices_only else self.points
        return is_in_convex_hull_linear_programming(
            generators, samples, tolerance=tolerance, options=options
        )


def compute_affine_rank(points: ArrayLike) -> int | None:
    """Return the affine rank of a point set: the number of independent directions it spans.

    Parameters
    ----------
    points : array_like
        Finite real matrix with shape ``(n_points, n_dimensions)``, one point per row, with at
        least one column. Zero rows are allowed.

    Returns
    -------
    int or None
        The affine rank, in ``[0, n_dimensions]``. None means that the rank is unavailable,
        because an offset or a singular value exceeds the float64 range. None is never a rank of 0.

    Raises
    ------
    ValueError
        ``points`` is not real, not finite, not two-dimensional, or has no column.

    Notes
    -----
    Steps:

    1. No point: the rank is 0.
    2. One coordinate: the rank is 1 when ``min < max`` and 0 when all points are equal. No
       tolerance is needed. An infinite length ``max - min`` is unavailable.
    3. More coordinates: the offsets ``x_i - x_0`` from the first row span the directions of the
       affine subspace, so the affine rank is the matrix rank of the offsets. The rank is the count
       of singular values ``s_k > s_max * (max(n_points, n_dimensions) * eps)``. A nonfinite offset
       or singular value is unavailable.

    The singular value decomposition (SVD) computes the singular values with a rounding error of
    about ``eps * s_max`` times a factor that grows with the matrix size. A smaller singular value
    describes a direction that the arithmetic cannot tell apart from zero. The tolerance is the
    default of ``numpy.linalg.matrix_rank``. Its small factor is formed first, so a finite
    ``s_max`` cannot overflow the product.

    Limits:

    - Finite offsets can give an infinite singular value. For example, the row ``(0, 0)``, ten
      rows ``(8e307, 0)``, and the row ``(0, 8e307)`` have finite offsets, but the first singular
      value ``sqrt(10) * 8e307`` exceeds the float64 range. The rank would come out too low, so
      the function returns None instead.
    - The tolerance grows with the row count, so repeated points can lower the rank of a thin
      set. At the tolerance boundary, the choice of the first row can also change the result.
    - The coordinates are not scaled, so coordinates with strongly different units can hide a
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
    """Construct the convex hull of points that span all coordinate directions.

    SciPy Qhull supplies the facets and the measure; one coordinate uses the two extreme points.
    The module docstring explains the plane placement and the removal of zero-volume facets.

    Parameters
    ----------
    points : array_like
        Finite matrix with at least one row and one column, one point per row. The points must
        span all coordinate directions.

    Returns
    -------
    ConvexPolytope
        Hull facets, outward equations, and measure. Each plane passes through the outermost
        point, ``offset = -max(points @ normal)``, so every point satisfies its facets in the
        arithmetic of :class:`ConvexPolytope`. Above three coordinates, every facet has unit-edge
        rank ``d - 1``, so :func:`find_facet_reference_point_normal` accepts it. The measure is
        ``+inf`` when it exceeds the float64 range. The triangulation of a face, and so the facet
        count, is not part of the contract.

    Raises
    ------
    ValueError
        The points are empty or span fewer directions than coordinates. The rank test is
        :func:`compute_affine_rank` on the unique rows, and the message states the rank. Also
        raised when that rank is unavailable, because the point offsets exceed the float64 range.
    HullConsistencyError
        Qhull cannot construct a nondegenerate hull, the facets fail the :class:`ConvexPolytope`
        checks, or a removed zero-volume facet has no kept facet with the same equation. For
        points that pass the rank test, rounding in the facet computation causes these failures.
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
    """Return the facet indices and the measure of the hull from :func:`convex_hull`.

    Parameters
    ----------
    points : array_like
        Points that span all coordinate directions.

    Returns
    -------
    facet_indices : numpy.ndarray
        New array of zero-based vertex indices, one row per facet.
    measure : float
        Hull length, area, volume, or hypervolume; ``+inf`` above the float64 range.

    Raises
    ------
    ValueError, HullConsistencyError
        As for :func:`convex_hull`.
    """

    hull = convex_hull(points)
    return hull.facets.copy(), hull.measure


def _face_point_preference(value: str) -> FacePointPreference:
    """Return ``"center"`` or ``"vertex"`` under the choice-name rule, or raise ValueError."""

    return parse_choice(value, ("center", "vertex"), name="face_point_preference")


def find_facet_reference_point_normal(
    facet_vertices: ArrayLike,
    facet_indices: ArrayLike,
    *,
    face_point_preference: FacePointPreference = "center",
) -> tuple[FloatArray, FloatArray]:
    """Return a reference point and a unit normal for each indexed facet.

    Parameters
    ----------
    facet_vertices : array_like
        Finite vertices with ``n_dimensions`` columns, one per row.
    facet_indices : array_like of int
        Zero-based vertex indices, one row of exactly ``n_dimensions`` vertices per facet.
    face_point_preference : {"center", "vertex"}, default="center"
        Reference point of each facet: the mean of its vertices, computed as ``sum(x / n)`` so
        that it stays finite near the float64 limit, or its first indexed vertex.

    Returns
    -------
    reference_points, normals : numpy.ndarray
        One reference point and one unit normal per facet. The sign of a normal is arbitrary; use
        :func:`find_convex_hull_facet_normal_inside` for inward normals. In one coordinate, every
        normal is ``+1``.

    Raises
    ------
    ValueError
        An index or ``face_point_preference`` is invalid, a reference point is not finite, or a
        facet is degenerate: an edge is zero or not finite (also when an edge difference
        overflows), the unit edges have a rank below ``n_dimensions - 1``, or no finite nonzero
        normal results. The message names the first failing facet.

    Notes
    -----
    The edges ``v_k - v_0`` from the first vertex span the facet. The singular value
    decomposition (SVD) of the unit edges gives the one direction perpendicular to every edge of
    a full-rank facet. Unit edges make the rank test depend on the angles between the edges, not
    on their lengths, so a facet with edges of length 1e10 and 1e-10 passes.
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
    """Return the unit edges of each facet and flag the facets that span too few directions.

    Parameters
    ----------
    facet_points : numpy.ndarray
        Finite stacked facet vertices with shape ``(n_facets, d, d)``, ``d >= 2``. Row ``f`` holds
        the ``d`` vertices of facet ``f``.

    Returns
    -------
    edge_failed : numpy.ndarray
        Bool flags with shape ``(n_facets,)``: an edge is zero or not finite.
    rank_failed : numpy.ndarray
        Bool flags with shape ``(n_facets,)``: the unit edges have a rank below ``d - 1``. False
        where ``edge_failed`` is True, because such a facet has no unit edges.
    unit_edges : numpy.ndarray
        Unit edges with shape ``(n_usable, d - 1, d)`` of the facets without an edge failure, in
        facet order.

    Notes
    -----
    Each edge ``v_k - v_0`` is divided by its largest absolute entry before its Euclidean norm is
    taken. The scaled entries lie in ``[-1, 1]``, so the squares cannot overflow or underflow, and
    an edge of length 1e200 or 1e-200 gets a unit direction. The rank is that of
    ``numpy.linalg.matrix_rank``.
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
    """Return the Euclidean length of each row of a matrix of real vectors.

    Notes
    -----
    The stacked matrix product uses the dot-product routine of ``numpy.linalg.norm`` of one row,
    so each length has the bits of a loop over the rows. ``numpy.linalg.norm(vectors, axis=1)``
    sums the squares in another order and can differ in the last bit.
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
    """Construct a hull and return its facet reference points, inward unit normals, and offsets.

    Parameters
    ----------
    points : array_like
        Points that span all coordinate directions.
    face_point_preference : {"center", "vertex"}, default="center"
        Reference point of each facet, as in :func:`find_facet_reference_point_normal`. It is
        checked before any hull work.

    Returns
    -------
    facet_points, inward_normals : numpy.ndarray
        One reference point and one inward unit normal per facet.
    facet_indices : numpy.ndarray
        Zero-based vertex indices of the hull facets.
    measure : float
        Hull measure in the input units; ``+inf`` above the float64 range.
    facet_offsets : numpy.ndarray
        Nonnegative outward plane shift of each facet, in projection units:
        ``max(0, max over the points x of -(x - p) @ n)``. Pass it as ``facet_offset`` to
        :func:`is_in_convex_hull_with_facet_normal`; every input point then classifies inside for
        any nonnegative tolerance.

    Raises
    ------
    ValueError
        ``face_point_preference`` is neither ``"center"`` nor ``"vertex"``, before any hull work.
    ValueError, HullConsistencyError
        As for :func:`convex_hull` and :func:`find_facet_reference_point_normal`.

    Notes
    -----
    The mean of the points, computed as ``sum(x / n)``, lies inside the hull. A normal that points
    away from it is reversed. The offsets are the plane placement of the module docstring; for a
    valid hull they are at the rounding level.

    Both reference-point choices name a point on the same facet plane, so the normals, the facet
    indices, and the measure do not depend on the choice. Only the rounding changes. A vertex
    reference is an input row, so the plane passes exactly through it. A center reference is
    rounded, but nearby queries have smaller distances ``|q - p|``. The offsets and the inferred
    tolerance of :func:`is_in_convex_hull_with_facet_normal` depend on the reference: through the
    distances ``|q - p|``, and by default through the range ``ptp(facet_points)``. Pass
    ``coordinate_range=numpy.ptp(points, axis=0)`` to remove the second effect. Labels can
    therefore differ between the choices only within the rounding allowance of a facet plane.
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
    """Classify points against facet reference points and inward normals.

    For facet reference ``p``, inward normal ``n``, offset ``o``, and tolerance ``t``, the deficit
    of query ``q`` is ``-(q - p) @ n - o - t``. A point is inside when every deficit is zero or
    negative. The module docstring explains the projections and batch independence.

    Parameters
    ----------
    facet_points, inward_normals : array_like
        Finite matrices of equal shape ``(n_facets, n_dimensions)``, one reference point and one
        inward normal per facet, with at least one facet and one coordinate. Every normal row has a
        nonzero entry. A nonunit normal scales the projections by its length.
    query_points : array_like
        Finite matrix with shape ``(n_queries, n_dimensions)``, one sample per row. Zero rows are
        allowed and give empty results; the variant policy then scores a ``(0, n_facets)``
        matrix.
    tolerance : float, optional
        Nonnegative, finite absolute tolerance in projection units. None infers a tolerance for
        each query and facet; see Notes. An explicit tolerance forms no inferred tolerance, so its
        finite deficits give correct labels also where the inferred one would overflow.
    facet_offset : array_like, optional
        Nonnegative, finite outward shift of each facet plane, in projection units, one per facet.
        None shifts no plane. The offsets of :func:`find_convex_hull_facet_normal_inside` make
        every hull point classify inside.
    coordinate_range : array_like, optional
        One nonnegative, finite range ``w`` per coordinate for the inferred tolerance. None uses
        ``ptp(facet_points)``. A caller that knows the hull points passes their range, so the
        tolerance does not depend on which reference points the facets use. It cannot be combined
        with ``tolerance``.
    compute_variant_score : bool, default=False
        True scores the deficit matrix with ``variant_score_policy`` instead of taking the largest
        deficit. The labels do not change.
    variant_score_policy : DeficitScoringPolicy, optional
        Scorer of the variant score. None selects ``DeficitScoringPolicy()``. A weight vector needs
        one weight per facet.
    membership_batch_size : int, optional
        Largest number of query rows per deficit batch, at least 1. The variant policy scores each
        batch separately, so a custom scorer must score each row from its own deficits. None gives
        the variant policy every row in one call. Without the variant score, a batch also holds at
        most ``max(1, 2**21 // n_facets)`` rows, about 16 MiB per float64 matrix. Labels and scores
        do not depend on the batch size.

    Returns
    -------
    inside : numpy.ndarray
        Membership labels with shape ``(n_queries,)``.
    score : numpy.ndarray
        Largest deficit of each row, or the variant score, with shape ``(n_queries,)``. A
        nonpositive largest deficit means inside.

    Raises
    ------
    TypeError
        ``variant_score_policy`` is neither a DeficitScoringPolicy nor None, or
        ``membership_batch_size`` is a bool or not an int.
    ValueError
        An array is not finite or has an incompatible shape, there is no facet or coordinate, a
        normal row is zero, ``tolerance``, ``facet_offset``, or ``coordinate_range`` is invalid,
        ``coordinate_range`` is combined with ``tolerance``, or ``membership_batch_size`` is below
        1. Also raised when a projection, an inferred tolerance, or a deficit is not finite (for
        example, when a large offset and tolerance overflow); the message names the facet and the
        row of ``query_points``, in the first failing batch. The variant policy raises ValueError
        for invalid weights or scorer results.

    Notes
    -----
    The inferred tolerance of facet ``f`` and query ``q`` is
    ``max(10, d + 2) * spacing(max(|q - p_f| @ |n_f|, |n_f| @ w, tiny))``, for ``d`` dimensions
    and the smallest positive normal float64 ``tiny``. It bounds the rounding error of the dot
    product ``(q - p_f) @ n_f`` (see the module docstring). Each facet uses its own scale, so a
    point beyond the rounding error of a short facet is outside, also when another coordinate of
    the hull is much wider.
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
    """Raise for the first facet, in facet order, with a deficit that is not finite.

    The projections, allowances, offsets, and tolerance are finite when this check runs, but the
    deficit ``-projection - offset - tolerance`` can still overflow. A label from it would hide an
    arithmetic failure. The message names the facet and its first failing query row, counted from
    ``row_offset``.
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

    Each query solves one feasibility linear program with the SciPy HiGHS solver: find ``w >= 0``
    with ``sum_j w_j * (p_j - p_0) = q - p_0`` and ``sum_j w_j = 1``. Subtracting the first point
    ``p_0`` makes the constraints independent of the coordinate origin. The generators can span
    fewer directions than coordinates, for example a segment, a plane, or one point.

    Parameters
    ----------
    hull_points, query_points : array_like
        Finite generators and queries, one point per row, with equal widths. At least one
        generator and one column.
    tolerance : float, default=1e-9
        Nonnegative, finite feasibility tolerance. The solver receives
        ``max(tolerance, 1e-10)`` as ``primal_feasibility_tolerance``.
    options : mapping, optional
        Options of the HiGHS solver of ``scipy.optimize.linprog``. A supplied
        ``primal_feasibility_tolerance`` takes precedence over ``tolerance``.
    hull_vertices_only : bool, default=False
        True first reduces the generators to the vertices of their convex hull, found with
        :func:`convex_hull`. The generators must then span all coordinate directions. The vertices
        describe the same convex set with fewer columns, so each program is smaller: 200 queries
        against 2000 generators in five dimensions ran about 3.5 times faster on the development
        machine, including the hull computation. Tradeoff: the solver works on another program,
        so a query within the feasibility tolerance of the boundary can change its label, and an
        inconclusive status (NaN score) can appear or disappear.

    Returns
    -------
    inside : numpy.ndarray
        True when the solver finds nonnegative weights that reconstruct the query. False for an
        infeasible or an inconclusive outcome.
    score : numpy.ndarray
        ``-1`` for feasible, ``1`` for infeasible, and NaN for another solver status. NaN is
        inconclusive; it does not prove that the query is outside the hull.

    Raises
    ------
    ValueError
        There is no generator or no column, a point is not finite, the widths differ, or
        ``tolerance`` is negative or not finite. With ``hull_vertices_only``, also as for
        :func:`convex_hull`.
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
