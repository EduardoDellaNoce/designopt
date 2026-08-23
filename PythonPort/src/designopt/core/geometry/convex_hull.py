"""Convex-hull construction and membership queries.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull as ScipyConvexHull
from scipy.spatial import QhullError

from designopt.core.arrays import BoolArray, FloatArray, IntArray, as_samples
from designopt.core.evaluation import deficit_to_label_score


@dataclass(frozen=True, slots=True)
class ConvexPolytope:
    """A full-dimensional convex hull with outward facet equations.

    Parameters
    ----------
    points : array_like
        Finite hull-generator points with shape ``(n_points, n_dimensions)``.
    facets : array_like of int
        Zero-based vertex indices, one row per facet.
    equations : array_like
        Outward hyperplane coefficients ``[normal, offset]``. Interior points
        satisfy ``point @ normal + offset <= 0``.
    measure : float
        Nonnegative length, area, volume, or higher-dimensional hypervolume.
    """

    points: FloatArray
    facets: IntArray
    equations: FloatArray
    measure: float

    def __post_init__(self) -> None:
        """Validate and copy points, facets, equations, and measure."""
        points = as_samples(self.points)
        facets = np.asarray(self.facets, dtype=np.int64)
        equations = np.asarray(self.equations, dtype=np.float64)
        if facets.ndim != 2 or equations.ndim != 2:
            raise ValueError("facets and equations must be matrices")
        if equations.shape[1] != points.shape[1] + 1 or facets.shape[0] != equations.shape[0]:
            raise ValueError("facet arrays are inconsistent with hull dimension")
        if not np.isfinite(self.measure) or self.measure < 0.0:
            raise ValueError("measure must be nonnegative and finite")
        object.__setattr__(self, "points", points.copy())
        object.__setattr__(self, "facets", facets.copy())
        object.__setattr__(self, "equations", equations.copy())

    @property
    def dimension(self) -> int:
        """Return the ambient and full affine dimension of the hull.

        Returns
        -------
        int
            Number of coordinates in each hull point.
        """

        return int(self.points.shape[1])

    @property
    def inward_normals(self) -> FloatArray:
        """Return facet normals pointing into the hull.

        Returns
        -------
        numpy.ndarray
            Matrix of shape ``(n_facets, dimension)`` obtained by reversing the
            outward normals stored in :attr:`equations`.
        """

        return -self.equations[:, :-1]

    def classify(
        self,
        samples: object,
        *,
        tolerance: float | None = None,
    ) -> tuple[BoolArray, FloatArray]:
        """Classify samples with facet equations.

        Parameters
        ----------
        samples : array_like
            Sample-major query points.
        tolerance : float, optional
            Nonnegative absolute facet tolerance. If omitted, a row-wise
            floating-point tolerance is derived from projected magnitudes.

        Returns
        -------
        inside : numpy.ndarray
            Inclusive hull-membership labels.
        score : numpy.ndarray
            Maximum outward facet projection; negative values lie inside.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match hull dimension")
        projection = points @ self.equations[:, :-1].T + self.equations[:, -1]
        score = np.max(projection, axis=1)
        if tolerance is None:
            scale = np.max(np.abs(projection), axis=1)
            row_tolerance = 10.0 * np.spacing(np.maximum(scale, 1.0))
        else:
            if not np.isfinite(tolerance) or tolerance < 0.0:
                raise ValueError("tolerance must be nonnegative and finite")
            row_tolerance = np.full(points.shape[0], tolerance)
        return np.asarray(score <= row_tolerance, dtype=np.bool_), score

    def classify_linear_programming(
        self,
        samples: object,
        *,
        tolerance: float = 1e-9,
        options: Mapping[str, object] | None = None,
    ) -> tuple[BoolArray, FloatArray]:
        """Classify by solving for nonnegative barycentric coordinates.

        Parameters
        ----------
        samples : array_like
            Sample-major query points with ``dimension`` columns.
        tolerance : float, default=1e-9
            Nonnegative feasibility tolerance passed to the HiGHS solver,
            bounded below by ``1e-10``.
        options : mapping, optional
            Additional SciPy ``linprog`` options. A supplied primal-feasibility
            tolerance is preserved.

        Returns
        -------
        inside : numpy.ndarray
            Boolean membership vector, true when a nonnegative barycentric
            representation was found.
        score : numpy.ndarray
            Categorical values ``-1`` for feasible, ``1`` for infeasible, and
            NaN when the solver returns another status.

        A query is inside when it can be represented as a convex combination
        of ``points``. Scores are ``-1`` for feasible, ``1`` for infeasible,
        and NaN when the linear solver returns another status.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match hull dimension")
        if tolerance < 0.0 or not np.isfinite(tolerance):
            raise ValueError("tolerance must be nonnegative and finite")
        equality_matrix = np.vstack((self.points.T, np.ones(self.points.shape[0])))
        inside = np.zeros(points.shape[0], dtype=np.bool_)
        score = np.full(points.shape[0], np.nan, dtype=np.float64)
        for index, point in enumerate(points):
            solver_options = dict(options or {})
            solver_options.setdefault("primal_feasibility_tolerance", max(tolerance, 1e-10))
            result = linprog(
                np.zeros(self.points.shape[0]),
                A_eq=equality_matrix,
                b_eq=np.concatenate((point, [1.0])),
                bounds=(0.0, None),
                method="highs",
                options=solver_options,
            )
            if result.success:
                inside[index], score[index] = True, -1.0
            elif result.status == 2:
                inside[index], score[index] = False, 1.0
        return inside, score


def convex_hull(points: object) -> ConvexPolytope:
    """Construct a full-dimensional convex hull.

    Parameters
    ----------
    points : array_like
        Nonempty finite sample matrix spanning its ambient dimension.

    Returns
    -------
    ConvexPolytope
        Hull facets, outward equations, and measure. One-dimensional input uses
        the extrema as facets; higher dimensions use SciPy/Qhull.

    Raises
    ------
    ValueError
        If points are empty, affinely degenerate, or Qhull cannot construct a
        nondegenerate hull.
    """

    samples = as_samples(points)
    if samples.shape[0] == 0 or samples.shape[1] == 0:
        raise ValueError("points must be nonempty")
    unique = np.unique(samples, axis=0)
    dimension = samples.shape[1]
    if np.linalg.matrix_rank(unique - unique[0]) < dimension:
        raise ValueError("points must span their ambient dimension")
    if dimension == 1:
        lower_index = int(np.argmin(samples[:, 0]))
        upper_index = int(np.argmax(samples[:, 0]))
        lower, upper = samples[lower_index, 0], samples[upper_index, 0]
        facets = np.asarray([[lower_index], [upper_index]], dtype=np.int64)
        equations = np.asarray([[-1.0, lower], [1.0, -upper]], dtype=np.float64)
        return ConvexPolytope(samples, facets, equations, float(upper - lower))
    try:
        hull = ScipyConvexHull(samples)
    except QhullError as error:
        raise ValueError("unable to construct a nondegenerate convex hull") from error
    return ConvexPolytope(
        samples,
        np.asarray(hull.simplices, dtype=np.int64),
        np.asarray(hull.equations, dtype=np.float64),
        float(hull.volume),
    )


def compute_convex_hull(points: object) -> tuple[IntArray, float]:
    """Return convex-hull facet indices and measure.

    Parameters
    ----------
    points : array_like
        Full-dimensional generator points.

    Returns
    -------
    facet_indices : numpy.ndarray
        Zero-based vertex indices, one row per facet.
    measure : float
        Hull length, area, volume, or hypervolume.

    Notes
    -----
    This is the tuple-returning form of :func:`convex_hull`. Indices are
    intentionally zero-based.
    """

    hull = convex_hull(points)
    return hull.facets.copy(), hull.measure


def find_facet_reference_point_normal(
    facet_vertices: object,
    facet_indices: object,
    *,
    face_point_preference: str = "center",
) -> tuple[FloatArray, FloatArray]:
    """Express indexed facets as reference points and unoriented unit normals.

    Parameters
    ----------
    facet_vertices : array_like
        Available vertices with ``n_dimensions`` columns.
    facet_indices : array_like of int
        Zero-based matrix with exactly ``n_dimensions`` vertices per facet.
    face_point_preference : {"center", "vertex"}, default="center"
        Use each facet centroid or its first indexed vertex as reference point.

    Returns
    -------
    reference_points, normals : numpy.ndarray
        One reference point and unit normal per facet. Normal signs are
        arbitrary; use :func:`find_convex_hull_facet_normal_inside` when inward
        orientation is required.
    """

    vertices = as_samples(facet_vertices)
    indices = np.asarray(facet_indices, dtype=np.int64)
    if indices.ndim != 2 or indices.shape[1] != vertices.shape[1]:
        raise ValueError("facet_indices must have one vertex per ambient dimension")
    if np.any(indices < 0) or np.any(indices >= vertices.shape[0]):
        raise ValueError("facet_indices contain an invalid zero-based vertex index")
    preference = face_point_preference.casefold().replace("_", "-")
    if preference not in {"center", "vertex"}:
        raise ValueError("face_point_preference must be 'center' or 'vertex'")
    facet_points = vertices[indices]
    reference = facet_points[:, 0] if preference == "vertex" else np.mean(facet_points, axis=1)
    dimension = vertices.shape[1]
    normals = np.empty((indices.shape[0], dimension), dtype=np.float64)
    if dimension == 1:
        normals.fill(1.0)
        return np.asarray(reference, dtype=np.float64), normals
    for row, points in enumerate(facet_points):
        edges = points[1:] - points[0]
        if np.linalg.matrix_rank(edges) < dimension - 1:
            raise ValueError(f"facet {row} is degenerate")
        _, _, right = np.linalg.svd(edges, full_matrices=True)
        normal = right[-1]
        magnitude = float(np.linalg.norm(normal))
        if not np.isfinite(magnitude) or magnitude <= np.finfo(float).eps:
            raise ValueError(f"facet {row} does not define a finite nonzero normal")
        normals[row] = normal / magnitude
    return np.asarray(reference, dtype=np.float64), normals


def find_convex_hull_facet_normal_inside(
    points: object,
) -> tuple[FloatArray, FloatArray, IntArray, float]:
    """Construct a hull and return facet points with inward unit normals.

    Parameters
    ----------
    points : array_like
        Full-dimensional hull generator points.

    Returns
    -------
    facet_points, inward_normals : numpy.ndarray
        One reference point and oriented unit normal per facet.
    facet_indices : numpy.ndarray
        Zero-based hull-facet vertex indices.
    measure : float
        Hull measure in the input coordinate units.
    """

    samples = as_samples(points)
    indices, measure = compute_convex_hull(samples)
    facet_points, normals = find_facet_reference_point_normal(samples, indices)
    center = np.mean(samples, axis=0)
    outward = np.einsum("ij,ij->i", facet_points - center, normals) > 0
    normals[outward] *= -1
    return facet_points, normals, indices, measure


def find_triangulation_facets(
    simplex_indices: object,
) -> tuple[IntArray, BoolArray, IntArray]:
    """Extract facets and a free boundary from a simplex triangulation.

    Parameters
    ----------
    simplex_indices : array_like of int
        Nonnegative zero-based simplex vertices, one simplex per row.

    Returns
    -------
    facets : numpy.ndarray
        Sorted unique facets obtained by deleting one vertex from each simplex.
    is_free_boundary : numpy.ndarray
        True for facets occurring in exactly one simplex.
    boundary_vertices : numpy.ndarray
        Sorted unique vertex indices belonging to free-boundary facets.
    """

    simplices_raw = np.asarray(simplex_indices)
    if simplices_raw.ndim != 2 or simplices_raw.shape[1] < 2:
        raise ValueError("simplex_indices must be a matrix with at least two columns")
    simplices = np.asarray(simplices_raw, dtype=np.int64)
    if not np.array_equal(simplices, simplices_raw) or np.any(simplices < 0):
        raise ValueError("simplex_indices must contain nonnegative integers")
    facet_rows = np.asarray(
        [
            tuple(sorted(simplex[index] for index in selection))
            for simplex in simplices
            for selection in combinations(range(simplices.shape[1]), simplices.shape[1] - 1)
        ],
        dtype=np.int64,
    )
    unique, counts = np.unique(facet_rows, axis=0, return_counts=True)
    free = np.asarray(counts == 1, dtype=np.bool_)
    boundary = np.unique(unique[free]).astype(np.int64, copy=False)
    return unique, free, boundary


def is_in_convex_hull_with_facet_normal(
    facet_points: object,
    inward_normals: object,
    query_points: object,
    *,
    tolerance: float | None = None,
    compute_variant_score: bool = False,
) -> tuple[BoolArray, FloatArray]:
    """Classify points from inward-oriented facet point/normal pairs.

    Parameters
    ----------
    facet_points, inward_normals : array_like
        Equally shaped matrices with one reference point and inward normal per
        facet.
    query_points : array_like
        Sample-major query matrix.
    tolerance : float, optional
        Nonnegative projection tolerance; inferred from magnitudes when omitted.
    compute_variant_score : bool, default=False
        Use :func:`~designopt.core.evaluation.deficit_to_label_score` instead of
        the maximum facet deficit.

    Returns
    -------
    inside : numpy.ndarray
        Boolean membership labels.
    score : numpy.ndarray
        Maximum facet deficit, or the variant aggregate score.
    """

    references = as_samples(facet_points)
    normals = as_samples(inward_normals)
    queries = as_samples(query_points)
    if references.shape != normals.shape or queries.shape[1] != references.shape[1]:
        raise ValueError("facet and query dimensions are incompatible")
    facet_projection = np.einsum("ij,ij->i", references, normals)
    query_projection = queries @ normals.T
    if tolerance is None:
        scale = (
            float(np.max(np.abs(np.concatenate((facet_projection, query_projection.reshape(-1))))))
            if references.size or queries.size
            else 0.0
        )
        tolerance_value = 10 * np.spacing(scale)
    else:
        if tolerance < 0 or not np.isfinite(tolerance):
            raise ValueError("tolerance must be finite and nonnegative")
        tolerance_value = tolerance
    deficits = facet_projection[None, :] - query_projection - tolerance_value
    if compute_variant_score:
        return deficit_to_label_score(deficits)
    return np.all(deficits <= 0, axis=1), np.max(deficits, axis=1)


def is_in_convex_hull_linear_programming(
    hull_points: object,
    query_points: object,
    *,
    tolerance: float = 1e-9,
    options: Mapping[str, object] | None = None,
) -> tuple[BoolArray, FloatArray]:
    """Classify query points by nonnegative barycentric feasibility.

    Parameters
    ----------
    hull_points, query_points : array_like
        Hull generators and sample-major queries with equal widths.
    tolerance : float, default=1e-9
        Nonnegative linear-feasibility tolerance.
    options : mapping, optional
        Options forwarded to SciPy's HiGHS solver.

    Returns
    -------
    inside, score : numpy.ndarray
        Membership mask and categorical ``-1``/``1``/NaN solver score.

    This convenience function constructs :class:`ConvexPolytope` from
    ``hull_points`` and delegates to
    :meth:`ConvexPolytope.classify_linear_programming`.
    """

    return convex_hull(hull_points).classify_linear_programming(
        query_points,
        tolerance=tolerance,
        options=options,
    )
