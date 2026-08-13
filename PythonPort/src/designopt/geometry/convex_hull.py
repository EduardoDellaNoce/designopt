"""Convex-hull construction and membership queries.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull as ScipyConvexHull
from scipy.spatial import QhullError

from designopt.core._arrays import BoolArray, FloatArray, IntArray, as_samples


@dataclass(frozen=True, slots=True)
class ConvexPolytope:
    """A full-dimensional convex hull with outward facet equations."""

    points: FloatArray
    facets: IntArray
    equations: FloatArray
    measure: float

    def __post_init__(self) -> None:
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
        """Affine/full dimension of the hull."""

        return int(self.points.shape[1])

    @property
    def inward_normals(self) -> FloatArray:
        """Unit facet normals pointing into the hull."""

        return -self.equations[:, :-1]

    def classify(
        self,
        samples: object,
        *,
        tolerance: float | None = None,
    ) -> tuple[BoolArray, FloatArray]:
        """Classify samples with facet equations; negative scores lie inside."""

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
    ) -> tuple[BoolArray, FloatArray]:
        """Classify by solving for nonnegative barycentric coordinates."""

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match hull dimension")
        if tolerance < 0.0 or not np.isfinite(tolerance):
            raise ValueError("tolerance must be nonnegative and finite")
        equality_matrix = np.vstack((self.points.T, np.ones(self.points.shape[0])))
        inside = np.zeros(points.shape[0], dtype=np.bool_)
        score = np.full(points.shape[0], np.nan, dtype=np.float64)
        for index, point in enumerate(points):
            result = linprog(
                np.zeros(self.points.shape[0]),
                A_eq=equality_matrix,
                b_eq=np.concatenate((point, [1.0])),
                bounds=(0.0, None),
                method="highs",
                options={"primal_feasibility_tolerance": max(tolerance, 1e-10)},
            )
            if result.success:
                inside[index], score[index] = True, -1.0
            elif result.status == 2:
                inside[index], score[index] = False, 1.0
        return inside, score


def convex_hull(points: object) -> ConvexPolytope:
    """Construct a full-dimensional convex hull, including a 1-D special case."""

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
