"""Ellipse and ellipsoid geometry.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core._arrays import BoolArray, FloatArray, as_samples, as_vector


@dataclass(frozen=True, slots=True)
class Ellipsoid:
    """An arbitrarily rotated ellipsoid in any finite dimension."""

    center: FloatArray
    semi_axes: FloatArray
    rotation: FloatArray

    def __post_init__(self) -> None:
        center = as_vector(self.center, name="center")
        axes = as_vector(self.semi_axes, name="semi_axes", size=center.size)
        rotation = np.asarray(self.rotation, dtype=np.float64)
        if rotation.shape != (center.size, center.size) or not np.all(np.isfinite(rotation)):
            raise ValueError("rotation must be a finite square matrix matching center")
        if np.any(axes <= 0.0):
            raise ValueError("semi_axes must be positive")
        if not np.allclose(rotation.T @ rotation, np.eye(center.size), atol=1e-12):
            raise ValueError("rotation must be orthonormal")
        object.__setattr__(self, "center", center.copy())
        object.__setattr__(self, "semi_axes", axes.copy())
        object.__setattr__(self, "rotation", rotation.copy())

    @property
    def dimension(self) -> int:
        """Number of dimensions."""

        return int(self.center.size)

    @property
    def quadratic_form(self) -> FloatArray:
        """Positive-definite matrix in the normalized-radius equation."""

        return self.rotation @ np.diag(1.0 / self.semi_axes**2) @ self.rotation.T

    def normalized_radius_squared(self, samples: object) -> FloatArray:
        """Return ``(x-c)^T Q (x-c)`` for every sample."""

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match ellipsoid dimension")
        centered = points - self.center
        return np.asarray(
            np.einsum("ni,ij,nj->n", centered, self.quadratic_form, centered),
            dtype=np.float64,
        )

    def classify(self, samples: object, *, tolerance: float = 0.0) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and signed normalized-radius score."""

        if tolerance < 0.0 or not np.isfinite(tolerance):
            raise ValueError("tolerance must be nonnegative and finite")
        score = self.normalized_radius_squared(samples) - 1.0
        return np.asarray(score <= tolerance, dtype=np.bool_), score


def ellipse_2d(
    center: object,
    semi_axes: object,
    theta: float = 0.0,
) -> Ellipsoid:
    """Construct a two-dimensional ellipse rotated counterclockwise by *theta*."""

    if not np.isfinite(theta):
        raise ValueError("theta must be finite")
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    center_array = as_vector(center, name="center", size=2)
    return Ellipsoid(center_array, as_vector(semi_axes, name="semi_axes", size=2), rotation)


def ellipsoid_3d(
    center: object,
    semi_axes: object,
    alpha: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
) -> Ellipsoid:
    """Construct a 3-D ellipsoid with the rotation order ``Rz @ Ry @ Rx``."""

    angles = np.asarray([alpha, beta, gamma], dtype=np.float64)
    if not np.all(np.isfinite(angles)):
        raise ValueError("rotation angles must be finite")
    ca, cb, cg = np.cos(angles)
    sa, sb, sg = np.sin(angles)
    rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]])
    rotation_y = np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]])
    rotation_z = np.array([[cg, -sg, 0.0], [sg, cg, 0.0], [0.0, 0.0, 1.0]])
    return Ellipsoid(
        as_vector(center, name="center", size=3),
        as_vector(semi_axes, name="semi_axes", size=3),
        rotation_z @ rotation_y @ rotation_x,
    )


def circle_2d(center: object, radius: float) -> Ellipsoid:
    """Construct a 2-D circle."""

    return ellipse_2d(center, np.full(2, radius, dtype=np.float64))


def sphere_3d(center: object, radius: float) -> Ellipsoid:
    """Construct a 3-D sphere."""

    return ellipsoid_3d(center, np.full(3, radius, dtype=np.float64))
