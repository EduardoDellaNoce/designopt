# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct rotated ellipses and ellipsoids and test point membership.

An ellipsoid in any finite dimension has a center, principal axes, and semi-axis lengths. The
principal axes are perpendicular directions aligned with the ellipsoid. A semi-axis length is
the distance from the center to the boundary along one principal axis. An orthonormal rotation
matrix, whose columns are perpendicular unit vectors, maps the local principal axes to global
coordinates. Reflections are orthonormal too, so they are accepted.

Membership uses the normalized radius. The code centers each point, rotates it into the
principal-axis frame, and divides each coordinate by its semi-axis length. This affine map
takes the boundary to the unit sphere, so the squared normalized radius
``sum(((x - center) @ rotation / semi_axes)**2)`` is below one inside, one on the boundary, and
above one outside. It needs no matrix inverse.

Supported numeric domain: ordinary engineering magnitudes in double precision. The code uses
the plain formula. It does not rescale coordinates, offsets, or squares that leave the float64
range. Outside the domain, a local check raises ValueError that names the quantity: a squared
normalized radius or a ``quadratic_form`` matrix that is not finite, or an inverse squared
semi-axis that underflows to zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from designoptpy.core.arrays import (
    BoolArray,
    FloatArray,
    ImmutableArrayRecord,
    as_float_array,
    as_samples,
    as_vector,
)


@dataclass(frozen=True, slots=True, eq=False)
class Ellipsoid(ImmutableArrayRecord):
    """Ellipsoid with a center, positive semi-axes, and an orthonormal rotation.

    The module docstring defines the terms. The fields are independent, read-only copies, so later
    writes to the inputs do not change the geometry.

    Parameters
    ----------
    center : array_like
        Finite center vector.
    semi_axes : array_like
        One positive, finite semi-axis length per dimension, in the local frame.
    rotation : array_like
        Finite square matrix that maps the local principal axes to global coordinates. Its columns
        must be orthonormal: ``rotation.T @ rotation`` must equal the identity within an absolute
        tolerance of ``1e-12``, with no relative tolerance.

    Raises
    ------
    ValueError
        The rotation scales or shears, or another field is invalid.
    """

    center: FloatArray
    semi_axes: FloatArray
    rotation: FloatArray

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies; the class states the domains."""
        center = as_vector(self.center, name="center")
        axes = as_vector(self.semi_axes, name="semi_axes", size=center.size)
        rotation = as_float_array(self.rotation, name="rotation")
        if rotation.shape != (center.size, center.size) or not np.all(np.isfinite(rotation)):
            raise ValueError("rotation must be a finite square matrix matching center")
        if np.any(axes <= 0.0):
            raise ValueError("semi_axes must be positive")
        if not np.allclose(rotation.T @ rotation, np.eye(center.size), rtol=0.0, atol=1e-12):
            raise ValueError("rotation must be orthonormal")
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "semi_axes", axes)
        object.__setattr__(self, "rotation", rotation)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def dimension(self) -> int:
        """Number of coordinates of the center."""

        return int(self.center.size)

    @property
    def quadratic_form(self) -> FloatArray:
        """Matrix ``Q`` of the squared normalized radius ``offset.T @ Q @ offset``.

        ``Q = rotation @ diag(1 / semi_axes**2) @ rotation.T``, with shape
        ``(dimension, dimension)``. It is positive definite. Membership does not use it.

        Raises
        ------
        ValueError
            An inverse squared semi-axis underflows to zero, or the matrix is not finite.
        """

        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            inverse_axes_squared = (1.0 / self.semi_axes) ** 2
            result = self.rotation @ np.diag(inverse_axes_squared) @ self.rotation.T
        # Local domain check: a zero or infinite entry loses the positive-definite form.
        if np.any(inverse_axes_squared == 0.0) or not np.all(np.isfinite(result)):
            raise ValueError(
                "quadratic_form is not representable for these semi_axes, outside the "
                "supported domain"
            )
        return result

    def normalized_radius_squared(self, samples: ArrayLike) -> FloatArray:
        """Return the squared normalized radius of each sample.

        Parameters
        ----------
        samples : array_like
            Finite points with one sample per row and ``dimension`` columns.

        Returns
        -------
        numpy.ndarray
            One value per sample: below one inside, one on the boundary, above one outside.

        Raises
        ------
        ValueError
            The sample width does not match, or a squared normalized radius is not finite.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match ellipsoid dimension")
        if self.dimension == 0:
            return np.zeros(points.shape[0])
        # Out-of-range offsets or squares give infinity or NaN; the check below reports them.
        with np.errstate(over="ignore", invalid="ignore"):
            normalized = (points - self.center) @ self.rotation / self.semi_axes
            radius_squared = np.sum(normalized * normalized, axis=1)
        nonfinite = np.flatnonzero(~np.isfinite(radius_squared))
        if nonfinite.size:
            raise ValueError(
                f"normalized radius squared of sample {int(nonfinite[0])} is not finite, "
                "outside the supported domain"
            )
        return np.asarray(radius_squared, dtype=np.float64)

    def classify(
        self, samples: ArrayLike, *, tolerance: float = 0.0
    ) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and the squared normalized radius minus one.

        Parameters
        ----------
        samples : array_like
            Finite points with one sample per row and ``dimension`` columns.
        tolerance : float, default=0.0
            Nonnegative, finite allowance of the boundary test, in units of the squared normalized
            radius.

        Returns
        -------
        inside : numpy.ndarray
            True where ``normalized_radius_squared - 1 <= tolerance``.
        score : numpy.ndarray
            ``normalized_radius_squared - 1``: negative strictly inside the geometric boundary
            and positive outside it. It does not depend on ``tolerance``, so a positive
            tolerance can accept a positive score.

        Raises
        ------
        ValueError
            ``tolerance`` is negative or not finite, or as for :meth:`normalized_radius_squared`.
        """

        if tolerance < 0.0 or not np.isfinite(tolerance):
            raise ValueError("tolerance must be nonnegative and finite")
        score = self.normalized_radius_squared(samples) - 1.0
        return np.asarray(score <= tolerance, dtype=np.bool_), score


def ellipse_2d(center: ArrayLike, semi_axes: ArrayLike, theta: float = 0.0) -> Ellipsoid:
    """Construct an ellipse from its center, semi-axes, and rotation angle.

    Parameters
    ----------
    center : array_like
        Two finite center coordinates.
    semi_axes : array_like
        Two positive, finite semi-axis lengths.
    theta : float, default=0.0
        Counterclockwise rotation of the local axes, in radians.

    Returns
    -------
    Ellipsoid
        Two-dimensional ellipse.

    Raises
    ------
    ValueError
        ``theta`` is not a finite real scalar, or the center or semi-axes are invalid.
    """

    angle = as_float_array(theta, name="theta", ndim=0)
    if not np.isfinite(angle):
        raise ValueError("theta must be finite")
    cosine, sine = np.cos(float(angle)), np.sin(float(angle))
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    center_array = as_vector(center, name="center", size=2)
    return Ellipsoid(center_array, as_vector(semi_axes, name="semi_axes", size=2), rotation)


def ellipsoid_3d(
    center: ArrayLike,
    semi_axes: ArrayLike,
    alpha: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
) -> Ellipsoid:
    """Construct a three-dimensional ellipsoid with rotation ``Rz @ Ry @ Rx``.

    The rotation applies the x, y, and z rotations in that order to map local coordinates to
    global coordinates.

    Parameters
    ----------
    center : array_like
        Three finite center coordinates.
    semi_axes : array_like
        Three positive, finite semi-axis lengths.
    alpha, beta, gamma : float, default=0.0
        Rotation angles about x, y, and z, in radians.

    Returns
    -------
    Ellipsoid
        Three-dimensional ellipsoid.

    Raises
    ------
    ValueError
        An angle is not finite, or the center or semi-axes are invalid.
    """

    angles = as_float_array([alpha, beta, gamma], name="rotation angles")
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


def circle_2d(center: ArrayLike, radius: object) -> Ellipsoid:
    """Construct a circle: an ellipse with two equal semi-axes and no rotation.

    Parameters
    ----------
    center : array_like
        Two finite center coordinates.
    radius : float
        Positive, finite radius.

    Returns
    -------
    Ellipsoid
        Circle.

    Raises
    ------
    ValueError
        The center is not two finite values, or the radius is not a positive, finite scalar.
    """

    radius_value = float(as_float_array(radius, name="radius", ndim=0))
    return ellipse_2d(center, np.full(2, radius_value, dtype=np.float64))


def sphere_3d(center: ArrayLike, radius: object) -> Ellipsoid:
    """Construct a sphere: an ellipsoid with three equal semi-axes and no rotation.

    Parameters
    ----------
    center : array_like
        Three finite center coordinates.
    radius : float
        Positive, finite radius.

    Returns
    -------
    Ellipsoid
        Sphere.

    Raises
    ------
    ValueError
        The center is not three finite values, or the radius is not a positive, finite scalar.
    """

    radius_value = float(as_float_array(radius, name="radius", ndim=0))
    return ellipsoid_3d(center, np.full(3, radius_value, dtype=np.float64))
