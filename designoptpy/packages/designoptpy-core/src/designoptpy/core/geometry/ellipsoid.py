# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Construct rotated ellipses and ellipsoids and test point membership.

The functions rotate each centered point into the principal-axis frame and divide each
coordinate by its semi-axis length. The sum of squared normalized coordinates is at most one
for points inside the ellipsoid.

Supported numeric domain: ordinary engineering magnitudes in double precision.
The radius uses the plain formula sum(((x - center) @ rotation / semi_axes)**2).
It does not rescale coordinates, offsets, or squares that leave the float64 range.
Outside the domain, a local check raises ValueError that names the quantity. The quantity is
a squared normalized radius or a quadratic_form matrix that is not finite, or an inverse
squared semi-axis that underflows to zero.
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
    """Store an ellipsoid with a center, positive semi-axes, and an orthonormal rotation.

    Principal axes are perpendicular directions aligned with the ellipsoid. Their semi-axis
    lengths measure the distance from the center to the boundary. Principal-axis coordinates
    determine membership in any finite dimension.

    The rotation columns are perpendicular unit vectors; this makes the matrix orthonormal.
    Scaling principal-axis coordinates, rotating them, and adding the center forms an affine
    transformation: a linear map followed by translation.

    Parameters
    ----------
    center : array_like
        Finite center vector.
    semi_axes : array_like
        One positive semi-axis length per dimension, in the local frame.
    rotation : array_like
        Finite square matrix with perpendicular unit-length columns, mapping local principal
        axes to the global coordinate frame. The column inner products must agree with the
        identity matrix within an absolute tolerance of ``1e-12``; no relative tolerance applies.

    Raises
    ------
    ValueError
        If the rotation contains material scaling or shear, or another geometry input is invalid.
    """

    center: FloatArray
    semi_axes: FloatArray
    rotation: FloatArray

    def __post_init__(self) -> None:
        """Validate ellipsoid geometry and store independent, read-only array copies.

        No input arguments. The method reads ``center``, ``semi_axes``, and ``rotation`` from
        this record.

        Returns
        -------
        None
            The method stores finite real center and semi-axis vectors of length
            ``dimension``, plus a finite ``(dimension, dimension)`` rotation matrix. Invalid
            geometry raises ``ValueError``.

        Notes
        -----
        Every semi-axis must be positive. The check ``rotation.T @ rotation == I`` uses
        absolute tolerance ``1e-12`` and zero relative tolerance. Orthonormal columns preserve
        lengths before axis scaling; rotations and reflections both satisfy this condition.
        Copies prevent later input writes from changing the geometry.
        """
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
        """Count the coordinates in the ellipsoid center.

        No input arguments.

        Returns
        -------
        int
            Number of entries in the ellipsoid center vector.
        """

        return int(self.center.size)

    @property
    def quadratic_form(self) -> FloatArray:
        """Return the matrix ``Q`` for the normalized squared radius ``offset.T @ Q @ offset``.

        No input arguments.

        It is positive definite: every nonzero offset gives a positive squared radius.
        Membership does not use this matrix; it uses local coordinates instead.

        Returns
        -------
        numpy.ndarray
            Matrix ``rotation @ diag(1 / semi_axes**2) @ rotation.T`` with shape
            ``(dimension, dimension)``.

        Raises
        ------
        ValueError
            If an inverse squared semi-axis underflows to zero or the matrix is not finite.
            The module docstring states the supported numeric domain.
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
        """Return the squared normalized radius for each sample.

        The method computes in the principal-axis frame, so it does not need the
        quadratic-form matrix.

        The principal axes are perpendicular directions aligned with the ellipsoid. Centering,
        rotating, and scaling each point is an affine transformation that maps its boundary to
        the unit sphere. Summing squared transformed coordinates gives the squared normalized
        radius.

        Parameters
        ----------
        samples : array_like
            Finite points stored with one sample per row with ``dimension`` columns.

        Returns
        -------
        numpy.ndarray
            One squared normalized radius per sample. Values below one are inside the
            ellipsoid, one lies on its boundary, and values above one are outside.

        Raises
        ------
        ValueError
            If the sample width does not match, or if a squared normalized radius is not
            finite. The module docstring states the supported numeric domain.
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
            Points stored with one sample per row with one column per dimension.
        tolerance : float, default=0.0
            Nonnegative finite allowance applied to the boundary comparison, in units of the
            squared normalized radius.

        Returns
        -------
        inside : numpy.ndarray
            True where ``normalized_radius_squared - 1 <= tolerance``.
        score : numpy.ndarray
            Signed normalized-radius deficit, negative inside and positive outside,
            independent of ``tolerance``.

        Raises
        ------
        ValueError
            If ``tolerance`` is negative or not finite, or as for
            :meth:`normalized_radius_squared`.
        """

        if tolerance < 0.0 or not np.isfinite(tolerance):
            raise ValueError("tolerance must be nonnegative and finite")
        score = self.normalized_radius_squared(samples) - 1.0
        return np.asarray(score <= tolerance, dtype=np.bool_), score


def ellipse_2d(center: ArrayLike, semi_axes: ArrayLike, theta: float = 0.0) -> Ellipsoid:
    """Construct an ellipse from its center, semi-axes, and rotation angle.

    A planar rotation maps principal-axis coordinates into world coordinates.

    Parameters
    ----------
    center : array_like
        Two finite center coordinates.
    semi_axes : array_like
        Two positive semi-axis lengths.
    theta : float, default=0.0
        Counterclockwise rotation in radians.

    Returns
    -------
    Ellipsoid
        Two-dimensional ellipse geometry. Use :meth:`Ellipsoid.normalized_radius_squared`
        to evaluate sample points.

    Raises
    ------
    ValueError
        If ``theta`` is not a finite real scalar, the center is not two finite values, or
        the semi-axes are not two positive finite values.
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

    The rotation applies the x, y, and z rotations in that order to map local coordinates
    into world coordinates.

    Parameters
    ----------
    center : array_like
        Three finite center coordinates.
    semi_axes : array_like
        Three positive semi-axis lengths.
    alpha, beta, gamma : float, default=0.0
        Rotation angles about x, y, and z respectively, in radians.

    Returns
    -------
    Ellipsoid
        Three-dimensional ellipsoid geometry. Use :meth:`Ellipsoid.normalized_radius_squared`
        to evaluate sample points.

    Raises
    ------
    ValueError
        If an angle is not finite, the center is not three finite values, or the semi-axes
        are not three positive finite values.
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
    """Construct a circle as an ellipse with two equal semi-axes.

    Equal semi-axes make the boundary independent of rotation.

    Parameters
    ----------
    center : array_like
        Two finite center coordinates.
    radius : float
        Positive finite radius.

    Returns
    -------
    Ellipsoid
        Circle geometry.

    Raises
    ------
    ValueError
        If the center is not two finite values or the radius is not a positive finite
        scalar.
    """

    radius_value = float(as_float_array(radius, name="radius", ndim=0))
    return ellipse_2d(center, np.full(2, radius_value, dtype=np.float64))


def sphere_3d(center: ArrayLike, radius: object) -> Ellipsoid:
    """Construct a sphere as an ellipsoid with three equal semi-axes.

    Equal semi-axes make the boundary independent of rotation.

    Parameters
    ----------
    center : array_like
        Three finite center coordinates.
    radius : float
        Positive finite radius.

    Returns
    -------
    Ellipsoid
        Sphere geometry.

    Raises
    ------
    ValueError
        If the center is not three finite values or the radius is not a positive finite
        scalar.
    """

    radius_value = float(as_float_array(radius, name="radius", ndim=0))
    return ellipsoid_3d(center, np.full(3, radius_value, dtype=np.float64))
