"""Construct rotated ellipses and ellipsoids and test point membership.

Rotate each centered point into the principal-axis frame. Divide each coordinate by its
semi-axis length. The sum of squared normalized coordinates is at most one for points inside the
ellipsoid.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designopt.core.arrays import (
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
        """Validate the ellipsoid geometry and store read-only array copies."""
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

        Returns
        -------
        int
            Number of entries in the ellipsoid center vector.
        """

        return int(self.center.size)

    @property
    def quadratic_form(self) -> FloatArray:
        """Return the matrix ``Q`` for the normalized squared radius ``offset.T @ Q @ offset``.

        It is positive definite: every nonzero offset gives a positive squared radius.

        If the matrix cannot be represented in floating-point storage, raise ``OverflowError``.
        Membership uses local coordinates instead.

        Returns
        -------
        numpy.ndarray
            Matrix ``rotation @ diag(1 / semi_axes**2) @ rotation.T`` with shape
            ``(dimension, dimension)``.

        Raises
        ------
        OverflowError
            If axis reciprocals squared or the resulting matrix cannot be represented as a
            finite positive-radius quadratic form. Radius evaluation remains available
            independently of this property.
        """

        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            inverse_axes_squared = (1.0 / self.semi_axes) ** 2
            result = self.rotation @ np.diag(inverse_axes_squared) @ self.rotation.T
        if np.any(inverse_axes_squared <= 0.0) or not np.all(np.isfinite(result)):
            raise OverflowError("quadratic_form is not representable for these semi_axes")
        return result

    def normalized_radius_squared(self, samples: object) -> FloatArray:
        """Return the squared normalized radius for each sample.

        Compute in the principal-axis frame to avoid constructing an unrepresentable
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

        Values below one are inside the ellipsoid, one lies on its boundary, and values above
        one are outside.
        """

        points = as_samples(samples)
        if points.shape[1] != self.dimension:
            raise ValueError("sample width must match ellipsoid dimension")
        if self.dimension == 0:
            return np.zeros(points.shape[0])
        with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
            local = (points - self.center) @ self.rotation
            normalized = local / self.semi_axes
            extreme = np.any(~np.isfinite(local), axis=1)
            if np.any(extreme):
                # For finite opposite-sign center and query coordinates, the physical
                # difference can overflow while the normalized radius remains finite.
                affected = points[extreme]
                scale = np.maximum(np.max(np.abs(affected), axis=1), np.max(np.abs(self.center)))
                scale[scale == 0.0] = 1.0
                scaled_local = (
                    affected / scale[:, None] - self.center / scale[:, None]
                ) @ self.rotation
                scale_mantissa, scale_exponent = np.frexp(scale)
                axes_mantissa, axes_exponent = np.frexp(self.semi_axes)
                normalized[extreme] = np.ldexp(
                    scaled_local * scale_mantissa[:, None] / axes_mantissa,
                    scale_exponent[:, None] - axes_exponent,
                )
            return np.asarray(np.sum(normalized * normalized, axis=1), dtype=np.float64)

    def classify(self, samples: object, *, tolerance: float = 0.0) -> tuple[BoolArray, FloatArray]:
        """Return inclusive membership and the squared normalized radius minus one.

        Parameters
        ----------
        samples : array_like
            Points stored with one sample per row with one column per dimension.
        tolerance : float, default=0.0
            Nonnegative allowance applied to the boundary comparison.

        Returns
        -------
        inside : numpy.ndarray
            True where ``normalized_radius_squared - 1 <= tolerance``.
        score : numpy.ndarray
            Signed normalized-radius deficit, negative inside and positive outside,
            independent of ``tolerance``.
        """

        if tolerance < 0.0 or not np.isfinite(tolerance):
            raise ValueError("tolerance must be nonnegative and finite")
        score = self.normalized_radius_squared(samples) - 1.0
        return np.asarray(score <= tolerance, dtype=np.bool_), score


def ellipse_2d(
    center: object,
    semi_axes: object,
    theta: float = 0.0,
) -> Ellipsoid | FloatArray:
    """Construct an ellipse or evaluate points from a packed parameter vector.

    A planar rotation maps principal-axis coordinates into world coordinates.

    Parameters
    ----------
    center : array_like
        Two-value center for geometry construction, or sample matrix in compatibility
        evaluation mode.
    semi_axes : array_like
        Two positive semi-axis lengths, or compatibility parameter vector ``[center_x,
        center_y, semi_x, semi_y, theta?]``.
    theta : float, default=0.0
        Counterclockwise rotation in radians.

    Returns
    -------
    Ellipsoid or numpy.ndarray
        Geometry in geometry-construction mode; normalized squared radii in compatibility
        evaluation mode.

    Notes
    -----
    ``ellipse_2d(center, semi_axes, theta)`` is the usual Python form for constructing geometry.
    As an alternative call form, ``ellipse_2d(samples, parameters)`` accepts
    ``parameters=[center_x, center_y, semi_x, semi_y, theta?]`` and returns the normalized
    squared radius for each sample.
    """

    parameter_array = np.asarray(semi_axes)
    if parameter_array.ndim == 1 and parameter_array.size in {4, 5}:
        parameters = as_vector(parameter_array, name="parameters")
        angle = float(parameters[4]) if parameters.size == 5 else 0.0
        geometry = _ellipse_2d_geometry(parameters[:2], parameters[2:4], angle)
        return geometry.normalized_radius_squared(center)
    return _ellipse_2d_geometry(center, semi_axes, theta)


def _ellipse_2d_geometry(center: object, semi_axes: object, theta: float) -> Ellipsoid:
    """Construct the two-dimensional ellipse after selecting the requested call form."""

    angle = as_float_array(theta, name="theta", ndim=0)
    if not np.isfinite(angle):
        raise ValueError("theta must be finite")
    cosine, sine = np.cos(float(angle)), np.sin(float(angle))
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    center_array = as_vector(center, name="center", size=2)
    return Ellipsoid(center_array, as_vector(semi_axes, name="semi_axes", size=2), rotation)


def ellipsoid_3d(
    center: object,
    semi_axes: object,
    alpha: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
) -> Ellipsoid | FloatArray:
    """Construct or evaluate a three-dimensional ellipsoid using rotation ``Rz @ Ry @ Rx``.

    Apply the x, y, and z rotations in that order to map local coordinates into world
    coordinates.

    Parameters
    ----------
    center : array_like
        Three-value center, or sample matrix in compatibility evaluation mode.
    semi_axes : array_like
        Three positive semi-axes, or parameter vector ``[cx, cy, cz, ax, ay, az, alpha?,
        beta?, gamma?]``.
    alpha, beta, gamma : float, default=0.0
        Rotation angles about x, y, and z respectively, in radians.

    Returns
    -------
    Ellipsoid or numpy.ndarray
        Geometry in geometry-construction mode; normalized squared radii in compatibility
        evaluation mode.
    """

    parameter_array = np.asarray(semi_axes)
    if parameter_array.ndim == 1 and 6 <= parameter_array.size <= 9:
        parameters = as_vector(parameter_array, name="parameters")
        angles = np.zeros(3, dtype=np.float64)
        angles[: parameters.size - 6] = parameters[6:]
        geometry = _ellipsoid_3d_geometry(parameters[:3], parameters[3:6], *angles.tolist())
        return geometry.normalized_radius_squared(center)
    return _ellipsoid_3d_geometry(center, semi_axes, alpha, beta, gamma)


def _ellipsoid_3d_geometry(
    center: object,
    semi_axes: object,
    alpha: float,
    beta: float,
    gamma: float,
) -> Ellipsoid:
    """Construct the rotated ellipsoid after selecting the requested call form."""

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


def circle_2d(center: object, radius: object) -> Ellipsoid | FloatArray:
    """Construct a circle or evaluate points from a parameter vector.

    Equal ellipse semi-axes make the boundary independent of rotation.

    Parameters
    ----------
    center, radius : object
        Center/radius geometry-construction arguments or samples/parameter-vector
        compatibility arguments.

    Returns
    -------
    Ellipsoid or numpy.ndarray
        Circle geometry or normalized squared radii.

    In geometry-construction mode, ``center`` has two entries and ``radius`` is a positive
    scalar. If ``radius`` instead contains ``[center_x, center_y, radius]``, ``center`` is
    interpreted as a sample matrix and normalized squared radii are returned.
    """

    parameter_array = np.asarray(radius)
    if parameter_array.ndim == 1 and parameter_array.size == 3:
        parameters = as_vector(parameter_array, name="parameters")
        geometry = _ellipse_2d_geometry(
            parameters[:2], np.full(2, parameters[2], dtype=np.float64), 0.0
        )
        return geometry.normalized_radius_squared(center)
    radius_value = float(as_float_array(radius, name="radius", ndim=0))
    return _ellipse_2d_geometry(center, np.full(2, radius_value, dtype=np.float64), 0.0)


def sphere_3d(center: object, radius: object) -> Ellipsoid | FloatArray:
    """Construct a sphere or evaluate points from a parameter vector.

    Equal ellipsoid semi-axes make the boundary independent of rotation.

    Parameters
    ----------
    center, radius : object
        Center/radius geometry-construction arguments or samples/parameter-vector
        compatibility arguments.

    Returns
    -------
    Ellipsoid or numpy.ndarray
        Sphere geometry or normalized squared radii.

    A four-entry ``radius`` value means ``[center_x, center_y, center_z, radius]`` and switches
    to sample-evaluation mode; otherwise an :class:`Ellipsoid` with equal semi-axes is returned.
    """

    parameter_array = np.asarray(radius)
    if parameter_array.ndim == 1 and parameter_array.size == 4:
        parameters = as_vector(parameter_array, name="parameters")
        geometry = _ellipsoid_3d_geometry(
            parameters[:3], np.full(3, parameters[3], dtype=np.float64), 0.0, 0.0, 0.0
        )
        return geometry.normalized_radius_squared(center)
    radius_value = float(as_float_array(radius, name="radius", ndim=0))
    return _ellipsoid_3d_geometry(center, np.full(3, radius_value, dtype=np.float64), 0.0, 0.0, 0.0)
