"""Small analytical engineering application models.

The module collects the bead-slide, two- and five-variable car-crash, ellipsoid, and
hollow-sphere application models.  It is
safe to import: optimization and plotting are performed only by explicit
calls.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator
from scipy.optimize import root

from designopt.core.geometry import ellipse_2d
from designopt.core.numdiff import signal_derivative

type FloatArray = NDArray[np.float64]
type Curve = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class BrachistochroneSolution:
    """Cycloid parameters connecting the origin to a lower endpoint.

    Attributes
    ----------
    radius : float
        Radius of the generating circle, in the same length unit as the
        endpoint distances.
    terminal_angle : float
        Cycloid parameter at the endpoint, in radians and between zero and
        ``2*pi``.
    horizontal_distance : float
        Positive horizontal displacement from the origin to the endpoint.
    vertical_distance : float
        Positive downward displacement from the origin to the endpoint.
    """

    radius: float
    terminal_angle: float
    horizontal_distance: float
    vertical_distance: float

    @property
    def travel_time(self) -> float:
        """Return the analytical frictionless travel time under gravity.

        Returns
        -------
        float
            Descent time in seconds, computed with gravitational acceleration
            ``9.80 m/s²``. Endpoint distances and ``radius`` must therefore be
            expressed in metres for the time to be physically consistent.
        """

        return float(np.sqrt(self.radius / 9.80) * self.terminal_angle)

    def absolute_height(self, horizontal_positions: FloatArray) -> FloatArray:
        """Evaluate the cycloid height above its final point.

        Parameters
        ----------
        horizontal_positions : array_like
            Positions between zero and :attr:`horizontal_distance`, expressed
            in the same length unit as the solved endpoint.

        Returns
        -------
        ndarray
            Interpolated heights with the same shape as
            ``horizontal_positions``. The final point has height zero and the
            origin has height :attr:`vertical_distance`.

        Raises
        ------
        ValueError
            If any requested position lies outside the solved horizontal
            interval.

        Notes
        -----
        The cycloid is parameterized on a dense angular grid and inverted with
        shape-preserving cubic interpolation.
        """

        positions = np.asarray(horizontal_positions, dtype=np.float64)
        if np.any((positions < 0.0) | (positions > self.horizontal_distance)):
            raise ValueError("horizontal_positions must lie between the endpoints")
        angles = np.linspace(0.0, self.terminal_angle, 4097)
        horizontal = self.radius * (angles - np.sin(angles))
        height = self.vertical_distance - self.radius * (1.0 - np.cos(angles))
        return np.asarray(PchipInterpolator(horizontal, height)(positions), dtype=np.float64)


def brachistochrone_endpoint_squared_error(
    radius_angle: object,
    distance_xy: object,
) -> FloatArray:
    """Compute squared cycloid endpoint residuals for a nonlinear solver.

    Parameters
    ----------
    radius_angle : array_like of shape (2,)
        Candidate generating-circle radius and terminal angle in radians.
    distance_xy : array_like of shape (2,)
        Required positive horizontal and downward endpoint displacements.

    Returns
    -------
    ndarray of shape (2,)
        Squared horizontal and vertical endpoint errors. A zero vector means
        the candidate cycloid connects the requested points.

    Raises
    ------
    ValueError
        If either input is not a finite two-element vector.

    Notes
    -----
    This function returns each component squared;
    :func:`solve_brachistochrone` instead solves unsquared residuals for better
    numerical conditioning.
    """

    candidate = _vector(radius_angle, size=2, name="radius_angle")
    distance = _vector(distance_xy, size=2, name="distance_xy")
    radius, angle = candidate
    return np.array(
        [
            (radius * (angle - np.sin(angle)) - distance[0]) ** 2,
            (radius * (-1.0 + np.cos(angle)) + distance[1]) ** 2,
        ],
        dtype=np.float64,
    )


def solve_brachistochrone(
    horizontal_distance: float,
    vertical_distance: float,
    *,
    initial_angle: float = np.pi,
) -> BrachistochroneSolution:
    """Solve the brachistochrone joining the origin to a lower endpoint.

    Parameters
    ----------
    horizontal_distance : float
        Positive horizontal endpoint displacement.
    vertical_distance : float
        Positive downward endpoint displacement.
    initial_angle : float, default=pi
        Initial terminal-angle guess in radians. It must lie strictly between
        zero and ``2*pi``.

    Returns
    -------
    BrachistochroneSolution
        Positive cycloid radius, terminal angle, endpoint distances, and
        derived travel-time/height evaluators.

    Raises
    ------
    ValueError
        If an endpoint distance is nonpositive or the angle guess is outside
        its finite open interval.
    RuntimeError
        If the nonlinear solve fails or converges to a nonphysical cycloid.

    Notes
    -----
    The solve enforces the parametric equations
    ``x = r(theta - sin(theta))`` and ``y = r(1 - cos(theta))``.
    """

    if (
        not np.isfinite(horizontal_distance)
        or not np.isfinite(vertical_distance)
        or horizontal_distance <= 0.0
        or vertical_distance <= 0.0
    ):
        raise ValueError("endpoint distances must be positive")
    if not np.isfinite(initial_angle) or not 0.0 < initial_angle < 2.0 * np.pi:
        raise ValueError("initial_angle must lie in (0, 2*pi)")

    def residual(values: FloatArray) -> FloatArray:
        """Return signed horizontal and vertical endpoint residuals.

        Parameters
        ----------
        values : ndarray of shape (2,)
            Candidate cycloid radius and terminal angle.

        Returns
        -------
        ndarray of shape (2,)
            Signed difference between the candidate and requested horizontal
            and downward endpoint displacements.
        """

        radius, angle = values
        return np.array(
            [
                radius * (angle - np.sin(angle)) - horizontal_distance,
                radius * (1.0 - np.cos(angle)) - vertical_distance,
            ]
        )

    radius_guess = vertical_distance / max(1.0 - np.cos(initial_angle), 0.25)
    solution = root(residual, np.array([radius_guess, initial_angle]))
    if not solution.success:
        raise RuntimeError(f"brachistochrone solve failed: {solution.message}")
    radius, angle = np.asarray(solution.x, dtype=np.float64)
    if radius <= 0.0 or not 0.0 < angle < 2.0 * np.pi:
        raise RuntimeError("brachistochrone solver returned a nonphysical cycloid")
    return BrachistochroneSolution(
        float(radius),
        float(angle),
        float(horizontal_distance),
        float(vertical_distance),
    )


def bead_slide_time(
    curves: Sequence[Curve],
    system_parameters: object,
) -> FloatArray:
    """Estimate bead descent time along one or more height curves.

    Each curve is sampled on an equally spaced horizontal grid. Its slope is
    estimated by finite differences and the frictionless time derivative is
    integrated with the trapezoidal rule under ``9.80 m/s²`` gravity.

    Parameters
    ----------
    curves : sequence of callable
        Curve functions ``height = f(horizontal_position)``. Each callable
        must accept a one-dimensional grid and return one finite height per
        grid point. Heights are absolute: ``distance_y`` is subtracted before
        applying the equations of motion.
    system_parameters : array_like of shape (3,)
        ``[distance_x, distance_y, number_points]``. Distances must be positive
        and ``number_points`` must be an integer of at least five. Use metres
        for distances to obtain times in seconds.

    Returns
    -------
    ndarray of shape (n_curves,)
        Estimated descent time for every curve, in seconds when lengths are in
        metres.

    Raises
    ------
    ValueError
        If the configuration is invalid, a curve returns the wrong shape or
        non-finite values, or a curve does not remain below its start after the
        first point.

    Notes
    -----
    The physical expression is singular at the zero-drop start point.
    This value is replaced by a shape-preserving extrapolation from
    downstream samples before integration.
    """

    parameters = _vector(system_parameters, size=3, name="system_parameters")
    distance_x, distance_y, raw_count = parameters
    count = int(raw_count)
    if distance_x <= 0.0 or distance_y <= 0.0 or raw_count != count or count < 5:
        raise ValueError("parameters require positive distances and at least five points")
    horizontal = np.linspace(0.0, distance_x, count)
    result = np.empty(len(curves), dtype=np.float64)
    for index, curve in enumerate(curves):
        height = np.asarray(curve(horizontal), dtype=np.float64) - distance_y
        if height.shape != horizontal.shape or np.any(~np.isfinite(height)):
            raise ValueError("each curve must return one finite height per horizontal point")
        if np.any(height[1:] >= 0.0):
            raise ValueError("the curve must remain below its starting height after the start")
        slope = signal_derivative(height, horizontal, derivative_order=1, n_point=5)
        # The start point has zero potential-energy drop by construction.
        # Compute the singular expression and replace its first
        # value with a shape-preserving extrapolation from downstream points.
        with np.errstate(divide="ignore", invalid="ignore"):
            derivative = np.sqrt((1.0 + slope**2) / (-2.0 * 9.80 * height))
        derivative[0] = float(PchipInterpolator(horizontal[1:], derivative[1:])(0.0))
        result[index] = np.trapezoid(derivative, horizontal)
    return result


def car_crash_2d(designs: object, system_parameters: object) -> FloatArray:
    """Evaluate the two-force simplified frontal car-crash model.

    The vehicle has two energy-absorbing structures with constant collapse
    forces ``F1`` and ``F2`` over critical displacements ``d1`` and ``d2``.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2)
        Compression forces ``[F1, F2]`` for each design, normally in newtons.
    system_parameters : array_like of shape (4,)
        Shared ``[mass, d1, d2, initial_speed]``, normally in kilograms,
        metres, metres, and metres per second.

    Returns
    -------
    ndarray of shape (n_samples, 3)
        Columns are remaining kinetic energy after deformation ``[J]``,
        maximum acceleration ``F2 / mass`` ``[m/s²]``, and deformation-order
        signal ``F1 - F2`` ``[N]``.

    Raises
    ------
    ValueError
        If the designs/configuration have invalid shapes or non-finite values,
        or if vehicle mass is nonpositive.

    References
    ----------
    Zimmermann, M. and von Hoessle, J. E. (2013), "Computing solution spaces
    for robust design", *International Journal for Numerical Methods in
    Engineering*, 94, 290-307.
    """

    samples = _samples(designs, width=2, name="designs")
    mass, displacement_1, displacement_2, speed = _vector(
        system_parameters,
        size=4,
        name="system_parameters",
    )
    if mass <= 0.0:
        raise ValueError("vehicle mass must be positive")
    force_1, force_2 = samples.T
    return _car_crash_outputs(
        force_1,
        force_2,
        np.full(samples.shape[0], mass),
        np.full(samples.shape[0], displacement_1),
        np.full(samples.shape[0], displacement_2),
        speed,
    )


def car_crash_5d(designs: object, initial_vehicle_speed: float) -> FloatArray:
    """Evaluate force and vehicle choices in the five-variable crash model.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 5)
        Rows contain ``[F1, F2, mass, d1, d2]``. The usual consistent units are
        newtons, newtons, kilograms, metres, and metres.
    initial_vehicle_speed : float
        Shared impact speed, normally in metres per second.

    Returns
    -------
    ndarray of shape (n_samples, 3)
        Remaining energy, maximum acceleration, and deformation-order signal,
        with the same column definitions as :func:`car_crash_2d`.

    Raises
    ------
    ValueError
        If the design matrix is invalid, speed is non-finite, or any mass is
        nonpositive.
    """

    samples = _samples(designs, width=5, name="designs")
    speed = float(initial_vehicle_speed)
    if not np.isfinite(speed):
        raise ValueError("initial_vehicle_speed must be finite")
    force_1, force_2, mass, displacement_1, displacement_2 = samples.T
    if np.any(mass <= 0.0):
        raise ValueError("vehicle masses must be positive")
    return _car_crash_outputs(
        force_1,
        force_2,
        mass,
        displacement_1,
        displacement_2,
        speed,
    )


def two_ellipses_requirement_space(
    designs: object,
    system_parameters: object | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate overlapping performance and physical-feasibility ellipses.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2)
        Two-dimensional design coordinates.
    system_parameters : array_like of shape (2, 5), optional
        One ellipse per row, encoded as ``[center_x, center_y, semi_axis_x,
        semi_axis_y, rotation_angle]``. The first row defines performance and
        the second physical feasibility. Angles are in radians. Defaults are
        ``[11, 5, 7, 2, 1.8]`` and ``[5, 6, 7, 2, 0.2]``.

    Returns
    -------
    performance : ndarray of shape (n_samples,)
        Normalized performance ellipse score.
    physical_feasibility : ndarray of shape (n_samples,)
        Normalized catalogue/physical ellipse score.

    Raises
    ------
    ValueError
        If designs or parameters have invalid dimensions or contain non-finite
        values.

    Notes
    -----
    A score no greater than one denotes membership in the corresponding
    ellipse. Keeping the two scores separate supports Omega requirement-space
    studies of performance goodness versus physical feasibility.
    """

    samples = _samples(designs, width=2, name="designs")
    parameters = (
        np.array([[11.0, 5.0, 7.0, 2.0, 1.8], [5.0, 6.0, 7.0, 2.0, 0.2]])
        if system_parameters is None
        else np.asarray(system_parameters, dtype=np.float64)
    )
    if parameters.shape != (2, 5) or np.any(~np.isfinite(parameters)):
        raise ValueError("system_parameters must be a finite 2-by-5 matrix")
    performance = ellipse_2d(samples, parameters[0])
    feasibility = ellipse_2d(samples, parameters[1])
    return np.asarray(performance, dtype=np.float64), np.asarray(feasibility, dtype=np.float64)


def distance_to_centers(designs: object, centers: object | None = None) -> FloatArray:
    """Compute the Euclidean distance from every design to every center.

    Parameters
    ----------
    designs : array_like of shape (n_samples, n_variables)
        Sample-major design coordinates.
    centers : array_like of shape (n_centers, n_variables), optional
        Reference centers. If omitted, the origin is used as a single center.

    Returns
    -------
    ndarray of shape (n_samples, n_centers)
        L2 distance from design row ``i`` to center row ``j`` at ``[i, j]``.

    Raises
    ------
    ValueError
        If designs/centers are not finite matrices with matching widths.

    Notes
    -----
    Applying lower and upper limits to a distance column creates spherical or
    hollow-spherical requirement regions.
    """

    samples = _samples(designs, name="designs")
    reference = (
        np.zeros((1, samples.shape[1]), dtype=np.float64)
        if centers is None
        else _samples(centers, width=samples.shape[1], name="centers")
    )
    return np.linalg.norm(samples[:, None, :] - reference[None, :, :], axis=2)


def _car_crash_outputs(
    force_1: FloatArray,
    force_2: FloatArray,
    mass: FloatArray,
    displacement_1: FloatArray,
    displacement_2: FloatArray,
    speed: float,
) -> FloatArray:
    """Assemble the three shared crash measures from validated vectors.

    All arguments have shape ``(n_samples,)`` except scalar ``speed``. The
    returned columns are remaining energy, acceleration, and force order.
    """

    energy = 0.5 * mass * speed**2 - (force_1 * displacement_1 + force_2 * displacement_2)
    return np.column_stack((energy, force_2 / mass, force_1 - force_2))


def _samples(
    value: object,
    *,
    width: int | None = None,
    name: str,
) -> FloatArray:
    """Normalize and validate a finite sample-major matrix.

    Parameters
    ----------
    value : object
        Value coercible to a floating-point NumPy array.
    width : int or None, optional
        Required number of columns, or ``None`` to accept any matrix width.
    name : str
        Input name used in validation errors.

    Returns
    -------
    ndarray
        Finite, two-dimensional ``float64`` view or copy.
    """

    samples = np.asarray(value, dtype=np.float64)
    if samples.ndim != 2 or (width is not None and samples.shape[1] != width):
        expected = "a matrix" if width is None else f"a sample-major matrix with {width} columns"
        raise ValueError(f"{name} must be {expected}")
    if np.any(~np.isfinite(samples)):
        raise ValueError(f"{name} must contain finite values")
    return samples


def _vector(value: object, *, size: int, name: str) -> FloatArray:
    """Normalize and validate a finite one-dimensional vector of fixed size."""

    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector with {size} entries")
    return vector


if __name__ == "__main__":
    cycloid = solve_brachistochrone(10.0, 5.0)
    print("brachistochrone", cycloid.radius, cycloid.terminal_angle, cycloid.travel_time)
    print(bead_slide_time([cycloid.absolute_height], [10.0, 5.0, 1001]))
