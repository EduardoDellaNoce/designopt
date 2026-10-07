"""Evaluate bead travel time and simplified vehicle crash responses.

Use the physical models of the bead-slide, two-variable crash, and five-variable crash problems.
Running the module solves a bead's fastest-descent curve and prints its parameters and
formula-based
and numerical travel times.
The adjacent xray_session.py example also uses the crash functions.
Importing the module performs no simulation and creates no figures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

from designopt.core.arrays import ImmutableArrayRecord, as_float_array, as_samples, as_vector

type FloatArray = NDArray[np.float64]
type Curve = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True, eq=False)
class BrachistochroneSolution(ImmutableArrayRecord):
    """Store cycloid parameters for a frictionless bead's fastest descent between two points.

    This path is the brachistochrone. Its start is the origin, and its endpoint lies
    below the
    origin.
    A cycloid is the curve traced by a point on a circle as that circle rolls along a
    straight line.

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
        """Return the formula-based frictionless travel time under gravity.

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
        This is piecewise cubic Hermite interpolation (PCHIP).

        Shape-preserving interpolation constructs a smooth curve without introducing
        extra extrema between monotone data points.
        Near launch, a small-angle series evaluates ``theta - sin(theta)`` without
        subtracting nearly equal values. This avoids loss of significant digits,
        called cancellation. A half-angle identity evaluates the vertical drop.
        The grid retains the specified endpoint coordinates and heights exactly.
        """

        positions = as_float_array(horizontal_positions, name="horizontal_positions")
        if not np.all(np.isfinite(positions)):
            raise ValueError("horizontal_positions must be finite")
        if np.any((positions < 0.0) | (positions > self.horizontal_distance)):
            raise ValueError("horizontal_positions must lie between the endpoints")
        angles = np.linspace(0.0, self.terminal_angle, 4097)
        horizontal_factor = angles - np.sin(angles)
        small_angles = angles < 1e-3
        small = angles[small_angles]
        horizontal_factor[small_angles] = (
            small**3 / 6.0 * (1.0 - small**2 / 20.0 + small**4 / 840.0)
        )
        horizontal = self.radius * horizontal_factor
        height = self.vertical_distance - self.radius * (2.0 * np.sin(angles / 2.0) ** 2)
        horizontal[-1] = self.horizontal_distance
        height[0], height[-1] = self.vertical_distance, 0.0
        interpolated = np.asarray(
            PchipInterpolator(horizontal, height)(positions), dtype=np.float64
        )
        interpolated[positions == 0.0] = self.vertical_distance
        interpolated[positions == self.horizontal_distance] = 0.0
        return interpolated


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

    A residual is a predicted endpoint minus its required value.
    Numerical conditioning describes how errors in inputs or arithmetic can affect the
    solved parameters.
    A small-angle series and a half-angle identity retain accuracy near a vertical
    descent, where direct subtraction loses significant digits.
    """

    candidate = _vector(radius_angle, size=2, name="radius_angle")
    distance = _vector(distance_xy, size=2, name="distance_xy")
    radius, angle = candidate
    horizontal_factor = (
        angle**3 / 6.0 * (1.0 - angle**2 / 20.0 + angle**4 / 840.0)
        if abs(angle) < 1e-3
        else angle - np.sin(angle)
    )
    vertical_factor = 2.0 * np.sin(angle / 2.0) ** 2
    return np.array(
        [
            (radius * horizontal_factor - distance[0]) ** 2,
            (distance[1] - radius * vertical_factor) ** 2,
        ],
        dtype=np.float64,
    )


def solve_brachistochrone(
    horizontal_distance: float,
    vertical_distance: float,
) -> BrachistochroneSolution:
    """Find the frictionless bead's fastest-descent path to a lower endpoint.

    Return the radius and terminal angle of the cycloid joining the specified positive
    horizontal
    and downward distances.
    The path assumes constant gravity and no friction. A bracketed angle solve selects
    the physical
    solution without an initial guess.

    Parameters
    ----------
    horizontal_distance : float
        Positive horizontal endpoint displacement.
    vertical_distance : float
        Positive downward endpoint displacement.

    Returns
    -------
    BrachistochroneSolution
        Positive cycloid radius, terminal angle, endpoint distances, and
        derived travel-time/height evaluators.

    Raises
    ------
    ValueError
        If an endpoint distance is nonpositive or not a finite real value.
    RuntimeError
        If the nonlinear solve fails or converges to a nonphysical cycloid.

    Notes
    -----
    The solve enforces the parametric equations
    ``x = r(theta - sin(theta))`` and ``y = r(1 - cos(theta))``. A bracketed
    scalar solve on the physical angle interval avoids initial-guess dependence.

    A bracket identifies an angle interval containing a sign change of the scalar
    residual.
    A residual is the difference between the predicted endpoint relationship and its
    required value.
    """

    distances = _vector([horizontal_distance, vertical_distance], size=2, name="endpoint distances")
    if np.any(distances <= 0.0):
        raise ValueError("endpoint distances must be positive")
    horizontal_distance, vertical_distance = distances
    scaled = distances / np.max(distances)

    def residual(angle: float) -> float:
        """Return the scaled cycloid angle residual without the artificial zero-angle root.

        Divide the endpoint factors by angle squared. Near zero, use series expansions
        to avoid
        cancellation.

        Cancellation loses significant digits when nearly equal terms are subtracted.
        A series expansion evaluates the small-angle relationship using powers of the
        angle.

        Parameters
        ----------
        angle : float
            Candidate terminal angle in radians on the first cycloid arch.

        Returns
        -------
        float
            Scaled horizontal-to-vertical endpoint residual.
            A sign change brackets the physical root.
            The enclosing function supplies positive endpoint distances normalized by their maximum.
        """
        if angle < 1e-3:
            horizontal = angle / 6.0 * (1.0 - angle**2 / 20.0 + angle**4 / 840.0)
            vertical = 0.5 if angle == 0.0 else 2.0 * (np.sin(angle / 2.0) / angle) ** 2
        else:
            horizontal = (angle - np.sin(angle)) / angle**2
            vertical = 2.0 * (np.sin(angle / 2.0) / angle) ** 2
        return float(scaled[0] * vertical - scaled[1] * horizontal)

    angle = brentq(residual, 0.0, 2.0 * np.pi, xtol=1e-14, rtol=1e-14)
    horizontal_factor = (
        angle**3 / 6.0 * (1.0 - angle**2 / 20.0 + angle**4 / 840.0)
        if angle < 1e-3
        else angle - np.sin(angle)
    )
    vertical_factor = 2.0 * np.sin(angle / 2.0) ** 2
    radius = (
        horizontal_distance / horizontal_factor
        if horizontal_factor >= vertical_factor
        else vertical_distance / vertical_factor
    )
    if not np.isfinite(radius) or radius <= 0.0 or not 0.0 < angle < 2.0 * np.pi:
        raise RuntimeError("brachistochrone physical solution is outside numeric range")
    reconstructed = radius * np.array([horizontal_factor, vertical_factor])
    if np.any(np.abs(reconstructed - distances) > 1e-8 * distances):
        raise RuntimeError("brachistochrone endpoint residual is unresolved")
    return BrachistochroneSolution(
        float(radius), float(angle), float(horizontal_distance), float(vertical_distance)
    )


def bead_slide_time(
    curves: Sequence[Curve],
    system_parameters: object,
) -> FloatArray:
    """Estimate descent time along each supplied height curve.

    Sample more closely near the launch point, where the bead starts at rest.
    Integrate time exactly along each straight segment under ``9.80 m/s²`` gravity.
    Conservation of energy sets speed from the loss of height, including the integrable
    launch
    singularity.

    Parameters
    ----------
    curves : sequence of callable
        Curve functions ``height = f(horizontal_position)``. Each callable
        must accept a one-dimensional grid and return one finite height per
        grid point. Heights are absolute: the curve must start at
        ``distance_y``, finish at zero, and never rise above its start.
    system_parameters : array_like of shape (3,)
        ``[distance_x, distance_y, number_points]``. Distances must be positive
        and ``number_points`` must be an integer of at least two. Use metres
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
        NaN (not a number) or infinite values, inconsistent endpoints, or rises above
        its start.

    Notes
    -----
    A flat segment at the initial height has infinite travel time because
    the bead starts at rest. Smooth-curve accuracy is controlled by polyline
    refinement; every straight descent is exact at any supported grid size.

    A callable is a function or object supporting a function call.
    The launch singularity is an unbounded time-per-distance value at zero speed whose
    integrated time remains finite.
    Polyline refinement adds straight segments to approximate the supplied smooth curve
    more closely.
    """

    parameters = _vector(system_parameters, size=3, name="system_parameters")
    distance_x, distance_y, raw_count = parameters
    count = int(raw_count)
    if distance_x <= 0.0 or distance_y <= 0.0 or raw_count != count or count < 2:
        raise ValueError("parameters require positive distances and at least two points")
    horizontal = distance_x * np.linspace(0.0, 1.0, count) ** 2
    result = np.empty(len(curves), dtype=np.float64)
    for index, curve in enumerate(curves):
        height = as_float_array(curve(horizontal), name="curve height")
        if height.shape != horizontal.shape or np.any(~np.isfinite(height)):
            raise ValueError("each curve must return one finite height per horizontal point")
        if (
            abs(height[0] - distance_y) > 1e-8 * distance_y
            or abs(height[-1]) > 1e-8 * distance_y
            or np.any(height > distance_y + 1e-12 * distance_y)
        ):
            raise ValueError("curve endpoints must join distance_y to zero without rising")
        speed = np.sqrt(2.0 * 9.80 * np.maximum(distance_y - height, 0.0))
        segment_length = np.hypot(np.diff(horizontal), np.diff(height))
        with np.errstate(divide="ignore", invalid="ignore"):
            result[index] = np.sum(2.0 * segment_length / (speed[:-1] + speed[1:]))
    return result


def car_crash_2d(designs: object, system_parameters: object) -> FloatArray:
    """Return signed energy balance, second-stage acceleration, and deformation order.

    Two structures absorb energy with constant collapse forces ``F1`` and ``F2`` over displacements
    ``d1`` and ``d2``.
    Subtract their available absorption work from initial kinetic energy. Divide the second force by
    mass for
    acceleration.
    The force difference indicates whether the first structure collapses before the
    second.
    This simplified model uses constant forces and does not represent a time-resolved
    crash
    simulation.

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
        Columns are signed energy balance ``[J]``,
        second-stage acceleration ``F2 / mass`` ``[m/s²]``, and deformation-order
        signal ``F1 - F2`` ``[N]``.

    Raises
    ------
    ValueError
        If the designs/configuration have invalid shapes or NaN (not a number) or
        infinite values, if vehicle mass is nonpositive, or if a computed response
        is outside the floating-point range.

    Notes
    -----
    Energy balance is initial kinetic energy minus the available force-displacement
    work. A nonpositive value means sufficient absorption capacity in this model.
    A negative balance is an absorption margin, not negative physical kinetic energy.
    The model does not simulate the stopping event or limit work to the initial energy.
    When ``F1 <= F2``, the second-stage acceleration is also the peak acceleration
    for the intended collapse order. The signed order signal remains available
    when this condition does not hold.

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
    """Return crash measures for variable forces, vehicle mass, and deformation distances.

    Use the same constant-force energy, acceleration, and deformation-order equations as
    car_crash_2d.
    All rows share the specified impact speed. The five design columns provide the
    remaining model
    inputs.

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
        Signed energy balance, second-stage acceleration, and deformation-order signal,
        with the same column definitions as :func:`car_crash_2d`.

    Raises
    ------
    ValueError
        If the design matrix is invalid, if speed is not a finite real scalar,
        if any mass is nonpositive, or if a computed response is outside the
        floating-point range.

    Notes
    -----
    When ``F1 <= F2``, ``F2 / mass`` is the peak acceleration for the intended
    collapse order. A negative energy balance denotes available absorption margin.
    See :func:`car_crash_2d` for the signed energy and order interpretations.
    """

    samples = _samples(designs, width=5, name="designs")
    speed_value = as_float_array(initial_vehicle_speed, name="initial_vehicle_speed")
    if speed_value.ndim != 0 or not np.isfinite(speed_value):
        raise ValueError("initial_vehicle_speed must be a finite scalar")
    speed = float(speed_value)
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


def _car_crash_outputs(
    force_1: FloatArray,
    force_2: FloatArray,
    mass: FloatArray,
    displacement_1: FloatArray,
    displacement_2: FloatArray,
    speed: float,
) -> FloatArray:
    """Return the three crash measures from validated inputs.

    Parameters
    ----------
    force_1, force_2, mass, displacement_1, displacement_2 : ndarray of shape (n_samples,)
        Finite real forces, positive masses, and deformation distances for each row.
    speed : float
        Finite shared impact speed. Use one consistent force, mass, length, and time system.

    Returns
    -------
    ndarray of shape (n_samples, 3)
        Signed energy balance, second-stage acceleration, and first-minus-second force residual.

    Raises
    ------
    ValueError
        If an available response is outside the floating-point range.

    Notes
    -----
    Signed energy balance is initial kinetic energy minus force-displacement work.
    The other columns are acceleration from the second force and the signed force difference.
    NumPy applies scalar speed to every row through broadcasting, which expands compatible axes.
    Array operations evaluate all design rows together; this is vectorization.

    Store each product as a binary mantissa and exponent. A mantissa is the bounded
    coefficient multiplying a power of two. Sum terms on a common scale.
    When cancellation or a lost small term affects that sum, evaluate the row with exact
    rational arithmetic and round once. A rational number is a ratio of integers.
    This fallback preserves small differences between individually unrepresentable terms.
    """

    mantissas, exponents = [], []
    for coefficient, factors in (
        (0.5, (mass, speed, speed)),
        (-1.0, (force_1, displacement_1)),
        (-1.0, (force_2, displacement_2)),
    ):
        product = np.full(force_1.shape, coefficient)
        exponent = np.zeros(force_1.shape, dtype=np.int32)
        for factor in factors:
            mantissa, factor_exponent = np.frexp(factor)
            product *= mantissa
            exponent += factor_exponent
        mantissa, adjustment = np.frexp(product)
        mantissas.append(mantissa)
        # Zero terms must not choose the common exponent for nonzero terms.
        exponents.append(np.where(mantissa == 0.0, -10000, exponent + adjustment))
    mantissas_array, exponents_array = np.asarray(mantissas), np.asarray(exponents)
    common_exponent = np.max(exponents_array, axis=0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = np.ldexp(mantissas_array, exponents_array - common_exponent)
        summed = np.sum(scaled, axis=0)
        energy = np.ldexp(summed, common_exponent)
        acceleration = force_2 / mass
        deformation_order = force_1 - force_2
    magnitude = np.sum(np.abs(scaled), axis=0)
    needs_exact = (
        ~np.isfinite(energy)
        | ((magnitude > 0.0) & (np.abs(summed) <= 32.0 * np.finfo(float).eps * magnitude))
        | np.any((mantissas_array != 0.0) & (scaled == 0.0), axis=0)
        | ((summed != 0.0) & (energy == 0.0))
    )
    for index in np.flatnonzero(needs_exact):
        exact = (
            Fraction(float(mass[index])) * Fraction(float(speed)) ** 2 / 2
            - Fraction(float(force_1[index])) * Fraction(float(displacement_1[index]))
            - Fraction(float(force_2[index])) * Fraction(float(displacement_2[index]))
        )
        try:
            energy[index] = float(exact)
        except OverflowError as error:
            raise ValueError("energy balance numeric range is not representable") from error
        if exact != 0 and energy[index] == 0.0:
            raise ValueError("energy balance numeric range is not representable")
    for name, values in (
        ("acceleration", acceleration),
        ("deformation_order", deformation_order),
    ):
        if np.any(~np.isfinite(values)):
            raise ValueError(f"{name} numeric range is not representable")
    if np.any((force_2 != 0.0) & (acceleration == 0.0)):
        raise ValueError("acceleration numeric range is not representable")
    return np.column_stack((energy, acceleration, deformation_order))


def _samples(
    value: object,
    *,
    width: int | None = None,
    name: str,
) -> FloatArray:
    """Convert input to a finite design matrix and check its column count.

    Each row represents one design. Use the shared sample validator before checking this
    model's
    required width.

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

    Raises
    ------
    ValueError
        If the input is complex, has the wrong matrix width, or contains nonfinite values.

    Notes
    -----
    Coercible means NumPy can convert the input to an array. Float64 stores each
    floating-point value in 64 bits.
    """

    samples = as_samples(value, name=name)
    if samples.ndim != 2 or (width is not None and samples.shape[1] != width):
        expected = "a matrix" if width is None else f"a sample-major matrix with {width} columns"
        raise ValueError(f"{name} must be {expected}")
    if np.any(~np.isfinite(samples)):
        raise ValueError(f"{name} must contain finite values")
    return samples


def _vector(value: object, *, size: int, name: str) -> FloatArray:
    """Convert input to a finite vector with the specified number of entries.

    Use the shared vector validator, then check the required length.

    Parameters
    ----------
    value : object
        Input convertible to a real-valued floating-point vector.
    size : int
        Required number of entries.
    name : str
        Input name used in validation errors.

    Returns
    -------
    ndarray of shape (size,)
        Finite real vector accepted by the physical model.

    Raises
    ------
    ValueError
        If the input is complex, has the wrong shape or length, or contains nonfinite values.

    Notes
    -----
    Shared physical parameters use one vector for all design rows. Checking its length prevents
    misinterpreting one quantity as another. Nonfinite values cannot describe the model's inputs.
    """

    vector = as_vector(value, name=name)
    if vector.shape != (size,) or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector with {size} entries")
    return vector


if __name__ == "__main__":
    cycloid = solve_brachistochrone(10.0, 5.0)
    print("brachistochrone", cycloid.radius, cycloid.terminal_angle, cycloid.travel_time)
    print(bead_slide_time([cycloid.absolute_height], [10.0, 5.0, 1001]))
