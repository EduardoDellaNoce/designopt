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
from designopt.core.geometry import ellipse_2d
from designopt.core.numdiff import signal_derivative
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator
from scipy.optimize import root

type FloatArray = NDArray[np.float64]
type Curve = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class BrachistochroneSolution:
    """Cycloid radius and terminal angle connecting a prescribed endpoint."""

    radius: float
    terminal_angle: float
    horizontal_distance: float
    vertical_distance: float

    @property
    def travel_time(self) -> float:
        """Return the analytical frictionless travel time in seconds."""

        return float(np.sqrt(self.radius / 9.80) * self.terminal_angle)

    def absolute_height(self, horizontal_positions: FloatArray) -> FloatArray:
        """Evaluate height above the final point at horizontal positions."""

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
    """Return squared endpoint errors for cycloid parameters."""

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
    """Solve the cycloid joining the origin to a lower positive-distance point."""

    if horizontal_distance <= 0.0 or vertical_distance <= 0.0:
        raise ValueError("endpoint distances must be positive")
    if not np.isfinite(initial_angle) or not 0.0 < initial_angle < 2.0 * np.pi:
        raise ValueError("initial_angle must lie in (0, 2*pi)")

    def residual(values: FloatArray) -> FloatArray:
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
    """Evaluate bead travel time for height functions."""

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
    """Evaluate the two-force simplified car-crash model."""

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
    """Evaluate the force, mass, and displacement car-crash model."""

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
    """Evaluate performance and physical-feasibility ellipse scores."""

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
    """Return one Euclidean-distance column per center."""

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
    energy = 0.5 * mass * speed**2 - (
        force_1 * displacement_1 + force_2 * displacement_2
    )
    return np.column_stack((energy, force_2 / mass, force_1 - force_2))


def _samples(
    value: object,
    *,
    width: int | None = None,
    name: str,
) -> FloatArray:
    samples = np.asarray(value, dtype=np.float64)
    if samples.ndim != 2 or (width is not None and samples.shape[1] != width):
        expected = "a matrix" if width is None else f"a sample-major matrix with {width} columns"
        raise ValueError(f"{name} must be {expected}")
    if np.any(~np.isfinite(samples)):
        raise ValueError(f"{name} must contain finite values")
    return samples


def _vector(value: object, *, size: int, name: str) -> FloatArray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or np.any(~np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite vector with {size} entries")
    return vector


if __name__ == "__main__":
    cycloid = solve_brachistochrone(10.0, 5.0)
    print("brachistochrone", cycloid.radius, cycloid.terminal_angle, cycloid.travel_time)
    print(bead_slide_time([cycloid.absolute_height], [10.0, 5.0, 1001]))
