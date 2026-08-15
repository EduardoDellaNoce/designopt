"""Evaluate quadrotor unmanned aerial vehicle (UAV) performance and component feasibility.

The five original catalogue hulls remain the source of physical-feasibility
scores. They are loaded lazily from the ``data/quadrotor_catalogues`` folder beside
this module, so the module has no import-time I/O. Model calls can inject a
different data folder when deployed independently.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from designopt.core.geometry import is_in_convex_hull_with_facet_normal
from numpy.typing import NDArray

type FloatArray = NDArray[np.float64]
type ComponentName = Literal["motor", "frame", "esc", "battery", "propeller"]

_COMPONENT_FILES: dict[ComponentName, tuple[str, tuple[str, ...]]] = {
    "motor": ("motor_facets.csv", ("kv", "peak_current_a", "mass_g")),
    "frame": ("frame_facets.csv", ("size_in", "mass_g")),
    "esc": ("esc_facets.csv", ("current_rating_a", "mass_g")),
    "battery": ("battery_facets.csv", ("capacity_mah", "maximum_discharge_current_a", "mass_g")),
    "propeller": ("propeller_facets.csv", ("diameter_in", "pitch_in", "mass_g")),
}


@dataclass(frozen=True, slots=True)
class QuadrotorResult:
    """System measures and five component-catalogue feasibility scores."""

    performance: FloatArray
    physical_feasibility: FloatArray


@dataclass(frozen=True, slots=True)
class IndividualDesignResult:
    """Fleet component costs, system measures, and feasibility scores."""

    performance: FloatArray
    physical_feasibility: FloatArray


def motor_cost(designs: object) -> FloatArray:
    """Return the fitted single-motor cost from motor speed constant."""

    speed_constant = _component_samples(designs, 3, "motor designs")[:, 0]
    return 1.5922e5 * speed_constant**-1.3409 + 578.5293 * speed_constant**-0.4142


def frame_cost(designs: object) -> FloatArray:
    """Return the fitted single-frame cost from frame size."""

    size = _component_samples(designs, 2, "frame designs")[:, 0]
    return 2.7722 * size**2 + 18.553


def esc_cost(designs: object) -> FloatArray:
    """Return the fitted single-ESC cost from current rating."""

    current = _component_samples(designs, 2, "ESC designs")[:, 0]
    return 54.4346 * np.exp(0.0177 * current)


def battery_cost(designs: object) -> FloatArray:
    """Return the fitted single-battery cost from capacity."""

    capacity = _component_samples(designs, 3, "battery designs")[:, 0]
    return 0.0255 * capacity + 16.5971


def propeller_cost(designs: object) -> FloatArray:
    """Return the fitted single-propeller cost from diameter."""

    diameter = _component_samples(designs, 3, "propeller designs")[:, 0]
    return 4.6038 * np.exp(0.1687 * diameter) / 4.0


def component_physical_feasibility(
    component: ComponentName,
    designs: object,
    *,
    data_folder: Path | None = None,
) -> FloatArray:
    """Score component designs against the original catalogue convex hull."""

    widths: dict[ComponentName, int] = {
        "motor": 3,
        "frame": 2,
        "esc": 2,
        "battery": 3,
        "propeller": 3,
    }
    samples = _component_samples(designs, widths[component], f"{component} designs")
    folder = _default_data_folder() if data_folder is None else Path(data_folder)
    points, normals = _load_hull(component, str(folder.resolve()))
    _, score = is_in_convex_hull_with_facet_normal(points, normals, samples)
    return score


def quadrotor_uav_model(
    designs: object,
    payload_mass: float,
    *,
    feasibility_data_folder: Path | None = None,
) -> QuadrotorResult:
    """Evaluate thrust, endurance, speed, packaging, and catalogue feasibility.

    The 13 sample columns are: motor ``Kv/current/mass``, frame
    ``size/mass``, ESC ``current/mass``, battery
    ``capacity/discharge-current/mass``, and propeller
    ``diameter/pitch/four-propeller-mass``.
    """

    samples = _component_samples(designs, 13, "quadrotor designs")
    payload = float(payload_mass)
    if not np.isfinite(payload) or payload < 0.0:
        raise ValueError("payload_mass must be finite and nonnegative")

    feasibility = np.column_stack(
        (
            component_physical_feasibility(
                "motor", samples[:, 0:3], data_folder=feasibility_data_folder
            ),
            component_physical_feasibility(
                "frame", samples[:, 3:5], data_folder=feasibility_data_folder
            ),
            component_physical_feasibility(
                "esc", samples[:, 5:7], data_folder=feasibility_data_folder
            ),
            component_physical_feasibility(
                "battery", samples[:, 7:10], data_folder=feasibility_data_folder
            ),
            component_physical_feasibility(
                "propeller", samples[:, 10:13], data_folder=feasibility_data_folder
            ),
        )
    )

    motor_kv, motor_current, motor_mass = samples[:, 0:3].T
    frame_size, frame_mass = samples[:, 3:5].T
    esc_current, esc_mass = samples[:, 5:7].T
    battery_capacity, battery_current, battery_mass = samples[:, 7:10].T
    propeller_diameter, propeller_pitch, propeller_mass = samples[:, 10:13].T
    inch_to_meter = 0.0254
    total_mass = (
        4.0 * motor_mass + frame_mass + esc_mass + battery_mass + propeller_mass + payload
    ) / 1000.0
    weight = total_mass * 9.81
    diameter_m = inch_to_meter * propeller_diameter
    frame_size_m = inch_to_meter * frame_size
    pitch_m = inch_to_meter * propeller_pitch
    capacity_coulombs = battery_capacity * 3.6

    torque_constant = 60.0 / (2.0 * np.pi * motor_kv)
    maximum_current = np.minimum.reduce((motor_current, esc_current, battery_current / 4.0))
    maximum_torque = torque_constant * maximum_current
    pitch_ratio = (pitch_m - inch_to_meter) / (7.0 * inch_to_meter)
    thrust_coefficient = 0.04 + 0.03 * pitch_ratio
    torque_coefficient = 0.005 + 0.008 * pitch_ratio
    rotational_speed = np.sqrt(
        maximum_torque / (torque_coefficient * 1.225 * diameter_m**5)
    )
    thrust_per_motor = thrust_coefficient * 1.225 * rotational_speed**2 * diameter_m**4
    maximum_thrust = 4.0 * thrust_per_motor
    thrust_to_weight = maximum_thrust / weight
    can_hover = maximum_thrust >= weight
    horizontal_force = np.sqrt(np.maximum(maximum_thrust**2 - weight**2, 0.0))
    horizontal_force[~can_hover] = 0.0
    inclination = np.zeros(samples.shape[0], dtype=np.float64)
    inclination[can_hover] = np.arcsin(weight[can_hover] / maximum_thrust[can_hover])
    frame_area_base = 4.5e-4 * frame_size**2
    drag_area = frame_area_base + frame_area_base * np.cos(inclination)
    maximum_speed = np.sqrt(2.0 * horizontal_force / (1.225 * 1.1 * drag_area))
    battery_energy = capacity_coulombs * 24.0
    total_disc_area = 4.0 * np.pi * (diameter_m / 2.0) ** 2
    hover_power = weight**1.5 / np.sqrt(2.0 * 1.225 * total_disc_area)
    hover_minutes = battery_energy / hover_power / 60.0
    collision_clearance = frame_size_m - diameter_m
    package_size_inches = (frame_size_m * np.sqrt(2.0) + diameter_m) / inch_to_meter
    performance = np.column_stack(
        (
            thrust_to_weight,
            hover_minutes,
            maximum_speed,
            collision_clearance,
            package_size_inches,
        )
    )
    return QuadrotorResult(performance, feasibility)


def drone_individual_design_model(
    designs: object,
    *,
    payload_mass: float,
    number_units: int,
    economies_of_scale_factor: float,
    feasibility_data_folder: Path | None = None,
) -> IndividualDesignResult:
    """Evaluate fleet costs followed by the five system performance measures."""

    if isinstance(number_units, bool) or number_units < 1:
        raise ValueError("number_units must be a positive integer")
    if not np.isfinite(economies_of_scale_factor):
        raise ValueError("economies_of_scale_factor must be finite")
    samples = _component_samples(designs, 13, "quadrotor designs")
    system = quadrotor_uav_model(
        samples,
        payload_mass,
        feasibility_data_folder=feasibility_data_folder,
    )
    units = float(number_units)
    motor_units = 4.0 * units
    costs = np.column_stack(
        (
            motor_units * motor_cost(samples[:, 0:3]) * motor_units**economies_of_scale_factor,
            units * frame_cost(samples[:, 3:5]) * units**economies_of_scale_factor,
            units * esc_cost(samples[:, 5:7]) * units**economies_of_scale_factor,
            units * battery_cost(samples[:, 7:10]) * units**economies_of_scale_factor,
            motor_units
            * propeller_cost(samples[:, 10:13])
            * motor_units**economies_of_scale_factor,
        )
    )
    return IndividualDesignResult(
        np.column_stack((costs, system.performance)),
        system.physical_feasibility,
    )


def reference_design() -> FloatArray:
    """Return the reference design of the quadrotor model."""

    return np.array(
        [[2600.0, 48.0, 28.0, 5.0, 120.0, 60.0, 27.0, 2600.0, 210.0, 250.0,
          5.0, 3.0, 20.0]],
        dtype=np.float64,
    )


def run() -> QuadrotorResult:
    """Evaluate the reference unmanned aerial vehicle (UAV) design with a 200-gram payload."""

    return quadrotor_uav_model(reference_design(), 200.0)


def _default_data_folder() -> Path:
    return Path(__file__).resolve().parent / "data" / "quadrotor_catalogues"


@lru_cache(maxsize=10)
def _load_hull(component: ComponentName, resolved_folder: str) -> tuple[FloatArray, FloatArray]:
    filename, properties = _COMPONENT_FILES[component]
    path = Path(resolved_folder) / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"physical-feasibility catalogue for {component!r} was not found at {path}"
        )
    expected = [f"point_{name}" for name in properties] + [f"normal_{name}" for name in properties]
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows or rows[0] != expected:
        found = rows[0] if rows else []
        raise ValueError(f"catalogue {path} must have the headers {expected}; found {found}")
    values: list[list[float]] = []
    for line, row in enumerate(rows[1:], start=2):
        if len(row) != len(expected):
            raise ValueError(
                f"catalogue {path} line {line} must have {len(expected)} values; found {len(row)}"
            )
        try:
            numbers = [float(text) for text in row]
        except ValueError as error:
            raise ValueError(f"catalogue {path} line {line} holds a nonnumeric value") from error
        if not all(math.isfinite(number) for number in numbers):
            raise ValueError(f"catalogue {path} line {line} holds a nonfinite value")
        values.append(numbers)
    if not values:
        raise ValueError(f"catalogue {path} has no facet rows")
    table = np.array(values, dtype=np.float64)
    width = len(properties)
    points = np.ascontiguousarray(table[:, :width])
    normals = np.ascontiguousarray(table[:, width:])
    points.setflags(write=False)
    normals.setflags(write=False)
    return points, normals


def _component_samples(value: object, width: int, name: str) -> FloatArray:
    samples = np.asarray(value, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != width:
        raise ValueError(f"{name} must be a sample-major matrix with {width} columns")
    if np.any(~np.isfinite(samples)) or np.any(samples <= 0.0):
        raise ValueError(f"{name} must contain positive finite values")
    return samples


if __name__ == "__main__":
    evaluation = run()
    print("performance", evaluation.performance)
    print("physical feasibility", evaluation.physical_feasibility)
