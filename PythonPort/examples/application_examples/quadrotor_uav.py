"""Evaluate quadrotor unmanned aerial vehicle (UAV) performance and component feasibility.

Python-local snapshots of the five original catalogue hulls determine
physical-feasibility scores. They are loaded lazily, so this module has no
import-time I/O and model calls can inject a different data folder. Catalogue
redistribution rights remain unresolved; the adjacent data provenance records
their origin and release restriction independently of this module's license.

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
from numpy.typing import NDArray

from designopt.core.arrays import ImmutableArrayRecord, as_float_array, as_samples
from designopt.core.geometry import is_in_convex_hull_with_facet_normal

type FloatArray = NDArray[np.float64]
type ComponentName = Literal["motor", "frame", "esc", "battery", "propeller"]

_COMPONENT_FILES: dict[ComponentName, tuple[str, tuple[str, ...]]] = {
    "motor": ("motor_facets.csv", ("kv", "peak_current_a", "mass_g")),
    "frame": ("frame_facets.csv", ("size_in", "mass_g")),
    "esc": ("esc_facets.csv", ("current_rating_a", "mass_g")),
    "battery": ("battery_facets.csv", ("capacity_mah", "maximum_discharge_current_a", "mass_g")),
    "propeller": ("propeller_facets.csv", ("diameter_in", "pitch_in", "mass_g")),
}


@dataclass(frozen=True, slots=True, eq=False)
class QuadrotorResult(ImmutableArrayRecord):
    """Outputs of the quadrotor performance and feasibility model.

    Attributes
    ----------
    performance : ndarray of shape (n_samples, 5)
        Thrust-to-weight ratio ``[-]``, hover time ``[min]``, maximum speed
        ``[m/s]``, propeller collision clearance ``[m]``, and package size
        ``[inch]``.
    physical_feasibility : ndarray of shape (n_samples, 5)
        Signed convex-hull feasibility scores for motor, frame, ESC, battery,
        and propeller catalogues. Nonpositive values are inside their hulls.
    """

    performance: FloatArray
    physical_feasibility: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class IndividualDesignResult(ImmutableArrayRecord):
    """Outputs of the fleet-level individual-design model.

    Attributes
    ----------
    performance : ndarray of shape (n_samples, 10)
        Fleet motor, frame, ESC, battery, and propeller costs followed by the
        five columns of :class:`QuadrotorResult.performance`.
    physical_feasibility : ndarray of shape (n_samples, 5)
        Component-catalogue scores inherited from the system model.
    """

    performance: FloatArray
    physical_feasibility: FloatArray


def motor_cost(designs: object) -> FloatArray:
    """Estimate single-motor cost from its speed constant.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3)
        Motor speed constant ``[rpm/V]``, maximum current ``[A]``, and mass
        ``[g]``. The empirical cost fit uses only speed constant, while the
        complete shape maintains the component-model interface.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-motor costs in the source catalogue's monetary units.
    """

    speed_constant = _component_samples(designs, 3, "motor designs")[:, 0]
    return 1.5922e5 * speed_constant**-1.3409 + 578.5293 * speed_constant**-0.4142


def frame_cost(designs: object) -> FloatArray:
    """Estimate single-frame cost from frame size.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2)
        Frame size ``[inch]`` and mass ``[g]``. Only size enters the empirical
        cost fit.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-frame costs in the source catalogue's monetary units.
    """

    size = _component_samples(designs, 2, "frame designs")[:, 0]
    return 2.7722 * size**2 + 18.553


def esc_cost(designs: object) -> FloatArray:
    """Estimate single electronic-speed-controller cost.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2)
        ESC current rating ``[A]`` and mass ``[g]``. Only current rating enters
        the empirical exponential fit.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-ESC costs in the source catalogue's monetary units.
    """

    current = _component_samples(designs, 2, "ESC designs")[:, 0]
    return 54.4346 * np.exp(0.0177 * current)


def battery_cost(designs: object) -> FloatArray:
    """Estimate single-battery cost from capacity.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3)
        Capacity ``[mAh]``, maximum discharge current ``[A]``, and mass ``[g]``.
        Only capacity enters the empirical linear fit.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-battery costs in the source catalogue's monetary units.
    """

    capacity = _component_samples(designs, 3, "battery designs")[:, 0]
    return 0.0255 * capacity + 16.5971


def propeller_cost(designs: object) -> FloatArray:
    """Estimate single-propeller cost from diameter.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3)
        Propeller diameter ``[inch]``, pitch ``[inch]``, and four-propeller
        mass ``[g]``. Only diameter enters the empirical fit; division by four
        converts the fitted set cost to a single-propeller cost.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-propeller costs in the source catalogue's monetary units.
    """

    diameter = _component_samples(designs, 3, "propeller designs")[:, 0]
    return 4.6038 * np.exp(0.1687 * diameter) / 4.0


def component_physical_feasibility(
    component: ComponentName,
    designs: object,
    *,
    data_folder: Path | None = None,
) -> FloatArray:
    """Score component designs against an original catalogue convex hull.

    Parameters
    ----------
    component : {"motor", "frame", "esc", "battery", "propeller"}
        Component catalogue and expected design schema to use.
    designs : array_like of shape (n_samples, n_component_variables)
        Positive component designs. Expected widths are three for motor,
        battery, and propeller and two for frame and ESC.
    data_folder : pathlib.Path, optional
        Directory that contains compatible ``<component>_facets.csv`` files.
        By default the adjacent Python-local catalogue snapshots are used.

    Returns
    -------
    ndarray of shape (n_samples,)
        Signed facet-normal score for each design. Scores no greater than zero
        lie inside or on the catalogue convex hull.

    Raises
    ------
    KeyError
        If ``component`` is not one of the supported component names.
    ValueError
        If designs have the wrong width or contain nonpositive/non-finite data.
    FileNotFoundError
        If the selected component catalogue is absent from ``data_folder``.
    ValueError
        If the catalogue file has other headers, a row with another column count, a value
        that is not a finite number, or no facet rows.
    """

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
    """Evaluate quadrotor performance and component physical feasibility.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 13)
        Rows follow the model column order: motor speed constant ``[rpm/V]``,
        maximum current ``[A]``, and mass ``[g]``; frame size ``[inch]`` and
        mass ``[g]``; ESC current rating ``[A]`` and mass ``[g]``; battery
        capacity ``[mAh]``, maximum discharge current ``[A]``, and mass ``[g]``;
        and propeller diameter ``[inch]``, pitch ``[inch]``, and total mass of
        four propellers ``[g]``.
    payload_mass : float
        Real scalar payload mass in grams. It must be finite and nonnegative.
    feasibility_data_folder : pathlib.Path, optional
        Alternate folder that contains the five compatible ``<component>_facets.csv``
        catalogue files. The default snapshots are owned by this Python example.

    Returns
    -------
    QuadrotorResult
        Five performance measures and five component feasibility scores for
        every design row. See :class:`QuadrotorResult` for column definitions.

    Raises
    ------
    ValueError
        If the design matrix contains nonpositive/non-finite values, has the
        wrong width, or payload mass is invalid.
    FileNotFoundError
        If a required component catalogue file cannot be found.

    Notes
    -----
    The model limits current by motor, ESC, and one quarter of battery discharge
    current. It uses fixed sea-level air density, 24 V battery voltage, simple
    propeller coefficient fits, momentum-theory hover power, and a quadratic
    frame drag-area approximation. A design unable to hover receives zero
    horizontal force and maximum speed.
    """

    samples = _component_samples(designs, 13, "quadrotor designs")
    payload_value = as_float_array(payload_mass, name="payload_mass")
    if payload_value.ndim != 0 or not np.isfinite(payload_value) or payload_value < 0.0:
        raise ValueError("payload_mass must be a finite nonnegative scalar")
    payload = float(payload_value)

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
    rotational_speed = np.sqrt(maximum_torque / (torque_coefficient * 1.225 * diameter_m**5))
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
    """Evaluate fleet component costs and quadrotor performance.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 13)
        Quadrotor component variables described by :func:`quadrotor_uav_model`.
    payload_mass : float
        Payload mass per aircraft in grams.
    number_units : int
        Positive number of aircraft in the fleet.
    economies_of_scale_factor : float
        Finite exponent applied to component quantity. Negative values model
        lower effective unit costs at larger quantities; zero removes the
        economies-of-scale adjustment.
    feasibility_data_folder : pathlib.Path, optional
        Alternate component-catalogue directory. By default the adjacent
        Python-local snapshots are used.

    Returns
    -------
    IndividualDesignResult
        Five fleet component costs, five system performance measures, and the
        corresponding component feasibility scores.

    Raises
    ------
    ValueError
        If ``number_units`` is not positive, the scale exponent is non-finite,
        or an input fails validation in :func:`quadrotor_uav_model`.

    Notes
    -----
    Each aircraft uses four motors and four propellers but one frame, ESC, and
    battery.
    """

    if (
        isinstance(number_units, bool)
        or not isinstance(number_units, (int, np.integer))
        or number_units < 1
    ):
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
    """Return the reference design of the quadrotor model.

    Returns
    -------
    ndarray of shape (1, 13)
        One reference row in the exact unit and column convention accepted by
        :func:`quadrotor_uav_model`.
    """

    return np.array(
        [[2600.0, 48.0, 28.0, 5.0, 120.0, 60.0, 27.0, 2600.0, 210.0, 250.0, 5.0, 3.0, 20.0]],
        dtype=np.float64,
    )


def run() -> QuadrotorResult:
    """Evaluate the reference unmanned aerial vehicle (UAV) with a 200-gram payload.

    Returns
    -------
    QuadrotorResult
        Performance and catalogue feasibility for the single reference row.
    """

    return quadrotor_uav_model(reference_design(), 200.0)


def _default_data_folder() -> Path:
    """Return this Python example's independently retained catalogue folder."""

    return Path(__file__).resolve().parent / "data" / "quadrotor_catalogues"


def refresh_component_catalogues() -> None:
    """Invalidate cached hulls after editing catalogue files at the same path.

    The next model evaluation reloads the requested component data from disk.
    Existing returned numerical records retain their independently owned values.
    """
    _load_hull.cache_clear()


@lru_cache(maxsize=10)
def _load_hull(component: ComponentName, resolved_folder: str) -> tuple[FloatArray, FloatArray]:
    """Load and cache immutable facet points and normals for one catalogue.

    Parameters
    ----------
    component : ComponentName
        Component catalogue to load.
    resolved_folder : str
        Absolute catalogue directory. Including it in the cache key keeps
        alternate injected data folders independent.

    Returns
    -------
    points, normals : tuple of ndarray
        Read-only facet-point and inward-normal matrices from the catalogue file.

    Raises
    ------
    FileNotFoundError
        If the component's catalogue file does not exist.
    ValueError
        If the headers differ from the expected names, a row has another column count, a
        value is not a finite number, or the file has no facet rows.
    """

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
    points = as_samples(np.ascontiguousarray(table[:, :width]), name="catalogue facet points")
    normals = as_samples(np.ascontiguousarray(table[:, width:]), name="catalogue facet normals")
    points.setflags(write=False)
    normals.setflags(write=False)
    return points, normals


def _component_samples(value: object, width: int, name: str) -> FloatArray:
    """Validate a positive, finite component design matrix.

    Parameters
    ----------
    value : object
        Value coercible to a floating-point array.
    width : int
        Required number of component-variable columns.
    name : str
        Descriptive input name used in errors.

    Returns
    -------
    ndarray of shape (n_samples, width)
        Positive ``float64`` component samples.

    Raises
    ------
    ValueError
        If the value has the wrong shape or any entry is nonpositive/non-finite.
    """

    samples = as_samples(value, name=name)
    if samples.ndim != 2 or samples.shape[1] != width:
        raise ValueError(f"{name} must be a sample-major matrix with {width} columns")
    if np.any(~np.isfinite(samples)) or np.any(samples <= 0.0):
        raise ValueError(f"{name} must contain positive finite values")
    return samples


if __name__ == "__main__":
    evaluation = run()
    print("performance", evaluation.performance)
    print("physical feasibility", evaluation.physical_feasibility)
