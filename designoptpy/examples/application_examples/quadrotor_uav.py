# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate quadrotor unmanned aerial vehicle (UAV) performance and component feasibility.

Problem. A quadrotor is built from five components: four motors, one frame, one electronic
speed controller (ESC), one battery, and four propellers. One design row holds 13 component
variables (see :func:`quadrotor_uav_model`). :func:`quadrotor_uav_model` returns five
performance measures (:class:`QuadrotorResult`) and one physical feasibility score per
component. :func:`drone_individual_design_model` adds the fleet cost of each component.

Performance model. The usable current is the smallest of the motor current, the ESC current,
and one quarter of the battery discharge current. With the motor torque constant, it gives the
largest motor torque. Two limits then bound the propeller speed:

- the torque limit ``sqrt(tau / (CQ * rho * D**5))``, where the propeller drag torque equals
  the largest motor torque;
- the no-load bound ``Kv * V / 60`` revolutions per second. At this speed the back
  electromotive force (back-EMF), the voltage that a turning motor generates, equals the supply
  voltage. No current and no torque remain.

The accepted speed is the smaller limit, and the thrust ``CT * rho * n**2 * D**4`` uses it.
Without the voltage bound, the model would overpredict thrust, maximum speed, and hover ability
for designs with a low speed constant. Momentum theory gives the ideal hover power from the
weight that the airflow through the four propeller discs supports. The battery energy divided
by this power is the hover time. Maximum speed balances the horizontal thrust component
against a quadratic frame drag.

Assumptions and limits. Air density is fixed at sea level. The supply voltage is constant:
the model has no battery discharge curve, winding resistance, or motor efficiency. The propeller
coefficients ``CT`` and ``CQ`` are empirical fits of the pitch ratio. An empirical fit is a
formula with coefficients fitted to measured catalogue data; the component cost functions are
empirical fits too. The hover time assumes that the thrust supports the weight; it does not
test whether the propulsion can supply that power.

Physical feasibility. A convex hull is the smallest convex region that contains the catalogue
points of one component. A facet is a flat boundary face of the hull, and its normal is a
vector perpendicular to that face. Facet inequalities give a signed score: at or below zero,
the component properties lie inside or on the hull. The hull also contains property
combinations between catalogue points, so membership does not prove that such a component is
sold.

Catalogue files. Each evaluation asks the file system for the status of the five catalogue
files and reads a file again only when its identity, size, or modification time changed. This
mechanism is cache validation by file metadata. An edit that keeps all three is not detected;
ordinary editors and copies change at least one. Importing the module reads no catalogue file.
A caller that evaluates many small batches can load the facets once with
:func:`component_hull_facets` and pass them as ``hulls`` or ``hull``. That caller then does not
detect a catalogue file that changes during its run. The README in ``data/quadrotor_catalogues``
states the data source, the file format, and the data license.

Output. :func:`run` evaluates :func:`reference_design` with a 200 g payload and prints its
performance and physical feasibility. By default, it records its console output in a new
``RESULTS/quadrotor_uav/<timestamp>`` folder below the current folder. Direct execution calls
:func:`run` with this default. To write no file, call ``run(results_folder=None)`` or run the
script with ``--no-save``. The example draws no figure. For experiments, call
:func:`quadrotor_uav_model` with your own design rows.
"""

from __future__ import annotations

import argparse
import csv
import math
import stat
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from designoptpy.core.arrays import ImmutableArrayRecord, as_float_array, as_samples
from designoptpy.core.geometry import is_in_convex_hull_with_facet_normal
from designoptpy.core.io import RunArchive

type FloatArray = NDArray[np.float64]
type ComponentName = Literal["motor", "frame", "esc", "battery", "propeller"]

# Catalogue-data directory beside this example. Resolving it once at import makes catalogue
# loading independent of the working directory and removes one path resolution per call.
_DEFAULT_DATA_FOLDER = Path(__file__).resolve().parent / "data" / "quadrotor_catalogues"


@dataclass(frozen=True, slots=True, eq=False)
class QuadrotorSpeedDiagnostics(ImmutableArrayRecord):
    """Store the two rotational-speed limits and the accepted speed of each design.

    The module docstring explains the two limits.

    Attributes
    ----------
    torque_limited_speed : ndarray of shape (n_samples,)
        Speed at which the drag torque equals the largest motor torque, in revolutions per
        second ``[rev/s]``.
    no_load_speed_bound : ndarray of shape (n_samples,)
        No-load speed ``Kv * battery_voltage / 60`` in ``[rev/s]``.
    voltage_bound_active : ndarray of bool, shape (n_samples,)
        True where the torque-limited speed exceeds the no-load bound, so the voltage sets the
        accepted speed.
    accepted_rotational_speed : ndarray of shape (n_samples,)
        Smaller of the two limits in ``[rev/s]``. Thrust uses this speed.
    """

    torque_limited_speed: FloatArray
    no_load_speed_bound: FloatArray
    voltage_bound_active: NDArray[np.bool_]
    accepted_rotational_speed: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class QuadrotorResult(ImmutableArrayRecord):
    """Store quadrotor performance measures and catalogue feasibility scores for each design.

    Attributes
    ----------
    performance : ndarray of shape (n_samples, 5)
        Thrust-to-weight ratio ``[-]``, conditional ideal hover time ``[min]``, maximum speed
        ``[m/s]``, propeller collision clearance ``[m]``, and package size
        ``[inch]``. Treat hover time as achievable only when thrust-to-weight is at
        least one. Below that threshold, its positive value is an energy estimate
        under an unmet thrust assumption; maximum speed is zero.
    physical_feasibility : ndarray of shape (n_samples, 5)
        Signed convex-hull scores for the motor, frame, ESC, battery, and propeller
        catalogues. A value at or below zero is inside or on its hull.
    speed_diagnostics : QuadrotorSpeedDiagnostics
        Speed limits and accepted rotational speed of each design, for later inspection.
    """

    performance: FloatArray
    physical_feasibility: FloatArray
    speed_diagnostics: QuadrotorSpeedDiagnostics


@dataclass(frozen=True, slots=True, eq=False)
class IndividualDesignResult(ImmutableArrayRecord):
    """Store the fleet component costs and the system responses of each design row.

    Attributes
    ----------
    performance : ndarray of shape (n_samples, 10)
        Fleet motor, frame, ESC, battery, and propeller costs, followed by the five columns of
        :attr:`QuadrotorResult.performance`.
    physical_feasibility : ndarray of shape (n_samples, 5)
        Component catalogue scores of :attr:`QuadrotorResult.physical_feasibility`.
    """

    performance: FloatArray
    physical_feasibility: FloatArray


def motor_cost(speed_constant: ArrayLike) -> FloatArray:
    """Estimate the cost of one motor from its speed constant with an empirical power-law fit.

    Parameters
    ----------
    speed_constant : array_like of shape (n_samples,)
        Motor speed constant in revolutions per minute per volt ``[rpm/V]``.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-motor costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If the values are not a vector or contain nonpositive, complex, or nonfinite values.
    """

    speed_constant = _positive_values(speed_constant, "speed_constant")
    return 1.5922e5 * speed_constant**-1.3409 + 578.5293 * speed_constant**-0.4142


def frame_cost(size: ArrayLike) -> FloatArray:
    """Estimate the cost of one frame from its size with an empirical quadratic fit.

    The fit has a squared size term and a constant term, but no linear term.

    Parameters
    ----------
    size : array_like of shape (n_samples,)
        Frame size ``[inch]``.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-frame costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If the values are not a vector or contain nonpositive, complex, or nonfinite values.
    """

    size = _positive_values(size, "size")
    return 2.7722 * size**2 + 18.855


def esc_cost(current_rating: ArrayLike) -> FloatArray:
    """Estimate the cost of one ESC from its current rating with an empirical exponential fit.

    Parameters
    ----------
    current_rating : array_like of shape (n_samples,)
        ESC current rating ``[A]``.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-ESC costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If the values are not a vector or contain nonpositive, complex, or nonfinite values.
    """

    current_rating = _positive_values(current_rating, "current_rating")
    return 54.4346 * np.exp(0.0177 * current_rating)


def battery_cost(capacity: ArrayLike) -> FloatArray:
    """Estimate the cost of one battery from its capacity with an empirical linear fit.

    Parameters
    ----------
    capacity : array_like of shape (n_samples,)
        Battery capacity in milliampere-hours ``[mAh]``.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-battery costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If the values are not a vector or contain nonpositive, complex, or nonfinite values.
    """

    capacity = _positive_values(capacity, "capacity")
    return 0.0255 * capacity + 16.5971


def propeller_cost(diameter: ArrayLike) -> FloatArray:
    """Estimate the cost of one propeller from its diameter with an empirical exponential fit.

    The fit gives the cost of a four-propeller set; the function divides it by four.

    Parameters
    ----------
    diameter : array_like of shape (n_samples,)
        Propeller diameter ``[inch]``.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-propeller costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If the values are not a vector or contain nonpositive, complex, or nonfinite values.
    """

    diameter = _positive_values(diameter, "diameter")
    return 4.6038 * np.exp(0.1687 * diameter) / 4.0


@dataclass(frozen=True, slots=True)
class QuadrotorComponent:
    """Keep one component's model columns, catalogue input, fleet demand, and cost together.

    Attributes
    ----------
    columns : slice
        Zero-based design columns of the component in the 13-column design of
        :func:`quadrotor_uav_model`.
    filename : str
        Name of the catalogue file of the component.
    properties : tuple of str
        Component property names in column order. They give the catalogue headers
        ``point_<property>`` and ``normal_<property>``.
    demand : int
        Number of these components in one aircraft: four motors and four propellers, one of
        each other component.
    cost_column : int
        Zero-based column of the component row, and index into ``properties``, of the one
        property that the cost fit reads.
    cost : callable
        Unit cost of one component, in the source catalogue's monetary units, for positive
        finite values of the ``cost_column`` property, of shape ``(n_samples,)``.
    """

    columns: slice
    filename: str
    properties: tuple[str, ...]
    demand: int
    cost_column: int
    cost: Callable[[ArrayLike], FloatArray]

    @property
    def indices(self) -> tuple[int, ...]:
        """Return the zero-based design columns of the component as a tuple of int."""
        return tuple(range(self.columns.start, self.columns.stop))


#: Component table of the model, in design-column order: motor, frame, electronic speed
#: controller (ESC), battery, and propeller. The mapping is read-only.
QUADROTOR_COMPONENTS: Mapping[ComponentName, QuadrotorComponent] = MappingProxyType(
    {
        "motor": QuadrotorComponent(
            slice(0, 3), "motor_facets.csv", ("kv", "peak_current_a", "mass_g"), 4, 0, motor_cost
        ),
        "frame": QuadrotorComponent(
            slice(3, 5), "frame_facets.csv", ("size_in", "mass_g"), 1, 0, frame_cost
        ),
        "esc": QuadrotorComponent(
            slice(5, 7), "esc_facets.csv", ("current_rating_a", "mass_g"), 1, 0, esc_cost
        ),
        "battery": QuadrotorComponent(
            slice(7, 10),
            "battery_facets.csv",
            ("capacity_mah", "maximum_discharge_current_a", "mass_g"),
            1,
            0,
            battery_cost,
        ),
        "propeller": QuadrotorComponent(
            slice(10, 13),
            "propeller_facets.csv",
            ("diameter_in", "pitch_in", "mass_g"),
            4,
            0,
            propeller_cost,
        ),
    }
)


def component_hull_facets(
    component: ComponentName, *, data_folder: Path | None = None
) -> tuple[FloatArray, FloatArray]:
    """Return the facet points and inward unit normals of one component catalogue hull.

    The physical feasibility score of :func:`component_physical_feasibility` uses these
    facets. Callers can build linear inequality rows or draw the hull from them.

    Parameters
    ----------
    component : {"motor", "frame", "esc", "battery", "propeller"}
        Component catalogue to read.
    data_folder : pathlib.Path or None, default=None
        Directory that contains compatible ``<component>_facets.csv`` files. None uses the
        catalogue snapshots in ``data/quadrotor_catalogues`` beside this module.

    Returns
    -------
    points, normals : tuple of ndarray
        Read-only matrices of shape ``(n_facets, width)``: one point on each facet and the
        inward unit normal of that facet, in the component column order.

    Raises
    ------
    KeyError
        If ``component`` is not a supported component name.
    FileNotFoundError
        If the catalogue file is absent.
    ValueError
        If the catalogue file does not follow the catalogue format.
    """

    if component not in QUADROTOR_COMPONENTS:
        raise KeyError(component)
    folder = _DEFAULT_DATA_FOLDER if data_folder is None else Path(data_folder)
    return _load_hull(component, folder)


def component_physical_feasibility(
    component: ComponentName,
    designs: ArrayLike,
    *,
    data_folder: Path | None = None,
    hull: tuple[FloatArray, FloatArray] | None = None,
) -> FloatArray:
    """Return the signed catalogue hull score of each component design.

    The module docstring defines the hull, the facets, and the score.

    Parameters
    ----------
    component : {"motor", "frame", "esc", "battery", "propeller"}
        Component catalogue and expected design column layout to use.
    designs : array_like of shape (n_samples, n_component_variables)
        Positive component designs: three columns for the motor, battery, and propeller, and
        two for the frame and ESC (see :data:`QUADROTOR_COMPONENTS`).
    data_folder : pathlib.Path or None, default=None
        Directory that contains compatible ``<component>_facets.csv`` files. None uses the
        catalogue snapshots beside this module. Not read when ``hull`` is given.
    hull : tuple of ndarray or None, default=None
        Preloaded facet points and normals of this component, from
        :func:`component_hull_facets`. None checks the catalogue file in every call. Preloaded
        facets skip the file check, which is the larger part of the cost of a one-row call,
        but then a change of the catalogue file during the run is not detected.

    Returns
    -------
    ndarray of shape (n_samples,)
        Signed facet-normal score of each design. A score at or below zero lies inside or on
        the catalogue hull.

    Raises
    ------
    KeyError
        If ``component`` is not one of the supported component names.
    ValueError
        If designs have the wrong width or contain nonpositive, NaN, or infinite values, or if
        the catalogue file has other headers, a row with another column count, a value that
        is not a finite number, or no facet rows.
    FileNotFoundError
        If the selected component catalogue is absent from ``data_folder``.
    """

    definition = QUADROTOR_COMPONENTS[component]
    width = definition.columns.stop - definition.columns.start
    samples = _component_samples(designs, width, f"{component} designs")
    if hull is None:
        folder = _DEFAULT_DATA_FOLDER if data_folder is None else Path(data_folder)
        hull = _load_hull(component, folder)
    points, normals = hull
    _, score = is_in_convex_hull_with_facet_normal(points, normals, samples)
    return score


def quadrotor_uav_model(
    designs: ArrayLike,
    payload_mass: float,
    *,
    feasibility_data_folder: Path | None = None,
    battery_voltage: float = 24.0,
    hulls: Mapping[ComponentName, tuple[FloatArray, FloatArray]] | None = None,
) -> QuadrotorResult:
    """Return quadrotor performance measures and component catalogue feasibility scores.

    The module docstring describes the performance model, its assumptions, and the catalogue
    scores. The design rows are evaluated together as one vectorized batch.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 13)
        Each row uses this zero-based column order. Speed constant uses revolutions per minute
        per volt (rpm/V). Capacity uses milliampere-hours (mAh).

        ====== ======================================= ========
        Column Variable                                Unit
        ====== ======================================= ========
        0      Motor speed constant                    rpm/V
        1      Motor maximum current                   A
        2      Motor mass                              g
        3      Frame size                              inch
        4      Frame mass                              g
        5      Electronic speed controller current     A
        6      Electronic speed controller mass        g
        7      Battery capacity                        mAh
        8      Battery maximum discharge current       A
        9      Battery mass                            g
        10     Propeller diameter                      inch
        11     Propeller pitch                         inch
        12     Total mass of four propellers           g
        ====== ======================================= ========
    payload_mass : float
        Finite nonnegative mass of the carried load in grams, shared by all rows. It excludes
        the component masses.
    feasibility_data_folder : pathlib.Path or None, default=None
        Folder that contains the five compatible ``<component>_facets.csv`` catalogue files.
        None uses the catalogue snapshots beside this module. Not read when ``hulls`` is
        given.
    battery_voltage : float, default=24.0
        Positive finite supply voltage in volts ``[V]``. It sets the no-load speed bound
        ``Kv * battery_voltage / 60`` and the battery energy ``capacity * battery_voltage``.
    hulls : mapping or None, default=None
        Preloaded facet points and normals of all five components, keyed by component name,
        for example ``{name: component_hull_facets(name) for name in QUADROTOR_COMPONENTS}``.
        None checks the five catalogue files in every call. Preloaded hulls skip these file
        checks, but then a change of a catalogue file during the run is not detected. The
        file checks are the larger part of the cost of a one-row call: with preloaded hulls,
        a one-row evaluation took about 1.3 ms instead of 2.0 ms.

    Returns
    -------
    QuadrotorResult
        Five performance measures, five component feasibility scores, and the rotational
        speed diagnostics of every design row.

    Raises
    ------
    ValueError
        If the design matrix contains nonpositive, NaN, or infinite values, or has the wrong
        width; if ``payload_mass`` or ``battery_voltage`` is outside its domain; or if a
        catalogue file does not follow the catalogue format.
    FileNotFoundError
        If a required component catalogue file cannot be found.
    """

    samples = _component_samples(designs, 13, "quadrotor designs")
    payload_value = as_float_array(payload_mass, name="payload_mass")
    if payload_value.ndim != 0 or not np.isfinite(payload_value) or payload_value < 0.0:
        raise ValueError("payload_mass must be a finite nonnegative scalar")
    payload = float(payload_value)
    voltage_value = as_float_array(battery_voltage, name="battery_voltage")
    if voltage_value.ndim != 0 or not np.isfinite(voltage_value) or voltage_value <= 0.0:
        raise ValueError("battery_voltage must be a positive finite real scalar")
    voltage = float(voltage_value)

    # The full matrix is validated above, so each component block is scored directly.
    folder = _DEFAULT_DATA_FOLDER if feasibility_data_folder is None else feasibility_data_folder
    feasibility = np.column_stack(
        [
            is_in_convex_hull_with_facet_normal(
                *(_load_hull(name, Path(folder)) if hulls is None else hulls[name]),
                samples[:, definition.columns],
            )[1]
            for name, definition in QUADROTOR_COMPONENTS.items()
        ]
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
    # Two speed limits in rev/s: drag torque equals motor torque, and back-EMF equals voltage.
    torque_limited_speed = np.sqrt(maximum_torque / (torque_coefficient * 1.225 * diameter_m**5))
    no_load_speed_bound = motor_kv * voltage / 60.0
    rotational_speed = np.minimum(torque_limited_speed, no_load_speed_bound)
    speed_diagnostics = QuadrotorSpeedDiagnostics(
        torque_limited_speed,
        no_load_speed_bound,
        torque_limited_speed > no_load_speed_bound,
        rotational_speed,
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
    battery_energy = capacity_coulombs * voltage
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
    return QuadrotorResult(performance, feasibility, speed_diagnostics)


def drone_individual_design_model(
    designs: ArrayLike,
    *,
    payload_mass: float,
    number_units: int,
    economies_of_scale_factor: float,
    feasibility_data_folder: Path | None = None,
    battery_voltage: float = 24.0,
    hulls: Mapping[ComponentName, tuple[FloatArray, FloatArray]] | None = None,
) -> IndividualDesignResult:
    """Return fleet component costs, quadrotor performance, and catalogue feasibility.

    The fleet quantity of a component is ``q = demand * number_units``, with the ``demand``
    of :data:`QUADROTOR_COMPONENTS`. Its fleet cost is ``q * unit_cost * q**exponent``.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 13)
        Quadrotor component variables described by :func:`quadrotor_uav_model`.
    payload_mass : float
        Carried load mass per aircraft in grams.
    number_units : int
        Positive number of aircraft in the fleet.
    economies_of_scale_factor : float
        Finite real scalar exponent applied to the component quantity. A negative value
        models lower effective unit costs at larger quantities; zero removes the adjustment.
    feasibility_data_folder : pathlib.Path or None, default=None
        Forwarded to :func:`quadrotor_uav_model`.
    battery_voltage : float, default=24.0
        Forwarded to :func:`quadrotor_uav_model`.
    hulls : mapping or None, default=None
        Forwarded to :func:`quadrotor_uav_model`.

    Returns
    -------
    IndividualDesignResult
        Five fleet component costs, five system performance measures, and the component
        feasibility scores.

    Raises
    ------
    ValueError
        If ``number_units`` is not a positive integer, the exponent is not a finite real
        scalar, or an input fails validation in :func:`quadrotor_uav_model`.
    """

    if (
        isinstance(number_units, bool)
        or not isinstance(number_units, (int, np.integer))
        or number_units < 1
    ):
        raise ValueError("number_units must be a positive integer")
    exponent_value = as_float_array(economies_of_scale_factor, name="economies_of_scale_factor")
    if exponent_value.ndim != 0 or not np.isfinite(exponent_value):
        raise ValueError("economies_of_scale_factor must be a finite real scalar")
    exponent = float(exponent_value)
    samples = _component_samples(designs, 13, "quadrotor designs")
    system = quadrotor_uav_model(
        samples,
        payload_mass,
        feasibility_data_folder=feasibility_data_folder,
        battery_voltage=battery_voltage,
        hulls=hulls,
    )
    units = float(number_units)
    costs = np.column_stack(
        [
            definition.demand
            * units
            * definition.cost(samples[:, definition.indices[definition.cost_column]])
            * (definition.demand * units) ** exponent
            for definition in QUADROTOR_COMPONENTS.values()
        ]
    )
    return IndividualDesignResult(
        np.column_stack((costs, system.performance)),
        system.physical_feasibility,
    )


def reference_design() -> FloatArray:
    """Return the reference design as one (1, 13) row in the units of :func:`quadrotor_uav_model`.

    Each component lies inside its catalogue hull, so the row is a fixed, physically feasible
    starting point for comparisons.
    """

    return np.array(
        [[2600.0, 48.0, 28.0, 5.0, 120.0, 60.0, 27.0, 2600.0, 210.0, 250.0, 5.0, 3.0, 20.0]],
        dtype=np.float64,
    )


def run(*, results_folder: str | Path | None = "RESULTS") -> QuadrotorResult:
    """Evaluate the reference UAV with a 200 g payload and print its responses.

    The function uses the default catalogue files beside this module.

    Parameters
    ----------
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new timestamped ``quadrotor_uav`` run folder that records the console
        output. A relative path is relative to the current folder. The console prints the run
        folder first. None writes no file.

    Returns
    -------
    QuadrotorResult
        Performance and catalogue feasibility for the single reference row.
    """

    with (
        nullcontext()
        if results_folder is None
        else RunArchive(folder_name="quadrotor_uav", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}")
        result = quadrotor_uav_model(reference_design(), 200.0)
        print("performance", result.performance)
        print("physical feasibility", result.physical_feasibility)
    return result


def _load_hull(component: ComponentName, folder: Path) -> tuple[FloatArray, FloatArray]:
    """Return the read-only facet points and normals of one component catalogue.

    The function reads the file status and passes it to :func:`_read_hull` as part of the
    cache key (see "Catalogue files" in the module docstring).

    Raises
    ------
    FileNotFoundError
        If the component's catalogue file or its folder does not exist, or the path is not a
        regular file.
    OSError
        If the file status cannot be read for another reason, for example a denied permission.
    ValueError
        If the file content does not follow the catalogue format (see :func:`_read_hull`).

    Notes
    -----
    Reading five small files in every model call took most of the time of long studies, so
    each call reads only the file status. The cache key holds the absolute path, the file
    identity (device and file index), the size, and the modification time in nanoseconds.
    """

    definition = QUADROTOR_COMPONENTS[component]
    path = (folder / definition.filename).absolute()
    try:
        status = path.stat()
    except (FileNotFoundError, NotADirectoryError, ValueError):
        # A missing file or folder is a missing catalogue. Other errors, such as a denied
        # permission, propagate unchanged.
        status = None
    if status is None or not stat.S_ISREG(status.st_mode):
        raise FileNotFoundError(
            f"physical feasibility catalogue for {component!r} was not found at {path}"
        )
    return _read_hull(
        path,
        definition.properties,
        (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns),
    )


@lru_cache(maxsize=32)
def _read_hull(
    path: Path, properties: tuple[str, ...], file_key: tuple[int, int, int, int]
) -> tuple[FloatArray, FloatArray]:
    """Read the facet points and normals of one catalogue file and keep them read-only.

    The README in ``data/quadrotor_catalogues`` describes the file format. ``file_key``
    (device, file index, size, and modification time) is not used in the body; it is part of
    the cache key, so a changed file is read again.

    Returns
    -------
    points, normals : tuple of ndarray
        Read-only facet-point and inward-normal matrices of shape
        ``(n_facets, len(properties))``.

    Raises
    ------
    ValueError
        If the headers differ from the expected names, a row has another column count, a
        value is not a finite number, or the file has no facet rows.

    Notes
    -----
    :class:`float` reads the stored ``repr`` text back exactly, so the facets keep their
    values bit for bit. The least recently used (LRU) cache keeps the 32 latest files, which
    covers six folders of five catalogues. Read-only arrays prevent a caller from changing the
    cached facets.
    """

    del file_key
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
    points.flags.writeable = False
    normals.flags.writeable = False
    return points, normals


def _component_samples(value: ArrayLike, width: int, name: str) -> FloatArray:
    """Return ``value`` as a finite, strictly positive (n_samples, width) design matrix.

    The cost and physical formulas need positive values.

    Raises
    ------
    ValueError
        If the value has the wrong shape or any entry is nonpositive, NaN, or infinite.
    """

    samples = as_samples(value, name=name)
    if samples.ndim != 2 or samples.shape[1] != width:
        raise ValueError(f"{name} must be a sample-major matrix with {width} columns")
    if np.any(~np.isfinite(samples)) or np.any(samples <= 0.0):
        raise ValueError(f"{name} must contain positive finite values")
    return samples


def _positive_values(value: ArrayLike, name: str) -> FloatArray:
    """Return ``value`` as a finite, strictly positive vector of shape (n_samples,).

    Raises
    ------
    ValueError
        If the value is not one-dimensional or any entry is nonpositive, NaN, or infinite.
    """

    values = as_float_array(value, name=name, ndim=1)
    if np.any(~np.isfinite(values)) or np.any(values <= 0.0):
        raise ValueError(f"{name} must contain positive finite values")
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the reference quadrotor design and record the run below RESULTS in the "
            "current folder."
        )
    )
    parser.add_argument("--no-save", action="store_true", help="write no run folder")
    arguments = parser.parse_args()
    # run() prints its responses and records them in the run folder.
    run(results_folder=None if arguments.no_save else "RESULTS")
