# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate quadrotor unmanned aerial vehicle (UAV) performance and component feasibility.

The module evaluates every design row with a 13-variable model.
Five catalogue convex hulls determine component feasibility scores.
Each evaluation checks the catalogue files and reads a file only when it is new or changed.
An alternate data folder can replace them. A caller that evaluates many small batches can load
the facets once (:func:`component_hull_facets`) and pass them as ``hulls`` or ``hull``; such a
caller does not detect a catalogue file that changes during its run. The file check is the
larger part of the cost of a one-row evaluation: with preloaded facets, a one-row model
evaluation took about 1.3 ms instead of 2.0 ms.
Importing the module reads no catalogue files.
The README in ``data/quadrotor_catalogues`` states the data source, the file format, and the
data license.

A convex hull is the smallest convex region containing the catalogue points.
Facet inequalities classify designs relative to its flat boundary faces.

:func:`run` evaluates the reference design and prints its performance and physical
feasibility. By default, it records its console output in a new
``RESULTS/quadrotor_uav/<timestamp>`` folder below the current folder. Direct execution calls
:func:`run` with this default. To write no file, call ``run(results_folder=None)`` or run the
script with ``--no-save``. The example draws no figure.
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

    Two limits bound the propeller speed. The torque limit is the speed at which the
    propeller drag torque equals the largest motor torque. The no-load bound
    ``Kv * battery_voltage / 60`` is the speed at which the motor back electromotive force
    (back-EMF) equals the supply voltage. The back-EMF is the voltage that a turning motor
    generates. The model uses the smaller speed.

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

    Each row retains five performance measures and five
    component scores in the documented column order.
    Nonpositive signed hull scores indicate membership in the corresponding catalogue hull.

    Attributes
    ----------
    performance : ndarray of shape (n_samples, 5)
        Thrust-to-weight ratio ``[-]``, conditional ideal hover time ``[min]``, maximum speed
        ``[m/s]``, propeller collision clearance ``[m]``, and package size
        ``[inch]``. Treat hover time as achievable only when thrust-to-weight is at
        least one. Below that threshold, its positive value is an energy estimate
        under an unmet thrust assumption; maximum speed is zero.
    physical_feasibility : ndarray of shape (n_samples, 5)
        Signed convex-hull feasibility scores for motor, frame, electronic
        speed controller (ESC), battery, and propeller catalogues.
        Nonpositive values are inside their hulls.
    speed_diagnostics : QuadrotorSpeedDiagnostics
        Torque-limited speed, no-load speed bound, active-bound flags, and accepted
        rotational speed of each design, for later inspection.

    A convex hull is the smallest convex region containing the catalogue points. Its
    signed score identifies the side of its boundary.
    """

    performance: FloatArray
    physical_feasibility: FloatArray
    speed_diagnostics: QuadrotorSpeedDiagnostics


@dataclass(frozen=True, slots=True, eq=False)
class IndividualDesignResult(ImmutableArrayRecord):
    """Store component costs and system responses for a fleet of aircraft.

    Every aircraft of the fleet has its own design row.
    The performance array prepends the five fleet cost columns to the quadrotor performance
    measures. Component feasibility scores stay separate, so cost scaling does not change their
    meaning.

    Attributes
    ----------
    performance : ndarray of shape (n_samples, 10)
        Fleet motor, frame, electronic speed controller (ESC), battery, and propeller
        costs followed by the five columns of :class:`QuadrotorResult.performance`.
    physical_feasibility : ndarray of shape (n_samples, 5)
        Component-catalogue scores inherited from the system model.
    """

    performance: FloatArray
    physical_feasibility: FloatArray


def motor_cost(designs: ArrayLike) -> FloatArray:
    """Estimate one motor's cost from its speed constant.

    The estimate uses the empirical power-law fit.
    The full three-column input remains required even though the fit uses only speed constant.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3)
        Motor speed constant in revolutions per minute per volt
        ``[rpm/V]``, maximum current ``[A]``, and mass
        ``[g]``. The empirical cost fit uses only speed constant, while the
        complete shape maintains the component-model interface.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-motor costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If designs have the wrong width or contain nonpositive, complex, or nonfinite values.

    Notes
    -----
    An empirical fit approximates measured catalogue data. A power law raises the speed
    constant to a fitted exponent.
    """

    speed_constant = _component_samples(designs, 3, "motor designs")[:, 0]
    return 1.5922e5 * speed_constant**-1.3409 + 578.5293 * speed_constant**-0.4142


def frame_cost(designs: ArrayLike) -> FloatArray:
    """Estimate one frame's cost from its size.

    The estimate uses the empirical quadratic fit.
    Frame mass remains part of the component input but does not enter the cost formula.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2)
        Frame size ``[inch]`` and mass ``[g]``. Only size enters the empirical cost fit.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-frame costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If designs have the wrong width or contain nonpositive, complex, or nonfinite values.

    Notes
    -----
    An empirical fit approximates measured catalogue data. The fit has a squared size term and
    a constant term, ``2.7722 * size**2 + 18.855``; it has no linear term. Least squares on the
    frame price and size of the supplier rows gives these coefficients.
    """

    size = _component_samples(designs, 2, "frame designs")[:, 0]
    return 2.7722 * size**2 + 18.855


def esc_cost(designs: ArrayLike) -> FloatArray:
    """Estimate one electronic speed controller (ESC) cost from its current rating.

    The estimate uses the empirical exponential fit.
    Controller mass remains part of the input but does not enter the formula.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 2)
        Electronic speed controller (ESC) current rating ``[A]`` and mass ``[g]``.
        Only current rating enters the empirical exponential fit.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single electronic speed controller (ESC)
        costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If designs have the wrong width or contain nonpositive, complex, or nonfinite values.

    Notes
    -----
    An empirical fit approximates measured catalogue data. The exponential fit changes
    cost exponentially with current rating.
    """

    current = _component_samples(designs, 2, "ESC designs")[:, 0]
    return 54.4346 * np.exp(0.0177 * current)


def battery_cost(designs: ArrayLike) -> FloatArray:
    """Estimate one battery's cost from its capacity.

    The estimate uses the empirical linear fit.
    Discharge current and mass remain required input columns but do not enter the cost formula.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 3)
        Capacity in milliampere-hours ``[mAh]``, maximum discharge current ``[A]``, and mass
        ``[g]``.
        Only capacity enters the empirical linear fit.

    Returns
    -------
    ndarray of shape (n_samples,)
        Fitted single-battery costs in the source catalogue's monetary units.

    Raises
    ------
    ValueError
        If designs have the wrong width or contain nonpositive, complex, or nonfinite values.

    Notes
    -----
    An empirical fit approximates measured catalogue data. A linear fit combines a
    constant and a capacity-dependent term.
    """

    capacity = _component_samples(designs, 3, "battery designs")[:, 0]
    return 0.0255 * capacity + 16.5971


def propeller_cost(designs: ArrayLike) -> FloatArray:
    """Estimate one propeller's cost from its diameter.

    The estimate uses the empirical exponential fit for a four-propeller set, then divides
    by four.
    Pitch and set mass remain required input columns but do not enter the cost formula.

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

    Raises
    ------
    ValueError
        If designs have the wrong width or contain nonpositive, complex, or nonfinite values.

    Notes
    -----
    An empirical fit approximates measured catalogue data. The exponential fit changes
    set cost exponentially with diameter.
    """

    diameter = _component_samples(designs, 3, "propeller designs")[:, 0]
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
    cost : callable
        Unit cost of one component, in the source catalogue's monetary units, for positive
        finite component rows of shape ``(n_samples, width)``.
    """

    columns: slice
    filename: str
    properties: tuple[str, ...]
    demand: int
    cost: Callable[[ArrayLike], FloatArray]

    @property
    def indices(self) -> tuple[int, ...]:
        """Return the zero-based design columns of the component as a tuple.

        No call-time inputs.

        Returns
        -------
        tuple of int
            ``tuple(range(columns.start, columns.stop))``.
        """
        return tuple(range(self.columns.start, self.columns.stop))


#: Component table of the model, in design-column order: motor, frame, electronic speed
#: controller (ESC), battery, and propeller. The mapping is read-only.
QUADROTOR_COMPONENTS: Mapping[ComponentName, QuadrotorComponent] = MappingProxyType(
    {
        "motor": QuadrotorComponent(
            slice(0, 3), "motor_facets.csv", ("kv", "peak_current_a", "mass_g"), 4, motor_cost
        ),
        "frame": QuadrotorComponent(
            slice(3, 5), "frame_facets.csv", ("size_in", "mass_g"), 1, frame_cost
        ),
        "esc": QuadrotorComponent(
            slice(5, 7), "esc_facets.csv", ("current_rating_a", "mass_g"), 1, esc_cost
        ),
        "battery": QuadrotorComponent(
            slice(7, 10),
            "battery_facets.csv",
            ("capacity_mah", "maximum_discharge_current_a", "mass_g"),
            1,
            battery_cost,
        ),
        "propeller": QuadrotorComponent(
            slice(10, 13),
            "propeller_facets.csv",
            ("diameter_in", "pitch_in", "mass_g"),
            4,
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
    data_folder : pathlib.Path, optional
        Directory that contains compatible ``<component>_facets.csv`` files. By default the
        adjacent catalogue snapshots are used.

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
    """Return signed catalogue-hull scores for each component design.

    Load the selected catalogue's facet points and normals.
    The facet inequalities identify designs inside or on its convex hull.
    A hull interpolates the observed catalogue region; it does
    not prove that every point represents a sold component.
    Electronic speed controller (ESC) designs have two columns.

    Parameters
    ----------
    component : {"motor", "frame", "esc", "battery", "propeller"}
        Component catalogue and expected design column layout to use.
    designs : array_like of shape (n_samples, n_component_variables)
        Positive component designs. Expected widths are three for motor,
        battery, and propeller and two for frame and electronic speed controller (ESC).
    data_folder : pathlib.Path, optional
        Directory that contains compatible ``<component>_facets.csv`` files.
        By default the adjacent catalogue snapshots are used.
    hull : tuple of ndarray, optional
        Preloaded facet points and normals of this component, from
        :func:`component_hull_facets`. ``None`` (default) checks the catalogue file in every
        call. Preloaded facets skip the file check, which is the larger part of the cost of a
        one-row call, but a change of the catalogue file during the run is then not detected.
        ``data_folder`` is not read when ``hull`` is given.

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
        If designs have the wrong width or contain nonpositive values,
        not-a-number (NaN) values, or infinity.
    FileNotFoundError
        If the selected component catalogue is absent from ``data_folder``.
    ValueError
        If the catalogue file has other headers, a row with another column count, a value
        that is not a finite number, or no facet rows.

    Notes
    -----
    A convex hull is the smallest convex region containing the catalogue points.
    A facet is a flat boundary face, and its normal is a vector perpendicular to that face.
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

    Each row supplies 13 component variables. All designs share the payload mass: the
    carried load mass in grams.
    Motor, electronic speed controller (ESC), and battery
    current limits bound available torque and thrust.
    The battery voltage bounds the motor speed and sets the stored battery energy.
    A design unable to hover receives zero horizontal force and maximum speed.
    Catalogue hull scores measure component compatibility separately from system performance.

    The model combines thrust, weight, ideal hover power, and simplified quadratic drag.
    Momentum theory estimates hover power from the weight
    supported by airflow through the four propeller discs.
    Battery energy divided by this ideal power estimates hover time.
    This duration assumes that available thrust supports the total weight. Hover time is
    achievable only when thrust-to-weight is at least one.
    Balancing horizontal thrust and quadratic drag estimates maximum speed.
    Fixed air density, the constant supply voltage, and empirical propeller
    coefficients limit the model's physical accuracy.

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
        Real scalar payload mass in grams. It must be finite and nonnegative.
    feasibility_data_folder : pathlib.Path, optional
        Alternate folder that contains the five compatible ``<component>_facets.csv``
        catalogue files. The default snapshots are owned by this Python example.
    battery_voltage : float, default=24.0
        Positive finite real scalar supply voltage in volts ``[V]``. It sets the no-load
        speed bound ``Kv * battery_voltage / 60`` and the battery energy
        ``capacity * battery_voltage``.
    hulls : mapping, optional
        Preloaded facet points and normals of all five components, keyed by component name,
        for example ``{name: component_hull_facets(name) for name in QUADROTOR_COMPONENTS}``.
        ``None`` (default) checks the five catalogue files in every call. Preloaded hulls skip
        these file checks, which matters for callers with one row per call, but a change of a
        catalogue file during the run is then not detected. ``feasibility_data_folder`` is not
        read when ``hulls`` is given.

    Returns
    -------
    QuadrotorResult
        Five performance measures, five component feasibility scores, and the rotational
        speed diagnostics of every design row. See :class:`QuadrotorResult` for column
        definitions.

    Raises
    ------
    ValueError
        If the design matrix contains nonpositive values, NaN (not a number), or infinity,
        or has the wrong width. Also if payload mass is invalid or ``battery_voltage`` is not
        a positive finite real scalar.
    FileNotFoundError
        If a required component catalogue file cannot be found.

    Notes
    -----
    The model limits current by motor, ESC, and one quarter of battery discharge
    current. Torque and propeller drag then give the torque-limited speed
    ``sqrt(tau / (CQ * rho * D**5))``. A direct-current motor cannot turn faster than its
    no-load speed ``Kv * V / 60`` revolutions per second. At that speed its back
    electromotive force (back-EMF) equals the supply voltage, so no current and no torque
    remain. The accepted speed is the smaller of the two limits, and thrust
    ``CT * rho * n**2 * D**4`` uses it. Without this bound, the model would overpredict
    thrust, maximum speed, and hover ability for designs with a low speed constant.

    The model uses fixed sea-level air density, the supplied battery voltage (default
    24 V), empirical propeller coefficient fits, momentum-theory hover power, and a
    quadratic frame drag-area approximation. The voltage is constant: the model has no
    battery discharge curve, winding resistance, or motor efficiency. A design unable to
    hover receives zero horizontal force and maximum speed.
    Its hover-time column still reports the conditional ideal-energy estimate.
    The formula divides battery energy by the power required to support its weight;
    it does not test whether the installed propulsion can supply that power and thrust.

    Payload mass is the mass of the carried load, expressed in grams. It excludes the
    listed aircraft component masses.
    NumPy applies this shared scalar to every design row through broadcasting, which
    expands compatible length-one or missing array axes during arithmetic.
    Vectorization evaluates the complete design batch through array operations.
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

    The function scales each component cost by its fleet quantity and the economies-of-scale
    exponent. Electronic speed controller (ESC), frame, and battery quantities equal the aircraft
    count. Motor and propeller quantities are four times that count.

    Parameters
    ----------
    designs : array_like of shape (n_samples, 13)
        Quadrotor component variables described by :func:`quadrotor_uav_model`.
    payload_mass : float
        Carried load mass per aircraft, expressed in grams.
    number_units : int
        Positive number of aircraft in the fleet.
    economies_of_scale_factor : float
        Finite real scalar exponent applied to component quantity. Complex values
        and nonscalar arrays are rejected. Negative values model
        lower effective unit costs at larger quantities; zero removes the
        economies-of-scale adjustment.
    feasibility_data_folder : pathlib.Path, optional
        Alternate component-catalogue directory. By default the adjacent catalogue
        snapshots are used.
    battery_voltage : float, default=24.0
        Positive finite real scalar supply voltage in volts, forwarded to
        :func:`quadrotor_uav_model`. It bounds the motor speed and sets the battery energy.
    hulls : mapping, optional
        Preloaded catalogue facets, forwarded to :func:`quadrotor_uav_model`. ``None``
        (default) checks the catalogue files in every call.

    Returns
    -------
    IndividualDesignResult
        Five fleet component costs, five system performance measures, and the
        corresponding component feasibility scores.

    Raises
    ------
    ValueError
        If ``number_units`` is not positive, the scale exponent is not a finite real scalar,
        or an input fails validation in :func:`quadrotor_uav_model`.

    Notes
    -----
    Each aircraft uses four motors and four propellers but one frame, ESC, and
    battery.

    Payload mass is the carried load mass per aircraft, expressed in grams.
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
            * definition.cost(samples[:, definition.columns])
            * (definition.demand * units) ** exponent
            for definition in QUADROTOR_COMPONENTS.values()
        ]
    )
    return IndividualDesignResult(
        np.column_stack((costs, system.performance)),
        system.physical_feasibility,
    )


def reference_design() -> FloatArray:
    """Return the reference design as one 13-column row.

    No inputs.

    The row uses the units and component column order documented by quadrotor_uav_model.
    Each component value lies inside its catalogue hull, so the row is a fixed, physically
    feasible starting point for comparisons between model versions.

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


def run(*, results_folder: str | Path | None = "RESULTS") -> QuadrotorResult:
    """Evaluate the reference unmanned aerial vehicle (UAV) with a 200-gram payload.

    The function prints and returns its performance and catalogue-hull scores. It uses the
    default catalogue files beside this module.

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

    Notes
    -----
    The payload is the carried load, separate from the aircraft component masses.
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
    """Return the facet points and normals of one component catalogue.

    The function checks the catalogue file, then returns its facets from :func:`_read_hull`. That
    function reads a file only when its identity, size, or modification time is new.

    Parameters
    ----------
    component : ComponentName
        Component catalogue to load.
    folder : pathlib.Path
        Directory that contains the component's ``<component>_facets.csv`` file.

    Returns
    -------
    points, normals : tuple of ndarray
        Read-only facet-point and inward-normal matrices, one facet per row and one
        component property per column.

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
    A facet is a flat hull boundary face, and its normal is a perpendicular vector.
    One model call needs five small files. Reading them for every call took most of the time
    of long studies, for example of ``uav_seed_search``. Each call therefore asks the file
    system for the file status only. The cache key holds the absolute path, the file
    identity (device and file index), the size, and the modification time in nanoseconds. An
    edited or replaced file changes that key, so the next call reads the new contents. This
    rule is cache validation by file metadata. An edit that keeps the identity, the size, and
    the modification time is not detected; ordinary editors and copies change at least one.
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

    The file is comma-separated text in UTF-8. The first row holds the headers
    ``point_<property>`` for each property, then ``normal_<property>`` for each property,
    in the order of ``properties``. Each later row holds one hull facet: a point on the
    facet and the inward unit normal of the facet.

    Parameters
    ----------
    path : pathlib.Path
        Absolute path of a ``<component>_facets.csv`` file.
    properties : tuple of str
        Component property names in model column order.
    file_key : tuple of int
        Device, file index, size, and modification time of the file. The function does not
        use these values; they are part of the cache key, so a changed file is read again.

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
    The files store each value as the shortest decimal text that reads back to the same
    double-precision number (the Python ``repr`` of a float). :class:`float` reads that text
    back exactly, so the facets keep their stored values bit for bit. The least recently
    used (LRU) cache keeps the 32 latest files, six folders of five catalogues. Read-only
    arrays prevent a caller from changing the cached facets.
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
    """Convert input to a finite, strictly positive component design matrix.

    The function requires the specified number of columns.
    Positivity is necessary for this model's cost and physical formulas.

    Parameters
    ----------
    value : ArrayLike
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
        If the value has the wrong shape or any entry is nonpositive,
        not-a-number (NaN), or infinite.

    Notes
    -----
    Coercible means NumPy can convert the input to an array. Float64 stores each
    floating-point value in 64 bits.
    """

    samples = as_samples(value, name=name)
    if samples.ndim != 2 or samples.shape[1] != width:
        raise ValueError(f"{name} must be a sample-major matrix with {width} columns")
    if np.any(~np.isfinite(samples)) or np.any(samples <= 0.0):
        raise ValueError(f"{name} must contain positive finite values")
    return samples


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
