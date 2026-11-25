# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the quadrotor model physics, component catalogues, costs, fleet scaling, and seeds.

Hover power follows momentum theory, so it grows with weight to the power 1.5. Stored charge
and the battery voltage set ideal hover time. The no-load speed ``Kv*V/60`` caps the propeller
speed. Each component catalogue is a convex hull; a design inside the hull has a nonpositive
signed distance. Fleet costs scale with the component count raised to the economies-of-scale
exponent. Controlled catalogue files isolate these checks from shipped data. The seed search
qualifies a start independently of its repair.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core import DesignEvaluation, DesignEvaluator
from designoptpy.point.adapters import ScipyMinimizeOptions
from designoptpy.sso import MappingEvaluationMetadata
from examples.application_examples.quadrotor_uav import (
    QUADROTOR_COMPONENTS,
    QuadrotorResult,
    QuadrotorSpeedDiagnostics,
    battery_cost,
    component_hull_facets,
    component_physical_feasibility,
    drone_individual_design_model,
    esc_cost,
    frame_cost,
    motor_cost,
    propeller_cost,
    quadrotor_uav_model,
    reference_design,
    run,
)
from examples.application_examples.uav_seed_search import (
    SeedRepair,
    bridged_deficits,
    repair_seed,
    uav_problem,
    uav_seed_search,
    uav_variant_evaluator,
)

#: Catalogue file name and property names, in column order, of each component. These are the
#: names of the documented catalogue format in ``data/quadrotor_catalogues/README.md``.
_CATALOGUE_PROPERTIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "motor": ("motor_facets.csv", ("kv", "peak_current_a", "mass_g")),
    "frame": ("frame_facets.csv", ("size_in", "mass_g")),
    "esc": ("esc_facets.csv", ("current_rating_a", "mass_g")),
    "battery": ("battery_facets.csv", ("capacity_mah", "maximum_discharge_current_a", "mass_g")),
    "propeller": ("propeller_facets.csv", ("diameter_in", "pitch_in", "mass_g")),
}


def _write_catalogue(
    folder: Path, component: str, points: ArrayLike, normals: ArrayLike, *, file: Path | None = None
) -> None:
    """Write one component catalogue in the documented comma-separated format.

    Parameters
    ----------
    folder : Path
        Destination folder of the catalogue file.
    component : str
        Component name, one of the keys of ``_CATALOGUE_PROPERTIES``.
    points : ArrayLike
        Facet points, one facet per row and one component property per column.
    normals : ArrayLike
        Inward unit facet normals with the shape of ``points``.
    file : Path or None, default=None
        Destination file. None writes the standard component file in ``folder``.

    Returns
    -------
    None
        No value is returned. The file holds the header row and one row per facet.

    Notes
    -----
    Each value is written as the Python ``repr`` of its float, the shortest text that reads
    back to the same double-precision number, as in the shipped catalogues.
    """
    filename, properties = _CATALOGUE_PROPERTIES[component]
    header = [f"point_{name}" for name in properties] + [f"normal_{name}" for name in properties]
    rows = np.hstack((np.asarray(points, dtype=float), np.asarray(normals, dtype=float)))
    lines = [",".join(header)] + [",".join(repr(float(value)) for value in row) for row in rows]
    destination = folder / filename if file is None else file
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _component_cost_id(
    value: Callable[[ArrayLike], np.ndarray] | list[list[float]] | int,
) -> str | None:
    """Name callable cost parameters and leave other parameter names to pytest.

    Parameters
    ----------
    value : Callable[[ArrayLike], np.ndarray] | list[list[float]] | int
        Parameterized component cost callback, numeric design rows, or expected rating-trend
        direction.

    Returns
    -------
    str | None
        The callback's function name, or None for design arrays and direction integers.

    Notes
    -----
    This preserves the original parameterized node identifiers without an undocumented
    lambda callback.
    """
    return getattr(value, "__name__", None)


@pytest.fixture
def component_catalogues(tmp_path: Path) -> Path:
    """Provide component boxes that contain all-two designs.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    Path
        The temporary folder containing the five comma-separated catalogue files.

    Notes
    -----
    Inward unit normals bound each component coordinate between one and five. Temporary
    files in the catalogue format supply the public catalogue input.
    """
    for component, (_, properties) in _CATALOGUE_PROPERTIES.items():
        width = len(properties)
        _write_catalogue(
            tmp_path,
            component,
            np.vstack((np.ones((width, width)), np.full((width, width), 5.0))),
            np.vstack((np.eye(width), -np.eye(width))),
        )
    return tmp_path


def test_reference_design_has_clearance_geometry_and_feasible_components() -> None:
    """A five-inch frame and propeller touch, with package width from a square diagonal.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The package width is frame_size*sqrt(2)+propeller_diameter. Equal frame size and
    propeller diameter give zero collision clearance. The call passes ``results_folder=None``,
    so it writes no run folder.

    Regression: the UAV reference losing component feasibility or packaging geometry.
    """
    result = run(results_folder=None)
    assert result.performance.shape == (1, 5)
    assert result.physical_feasibility.shape == (1, 5)
    assert np.all(np.isfinite(result.performance))
    assert np.all(result.physical_feasibility <= 0.0)
    assert result.performance[0, 0] > 1.0
    assert result.performance[0, 1] > 0.0
    assert result.performance[0, 2] > 0.0
    assert_allclose(result.performance[0, 3:], [0.0, 5.0 * (np.sqrt(2.0) + 1.0)], atol=1e-12)


def test_payload_scaling_follows_weight_and_ideal_hover_power() -> None:
    """Doubling mass halves thrust-to-weight. Hover time follows inverse weight to power 1.5.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Component mass is 529 g. Payloads 200 g and 929 g give 729 g and 1458 g. Thrust is
    unchanged; momentum-theory hover power is proportional to weight**1.5.

    Regression: payload mass scaling thrust and hover duration with incorrect powers.
    """
    design = np.array(
        [[2600.0, 48.0, 28.0, 5.0, 120.0, 60.0, 27.0, 2600.0, 210.0, 250.0, 5.0, 3.0, 20.0]]
    )
    light = quadrotor_uav_model(design, 200.0)
    heavy = quadrotor_uav_model(design, 929.0)
    assert_allclose(
        heavy.performance[0, :2] / light.performance[0, :2],
        [0.5, 2.0**-1.5],
        rtol=1e-12,
        atol=1e-12,
    )
    assert heavy.performance[0, 2] < light.performance[0, 2]
    assert_allclose(heavy.performance[0, 3:], light.performance[0, 3:], atol=1e-12)
    assert_allclose(heavy.physical_feasibility, light.physical_feasibility, atol=1e-12)


def test_battery_capacity_scales_hover_time_without_changing_thrust() -> None:
    """Doubling stored charge doubles ideal hover time at unchanged voltage and weight.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Stored energy is charge times voltage. Fixed voltage, weight, and propellers keep hover
    power and thrust unchanged.

    Regression: battery charge changing thrust or failing to scale hover duration linearly.
    """
    design = reference_design()
    baseline = quadrotor_uav_model(design, 200.0)
    design[0, 7] *= 2.0
    doubled = quadrotor_uav_model(design, 200.0)
    assert_allclose(doubled.performance[0, 1] / baseline.performance[0, 1], 2.0, rtol=1e-12)
    assert_allclose(
        doubled.performance[0, [0, 2, 3, 4]], baseline.performance[0, [0, 2, 3, 4]], atol=1e-12
    )


@pytest.mark.parametrize(
    "cost,designs,direction",
    [
        (motor_cost, [[1000, 10, 10], [2000, 10, 10], [1000, 100, 100]], -1),
        (frame_cost, [[2, 10], [4, 10], [2, 100]], 1),
        (esc_cost, [[10, 10], [20, 10], [10, 100]], 1),
        (battery_cost, [[1000, 10, 10], [2000, 10, 10], [1000, 100, 100]], 1),
        (propeller_cost, [[2, 2, 10], [4, 2, 10], [2, 4, 100]], 1),
    ],
    ids=_component_cost_id,
)
def test_catalogue_costs_follow_rating_trends_and_ignore_unused_properties(
    cost: Callable[[ArrayLike], np.ndarray], designs: list[list[float]], direction: int
) -> None:
    """Catalogue fits use the first rating. The required mass and other columns do not set
    cost.

    Parameters
    ----------
    cost : Callable[[ArrayLike], np.ndarray]
        Component cost callback evaluated on the three controlled catalogue design rows.
    designs : list[list[float]]
        Three finite positive component-design rows: baseline, changed first rating, and
        changed unused properties.
    direction : int
        Expected cost-change sign when the first rating doubles: either -1 or +1.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The fitted catalogue formulas depend on the first rating only. Three rows separate that
    dependency from unused columns.

    Regression: catalogue costs using irrelevant columns or reversing the fitted rating trend.
    """
    costs = cost(designs)
    assert np.all(costs > 0.0)
    assert direction * (costs[1] - costs[0]) > 0.0
    assert_allclose(costs[2], costs[0], rtol=1e-12, atol=1e-12)


def test_frame_cost_uses_the_refit_constant() -> None:
    """A frame costs ``2.7722 * size**2 + 18.855``, the least-squares refit of the supplier rows.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Hand computation: a 5-inch frame costs ``2.7722 * 25 + 18.855 = 88.16`` and a 2-inch frame
    ``2.7722 * 4 + 18.855 = 29.9438``. The frame mass does not enter the formula.

    Regression: the constant 18.553, with two digits exchanged, returns, or the slope changes.
    """
    assert_allclose(
        frame_cost(np.array([[5.0, 120.0], [2.0, 50.0]])), [88.16, 29.9438], rtol=1e-14
    )


def test_insufficient_thrust_retains_conditional_energy_duration(
    component_catalogues: Path,
) -> None:
    """An overloaded design keeps positive ideal duration but has no horizontal speed.

    Parameters
    ----------
    component_catalogues : Path
        Injected temporary folder with five box-hull catalogues bounding component
        coordinates in [1,5].

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Doubling battery charge doubles this conditional duration. It does not restore the
    missing thrust needed to support the specified payload.

    Regression: overload erasing conditional duration or permitting horizontal flight.
    """
    design = np.full((1, 13), 2.0)
    overloaded = quadrotor_uav_model(design, 1e6, feasibility_data_folder=component_catalogues)
    design[0, 7] = 4.0
    doubled = quadrotor_uav_model(design, 1e6, feasibility_data_folder=component_catalogues)
    assert overloaded.performance[0, 0] < 1.0
    assert doubled.performance[0, 0] < 1.0
    assert overloaded.performance[0, 1] > 0.0
    np.testing.assert_allclose(
        doubled.performance[0, 1] / overloaded.performance[0, 1], 2.0, rtol=1e-12
    )
    np.testing.assert_allclose(overloaded.performance[:, 2], 0.0, atol=1e-12)
    np.testing.assert_allclose(doubled.performance[:, 2], 0.0, atol=1e-12)


@pytest.mark.parametrize("count", [1.5, np.nan, np.inf])
def test_fleet_size_requires_a_finite_integer(count: float) -> None:
    """Invalid fleet counts fail before loading component catalogue data.

    Parameters
    ----------
    count : float
        Invalid fleet count: fractional, NaN, or positive infinity.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Invalid counts are rejected before any catalogue loading.

    Regression: fractional or nonfinite fleet counts entering physical cost calculations.
    """
    with pytest.raises(ValueError, match="number_units"):
        drone_individual_design_model(
            reference_design(),
            payload_mass=200.0,
            number_units=cast(int, count),
            economies_of_scale_factor=0.8,
        )


@pytest.mark.parametrize(
    "exponent",
    [
        complex(-0.1, 0.0),
        np.complex128(0.1j),
        np.array(complex(-0.1, 0.0), dtype=object),
        [-0.1],
        np.array([[-0.1]]),
        np.nan,
        np.inf,
    ],
)
def test_fleet_cost_exponent_requires_a_finite_raw_real_scalar(
    exponent: complex | float | list[float] | np.ndarray, tmp_path: Path
) -> None:
    """Reject complex, nonscalar, and nonfinite exponents before reading catalogues.

    Parameters
    ----------
    exponent : complex | float | list[float] | np.ndarray
        Invalid exponent: complex scalar, complex object array, one- or two-dimensional
        array, NaN, or infinity.
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    A complex quantity exponent would create complex monetary costs. Even a complex value
    with zero imaginary part fails the raw-real physical input contract.

    Regression: complex, nonscalar, or nonfinite exponents creating invalid fleet costs.
    """
    with pytest.raises(ValueError, match="economies_of_scale_factor"):
        drone_individual_design_model(
            np.full((1, 13), 2.0),
            payload_mass=0.0,
            number_units=2,
            economies_of_scale_factor=cast(float, exponent),
            feasibility_data_folder=tmp_path / "unavailable",
        )


@pytest.mark.parametrize("exponent", [0.5, np.float64(0.5), np.array(0.5)])
def test_finite_real_scalar_exponent_preserves_manual_fleet_quantity_scaling(
    exponent: complex | float | list[float] | np.ndarray, component_catalogues: Path
) -> None:
    """Four aircraft with exponent 1/2 multiply motor costs by 16 and other costs by 8.

    Parameters
    ----------
    exponent : complex | float | list[float] | np.ndarray
        Valid exponent one-half represented as a Python float, NumPy scalar, or
        zero-dimensional real array.
    component_catalogues : Path
        Injected temporary folder with five box-hull catalogues bounding component
        coordinates in [1,5].

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Four aircraft use sixteen motors and propellers. Their quantity factor is four times
    sqrt(16). Other components use four times sqrt(4).

    All thirteen component ratings equal two and lie inside the injected [1,5] catalogue
    hulls.

    Regression: valid scalar exponent representations changing component quantity scaling.
    """
    design = np.full((1, 13), 2.0)
    single = drone_individual_design_model(
        design,
        payload_mass=0.0,
        number_units=1,
        economies_of_scale_factor=0.0,
        feasibility_data_folder=component_catalogues,
    )
    fleet = drone_individual_design_model(
        design,
        payload_mass=0.0,
        number_units=4,
        economies_of_scale_factor=cast(float, exponent),
        feasibility_data_folder=component_catalogues,
    )
    assert np.isrealobj(fleet.performance)
    assert np.all(np.isfinite(fleet.performance))
    np.testing.assert_allclose(
        fleet.performance[:, :5] / single.performance[:, :5],
        [[16.0, 8.0, 8.0, 8.0, 16.0]],
        rtol=1e-12,
    )
    np.testing.assert_allclose(fleet.performance[:, 5:], single.performance[:, 5:], rtol=1e-12)


def test_system_and_fleet_use_all_injected_component_catalogues(tmp_path: Path) -> None:
    """Controlled box hulls give formula-based signed distances in both model entry points.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The box [1,3] gives signed distance -1 at 2 and +1 at 4 for every component.

    Regression: system or fleet models ignoring injected component feasibility hulls.
    """
    two_dimensional_points = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 3.0]])
    two_dimensional_normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    three_dimensional_points = np.array(
        [
            [1.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 3.0],
        ]
    )
    three_dimensional_normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    for component, (_, properties) in _CATALOGUE_PROPERTIES.items():
        two_dimensional = len(properties) == 2
        points = two_dimensional_points if two_dimensional else three_dimensional_points
        normals = two_dimensional_normals if two_dimensional else three_dimensional_normals
        _write_catalogue(tmp_path, component, points, normals)

    designs = np.array([[2.0] * 13, [4.0] * 13])
    expected = [[-1.0] * 5, [1.0] * 5]
    system = quadrotor_uav_model(designs, 0.0, feasibility_data_folder=tmp_path)
    fleet = drone_individual_design_model(
        designs,
        payload_mass=0.0,
        number_units=2,
        economies_of_scale_factor=0.0,
        feasibility_data_folder=tmp_path,
    )
    np.testing.assert_allclose(system.physical_feasibility, expected, atol=1e-12)
    np.testing.assert_allclose(fleet.physical_feasibility, expected, atol=1e-12)


def test_replaced_catalogue_file_takes_effect_at_the_next_call(tmp_path: Path) -> None:
    """The catalogue cache reads a replaced file again, so scores follow the current file.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The first square hull ``[1, 3]^2`` puts the frame design ``(4, 4)`` one unit outside.
    The replacement hull ``[1, 5]^2`` puts it one unit inside.

    Regression: cached catalogue geometry remaining stale after a file replacement.
    """

    def save_square_hull(file: Path, upper: float) -> None:
        """Write a controlled square frame hull with lower bound one.

        Parameters
        ----------
        file : Path
            Temporary catalogue-file destination for the square frame hull.
        upper : float
            Finite square-hull upper coordinate, greater than the fixed lower coordinate
            one.

        Returns
        -------
        None
            No value is returned. The requested file receives points and inward unit
            normals.

        Notes
        -----
        For finite upper greater than one, the half-spaces define [1,upper] in both
        coordinates.
        """
        _write_catalogue(
            file.parent,
            "frame",
            [[1.0, 0.0], [upper, 0.0], [0.0, 1.0], [0.0, upper]],
            [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            file=file,
        )

    catalogue = tmp_path / "frame_facets.csv"
    save_square_hull(catalogue, 3.0)
    design = np.array([[4.0, 4.0]])
    before = component_physical_feasibility("frame", design, data_folder=tmp_path)
    replacement = tmp_path / "replacement.csv"
    save_square_hull(replacement, 5.0)
    replacement.replace(catalogue)
    after = component_physical_feasibility("frame", design, data_folder=tmp_path)
    np.testing.assert_allclose(before, [1.0], atol=1e-12)
    np.testing.assert_allclose(after, [-1.0], atol=1e-12)


@pytest.mark.parametrize(
    "text, message",
    [
        ("point_mass_g,point_size_in,normal_size_in,normal_mass_g\n1.0,0.0,1.0,0.0\n", "headers"),
        ("point_size_in,point_mass_g,normal_size_in,normal_mass_g\n1.0,0.0,1.0\n", "4 values"),
        ("point_size_in,point_mass_g,normal_size_in,normal_mass_g\n1.0,inf,1.0,0.0\n", "nonfinite"),
        ("point_size_in,point_mass_g,normal_size_in,normal_mass_g\n", "no facet rows"),
    ],
    ids=["swapped-headers", "short-row", "infinite-value", "no-rows"],
)
def test_malformed_catalogue_file_is_rejected(tmp_path: Path, text: str, message: str) -> None:
    """A frame catalogue with wrong headers, a short row, a nonfinite value, or no rows fails.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled file.
    text : str
        Complete content of the malformed ``frame_facets.csv`` file.
    message : str
        Part of the expected ``ValueError`` message.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The frame properties are ``size_in`` and ``mass_g``, so a valid file has the headers
    ``point_size_in,point_mass_g,normal_size_in,normal_mass_g``. Swapped headers would
    silently exchange the two property columns of every facet.

    Regression: a malformed catalogue giving scores from misread or missing facets.
    """
    (tmp_path / "frame_facets.csv").write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match=message):
        component_physical_feasibility("frame", [[4.0, 4.0]], data_folder=tmp_path)


def test_quadrotor_result_snapshot_is_owned_equal_and_pickle_readonly() -> None:
    """Mutating source arrays cannot rewrite a saved example result or its speed diagnostics.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Saved arrays own independent storage and remain read-only after serialization.

    Regression: mutable inputs or serialization rewriting retained quadrotor evidence.
    """
    source = np.array([[1.0, 2.0]])
    speeds = np.array([3.0])
    diagnostics = QuadrotorSpeedDiagnostics(speeds, np.array([4.0]), np.array([False]), speeds)
    result = QuadrotorResult(source, np.array([[-1.0, -2.0]]), diagnostics)
    source[:] = 7.0
    speeds[:] = 7.0
    assert_allclose(result.performance, [[1.0, 2.0]], atol=1e-12)
    assert_allclose(result.speed_diagnostics.accepted_rotational_speed, [3.0], atol=1e-12)
    restored = pickle.loads(pickle.dumps(result))
    assert restored == result
    with pytest.raises(ValueError):
        restored.performance[0, 0] = 9.0
    with pytest.raises(ValueError):
        restored.speed_diagnostics.accepted_rotational_speed[0] = 9.0


def test_low_speed_constant_activates_the_voltage_speed_bound() -> None:
    """A 1000 rpm/V motor reaches its no-load speed ``Kv*V/60`` before its torque limit.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The torque-limited speed of this design is about 1248 rev/s. The no-load bounds are 400
    rev/s at 24 V and 200 rev/s at 12 V, so the voltage sets the speed in both cases. At the
    no-load speed the motor back-EMF equals the supply voltage, so no torque remains. Thrust
    grows with the squared speed, so halving the voltage quarters thrust-to-weight.

    Regression: motor speed exceeding the voltage bound or thrust scaling linearly with voltage.
    """
    design = reference_design()
    design[0, 0] = 1000.0
    full = quadrotor_uav_model(design, 200.0)
    half = quadrotor_uav_model(design, 200.0, battery_voltage=12.0)
    for result, voltage in ((full, 24.0), (half, 12.0)):
        speeds = result.speed_diagnostics
        np.testing.assert_array_equal(speeds.voltage_bound_active, [True])
        assert_allclose(speeds.no_load_speed_bound, [1000.0 * voltage / 60.0], rtol=1e-12)
        assert_allclose(speeds.accepted_rotational_speed, speeds.no_load_speed_bound, rtol=1e-12)
    assert_allclose(
        half.speed_diagnostics.torque_limited_speed,
        full.speed_diagnostics.torque_limited_speed,
        rtol=1e-12,
    )
    assert_allclose(half.performance[0, 0] / full.performance[0, 0], 0.25, rtol=1e-12)


def test_battery_voltage_scales_hover_time_while_the_speed_bound_is_inactive() -> None:
    """Doubling the voltage doubles the battery energy and the ideal hover time.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The reference torque-limited speed, about 774 rev/s, stays below the no-load bound
    2600*24/60 = 1040 rev/s. The bound is inactive at 24 V and 48 V, so thrust, speed, and
    the geometry columns do not change.

    Regression: inactive voltage limits changing thrust or failing to scale stored battery energy.
    """
    baseline = quadrotor_uav_model(reference_design(), 200.0)
    doubled = quadrotor_uav_model(reference_design(), 200.0, battery_voltage=48.0)
    assert not np.any(baseline.speed_diagnostics.voltage_bound_active)
    assert_allclose(doubled.performance[0, 1] / baseline.performance[0, 1], 2.0, rtol=1e-12)
    assert_allclose(
        doubled.performance[0, [0, 2, 3, 4]], baseline.performance[0, [0, 2, 3, 4]], atol=1e-12
    )


class _HalfSquareEvaluator:
    """Return the deficits ``x - 0.5`` of two-variable designs with thrust-to-weight two."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return performance deficits ``[x0 - 0.5, -1, x1 - 0.5]`` and physical deficit -1.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            Performance columns [x0-0.5,-1,x1-0.5], physical deficit -1, and raw
            thrust-to-weight two.

        Notes
        -----
        The nonpositive-deficit convention accepts both coordinates at or below 0.5.
        """
        designs = np.asarray(samples, dtype=np.float64)
        count = len(designs)
        performance = np.column_stack(
            (designs[:, 0] - 0.5, np.full(count, -1.0), designs[:, 1] - 0.5)
        )
        output = MappingEvaluationMetadata(
            np.full((count, 1), 2.0), np.empty((count, 0)), None, np.ones(1), np.ones(0)
        )
        return DesignEvaluation(performance, np.full((count, 1), -1.0), output)


def test_thrust_bridge_raises_only_positive_speed_deficits() -> None:
    """The bridge adds ``1 - T/W`` to a positive speed deficit below hover thrust only.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Row 0 has T/W 0.5 and speed deficit 0.3, so the bridge gives 0.8. Row 1 has a satisfied
    speed deficit and keeps it. Row 2 hovers (T/W 1.2) and keeps its speed deficit. Infinite
    deficits become -1 and +1. Every sign is kept, so the set of qualified designs does not
    change.

    Regression: seed bridging changing signs or penalizing satisfied speed deficits.
    """
    count = 3
    evaluation = DesignEvaluation(
        np.array([[0.0, -np.inf, 0.3], [0.0, -np.inf, -0.2], [0.0, -np.inf, 0.3]]),
        np.array([[np.inf], [-1.0], [-2.0]]),
        MappingEvaluationMetadata(
            np.array([[0.5], [0.5], [1.2]]), np.empty((count, 0)), None, np.ones(1), np.ones(0)
        ),
    )
    assert_allclose(
        bridged_deficits(evaluation),
        [[0.0, -1.0, 0.8, 1.0], [0.0, -1.0, -0.2, -1.0], [0.0, -1.0, 0.3, -2.0]],
        atol=1e-15,
    )


def test_qualified_start_skips_the_repair() -> None:
    """A start whose deficits are all nonpositive becomes a seed without a repair call.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Every initial deficit is nonpositive, so no repair is necessary.

    Regression: seed search calling repair for an already qualified start.
    """

    def unusable_repair(
        evaluator: DesignEvaluator, start: np.ndarray, lower: np.ndarray, upper: np.ndarray
    ) -> SeedRepair:
        """Fail the test if the search calls the repair.

        Parameters
        ----------
        evaluator : DesignEvaluator
            Injected design evaluator providing the controlled finite-deficit or failure
            behavior.
        start : np.ndarray
            Finite design vector that the search would submit to a repair callback.
        lower : np.ndarray
            Finite lower design-bound vector matching start.
        upper : np.ndarray
            Finite upper design-bound vector matching start; unused because repair must not
            run.

        Returns
        -------
        SeedRepair
            No repair result is returned; AssertionError always interrupts an unexpected
            call.

        Notes
        -----
        All supplied repair inputs are unused because the start must qualify independently.
        """
        raise AssertionError("a qualified start must not be repaired")

    result = uav_seed_search(
        _HalfSquareEvaluator(),
        [0.0, 0.0],
        [1.0, 1.0],
        maximum_attempts=1,
        number_seeds=1,
        initial_samples=[[0.2, 0.1]],
        repair=unusable_repair,
    )
    assert result.complete
    assert result.repairs == (None,)
    assert_allclose(result.seeds, [[0.2, 0.1]])
    assert_allclose(result.best_candidate, [0.2, 0.1])


@pytest.mark.parametrize("variant", [2, 4], ids=["racer", "spot-sprayer"])
def test_stored_failing_start_is_repaired_and_checked_independently(variant: int) -> None:
    """The default repair qualifies the stored racer and spot-sprayer starts.

    Parameters
    ----------
    variant : int
        Stored zero-based UAV variant index: two for racer or four for spot-sprayer.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    With the voltage bound, the stored racer reaches thrust-to-weight of about 4.6, below
    its requirement of five. The stored spot-sprayer has thrust below weight, so its modeled
    speed is zero, a plateau without a speed gradient. The default phase I repair minimizes
    an upper bound on all constraint deficits. It runs from each start. It must return a seed
    that passes the independent check: every deficit is nonpositive and the design lies
    inside the bounds.

    Regression: default repair accepting failing starts without independent checks.
    """
    problem = uav_problem()
    result = uav_seed_search(
        uav_variant_evaluator(problem, variant),
        problem.design_lower,
        problem.design_upper,
        maximum_attempts=1,
        number_seeds=1,
        initial_samples=problem.initial_designs[variant : variant + 1],
    )
    initial_residual = result.initial_residuals[0]
    final_residual = result.residuals[0]
    assert initial_residual is not None
    assert np.max(initial_residual) > 0.0
    assert result.attempts == 1
    assert result.repairs[0] is not None
    assert result.complete
    assert result.seeds.shape == (1, 13)
    seed = result.seeds[0]
    assert final_residual is not None
    assert np.all(final_residual <= 0.0)
    assert np.all((problem.design_lower <= seed) & (seed <= problem.design_upper))


def test_phase_one_repair_evaluates_each_design_once() -> None:
    """Three repair iterations from the stored racer start evaluate no design twice.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    SLSQP differences each of the 13 design coordinates and the margin ``s``. The step in
    ``s`` leaves the design unchanged, so the repair must answer it from the deficits of the
    base design, and every model row must then be a new design. Three iterations end at the
    iteration limit, so no stationarity check adds rows.

    Regression: the step in the margin ``s`` evaluating the unchanged base design again.
    """
    problem = uav_problem()
    inner = uav_variant_evaluator(problem, 2)
    rows: list[bytes] = []

    class RecordingEvaluator:
        """Record every evaluated design row and forward it to the racer evaluator."""

        def evaluate(self, designs: ArrayLike) -> object:
            """Record the rows of one call, then evaluate them.

            Parameters
            ----------
            designs : array_like of shape (n_samples, 13)
                Physical design rows of the repair.

            Returns
            -------
            object
                The result of the racer evaluator for these rows.
            """
            values = np.asarray(designs, dtype=np.float64)
            rows.extend(row.tobytes() for row in values)
            return inner.evaluate(values)

    repair_seed(
        cast(DesignEvaluator, RecordingEvaluator()),
        problem.initial_designs[2],
        problem.design_lower,
        problem.design_upper,
        options=ScipyMinimizeOptions(method="SLSQP", scipy_options={"maxiter": 3}),
    )
    assert len(rows) > 3 * 13
    assert len(set(rows)) == len(rows)


@pytest.mark.parametrize("attempts,seeds", [(-1, 1), (1, 0), (1.5, 1), (True, 1)])
def test_invalid_seed_search_budget_raises(attempts: int | float, seeds: int) -> None:
    """A negative, fractional, or Boolean attempt count, or a zero seed target, raises.

    Parameters
    ----------
    attempts : int | float
        Invalid attempt budget: negative, fractional, or Boolean in the selected case.
    seeds : int
        Seed target, either one or the invalid zero target in the selected budget case.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Attempt and seed budgets count discrete work. Boolean and fractional values cannot
    represent an intentional integer budget.

    Regression: negative, fractional, Boolean, or zero-target seed budgets reaching the search.
    """
    with pytest.raises(ValueError, match="budget"):
        uav_seed_search(
            _HalfSquareEvaluator(),
            [0.0, 0.0],
            [1.0, 1.0],
            maximum_attempts=cast(int, attempts),
            number_seeds=cast(int, seeds),
            initial_samples=[[0.2, 0.1]],
        )


def test_preloaded_hulls_give_the_scores_of_the_catalogue_files() -> None:
    """Preloaded catalogue facets give the same scores and measures as the per-call file check.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    ``component_hull_facets`` returns the facets that the file check loads, and the model
    scores the blocks of the validated design matrix with them. Both paths therefore apply the
    same arithmetic to the same values, so the results must be equal exactly.

    Regression: preloaded hulls that change a feasibility score or a performance measure.
    """
    designs = uav_problem().initial_designs
    hulls = {name: component_hull_facets(name) for name in QUADROTOR_COMPONENTS}
    checked = quadrotor_uav_model(designs, 100.0)
    preloaded = quadrotor_uav_model(designs, 100.0, hulls=hulls)
    np.testing.assert_array_equal(preloaded.physical_feasibility, checked.physical_feasibility)
    np.testing.assert_array_equal(preloaded.performance, checked.performance)
    for name, definition in QUADROTOR_COMPONENTS.items():
        block = designs[:, definition.columns]
        np.testing.assert_array_equal(
            component_physical_feasibility(name, block, hull=hulls[name]),
            component_physical_feasibility(name, block),
        )
