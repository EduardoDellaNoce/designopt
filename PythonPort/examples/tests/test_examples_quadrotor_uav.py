"""Check the quadrotor model physics, component catalogues, costs, and fleet scaling.

Hover power follows momentum theory, so it grows with weight to the power 1.5. Stored charge
sets ideal hover time. Each component catalogue is a convex hull; a design inside the hull has
a nonpositive signed distance. Fleet costs scale with the component count raised to the
economies-of-scale exponent. Controlled catalogue files isolate these checks from shipped data.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from examples.application_examples.quadrotor_uav import (
    QuadrotorResult,
    battery_cost,
    component_physical_feasibility,
    drone_individual_design_model,
    esc_cost,
    frame_cost,
    motor_cost,
    propeller_cost,
    quadrotor_uav_model,
    reference_design,
    refresh_component_catalogues,
    run,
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


@pytest.fixture
def component_catalogues(tmp_path: Path) -> Iterator[Path]:
    """Provide component boxes containing all-two designs, then release cached geometry.

    Inward normals bound every coordinate between one and five.
    Temporary files in the catalogue format supply the public catalogue input.
    """
    try:
        for component, (_, properties) in _CATALOGUE_PROPERTIES.items():
            width = len(properties)
            _write_catalogue(
                tmp_path,
                component,
                np.vstack((np.ones((width, width)), np.full((width, width), 5.0))),
                np.vstack((np.eye(width), -np.eye(width))),
            )
        yield tmp_path
    finally:
        refresh_component_catalogues()


def _write_motor_hull(path: Path, lower: float, *, repeat: int = 1) -> None:
    """Write axis-aligned inward facet normals for a controlled motor catalogue.

    Each lower plane points in the positive axis direction. Upper planes point inward.
    Repeated facets preserve the same geometric classification.
    """
    points = np.vstack([np.full((3, 3), lower), np.full((3, 3), 5.0 if lower == 3.0 else 3.0)])
    normals = np.vstack([np.eye(3), -np.eye(3)])
    _write_catalogue(
        path.parent,
        "motor",
        np.tile(points, (repeat, 1)),
        np.tile(normals, (repeat, 1)),
        file=path,
    )


def test_reference_design_has_clearance_geometry_and_feasible_components() -> None:
    """A five-inch frame and propeller touch, with package width from a square diagonal."""
    result = run()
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

    Component mass is 529 g. Payloads 200 g and 929 g give 729 g and 1458 g. Thrust is
    unchanged; momentum-theory hover power is proportional to weight**1.5.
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
    """Doubling stored charge doubles ideal hover time at unchanged voltage and weight."""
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
    ids=lambda value: getattr(value, "__name__", None),
)
def test_catalogue_costs_follow_rating_trends_and_ignore_unused_properties(
    cost: Callable[[object], np.ndarray], designs: list[list[float]], direction: int
) -> None:
    """Catalogue fits use the first rating. The required mass and other columns do not set cost."""
    costs = cost(designs)
    assert np.all(costs > 0.0)
    assert direction * (costs[1] - costs[0]) > 0.0
    assert_allclose(costs[2], costs[0], rtol=1e-12, atol=1e-12)


def test_insufficient_thrust_retains_conditional_energy_duration(
    component_catalogues: Path,
) -> None:
    """An overloaded design keeps positive ideal duration but has no horizontal speed.

    Doubling battery charge doubles this conditional duration. It does not restore
    the missing thrust needed to support the specified payload.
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
    """Invalid fleet counts fail before loading component catalogue data."""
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
    exponent: object, tmp_path: Path
) -> None:
    """Reject complex, nonscalar, and nonfinite exponents before reading catalogues.

    A complex quantity exponent would create complex monetary costs. Even a complex
    value with zero imaginary part fails the raw-real physical input contract.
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
    exponent: object, component_catalogues: Path
) -> None:
    """Four aircraft with exponent 1/2 multiply motor costs by 16 and other costs by 8.

    Four aircraft use sixteen motors and propellers. Their quantity factor is
    four times sqrt(16). Other components use four times sqrt(4).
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


def test_component_catalogue_can_be_injected_and_refreshed(tmp_path: Path) -> None:
    """A portable square catalogue determines feasibility and reloads after edits."""

    from examples.application_examples.quadrotor_uav import (
        component_physical_feasibility,
        refresh_component_catalogues,
    )

    normals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    try:
        _write_catalogue(
            tmp_path,
            "frame",
            np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 1.0], [0.0, 3.0]]),
            normals,
        )
        assert component_physical_feasibility("frame", [[2.0, 2.0]], data_folder=tmp_path)[0] <= 0.0
        _write_catalogue(
            tmp_path,
            "frame",
            np.array([[1.0, 0.0], [1.5, 0.0], [0.0, 1.0], [0.0, 1.5]]),
            normals,
        )
        refresh_component_catalogues()
        assert component_physical_feasibility("frame", [[2.0, 2.0]], data_folder=tmp_path)[0] > 0.0
    finally:
        refresh_component_catalogues()


def test_system_and_fleet_use_all_injected_component_catalogues(tmp_path: Path) -> None:
    """Controlled box hulls give formula-based signed distances in both model entry points."""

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
        width = len(properties)
        points = two_dimensional_points if width == 2 else three_dimensional_points
        normals = two_dimensional_normals if width == 2 else three_dimensional_normals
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


def test_catalogue_replacement_changes_feasibility_at_the_same_path(tmp_path: Path) -> None:
    """A file replacement changes the classified design without manual cache clearing.

    Planes at one and three contain the design. Raising the lower plane to three rejects it.
    """
    catalogue = tmp_path / "motor_facets.csv"
    _write_motor_hull(catalogue, 1.0)
    before = component_physical_feasibility("motor", [[2.0, 2.0, 2.0]], data_folder=tmp_path)
    # A replacement with extra redundant facets changes file size deterministically.
    _write_motor_hull(catalogue, 3.0, repeat=2)
    after = component_physical_feasibility("motor", [[2.0, 2.0, 2.0]], data_folder=tmp_path)
    np.testing.assert_allclose(before, [-1.0], atol=1e-10)
    np.testing.assert_allclose(after, [1.0], atol=1e-10)


def test_alternate_catalogues_and_returned_results_remain_independent(tmp_path: Path) -> None:
    """Separate directories classify the same design independently.

    Changing a returned score cannot replace cached facet geometry.
    """
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    _write_motor_hull(first / "motor_facets.csv", 1.0)
    _write_motor_hull(second / "motor_facets.csv", 3.0)
    accepted = component_physical_feasibility("motor", [[2.0, 2.0, 2.0]], data_folder=first)
    rejected = component_physical_feasibility("motor", [[2.0, 2.0, 2.0]], data_folder=second)
    accepted[:] = 99.0
    replay = component_physical_feasibility("motor", [[2.0, 2.0, 2.0]], data_folder=first)
    np.testing.assert_allclose(rejected, [1.0], atol=1e-10)
    np.testing.assert_allclose(replay, [-1.0], atol=1e-10)


def test_quadrotor_result_snapshot_is_owned_equal_and_pickle_readonly() -> None:
    """Mutating source arrays cannot rewrite a saved example result."""
    source = np.array([[1.0, 2.0]])
    result = QuadrotorResult(source, np.array([[-1.0, -2.0]]))
    source[:] = 7.0
    assert_allclose(result.performance, [[1.0, 2.0]], atol=1e-12)
    restored = pickle.loads(pickle.dumps(result))
    assert restored == result
    with pytest.raises(ValueError):
        restored.performance[0, 0] = 9.0
