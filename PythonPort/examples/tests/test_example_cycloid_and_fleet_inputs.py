"""Check steep bead paths and the physical fleet-cost input boundary.

Use the vertical free-fall limit and manual fleet quantity factors as references.
Controlled catalogue planes isolate these checks from shipped catalogue data.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Iterator
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import ArrayLike

from examples.application_examples.engineering_applications import (
    bead_slide_time,
    brachistochrone_endpoint_squared_error,
    solve_brachistochrone,
)
from examples.application_examples.quadrotor_uav import (
    drone_individual_design_model,
    quadrotor_uav_model,
    refresh_component_catalogues,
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


@pytest.mark.parametrize("horizontal_distance", [1e-5, 1e-6])
def test_steep_cycloid_height_and_slide_follow_vertical_limit(horizontal_distance: float) -> None:
    """Near-vertical cycloids interpolate finite heights and approach vertical free fall.

    Small-angle cycloids have drop proportional to horizontal position to power 2/3.
    Corrections scale with the squared endpoint aspect ratio. The height tolerance
    also allows cubic interpolation error. Travel time approaches sqrt(2*height/gravity).
    """
    solution = solve_brachistochrone(horizontal_distance, 1.0)
    positions = horizontal_distance * np.array([[0.0, 0.5, 1.0]])
    heights = solution.absolute_height(positions)
    assert np.all(np.isfinite(heights))
    assert np.all(np.diff(heights, axis=1) < 0.0)
    np.testing.assert_allclose(heights, [[1.0, 1.0 - 0.5 ** (2.0 / 3.0), 0.0]], atol=2e-9)
    numerical = bead_slide_time([solution.absolute_height], [horizontal_distance, 1.0, 1001])
    np.testing.assert_allclose(numerical, [np.sqrt(2.0 / 9.8)], rtol=2e-8)
    np.testing.assert_allclose(solution.travel_time, np.sqrt(2.0 / 9.8), rtol=2e-9)


def test_small_angle_endpoint_residual_matches_analytic_cycloid() -> None:
    """A radius of 1e12 metres and angle of 1e-6 radians retain the analytic endpoint.

    The literals evaluate the analytic cycloid equations at high precision.
    The squared-error tolerance allows an endpoint rounding error of 1e-13 metres.
    """
    residual = brachistochrone_endpoint_squared_error(
        [1e12, 1e-6], [1.6666666666665833e-7, 0.4999999999999583]
    )
    np.testing.assert_allclose(residual, [0.0, 0.0], atol=1e-26)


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
