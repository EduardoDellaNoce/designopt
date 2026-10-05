"""Check fastest-descent references and independent quadrotor catalogue ownership.

Controlled hull planes provide signed distances with analytic expected values.
Temporary catalogue edits exercise automatic reloads without modifying shipped assets.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from examples.application_examples.engineering_applications import solve_brachistochrone
from examples.application_examples.quadrotor_uav import component_physical_feasibility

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


def test_fastest_descent_stays_on_first_arch_for_multiple_arch_endpoint() -> None:
    """The physical reference beats the radius-one, three-pi cycloid to the same endpoint.

    A later arch also joins this endpoint. Its extra rotation takes additional time.
    """
    result = solve_brachistochrone(3.0 * np.pi, 2.0)
    assert 0.0 < result.terminal_angle < 2.0 * np.pi
    assert result.travel_time < 3.0 * np.pi / np.sqrt(9.8)
    np.testing.assert_allclose(
        [
            result.radius * (result.terminal_angle - np.sin(result.terminal_angle)),
            result.radius * (1.0 - np.cos(result.terminal_angle)),
        ],
        [3.0 * np.pi, 2.0],
        atol=1e-10,
    )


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
