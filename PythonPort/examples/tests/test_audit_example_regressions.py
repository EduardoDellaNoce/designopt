"""Check tutorial classifications and rejection of invalid engineering-study inputs.

Use formula-based limits, controlled catalogue hulls, and invalid counts to verify
public example
behavior.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import ArrayLike

from examples.application_examples.engineering_applications import solve_brachistochrone
from examples.application_examples.quadrotor_uav import (
    drone_individual_design_model,
    quadrotor_uav_model,
    reference_design,
)
from examples.simple_examples.benchmarking_solution_compensation_spaces import (
    run_compensation_sweep,
)
from examples.simple_examples.benchmarking_surrogate import run_surrogate_sweep
from examples.simple_examples.point_optimization import ProblemFamily, make_problem
from examples.tutorials.tutorial_04_multi_fidelity import run as multi_fidelity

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


def test_multi_fidelity_corrects_the_boundary_classification() -> None:
    """Radius 1.02 is falsely feasible at low fidelity and corrected to infeasible."""
    result = multi_fidelity()
    np.testing.assert_allclose(result.performance_deficit[:, 0], [-1.0, 0.0404, 2.6], atol=1e-10)
    assert result.metadata is not None


@pytest.mark.parametrize("family", ["typo", "rosenbrock_typo", "himmelblau_typo"])
def test_problem_family_rejects_unrecognized_names(family: str) -> None:
    """Typos cannot silently select a different optimization study."""
    with pytest.raises(ValueError, match="family"):
        make_problem(cast(ProblemFamily, family))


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


@pytest.mark.parametrize("budgets", [(), (0,), (8, 8), (1.5,)])
def test_surrogate_study_rejects_invalid_budgets(budgets: tuple[int | float, ...]) -> None:
    """Training budgets represent distinct nonzero integer sample counts."""
    with pytest.raises(ValueError, match="budgets"):
        run_surrogate_sweep(budgets=cast(tuple[int, ...], budgets))


def test_surrogate_study_rejects_an_empty_test_set() -> None:
    """Classification error requires at least one validation observation."""
    with pytest.raises(ValueError, match="n_test_samples"):
        run_surrogate_sweep(n_test_samples=0)


def test_compensation_study_rejects_negative_repetitions() -> None:
    """Independent Monte Carlo runs must have a positive repetition count."""
    with pytest.raises(ValueError, match="n_runs"):
        run_compensation_sweep(n_runs=-1)


def test_brachistochrone_rejects_nonfinite_endpoints() -> None:
    """The endpoint solve requires finite positive distances."""
    with pytest.raises(ValueError, match="endpoint"):
        solve_brachistochrone(np.inf, 1.0)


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
