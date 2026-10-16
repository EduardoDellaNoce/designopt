"""Check workbook-configured car-crash projections, box optimization, and exports.

The X-Ray session example reads a car-crash problem from a workbook, evaluates every requested
projection without a display, and can optimize the solution box and export its evidence.
Crash formulas give the expected deficits. Archived numeric evidence must equal the session
results. Optimization and export are slow, so they run in the dedicated slow-test group.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

import examples.application_examples.xray_session as example


def test_headless_run_parses_workbook_and_evaluates_all_projections() -> None:
    """The default call needs no display and evaluates every desired pair.

    The deficits are kinetic energy minus absorbed work, the acceleration excess over 320
    divided by 320, and the force order F1 - F2.
    """
    result = example.run(rng=np.random.default_rng(1))
    assert result.saved_directory is None
    assert result.domain.get_design_variable_names() == ("F_1", "F_2", "m", "d1c", "d2c")
    assert result.domain.get_quantities_of_interest_names() == ("E_rem", "a_max", "order")
    expected_pairs = set(combinations(range(len(result.domain.variables)), 2))
    assert {projection.dimensions for projection in result.session.projections} == expected_pairs
    np.testing.assert_allclose(result.domain.get_design_parameters(), [15.4], atol=1e-12)
    anchor = result.domain.effective_evaluator().evaluate(
        np.array([[350e3, 350e3, 2000, 0.3, 0.3], [300e3, 400e3, 1500, 0.2, 0.4]])
    )
    np.testing.assert_allclose(
        anchor.performance_deficit,
        [[27160, -0.453125, 0], [-42130, -1 / 6, -100000]],
        rtol=1e-12,
        atol=1e-8,
    )
    for projection, evaluation in zip(
        result.session.projections, result.session.evaluation_data, strict=True
    ):
        assert projection.samples.shape == (
            result.domain.number_samples_per_plot,
            len(result.domain.variables),
        )
        assert len(projection.samples) > 0
        force_1, force_2, mass, stroke_1, stroke_2 = projection.samples[:3].T
        energy = 0.5 * mass * 15.4**2 - force_1 * stroke_1 - force_2 * stroke_2
        acceleration = force_2 / mass
        expected = np.column_stack(
            (energy, np.maximum(-acceleration, acceleration - 320) / 320, force_1 - force_2)
        )
        np.testing.assert_allclose(
            evaluation.performance_deficit[:3], expected, rtol=1e-12, atol=1e-8
        )


@pytest.mark.slow
def test_optimize_updates_the_retained_solution_box() -> None:
    """Requesting optimization retains a box Solution Space Optimization (SSO) trace.

    The returned nondegenerate region must contain a useful feasible design at its center and
    accept more independent validation designs than the initial box.
    """
    initial_domain, _ = example.parse_xray_workbook(example.WORKBOOK)
    initial_box = initial_domain.get_design_box()
    result = example.run(optimize=True, rng=np.random.default_rng(2))
    assert result.session.optimization is not None
    assert len(result.session.optimization.iterations) > 0
    box = result.domain.solution_box
    assert not np.allclose(box.as_array(), initial_box)
    assert np.all(box.lengths > 0)
    assert np.all(result.domain.design_space.classify(box.as_array())[0])
    force_1, force_2, mass, stroke_1, stroke_2 = (box.lower + box.upper) / 2
    assert 0.5 * mass * 15.4**2 - force_1 * stroke_1 - force_2 * stroke_2 <= 0
    assert force_2 / mass <= 320
    assert force_1 - force_2 <= 0
    unit_samples = np.random.default_rng(19).uniform(size=(512, 5))

    def acceptable_fraction(bounds: np.ndarray) -> float:
        """Measure crash feasibility on the same independent validation designs."""
        samples = bounds[0] + unit_samples * (bounds[1] - bounds[0])
        force_1, force_2, mass, stroke_1, stroke_2 = samples.T
        accepted = (
            (0.5 * mass * 15.4**2 <= force_1 * stroke_1 + force_2 * stroke_2)
            & (force_2 <= 320 * mass)
            & (force_1 <= force_2)
        )
        return float(np.mean(accepted))

    assert acceptable_fraction(box.as_array()) > acceptable_fraction(initial_box)
    assert result.session.optimization.final_measure is not None
    np.testing.assert_allclose(
        result.session.optimization.final_measure, np.prod(box.lengths), rtol=1e-12
    )
    for projection in result.session.projections:
        np.testing.assert_allclose(projection.solution_box.lower, result.domain.solution_box.lower)
        np.testing.assert_allclose(projection.solution_box.upper, result.domain.solution_box.upper)


@pytest.mark.slow
def test_save_directory_writes_the_full_restored_export_bundle(tmp_path: Path) -> None:
    """save_directory produces per-axis images, a results table, and an archive."""
    result = example.run(save_directory=tmp_path, rng=np.random.default_rng(3))
    assert result.saved_directory is not None
    folder = result.saved_directory
    assert (folder / "projections.png").is_file()
    assert (folder / "data.npz").is_file()
    assert (folder / "results.csv").is_file()
    axis_images = list(folder.glob("plot_axis_x-*_y-*.png"))
    assert len(axis_images) == len(
        {projection.dimensions for projection in result.session.projections}
    )

    with np.load(folder / "data.npz") as archive:
        assert "projection_0_requirement_violated" in archive.files
        assert "projection_0_performance_deficit" in archive.files
        for index, (projection, evaluation) in enumerate(
            zip(result.session.projections, result.session.evaluation_data, strict=True)
        ):
            np.testing.assert_allclose(
                archive[f"projection_{index}_samples"], projection.samples, rtol=1e-12
            )
            np.testing.assert_allclose(
                archive[f"projection_{index}_performance_deficit"],
                evaluation.performance_deficit,
                rtol=1e-12,
            )
            np.testing.assert_array_equal(
                archive[f"projection_{index}_requirement_violated"],
                projection.requirement_violated,
            )
            np.testing.assert_array_equal(
                archive[f"projection_{index}_is_good"], projection.is_good
            )

    with (folder / "results.csv").open(encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    header = rows[0]
    expected_samples = np.vstack([projection.samples for projection in result.session.projections])
    assert expected_samples.shape[0] > 0
    assert len(rows) - 1 == expected_samples.shape[0]
    assert {
        "F_1",
        "F_2",
        "m",
        "d1c",
        "d2c",
        "deficit_E_rem",
        "deficit_a_max",
        "deficit_order",
        "classification",
    } <= set(header)
    classification = header.index("classification")
    design_columns = [header.index(name) for name in result.domain.get_design_variable_names()]
    exported_samples = np.array(
        [[float(row[column]) for column in design_columns] for row in rows[1:]]
    )
    np.testing.assert_allclose(exported_samples, expected_samples, rtol=1e-12, atol=1e-12)
    expected_deficits = np.vstack(
        [item.performance_deficit for item in result.session.evaluation_data]
    )
    deficit_columns = [
        header.index(f"deficit_{name}") for name in result.domain.get_quantities_of_interest_names()
    ]
    exported_deficits = np.array(
        [[float(row[column]) for column in deficit_columns] for row in rows[1:]]
    )
    np.testing.assert_allclose(exported_deficits, expected_deficits, rtol=1e-12, atol=1e-12)
    expected_labels = [
        "Good" if good else "Bad"
        for projection in result.session.projections
        for good in projection.is_good
    ]
    assert [row[classification] for row in rows[1:]] == expected_labels
