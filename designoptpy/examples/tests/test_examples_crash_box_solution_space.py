# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the exact good share of a crash box and the crash box solution space lesson."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designoptpy.core.geometry import Box
from designoptpy.core.io import read_run_results
from examples.application_examples.crash_box_solution_space import run
from examples.application_examples.engineering_applications import (
    car_crash_2d,
    car_crash_good_geometry,
    good_area_fraction,
)

_PARAMETERS = (2000.0, 0.3, 0.3, 15.6)
_LIMIT = 32.0 * 9.81


def test_good_area_fraction_matches_hand_computed_shares() -> None:
    """Good shares match hand calculations; a flat box gives None; wrong dimensions raise."""
    # Cases of the reference vector G232-good-area-fraction.json. The good region is the triangle
    # (405600, 405600), (627840, 627840), (183360, 627840); the largest good box lies inside it.
    geometry = car_crash_good_geometry(_PARAMETERS, _LIMIT)
    largest = Box(geometry.box[0], geometry.box[1])
    assert good_area_fraction(geometry, largest) == pytest.approx(1.0, abs=1e-12)
    # The square meets the energy and force limits; the order line F1 = F2 halves it.
    square = Box(np.array([405600.0, 405600.0]), np.array([627840.0, 627840.0]))
    assert good_area_fraction(geometry, square) == pytest.approx(0.5, abs=1e-12)
    # This box lies below the energy line.
    below = Box(np.array([1e5, 1e5]), np.array([2e5, 2e5]))
    assert good_area_fraction(geometry, below) == 0.0
    # A zero-width side has no area, so the share is unavailable.
    flat = Box(np.array([4e5, 6e5]), np.array([5e5, 6e5]))
    assert good_area_fraction(geometry, flat) is None
    with pytest.raises(ValueError, match="two force coordinates"):
        good_area_fraction(geometry, Box(np.zeros(3), np.ones(3)))


def test_crash_box_lesson_reports_a_box_and_its_exact_good_share() -> None:
    """The lesson reports the area ratio and the exact good share of the box that it returns."""
    # The start is the center of the largest good box, so a small sample holds good designs.
    result = run(
        initial_design=(405600.0, 572280.0),
        iterations_per_phase=2,
        samples_per_iteration=20,
        validation_samples=200,
        rng=4,
        results_folder=None,
        show_figures=False,
    )
    box = result.solution_space.candidate_box
    assert np.all(box.lower >= 1e5) and np.all(box.upper <= 1e6)
    reference = result.geometry.box
    expected_ratio = np.prod(box.upper - box.lower) / np.prod(reference[1] - reference[0])
    assert result.area_ratio == pytest.approx(expected_ratio, rel=1e-12)
    assert result.initial_design_is_good
    assert result.good_area_fraction is not None
    # Each of the three straight borders crosses at most 2 * 201 grid cells and so moves the grid
    # share by at most 2/201; the tolerance 0.03 covers all three.
    fractions = (np.arange(201) + 0.5) / 201
    grid_f1, grid_f2 = np.meshgrid(
        box.lower[0] + fractions * (box.upper[0] - box.lower[0]),
        box.lower[1] + fractions * (box.upper[1] - box.lower[1]),
    )
    energy, acceleration, order = car_crash_2d(
        np.column_stack((grid_f1.ravel(), grid_f2.ravel())), _PARAMETERS
    ).T
    good = (energy <= 0.0) & (acceleration >= 0.0) & (acceleration <= _LIMIT) & (order <= 0.0)
    assert result.good_area_fraction == pytest.approx(float(np.mean(good)), abs=0.03)


def test_crash_box_lesson_saves_the_reference_and_metric_figures(tmp_path: Path) -> None:
    """A saved run holds its console record, the figures, and the results file."""
    result = run(
        initial_design=(405600.0, 572280.0),
        iterations_per_phase=2,
        samples_per_iteration=20,
        validation_samples=200,
        rng=4,
        results_folder=tmp_path,
        show_figures=False,
    )
    (run_folder,) = (tmp_path / "crash_box_solution_space").iterdir()
    console = (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "Box solution space" in console
    assert (run_folder / "solution_box.png").is_file()
    assert (run_folder / "metrics" / "TotalMeasure.png").is_file()
    document = read_run_results(run_folder / "Results.json")
    assert document["run_name"] == "crash_box_solution_space"
    results = document["results"]
    assert isinstance(results, dict)
    box = result.solution_space.candidate_box
    # The shortest round-trip text of the bounds reads back exactly.
    assert results["solution_box"] == {"lower": box.lower.tolist(), "upper": box.upper.tolist()}


@pytest.mark.parametrize(
    ("keyword", "value"),
    [
        ("initial_design", (5e4, 5e5)),
        ("samples_per_iteration", 0),
        ("growth_rate", -0.1),
        ("design_space_upper", (1e5, 1e6)),
        # 100 m/s^2 permits 2e5 N, below the 405600 N that absorbs the energy: no design is good.
        ("maximum_acceleration", 100.0),
    ],
)
def test_crash_box_lesson_rejects_invalid_inputs_without_a_run_folder(
    tmp_path: Path, keyword: str, value: object
) -> None:
    """An invalid keyword raises ``ValueError`` before the run folder exists."""
    with pytest.raises(ValueError):
        run(**{keyword: value}, results_folder=tmp_path, show_figures=False)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []
