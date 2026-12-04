# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the point lesson of tutorial 06: the two analytical answers, seeds, and inputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from designoptpy.core.io import RUN_RESULTS_FILE, read_run_results
from examples.tutorials.tutorial_06_point_optimization import check_distance
from examples.tutorials.tutorial_06_point_optimization import run as point_lesson

PNG_SIGNATURE = b"\x89PNG"


def test_point_lesson_reaches_the_inner_radius_and_the_balanced_midpoint(tmp_path: Path) -> None:
    """The default solver reaches both analytical answers, and the figure and results are saved."""
    result = point_lesson(results_folder=tmp_path, show_figures=False)
    assert result.distance_check.distance == pytest.approx(2.0, abs=1e-6)
    # Inside the shell the score is -min(d - 2, 5 - d) / 3, smallest at d = 3.5.
    assert result.score_check.distance == pytest.approx(3.5, abs=1e-6)
    assert result.score.objective == pytest.approx(-0.5, abs=1e-6)
    for check, run_result, reference in (
        (result.distance_check, result.distance, 2.0),
        (result.score_check, result.score, 3.5),
    ):
        assert check.is_within_bounds
        assert check.reference_distance == reference
        assert check.distance == pytest.approx(float(np.linalg.norm(run_result.design)), rel=1e-15)
        assert check.distance_gap == pytest.approx(abs(check.distance - reference), abs=1e-12)
    (figure_path,) = tmp_path.rglob("candidates.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    (results_path,) = tmp_path.rglob(RUN_RESULTS_FILE)
    document = read_run_results(results_path)
    assert document["run_name"] == "tutorial_06_point_optimization"
    results = document["results"]
    assert isinstance(results, dict)
    saved_check = results["distance_check"]
    assert isinstance(saved_check, dict)
    assert saved_check["distance"] == result.distance_check.distance


def test_point_lesson_repeats_a_random_solver_with_its_seed() -> None:
    """The lesson seed reaches a random solver: the same seed repeats, another seed differs."""
    first = point_lesson(solver="sampling", rng=4, results_folder=None, show_figures=False)
    second = point_lesson(solver="sampling", rng=4, results_folder=None, show_figures=False)
    other = point_lesson(solver="sampling", rng=5, results_folder=None, show_figures=False)
    np.testing.assert_array_equal(first.distance.design, second.distance.design)
    np.testing.assert_array_equal(first.score.design, second.score.design)
    assert not (
        np.array_equal(first.distance.design, other.distance.design)
        and np.array_equal(first.score.design, other.score.design)
    )


def test_distance_check_measures_large_coordinates_without_overflow() -> None:
    """A large finite design gets its finite distance, and an unrepresentable one raises."""
    # The distance 1e200 is a float64 value, although its square is not.
    check = check_distance([1e200, 0.0, 0.0], 2.0)
    assert check.distance == 1e200
    assert check.distance_gap == 1e200
    assert not check.requirements_satisfied
    # The distance is about 2.4e308, above the largest float64 value.
    with pytest.raises(ValueError, match="exceeds the float64 range"):
        check_distance([1.7e308, 1.7e308, 0.0], 2.0)


def test_distance_check_keeps_the_sum_of_squares_flag_at_the_outer_limit() -> None:
    """A design at the outer radius keeps the sum-of-squares distance 5.0 and its flag."""
    # math.hypot gives 5.000000000000001 here, one bit above the outer limit.
    design = np.array([-4.838667046891125, -1.002488839492492, -0.7630971995905388])
    check = check_distance(design, 2.0)
    assert check.distance == float(np.linalg.norm(design)) == 5.0
    assert check.requirements_satisfied


@pytest.mark.parametrize(
    ("keywords", "message"),
    [
        ({"solver": "no-such-solver"}, "solver must be a scalar solver name"),
        ({"performance_weight": 0.0}, "performance_weight must be positive and finite"),
    ],
    ids=["unknown-solver", "zero-weight"],
)
def test_point_lesson_checks_its_inputs_before_the_run_folder(
    tmp_path: Path, keywords: dict[str, object], message: str
) -> None:
    """An unknown solver or a zero weight raises before the run folder exists."""
    with pytest.raises(ValueError, match=message):
        point_lesson(results_folder=tmp_path, show_figures=False, **keywords)
    assert not list(tmp_path.iterdir())
