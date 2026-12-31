# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the two-ellipse box and component requirement-space lessons."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core.io import read_run_results
from examples.solution_spaces.two_ellipses_box_requirement_space import run as run_box_lesson
from examples.solution_spaces.two_ellipses_component_requirement_space import (
    run as run_component_lesson,
)


@pytest.mark.parametrize("rule", ["Omega0", "Omega1", "Omega2", "Omega3"])
def test_two_ellipse_box_lesson_returns_a_box_inside_the_design_space(rule: str) -> None:
    """Every requirement-space rule returns a box inside the design space."""
    lesson = run_box_lesson(
        requirement_space=rule,
        iterations_per_phase=1,
        number_samples=30,
        results_folder=None,
        show_figures=False,
    )
    box = lesson.result.candidate_box
    assert np.all(box.lower <= box.upper)
    assert np.all(box.lower >= [-2.0, -2.0])
    # The design space is [-2, 14] x [-2, 12].
    assert np.all(box.upper <= [14.0, 12.0])
    assert lesson.requirement_space.value == rule


@pytest.mark.slow
def test_two_ellipse_box_lesson_records_the_selected_rule_and_box(tmp_path: Path) -> None:
    """The saved settings retain a nondefault rule and the results match the returned box."""
    # The standalone script draws the default Omega2. Only Omega1 omits the feasibility warning.
    lesson = run_box_lesson(
        requirement_space="Omega1",
        iterations_per_phase=1,
        number_samples=30,
        results_folder=tmp_path,
        show_figures=False,
    )
    box = lesson.result.candidate_box
    assert lesson.run_folder is not None
    assert (lesson.run_folder / "ellipses_and_box.png").is_file()
    console = (lesson.run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "Box requirement space" in console
    document = read_run_results(lesson.run_folder / "Results.json")
    settings = document["settings"]
    results = document["results"]
    assert isinstance(settings, dict) and isinstance(results, dict)
    assert settings["requirement_space"] == "Omega1"
    assert results["box"] == {"lower": box.lower.tolist(), "upper": box.upper.tolist()}


@pytest.mark.parametrize(
    ("groups", "region_count"),
    [(((0,), (1,)), 2), (((1, 0),), 1)],
)
def test_two_ellipse_component_lesson_returns_one_region_per_group(
    groups: tuple[tuple[int, ...], ...], region_count: int
) -> None:
    """One region per group, and each sampling box sits in the columns of its group."""
    lesson = run_component_lesson(
        component_indices=groups,
        iterations_per_phase=1,
        number_samples=30,
        results_folder=None,
        show_figures=False,
    )
    regions = lesson.result.candidate_regions
    assert len(regions) == region_count
    assert lesson.component_indices == groups
    if region_count == 2:
        expected_lower = [regions[0].sampling_box.lower[0], regions[1].sampling_box.lower[0]]
        expected_upper = [regions[0].sampling_box.upper[0], regions[1].sampling_box.upper[0]]
        assert_array_equal(lesson.sampling_box.lower, expected_lower)
        assert_array_equal(lesson.sampling_box.upper, expected_upper)
    else:
        # The group (1, 0) keeps the coordinate order (x_2, x_1), so the columns are swapped.
        assert_array_equal(lesson.sampling_box.lower[[1, 0]], regions[0].sampling_box.lower)
        assert_array_equal(lesson.sampling_box.upper[[1, 0]], regions[0].sampling_box.upper)


# Each invalid input with the start of its error message, which names the checked input.
_SHARED_INVALID_INPUTS: list[tuple[dict[str, object], str]] = [
    ({"requirement_space": "Omega4"}, "^requirement space must"),
    ({"performance_ellipse": (11.0, 5.0, -7.0, 2.0, 1.8)}, "^performance_ellipse must"),
    ({"initial_design": (20.0, 6.0)}, "^initial_design must"),
]
_COMPONENT_INVALID_INPUTS: list[tuple[dict[str, object], str]] = [
    ({"component_indices": ((0,),)}, "^component_indices must"),
    # The groups must hold each of the two variables exactly once.
    ({"component_indices": ((0, 0),)}, "^component_indices must"),
    # The component search starts from a point, so a zero growth rate would keep it flat.
    ({"growth_rate": 0.0}, "^growth_rate must"),
]


@pytest.mark.parametrize(
    ("lesson", "settings", "match"),
    [(run_box_lesson, settings, match) for settings, match in _SHARED_INVALID_INPUTS]
    + [
        (run_component_lesson, settings, match)
        for settings, match in _SHARED_INVALID_INPUTS + _COMPONENT_INVALID_INPUTS
    ],
    ids=[
        "box-rule",
        "box-semi-axis",
        "box-initial",
        "component-rule",
        "component-semi-axis",
        "component-initial",
        "component-missing-variable",
        "component-repeated-variable",
        "component-zero-growth",
    ],
)
def test_two_ellipse_lessons_reject_invalid_inputs_before_creating_a_run_folder(
    tmp_path: Path,
    lesson: Callable[..., object],
    settings: dict[str, object],
    match: str,
) -> None:
    """An invalid lesson input raises the error of that input before the run folder opens."""
    with pytest.raises(ValueError, match=match):
        lesson(**settings, results_folder=tmp_path, show_figures=False)
    assert not any(tmp_path.iterdir())
