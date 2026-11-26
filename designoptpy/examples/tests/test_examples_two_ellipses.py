# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the two-ellipse box and component requirement-space lessons.

Both lessons search requirement spaces between a performance ellipse and a physical feasibility
ellipse of two design variables. The box lesson selects one of the four requirement-space rules;
the component lesson also groups the variables into components. The tests use one iteration per
phase and 30 samples per iteration, the small settings of the reference integration test.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from designoptpy.core.io import read_run_results
from examples.simple_examples.two_ellipses_box_requirement_space import run as run_box_lesson
from examples.simple_examples.two_ellipses_component_requirement_space import (
    run as run_component_lesson,
)


# Each recorded run saves eleven PNG figures, which takes several seconds, so the test runs in
# the slow lane.
@pytest.mark.slow
@pytest.mark.parametrize("rule", ["Omega0", "Omega1", "Omega2", "Omega3"])
def test_two_ellipse_box_lesson_returns_a_box_inside_the_design_space_and_records_the_run(
    tmp_path: Path, rule: str
) -> None:
    """Every requirement-space rule returns a box inside the design space and records the run.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary parent of the run folder.
    rule : str
        Requirement-space rule of the search.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The search grows and trims a box inside the design space ``[-2, 14] x [-2, 12]``, so the
    returned box lies inside it with ordered bounds for every rule. A saved run holds the
    ellipse figure, the console record with the box line, and ``Results.json`` with the rule
    name and the returned box.

    Regression: a failing rule, a lost box, a lost run record, or a missing ``Results.json``
    or one whose box or rule differs from the returned record.
    """
    lesson = run_box_lesson(
        requirement_space=rule,
        iterations_per_phase=1,
        number_samples=30,
        results_folder=tmp_path,
        show_figures=False,
    )
    box = lesson.result.candidate_box
    assert np.all(box.lower <= box.upper)
    assert np.all(box.lower >= [-2.0, -2.0])
    assert np.all(box.upper <= [14.0, 12.0])
    assert lesson.requirement_space.value == rule
    assert lesson.run_folder is not None
    assert (lesson.run_folder / "ellipses_and_box.png").is_file()
    console = (lesson.run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "Box requirement space" in console
    document = read_run_results(lesson.run_folder / "Results.json")
    settings = document["settings"]
    results = document["results"]
    assert isinstance(settings, dict) and isinstance(results, dict)
    assert settings["requirement_space"] == rule
    assert results["box"] == {"lower": box.lower.tolist(), "upper": box.upper.tolist()}


@pytest.mark.parametrize(
    ("groups", "region_count"),
    [(((0,), (1,)), 2), (((1, 0),), 1)],
)
def test_two_ellipse_component_lesson_returns_one_region_per_group(
    groups: tuple[tuple[int, ...], ...], region_count: int
) -> None:
    """The component lesson returns one region per group and places each sampling box correctly.

    Parameters
    ----------
    groups : tuple of tuple of int
        Zero-based variable groups of the components.
    region_count : int
        Expected number of component regions.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Two one-variable groups give two regions, and their sampling boxes side by side form the
    box of the sampling boxes. The group ``(1, 0)`` keeps the coordinate order ``(x_2, x_1)``,
    so the region's sampling box equals the box of the sampling boxes with its columns
    swapped.

    Regression: a dropped component, a split two-variable component, or sampling-box columns
    in the wrong order.
    """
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
        assert_array_equal(lesson.sampling_box.lower[[1, 0]], regions[0].sampling_box.lower)
        assert_array_equal(lesson.sampling_box.upper[[1, 0]], regions[0].sampling_box.upper)


_SHARED_INVALID_INPUTS: list[dict[str, object]] = [
    {"requirement_space": "Omega4"},
    {"performance_ellipse": (11.0, 5.0, -7.0, 2.0, 1.8)},
    {"initial_design": (20.0, 6.0)},
]
_COMPONENT_INVALID_INPUTS: list[dict[str, object]] = [
    {"component_indices": ((0,),)},
    {"component_indices": ((0, 0),)},
    {"growth_rate": 0.0},
]


@pytest.mark.parametrize(
    ("lesson", "settings"),
    [(run_box_lesson, settings) for settings in _SHARED_INVALID_INPUTS]
    + [
        (run_component_lesson, settings)
        for settings in _SHARED_INVALID_INPUTS + _COMPONENT_INVALID_INPUTS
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
) -> None:
    """An invalid lesson input raises ``ValueError`` before the run folder opens.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary parent of the run folder; it must stay empty.
    lesson : callable
        ``run`` of the box lesson or of the component lesson.
    settings : dict
        One invalid input. The component groups and the zero growth rate apply to the
        component lesson only.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    ``Omega4`` is not a rule. A semi-axis must be positive. The initial design must lie
    inside the design space. The groups must hold each of the two variables exactly once. The
    component search starts from a point, so a zero growth rate with iterations would keep
    it flat.

    Regression: work before validation.
    """
    with pytest.raises(ValueError):
        lesson(**settings, results_folder=tmp_path, show_figures=False)
    assert not any(tmp_path.iterdir())
