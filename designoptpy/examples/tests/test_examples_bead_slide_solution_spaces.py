# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the bead-slide solution-space study: its time order, its random states, and its records.

The study minimizes the travel time of a bead over the heights of a curve, compares it with the
straight line and the cycloid, and searches box, planar-trimming, and corner-removal solution
spaces of the heights. The tests use the small settings of the reference integration test: four
heights, 100 time-grid points, one iteration per phase, and ten samples per iteration.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Final

import pytest

from designoptpy.core.io import read_run_results
from examples.application_examples.bead_slide_solution_spaces import BeadSlideSettings, run

# Four heights form two components of the group size three: heights 1 to 3 and height 4.
_SMALL: Final[BeadSlideSettings] = {
    "number_heights": 4,
    "interpolation_points": 100,
    "iterations_per_phase": 1,
    "number_samples": 10,
    "minimum_padding": 10,
    "maximum_padding": 100,
}


def test_bead_study_orders_the_travel_times_and_pairs_the_random_states() -> None:
    """The study orders the cycloid, minimum-time, and straight-line times and pairs its searches.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    No curve is faster than the cycloid, and the solver starts from the straight line, so the
    numerical minimum time lies between the two. The quadratic time grid is exact for the
    straight line, whose time is ``sqrt(2*(H**2 + V**2)/(g*V))`` with ``H = 4``, ``V = 2``, and
    ``g = 9.8``. The default travel-time limit is that time. Groups of three neighboring
    heights split four heights into ``[0, 1, 2]`` and ``[3]``. Every search receives a copy of
    one generator, so the three searches record the same initial random state.

    Regression: a minimum-time stage slower than its start or faster than the cycloid, or
    methods that lose their common random numbers.
    """
    study = run(**_SMALL, results_folder=None, show_figures=False)
    assert study.cycloid_time < study.minimum_time < study.straight_line_time
    straight = math.sqrt(2.0 * (4.0**2 + 2.0**2) / (9.8 * 2.0))
    assert study.straight_line_time == pytest.approx(straight, rel=1e-12, abs=0.0)
    assert study.travel_time_limit == study.straight_line_time
    assert [group.tolist() for group in study.component_indices] == [[0, 1, 2], [3]]
    assert study.box_result.initial_rng_state == study.planar_result.initial_rng_state
    assert study.box_result.initial_rng_state == study.corner_result.initial_rng_state
    assert study.cycloid.evidence is not None
    assert study.cycloid.evidence.failed_checks == ()


# Saving the figures in PNG and PDF takes several seconds, so the test runs in the slow lane.
@pytest.mark.slow
def test_bead_study_saves_its_summary_figures_and_console_record(tmp_path: Path) -> None:
    """A recorded study saves its console record, figures, comparison views, and results file.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary parent of the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The run folder is ``<results_folder>/bead_slide_solution_spaces/<timestamp>``. The four
    heights form two components, so the study saves two component figures beside the two
    curve figures. Every search ran one iteration per phase, so the comparison views exist.
    ``case_figures=False`` saves no metric view of a single search. ``Results.json`` holds the
    zero-based component indices and the minimum time of the returned record.

    Regression: lost run record or figures, case figures without the request, or a missing
    ``Results.json`` or one that differs from the returned record.
    """
    study = run(**_SMALL, case_figures=False, results_folder=tmp_path, show_figures=False)
    assert study.run_folder is not None
    assert study.run_folder.parent == tmp_path / "bead_slide_solution_spaces"
    console = (study.run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert "Numerical minimum-time curve" in console
    for name in (
        "minimum_time_curve",
        "box_solution_space_curve",
        "component_solution_space_1",
        "component_solution_space_2",
    ):
        assert (study.run_folder / f"{name}.png").is_file()
        assert (study.run_folder / f"{name}.pdf").is_file()
    assert any((study.run_folder / "ResultsComparison").glob("*.png"))
    assert not (study.run_folder / "ResultsBox").exists()
    assert study.settings["case_figures"] is False
    document = read_run_results(study.run_folder / "Results.json")
    assert document["run_name"] == "bead_slide_solution_spaces"
    results = document["results"]
    assert isinstance(results, dict)
    assert results["component_indices"] == [[0, 1, 2], [3]]
    assert results["minimum_time"] == study.minimum_time


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"component_group_size": 4}, ValueError),
        ({"interpolation_points": 1}, ValueError),
        ({"number_heights": 0}, ValueError),
        ({"minimum_padding": 20, "maximum_padding": 10}, ValueError),
        ({"travel_time_limit": 0.0}, ValueError),
        ({"growth_rate": 0.0}, ValueError),
        ({"number_samples": True}, TypeError),
    ],
)
def test_bead_study_rejects_invalid_settings_before_creating_a_run_folder(
    tmp_path: Path, settings: BeadSlideSettings, error: type[Exception]
) -> None:
    """An invalid study setting raises before the run folder opens.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Temporary parent of the run folder; it must stay empty.
    settings : BeadSlideSettings
        One invalid setting, or two that contradict each other.
    error : type of Exception
        Expected error: ``TypeError`` for a wrong kind, ``ValueError`` for a value outside
        its domain.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The plots show at most three variables, so a component holds at most three heights. The
    time grid needs two points, the curve needs one height, the padding limits must be
    ordered, and a travel-time limit must be positive. The searches start from one design,
    so a zero growth rate with iterations would keep it flat. A Boolean is not a count.

    Regression: work or folders before validation.
    """
    with pytest.raises(error):
        run(**{**_SMALL, **settings}, results_folder=tmp_path, show_figures=False)
    assert not any(tmp_path.iterdir())
