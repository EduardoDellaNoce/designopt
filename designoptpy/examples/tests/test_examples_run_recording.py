# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the run records and figure options of the lessons, and explicit lesson settings."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from designoptpy.sso import BoxSsoOptions
from examples.tutorials.tutorial_01_system_mapping import run as mapping_lesson
from examples.tutorials.tutorial_02_box_solution_space import run as box_lesson
from examples.tutorials.tutorial_03_surrogate_model import run as surrogate_lesson

# Two iterations of 12 samples keep both searches of the box lesson short.
SMALL_BOX_OPTIONS = BoxSsoOptions(
    number_samples=12,
    maximum_iterations=2,
    maximum_exploration_iterations=1,
    maximum_consolidation_iterations=1,
)
# The first bytes of every Portable Network Graphics (PNG) file.
PNG_SIGNATURE = b"\x89PNG"


def test_plain_lesson_call_records_its_run_below_the_current_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain call records its run and printed results in ``RESULTS`` below the current folder."""
    expected = mapping_lesson(results_folder=None)
    monkeypatch.chdir(tmp_path)
    # The default destination is under test, so the call passes no results_folder. The current
    # folder is tmp_path, so nothing reaches the repository tree.
    actual = mapping_lesson()
    np.testing.assert_array_equal(actual.distances, expected.distances)
    (run_folder,) = (tmp_path / "RESULTS" / "tutorial_01_system_mapping").iterdir()
    log = (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert log.startswith("Run folder: ")
    assert "Hand-computed distances" in log
    assert not list(run_folder.rglob("*.py"))


def test_invalid_lesson_input_creates_no_run_folder(tmp_path: Path) -> None:
    """An invalid iteration count raises before the lesson creates its run folder."""
    with pytest.raises(ValueError, match="iterations"):
        surrogate_lesson(iterations=0, results_folder=tmp_path, show_figures=False)
    assert not list(tmp_path.iterdir())


def test_kept_lesson_figure_is_saved_and_stays_open(tmp_path: Path) -> None:
    """``keep_figures=True`` saves every lesson figure and leaves the main figures open."""
    open_figures = set(plt.get_fignums())
    box_lesson(
        options=SMALL_BOX_OPTIONS,
        sphere_search_options=SMALL_BOX_OPTIONS,
        rng=19,
        projection_samples=300,
        validation_samples=100,
        results_folder=tmp_path,
        show_figures=False,
        keep_figures=True,
    )
    (figure_path,) = tmp_path.rglob("figure.png")
    assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    saved_figures = list(tmp_path.rglob("*.png"))
    # The sphere convergence views in sphere_metrics are saved and closed at once, so the open
    # figures stay below the Matplotlib warning limit of 20.
    sphere_metric_views = [path for path in saved_figures if path.parent.name == "sphere_metrics"]
    assert sphere_metric_views
    kept_figures = len(saved_figures) - len(sphere_metric_views)
    assert kept_figures > 1
    assert len(set(plt.get_fignums()) - open_figures) == kept_figures


def test_explicit_box_lesson_limits_reach_the_search() -> None:
    """Small explicit limits of the box lesson reach the search."""
    search = box_lesson(
        options=SMALL_BOX_OPTIONS,
        sphere_search_options=SMALL_BOX_OPTIONS,
        rng=19,
        validation_samples=100,
        results_folder=None,
        show_figures=False,
    )
    assert len(search.disk.iterations) <= 2
    assert all(iteration.number_evaluated_samples <= 12 for iteration in search.disk.iterations)
