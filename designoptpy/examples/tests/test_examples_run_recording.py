# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the run records and figure options of the lessons, and explicit lesson settings.

A plain lesson call records its run in a new timestamped folder below ``RESULTS`` in the
current folder. ``results_folder=None`` writes no file, and ``show_figures=False`` opens no
window. ``keep_figures=True`` leaves the figures open after the call returns.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from designoptpy.sso import BoxSsoOptions
from examples.tutorials.tutorial_01_system_mapping import run as mapping_lesson
from examples.tutorials.tutorial_02_box_solution_space import run as box_lesson
from examples.tutorials.tutorial_03_surrogate_model import run as surrogate_lesson
from examples.tutorials.tutorial_07_batch_analysis import run as batch_lesson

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
    """A plain call writes ``RESULTS/<workflow>/<timestamp>`` below the current folder.

    Parameters
    ----------
    tmp_path : Path
        Temporary current folder for the plain call, removed by pytest.
    monkeypatch : pytest.MonkeyPatch
        Changes the current folder to ``tmp_path`` and restores it after the test.

    Returns
    -------
    None
        Failed assertions identify a recording or numerical regression.

    Notes
    -----
    The default destination is the behavior under test, so this call passes no
    ``results_folder``. The current folder is ``tmp_path``, so nothing reaches the
    repository tree. The saved log holds the printed results, not only the folder line.

    Regression: a plain lesson call writing no record, writing it elsewhere, changing its
    answer, leaving the results out of the log, or copying source into the run folder.
    """
    expected = mapping_lesson(results_folder=None)
    monkeypatch.chdir(tmp_path)
    actual = mapping_lesson()
    np.testing.assert_array_equal(actual.distances, expected.distances)
    (run_folder,) = (tmp_path / "RESULTS" / "tutorial_01_system_mapping").iterdir()
    log = (run_folder / "Console Output.txt").read_text(encoding="utf-8")
    assert log.startswith("Run folder: ")
    assert "Hand-computed distances" in log
    assert not list(run_folder.rglob("*.py"))


def test_invalid_lesson_input_creates_no_run_folder(tmp_path: Path) -> None:
    """An invalid training count raises before the lesson creates its run folder.

    Parameters
    ----------
    tmp_path : Path
        Temporary parent that the failed call must leave empty.

    Returns
    -------
    None
        Failed assertions identify a validation-order regression.

    Regression: a lesson that checks its inputs after it opens the run folder, which leaves
    a run folder with only a log for a call that did no work.
    """
    with pytest.raises(ValueError, match="number_training_samples"):
        surrogate_lesson(number_training_samples=1, results_folder=tmp_path, show_figures=False)
    assert not list(tmp_path.iterdir())


def test_kept_lesson_figure_is_saved_and_stays_open(tmp_path: Path) -> None:
    """``keep_figures=True`` saves every lesson figure in the run folder and leaves it open.

    Parameters
    ----------
    tmp_path : Path
        Temporary parent of the run folder that receives the figures.

    Returns
    -------
    None
        Failed assertions identify a figure-lifecycle regression.

    Notes
    -----
    ``show_figures=False`` opens no window. The box lesson draws its disk figure, the SSO
    convergence views of the disk search, the sphere figure, and the projection figure; each
    of these saved PNG files must belong to one figure that stays open. The convergence views
    of the sphere search in ``sphere_metrics`` are saved and closed at once, so the number of
    open figures stays below the Matplotlib warning limit of 20. The autouse fixture in
    ``conftest.py`` closes the kept figures after the test.

    Regression: keeping figures skipping the save, closing a figure before the caller can use
    it, or keeping the many sphere convergence views open.
    """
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
    sphere_metric_views = [path for path in saved_figures if path.parent.name == "sphere_metrics"]
    assert sphere_metric_views
    kept_figures = len(saved_figures) - len(sphere_metric_views)
    assert kept_figures > 1
    assert len(set(plt.get_fignums()) - open_figures) == kept_figures


def test_explicit_lesson_settings_control_search_and_paired_samples() -> None:
    """Small explicit limits reach the search, and the batch cases retain paired random draws.

    No inputs.

    Returns
    -------
    None
        Failed assertions identify ignored settings or broken sampling behavior.

    Notes
    -----
    Both calls pass ``results_folder=None``, and the box lesson passes
    ``show_figures=False``, so the test writes no file and draws no figure.

    Regression: lesson functions ignoring requested work limits, counts, or random seeds.
    """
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
    study = batch_lesson(sample_counts=(3, 7), rng=23, results_folder=None)
    expected = np.random.default_rng(23).normal(size=7)
    np.testing.assert_allclose(study.runs[0].result["sample_mean"], np.mean(expected[:3]))
    np.testing.assert_allclose(study.runs[1].result["sample_mean"], np.mean(expected))
