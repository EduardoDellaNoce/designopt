# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check optional run recording and explicit learning-workflow settings."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from designoptpy.sso import BoxSsoOptions
from examples.tutorials.tutorial_01_system_mapping import run as mapping_lesson
from examples.tutorials.tutorial_02_box_solution_space import run as box_lesson
from examples.tutorials.tutorial_03_surrogate_model import run as surrogate_lesson
from examples.tutorials.tutorial_07_batch_analysis import run as batch_lesson


def test_recorded_lesson_retains_its_result_and_copies_no_source(tmp_path: Path) -> None:
    """A requested run folder keeps its console log and leaves the numerical result unchanged.

    Parameters
    ----------
    tmp_path : Path
        Temporary parent for the run archive, removed by pytest.

    Returns
    -------
    None
        Failed assertions identify a recording or numerical regression.

    Regression: recording a lesson changing its answer or copying source into result folders.
    """
    expected = mapping_lesson()
    actual = mapping_lesson(results_folder=tmp_path)
    np.testing.assert_array_equal(actual, expected)
    (run_folder,) = (tmp_path / "tutorial_01_system_mapping").iterdir()
    assert (
        (run_folder / "Console Output.txt").read_text(encoding="utf-8").startswith("Run folder: ")
    )
    assert not list(run_folder.rglob("*.py"))


def test_failed_recorded_lesson_restores_console_streams(tmp_path: Path) -> None:
    """An invalid training count exits the archive scope and restores both console streams.

    Parameters
    ----------
    tmp_path : Path
        Temporary destination for the failed run's console log.

    Returns
    -------
    None
        Failed assertions identify a cleanup regression.

    Regression: an exception in a recorded lesson leaving process output redirected.
    """
    previous_stdout, previous_stderr = sys.stdout, sys.stderr
    with pytest.raises(ValueError, match="number_training_samples"):
        surrogate_lesson(number_training_samples=1, results_folder=tmp_path)
    assert sys.stdout is previous_stdout
    assert sys.stderr is previous_stderr
    assert len(list(tmp_path.rglob("Console Output.txt"))) == 1


def test_explicit_lesson_settings_control_search_and_paired_samples() -> None:
    """Small explicit limits reach the search, and the batch cases retain paired random draws.

    No inputs.

    Returns
    -------
    None
        Failed assertions identify ignored settings or broken sampling behavior.

    Regression: lesson functions ignoring requested work limits, counts, or random seeds.
    """
    options = BoxSsoOptions(
        number_samples=12,
        maximum_iterations=2,
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
    )
    search = box_lesson(options=options, rng=19)
    assert len(search.iterations) <= 2
    assert all(iteration.number_evaluated_samples <= 12 for iteration in search.iterations)
    study = batch_lesson(sample_counts=(3, 7), rng=23)
    expected = np.random.default_rng(23).normal(size=7)
    np.testing.assert_allclose(study.runs[0].result["sample_mean"], np.mean(expected[:3]))
    np.testing.assert_allclose(study.runs[1].result["sample_mean"], np.mean(expected))
