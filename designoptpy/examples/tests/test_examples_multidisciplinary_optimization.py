# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the coupled lessons against the hand calculations in their questions."""

from pathlib import Path

import numpy as np

from designoptpy import mdo
from examples.multidisciplinary_optimization import compare, coupling, idf


def test_stopped_analysis_keeps_the_first_mismatch(tmp_path: Path) -> None:
    """The two-sweep exercise must preserve the failed test and its first mismatch on disk."""
    result = coupling.run(max_sweeps=2, results_folder=tmp_path, show_figures=False, animate=False)
    assert not result.converged[0]
    (folder,) = (tmp_path / "coupling").iterdir()
    saved = mdo.read_results(folder / "Results.json")
    assert isinstance(saved, mdo.RunRecord)
    trial = saved.history[0]
    assert not trial.converged[0]
    np.testing.assert_allclose(trial.sweeps[0].residuals, [[-0.9, 0.0]], atol=1e-14)
    assert (folder / "coupling.png").is_file()


def test_inconsistent_trial_can_beat_the_minimum() -> None:
    """The cheap first trial must retain computed responses distinct from both targets."""
    first = idf.run(results_folder=None, show_figures=False).history[0]
    np.testing.assert_allclose(first.objectives[0], 11.25)
    np.testing.assert_allclose(first.consistency[0], [-1.0, -4.0])
    assert first.inequalities[0, 0] > 0.0


def test_architectures_find_the_same_equilibrium_design() -> None:
    """The comparison must solve the original problem under each architecture."""
    runs = compare.run(results_folder=None, show_figures=False)
    for result in (runs.mdf, runs.idf):
        assert result.success and result.feasible and result.consistent
        assert result.final is not None
        np.testing.assert_allclose(result.final.values[0], [3.0, 4.0, 5.0], rtol=0, atol=1e-5)
        np.testing.assert_allclose(result.final.objectives[0], 13.0, rtol=0, atol=1e-5)
