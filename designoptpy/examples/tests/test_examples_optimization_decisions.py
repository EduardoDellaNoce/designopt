# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the optimization-decision example against its known minima and its saved views.

The bounded quadratic has its minimum at [0.25, -0.5]. The one-variable Forrester function
``(6x - 2)**2 * sin(12x - 4)`` has its global minimum near x = 0.7572.
The figures come from the library's population-stage and Bayesian one-variable views. The test
passes a temporary results folder and ``show_figures=False``. Each view is then written as a
Portable Network Graphics (PNG) file in the run folder and closed, and no window opens.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from numpy.testing import assert_allclose

from examples.simple_examples.inspect_optimization_decisions import run


def test_decision_example_reaches_known_minima_and_saves_population_and_bayesian_views(
    tmp_path: Path,
) -> None:
    """Differential evolution and Bayesian optimization approach the known minima.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The run folder receives one population-stage view and one Bayesian frame for the
    initial data plus one per retained iteration. No figure stays open.

    Regression: the decision walkthrough losing known minima, retained frames, saved views in
    the run folder, or figure cleanup.
    """
    open_figures = plt.get_fignums()
    results = run(results_folder=tmp_path, show_figures=False)
    assert_allclose(results["differential-evolution"].point, [0.25, -0.5], atol=0.05)
    assert_allclose(results["bayesian-optimization"].point, [0.7572], atol=0.05)
    (run_folder,) = (tmp_path / "inspect_optimization_decisions").iterdir()
    stages = run_folder / "differential_evolution_stages.png"
    assert stages.read_bytes().startswith(b"\x89PNG")
    frames = sorted(run_folder.glob("bayesian_frame_*.png"))
    assert len(frames) == 1 + len(results["bayesian-optimization"].history)
    assert all(frame.read_bytes().startswith(b"\x89PNG") for frame in frames)
    assert plt.get_fignums() == open_figures
