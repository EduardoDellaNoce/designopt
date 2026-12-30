# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the optimization-decision example against its known minima and its saved views."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from numpy.testing import assert_allclose

from examples.optimization_algorithms.comparisons.inspect_optimization_decisions import run


def test_decision_example_reaches_known_minima_and_saves_population_and_bayesian_views(
    tmp_path: Path,
) -> None:
    """Both optimizers approach the known minima, the views are saved, and no figure stays open."""
    open_figures = plt.get_fignums()
    results = run(results_folder=tmp_path, show_figures=False)
    # The bounded quadratic has its minimum at [0.25, -0.5].
    assert_allclose(results["differential-evolution"].point, [0.25, -0.5], atol=0.05)
    # The Forrester function (6x - 2)**2 * sin(12x - 4) has its global minimum near x = 0.7572.
    assert_allclose(results["bayesian-optimization"].point, [0.7572], atol=0.05)
    (run_folder,) = (tmp_path / "inspect_optimization_decisions").iterdir()
    stages = run_folder / "differential_evolution_stages.png"
    assert stages.read_bytes().startswith(b"\x89PNG")
    # One Bayesian frame shows the initial data, and one more shows each retained iteration.
    frames = sorted(run_folder.glob("bayesian_frame_*.png"))
    assert len(frames) == 1 + len(results["bayesian-optimization"].history)
    assert all(frame.read_bytes().startswith(b"\x89PNG") for frame in frames)
    assert plt.get_fignums() == open_figures
