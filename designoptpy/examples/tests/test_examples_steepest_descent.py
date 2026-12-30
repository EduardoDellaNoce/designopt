# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the steepest-descent example on a paraboloid with a known minimum."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from numpy.testing import assert_allclose

from examples.optimization_algorithms.tier_01_first_steps import steepest_descent

PNG_SIGNATURE = b"\x89PNG"


def test_steepest_descent_crosses_the_valley_and_saves_the_run(
    tmp_path: Path,
) -> None:
    """The first step crosses the valley and the saved views cover the complete run."""
    open_figures = plt.get_fignums()
    result = steepest_descent.run(results_folder=tmp_path, show_figures=False, animate=False)
    assert result.success
    # The 1e-5 tolerance allows the iterative termination error.
    assert_allclose(result.point, [1.0, 2.0], atol=1e-5)
    assert_allclose(result.history[0].point, [-1.4, 2.6], atol=1e-5)
    assert result.history[1].point[1] < 2.0
    for name in (
        "dashboard.png",
        "matrix.png",
        "line_search.png",
        "progress.png",
        "directions.png",
        "gradient_norm.png",
        "variable_1.png",
        "variable_2.png",
    ):
        (figure_path,) = tmp_path.rglob(name)
        assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    assert plt.get_fignums() == open_figures
