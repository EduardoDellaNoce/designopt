# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the steepest-descent example on a paraboloid with a known minimum."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from numpy.testing import assert_allclose

from examples.simple_examples.steepest_descent import run as steepest_descent_example

PNG_SIGNATURE = b"\x89PNG"


def test_steepest_descent_reaches_the_analytic_optimum_and_saves_two_views(
    tmp_path: Path,
) -> None:
    """Steepest descent reaches [1, -2], and its two views are saved and closed."""
    open_figures = plt.get_fignums()
    result = steepest_descent_example(results_folder=tmp_path, show_figures=False)
    assert result.success
    # The 1e-5 tolerance allows the iterative termination error.
    assert_allclose(result.point, [1.0, -2.0], atol=1e-5)
    for name in ("dashboard.png", "line_search.png"):
        (figure_path,) = tmp_path.rglob(name)
        assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    assert plt.get_fignums() == open_figures
