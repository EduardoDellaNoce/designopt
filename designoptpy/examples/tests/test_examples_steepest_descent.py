# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the steepest-descent example on a paraboloid with a known minimum.

The example records its run in a temporary folder and passes ``show_figures=False``: the
two views are saved there as Portable Network Graphics (PNG) files and closed, and no window
opens.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from numpy.testing import assert_allclose

from examples.simple_examples.steepest_descent import run as steepest_descent_example

PNG_SIGNATURE = b"\x89PNG"


def test_steepest_descent_reaches_the_analytic_optimum_and_saves_two_views(
    tmp_path: Path,
) -> None:
    """Steepest descent reaches [1, -2], and its two views are saved and closed.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary parent of the run folder that receives the two views.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The quadratic minimum is [1,-2]; a 1e-5 tolerance allows iterative termination error.
    With ``show_figures=False`` and the default ``keep_figures=False``, the example closes
    both figures after saving them.

    Regression: the steepest-descent example losing its analytic optimum, saved views, or
    figure cleanup.
    """
    open_figures = plt.get_fignums()
    result = steepest_descent_example(results_folder=tmp_path, show_figures=False)
    assert result.success
    assert_allclose(result.point, [1.0, -2.0], atol=1e-5)
    for name in ("dashboard.png", "line_search.png"):
        (figure_path,) = tmp_path.rglob(name)
        assert figure_path.read_bytes().startswith(PNG_SIGNATURE)
    assert plt.get_fignums() == open_figures
