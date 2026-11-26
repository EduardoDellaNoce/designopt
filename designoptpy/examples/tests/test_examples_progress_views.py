# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check that the progress-view lessons save one file per view from complete search records.

The point lesson replays steepest descent, sequential quadratic programming, and a scalarized
search in four views; the population lesson replays four population searches in six views.
Each test passes a temporary results folder and ``show_figures=False``. The views are then
saved as Portable Network Graphics (PNG) files and closed, and no window opens.
"""

from __future__ import annotations

from pathlib import Path

from numpy.testing import assert_allclose

from examples.simple_examples import point_progress_views, population_progress_views


def test_point_progress_lesson_saves_one_figure_per_view(tmp_path: Path) -> None:
    """The point lesson saves its four views and reaches the constrained minimum.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that receives the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The unconstrained minimum ``[2, 1]`` of ``(x1 - 2)^2 + (x2 - 1)^2`` violates
    ``x1 + x2 <= 2``, so SQP ends on the boundary at ``[1.5, 0.5]``, also within three
    iterations. Without ``keep_figures`` the result holds no view.

    Regression: a lost view, a view drawn from a result without the retained records, or kept
    figures without ``keep_figures``.
    """
    result = point_progress_views.run(max_iterations=3, results_folder=tmp_path, show_figures=False)
    (run_folder,) = (tmp_path / "point_progress_views").iterdir()
    for name in (
        "gradient_progress",
        "line_search_progress",
        "constraint_progress",
        "scalarized_objectives",
    ):
        assert (run_folder / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    assert_allclose(result.sequential_quadratic_programming.point, [1.5, 0.5], atol=1e-6)
    assert result.views == ()


def test_population_progress_lesson_saves_six_views_with_full_histories(tmp_path: Path) -> None:
    """The population lesson saves its six views from searches of exactly two iterations.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory that receives the run folder.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The lesson replaces the convergence test of every search by one that never passes, so each
    search records exactly ``max_iterations`` iterations.

    Regression: a convergence stop that shortens the replay, or a missing stage view.
    """
    result = population_progress_views.run(
        max_iterations=2, results_folder=tmp_path, show_figures=False
    )
    (run_folder,) = (tmp_path / "population_progress_views").iterdir()
    for name in (
        "genetic_algorithm_progress",
        "differential_evolution_progress",
        "particle_swarm_progress",
        "population_progress",
        "objective_progress_2d",
        "objective_progress_3d",
    ):
        assert (run_folder / f"{name}.png").read_bytes().startswith(b"\x89PNG")
    for search in (
        result.genetic_algorithm,
        result.differential_evolution,
        result.particle_swarm,
        result.differential_evolution_3d,
    ):
        assert search.n_iterations == 2
        assert len(search.history) == 2
