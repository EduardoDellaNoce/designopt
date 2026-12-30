# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Protect the distinction between an observed design and a known minimum."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from PIL.GifImagePlugin import GifImageFile

from examples.optimization_algorithms.tier_11_global_search import sampling_optimization, stogo
from examples.optimization_algorithms.tier_12_population_methods import esch, genetic_algorithm


def test_sampling_keeps_the_cheapest_observed_row() -> None:
    """A best sample can still have a positive cost on the four-well landscape."""
    result = sampling_optimization.run(results_folder=None, show_figures=False)
    assert result.evaluated_points is not None
    costs = sampling_optimization.himmelblau(result.evaluated_points)
    assert 0 < result.objective_value == min(costs)
    assert_allclose(result.point, result.evaluated_points[np.argmin(costs)])


def test_later_stogo_visits_recover_the_missed_endpoint() -> None:
    """The first split must demonstrate why sampled slopes give no global certificate."""
    result = stogo.run(results_folder=None, show_figures=False)
    left, right, child = result.history[1:4]
    assert child.parent_iteration == right.iteration
    assert left.estimated_lower_bound is not None
    assert result.objective_value < left.estimated_lower_bound
    assert_allclose(result.point, [-1.0])


def test_esch_tracks_the_winning_child_beyond_one_generation() -> None:
    """The illustrated child must beat both parents before later generations improve it."""
    result = esch.run(results_folder=None, show_figures=False)
    first = result.history[0]
    assert_allclose(first.point, [1, 1, 3])
    assert (
        result.objective_value < first.objective_value < min(result.initial_population_objectives)
    )


def test_genetic_convergence_can_stop_above_the_known_minimum() -> None:
    """Agreement within the population must remain distinct from reaching zero cost."""
    result = genetic_algorithm.run(results_folder=None, show_figures=False)
    assert result.converged
    assert result.objective_value > 0
    assert_allclose(genetic_algorithm.himmelblau(result.point[None, :]), result.objective_value)


def test_genetic_replay_includes_every_generation(tmp_path: Path) -> None:
    """The stage replay starts at generation one. Progress also shows the initial population."""
    result = genetic_algorithm.run(generations=2, results_folder=tmp_path, show_figures=False)
    for name in ("stages", "movement", "progress", "matrix"):
        (path,) = tmp_path.rglob(f"{name}.gif")
        with GifImageFile(path) as replay:
            assert replay.n_frames == len(result.history) + (name in ("progress", "matrix"))
