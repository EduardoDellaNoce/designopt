# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check differential evolution stage plots against adaptive trial records."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.quiver import Quiver
from numpy.testing import assert_allclose

from designoptpy.point import (
    DifferentialEvolutionOptions,
    OptimizationProblem,
    differential_evolution,
)
from designoptpy.point.benchmarks import sphere
from designoptpy.point.methods.differential_evolution import DifferentialEvolutionIteration
from designoptpy.point.plotting import AnimationController, PlotResult, plot_population_progress


def _links(axis: Axes, *, highlighted: bool = False) -> list[np.ndarray]:
    """Return the population links or the links of the highlighted decision."""
    return next(
        artist.get_segments()
        for artist in axis.collections
        if isinstance(artist, LineCollection)
        and (artist.get_gid() == "stage-highlight") == highlighted
    )


def test_sade_replays_only_active_members_and_differences_in_sparse_history() -> None:
    """Replaying another strategy changes the base, differences and crossover links together."""
    problem = OptimizationProblem.from_bounds(sphere, np.empty((0, 2)), [-2.0] * 2, [2.0] * 2)
    options = DifferentialEvolutionOptions(
        control="sade", population_size=8, history_stride=2, max_iterations=12, rng=0
    )
    result = differential_evolution(problem, options=options)
    plot = plot_population_progress(
        result, stage="auto", include_legend=False, animate=True, show_contour=False
    )
    assert isinstance(plot, AnimationController)
    try:
        selection, mutation, crossover = plot.figure.axes[:3]
        arrow = next(artist for artist in mutation.collections if isinstance(artist, Quiver))
        observed: set[int] = set()
        for frame, record in enumerate(result.history):
            assert isinstance(record, DifferentialEvolutionIteration)
            strategies = record.strategy_indices
            start = record.starting_population
            assert start is not None and strategies is not None
            target = int(np.argmax(record.accepted))
            strategy = int(strategies[target])
            if strategy in observed:
                continue
            observed.add(strategy)
            plot.set_frame(frame)
            title = plot.figure.get_suptitle()
            name = ("rand/1/bin", "rand-to-best/2/bin", "rand/2/bin", "current-to-rand/1")
            assert name[strategy] in title
            assert ("no crossover" in title) == (strategy == 3)
            assert "F =" not in title
            assert "Strategy probability" not in title
            rings = [
                artist.get_offsets()
                for artist in crossover.collections
                if isinstance(artist, PathCollection) and artist.get_gid() == "stage-highlight"
            ]
            assert any(
                np.array_equal(point, record.donor_vectors[target])
                for row in rings
                for point in row
            )
            assert_allclose(
                _links(crossover),
                np.stack((start[strategies != 3], record.trial_vectors[strategies != 3]), axis=1),
            )
            a, b, c, d, e = start[record.donor_indices[target]]
            x = start[target]
            assert_allclose(arrow.get_offsets(), [x if strategy in (1, 3) else a])
            best = start[np.argmin(sphere(start))]
            expected = (
                [[c, b]],
                [[x, best], [b, a], [d, c]],
                [[c, b], [e, d]],
                [[x, a], [c, b]],
            )
            assert_allclose(_links(mutation, highlighted=True), expected[strategy])
            # Selection shows the random pairs only. Best and target terms enter at mutation.
            pairs = ([[c, b]], [[b, a], [d, c]], [[c, b], [e, d]], [[c, b]])
            assert_allclose(_links(selection, highlighted=True), pairs[strategy])
        assert observed == {0, 1, 2, 3}
    finally:
        plt.close(plot.figure)


def test_jde_stage_title_uses_the_retained_trial_controls() -> None:
    """A rejected trial displays its proposed controls even when the member keeps older ones."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.ones(len(points)), np.empty((0, 2)), [-2.0] * 2, [2.0] * 2
    )
    options = DifferentialEvolutionOptions(
        control="jde", retain_adaptation=True, population_size=8, max_iterations=1, rng=49
    )
    result = differential_evolution(problem, options=options)
    record = result.history[-1]
    assert isinstance(record, DifferentialEvolutionIteration)
    controls = record.adaptation
    assert controls is not None
    assert not record.accepted.any()
    assert controls.mutation_factors[0] != options.mutation_factor
    assert controls.crossover_probabilities[0] != options.crossover_probability
    plot = plot_population_progress(
        result, stage="auto", include_legend=False, show_contour=False, animate=False
    )
    assert isinstance(plot, PlotResult)
    try:
        title = plot.figure.get_suptitle()
        assert "jDE" in title
        assert "Trial controls discarded" in title
        assert f"F = {controls.mutation_factors[0]:.3g}" in title
        assert f"CR = {controls.crossover_probabilities[0]:.3g}" in title
    finally:
        plt.close(plot.figure)


def test_sade_title_uses_the_learned_strategy_probability() -> None:
    """The strategy probability belongs to the displayed trial after history thinning."""
    problem = OptimizationProblem.from_bounds(sphere, np.empty((0, 2)), [-2.0] * 2, [2.0] * 2)
    options = DifferentialEvolutionOptions(
        control="sade",
        retain_adaptation=True,
        learning_period=1,
        population_size=8,
        max_iterations=2,
        history_limit=1,
        rng=0,
    )
    result = differential_evolution(problem, options=options)
    record = result.history[0]
    assert isinstance(record, DifferentialEvolutionIteration)
    assert record.strategy_indices is not None
    controls = record.adaptation
    assert controls is not None and controls.strategy_probabilities is not None
    strategy = record.strategy_indices[np.argmax(record.accepted)]
    probability = controls.strategy_probabilities[strategy]
    assert probability != 0.25
    plot = plot_population_progress(
        result,
        stage="auto",
        include_legend=False,
        show_contour=False,
        column="single",
        animate=False,
    )
    assert isinstance(plot, PlotResult)
    try:
        title = plot.figure.get_suptitle()
        assert f"Strategy probability = {probability:.3g}" in title
    finally:
        plt.close(plot.figure)


def test_single_column_sade_animation_reserves_the_tallest_title() -> None:
    """A later control line can wrap without covering the donor legends."""
    problem = OptimizationProblem.from_bounds(sphere, np.empty((0, 2)), [-2.0] * 2, [2.0] * 2)
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            control="sade", retain_adaptation=True, population_size=8, max_iterations=2, rng=0
        ),
    )
    plot = plot_population_progress(
        result, stage="auto", animate=True, column="single", show_contour=False
    )
    assert isinstance(plot, AnimationController)
    try:
        plot.set_frame(1)
        figure = plot.figure
        figure.canvas.draw()
        title = next(text for text in figure.texts if text.get_text() == figure.get_suptitle())
        assert "iteration 2," in title.get_text()
        for axis in figure.axes[:2]:
            legend = axis.get_legend()
            assert legend is not None
            assert title.get_window_extent().y0 > legend.get_window_extent().y1
    finally:
        plt.close(plot.figure)
