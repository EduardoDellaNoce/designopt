"""Check population progress and algorithm stage plots against recorded population evidence.

Literal traces distinguish donors, trials, offspring, survivors, and swarm velocities.
Caller-supplied artist identifiers expose the public coordinate data of each stage series.
Sparse traces keep their own starting populations and retained iteration numbers.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.quiver import Quiver
from PIL import Image
from point_plot_assertions import assert_xy_data
from point_plot_fixtures import (
    population_stage_result,
    population_trace_result,
    sparse_gradient_result,
)

from designopt.point.methods.differential_evolution import DifferentialEvolutionIteration
from designopt.point.plotting import (
    AnimationController,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    animate_population,
    plot_population,
    plot_population_progress,
)
from designopt.point.problem import Bounds, OptimizationProblem
from designopt.point.results import (
    EvaluationCounts,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
)


@pytest.fixture(autouse=True)
def owned_figures() -> Iterator[None]:
    """Close only the figures that the current test creates.

    Cleanup runs after success or failure. Figures that existed before the test stay open.
    """
    existing = set(plt.get_fignums())
    try:
        yield
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _styles(**overrides: dict[str, object]) -> ProgressStyleOptions:
    """Tag the tested series through caller-controlled Matplotlib style options."""

    names = (
        "current_population",
        "next_population",
        "donor_vector",
        "selected_donor",
        "trial_vector",
        "population_not_in_trial",
        "donor_not_in_trial",
        "population_not_maintained",
        "trial_vector_not_maintained",
        "selection_parents",
        "crossover_offspring",
        "mutation_population_not_contributing",
        "mutation_population_mutated",
        "selection_population_not_maintained",
        "selection_mutated_not_maintained",
        "individual_best_position",
        "global_best_position",
        "velocities",
    )
    options = {name: {"gid": name, **overrides.get(name, {})} for name in names}
    options.update({name: value for name, value in overrides.items() if name not in options})
    return ProgressStyleOptions(**options)


def _scatters(axis: plt.Axes) -> tuple[PathCollection, ...]:
    """Return every scatter artist of one axis in creation order."""

    return tuple(artist for artist in axis.collections if isinstance(artist, PathCollection))


def _scatter_by_id(axis: plt.Axes, identifier: str) -> PathCollection:
    """Return the scatter artist for one semantic stage series."""

    return next(artist for artist in _scatters(axis) if artist.get_gid() == identifier)


def _face_color(artist: PathCollection) -> np.ndarray:
    """Return red, green, and blue components from the scatter artist's first face color."""

    return np.asarray(artist.get_facecolor())[0, :3]


def test_default_stage_keeps_the_generic_current_next_projection() -> None:
    """Generic progress displays the previous and next populations."""

    result = population_stage_result("genetic_algorithm")
    names = ("length", "width")
    plotted = plot_population_progress(
        result, show_contour=False, variable_names=names, style_options=_styles()
    )
    assert not isinstance(plotted, AnimationController)
    for identifier, expected in (
        ("current_population", result.history[-2].population),
        ("next_population", result.history[-1].population),
    ):
        for first, second in ((0, 1), (1, 0)):
            pair_axes = [
                axis
                for axis in plotted.axes
                if (axis.get_xlabel(), axis.get_ylabel()) == (names[first], names[second])
            ]
            assert_xy_data(pair_axes, identifier, expected[:, [first, second]])


def test_population_progress_uses_all_ordered_pairs_and_style_overrides() -> None:
    """Three variables produce six current/next-population projections."""

    result = population_trace_result()
    names = ("length", "width", "height")
    plotted = plot_population_progress(
        result,
        show_contour=False,
        include_legend=False,
        variable_names=names,
        style_options=ProgressStyleOptions(
            current_population={"marker": "o", "color": "magenta", "gid": "current"},
            next_population={"marker": "x", "color": "cyan", "gid": "next"},
        ),
    )
    assert not isinstance(plotted, AnimationController)
    assert not isinstance(plotted, AnimationController)
    for first, first_name in enumerate(names):
        for second, second_name in enumerate(names):
            if first == second:
                continue
            axis = next(
                axis
                for axis in plotted.axes
                if (axis.get_xlabel(), axis.get_ylabel()) == (first_name, second_name)
            )
            for identifier, expected in (
                ("current", result.history[-2].population),
                ("next", result.history[-1].population),
            ):
                assert_xy_data((axis,), identifier, expected[:, [first, second]])
    np.testing.assert_allclose(plotted.axes[0].get_xlim(), [-1.0, 1.0])
    np.testing.assert_allclose(plotted.axes[0].get_ylim(), [-1.0, 1.0])


def test_population_observed_limits_enclose_shifted_samples() -> None:
    """Observed-range population plots keep their nonzero samples on screen."""
    from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions, genetic_algorithm
    from designopt.point.plotting import plot_population_progress

    initial = np.array([[11.0, 12.0], [13.0, 14.0], [15.0, 16.0], [17.0, 18.0]])
    problem = OptimizationProblem(
        lambda points: np.sum(points**2, axis=1), initial, Bounds([10.0, 10.0], [20.0, 20.0])
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            max_iterations=1, population_size=4, generator=np.random.default_rng(3)
        ),
    )
    plotted = plot_population_progress(
        result,
        show_contour=False,
        use_design_space_as_axis_limits=False,
        style_options=ProgressStyleOptions(
            current_population={"gid": "current"}, next_population={"gid": "next"}
        ),
    )
    assert_xy_data(plotted.axes, "current", result.initial_population)
    assert_xy_data(plotted.axes, "next", result.final_population)
    for axis in plotted.axes:
        for collection in axis.collections:
            offsets = collection.get_offsets()
            assert np.all(
                (offsets[:, 0] >= axis.get_xlim()[0]) & (offsets[:, 0] <= axis.get_xlim()[1])
            )
            assert np.all(
                (offsets[:, 1] >= axis.get_ylim()[0]) & (offsets[:, 1] <= axis.get_ylim()[1])
            )


def test_sparse_population_uses_explicit_pre_step_population() -> None:
    """Current-population markers show the actual generation-five coordinates.

    History storage can omit the preceding generation, so the record carries its own starting
    population.
    """
    base = sparse_gradient_result()
    record = PopulationIteration(
        iteration=6,
        point=np.array([0.0, 0.0]),
        objective_value=0.0,
        starting_population=np.array([[1.0, 2.0], [3.0, 4.0]]),
        population=np.array([[0.0, 0.0], [1.0, 1.0]]),
        population_objectives=np.array([0.0, 2.0]),
    )
    result = PopulationOptimizationResult(
        **{name: getattr(base, name) for name in base.__dataclass_fields__ if name != "history"},
        history=(record,),
        initial_population=np.array([[2.0, 1.0], [1.0, 2.0]]),
        initial_population_objectives=np.array([5.0, 5.0]),
        final_population=record.population,
        final_population_objectives=record.population_objectives,
    )
    plotted = plot_population_progress(
        result,
        stage="none",
        show_contour=False,
        style_options=ProgressStyleOptions(current_population={"gid": "controlled-start"}),
    )
    assert_xy_data((plotted.axes[0],), "controlled-start", [[2.0, 1.0], [4.0, 3.0]])
    empty = replace(result, history=(), n_iterations=0)
    initial = plot_population_progress(
        empty,
        show_contour=False,
        animate=True,
        style_options=ProgressStyleOptions(
            current_population={"gid": "controlled-initial"},
            final_population={"gid": "controlled-final"},
        ),
    )
    assert isinstance(initial, PlotResult)
    assert_xy_data((initial.axes[0],), "controlled-initial", [[2.0, 1.0], [1.0, 2.0]])
    assert_xy_data((initial.axes[0],), "controlled-final", [[0.0, 0.0], [1.0, 1.0]])


@pytest.mark.parametrize("dimension", [1, 2])
def test_population_fallback_styles_identify_both_populations_and_history(dimension: int) -> None:
    """Caller styles identify displayed population multisets, including repeated coordinates.

    One-variable plots separate initial and final populations onto rows zero and one.
    Higher-dimensional plots project the first two coordinates.
    The no-record progress fallback keeps styles attached to these distinct channels.
    """
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        np.zeros(dimension),
        -np.ones(dimension),
        np.ones(dimension),
    )
    initial = np.array([[0.5, 0.25], [0.5, 0.25], [-0.5, -0.25]])[:, :dimension]
    final = np.array([[0.0, 0.0], [0.0, 0.0], [0.25, 0.5]])[:, :dimension]
    result = PopulationOptimizationResult(
        problem=problem,
        status=OptimizationStatus.MAX_ITERATIONS,
        success=False,
        message="Controlled population display",
        counts=EvaluationCounts(),
        initial_point=initial[0],
        initial_objective_value=0.25 if dimension == 1 else 0.3125,
        point=final[0],
        objective_value=0.0,
        history=(),
        n_iterations=0,
        initial_population=initial,
        initial_population_objectives=[0.25, 0.25, 0.25]
        if dimension == 1
        else [0.3125, 0.3125, 0.3125],
        final_population=final,
        final_population_objectives=[0.0, 0.0, 0.0625] if dimension == 1 else [0.0, 0.0, 0.3125],
    )
    plotted = plot_population_progress(
        result,
        show_contour=False,
        style_options=ProgressStyleOptions(
            current_population={"gid": "initial-members", "label": "seed members"},
            final_population={"gid": "final-members", "label": "selected members"},
            objective_line={"gid": "best-values"},
        ),
    )
    assert isinstance(plotted, PlotResult)
    expected_initial = (
        [[0.5, 0.0], [0.5, 0.0], [-0.5, 0.0]]
        if dimension == 1
        else [[0.5, 0.25], [0.5, 0.25], [-0.5, -0.25]]
    )
    expected_final = (
        [[0.0, 1.0], [0.0, 1.0], [0.25, 1.0]]
        if dimension == 1
        else [[0.0, 0.0], [0.0, 0.0], [0.25, 0.5]]
    )
    assert_xy_data((plotted.axes[0],), "initial-members", expected_initial)
    assert_xy_data((plotted.axes[0],), "final-members", expected_final)
    assert {"seed members", "selected members"}.issubset(
        plotted.axes[0].get_legend_handles_labels()[1]
    )
    assert_xy_data((plotted.axes[1],), "best-values", [[0.0, 0.25 if dimension == 1 else 0.3125]])


def test_simple_population_history_uses_retained_iteration_numbers() -> None:
    """Sparse population traces keep their true iteration spacing on the axis."""
    result = population_stage_result("differential_evolution")
    result = replace(
        result,
        history=tuple(
            replace(record, iteration=number)
            for record, number in zip(result.history, (3, 6), strict=True)
        ),
        n_iterations=6,
    )
    plot = plot_population(result)
    np.testing.assert_allclose(plot.axes[1].lines[0].get_xdata(), [0, 3, 6], atol=1e-12)


def test_simple_population_animation_uses_finite_observed_unbounded_extents() -> None:
    """Missing bounds display all recorded populations within finite axes."""
    result = population_stage_result("differential_evolution")
    result = replace(
        result, problem=replace(result.problem, bounds=Bounds([-np.inf, -np.inf], [np.inf, np.inf]))
    )
    animation = animate_population(result)
    figure = plt.gcf()
    figure.canvas.draw()
    for limits in (figure.axes[0].get_xlim(), figure.axes[0].get_ylim()):
        assert np.all(np.isfinite(limits))
        assert limits[0] <= -0.8 and limits[1] >= 0.8
    assert animation.event_source is not None


def test_auto_stage_selects_the_renderer_of_each_recorded_algorithm() -> None:
    """Automatic stages display the algorithm's recorded proposal data."""

    for result, identifier, attribute, panel in (
        (population_stage_result("differential_evolution"), "donor_vector", "donor_vectors", 1),
        (population_stage_result("genetic_algorithm"), "crossover_offspring", "offspring", 1),
        (population_stage_result("particle_swarm"), "next_population", "population", 0),
    ):
        plotted = plot_population_progress(
            result, stage="auto", show_contour=False, style_options=_styles()
        )
        assert not isinstance(plotted, AnimationController)
        expected = np.asarray(getattr(result.history[-1], attribute))
        assert_xy_data((plotted.axes[panel],), identifier, expected)


def test_invalid_stage_requests_are_rejected() -> None:
    """Unknown stages and mismatched traces raise informative errors."""

    result = population_stage_result("particle_swarm")
    with pytest.raises(ValueError, match="stage"):
        plot_population_progress(result, stage="unknown")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="population iteration trace"):
        plot_population_progress(result, stage="genetic_algorithm")
    with pytest.raises(ValueError, match="number_of_rows"):
        plot_population_progress(
            population_stage_result("genetic_algorithm"),
            stage="genetic_algorithm",
            number_of_rows=2,
        )


def test_static_stage_plot_saves_through_plot_options() -> None:
    """The stage drawing routine reuses the shared save and close policy."""

    with TemporaryDirectory() as folder:
        plotted = plot_population_progress(
            population_stage_result("differential_evolution"),
            stage="differential_evolution",
            show_contour=False,
            plot_options=PlotOptions(save_path=folder, close_after_saving=True),
        )
        assert [path.name for path in Path(folder).glob("*.png")] == [
            "differential_evolution_progress.png"
        ]
        assert not plt.fignum_exists(plotted.figure.number)
        with Image.open(Path(folder, "differential_evolution_progress.png")) as image:
            image.load()
            assert image.width > 1
            assert image.height > 1


def test_stage_artists_show_the_recorded_donor_and_trial_data() -> None:
    """Donor vectors and trial-vector splits come from the retained trace."""

    result = population_stage_result("differential_evolution")
    plotted = plot_population_progress(
        result, stage="differential_evolution", show_contour=False, style_options=_styles()
    )
    assert not isinstance(plotted, AnimationController)
    record = result.history[-1]
    current = result.history[-2].population
    donors = np.asarray(record.donor_vectors)
    use_donor = np.asarray(record.recombination_mask, dtype=bool)
    assert_xy_data((plotted.axes[1],), "donor_vector", donors)
    assert_xy_data((plotted.axes[2],), "population_not_in_trial", current[use_donor])
    assert_xy_data((plotted.axes[2],), "donor_not_in_trial", donors[~use_donor])
    accepted = np.asarray(record.accepted)
    assert_xy_data((plotted.axes[3],), "population_not_maintained", current[accepted])
    segments = next(
        artist for artist in plotted.axes[0].collections if isinstance(artist, LineCollection)
    ).get_segments()
    assert segments
    for donor_indices in np.asarray(record.donor_indices):
        selected = current[donor_indices]
        # Changing the first vertex or traversal direction preserves the polygon vertices.
        assert any(
            np.asarray(segment).shape == (len(selected) + 1, 2)
            and np.allclose(segment[0], segment[-1], atol=1e-12)
            and all(
                any(np.allclose(vertex, point, atol=1e-12) for vertex in segment[:-1])
                for point in selected
            )
            for segment in segments
        )


def test_recombination_mask_disambiguates_coincidental_donor_equality() -> None:
    """Use the recorded mask to classify donors even when coordinates coincide.

    A donor that equals a population vector remains unused when its selection mask is false.
    Coordinate equality does not identify a recombination decision.
    """

    result = population_stage_result("differential_evolution")
    current = result.history[-2].population
    template = result.history[-1]
    donors = np.asarray(template.donor_vectors, dtype=np.float64).copy()
    trials = np.asarray(template.trial_vectors, dtype=np.float64).copy()
    # Set individual 0's donor equal to its population vector.
    # Keep its recorded recombination decision false.
    donors[0] = current[0]
    trials[0] = current[0]
    recombination_mask = np.asarray(template.recombination_mask, dtype=bool).copy()
    recombination_mask[0] = False
    record = DifferentialEvolutionIteration(
        iteration=template.iteration,
        point=template.point,
        objective_value=template.objective_value,
        population=template.population,
        population_objectives=template.population_objectives,
        donor_indices=template.donor_indices,
        donor_vectors=donors,
        trial_vectors=trials,
        recombination_mask=recombination_mask,
        accepted=template.accepted,
    )
    history = (*tuple(result.history[:-1]), record)
    rebuilt = replace(result, history=history)
    plotted = plot_population_progress(
        rebuilt, stage="differential_evolution", show_contour=False, style_options=_styles()
    )
    assert not isinstance(plotted, AnimationController)
    # Individual 0's donor equals its population vector by construction.
    # Its selection mask is False, so the donor is excluded.
    # Draw it among excluded donors. Do not classify it as a donor-derived trial.
    assert_xy_data((plotted.axes[2],), "donor_not_in_trial", donors[~recombination_mask])
    assert_xy_data((plotted.axes[2],), "donor_vector", donors[recombination_mask])


def test_differential_evolution_style_options_override_every_stage_marker() -> None:
    """Caller style options control each differential evolution stage artist."""

    plotted = plot_population_progress(
        population_stage_result("differential_evolution"),
        stage="differential_evolution",
        show_contour=False,
        style_options=_styles(
            stage_scatter={"alpha": 0.5},
            stage_line={"color": "black"},
            donor_vector={"color": "orange"},
            selected_donor={"color": "brown"},
            trial_vector={"color": "olive"},
            population_not_in_trial={"color": "pink"},
            donor_not_in_trial={"color": "navy"},
            population_not_maintained={"color": "teal"},
            trial_vector_not_maintained={"color": "gold"},
        ),
    )
    assert not isinstance(plotted, AnimationController)
    assert float(
        _scatter_by_id(plotted.axes[0], "current_population").get_alpha()
    ) == pytest.approx(0.5, abs=5e-8)
    selection_lines = next(
        artist for artist in plotted.axes[0].collections if isinstance(artist, LineCollection)
    )
    np.testing.assert_allclose(selection_lines.get_color()[0], [0.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[1], "donor_vector")),
        matplotlib.colors.to_rgb("orange"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[1], "selected_donor")),
        matplotlib.colors.to_rgb("brown"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[2], "population_not_in_trial")),
        matplotlib.colors.to_rgb("pink"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[2], "donor_not_in_trial")),
        matplotlib.colors.to_rgb("navy"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[3], "population_not_maintained")),
        matplotlib.colors.to_rgb("teal"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[3], "trial_vector_not_maintained")),
        matplotlib.colors.to_rgb("gold"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[3], "trial_vector")),
        matplotlib.colors.to_rgb("olive"),
    )


def test_animation_and_multiple_pairs_use_a_row_per_variable_pair() -> None:
    """Three variables produce three pair rows of four stage panels."""

    result = population_stage_result("differential_evolution", 3)
    controller = plot_population_progress(
        result,
        stage="auto",
        show_contour=False,
        animate=True,
        include_legend=False,
        variable_names=("length", "width", "height"),
        style_options=_styles(),
    )
    assert isinstance(controller, AnimationController)
    assert controller.frame_count == len(result.history)
    artists = controller.set_frame(0)
    assert len(artists) > 0
    assert all(axis.collections for axis in controller.figure.axes if axis.axison)
    assert controller.current_frame == 0
    names = ("length", "width", "height")
    rows = []
    for first, second in ((0, 1), (0, 2), (1, 2)):
        pair_axes = [
            axis
            for axis in controller.figure.axes
            if (axis.get_xlabel(), axis.get_ylabel()) == (names[first], names[second])
        ]
        assert pair_axes
        assert_xy_data(
            pair_axes, "donor_vector", result.history[0].donor_vectors[:, [first, second]]
        )
        positions = [axis.get_subplotspec().rowspan.start for axis in pair_axes]
        assert all(row == positions[0] for row in positions)
        rows.append(positions[0])
    assert len(set(rows)) == len(rows)
    controller.figure.canvas.draw()


def test_stage_artists_show_the_recorded_offspring_and_survivors() -> None:
    """Offspring, mutated, and survivor artists come from the retained trace."""

    result = population_stage_result("genetic_algorithm")
    plotted = plot_population_progress(
        result, stage="genetic_algorithm", show_contour=False, style_options=_styles()
    )
    assert not isinstance(plotted, AnimationController)
    record = result.history[-1]
    current = result.history[-2].population
    is_parent = np.zeros(current.shape[0], dtype=bool)
    is_parent[np.unique(np.asarray(record.parent_indices))] = True
    assert_xy_data((plotted.axes[0],), "selection_parents", current[is_parent])
    assert_xy_data((plotted.axes[2],), "mutation_population_mutated", np.asarray(record.mutated))
    use_new = np.asarray(record.survivor_is_new)
    assert_xy_data((plotted.axes[3],), "selection_population_not_maintained", current[use_new])
    assert_xy_data(
        (plotted.axes[3],), "mutation_population_mutated", np.asarray(record.mutated)[use_new]
    )


def test_genetic_algorithm_style_options_override_every_stage_marker() -> None:
    """Caller style options control each genetic algorithm stage artist."""

    plotted = plot_population_progress(
        population_stage_result("genetic_algorithm"),
        stage="genetic_algorithm",
        show_contour=False,
        style_options=_styles(
            selection_parents={"color": "orange"},
            crossover_offspring={"color": "brown"},
            mutation_population_not_contributing={"color": "pink"},
            mutation_population_mutated={"color": "navy"},
            selection_population_not_maintained={"color": "teal"},
            selection_mutated_not_maintained={"color": "gold"},
        ),
    )
    assert not isinstance(plotted, AnimationController)
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[0], "selection_parents")),
        matplotlib.colors.to_rgb("orange"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[1], "crossover_offspring")),
        matplotlib.colors.to_rgb("brown"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[2], "mutation_population_not_contributing")),
        matplotlib.colors.to_rgb("pink"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[2], "mutation_population_mutated")),
        matplotlib.colors.to_rgb("navy"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[3], "selection_population_not_maintained")),
        matplotlib.colors.to_rgb("teal"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[3], "selection_mutated_not_maintained")),
        matplotlib.colors.to_rgb("gold"),
    )


def test_panel_carries_positions_best_positions_and_velocity_arrows() -> None:
    """One panel per pair shows both swarms, both bests, and the velocities."""

    result = population_stage_result("particle_swarm")
    plotted = plot_population_progress(
        result, stage="particle_swarm", show_contour=False, style_options=_styles()
    )
    assert not isinstance(plotted, AnimationController)
    quivers = [
        artist
        for artist in plotted.axes[0].collections
        if isinstance(artist, Quiver) and artist.get_gid() == "velocities"
    ]
    assert quivers
    record = result.history[-1]
    previous = result.history[-2]
    assert_xy_data(
        (plotted.axes[0],), "individual_best_position", np.asarray(previous.personal_best)
    )
    assert_xy_data(
        (plotted.axes[0],), "global_best_position", np.asarray(previous.point).reshape(1, -1)
    )
    assert_xy_data((plotted.axes[0],), "current_population", np.asarray(previous.population))
    assert_xy_data((plotted.axes[0],), "next_population", np.asarray(record.population))
    actual_arrows = np.vstack(
        [np.column_stack((arrow.get_offsets(), arrow.U, arrow.V)) for arrow in quivers]
    )
    expected_arrows = np.column_stack((previous.population, record.velocities))
    # Keep each origin paired with its displacement. Arrow grouping and row order can vary.
    np.testing.assert_allclose(
        actual_arrows[np.lexsort(actual_arrows.T[::-1])],
        expected_arrows[np.lexsort(expected_arrows.T[::-1])],
        rtol=1e-9,
        atol=1e-12,
    )


def test_subplot_grid_honors_the_requested_rows_and_columns() -> None:
    """``number_of_rows``/``number_of_columns`` control the swarm panel layout."""

    result = population_stage_result("particle_swarm", 4)
    plotted = plot_population_progress(
        result, stage="particle_swarm", show_contour=False, number_of_rows=2, number_of_columns=3
    )
    assert not isinstance(plotted, AnimationController)
    requested_grid = plotted.axes[0].get_subplotspec().get_gridspec()
    assert (requested_grid.nrows, requested_grid.ncols) == (2, 3)
    default_layout = plot_population_progress(
        result, stage="particle_swarm", show_contour=False, style_options=_styles()
    )
    assert not isinstance(default_layout, AnimationController)
    default_grid = default_layout.axes[0].get_subplotspec().get_gridspec()
    assert (default_grid.nrows, default_grid.ncols) == (2, 3)
    single_row = plot_population_progress(
        result, stage="particle_swarm", show_contour=False, number_of_rows=1
    )
    assert not isinstance(single_row, AnimationController)
    row_grid = single_row.axes[0].get_subplotspec().get_gridspec()
    assert (row_grid.nrows, row_grid.ncols) == (1, 6)
    with pytest.raises(ValueError, match="subplot grid"):
        plot_population_progress(
            result,
            stage="particle_swarm",
            show_contour=False,
            number_of_rows=1,
            number_of_columns=2,
        )
    with pytest.raises(TypeError, match="number_of_rows"):
        plot_population_progress(
            result, stage="particle_swarm", show_contour=False, number_of_rows=1.5
        )


def test_first_frame_uses_the_initial_swarm_and_style_overrides_apply() -> None:
    """Frame zero shows the initial population and the initial optimum."""

    result = population_stage_result("particle_swarm")
    controller = plot_population_progress(
        result,
        stage="particle_swarm",
        show_contour=False,
        animate=True,
        style_options=_styles(
            individual_best_position={"color": "orange"},
            global_best_position={"color": "brown"},
            velocities={"color": "red"},
        ),
    )
    assert isinstance(controller, AnimationController)
    controller.set_frame(0)
    axis = controller.figure.axes[0]
    assert_xy_data((axis,), "individual_best_position", np.asarray(result.initial_population))
    assert_xy_data((axis,), "global_best_position", np.asarray(result.initial_point).reshape(1, -1))
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(axis, "individual_best_position")),
        matplotlib.colors.to_rgb("orange"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(axis, "global_best_position")),
        matplotlib.colors.to_rgb("brown"),
    )
    controller.figure.canvas.draw()
