# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check population progress and algorithm stage plots against recorded population data."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.contour import QuadContourSet
from matplotlib.quiver import Quiver
from matplotlib.text import Text
from PIL import Image
from point_plot_assertions import assert_xy_data
from point_plot_fixtures import (
    population_stage_result,
    population_trace_result,
    sparse_gradient_result,
)

from designoptpy.core.arrays import FloatArray
from designoptpy.core.plotting.figures import ItemCount, omission_note
from designoptpy.point import (
    DifferentialEvolutionOptions,
    EvaluationOptions,
    NonlinearConstraints,
    differential_evolution,
    logarithmic_barrier,
)
from designoptpy.point.plotting import (
    AnimationController,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    animate_population,
    objective_landscape,
    plot_population,
    plot_population_progress,
)
from designoptpy.point.problem import Bounds, OptimizationProblem
from designoptpy.point.results import (
    EvaluationCounts,
    OptimizationStatus,
    PopulationIteration,
    PopulationOptimizationResult,
)


def _styles(**overrides: dict[str, str | float]) -> ProgressStyleOptions:
    """Return style options that set each tested series name as its ``gid``."""

    names = (
        "current_population",
        "next_population",
        "donor_vector",
        "selected_donor",
        "trial_vector",
        "target_vector",
        "recombination_donor",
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
    """Return the first scatter artist of the axis with the given ``gid``."""

    return next(artist for artist in _scatters(axis) if artist.get_gid() == identifier)


def _face_color(artist: PathCollection) -> FloatArray:
    """Return the red, green, and blue parts of the first face color of a scatter."""

    return np.asarray(artist.get_facecolor())[0, :3]


def test_default_stage_keeps_the_generic_current_next_projection() -> None:
    """Default population progress draws the previous and next populations."""

    result = population_stage_result("genetic_algorithm")
    names = ("length", "width")
    plotted = plot_population_progress(
        result, show_contour=False, variable_names=names, style_options=_styles(), animate=False
    )
    assert not isinstance(plotted, AnimationController)
    for identifier, expected in (
        ("current_population", result.history[-2].population),
        ("next_population", result.history[-1].population),
    ):
        for first, second in ((0, 1),):
            pair_axes = [
                axis
                for axis in plotted.axes
                if (axis.get_xlabel(), axis.get_ylabel()) == (names[first], names[second])
            ]
            assert_xy_data(pair_axes, identifier, expected[:, [first, second]])


def test_population_progress_shows_each_pair_once_with_style_overrides() -> None:
    """Three variables give one styled panel per unordered pair, lower index across."""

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
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    shown = [(axis.get_xlabel(), axis.get_ylabel()) for axis in plotted.axes]
    assert sorted(shown) == sorted(
        (names[first], names[second]) for first in range(3) for second in range(first + 1, 3)
    )
    for first, first_name in enumerate(names):
        for second, second_name in enumerate(names):
            if first >= second:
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
    # The designs fill less than a third of the bounds [-1, 1], so the axes zoom to them.
    figure = plotted.axes[0].get_figure(root=True)
    assert figure is not None
    assert any("axes zoomed to the designs" in text.get_text() for text in figure.texts)
    for limits in (plotted.axes[0].get_xlim(), plotted.axes[0].get_ylim()):
        assert -1.0 < limits[0] < limits[1] < 1.0


def test_population_progress_selected_variables_show_every_selected_pair() -> None:
    """A variable selection shows each selected pair once, also beyond the default cap."""

    result = population_trace_result(8)
    names = tuple("abcdefgh")
    plotted = plot_population_progress(
        result,
        show_contour=False,
        include_legend=False,
        variable_names=names,
        selected_variables=(0, 3, 7),
        style_options=ProgressStyleOptions(
            current_population={"marker": "o", "color": "magenta", "gid": "current"},
            next_population={"marker": "x", "color": "cyan", "gid": "next"},
        ),
        animate=False,
    )
    assert isinstance(plotted, PlotResult)
    shown = [(axis.get_xlabel(), axis.get_ylabel()) for axis in plotted.axes]
    # Variable 7 (h) lies beyond the default cap of six variables.
    assert shown == [("a", "d"), ("a", "h"), ("d", "h")]
    for axis, columns in zip(plotted.axes, ([0, 3], [0, 7], [3, 7]), strict=True):
        assert_xy_data((axis,), "current", result.history[-2].population[:, columns])
        assert_xy_data((axis,), "next", result.history[-1].population[:, columns])
    assert ", 3 of 8 variables" in plotted.figure.get_suptitle()


def test_population_progress_shows_more_variables_than_the_default_cap_on_request() -> None:
    """Selecting all nine variables shows all 36 pairs without a subset note."""

    plotted = plot_population_progress(
        population_trace_result(9), show_contour=False, selected_variables=range(9), animate=False
    )
    assert isinstance(plotted, PlotResult)
    # Nine variables have 9 * 8 / 2 = 36 unordered pairs.
    assert len(plotted.axes) == 36
    assert "variables" not in plotted.figure.get_suptitle()


@pytest.mark.parametrize(
    ("selection", "stage", "error", "message"),
    [
        ((1,), "none", ValueError, "at least two distinct"),
        ((0, 0), "none", ValueError, "at least two distinct"),
        ((0, 9), "none", ValueError, "at least two distinct"),
        ((True, 1), "none", TypeError, "must contain integers"),
        ((0, 1), "particle_swarm", ValueError, "generic population view only"),
        ((0, 1), "no records", ValueError, "requires retained generation records"),
    ],
)
def test_population_progress_rejects_invalid_variable_selections(
    selection: tuple[int, ...], stage: str, error: type[Exception], message: str
) -> None:
    """Malformed or inapplicable variable selections raise instead of being ignored."""

    if stage == "particle_swarm":
        result = population_stage_result("particle_swarm")
    # Without records, the view falls back to the initial and final populations.
    elif stage == "no records":
        result = replace(population_trace_result(8), history=(), n_iterations=0)
    else:
        result = population_trace_result(8)
    with pytest.raises(error, match=message):
        plot_population_progress(
            result,
            stage="particle_swarm" if stage == "particle_swarm" else "none",
            show_contour=False,
            selected_variables=selection,
        )


def test_population_progress_swapped_selection_keeps_its_contour() -> None:
    """A swapped selection (1, 0) puts variable 1 across and evaluates the contour that way."""

    fixture = population_trace_result(2)
    # The objective depends on variable 0 only, so its contour lines are horizontal when
    # variable 0 runs up.
    result = replace(
        fixture, problem=replace(fixture.problem, objective=lambda points: points[:, 0])
    )
    plotted = plot_population_progress(
        result, selected_variables=(1, 0), contour_resolution=5, animate=False
    )
    assert isinstance(plotted, PlotResult)
    assert len(plotted.axes) == 1
    axis = plotted.axes[0]
    assert (axis.get_xlabel(), axis.get_ylabel()) == ("$x_{2}$", "$x_{1}$")
    (contour,) = [
        item for item in axis.collections if isinstance(item, QuadContourSet) and not item.filled
    ]
    lines = [path.vertices for path in contour.get_paths() if len(path.vertices) > 1]
    assert lines
    for vertices in lines:
        assert np.ptp(vertices[:, 1]) < 1e-12
        assert np.ptp(vertices[:, 0]) > 1.0


def test_population_animation_without_generation_records_is_rejected() -> None:
    """An animation request without retained generation records raises ValueError."""
    result = replace(population_trace_result(2), history=(), n_iterations=0)
    with pytest.raises(ValueError, match="animated population progress requires retained"):
        plot_population_progress(result, show_contour=False, animate=True)


@pytest.mark.parametrize("stage", ["none", "differential_evolution"])
def test_population_progress_rejects_a_landscape_grid_it_cannot_draw(stage: str) -> None:
    """A landscape_grid for a problem of other than two variables raises in every view."""
    grid = objective_landscape(population_trace_result(2), resolution=5)
    result = (
        population_trace_result(3)
        if stage == "none"
        else population_stage_result("differential_evolution", 3)
    )
    with pytest.raises(ValueError, match="landscape_grid requires a two-variable problem"):
        plot_population_progress(result, stage=stage, landscape_grid=grid)


def test_population_observed_limits_enclose_shifted_samples() -> None:
    """Observed-range limits keep populations shifted away from zero on screen."""
    from designoptpy.point.methods.genetic_algorithm import (
        GeneticAlgorithmOptions,
        genetic_algorithm,
    )
    from designoptpy.point.plotting import plot_population_progress

    initial = np.array([[11.0, 12.0], [13.0, 14.0], [15.0, 16.0], [17.0, 18.0]])
    problem = OptimizationProblem(
        lambda points: np.sum(points**2, axis=1), initial, Bounds([10.0, 10.0], [20.0, 20.0])
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(
            max_iterations=1, population_size=4, rng=np.random.default_rng(3)
        ),
    )
    plotted = plot_population_progress(
        result,
        show_contour=False,
        use_design_space_as_axis_limits=False,
        style_options=ProgressStyleOptions(
            current_population={"gid": "current"}, next_population={"gid": "next"}
        ),
        animate=False,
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
    """Sparse population progress draws the starting population stored in each record."""
    base = sparse_gradient_result()
    record = PopulationIteration(
        iteration=6,
        point=np.array([0.0, 0.0]),
        objective_value=0.0,
        # History storage can omit generation 5, so the record carries its own start.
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
        animate=False,
    )
    assert_xy_data((plotted.axes[0],), "controlled-start", [[1.0, 2.0], [3.0, 4.0]])
    empty = replace(result, history=(), n_iterations=0)
    initial = plot_population_progress(
        empty,
        show_contour=False,
        style_options=ProgressStyleOptions(
            current_population={"gid": "controlled-initial"},
            final_population={"gid": "controlled-final"},
        ),
        animate=False,
    )
    assert isinstance(initial, PlotResult)
    assert_xy_data((initial.axes[0],), "controlled-initial", [[2.0, 1.0], [1.0, 2.0]])
    assert_xy_data((initial.axes[0],), "controlled-final", [[0.0, 0.0], [1.0, 1.0]])


@pytest.mark.parametrize("dimension", [1, 2])
def test_population_fallback_styles_identify_both_populations_and_history(dimension: int) -> None:
    """The no-record fallback draws both populations, duplicates included, in caller styles."""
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
        animate=False,
    )
    assert isinstance(plotted, PlotResult)
    # One variable puts the initial population on row 0 and the final one on row 1.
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


def test_population_summary_counts_infinite_barrier_objectives() -> None:
    """A barrier run with only +inf best objectives gets a note that counts both records."""
    problem = OptimizationProblem.from_bounds(
        lambda points: np.sum(points**2, axis=1),
        [0.5, 0.5],
        [0.0, 0.0],
        [1.0, 1.0],
        constraints=NonlinearConstraints(inequality=lambda points: np.ones(points.shape[0])),
    )
    result = differential_evolution(
        problem,
        options=DifferentialEvolutionOptions(
            population_size=6,
            max_iterations=1,
            rng=0,
            constraint_selection="scalar-merit",
            evaluation=EvaluationOptions(
                penalty_constant=1.0, inequality_barrier=logarithmic_barrier
            ),
        ),
    )
    assert np.isposinf(result.objective_history).all()
    plotted = plot_population(result)
    try:
        expected = omission_note([ItemCount.of("records", [True] * result.objective_history.size)])
        assert " ".join(plotted.figure.get_supxlabel().split()) == expected
    finally:
        plt.close(plotted.figure)


def test_simple_population_history_uses_retained_iteration_numbers() -> None:
    """Sparse population history keeps the retained iteration numbers on the axis."""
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
    # Plotting generations 3 and 6 at 1 and 2 would hide the work omitted by retention.
    np.testing.assert_allclose(plot.axes[1].lines[0].get_xdata(), [0, 3, 6], atol=1e-12)


def test_simple_population_animation_uses_finite_observed_unbounded_extents() -> None:
    """Population animation with infinite bounds uses finite limits around all members."""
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
    """The automatic stage draws the proposal data of the recorded algorithm."""

    for result, identifier, attribute, panel in (
        (population_stage_result("differential_evolution"), "donor_vector", "donor_vectors", 1),
        (population_stage_result("genetic_algorithm"), "crossover_offspring", "offspring", 1),
        (population_stage_result("particle_swarm"), "next_population", "population", 0),
    ):
        plotted = plot_population_progress(
            result, stage="auto", show_contour=False, style_options=_styles(), animate=False
        )
        assert not isinstance(plotted, AnimationController)
        expected = np.asarray(getattr(result.history[-1], attribute))
        assert_xy_data((plotted.axes[panel],), identifier, expected)


def test_invalid_stage_requests_are_rejected() -> None:
    """Unknown stages, mismatched traces, and unsupported stage layouts raise errors."""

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


def test_single_column_stage_figure_has_print_width_and_text_size() -> None:
    """A one-column stage figure is 3.4 inches wide with 8-point text; bad layouts raise."""

    result = population_stage_result("differential_evolution")
    plotted = plot_population_progress(
        result, stage="differential_evolution", column="single", animate=False
    )
    assert not isinstance(plotted, AnimationController)
    assert plotted.figure.get_figwidth() == pytest.approx(3.4)
    # The upper row of a pair hides its x tick labels; the lower row shows them.
    tick_label = plotted.axes[2].get_xticklabels()[0]
    # Tick labels take the base text size of the figure style.
    assert tick_label.get_fontsize() == pytest.approx(8.0)
    with pytest.raises(ValueError, match="column"):
        plot_population_progress(result, stage="differential_evolution", column="half")  # type: ignore[arg-type]
    # One row of all pairs is wider than two columns, so its panels would collapse.
    swarm = population_stage_result("particle_swarm", 6)
    with pytest.raises(ValueError, match="at most two columns"):
        plot_population_progress(swarm, stage="particle_swarm", column="single", number_of_rows=1)


def test_static_stage_plot_saves_through_plot_options() -> None:
    """A static stage plot saves a readable image through plot options and closes."""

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
    """Differential evolution panels draw the recorded donors, targets, trials, and acceptance."""

    result = population_stage_result("differential_evolution")
    plotted = plot_population_progress(
        result,
        stage="differential_evolution",
        show_contour=False,
        style_options=_styles(),
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    record = result.history[-1]
    current = result.history[-2].population
    donors = np.asarray(record.donor_vectors)
    trials = np.asarray(record.trial_vectors)
    assert_xy_data((plotted.axes[1],), "donor_vector", donors)
    assert_xy_data((plotted.axes[2],), "target_vector", current)
    assert_xy_data((plotted.axes[2],), "recombination_donor", donors)
    assert_xy_data((plotted.axes[2],), "trial_vector", trials)
    assert any(
        "Trial $x_1$ from donor, $x_2$ from target" in t.get_text() for t in plotted.figure.texts
    )
    assert any(t.get_text() == "donor" for t in plotted.axes[2].texts)
    # Binomial crossover mixes coordinates, so each recorded trial joins its target.
    recombination_lines = next(
        artist for artist in plotted.axes[2].collections if isinstance(artist, LineCollection)
    ).get_segments()
    assert len(recombination_lines) == current.shape[0]
    for row, segment in enumerate(recombination_lines):
        np.testing.assert_allclose(segment, np.vstack((current[row], trials[row])), atol=1e-12)
    accepted = np.asarray(record.accepted)
    assert_xy_data((plotted.axes[3],), "population_not_maintained", current[accepted])
    assert_xy_data((plotted.axes[3],), "trial_vector_not_maintained", trials[~accepted])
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


def test_stage_labels_count_separate_stacks_and_keep_their_own_decisions() -> None:
    """Two crowded positions must each show the decisions at that location."""
    result = population_stage_result("genetic_algorithm")
    record = result.history[-1]
    current = np.repeat([[-0.7, 0.6], [0.7, -0.6]], 3, axis=0)
    record = replace(record, starting_population=current, survivor_is_new=np.ones(6, dtype=bool))
    plotted = plot_population_progress(
        replace(result, history=(record,), initial_population=current),
        stage="genetic_algorithm",
        show_contour=False,
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    for axis, expected in (
        (plotted.axes[0], "3 members here"),
        (plotted.axes[3], "3 discarded here"),
    ):
        counts = [
            " ".join(text.get_text().split())
            for text in axis.texts
            if text.get_visible() and text.get_gid() == "stage-stack-note"
        ]
        assert counts == [expected, expected]


def test_differential_evolution_faded_donor_keeps_the_caller_donor_hue() -> None:
    """A caller donor color given as ``c`` draws; the faded recombination donor keeps its hue."""

    plotted = plot_population_progress(
        population_stage_result("differential_evolution"),
        stage="differential_evolution",
        show_contour=False,
        style_options=_styles(donor_vector={"c": "red"}),
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    faded = _scatter_by_id(plotted.axes[2], "recombination_donor").get_facecolor()[0]
    np.testing.assert_allclose(faded, [1.0, 0.0, 0.0, 0.45])


def test_differential_evolution_style_options_override_every_stage_marker() -> None:
    """Caller style options reach every differential evolution stage artist."""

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
            target_vector={"color": "pink"},
            recombination_donor={"color": "navy"},
            population_not_maintained={"color": "teal"},
            trial_vector_not_maintained={"color": "gold"},
        ),
        animate=False,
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
        _face_color(_scatter_by_id(plotted.axes[2], "target_vector")),
        matplotlib.colors.to_rgb("pink"),
    )
    np.testing.assert_allclose(
        _face_color(_scatter_by_id(plotted.axes[2], "recombination_donor")),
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
    """A multi-pair stage animation gives each variable pair its own row of panels."""

    result = population_stage_result("differential_evolution", 3)
    controller = plot_population_progress(
        result,
        stage="auto",
        show_contour=False,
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
    """Genetic algorithm panels draw the recorded parents, mutated members, and survivors."""

    result = population_stage_result("genetic_algorithm")
    plotted = plot_population_progress(
        result,
        stage="genetic_algorithm",
        show_contour=False,
        style_options=_styles(),
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    record = result.history[-1]
    current = result.history[-2].population
    is_parent = np.zeros(current.shape[0], dtype=bool)
    is_parent[np.unique(np.asarray(record.parent_indices))] = True
    assert_xy_data((plotted.axes[0],), "selection_parents", current[is_parent])
    assert_xy_data((plotted.axes[2],), "mutation_population_mutated", np.asarray(record.mutated))
    # The survivor mask selects the removed members and the mutated members that replace them.
    use_new = np.asarray(record.survivor_is_new)
    assert_xy_data((plotted.axes[3],), "selection_population_not_maintained", current[use_new])
    assert_xy_data(
        (plotted.axes[3],), "mutation_population_mutated", np.asarray(record.mutated)[use_new]
    )


def test_genetic_stage_plot_without_parent_couples_draws_no_parent_lines() -> None:
    """A genetic generation without parent couples draws four stage axes and no parent lines."""
    from designoptpy.point.methods.genetic_algorithm import (
        GeneticAlgorithmOptions,
        genetic_algorithm,
    )

    problem = OptimizationProblem(
        lambda points: np.sum(points**2, axis=1),
        np.array([[0.8, 0.7]]),
        Bounds([0.0, 0.0], [1.0, 1.0]),
    )
    result = genetic_algorithm(
        problem, options=GeneticAlgorithmOptions(population_size=1, max_iterations=1, rng=7)
    )
    record = result.history[-1]
    # One member cannot form a couple, so the parent indices have shape (0, 2).
    assert np.asarray(record.parent_indices).shape == (0, 2)
    plotted = plot_population_progress(
        result,
        stage="genetic_algorithm",
        show_contour=False,
        style_options=_styles(),
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    assert len(plotted.axes) == 4
    for axis in plotted.axes[:2]:
        for lines in axis.collections:
            if isinstance(lines, LineCollection):
                assert lines.get_segments() == []
    assert_xy_data((plotted.axes[2],), "mutation_population_mutated", np.asarray(record.mutated))


def test_genetic_stage_names_do_not_cover_the_highlighted_links() -> None:
    """A crossover child name in a panel corner stays off the highlighted parent link."""
    from matplotlib.text import Text

    from designoptpy.point.methods.genetic_algorithm import (
        GeneticAlgorithmOptions,
        genetic_algorithm,
    )

    # The Himmelblau run of population_progress_views: the ring of child 2 sits in the
    # lower-right corner of the crossover panel, beside the black link to its parent.
    problem = OptimizationProblem(
        lambda points: (
            (points[:, 0] ** 2 + points[:, 1] - 11.0) ** 2
            + (points[:, 0] + points[:, 1] ** 2 - 7.0) ** 2
        ),
        np.empty((0, 2)),
        Bounds([-4.0, -4.0], [4.0, 4.0]),
    )
    result = genetic_algorithm(
        problem,
        options=GeneticAlgorithmOptions(max_iterations=12, population_size=8, rng=5),
        convergence_function=lambda state: False,
    )
    plotted = plot_population_progress(result, stage="genetic_algorithm", animate=False)
    assert not isinstance(plotted, AnimationController)
    try:
        figure = plotted.figure
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()  # type: ignore[attr-defined]
        crossover = plotted.axes[1]
        paths = [
            crossover.transData.transform(np.asarray(segment, dtype=np.float64))
            for lines in crossover.collections
            if isinstance(lines, LineCollection) and lines.get_gid() == "stage-highlight"
            for segment in lines.get_segments()
        ]
        # 200 points along each straight part of each link.
        samples = np.vstack(
            [
                start + np.linspace(0.0, 1.0, 200)[:, None] * (stop - start)
                for path in paths
                for start, stop in pairwise(path)
            ]
        )
        names = [
            text
            for text in crossover.texts
            if text.get_visible() and text.get_text().startswith("child")
        ]
        assert names
        for name in names:
            extent = Text.get_window_extent(name, renderer)
            assert not np.any(
                (samples[:, 0] >= extent.x0)
                & (samples[:, 0] <= extent.x1)
                & (samples[:, 1] >= extent.y0)
                & (samples[:, 1] <= extent.y1)
            ), name.get_text()
    finally:
        plt.close(plotted.figure)


def test_genetic_algorithm_style_options_override_every_stage_marker() -> None:
    """Caller style options reach every genetic algorithm stage artist."""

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
        animate=False,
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
    """A swarm panel draws both swarms, both bests, and each velocity from its origin."""

    result = population_stage_result("particle_swarm")
    plotted = plot_population_progress(
        result, stage="particle_swarm", show_contour=False, style_options=_styles(), animate=False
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
    """Swarm panel grids honor the requested rows and columns and reject too small a grid."""

    result = population_stage_result("particle_swarm", 4)
    plotted = plot_population_progress(
        result,
        stage="particle_swarm",
        show_contour=False,
        number_of_rows=2,
        number_of_columns=3,
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    requested_grid = plotted.axes[0].get_subplotspec().get_gridspec()
    assert (requested_grid.nrows, requested_grid.ncols) == (2, 3)
    default_layout = plot_population_progress(
        result, stage="particle_swarm", show_contour=False, style_options=_styles(), animate=False
    )
    assert not isinstance(default_layout, AnimationController)
    default_grid = default_layout.axes[0].get_subplotspec().get_gridspec()
    assert (default_grid.nrows, default_grid.ncols) == (3, 2)
    single_row = plot_population_progress(
        result, stage="particle_swarm", show_contour=False, number_of_rows=1, animate=False
    )
    assert not isinstance(single_row, AnimationController)
    row_grid = single_row.axes[0].get_subplotspec().get_gridspec()
    assert (row_grid.nrows, row_grid.ncols) == (1, 6)
    # Four variables give six pairs, which a 1-by-2 grid cannot hold.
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
    """Swarm frame zero shows the initial personal and global bests in caller styles."""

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
    # Before any update, each personal best is the initial position.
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


def test_stage_selected_pair_uses_two_by_two_stage_grid() -> None:
    """One selected pair gives a two-by-two stage grid; the generic view rejects pairs."""
    result = population_stage_result("differential_evolution", 3)
    plotted = plot_population_progress(
        result,
        stage="differential_evolution",
        show_contour=False,
        variable_names=("a", "b", "c"),
        selected_pairs=[(0, 2)],
        animate=False,
    )
    assert not isinstance(plotted, AnimationController)
    assert len(plotted.axes) == 4
    assert {(axis.get_xlabel(), axis.get_ylabel()) for axis in plotted.axes} == {("a", "c")}
    rows = {round(axis.get_position().y0, 6) for axis in plotted.axes}
    columns = {round(axis.get_position().x0, 6) for axis in plotted.axes}
    assert len(rows) == 2 and len(columns) == 2
    plt.close(plotted.figure)
    with pytest.raises(ValueError, match="selected_pairs"):
        plot_population_progress(result, show_contour=False, selected_pairs=[(0, 1)])
    with pytest.raises(ValueError, match="selected_pairs"):
        plot_population_progress(
            result, stage="differential_evolution", show_contour=False, selected_pairs=[(1, 1)]
        )


@pytest.mark.parametrize(
    "selected_pairs",
    # int(0.7) is 0 and int(True) is 1, so truncation would select the valid pairs
    # (0, 1) and (1, 2). (True, 1) would not detect it: (1, 1) is rejected as equal.
    [[(0.7, 1)], [(True, 2)], [(0, 1, 2)], [(0,)], []],
    ids=["float", "boolean", "three-entries", "one-entry", "empty"],
)
def test_stage_pair_selection_rejects_non_integer_coordinates(
    selected_pairs: list[tuple[float | int, ...]],
) -> None:
    """A stage pair selection rejects non-integer, wrong-length, and empty pairs."""
    result = population_stage_result("differential_evolution", 3)
    # The check runs before the figure exists, so no figure stays open.
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="selected_pairs"):
        plot_population_progress(
            result,
            stage="differential_evolution",
            show_contour=False,
            selected_pairs=selected_pairs,  # type: ignore[arg-type]
        )
    assert set(plt.get_fignums()) == before


def test_stage_label_moves_off_markers_links_and_other_labels() -> None:
    """A stage label takes a free position: no marker, link, or other label under its text."""
    from designoptpy.point.plotting.stages import _Obstacles, _place_labels

    figure, axis = plt.subplots(figsize=(3.0, 3.0))
    try:
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        figure.canvas.draw()
        # Markers fill the right half and a link crosses the lower left; the upper left is free.
        grid = [[x, y] for x in np.linspace(0.55, 0.95, 9) for y in np.linspace(0.05, 0.95, 19)]
        centers = axis.transData.transform(np.array(grid))
        marks = np.column_stack((centers, np.full(centers.shape[0], 3.0 * figure.dpi / 72.0)))
        lines = axis.transData.transform(
            np.column_stack((np.linspace(0.0, 0.5, 60), np.full(60, 0.3)))
        )
        notes = [
            axis.annotate(text, xy=(0.5, y), xytext=(0.0, 0.0), textcoords="offset points")
            for text, y in (("member 1", 0.5), ("member 2", 0.55))
        ]
        obstacles = _Obstacles(marks, np.empty((0, 3)), lines, np.empty((0, 2)))
        failed = _place_labels(notes, obstacles, (6.0, 10.0, 15.0, 22.0))
        renderer = figure.canvas.get_renderer()
        boxes = [note.get_window_extent(renderer) for note in notes]
        assert failed == []
        assert not boxes[0].overlaps(boxes[1])
        for box in boxes:
            for points in (centers, lines):
                assert not any(box.contains(x, y) for x, y in points)
    finally:
        plt.close(figure)


def test_stage_label_leader_does_not_cross_a_link_inside_the_ring() -> None:
    """A drawn leader does not cross a highlight link that passes its point inside the ring."""
    from designoptpy.point.plotting.stages import _Obstacles, _place_labels

    figure, axis = plt.subplots(figsize=(3.0, 3.0))
    try:
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        figure.canvas.draw()
        point = axis.transData.transform((0.5, 0.5))
        # A ring of 10 pixels around the point; a vertical link 5 pixels right of the point.
        rings = np.array([[point[0], point[1], 10.0]])
        link = np.array([[point[0] + 5.0, point[1] + 200.0], [point[0] + 5.0, point[1] - 200.0]])
        lines = np.column_stack(
            (np.full(200, link[0, 0]), np.linspace(link[1, 1], link[0, 1], 200))
        )
        note = axis.annotate(
            "member 1",
            xy=(0.5, 0.5),
            xytext=(0.0, 0.0),
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "shrinkA": 1.0},
        )
        obstacles = _Obstacles(np.empty((0, 3)), rings, lines, np.empty((0, 2)), link.reshape(1, 4))
        assert _place_labels([note], obstacles, (6.0, 10.0, 15.0, 22.0)) == []
        box = Text.get_window_extent(note, figure.canvas.get_renderer())
        assert box.x1 < point[0]
    finally:
        plt.close(figure)


def test_moved_ring_names_follow_the_role_word_of_the_legend_entry() -> None:
    """Moved ring names follow the role word of their legend entry."""
    from designoptpy.point.plotting.stages import _named_entry

    assert _named_entry("competing members", "members 1, 2") == "competing members 1, 2"
    assert (
        _named_entry("candidates of the highlighted couple", "candidates 1, 2")
        == "candidates 1, 2 of the highlighted couple"
    )


def test_zoom_window_crossed_by_a_level_line_keeps_the_contour_note() -> None:
    """A level line that crosses a zoom window with no band vertex inside it still counts."""
    from designoptpy.point.plotting.population import _note_single_band
    from designoptpy.point.plotting.stages import _FOOTNOTE_LINES

    figure, axis = plt.subplots()
    try:
        grid = np.linspace(0.0, 1.0, 3)
        across, up = np.meshgrid(grid, grid)
        axis.contourf(across, up, across, levels=[0.0, 0.5, 1.0])
        axis.set_xlim(0.45, 0.55)
        axis.set_ylim(0.6, 0.9)
        _FOOTNOTE_LINES[figure] = ("shaded bands: objective", "")
        _note_single_band(figure, [axis])
        assert _FOOTNOTE_LINES[figure] == ("shaded bands: objective", "")
    finally:
        plt.close(figure)
