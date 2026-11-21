# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check population progress and algorithm stage plots against recorded population evidence.

Literal traces distinguish donors, trials, offspring, survivors, and swarm velocities.
Caller-supplied artist identifiers expose the public coordinate data of each stage series.
Sparse traces keep their own starting populations and retained iteration numbers.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.contour import QuadContourSet
from matplotlib.quiver import Quiver
from PIL import Image
from point_plot_assertions import assert_xy_data
from point_plot_fixtures import (
    population_stage_result,
    population_trace_result,
    sparse_gradient_result,
)

from designoptpy.core.arrays import FloatArray
from designoptpy.point.plotting import (
    AnimationController,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    animate_population,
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
    """Tag the tested series through caller-controlled Matplotlib style options.

    Parameters
    ----------
    overrides : dict[str, str | float]
        Per-series Matplotlib style mappings merged over the fixture's artist identifiers.

    Returns
    -------
    ProgressStyleOptions
        Style record whose tested semantic series carry their own artist identifiers.

    Notes
    -----
    Caller identifiers locate semantic series independently of artist creation order. Per-
    series overrides preserve unspecified defaults.
    """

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
    """Return every scatter artist of one axis in creation order.

    Parameters
    ----------
    axis : plt.Axes
        Matplotlib axes containing the artists or projection inspected by this helper.

    Returns
    -------
    tuple[PathCollection, ...]
        Scatter artists in axes creation order; the tuple is empty when no scatters exist.

    Notes
    -----
    Only public scatter collections are returned; lines and other collection types are
    excluded.
    """

    return tuple(artist for artist in axis.collections if isinstance(artist, PathCollection))


def _scatter_by_id(axis: plt.Axes, identifier: str) -> PathCollection:
    """Return the scatter artist for one semantic stage series.

    Parameters
    ----------
    axis : plt.Axes
        Matplotlib axes containing the artists or projection inspected by this helper.
    identifier : str
        Artist identifier to match exactly with ``get_gid()``.

    Returns
    -------
    PathCollection
        First scatter artist carrying the requested identifier; a missing match raises
        StopIteration.

    Notes
    -----
    The caller supplies an identifier unique within the inspected axes; a missing scatter
    raises StopIteration.
    """

    return next(artist for artist in _scatters(axis) if artist.get_gid() == identifier)


def _face_color(artist: PathCollection) -> FloatArray:
    """Return red, green, and blue components from the scatter artist's first face color.

    Parameters
    ----------
    artist : PathCollection
        Scatter collection with at least one face color to inspect.

    Returns
    -------
    FloatArray
        Three floating-point red, green, and blue color components from the first face
        color.

    Notes
    -----
    The controlled scatter has at least one face color. The fourth color component, opacity,
    is deliberately excluded.
    """

    return np.asarray(artist.get_facecolor())[0, :3]


def test_default_stage_keeps_the_generic_current_next_projection() -> None:
    """Generic progress displays the previous and next populations.

    Regression: Default population progress must preserve the previous and next population
    projections.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Two variables give one panel with the first variable across; it projects the stored
    members with the requested variable labels.
    """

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
        for first, second in ((0, 1),):
            pair_axes = [
                axis
                for axis in plotted.axes
                if (axis.get_xlabel(), axis.get_ylabel()) == (names[first], names[second])
            ]
            assert_xy_data(pair_axes, identifier, expected[:, [first, second]])


def test_population_progress_shows_each_pair_once_with_style_overrides() -> None:
    """Three variables produce three current/next-population projections, one per pair.

    Regression: Three-variable population progress must show every unordered pair exactly once,
    with the lower-numbered variable across, and preserve styled data.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The lower triangle of the scatterplot matrix holds each pair once; a swapped panel would
    repeat the same designs.
    """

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
    # The bounds [-1, 1] are shown with a 3 % display margin on each side.
    np.testing.assert_allclose(plotted.axes[0].get_xlim(), [-1.06, 1.06])
    np.testing.assert_allclose(plotted.axes[0].get_ylim(), [-1.06, 1.06])


def test_population_progress_selected_variables_show_every_selected_pair() -> None:
    """A variable selection shows each selected pair once, also beyond the default cap.

    Regression: the generic view could not show variables beyond the matrix cap.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The selection (0, 3, 7) of eight variables gives the lower triangle of a two-by-two
    matrix: (0, 3), (0, 7), and (3, 7), each with the first selected variable across. Variable 7
    lies beyond the default cap of six. The last frame starts from the population of the
    preceding record and produces the population of the last record.
    """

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
    )
    assert isinstance(plotted, PlotResult)
    shown = [(axis.get_xlabel(), axis.get_ylabel()) for axis in plotted.axes]
    assert shown == [("a", "d"), ("a", "h"), ("d", "h")]
    for axis, columns in zip(plotted.axes, ([0, 3], [0, 7], [3, 7]), strict=True):
        assert_xy_data((axis,), "current", result.history[-2].population[:, columns])
        assert_xy_data((axis,), "next", result.history[-1].population[:, columns])
    assert ", 3 of 8 variables" in plotted.figure.get_suptitle()


def test_population_progress_shows_more_variables_than_the_default_cap_on_request() -> None:
    """Selecting all nine variables shows all 36 pairs without a truncation note.

    Regression: a fixed cap without override.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Nine variables have ``9 * 8 / 2 = 36`` unordered pairs. Every variable is shown, so the
    title names no subset.
    """

    plotted = plot_population_progress(
        population_trace_result(9), show_contour=False, selected_variables=range(9)
    )
    assert isinstance(plotted, PlotResult)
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
    """Malformed or inapplicable variable selections raise the documented errors.

    Regression: a malformed or ignored selection.

    Parameters
    ----------
    selection : tuple[int, ...]
        Requested variable indices. Cases: one index, a repeated index, an index equal to the
        dimension, a Boolean entry, and two valid indices for views that would ignore them.
    stage : str
        ``"none"`` (generic view of an eight-variable result), ``"particle_swarm"`` (a
        two-variable particle-swarm trace), or ``"no records"`` (the eight-variable result
        without generation records, which falls back to the initial and final populations).
    error : type[Exception]
        Expected exception class.
    message : str
        Expected part of the error message.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The selection is checked before any drawing. Only the generic view with generation
    records shows a variable matrix, so the other views reject a selection instead of ignoring
    it.
    """

    if stage == "particle_swarm":
        result = population_stage_result("particle_swarm")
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
    """A two-variable selection (1, 0) puts variable 1 across and keeps the objective contour.

    Regression: the contour of a swapped two-variable panel dropped silently by the
    ``(row, column)`` cache key.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The panel evaluates the grid of its own orientation, so the contour lines lie on the
    panel axes: x is variable 1 and y is variable 0. The quadratic objective is symmetric,
    so any orientation error would show only in the labels; the test therefore checks both
    the labels and the presence of the contour set.
    """

    plotted = plot_population_progress(
        population_trace_result(2), selected_variables=(1, 0), contour_resolution=5
    )
    assert isinstance(plotted, PlotResult)
    assert len(plotted.axes) == 1
    axis = plotted.axes[0]
    assert (axis.get_xlabel(), axis.get_ylabel()) == ("$x_{2}$", "$x_{1}$")
    assert any(isinstance(item, QuadContourSet) for item in axis.collections)


def test_population_observed_limits_enclose_shifted_samples() -> None:
    """Observed-range population plots keep their nonzero samples on screen.

    Regression: Observed-range limits must not hide populations shifted away from zero.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Finite plotted offsets must lie within the observed horizontal and vertical limits.
    """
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

    Regression: Sparse population progress must use each record's explicit starting population.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    History storage can omit the preceding generation, so the record carries its own
    starting population.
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
    assert_xy_data((plotted.axes[0],), "controlled-start", [[1.0, 2.0], [3.0, 4.0]])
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

    Regression: Fallback plotting must not merge initial and final populations or lose duplicate
    members.

    Parameters
    ----------
    dimension : int
        Positive design width selected by the test or controlled result fixture. Cases:
        ``1``, ``2``.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    One-variable plots separate initial and final populations onto rows zero and one.
    Higher-dimensional plots project the first two coordinates. The no-record progress
    fallback keeps styles attached to these distinct algorithm stages.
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
    """Sparse population traces keep their true iteration spacing on the axis.

    Regression: Sparse population history must retain true iteration coordinates.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The trace stores generations three and six. Plotting them at one and two would hide the
    work omitted by retention.
    """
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
    """Missing bounds display all recorded populations within finite axes.

    Regression: Unbounded population animation must derive finite limits containing all
    observations.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Finite recorded members provide display limits when design-space bounds are infinite.
    """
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
    """Automatic stages display the algorithm's recorded proposal data.

    Regression: Automatic stage selection must not render the wrong algorithm's proposal data.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The recorded algorithm determines whether donors, offspring, or the next swarm supply
    the stage series.
    """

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
    """Unknown stages and mismatched traces raise informative errors.

    Regression: Unknown stages, mismatched traces, and invalid stage layouts must fail clearly.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A stage renderer requires matching population evidence and a supported panel layout.
    """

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
    """A one-column stage figure is 3.4 inches wide with 9-point text.

    Regression: ``column="single"`` must draw the stage figure at the width of one column of
    a two-column paper, with text that keeps 9 points in print. An unknown column, and a
    particle-swarm grid wider than two columns at one column (its panels collapsed to almost
    nothing), must fail clearly.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Tick labels take the base text size of the figure style.
    """

    result = population_stage_result("differential_evolution")
    plotted = plot_population_progress(result, stage="differential_evolution", column="single")
    assert not isinstance(plotted, AnimationController)
    assert plotted.figure.get_figwidth() == pytest.approx(3.4)
    tick_label = plotted.axes[0].get_xticklabels()[0]
    assert tick_label.get_fontsize() == pytest.approx(9.0)
    with pytest.raises(ValueError, match="column"):
        plot_population_progress(result, stage="differential_evolution", column="half")  # type: ignore[arg-type]
    swarm = population_stage_result("particle_swarm", 6)
    with pytest.raises(ValueError, match="at most two columns"):
        plot_population_progress(swarm, stage="particle_swarm", column="single", number_of_rows=1)


def test_static_stage_plot_saves_through_plot_options() -> None:
    """The stage drawing routine reuses the shared save and close policy.

    Regression: Static stage export must save readable media and honor the figure-close policy.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A completed PNG contains nonempty image geometry and its source figure closes after
    saving.
    """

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
    """Donor vectors, targets, and recorded trial vectors come from the retained trace.

    Regression: Differential stage plots must not swap donors, trials, targets, or accepted-member
    evidence.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Binomial crossover mixes target and donor per coordinate, so the recombination panel
    draws the recorded trials themselves, joined to their targets, instead of a whole-row
    split.
    """

    result = population_stage_result("differential_evolution")
    plotted = plot_population_progress(
        result, stage="differential_evolution", show_contour=False, style_options=_styles()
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


def test_differential_evolution_style_options_override_every_stage_marker() -> None:
    """Caller style options control each differential evolution stage artist.

    Regression: Differential stage styles must reach every matching marker and line series.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Artist identifiers locate each semantic series while native Matplotlib properties expose
    the requested colors and opacity.
    """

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
    """Three variables produce three pair rows of four stage panels.

    Regression: Multi-pair stage animations must give each variable pair its own panel row.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Three variables have three unordered pairs, each requiring the four differential-
    evolution stage panels.
    """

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
    """Offspring, mutated, and survivor artists come from the retained trace.

    Regression: Genetic stage plots must retain the recorded parent, mutation, and survivor masks.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    The survivor mask selects which old members are removed and which mutated members
    replace them.
    """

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


def test_genetic_stage_plot_without_parent_couples_draws_no_parent_lines() -> None:
    """A genetic generation without a complete parent couple still gets its four stage axes.

    Regression: Genetic stage plots must not fail when a valid run records zero parent couples,
    for example a population of one member.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A population of one member cannot form a couple, so the solver records parent indices of
    shape (0, 2). The selection and crossover axes then hold no connector segments. The
    mutation axis still shows the recorded mutated row.
    """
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
    assert np.asarray(record.parent_indices).shape == (0, 2)
    plotted = plot_population_progress(
        result, stage="genetic_algorithm", show_contour=False, style_options=_styles()
    )
    assert not isinstance(plotted, AnimationController)
    assert len(plotted.axes) == 4
    for axis in plotted.axes[:2]:
        for lines in axis.collections:
            if isinstance(lines, LineCollection):
                assert lines.get_segments() == []
    assert_xy_data((plotted.axes[2],), "mutation_population_mutated", np.asarray(record.mutated))


def test_genetic_algorithm_style_options_override_every_stage_marker() -> None:
    """Caller style options control each genetic algorithm stage artist.

    Regression: Genetic stage styles must reach every parent, offspring, mutation, and survivor
    series.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Caller colors apply to the semantic marker series identified by their supplied
    identifiers.
    """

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
    """One panel per pair shows both swarms, both bests, and the velocities.

    Regression: Swarm panels must keep velocity origins paired with recorded displacements.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    An arrow represents one previous position plus its displacement; regrouping arrows
    cannot change those pairings.
    """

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
    """``number_of_rows``/``number_of_columns`` control the swarm panel layout.

    Regression: Swarm subplot policies must honor the requested grid and reject insufficient space.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Four variables give six unordered pairs, so a one-by-two grid cannot hold all pair
    panels.
    """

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
    """Frame zero shows the initial population and the initial optimum.

    Regression: Swarm frame zero must show initial personal and global bests with caller styles.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    Before any update, each particle's personal best is its initial position and the
    incumbent is the initial best.
    """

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


def test_stage_selected_pair_uses_two_by_two_stage_grid() -> None:
    """One selected coordinate pair gives the four stages a two-by-two grid of that pair.

    Regression: ``selected_pairs`` must choose the shown coordinates of a stage figure, place
    the four stages of one pair in a two-by-two grid, and be rejected by the generic view.

    No explicit inputs.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    A three-variable result has three pairs; selecting (0, 2) shows variables 1 and 3 only.
    """
    result = population_stage_result("differential_evolution", 3)
    plotted = plot_population_progress(
        result,
        stage="differential_evolution",
        show_contour=False,
        variable_names=("a", "b", "c"),
        selected_pairs=[(0, 2)],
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
    [[(0.7, 1)], [(True, 2)], [(0, 1, 2)], [(0,)], []],
    ids=["float", "boolean", "three-entries", "one-entry", "empty"],
)
def test_stage_pair_selection_rejects_non_integer_coordinates(
    selected_pairs: list[tuple[float | int, ...]],
) -> None:
    """A stage figure rejects a selection that is not a list of integer coordinate pairs.

    Regression: a float or Boolean coordinate was truncated with ``int``, so another pair was
    drawn silently, and a pair of the wrong length raised an unpacking error that did not
    name the option.

    Parameters
    ----------
    selected_pairs : list[tuple[float | int, ...]]
        Invalid selection for a three-variable differential-evolution result.

    Returns
    -------
    None
        No return value. Assertions raise if the documented behavior changes.

    Notes
    -----
    ``int(0.7)`` is 0 and ``int(True)`` is 1, so the first two cases would select the valid
    pairs ``(0, 1)`` and ``(1, 2)``. ``(True, 1)`` would not detect the defect, because the
    truncated pair ``(1, 1)`` is already rejected as equal. The check runs before the figure
    is created, so no figure stays open.
    """
    result = population_stage_result("differential_evolution", 3)
    before = set(plt.get_fignums())
    with pytest.raises(ValueError, match="selected_pairs"):
        plot_population_progress(
            result,
            stage="differential_evolution",
            show_contour=False,
            selected_pairs=selected_pairs,  # type: ignore[arg-type]
        )
    assert set(plt.get_fignums()) == before
