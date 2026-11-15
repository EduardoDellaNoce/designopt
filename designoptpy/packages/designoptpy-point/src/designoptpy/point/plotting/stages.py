# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the recorded stages of population optimization algorithms.

Differential evolution panels show donors, trials, and survivors.
Genetic algorithm panels show parents, offspring, mutation, and survivor selection.
Particle swarm panels show positions, personal and global best positions, and velocities.
The shared layout projects retained algorithm evidence onto pairs of design coordinates.
``plot_population_progress`` selects these panels with its ``stage`` option.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from designoptpy.point.methods.differential_evolution import DifferentialEvolutionIteration
from designoptpy.point.methods.genetic_algorithm import GeneticIteration
from designoptpy.point.methods.particle_swarm import ParticleSwarmIteration
from designoptpy.point.results import PopulationIteration, PopulationOptimizationResult

from .base import (
    PopulationStage,
    ProgressStyleOptions,
    _artist_options,
    _objective_grid,
    _plot_contour,
    _population_start,
    _set_design_axis_limits,
    _set_grid,
)

type FrameUpdate = Callable[[int], tuple[Artist, ...]]

_STAGE_TITLES: Mapping[str, tuple[str, ...]] = {
    "differential_evolution": (
        "Mutation Selection",
        "Donor Vector Computation",
        "Recombination",
        "Selection",
    ),
    "genetic_algorithm": (
        "Selection of Parents",
        "Crossover Step",
        "Mutation Step",
        "Selection of Next Generation",
    ),
    "particle_swarm": (),
}


_STAGE_GRAY: tuple[float, float, float] = (0.5, 0.5, 0.5)


_STAGE_LIGHT_GRAY: tuple[float, float, float] = (0.8, 0.8, 0.8)


def _resolve_population_stage(
    stage: PopulationStage, frames: Sequence[PopulationIteration]
) -> PopulationStage:
    """Validate a stage request and resolve ``'auto'`` from the recorded trace.

    The function uses the first retained record to choose an automatic stage drawing routine.
    An explicit algorithm stage requires the corresponding record type.

    Parameters
    ----------
    stage : PopulationStage
        ``"auto"``, ``"none"``, ``"differential_evolution"``, ``"genetic_algorithm"``, or
        ``"particle_swarm"``.
    frames : Sequence[PopulationIteration]
        Nonempty retained generation records.

    Returns
    -------
    PopulationStage
        Resolved stage; ``"auto"`` becomes the stage of the record type, or ``"none"``.

    Raises
    ------
    ValueError
        The stage name is not supported.
    TypeError
        An explicit stage does not match the record type.
    """
    supported = {
        "auto",
        "none",
        "differential_evolution",
        "genetic_algorithm",
        "particle_swarm",
    }
    if stage not in supported:
        raise ValueError(f"stage must be one of {sorted(supported)}.")
    record = frames[0]
    if stage == "auto":
        if isinstance(record, DifferentialEvolutionIteration):
            return "differential_evolution"
        if isinstance(record, GeneticIteration):
            return "genetic_algorithm"
        if isinstance(record, ParticleSwarmIteration):
            return "particle_swarm"
        return "none"
    expected = {
        "differential_evolution": DifferentialEvolutionIteration,
        "genetic_algorithm": GeneticIteration,
        "particle_swarm": ParticleSwarmIteration,
    }
    if stage != "none" and not isinstance(record, expected[stage]):
        raise TypeError(f"the {stage} stage requires a matching population iteration trace.")
    return stage


def _stage_panels(
    result: PopulationOptimizationResult,
    frames: Sequence[PopulationIteration],
    stage: PopulationStage,
    names: tuple[str, ...],
    styles: ProgressStyleOptions,
    *,
    show_contour: bool,
    contour_resolution: int,
    include_legend: bool,
    use_design_space_as_axis_limits: bool,
    show_grid: bool | str,
    number_of_rows: int | None,
    number_of_columns: int | None,
) -> tuple[Figure, tuple[Axes, ...], FrameUpdate]:
    """Create the algorithm-stage figure of one population optimizer and its frame callback.

    The function uses unordered coordinate pairs.
    Differential evolution and genetic algorithms give each pair a row of four stage panels;
    a two-variable problem uses a two-by-two grid. Particle swarm gives each pair one panel.
    The returned callback fills every panel from one retained generation.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result with retained generation records.
    frames : Sequence[PopulationIteration]
        Retained generation records, in history order.
    stage : PopulationStage
        Resolved stage: ``"differential_evolution"``, ``"genetic_algorithm"``, or
        ``"particle_swarm"``.
    names : tuple[str, ...]
        One axis label per design variable.
    styles : ProgressStyleOptions
        Marker, line, arrow, and contour styles.
    show_contour : bool
        True draws objective contours. Contours apply only to two-variable problems.
    contour_resolution : int
        Number of contour grid positions per coordinate, at least two.
    include_legend : bool
        True adds a legend.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed populations.
    show_grid : bool | str
        Grid switch, or ``"minor"`` for major and minor grid lines.
    number_of_rows, number_of_columns : int | None
        Particle-swarm panel grid; None derives a nearly square grid.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...], FrameUpdate]
        Figure, panel axes in row order, and the frame callback.

    Raises
    ------
    ValueError
        A grid size is given for a stage other than particle swarm, or the grid is too small.
    """
    dimension = result.problem.bounds.dimension
    pairs = tuple(combinations(range(dimension), 2))
    if stage == "particle_swarm":
        number_rows, number_columns = _stage_layout(len(pairs), number_of_rows, number_of_columns)
        axis_pairs: tuple[tuple[int, int] | None, ...] = tuple(
            pairs[index] if index < len(pairs) else None
            for index in range(number_rows * number_columns)
        )
    else:
        if number_of_rows is not None or number_of_columns is not None:
            raise ValueError(
                "number_of_rows and number_of_columns apply to the particle-swarm stage only."
            )
        number_rows, number_columns = (2, 2) if dimension == 2 else (len(pairs), 4)
        axis_pairs = tuple(pairs[index // 4] for index in range(number_rows * number_columns))
    figure, axes = _create_stage_axes(
        result,
        axis_pairs,
        names,
        _STAGE_TITLES[stage],
        number_rows=number_rows,
        number_columns=number_columns,
        show_contour=show_contour,
        contour_resolution=contour_resolution,
        show_grid=show_grid,
        use_design_space_as_axis_limits=use_design_space_as_axis_limits,
        styles=styles,
    )
    if stage == "differential_evolution":
        update = _differential_evolution_stage_update(
            result,
            cast(Sequence[DifferentialEvolutionIteration], frames),
            figure,
            axes,
            pairs,
            styles,
            include_legend,
        )
    elif stage == "genetic_algorithm":
        update = _genetic_algorithm_stage_update(
            result,
            cast(Sequence[GeneticIteration], frames),
            figure,
            axes,
            pairs,
            styles,
            include_legend,
        )
    else:
        update = _particle_swarm_stage_update(
            result,
            cast(Sequence[ParticleSwarmIteration], frames),
            figure,
            axes,
            pairs,
            styles,
            include_legend,
        )
    return figure, axes, update


def _stage_layout(
    pair_count: int, number_of_rows: int | None, number_of_columns: int | None
) -> tuple[int, int]:
    """Resolve the subplot grid for one panel per variable pair.

    The function derives a nearly square grid when both dimensions are omitted.
    If one dimension is supplied, it calculates the other to hold every pair.
    It rejects a grid that has too few cells.

    Parameters
    ----------
    pair_count : int
        Positive number of panels. Callers pass at least one panel; zero is not supported.
    number_of_rows, number_of_columns : int | None
        Positive grid sizes, or None to derive them.

    Returns
    -------
    tuple[int, int]
        Rows and columns with ``rows * columns >= pair_count``. Without sizes, the columns are
        ``ceil(sqrt(pair_count))``.

    Raises
    ------
    TypeError
        A size is not an integer.
    ValueError
        A size is not positive, or the grid has fewer cells than ``pair_count``.
    """
    for name, value in (
        ("number_of_rows", number_of_rows),
        ("number_of_columns", number_of_columns),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, np.integer))
        ):
            raise TypeError(f"{name} must be an integer when supplied.")
        if value is not None and int(value) < 1:
            raise ValueError(f"{name} must be positive.")
    if number_of_rows is None and number_of_columns is None:
        columns = int(np.ceil(np.sqrt(pair_count)))
        rows = int(np.ceil(pair_count / columns))
    elif number_of_rows is None:
        columns = int(cast(int, number_of_columns))
        rows = int(np.ceil(pair_count / columns))
    elif number_of_columns is None:
        rows = int(number_of_rows)
        columns = int(np.ceil(pair_count / rows))
    else:
        rows, columns = int(number_of_rows), int(number_of_columns)
    if rows * columns < pair_count:
        raise ValueError("the requested subplot grid cannot hold every pair of design variables.")
    return rows, columns


def _create_stage_axes(
    result: PopulationOptimizationResult,
    axis_pairs: Sequence[tuple[int, int] | None],
    names: tuple[str, ...],
    panel_titles: Sequence[str],
    *,
    number_rows: int,
    number_columns: int,
    show_contour: bool,
    contour_resolution: int,
    show_grid: bool | str,
    use_design_space_as_axis_limits: bool,
    styles: ProgressStyleOptions,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Create, label, and optionally contour every panel of a stage figure.

    The function allocates the requested grid and hides cells that have no coordinate pair.
    It reuses contour evaluations for repeated pairs in a two-variable problem.
    It applies coordinate labels and bounds or observed population limits to each active axes.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies bounds, populations, and the plotted scalar.
    axis_pairs : Sequence[tuple[int, int] | None]
        Coordinate pair of each grid cell in row order; None hides the cell.
    names : tuple[str, ...]
        One axis label per design variable.
    panel_titles : Sequence[str]
        Titles of the first panels; extra panels have no title.
    number_rows, number_columns : int
        Positive grid size.
    show_contour : bool
        True draws objective contours. Contours apply only to two-variable problems.
    contour_resolution : int
        Number of contour grid positions per coordinate, at least two.
    show_grid : bool | str
        Grid switch, or ``"minor"`` for major and minor grid lines.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits; False uses the observed populations.
    styles : ProgressStyleOptions
        Contour style.

    Returns
    -------
    tuple[Figure, tuple[Axes, ...]]
        New figure and its axes in row order, including hidden cells.
    """
    figure, axes_array = plt.subplots(
        number_rows,
        number_columns,
        figsize=(4.5 * number_columns, 3.75 * number_rows),
        squeeze=False,
    )
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    contour_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    observed: np.ndarray | None = None
    if not use_design_space_as_axis_limits:
        # Data limits come from every observed population; the stack is the same for each panel.
        observed = np.vstack(
            (
                result.initial_population,
                result.final_population,
                *(
                    item.population
                    for item in result.history
                    if isinstance(item, PopulationIteration)
                ),
            )
        )
    for index, (axis, pair) in enumerate(zip(axes, axis_pairs, strict=True)):
        if pair is None:
            axis.set_axis_off()
            continue
        first, second = pair
        if index < len(panel_titles):
            axis.set_title(panel_titles[index])
        if show_contour and result.problem.bounds.dimension == 2:
            if pair not in contour_cache:
                contour_cache[pair] = _objective_grid(
                    result,
                    first,
                    second,
                    resolution=contour_resolution,
                    use_design_space_limits=True,
                )[:3]
            x_grid, y_grid, objective_grid = contour_cache[pair]
            _plot_contour(
                axis, x_grid, y_grid, objective_grid, **_artist_options({}, styles.contour)
            )
        axis.set_xlabel(names[first])
        axis.set_ylabel(names[second])
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, first, second)
        else:
            assert observed is not None
            axis.update_datalim(observed[:, [first, second]])
            axis.autoscale_view()
        _set_grid(axis, show_grid)
    return figure, axes


def _stage_marker_options(
    styles: ProgressStyleOptions,
    defaults: Mapping[str, object],
    override: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Merge shared, stage-default, and user marker options in precedence order.

    The function applies base size, shared marker options, stage defaults, then caller overrides.
    Later mappings replace matching keys from earlier mappings.

    Parameters
    ----------
    styles : ProgressStyleOptions
        Shared stage scatter styles.
    defaults : Mapping[str, object]
        Defaults for the specific optimization stage.
    override : Mapping[str, object] | None
        Optional final caller overrides.

    Returns
    -------
    dict[str, Any]
        New style dictionary in the documented precedence order. Matplotlib defines the
        heterogeneous value types.
    """
    merged: dict[str, Any] = {"s": 100.0}
    merged.update(dict(styles.stage_scatter or {}))
    merged.update(dict(defaults))
    merged.update(dict(override or {}))
    return merged


def _stage_derived_options(
    base: Mapping[str, Any],
    defaults: Mapping[str, object],
    override: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Derive one stage marker style from an already resolved style.

    The function copies the resolved style, then applies derived defaults and caller overrides.

    Parameters
    ----------
    base : Mapping[str, Any]
        Resolved style for the related stage.
    defaults : Mapping[str, object]
        Defaults specific to the derived stage.
    override : Mapping[str, object] | None
        Optional final caller overrides.

    Returns
    -------
    dict[str, Any]
        New merged dictionary. Nested style objects stay shared.
    """
    merged = dict(base)
    merged.update(dict(defaults))
    merged.update(dict(override or {}))
    return merged


def _stage_scatter(axis: Axes, label: str, options: Mapping[str, Any]) -> PathCollection:
    """Create one empty labeled stage scatter updated frame by frame.

    The function creates an empty Matplotlib scatter with the supplied label and style.
    Frame callbacks fill its coordinate offsets later.

    Parameters
    ----------
    axis : Axes
        Axes receiving the initially empty scatter.
    label : str
        Legend label for this optimization stage.
    options : Mapping[str, Any]
        Matplotlib scatter properties, excluding the separately supplied label.

    Returns
    -------
    PathCollection
        New scatter whose offsets can be updated by frame callbacks.
    """
    return axis.scatter([], [], label=label, **cast(dict[str, Any], dict(options)))


def _stage_line_collection(
    axis: Axes, styles: ProgressStyleOptions, defaults: Mapping[str, object]
) -> LineCollection:
    """Create one unlabeled connector-line collection for a stage panel.

    The function adds an empty collection to the axes.
    Shared connector styles override the stage defaults.

    Parameters
    ----------
    axis : Axes
        Axes receiving the connector collection.
    styles : ProgressStyleOptions
        Shared connector properties that override defaults.
    defaults : Mapping[str, object]
        Default connector line properties.

    Returns
    -------
    LineCollection
        Empty collection already added to axis. Frame callbacks later replace its segments.
    """
    collection = LineCollection([], **_artist_options(defaults, styles.stage_line))
    axis.add_collection(collection)
    return collection


def _stage_markers(axis: Axes) -> list[PathCollection]:
    """Return the stage marker scatters of one panel in creation order.

    Connector lines and contours are not scatters, so the list holds only labeled stage markers.
    Differential evolution and genetic algorithm panels list these markers in their legends.

    Parameters
    ----------
    axis : Axes
        Stage-panel axes containing scatter and connector collections.

    Returns
    -------
    list[PathCollection]
        All PathCollection instances in collection order. The caller builds the legend from this
        list.
    """
    return [item for item in axis.collections if isinstance(item, PathCollection)]


def _set_stage_offsets(
    artist: PathCollection, points: np.ndarray, first: int, second: int
) -> PathCollection:
    """Update one stage scatter with the selected projection of design rows.

    The function selects the two requested coordinate columns from sample rows.
    Empty input clears the scatter by assigning an empty two-column offset matrix.

    Parameters
    ----------
    artist : PathCollection
        Existing scatter collection to update.
    points : np.ndarray
        Real design rows with shape (n_samples, n_variables), or an empty array to clear the
        scatter.
    first, second : int
        Zero-based coordinate indices, each below n_variables.

    Returns
    -------
    PathCollection
        The same artist with two-column projected offsets. Empty input assigns shape (0, 2).
    """
    selected = np.asarray(points, dtype=np.float64)
    if selected.size == 0:
        artist.set_offsets(np.empty((0, 2), dtype=np.float64))
        return artist
    artist.set_offsets(selected.reshape(-1, selected.shape[-1])[:, [first, second]])
    return artist


def _differential_evolution_stage_update(
    result: PopulationOptimizationResult,
    frames: Sequence[DifferentialEvolutionIteration],
    figure: Figure,
    axes: Sequence[Axes],
    pairs: Sequence[tuple[int, int]],
    styles: ProgressStyleOptions,
    include_legend: bool,
) -> FrameUpdate:
    """Create the mutation, donor, recombination, and selection panel artists.

    The function builds scatter and connector artists, then returns a callback for recorded
    generations.
    The callback uses donor indices, recorded trial vectors, and survivor decisions to fill the
    stage panels. Binomial crossover mixes target and donor per coordinate, so the recombination
    panel draws each target, its donor, and its recorded trial vector, joined by a line from target
    to trial. A projected trial shows which displayed
    coordinates came from the donor: it shares those coordinates with the donor and the others
    with the target.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies the initial population and the bounds.
    frames : Sequence[DifferentialEvolutionIteration]
        Retained generation records, in history order.
    figure : Figure
        Stage figure from ``_create_stage_axes``.
    axes : Sequence[Axes]
        Panel axes in row order.
    pairs : Sequence[tuple[int, int]]
        Unordered coordinate pairs of the panels.
    styles : ProgressStyleOptions
        Marker, line, and arrow styles; caller overrides replace the defaults.
    include_legend : bool
        True adds legends.

    Returns
    -------
    FrameUpdate
        Callback ``update(frame) -> artists`` that draws generation ``frames[frame]``.
    """
    current_options = _stage_marker_options(
        styles, {"marker": ".", "color": "tab:blue"}, styles.current_population
    )
    selected_donor_options = _stage_marker_options(
        styles,
        {"marker": "+", "color": "tab:red"},
        styles.selected_donor if styles.selected_donor is not None else styles.donor_vector,
    )
    donor_options = _stage_marker_options(
        styles, {"marker": "*", "color": "tab:green"}, styles.donor_vector
    )
    trial_options = (
        donor_options
        if styles.trial_vector is None
        else _stage_derived_options(donor_options, {}, styles.trial_vector)
    )
    target_options = _stage_derived_options(current_options, {}, styles.target_vector)
    recombination_donor_options = _stage_derived_options(
        donor_options, {"color": _STAGE_GRAY}, styles.recombination_donor
    )
    population_not_maintained_options = _stage_derived_options(
        current_options, {"color": _STAGE_GRAY}, styles.population_not_maintained
    )
    trial_not_maintained_options = _stage_derived_options(
        donor_options, {"color": _STAGE_GRAY}, styles.trial_vector_not_maintained
    )
    line_defaults = {"color": _STAGE_GRAY, "linewidth": 0.5, "linestyle": "-"}
    panels: list[dict[str, Any]] = []
    for index in range(len(pairs)):
        selection_axis, donor_axis, recombination_axis, survivor_axis = axes[
            4 * index : 4 * index + 4
        ]
        panel: dict[str, Any] = {
            "selection_lines": _stage_line_collection(selection_axis, styles, line_defaults),
            "selection_population": _stage_scatter(
                selection_axis, "Current Population", current_options
            ),
            "selection_donors": _stage_scatter(
                selection_axis, "Selected Donors", selected_donor_options
            ),
            "donor_lines": _stage_line_collection(donor_axis, styles, line_defaults),
            "donor_population": _stage_scatter(donor_axis, "Current Population", current_options),
            "donor_selected": _stage_scatter(donor_axis, "Selected Donors", selected_donor_options),
            "donor_vectors": _stage_scatter(donor_axis, "Donor Vector", donor_options),
            "recombination_lines": _stage_line_collection(
                recombination_axis, styles, line_defaults
            ),
            "recombination_targets": _stage_scatter(
                recombination_axis, "Target Vector", target_options
            ),
            "recombination_donors": _stage_scatter(
                recombination_axis, "Donor Vector", recombination_donor_options
            ),
            "recombination_trials": _stage_scatter(
                recombination_axis, "Trial Vector", trial_options
            ),
            "survivor_population_replaced": _stage_scatter(
                survivor_axis, "Target Replaced", population_not_maintained_options
            ),
            "survivor_trial_rejected": _stage_scatter(
                survivor_axis, "Trial Rejected", trial_not_maintained_options
            ),
            "survivor_population_kept": _stage_scatter(
                survivor_axis, "Target Kept", current_options
            ),
            "survivor_trial_kept": _stage_scatter(survivor_axis, "Trial Accepted", trial_options),
        }
        if include_legend:
            for axis in (selection_axis, donor_axis, recombination_axis, survivor_axis):
                axis.legend(handles=_stage_markers(axis))
        panels.append(panel)

    def update(frame: int) -> tuple[Artist, ...]:
        """Update the differential-evolution stage artists for one generation.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Stage artists of every panel after the update.

        Notes
        -----
        The callback selects one retained generation and updates this figure's existing stage
        artists.
        Donor indices identify source designs. The recorded trial vectors carry the
        per-coordinate recombination decisions. The acceptance mask separates retained targets
        from successful trials.
        The callback builds every connector set once per frame in all ``n`` coordinates. Each
        panel then selects its two coordinate columns.
        This callback stays nested because it shares the panel artists and styles created
        above.
        """
        record = frames[frame]
        current = _population_start(result, frames, frame)
        donor_indices = np.atleast_2d(np.asarray(record.donor_indices, dtype=np.int64))
        donors = np.asarray(record.donor_vectors, dtype=np.float64)
        trials = np.asarray(record.trial_vectors, dtype=np.float64)
        accepted = np.asarray(record.accepted, dtype=bool).reshape(-1)
        is_donor = np.zeros(current.shape[0], dtype=bool)
        is_donor[np.unique(donor_indices)] = True
        # Connectors of all panels, with P targets, k donor indices per target, and n coordinates:
        # - selection: a closed polygon through the k members that build the donor of each
        #   target, shape (P, k + 1, n);
        # - donor: a line from each of those members to the donor vector of its target, in
        #   target order and then index order, shape (P * k, 2, n);
        # - recombination: a line from each target to its trial vector, shape (P, 2, n).
        selection_segments = current[np.column_stack((donor_indices, donor_indices[:, :1]))]
        donor_members = current[donor_indices]
        donor_segments = np.stack(
            (donor_members, np.broadcast_to(donors[:, None, :], donor_members.shape)), axis=2
        ).reshape(-1, 2, current.shape[1])
        recombination_segments = np.stack((current, trials), axis=1)
        selected_members = current[is_donor]
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            columns = [first, second]
            panel["selection_lines"].set_segments(selection_segments[:, :, columns])
            panel["donor_lines"].set_segments(donor_segments[:, :, columns])
            _set_stage_offsets(panel["selection_population"], current, first, second)
            _set_stage_offsets(panel["selection_donors"], selected_members, first, second)
            _set_stage_offsets(panel["donor_population"], current, first, second)
            _set_stage_offsets(panel["donor_selected"], selected_members, first, second)
            _set_stage_offsets(panel["donor_vectors"], donors, first, second)
            panel["recombination_lines"].set_segments(recombination_segments[:, :, columns])
            _set_stage_offsets(panel["recombination_targets"], current, first, second)
            _set_stage_offsets(panel["recombination_donors"], donors, first, second)
            _set_stage_offsets(panel["recombination_trials"], trials, first, second)
            _set_stage_offsets(
                panel["survivor_population_replaced"], current[accepted], first, second
            )
            _set_stage_offsets(panel["survivor_trial_rejected"], trials[~accepted], first, second)
            _set_stage_offsets(panel["survivor_population_kept"], current[~accepted], first, second)
            _set_stage_offsets(panel["survivor_trial_kept"], trials[accepted], first, second)
            updated.extend(panel.values())
        figure.suptitle(
            f"Differential Evolution Iteration {record.iteration}, "
            f"Population Size {record.population.shape[0]}"
        )
        return tuple(updated)

    return update


def _genetic_algorithm_stage_update(
    result: PopulationOptimizationResult,
    frames: Sequence[GeneticIteration],
    figure: Figure,
    axes: Sequence[Axes],
    pairs: Sequence[tuple[int, int]],
    styles: ProgressStyleOptions,
    include_legend: bool,
) -> FrameUpdate:
    """Create the selection, crossover, mutation, and survivor panel artists.

    The function builds scatter and connector artists, then returns a callback for recorded
    generations.
    The callback uses saved parent, offspring, mutation, and survivor evidence to fill the stage
    panels.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies the initial population and the bounds.
    frames : Sequence[GeneticIteration]
        Retained generation records, in history order.
    figure : Figure
        Stage figure from ``_create_stage_axes``.
    axes : Sequence[Axes]
        Panel axes in row order.
    pairs : Sequence[tuple[int, int]]
        Unordered coordinate pairs of the panels.
    styles : ProgressStyleOptions
        Marker, line, and arrow styles; caller overrides replace the defaults.
    include_legend : bool
        True adds legends.

    Returns
    -------
    FrameUpdate
        Callback ``update(frame) -> artists`` that draws generation ``frames[frame]``.
    """
    current_options = _stage_marker_options(
        styles, {"marker": ".", "color": "tab:blue"}, styles.current_population
    )
    parents_options = _stage_marker_options(
        styles, {"marker": "+", "color": "tab:red"}, styles.selection_parents
    )
    offspring_options = _stage_marker_options(
        styles, {"marker": "*", "color": "tab:green"}, styles.crossover_offspring
    )
    mutated_options = _stage_marker_options(
        styles, {"marker": "o", "color": "tab:purple"}, styles.mutation_population_mutated
    )
    not_contributing_options = _stage_derived_options(
        current_options, {"color": _STAGE_GRAY}, styles.mutation_population_not_contributing
    )
    population_not_maintained_options = _stage_derived_options(
        current_options, {"color": _STAGE_GRAY}, styles.selection_population_not_maintained
    )
    mutated_not_maintained_options = _stage_derived_options(
        mutated_options, {"color": _STAGE_GRAY}, styles.selection_mutated_not_maintained
    )
    line_defaults = {"color": _STAGE_LIGHT_GRAY, "linewidth": 0.5, "linestyle": "-"}
    dashed_defaults = {"color": _STAGE_LIGHT_GRAY, "linewidth": 0.5, "linestyle": "--"}
    panels: list[dict[str, Any]] = []
    for index in range(len(pairs)):
        selection_axis, crossover_axis, mutation_axis, survivor_axis = axes[
            4 * index : 4 * index + 4
        ]
        panel: dict[str, Any] = {
            "selection_lines": _stage_line_collection(selection_axis, styles, line_defaults),
            "selection_population": _stage_scatter(
                selection_axis, "Current Population", current_options
            ),
            "selection_parents": _stage_scatter(
                selection_axis, "Selected Parents", parents_options
            ),
            "crossover_lines": _stage_line_collection(crossover_axis, styles, line_defaults),
            "crossover_skipped_lines": _stage_line_collection(
                crossover_axis, styles, dashed_defaults
            ),
            "crossover_population": _stage_scatter(
                crossover_axis, "Current Population", current_options
            ),
            "crossover_offspring": _stage_scatter(crossover_axis, "Offspring", offspring_options),
            "crossover_parents": _stage_scatter(
                crossover_axis, "Selected Parents", parents_options
            ),
            "mutation_lines": _stage_line_collection(mutation_axis, styles, line_defaults),
            "mutation_population_excluded": _stage_scatter(
                mutation_axis, "Population (Not Included)", not_contributing_options
            ),
            "mutation_population_included": _stage_scatter(
                mutation_axis, "Population (Included)", current_options
            ),
            "mutation_offspring": _stage_scatter(mutation_axis, "Offspring", offspring_options),
            "mutation_mutated": _stage_scatter(mutation_axis, "Mutated", mutated_options),
            "survivor_population_replaced": _stage_scatter(
                survivor_axis, "Population Not Maintained", population_not_maintained_options
            ),
            "survivor_mutation_rejected": _stage_scatter(
                survivor_axis, "Mutation Not Maintained", mutated_not_maintained_options
            ),
            "survivor_population_kept": _stage_scatter(
                survivor_axis, "Population Maintained", current_options
            ),
            "survivor_mutation_kept": _stage_scatter(
                survivor_axis, "Mutation Maintained", mutated_options
            ),
        }
        if include_legend:
            for axis in (selection_axis, crossover_axis, mutation_axis, survivor_axis):
                axis.legend(handles=_stage_markers(axis))
        panels.append(panel)

    def update(frame: int) -> tuple[Artist, ...]:
        """Update the genetic-algorithm stage artists for one generation.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Stage artists of every panel after the update.

        Notes
        -----
        The callback selects one retained generation and updates this figure's existing stage
        artists.
        Parent indices explain crossover. Mutation and survivor masks explain later selections.
        These saved decisions show how candidates moved without rerunning random operators.
        The callback builds every connector set once per frame in all ``n`` coordinates. Each
        panel then selects its two coordinate columns.
        This callback stays nested because it shares the panel artists and styles created
        above.
        """
        record = frames[frame]
        current = _population_start(result, frames, frame)
        parent_indices = np.atleast_2d(np.asarray(record.parent_indices, dtype=np.int64))
        offspring = np.asarray(record.offspring, dtype=np.float64)
        mutated = np.asarray(record.mutated, dtype=np.float64)
        is_offspring = np.asarray(record.crossover_is_offspring, dtype=bool).reshape(-1)
        is_mutated = np.asarray(record.mutation_is_mutated, dtype=bool).reshape(-1)
        use_new = np.asarray(record.survivor_is_new, dtype=bool).reshape(-1)
        is_parent = np.zeros(current.shape[0], dtype=bool)
        is_parent[np.unique(parent_indices)] = True
        # Connectors of all panels, with C couples and n coordinates. Couple c holds the parents
        # of offspring rows 2c and 2c + 1; only couples with both offspring rows are drawn.
        # - selection: a line between the two parents of each couple, shape (C, 2, n);
        # - crossover: for a couple that crossed over, a path parent 0 -> child -> parent 1 for
        #   each of its two children, in couple order and then child order, shape (2 * C', 3, n);
        # - skipped crossover: a line between the parents of a couple that did not cross over;
        # - mutation: a line from each mutated offspring to its mutated design, shape (M, 2, n).
        selection_segments = current[parent_indices]
        couples = min(parent_indices.shape[0], offspring.shape[0] // 2)
        couple_parents = selection_segments[:couples]
        # The explicit coordinate count keeps the reshape defined when no couple is complete.
        children = offspring[: 2 * couples].reshape(couples, 2, current.shape[1])
        crossed = is_offspring[: 2 * couples : 2]
        crossover_segments = np.stack(
            (
                np.broadcast_to(couple_parents[:, :1, :], children.shape),
                children,
                np.broadcast_to(couple_parents[:, 1:, :], children.shape),
            ),
            axis=2,
        )[crossed].reshape(-1, 3, current.shape[1])
        skipped_segments = couple_parents[~crossed]
        mutation_segments = np.stack((offspring[is_mutated], mutated[is_mutated]), axis=1)
        parents = current[is_parent]
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            columns = [first, second]
            panel["selection_lines"].set_segments(selection_segments[:, :, columns])
            panel["crossover_lines"].set_segments(crossover_segments[:, :, columns])
            panel["crossover_skipped_lines"].set_segments(skipped_segments[:, :, columns])
            panel["mutation_lines"].set_segments(mutation_segments[:, :, columns])
            _set_stage_offsets(panel["selection_population"], current, first, second)
            _set_stage_offsets(panel["selection_parents"], parents, first, second)
            _set_stage_offsets(panel["crossover_population"], current, first, second)
            _set_stage_offsets(panel["crossover_offspring"], offspring[is_offspring], first, second)
            _set_stage_offsets(panel["crossover_parents"], parents, first, second)
            _set_stage_offsets(
                panel["mutation_population_excluded"], current[is_offspring], first, second
            )
            _set_stage_offsets(
                panel["mutation_population_included"], current[~is_offspring], first, second
            )
            _set_stage_offsets(panel["mutation_offspring"], offspring[is_offspring], first, second)
            _set_stage_offsets(panel["mutation_mutated"], mutated, first, second)
            _set_stage_offsets(
                panel["survivor_population_replaced"], current[use_new], first, second
            )
            _set_stage_offsets(
                panel["survivor_mutation_rejected"], mutated[~use_new], first, second
            )
            _set_stage_offsets(panel["survivor_population_kept"], current[~use_new], first, second)
            _set_stage_offsets(panel["survivor_mutation_kept"], mutated[use_new], first, second)
            updated.extend(panel.values())
        figure.suptitle(
            f"Genetic Algorithm Iteration {record.iteration}, "
            f"Population Size {record.population.shape[0]}"
        )
        return tuple(updated)

    return update


def _particle_swarm_stage_update(
    result: PopulationOptimizationResult,
    frames: Sequence[ParticleSwarmIteration],
    figure: Figure,
    axes: Sequence[Axes],
    pairs: Sequence[tuple[int, int]],
    styles: ProgressStyleOptions,
    include_legend: bool,
) -> FrameUpdate:
    """Create swarm position, personal-best, global-best, and velocity artists.

    The function builds position and best-position artists, then returns a callback for recorded
    generations.
    The callback updates existing arrow positions and components from the retained velocity field.
    Coordinate-unit scaling makes each arrow display its recorded displacement.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies the initial population and the bounds.
    frames : Sequence[ParticleSwarmIteration]
        Retained generation records, in history order.
    figure : Figure
        Stage figure from ``_create_stage_axes``.
    axes : Sequence[Axes]
        Panel axes in row order.
    pairs : Sequence[tuple[int, int]]
        Unordered coordinate pairs of the panels.
    styles : ProgressStyleOptions
        Marker, line, and arrow styles; caller overrides replace the defaults.
    include_legend : bool
        True adds legends.

    Returns
    -------
    FrameUpdate
        Callback ``update(frame) -> artists`` that draws generation ``frames[frame]``.
    """
    current_options = _stage_marker_options(
        styles, {"marker": ".", "color": "tab:blue"}, styles.current_population
    )
    next_options = _stage_marker_options(
        styles, {"marker": "o", "color": "tab:green"}, styles.next_population
    )
    individual_best_options = _stage_marker_options(
        styles, {"marker": "+", "color": "tab:red"}, styles.individual_best_position
    )
    global_best_options = _stage_marker_options(
        styles, {"marker": "D", "color": "tab:purple"}, styles.global_best_position
    )
    velocity_options = _artist_options({"color": "black"}, styles.velocities)
    count = result.initial_population.shape[0]
    panels: list[dict[str, Any]] = []
    for index in range(len(pairs)):
        axis = axes[index]
        quiver = axis.quiver(
            np.zeros(count),
            np.zeros(count),
            np.zeros(count),
            np.zeros(count),
            angles="xy",
            scale_units="xy",
            scale=1.0,
            **cast(dict[str, Any], dict(velocity_options)),
        )
        panel: dict[str, Any] = {
            "individual_best": _stage_scatter(
                axis, "Individual Best Position", individual_best_options
            ),
            "global_best": _stage_scatter(axis, "Global Best Position", global_best_options),
            "current_population": _stage_scatter(axis, "Current Population", current_options),
            "next_population": _stage_scatter(axis, "Next Population", next_options),
            "velocities": quiver,
        }
        if include_legend:
            # The legend lists the swarm before its attraction targets.
            # A line stands in for the velocity arrows.
            velocity_legend = Line2D([], [], **cast(dict[str, Any], dict(velocity_options)))
            axis.legend(
                [
                    panel["current_population"],
                    panel["next_population"],
                    panel["individual_best"],
                    panel["global_best"],
                    velocity_legend,
                ],
                [
                    "Current Population",
                    "Next Population",
                    "Individual Best Position",
                    "Global Best Position",
                    "Velocities",
                ],
            )
        panels.append(panel)

    def update(frame: int) -> tuple[Artist, ...]:
        """Update the particle-swarm stage artists for one generation.

        Parameters
        ----------
        frame : int
            Zero-based (first index is 0) animation frame index.

        Returns
        -------
        tuple[Artist, ...]
            Stage artists of every panel after the update.

        Notes
        -----
        The callback selects one retained generation and updates this figure's position and
        velocity artists.
        Starting personal and global best positions show the attraction targets for that movement.
        Arrow components use recorded velocities in design-coordinate units.
        This callback stays nested because it shares the panel artists and styles created
        above.
        """
        record = frames[frame]
        current = _population_start(result, frames, frame)
        personal_best = record.starting_personal_best_positions
        global_best = np.asarray(record.starting_global_best_position, dtype=np.float64).reshape(
            1, -1
        )
        following = np.asarray(record.population, dtype=np.float64)
        velocities = np.asarray(record.velocities, dtype=np.float64)
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            _set_stage_offsets(panel["individual_best"], personal_best, first, second)
            _set_stage_offsets(panel["global_best"], global_best, first, second)
            _set_stage_offsets(panel["current_population"], current, first, second)
            _set_stage_offsets(panel["next_population"], following, first, second)
            quiver = panel["velocities"]
            quiver.set_offsets(current[:, [first, second]])
            quiver.set_UVC(velocities[:, first], velocities[:, second])
            updated.extend(panel.values())
        figure.suptitle(
            f"Particle Swarm Iteration {record.iteration}, Population Size {following.shape[0]}"
        )
        return tuple(updated)

    return update
