"""Draw the recorded stages of population optimization algorithms.

Differential evolution panels show donors, trials, and survivors.
Genetic algorithm panels show parents, offspring, mutation, and survivor selection.
Particle swarm panels show positions, personal and global best positions, and velocities.
The shared layout projects retained algorithm evidence onto pairs of design coordinates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from designopt.core.resources import ResourceBudgetPolicy
from designopt.point.methods.differential_evolution import DifferentialEvolutionIteration
from designopt.point.methods.genetic_algorithm import GeneticIteration
from designopt.point.methods.particle_swarm import ParticleSwarmIteration
from designopt.point.results import PopulationIteration, PopulationOptimizationResult

from .animation import plot_create_gif_video_slider
from .base import (
    AnimationController,
    AnimationOptions,
    PlotOptions,
    PlotResult,
    PopulationStage,
    ProgressStyleOptions,
    SliderOptions,
    _artist_options,
    _contour_sample_count,
    _finalize_plot,
    _objective_grid,
    _plot_contour,
    _PlotWork,
    _population_start,
    _preflight_plot,
    _set_design_axis_limits,
    _set_grid,
    _variable_names,
)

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


_STAGE_LABELS: Mapping[str, str] = {
    "differential_evolution": "Differential Evolution",
    "genetic_algorithm": "Genetic Algorithm",
    "particle_swarm": "Particle Swarm",
}


_STAGE_GRAY: tuple[float, float, float] = (0.5, 0.5, 0.5)


_STAGE_LIGHT_GRAY: tuple[float, float, float] = (0.8, 0.8, 0.8)


def _resolve_population_stage(
    stage: PopulationStage, frames: Sequence[PopulationIteration]
) -> PopulationStage:
    """Validate a stage request and resolve ``'auto'`` from the recorded trace.

    Use the first retained record to choose an automatic stage drawing routine.
    An explicit algorithm stage requires the corresponding record type.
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


def _stage_layout(
    pair_count: int, number_of_rows: int | None, number_of_columns: int | None
) -> tuple[int, int]:
    """Resolve the subplot grid for one panel per variable pair.

    Derive a nearly square grid when both dimensions are omitted.
    If one dimension is supplied, calculate the other to hold every pair.
    Reject a grid that has too few cells.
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


def _stage_marker_options(
    styles: ProgressStyleOptions,
    defaults: Mapping[str, object],
    override: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Merge shared, stage-default, and user marker options in precedence order.

    Apply base size, shared marker options, stage defaults, then caller overrides.
    Later mappings replace matching keys from earlier mappings.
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

    Copy the resolved style, then apply derived defaults and caller overrides.
    """
    merged = dict(base)
    merged.update(dict(defaults))
    merged.update(dict(override or {}))
    return merged


def _stage_scatter(axis: Axes, label: str, options: Mapping[str, Any]) -> PathCollection:
    """Create one empty labeled stage scatter updated frame by frame.

    Create an empty Matplotlib scatter with the supplied label and style.
    Frame callbacks fill its coordinate offsets later.
    """
    return axis.scatter([], [], label=label, **cast(dict[str, Any], dict(options)))


def _stage_line_collection(
    axis: Axes, styles: ProgressStyleOptions, defaults: Mapping[str, object]
) -> LineCollection:
    """Create one unlabeled connector-line collection for a stage panel.

    Add an empty collection to the axes.
    Shared connector styles override the stage defaults.
    """
    collection = LineCollection([], **_artist_options(defaults, styles.stage_line))
    axis.add_collection(collection)
    return collection


def _set_stage_offsets(
    artist: PathCollection, points: np.ndarray, first: int, second: int
) -> PathCollection:
    """Update one stage scatter with the selected projection of design rows.

    Select the two requested coordinate columns from sample rows.
    Empty input clears the scatter by assigning an empty two-column offset matrix.
    """
    selected = np.asarray(points, dtype=np.float64)
    if selected.size == 0:
        artist.set_offsets(np.empty((0, 2), dtype=np.float64))
        return artist
    artist.set_offsets(selected.reshape(-1, selected.shape[-1])[:, [first, second]])
    return artist


def _stage_legend(
    axis: Axes, handles: Sequence[Artist], labels: Sequence[str], include_legend: bool
) -> None:
    """Attach the legend entries of one stage panel.

    If the legend is enabled, use the supplied handles and labels in their supplied order.
    """
    if include_legend:
        axis.legend(list(handles), list(labels))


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
    resource_policy: ResourceBudgetPolicy,
) -> tuple[Figure, tuple[Axes, ...]]:
    """Create, label, and optionally contour every panel of a stage figure.

    Allocate the requested grid and hide cells that have no coordinate pair.
    Reuse contour evaluations for repeated pairs in a two-variable problem.
    Apply coordinate labels and bounds or observed population limits to each active axes.
    """
    panel_count = number_rows * number_columns
    query_pairs = (
        len(set(axis_pairs) - {None})
        if show_contour and result.problem.bounds.dimension == 2
        else 0
    )
    grid_rows = _contour_sample_count(contour_resolution) if query_pairs else 0
    _preflight_plot(
        _PlotWork(
            samples=grid_rows,
            evaluations=query_pairs * grid_rows,
            panels=panel_count,
            memory_bytes=panel_count * 1500 * 1300 * 4
            + query_pairs * grid_rows * (result.problem.bounds.dimension + 3) * 8 * 2,
        ),
        resource_policy,
        operation="population stage display",
    )
    figure, axes_array = plt.subplots(
        number_rows,
        number_columns,
        figsize=(4.5 * number_columns, 3.75 * number_rows),
        squeeze=False,
    )
    axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
    contour_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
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
                    resource_policy=resource_policy,
                    use_design_space_limits=True,
                )
            x_grid, y_grid, objective_grid = contour_cache[pair]
            _plot_contour(
                axis, x_grid, y_grid, objective_grid, **_artist_options({}, styles.contour)
            )
        axis.set_xlabel(names[first])
        axis.set_ylabel(names[second])
        if use_design_space_as_axis_limits:
            _set_design_axis_limits(axis, result, first, second)
        else:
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
            axis.update_datalim(observed[:, [first, second]])
            axis.autoscale_view()
        _set_grid(axis, show_grid)
    return figure, axes


def _differential_evolution_stage_update(
    result: PopulationOptimizationResult,
    frames: Sequence[DifferentialEvolutionIteration],
    figure: Figure,
    axes: Sequence[Axes],
    pairs: Sequence[tuple[int, int]],
    styles: ProgressStyleOptions,
    include_legend: bool,
) -> Callable[[int], tuple[Artist, ...]]:
    """Create the mutation, donor, recombination, and selection panel artists.

    Build scatter and connector artists, then return a callback for recorded generations.
    The callback uses donor indices, recombination masks, and survivor decisions to fill the stage
    panels.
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
    population_not_in_trial_options = _stage_derived_options(
        current_options, {"color": _STAGE_GRAY}, styles.population_not_in_trial
    )
    donor_not_in_trial_options = _stage_derived_options(
        donor_options, {"color": _STAGE_GRAY}, styles.donor_not_in_trial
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
            "recombination_population_excluded": _stage_scatter(
                recombination_axis, "Population (Not Included)", population_not_in_trial_options
            ),
            "recombination_donor_excluded": _stage_scatter(
                recombination_axis, "Donor (Not Included)", donor_not_in_trial_options
            ),
            "recombination_population_trial": _stage_scatter(
                recombination_axis, "Trial Vector (from Population)", current_options
            ),
            "recombination_donor_trial": _stage_scatter(
                recombination_axis, "Trial Vector (from Donor)", donor_options
            ),
            "survivor_population_replaced": _stage_scatter(
                survivor_axis, "Population Not Maintained", population_not_maintained_options
            ),
            "survivor_trial_rejected": _stage_scatter(
                survivor_axis, "Donor Not Maintained", trial_not_maintained_options
            ),
            "survivor_population_kept": _stage_scatter(
                survivor_axis, "Trial (Population) Maintained", current_options
            ),
            "survivor_trial_kept": _stage_scatter(
                survivor_axis, "Trial (Donor) Maintained", trial_options
            ),
        }
        _stage_legend(
            selection_axis,
            (panel["selection_population"], panel["selection_donors"]),
            ("Current Population", "Selected Donors"),
            include_legend,
        )
        _stage_legend(
            donor_axis,
            (panel["donor_population"], panel["donor_selected"], panel["donor_vectors"]),
            ("Current Population", "Selected Donors", "Donor Vector"),
            include_legend,
        )
        _stage_legend(
            recombination_axis,
            (
                panel["recombination_population_excluded"],
                panel["recombination_donor_excluded"],
                panel["recombination_population_trial"],
                panel["recombination_donor_trial"],
            ),
            (
                "Population (Not Included)",
                "Donor (Not Included)",
                "Trial Vector (from Population)",
                "Trial Vector (from Donor)",
            ),
            include_legend,
        )
        _stage_legend(
            survivor_axis,
            (
                panel["survivor_population_replaced"],
                panel["survivor_trial_rejected"],
                panel["survivor_population_kept"],
                panel["survivor_trial_kept"],
            ),
            (
                "Population Not Maintained",
                "Donor Not Maintained",
                "Trial (Population) Maintained",
                "Trial (Donor) Maintained",
            ),
            include_legend,
        )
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
        Select one retained generation and update this figure's existing stage artists.
        Donor indices identify source designs. The recombination mask identifies the trial source.
        The acceptance mask separates retained parents from successful trials.
        Keep this callback nested because it shares the panel artists and styles created above.
        """
        record = frames[frame]
        current = _population_start(result, frames, frame)
        donor_indices = np.atleast_2d(np.asarray(record.donor_indices, dtype=np.int64))
        donors = np.asarray(record.donor_vectors, dtype=np.float64)
        trials = np.asarray(record.trial_vectors, dtype=np.float64)
        accepted = np.asarray(record.accepted, dtype=bool).reshape(-1)
        use_donor = np.asarray(record.recombination_mask, dtype=bool).reshape(-1)
        is_donor = np.zeros(current.shape[0], dtype=bool)
        is_donor[np.unique(donor_indices)] = True
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            panel["selection_lines"].set_segments(
                [current[np.append(row, row[0])][:, [first, second]] for row in donor_indices]
            )
            panel["donor_lines"].set_segments(
                [
                    np.vstack((current[index][[first, second]], donors[row_index][[first, second]]))
                    for row_index, row in enumerate(donor_indices)
                    for index in row
                ]
            )
            _set_stage_offsets(panel["selection_population"], current, first, second)
            _set_stage_offsets(panel["selection_donors"], current[is_donor], first, second)
            _set_stage_offsets(panel["donor_population"], current, first, second)
            _set_stage_offsets(panel["donor_selected"], current[is_donor], first, second)
            _set_stage_offsets(panel["donor_vectors"], donors, first, second)
            _set_stage_offsets(
                panel["recombination_population_excluded"], current[use_donor], first, second
            )
            _set_stage_offsets(
                panel["recombination_donor_excluded"], donors[~use_donor], first, second
            )
            _set_stage_offsets(
                panel["recombination_population_trial"], current[~use_donor], first, second
            )
            _set_stage_offsets(panel["recombination_donor_trial"], donors[use_donor], first, second)
            _set_stage_offsets(
                panel["survivor_population_replaced"], current[accepted], first, second
            )
            _set_stage_offsets(
                panel["survivor_trial_rejected"], trials[~accepted & use_donor], first, second
            )
            _set_stage_offsets(panel["survivor_population_kept"], current[~accepted], first, second)
            _set_stage_offsets(
                panel["survivor_trial_kept"], trials[accepted & use_donor], first, second
            )
            updated.extend(panel[key] for key in panel)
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
) -> Callable[[int], tuple[Artist, ...]]:
    """Create the selection, crossover, mutation, and survivor panel artists.

    Build scatter and connector artists, then return a callback for recorded generations.
    The callback uses saved parent, offspring, mutation, and survivor evidence to fill the stage
    panels.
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
        _stage_legend(
            selection_axis,
            (panel["selection_population"], panel["selection_parents"]),
            ("Current Population", "Selected Parents"),
            include_legend,
        )
        _stage_legend(
            crossover_axis,
            (
                panel["crossover_population"],
                panel["crossover_offspring"],
                panel["crossover_parents"],
            ),
            ("Current Population", "Offspring", "Selected Parents"),
            include_legend,
        )
        _stage_legend(
            mutation_axis,
            (
                panel["mutation_population_excluded"],
                panel["mutation_population_included"],
                panel["mutation_offspring"],
                panel["mutation_mutated"],
            ),
            ("Population (Not Included)", "Population (Included)", "Offspring", "Mutated"),
            include_legend,
        )
        _stage_legend(
            survivor_axis,
            (
                panel["survivor_population_replaced"],
                panel["survivor_mutation_rejected"],
                panel["survivor_population_kept"],
                panel["survivor_mutation_kept"],
            ),
            (
                "Population Not Maintained",
                "Mutation Not Maintained",
                "Population Maintained",
                "Mutation Maintained",
            ),
            include_legend,
        )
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
        Select one retained generation and update this figure's existing stage artists.
        Parent indices explain crossover. Mutation and survivor masks explain later selections.
        These saved decisions show how candidates moved without rerunning random operators.
        Keep this callback nested because it shares the panel artists and styles created above.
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
        updated: list[Artist] = []
        for panel, (first, second) in zip(panels, pairs, strict=True):
            panel["selection_lines"].set_segments(
                [current[row][:, [first, second]] for row in parent_indices]
            )
            crossover_segments: list[np.ndarray] = []
            skipped_segments: list[np.ndarray] = []
            for row in range(0, offspring.shape[0] - 1, 2):
                pair_index = row // 2
                if pair_index >= parent_indices.shape[0]:
                    break
                parents = current[parent_indices[pair_index]][:, [first, second]]
                if is_offspring[row]:
                    crossover_segments.extend(
                        np.vstack((parents[0], offspring[child][[first, second]], parents[1]))
                        for child in (row, row + 1)
                    )
                else:
                    skipped_segments.append(parents)
            panel["crossover_lines"].set_segments(crossover_segments)
            panel["crossover_skipped_lines"].set_segments(skipped_segments)
            panel["mutation_lines"].set_segments(
                [
                    np.vstack((offspring[row][[first, second]], mutated[row][[first, second]]))
                    for row in np.flatnonzero(is_mutated)
                ]
            )
            _set_stage_offsets(panel["selection_population"], current, first, second)
            _set_stage_offsets(panel["selection_parents"], current[is_parent], first, second)
            _set_stage_offsets(panel["crossover_population"], current, first, second)
            _set_stage_offsets(panel["crossover_offspring"], offspring[is_offspring], first, second)
            _set_stage_offsets(panel["crossover_parents"], current[is_parent], first, second)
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
            updated.extend(panel[key] for key in panel)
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
) -> Callable[[int], tuple[Artist, ...]]:
    """Create swarm position, personal-best, global-best, and velocity artists.

    Build position and best-position artists, then return a callback for recorded generations.
    The callback updates existing arrow positions and components from the retained velocity field.
    Coordinate-unit scaling makes each arrow display its recorded displacement.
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
        _stage_legend(
            axis,
            (
                panel["current_population"],
                panel["next_population"],
                panel["individual_best"],
                panel["global_best"],
                Line2D([], [], **cast(dict[str, Any], dict(velocity_options))),
            ),
            (
                "Current Population",
                "Next Population",
                "Individual Best Position",
                "Global Best Position",
                "Velocities",
            ),
            include_legend,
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
        Select one retained generation and update this figure's position and velocity artists.
        Starting personal and global best positions show the attraction targets for that movement.
        Arrow components use recorded velocities in design-coordinate units.
        Keep this callback nested because it shares the panel artists and styles created above.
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
            updated.extend(panel[key] for key in panel)
        figure.suptitle(
            f"Particle Swarm Iteration {record.iteration}, Population Size {following.shape[0]}"
        )
        return tuple(updated)

    return update


def _plot_population_stage_progress(
    result: PopulationOptimizationResult,
    frames: Sequence[PopulationIteration],
    stage: PopulationStage,
    *,
    animate: bool,
    frames_per_second: float | None,
    save_path: str | Path | None,
    animation_options: AnimationOptions | None,
    slider_options: SliderOptions | None,
    show_contour: bool,
    contour_resolution: int,
    include_legend: bool,
    variable_names: tuple[str, ...] | None,
    use_design_space_as_axis_limits: bool,
    show_grid: bool | str,
    number_of_rows: int | None,
    number_of_columns: int | None,
    style_options: ProgressStyleOptions | None,
    plot_options: PlotOptions | None,
) -> PlotResult | AnimationController:
    """Render the algorithm-stage panels of one population optimizer.

    Use unordered coordinate pairs and the selected algorithm's stage layout.
    Create its frame-update callback, then draw the last generation or return a shared animation
    controller.
    """
    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, variable_names)
    styles = style_options or ProgressStyleOptions()
    policy = (plot_options or PlotOptions()).resource_policy
    _preflight_plot(
        _PlotWork(
            pairs=dimension * (dimension - 1) // 2,
            samples=max(len(result.initial_population), *(len(item.population) for item in frames)),
        ),
        policy,
        operation="population stage pairs",
    )
    pairs = tuple(combinations(range(dimension), 2))
    titles = _STAGE_TITLES[stage]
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
        titles,
        number_rows=number_rows,
        number_columns=number_columns,
        show_contour=show_contour,
        contour_resolution=contour_resolution,
        show_grid=show_grid,
        use_design_space_as_axis_limits=use_design_space_as_axis_limits,
        styles=styles,
        resource_policy=policy,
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
    if animate:
        return plot_create_gif_video_slider(
            figure,
            len(frames),
            update,
            frames_per_second=frames_per_second,
            save_path=save_path,
            animation_options=animation_options,
            slider_options=slider_options,
        )
    update(len(frames) - 1)
    return _finalize_plot(PlotResult(figure, axes), plot_options, f"{stage}_progress.png")
