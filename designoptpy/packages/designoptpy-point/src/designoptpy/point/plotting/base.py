# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define figure and artist options and the drawing steps that several point plots share.

``PlotOptions`` controls figure styling and saving. ``ProgressStyleOptions`` holds Matplotlib
keyword mappings for each kind of plotted evidence. ``PlotResult`` returns a figure and its axes.
The helpers evaluate objective and constraint backgrounds, derive finite display limits, and draw
recorded histories. Display limits never change the optimization bounds.

A Matplotlib artist is a drawable object, such as a line, marker collection, or text label.
Axes define a plot's coordinate system inside a figure.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Literal, cast
from weakref import WeakKeyDictionary

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.container import StemContainer
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import ImmutableArrayRecord, as_float_array
from designoptpy.core.io.outputs import staged_output_files
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    ITEM_COLORS,
    NEUTRAL_COLOR,
    darker_color,
    figure_style,
    is_light_color,
    item_color,
)
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.problem import (
    ConstraintValues,
    _as_real_scalar,
    normalize_constraint_matrix,
)
from designoptpy.point.results import (
    OptimizationResult,
    PopulationIteration,
    PopulationOptimizationResult,
)

type HistoryRenderer = Literal[
    "line",
    "stairs",
    "stem",
    "semilogx",
    "semilogy",
    "loglog",
]


type PopulationStage = Literal[
    "auto",
    "none",
    "differential_evolution",
    "genetic_algorithm",
    "particle_swarm",
]


@dataclass(frozen=True, slots=True, eq=False)
class ProgressStyleOptions(ImmutableArrayRecord):
    """Algorithm-specific Matplotlib artist option mappings.

    Function arguments, not these mappings, control plot behavior.
    These mappings contain Matplotlib keyword options for artist styles.

    A mapping is a dictionary-like collection of option names and values.
    An artist is a drawable Matplotlib object, such as a line, marker collection, or text label.

    Attributes
    ----------
    contour : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the objective contour lines
        drawn on the design-space axes.
    surface : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the objective surface in
        three-dimensional plots.
    surface_scatter : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for scattered sample points
        overlaid on the objective surface.
    current_population : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the population at the current
        iteration.
    next_population : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the population produced for the next
        iteration.
    final_population : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the population at the final iteration.
    optimum_candidate : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the best candidate found so far.
    path : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the line connecting successive
        iterates.
    objective_line : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the objective-value history line.
    direction_arrow : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the arrow depicting the step
        direction at each iteration.
    initial_point : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the marker at the optimization's
        starting point.
    intermediate_point : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for markers at intermediate iterates.
    final_point : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the marker at the final iterate.
    gradient_arrow : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the arrow depicting the
        objective gradient at a point.
    search_direction_arrow : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the arrow depicting the local
        search direction used by the line search.
    violation_history : Mapping[str, object] | None
        Dictionary-like setting names and values. Style for the largest constraint-violation
        history.
    inequality_constraint : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the inequality-constraint boundary
        contours.
    equality_constraint : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the equality-constraint boundary
        contours.
    line_search_curve : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for the objective-versus-step
        curve drawn for a line search.
    bracketing_point : Mapping[str, object] | None
        Dictionary-like setting names and values. Styling for points evaluated during the
        line search's bracketing phase.
    sectioning_point : Mapping[str, object] | None
        Dictionary-like settings for sectioning trials and other saved line-search phases.
    backtracking_point : Mapping[str, object] | None
        Dictionary-like settings for sufficient-decrease backtracking trials, including Armijo
        records. If omitted, the plot uses sectioning_point overrides while keeping the distinct
        backtracking category.
    accepted_point : Mapping[str, object] | None
        Dictionary-like settings for the selected design-update step, including a zero no-motion
        fallback. The plot distinguishes criterion satisfaction from the selected fallback.
    stage_scatter : Mapping[str, object] | None
        Dictionary-like setting names and values. Shared marker options for every
        algorithm-stage scatter, applied before the stage-specific defaults.
    stage_line : Mapping[str, object] | None
        Dictionary-like setting names and values. Shared options for the stage connector lines.
    donor_vector : Mapping[str, object] | None
        Dictionary-like setting names and values. Differential-evolution donor vectors.
    selected_donor : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members drawn as mutation donors.
    trial_vector : Mapping[str, object] | None
        Dictionary-like setting names and values. Differential-evolution trial vectors in the
        recombination and selection panels; falls back to :attr:`donor_vector` when omitted.
    target_vector : Mapping[str, object] | None
        Dictionary-like setting names and values. Target rows in the differential-evolution
        recombination panel; falls back to
        :attr:`current_population`.
    recombination_donor : Mapping[str, object] | None
        Dictionary-like setting names and values. Donor vectors in the differential-evolution
        recombination panel, gray by default.
    population_not_maintained : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members replaced by a trial vector.
    trial_vector_not_maintained : Mapping[str, object] | None
        Dictionary-like setting names and values. Rejected trial vectors.
    selection_parents : Mapping[str, object] | None
        Dictionary-like setting names and values. Selected genetic-algorithm parents.
    crossover_offspring : Mapping[str, object] | None
        Dictionary-like setting names and values. Crossover offspring.
    mutation_population_not_contributing : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members replaced before mutation.
    mutation_population_mutated : Mapping[str, object] | None
        Dictionary-like setting names and values. Mutated population.
    selection_population_not_maintained : Mapping[str, object] | None
        Dictionary-like setting names and values. Population members discarded by survivor
        selection.
    selection_mutated_not_maintained : Mapping[str, object] | None
        Dictionary-like setting names and values. Mutated candidates discarded by survivor
        selection.
    individual_best_position : Mapping[str, object] | None
        Dictionary-like setting names and values. Particle-swarm personal-best positions.
    global_best_position : Mapping[str, object] | None
        Dictionary-like setting names and values. Particle-swarm global-best position.
    velocities : Mapping[str, object] | None
        Dictionary-like setting names and values. Particle-swarm velocity arrows.

    Notes
    -----
    Each mapping passes Matplotlib keyword options to its corresponding artist.
    Behavioral choices use separate function arguments.
    Ordinary containers are copied into read-only storage; supplied Matplotlib objects remain
    shared.
    """

    contour: Mapping[str, object] | None = None
    surface: Mapping[str, object] | None = None
    surface_scatter: Mapping[str, object] | None = None
    current_population: Mapping[str, object] | None = None
    next_population: Mapping[str, object] | None = None
    final_population: Mapping[str, object] | None = None
    optimum_candidate: Mapping[str, object] | None = None
    path: Mapping[str, object] | None = None
    objective_line: Mapping[str, object] | None = None
    direction_arrow: Mapping[str, object] | None = None
    initial_point: Mapping[str, object] | None = None
    intermediate_point: Mapping[str, object] | None = None
    final_point: Mapping[str, object] | None = None
    gradient_arrow: Mapping[str, object] | None = None
    search_direction_arrow: Mapping[str, object] | None = None
    violation_history: Mapping[str, object] | None = None
    inequality_constraint: Mapping[str, object] | None = None
    equality_constraint: Mapping[str, object] | None = None
    line_search_curve: Mapping[str, object] | None = None
    bracketing_point: Mapping[str, object] | None = None
    sectioning_point: Mapping[str, object] | None = None
    accepted_point: Mapping[str, object] | None = None
    stage_scatter: Mapping[str, object] | None = None
    stage_line: Mapping[str, object] | None = None
    donor_vector: Mapping[str, object] | None = None
    selected_donor: Mapping[str, object] | None = None
    trial_vector: Mapping[str, object] | None = None
    target_vector: Mapping[str, object] | None = None
    recombination_donor: Mapping[str, object] | None = None
    population_not_maintained: Mapping[str, object] | None = None
    trial_vector_not_maintained: Mapping[str, object] | None = None
    selection_parents: Mapping[str, object] | None = None
    crossover_offspring: Mapping[str, object] | None = None
    mutation_population_not_contributing: Mapping[str, object] | None = None
    mutation_population_mutated: Mapping[str, object] | None = None
    selection_population_not_maintained: Mapping[str, object] | None = None
    selection_mutated_not_maintained: Mapping[str, object] | None = None
    individual_best_position: Mapping[str, object] | None = None
    global_best_position: Mapping[str, object] | None = None
    velocities: Mapping[str, object] | None = None
    backtracking_point: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        """Require style mappings and retain independent read-only option containers.

        The method validates each optional mapping before drawing uses its Matplotlib keywords.
        It copies ordinary containers while preserving supplied Matplotlib objects and their
        state.

        No explicit inputs. The initialized fields are documented on :class:`ProgressStyleOptions`.

        Returns
        -------
        None
            The method validates and initializes this ProgressStyleOptions instance in place. It
            returns no value.
        """
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{field_name} must be a mapping when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class PlotResult:
    """A created Matplotlib figure and its axes.

    Attributes
    ----------
    figure : Figure
        Matplotlib figure containing the rendered axes.
    axes : tuple[Axes, ...]
        Axes populated by the plotting routine.

    Notes
    -----
    The record groups the figure with its data axes.
    Matplotlib objects can still be modified so callers can adjust or close the returned plot.
    """

    figure: Figure
    axes: tuple[Axes, ...]


@dataclass(frozen=True, slots=True, eq=False)
class PlotOptions(ImmutableArrayRecord):
    """Reusable high-level figure styling and export policy.

    Separate Matplotlib keyword mappings control figures, lines, axes, legends, and saving.
    A suffix-less ``save_path`` is treated as a folder and receives the plotting
    function's descriptive default filename.

    Each mapping pairs Matplotlib option names with values, as a dictionary does.
    Artists are drawable objects, such as lines and text labels.
    These settings change only the returned figure and axes.

    Attributes
    ----------
    save_path : str | Path | None
        Destination for the saved figure; a suffix-less path is treated as a
        folder receiving the plotting function's default filename. Not
        saved when ``None``. An existing file at the destination is replaced. A failed export keeps
        the previous file bytes.
    close_after_saving : bool
        Whether the figure is closed immediately after being saved.
    figure_options : Mapping[str, Any] | None
        Dictionary-like named options applied to the ``Figure`` via ``Figure.set``.
    save_options : Mapping[str, Any] | None
        Dictionary-like named options forwarded to ``Figure.savefig``.
    line_options : Mapping[str, Any] | None
        Dictionary-like named options applied to every line artist on each axes.
    axes_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each ``Axes`` via ``Axes.set``.
    legend_options : Mapping[str, Any] | None
        Dictionary-like named options used to rebuild each axes' legend, when one exists.
    title_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each axes' title text.
    xlabel_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each axes' x-axis label text.
    ylabel_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each axes' y-axis label text.
    zlabel_options : Mapping[str, Any] | None
        Dictionary-like named options applied to each three-dimensional axes' z-axis label text.
    show_grid : bool | str
        True shows the axes grid and False hides it. ``"minor"`` also enables minor gridlines.
    axis_font_size : float
        Font size, in points, applied to axis tick labels and axis labels. Finite and positive.
    title_font_size : float
        Font size, in points, applied to the axes title. Finite and positive.

    Notes
    -----
    Options apply to the returned figure and its axes.
    A save path without a suffix receives the plot function's default filename.
    The export renders into a temporary file beside the destination and then replaces the
    destination (:func:`designoptpy.core.io.outputs.staged_output_files`). This staged replacement
    keeps the previous bytes when rendering or replacement fails.
    """

    save_path: str | Path | None = None
    close_after_saving: bool = False
    figure_options: Mapping[str, Any] | None = None
    save_options: Mapping[str, Any] | None = None
    line_options: Mapping[str, Any] | None = None
    axes_options: Mapping[str, Any] | None = None
    legend_options: Mapping[str, Any] | None = None
    title_options: Mapping[str, Any] | None = None
    xlabel_options: Mapping[str, Any] | None = None
    ylabel_options: Mapping[str, Any] | None = None
    zlabel_options: Mapping[str, Any] | None = None
    show_grid: bool | str = True
    axis_font_size: float = 12.0
    title_font_size: float = 14.0

    def __post_init__(self) -> None:
        """Validate local styling and output controls.

        The method requires option mappings, supported grid modes, and positive finite font
        sizes. It protects copied containers so later caller edits do not alter this plotting
        policy.

        No explicit inputs. The initialized fields are documented on :class:`PlotOptions`.

        Returns
        -------
        None
            The method validates and initializes this PlotOptions instance in place. It returns no
            value.
        """
        if not isinstance(self.close_after_saving, bool):
            raise TypeError("close_after_saving must be a boolean.")
        if not isinstance(self.show_grid, (bool, str)):
            raise TypeError("show_grid must be a boolean or 'minor'.")
        if isinstance(self.show_grid, str) and self.show_grid.casefold() != "minor":
            raise ValueError("string show_grid must be 'minor'.")
        for name in (
            "figure_options",
            "save_options",
            "line_options",
            "axes_options",
            "legend_options",
            "title_options",
            "xlabel_options",
            "ylabel_options",
            "zlabel_options",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping when supplied.")
        for name in ("axis_font_size", "title_font_size"):
            value = float(getattr(self, name))
            if value <= 0.0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and positive.")
        ImmutableArrayRecord.__post_init__(self)


def _savefig_keywords(options: Mapping[str, Any] | None) -> dict[str, Any]:
    """Copy stored save options into plain dictionaries for ``Figure.savefig``.

    Parameters
    ----------
    options : Mapping[str, Any] | None
        Save options of an option record, or None for no options. Nested mappings can be
        read-only mappings.

    Returns
    -------
    dict[str, Any]
        New dictionary of the options. Each nested mapping, at any depth, becomes a new
        ``dict``. Other values are the same objects.

    Notes
    -----
    Option records store nested mappings as read-only snapshots, so later caller edits cannot
    change them. Matplotlib needs plain dictionaries for some nested options: for example, the
    PNG writer calls ``pil_kwargs.copy()``. A new dictionary per call satisfies Matplotlib and
    keeps the stored snapshot unchanged.
    """
    if options is None:
        return {}
    return {
        key: _savefig_keywords(value) if isinstance(value, Mapping) else value
        for key, value in options.items()
    }


def _close_new_figures_on_error[**P, T](function: Callable[P, T]) -> Callable[P, T]:
    """Release only figures allocated by a failed plotting operation.

    The decorator compares figure identifiers before and after the wrapped operation.
    If the operation raises, it closes the figures it created and re-raises the exception.

    Parameters
    ----------
    function : Callable[P, T]
        Plotting callable with parameter specification P and return type T.

    Returns
    -------
    Callable[P, T]
        Callable with the same interface. It preserves existing figures and closes newly
        allocated figures if the call raises.
    """

    @wraps(function)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> T:
        """Run a plotting call with cleanup of new figures if drawing fails.

        Parameters
        ----------
        args : P.args
            Positional arguments forwarded unchanged to the wrapped plotting callable.
        kwargs : P.kwargs
            Keyword arguments forwarded unchanged to the wrapped plotting callable.

        Returns
        -------
        T
            Wrapped return value. The function re-raises failures after closing figures created
            during the call.
        """
        previous = set(plt.get_fignums())
        try:
            return function(*args, **kwargs)
        except BaseException:
            for number in set(plt.get_fignums()) - previous:
                plt.close(number)
            raise

    return guarded


def _target_axes(ax: Axes | None) -> tuple[Figure, Axes]:
    """Return the caller's axes and its figure, or a new figure with one axes.

    Single-view plots draw into ``ax`` when supplied. They keep artists already on it.

    Parameters
    ----------
    ax : Axes | None
        Existing axes, or None to allocate a figure with one axes.

    Returns
    -------
    tuple[Figure, Axes]
        Owning figure and target axes. Reusing axes preserves existing artists.
    """
    if ax is None:
        figure, axis = plt.subplots()
        return figure, axis
    return cast(Figure, ax.figure), ax


def _artist_options(
    defaults: Mapping[str, object],
    overrides: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Merge artist-specific keyword options with unchanged defaults.

    The function copies the defaults, then replaces matching keys with caller overrides.
    The original mappings are not modified.

    Parameters
    ----------
    defaults : Mapping[str, object]
        Default Matplotlib artist keyword values.
    overrides : Mapping[str, object] | None
        Replacement keyword values, or None to keep every default.

    Returns
    -------
    dict[str, Any]
        New merged dictionary. Its values retain Matplotlib-defined heterogeneous types and remain
        shared.
    """
    options = dict(defaults)
    if overrides is not None:
        options.update(overrides)
    return cast(dict[str, Any], options)


def _variable_names(dimension: int, names: Sequence[str] | None) -> tuple[str, ...]:
    """Resolve user labels or generate one-based (first index is 1) design-variable names.

    The function uses the supplied labels or generates ``$x_{1}$``, ``$x_{2}$``, and later
    names, which Matplotlib renders as math text with subscripts.
    It requires one text label for each design coordinate.

    Parameters
    ----------
    dimension : int
        Nonnegative number of design coordinates.
    names : Sequence[str] | None
        One text label per coordinate, or None to generate ``$x_{1}$``, ``$x_{2}$``, and
        later labels.

    Returns
    -------
    tuple[str, ...]
        Exactly dimension labels in coordinate order.
    """
    resolved = (
        tuple(names)
        if names is not None
        else tuple(f"$x_{{{index + 1}}}$" for index in range(dimension))
    )
    if len(resolved) != dimension or any(not isinstance(name, str) for name in resolved):
        raise ValueError("variable names must contain one text label per problem dimension.")
    return resolved


def _set_grid(axis: Axes, show_grid: bool | str) -> None:
    """Toggle and style an axes grid from the supplied plotting options.

    Boolean values directly enable or disable the grid.
    The text value ``minor`` enables minor ticks and the grid at both tick scales.

    Parameters
    ----------
    axis : Axes
        Axes whose grid and optional minor ticks are changed.
    show_grid : bool | str
        True enables the major grid; false disables it. Case-insensitive 'minor' enables both tick
        grids.

    Returns
    -------
    None
        The function changes the supplied axes in place. Other text values raise ValueError.
    """
    if isinstance(show_grid, bool):
        axis.grid(show_grid)
        return
    if show_grid.casefold() != "minor":
        raise ValueError("show_grid must be a boolean or 'minor'.")
    axis.minorticks_on()
    axis.grid(True, which="both")


def _finite_limits(lower: float, upper: float) -> tuple[float, float]:
    """Return finite padded limits, using a fallback span for constant data.

    The function keeps unequal limits unchanged.
    For equal limits, it adds a half-width of five percent of ``max(1, abs(lower))``.

    Parameters
    ----------
    lower, upper : float
        Finite display limits with ``lower <= upper``.

    Returns
    -------
    tuple[float, float]
        Display limits with ``lower < upper``.
    """
    if lower != upper:
        return lower, upper
    half_width = 0.05 * max(1.0, abs(lower))
    return lower - half_width, upper + half_width


def _design_limits(
    result: OptimizationResult,
    coordinate: int,
    *,
    use_design_space_limits: bool = True,
) -> tuple[float, float]:
    """Return finite display limits from problem bounds and recorded designs.

    Two finite bounds are the display interval. An infinite bound is replaced by the history extreme
    on that side, padded by five percent of the history range. Equal limits, from a fixed bound or a
    constant history, widen by the ``_finite_limits`` span. If ``use_design_space_limits`` is false,
    the function uses the history range with the same widening. Grid callers clip sample points to
    the actual domain. These limits affect the figure only.

    Parameters
    ----------
    result : OptimizationResult
        Result whose ``point_history`` (initial design, then retained designs) is finite.
    coordinate : int
        Design coordinate index.
    use_design_space_limits : bool
        True prefers the problem bounds; False uses only the recorded history.

    Returns
    -------
    tuple[float, float]
        Finite display limits with ``lower < upper``.
    """
    lower = float(result.problem.bounds.lower[coordinate])
    upper = float(result.problem.bounds.upper[coordinate])
    if use_design_space_limits and np.isfinite(lower) and np.isfinite(upper):
        return _finite_limits(lower, upper)
    # Only the remaining cases need the recorded history, which is rebuilt on each access.
    history = result.point_history[:, coordinate]
    history_lower, history_upper = float(np.min(history)), float(np.max(history))
    if not use_design_space_limits:
        return _finite_limits(history_lower, history_upper)
    if history_lower == history_upper:
        fallback_lower, fallback_upper = _finite_limits(history_lower, history_upper)
    else:
        padding = 0.05 * (history_upper - history_lower)
        fallback_lower, fallback_upper = history_lower - padding, history_upper + padding
    return (
        lower if np.isfinite(lower) else fallback_lower,
        upper if np.isfinite(upper) else fallback_upper,
    )


def _set_design_axis_limits(
    axis: Axes, result: OptimizationResult, first: int, second: int
) -> None:
    """Set the finite display limits of two design coordinates on the x and y axes.

    Parameters
    ----------
    axis : Axes
        Axes that receive the x and y limits.
    result : OptimizationResult
        Result providing declared bounds and retained design evidence for unbounded coordinates.
    first, second : int
        Zero-based design-column indices for x and y, each below the design dimension.

    Returns
    -------
    None
        The function applies finite display limits in place. Display limits describe the plotted
        view, not additional optimization constraints.
    """
    axis.set_xlim(*_design_limits(result, first))
    axis.set_ylim(*_design_limits(result, second))


def _plot_objective(result: OptimizationResult) -> Callable[[np.ndarray], object]:
    """Select the merit of the saved evaluation policy or the configured objective.

    If the result records ``evaluation_options``, the function returns its ``merit_function``
    method, which rebuilds the merit from that policy and the problem. Otherwise it returns the
    problem objective. A merit value combines objectives into one scalar and applies the saved
    constraint penalty policy. Later landscape evaluations can call user callbacks again without
    changing completed solver counts. Recorded scalar histories follow the method's evaluation
    policy at their full designs.

    Parameters
    ----------
    result : OptimizationResult
        Result whose background landscape is plotted.

    Returns
    -------
    Callable[[np.ndarray], object]
        Function of a sample-major design matrix that returns one value per row.
    """
    if result.evaluation_options is not None:
        return result.merit_function
    return result.problem.objective


def _objective_grid(
    result: OptimizationResult,
    first: int,
    second: int,
    *,
    resolution: int,
    use_design_space_limits: bool,
    evaluate_objective: bool = True,
    include_constraints: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ConstraintValues | None]:
    """Evaluate a scalar objective, and optionally the constraints, on a two-dimensional grid.

    The function varies the two selected coordinates and holds all others at the initial design.
    It uses ``resolution`` positions per coordinate; at least two are required.
    It clips grid coordinates to the actual bounds, even when display limits include padding.
    It requires one finite scalar per grid point. If evaluation is disabled, it returns a
    zero-valued grid. It prefers the saved merit callback; otherwise it evaluates the problem
    objective.
    Merit values combine objectives into one scalar and apply the saved constraint penalty policy.
    These later callback evaluations do not alter completed solver counts.

    With ``include_constraints``, the function also returns the constraint values of the grid
    rows, for constraint boundaries. The merit already evaluates every constraint source of the
    problem on the grid, so the function returns the values of that same batch. The constraint
    callbacks then run once per grid row instead of twice. Without a merit (no saved
    ``evaluation_options``, or ``evaluate_objective`` False), the function evaluates the
    constraints once on the grid after the objective.

    The grid is a fixed coordinate slice. A projected path instead represents full recorded designs.
    When omitted coordinates change, a path point's recorded scalar can differ from its background
    value. The result's ``evaluation_options`` documents the saved scalarization and penalty policy.

    Parameters
    ----------
    result : OptimizationResult
        Result that supplies the problem, the initial design, and the plotted scalar.
    first, second : int
        Design coordinates on the x and y axes.
    resolution : int
        Number of grid positions per coordinate, at least two.
    use_design_space_limits : bool
        True spans the display limits from the bounds; False spans the recorded history.
    evaluate_objective : bool
        False skips the objective callbacks and returns zeros.
    include_constraints : bool
        True also returns the values of every constraint source of the problem on the grid.

    Returns
    -------
    x_grid, y_grid : np.ndarray
        Coordinate grids inside the bounds, shape (resolution, resolution).
    values : np.ndarray
        Finite scalar values on the grid, shape (resolution, resolution).
    constraints : ConstraintValues | None
        Constraint values with one row per grid point in NumPy row order of ``x_grid``, or None
        when ``include_constraints`` is False.

    Raises
    ------
    TypeError
        ``resolution`` is not an integer.
    ValueError
        ``resolution`` is below two, or the scalar is not one finite value per grid point.
    """
    if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)):
        raise TypeError("contour_resolution must be an integer.")
    if resolution < 2:
        raise ValueError("contour_resolution must be at least two.")
    x_limits = _design_limits(result, first, use_design_space_limits=use_design_space_limits)
    y_limits = _design_limits(result, second, use_design_space_limits=use_design_space_limits)
    x_values = np.clip(
        np.linspace(*x_limits, int(resolution)),
        result.problem.bounds.lower[first],
        result.problem.bounds.upper[first],
    )
    y_values = np.clip(
        np.linspace(*y_limits, int(resolution)),
        result.problem.bounds.lower[second],
        result.problem.bounds.upper[second],
    )
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    grid = np.repeat(result.initial_point.reshape(1, -1), x_grid.size, axis=0)
    grid[:, first] = x_grid.reshape(-1)
    grid[:, second] = y_grid.reshape(-1)
    constraints: ConstraintValues | None = None
    if not evaluate_objective:
        values = np.zeros(grid.shape[0])
    elif include_constraints and result.evaluation_options is not None:
        # The merit batch observes the constraints too, so the boundaries reuse that observation.
        merit, constraints = ObjectiveEvaluator(
            result.problem, result.evaluation_options
        ).values_and_constraints(grid)
        values = as_float_array(merit, name="objective").reshape(-1)
    else:
        values = as_float_array(_plot_objective(result)(grid), name="objective").reshape(-1)
    if values.size != grid.shape[0] or not np.all(np.isfinite(values)):
        raise ValueError("objective must return one finite scalar per contour point.")
    if include_constraints and constraints is None:
        constraints = result.problem.evaluate_constraints(grid)
    return x_grid, y_grid, values.reshape(x_grid.shape), constraints


def _plot_contour(
    axis: Axes,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    values: np.ndarray,
    **options: object,
) -> QuadContourSet:
    """Draw contour lines while retaining their caller-supplied artist identifier.

    Parameters
    ----------
    axis : Axes
        Axes receiving the contour collection.
    x_grid, y_grid, values : numpy.ndarray
        Coordinate grids and the corresponding scalar values.
    **options : object
        Matplotlib contour options, including an optional ``gid``. The
        identifier is applied to the returned collection because Matplotlib
        3.8 does not consume it as a contour keyword.

    Returns
    -------
    QuadContourSet
        Contour collection with its geometry, styles, and identifier retained.
    """
    identifier = cast(str | None, options.pop("gid", None))
    contour = axis.contour(x_grid, y_grid, values, **cast(dict[str, Any], options))
    contour.set_gid(identifier)
    return contour


DENSE_POINTS = 40
"""Point count above which a series drops its per-point markers and thins its line."""

FIELD_COLORMAP = LinearSegmentedColormap.from_list("designopt_field", ["#FFFFFF", "#CCD5DE"])
"""Light single-hue map of an objective background: white is low, slate grey is high."""

FIELD_LINE_COLOR = "#A3AEBA"
"""Color of the objective contour lines on the background field."""

ORDER_COLORMAP = LinearSegmentedColormap.from_list(
    "designopt_order", ["#9DBAD8", item_color(0), "#1B3350"]
)
"""Single-hue blue map of an order (iteration): light is early, dark is late."""

ORDER_EDGE_COLOR = "#1B3350"
"""Edge of a marker colored by order, so its light early shades stay visible on white."""


def _figure_context(owns_figure: bool) -> AbstractContextManager[object]:
    """Return the style context of a plot that creates its own figure.

    Parameters
    ----------
    owns_figure : bool
        True when the plot creates the figure; False when it draws into axes of the caller.

    Returns
    -------
    AbstractContextManager[object]
        ``matplotlib.pyplot.rc_context(figure_style())`` for an owned figure, which sets the
        Computer Modern font, the item color cycle, and constrained layout. A context that
        changes nothing for caller axes, which keep the font and sizes of the caller.

    Notes
    -----
    Matplotlib copies most settings into a figure, axes, or text when it creates them. A plot
    therefore creates its figure, axes, and texts inside this context.
    """
    if owns_figure:
        return plt.rc_context(cast(Any, figure_style()))
    return nullcontext()


def _finish_owned_figure(figure: Figure) -> None:
    """Fix the tick font of an owned figure and keep every legend inside the figure.

    Parameters
    ----------
    figure : Figure
        Figure created inside :func:`_figure_context`, with all of its panels.

    Returns
    -------
    None
        The function gives every tick label the Computer Modern font, so tick labels that
        Matplotlib creates later, outside the style context, keep it. It then removes legend
        columns until each legend ends inside the figure.

    Notes
    -----
    A legend chooses its columns before the layout places the panels, and the constrained
    layout does not move a legend that runs past the figure. One layout pass after all panels
    exist shows where each legend ends; a legend with fewer columns is narrower.
    """
    for axis in figure.axes:
        axis.tick_params(labelfontfamily="cmr10")
    _fit_legends(figure)


def _fit_legends(figure: Figure) -> None:
    """Remove legend columns until every legend of a figure ends inside the figure.

    Parameters
    ----------
    figure : Figure
        Figure with a constrained layout and all of its panels and legends.

    Returns
    -------
    None
        The function changes the column count of overflowing legends in place. A figure
        without a layout engine is left unchanged.
    """
    if figure.get_layout_engine() is None:
        return
    width = figure.get_window_extent().width
    # A legend that runs past the figure collapses the constrained layout, so the first step
    # narrows such legends without a layout pass; a legend measures itself without one.
    for axis in figure.axes:
        legend = axis.get_legend()
        while legend is not None and legend.get_window_extent().x1 > 0.98 * width:
            legend = _narrower_legend(legend)
    figure.draw_without_rendering()
    right = figure.get_window_extent().x1
    for axis in figure.axes:
        legend = axis.get_legend()
        while legend is not None and legend.get_window_extent().x1 > right:
            legend = _narrower_legend(legend)
            if legend is not None:
                figure.draw_without_rendering()


END_OF_RUN_ENTRIES: tuple[str, ...] = ("final", "accepted step", "selected")
"""Starts of legend entries that name a result of the whole run or search."""


def _mark_end_of_run_entries(figure: Figure) -> None:
    """Mark legend entries of an animation that name a result shown only at the end.

    Parameters
    ----------
    figure : Figure
        Animated figure whose legends are complete.

    Returns
    -------
    None
        The function appends ``" (at end)"`` to each legend entry that starts with one of
        :data:`END_OF_RUN_ENTRIES`, such as the final design, the final value, or the accepted
        step, in place.

    Notes
    -----
    A legend lists every series once, also in early frames that do not show the final design
    or the accepted step yet. The mark tells the reader that such an entry describes the end
    of the run, not the current frame.
    """
    for axis in figure.axes:
        legend = axis.get_legend()
        if legend is None:
            continue
        for text in legend.get_texts():
            label = text.get_text()
            end_of_run = label.startswith(END_OF_RUN_ENTRIES) or label.startswith(
                ("accepted (", "no-motion")
            )
            if (end_of_run or label == "accepted") and not label.endswith("(at end)"):
                text.set_text(f"{label} (at end)")
    # The longer entries can push a legend past the figure edge.
    _fit_legends(figure)


def _contour_levels(values: np.ndarray, levels: int | Sequence[float]) -> int | list[float]:
    """Resolve a requested number of contour levels into level values at value quantiles.

    Parameters
    ----------
    values : np.ndarray
        Sampled scalar field, any shape.
    levels : int | Sequence[float]
        Number of levels, or explicit increasing level values.

    Returns
    -------
    int | list[float]
        Explicit levels unchanged. For a count, about that many levels at evenly spaced
        quantiles of the finite samples, rounded to three significant digits and strictly
        inside the sampled range. The count itself when the field is constant or the rounding
        leaves fewer than two levels; Matplotlib then chooses the levels.

    Notes
    -----
    Evenly spaced values put most levels where the field is steep and few where it is flat,
    for example none inside the curved valley of a Rosenbrock function. Quantile levels give
    each band between two levels about the same area of the plotted slice, so the shape of
    the field stays visible everywhere. The bands therefore do not have equal value steps;
    the colorbar and the level labels state the values.
    """
    if isinstance(levels, (bool, np.bool_)) or not isinstance(levels, (int, np.integer)):
        return list(np.asarray(levels, dtype=np.float64).reshape(-1))
    count = int(levels)
    finite = np.asarray(values, dtype=np.float64)[np.isfinite(values)]
    if count < 1 or finite.size == 0 or not float(np.max(finite)) > float(np.min(finite)):
        return count
    low, high = float(np.min(finite)), float(np.max(finite))
    quantiles = np.quantile(finite, np.linspace(0.0, 1.0, count + 2)[1:-1])
    rounded = np.unique([float(f"{value:.3g}") for value in quantiles])
    inside = rounded[(rounded > low) & (rounded < high)]
    return [float(value) for value in inside] if inside.size >= 2 else count


def _plot_objective_contour(
    axis: Axes,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    values: np.ndarray,
    *,
    levels: int | Sequence[float],
    options: Mapping[str, object] | None,
) -> tuple[QuadContourSet | None, QuadContourSet]:
    """Draw an objective background: a light filled field under thin contour lines.

    Parameters
    ----------
    axis : Axes
        Two-dimensional axes receiving the background.
    x_grid, y_grid, values : np.ndarray
        Coordinate grids and finite field values of equal shape.
    levels : int | Sequence[float]
        Number of levels, resolved at value quantiles by :func:`_contour_levels`, or explicit
        increasing level values.
    options : Mapping[str, object] | None
        Caller contour-line options, which replace the defaults. A ``cmap`` option replaces
        the default single line color, and a ``levels`` option replaces ``levels``.

    Returns
    -------
    filled : QuadContourSet | None
        Filled bands behind the data, or None for a constant field.
    lines : QuadContourSet
        Contour lines at the resolved levels.

    Notes
    -----
    The field uses a light single-hue map (white is low, slate grey is high), so the
    item colors and the green and red of feasibility stay readable on top. The fill adds
    the lowest and highest sample to the levels, so every grid cell is filled. Each band
    between two levels takes the next shade, independent of the value step, so quantile
    levels give an even shading from the lowest to the highest band.
    """
    overrides = {} if options is None else dict(options)
    # Caller levels in the contour options replace the requested levels.
    requested = cast(int | Sequence[float], overrides.pop("levels", levels))
    resolved = _contour_levels(values, requested)
    filled: QuadContourSet | None = None
    low, high = float(np.min(values)), float(np.max(values))
    if high > low:
        fill_levels: int | np.ndarray = (
            resolved
            if isinstance(resolved, int)
            else np.unique(np.concatenate(([low], np.asarray(resolved), [high])))
        )
        # The colormap takes at least one color per band, also for hundreds of levels.
        bands = 1 if isinstance(fill_levels, int) else max(1, len(fill_levels) - 1)
        field_colors = FIELD_COLORMAP.resampled(max(FIELD_COLORMAP.N, bands))
        band_norm = (
            None if isinstance(fill_levels, int) else BoundaryNorm(fill_levels, field_colors.N)
        )
        filled = axis.contourf(
            x_grid,
            y_grid,
            values,
            levels=fill_levels,
            cmap=field_colors,
            norm=band_norm,
            zorder=0.1,
        )
    defaults: dict[str, object] = {"linewidths": 0.5, "zorder": 0.2}
    if "cmap" not in overrides:
        defaults["colors"] = FIELD_LINE_COLOR
    lines = _plot_contour(
        axis, x_grid, y_grid, values, levels=resolved, **_artist_options(defaults, overrides)
    )
    return filled, lines


def _field_colorbar(
    figure: Figure,
    axis: Axes,
    filled: QuadContourSet | None,
    lines: QuadContourSet,
    label: str,
    *,
    quantile_levels: bool = False,
) -> None:
    """Add a colorbar for an objective background, with its contour lines marked.

    Parameters
    ----------
    figure : Figure
        Figure that owns ``axis``.
    axis : Axes
        Axes of the background; the colorbar takes room from it.
    filled : QuadContourSet | None
        Filled bands, or None for a constant field.
    lines : QuadContourSet
        Contour lines drawn on the colorbar.
    label : str
        Name of the plotted scalar.
    quantile_levels : bool
        True adds "levels at quantiles" to the label, because the bands then have unequal
        value steps.

    Returns
    -------
    None
        The function adds the colorbar. Bands have equal height; the ticks name every band
        limit, including the lowest and highest sampled value, with three significant digits.
    """
    colorbar = figure.colorbar(
        filled if filled is not None else lines,
        ax=axis,
        label=f"{label}, levels at quantiles" if quantile_levels else label,
    )
    colorbar.ax.tick_params(labelsize=0.85 * plt.rcParams["font.size"])
    if filled is not None:
        colorbar.add_lines(lines)
        # Every band limit is a tick when they fit; otherwise every second one, always with
        # the lowest and the highest sampled value.
        levels = list(filled.levels)
        stride = 1 if len(levels) <= 9 else 2
        ticks = levels[::stride]
        if ticks[-1] != levels[-1]:
            ticks.append(levels[-1])
        colorbar.set_ticks(ticks)
    colorbar.outline.set_edgecolor("#9A9A9A")
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: _number(value, trailing_zeros=False))
    )


def _scalar_name(result: OptimizationResult) -> str:
    """Name the scalar that a background of a result shows.

    Parameters
    ----------
    result : OptimizationResult
        Result whose background is drawn.

    Returns
    -------
    str
        ``"merit"`` when the saved evaluation policy adds constraint penalties to the
        objective, otherwise ``"objective"``.
    """
    if result.evaluation_options is not None and result.problem.has_constraints:
        return "merit"
    return "objective"


def _legend_above(
    axis: Axes,
    handles: Sequence[Artist] | None = None,
    labels: Sequence[str] | None = None,
    *,
    title: str | None = None,
    max_columns: int = 3,
    heading: bool = True,
    width_factor: float = 1.2,
) -> Legend | None:
    """Place the legend of one axes above it, outside the data, in columns that fit.

    Parameters
    ----------
    axis : Axes
        Axes whose legend is placed.
    handles : Sequence[Artist] | None
        Legend symbols; None collects the labeled artists of the axes.
    labels : Sequence[str] | None
        Entry texts; None uses the labels of ``handles``.
    title : str | None
        Optional left-aligned legend title.
    max_columns : int
        Largest number of columns.
    heading : bool
        True sets the title in the panel-title size, as the name of the panel; False sets it
        in the legend size, as a note about the panel.
    width_factor : float
        Largest legend width as a multiple of the axes width; a panel with a colorbar beside it
        can take a wider legend.

    Returns
    -------
    Legend | None
        The new legend, or None when there is nothing to list.

    Notes
    -----
    The function tries the most columns first and keeps the first legend whose measured
    entries are at most ``width_factor`` times the axes width (the title is not counted), so the
    entries do not run far past the axes and the legend takes few rows. Scatter symbols in the
    legend keep their plotted size between 24 and 70 square points, so the small markers of a
    large population stay readable there, and every symbol is visible, also for a marker set
    that waits hidden for its first frame.
    A legend above the axes never covers data. The constrained layout reserves its height.
    :func:`_finish_owned_figure` removes columns of a legend that the finished layout pushes
    past the right edge of the figure.
    """
    if handles is None:
        found_handles, found_labels = axis.get_legend_handles_labels()
        handles, labels = found_handles, found_labels
    elif labels is None:
        labels = [str(handle.get_label()) for handle in handles]
    if not handles:
        return None
    assert labels is not None
    box = axis.get_window_extent()
    root = axis.get_figure(root=True)
    figure_width = box.x1 if root is None else root.get_window_extent().width
    # The legend starts at the left edge of the axes and must also end inside the figure.
    limit = min(width_factor * box.width, figure_width - box.x0 - 6.0)
    chosen = 1
    for columns in range(min(max_columns, len(handles)), 0, -1):
        # Balanced rows: the same row count with the fewest columns.
        rows = int(np.ceil(len(handles) / columns))
        if int(np.ceil(len(handles) / rows)) != columns:
            continue
        chosen = columns
        # The entries decide the columns; a long title note may run wider than them.
        trial = _build_legend(axis, handles, labels, columns, None, heading)
        if trial.get_window_extent().width <= limit:
            break
    return _build_legend(axis, handles, labels, chosen, title, heading)


_LEGEND_SOURCES: WeakKeyDictionary[Legend, tuple[list[Artist], int, bool]] = WeakKeyDictionary()
"""Plotted artists, column count, and title style of each legend built by this module."""


def _build_legend(
    axis: Axes,
    handles: Sequence[Artist],
    labels: Sequence[str],
    columns: int,
    title: str | None,
    heading: bool,
    fonts: tuple[FontProperties, FontProperties | None] | None = None,
) -> Legend:
    """Build the legend above one axes with a given number of columns.

    Parameters
    ----------
    axis : Axes
        Axes whose legend is built; an earlier legend of the axes is replaced.
    handles : Sequence[Artist]
        Plotted artists that the legend lists.
    labels : Sequence[str]
        Entry texts.
    columns : int
        Positive number of columns.
    title : str | None
        Left-aligned title, or None.
    heading : bool
        True sets the title in the panel-title size; False in the legend size.
    fonts : tuple[FontProperties, FontProperties | None] | None
        Entry and title fonts of a legend that this one replaces, or None for the fonts of the
        current style. A rebuilt legend can be built after its style context has ended.

    Returns
    -------
    Legend
        The new legend. Matplotlib lays out the columns of a legend once, when it is built,
        so a legend with another column count is a new legend.
    """
    entry_font, title_font = fonts if fonts is not None else (None, None)
    legend = axis.legend(
        handles,
        labels,
        prop=entry_font,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncols=columns,
        frameon=False,
        borderaxespad=0.2,
        handlelength=1.6,
        handletextpad=0.5,
        columnspacing=1.2,
        alignment="left",
    )
    if title is not None:
        legend.set_title(
            title,
            prop=title_font
            or FontProperties(
                size=plt.rcParams["axes.titlesize" if heading else "legend.fontsize"]
            ),
        )
    for symbol in legend.legend_handles:
        if symbol is None:
            continue
        # A legend symbol copies the visibility of its artist, and an empty marker set
        # waits hidden for its first frame; the key itself stays visible.
        symbol.set_visible(True)
        # Scatter symbols take their plotted size within readable limits, so the small
        # markers of a large population still show and large markers stay compact.
        if isinstance(symbol, PathCollection):
            sizes = symbol.get_sizes()
            plotted = float(sizes[0]) if len(sizes) else 30.0
            symbol.set_sizes([float(np.clip(plotted, 24.0, 70.0))])
    _LEGEND_SOURCES[legend] = (list(handles), columns, heading)
    return legend


def _narrower_legend(legend: Legend) -> Legend | None:
    """Rebuild a legend of this module with one column fewer.

    Parameters
    ----------
    legend : Legend
        Legend built by :func:`_build_legend`; its current entry texts and title are kept.

    Returns
    -------
    Legend | None
        The narrower legend, or None for a one-column legend or a legend of another origin.
    """
    source = _LEGEND_SOURCES.get(legend)
    axis = legend.axes
    if source is None or source[1] <= 1 or axis is None:
        return None
    handles, columns, heading = source
    title = legend.get_title().get_text() or None
    labels = [text.get_text() for text in legend.get_texts()]
    texts = legend.get_texts()
    if not texts:
        return _build_legend(axis, handles, labels, columns - 1, title, heading)
    fonts = (
        texts[0].get_fontproperties().copy(),
        legend.get_title().get_fontproperties().copy() if title is not None else None,
    )
    return _build_legend(axis, handles, labels, columns - 1, title, heading, fonts)


def _iteration_axis(axis: Axes) -> None:
    """Label an iteration axis and keep its ticks on whole iterations.

    Parameters
    ----------
    axis : Axes
        Axes whose x axis counts iterations.

    Returns
    -------
    None
        The function sets the label and an integer tick locator in place.
    """
    axis.set_xlabel("iteration")
    # At most six whole-number ticks, so long histories do not crowd the axis.
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))


def _log_if_wide(axis: Axes, values: ArrayLike, *, which: Literal["x", "y"] = "y") -> bool:
    """Use a logarithmic axis when positive values span more than two decades.

    Parameters
    ----------
    axis : Axes
        Axes whose scale may change.
    values : ArrayLike
        Plotted values of that axis; nonfinite entries are ignored.
    which : {"x", "y"}
        Axis to change.

    Returns
    -------
    bool
        True when the axis became logarithmic. Values that are not all positive, or that span
        two decades or less, keep the linear axis.
    """
    finite = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2 or np.any(finite <= 0.0) or float(finite.max() / finite.min()) <= 100.0:
        return False
    if which == "y":
        axis.set_yscale("log")
    else:
        axis.set_xscale("log")
    return True


def _draw_design_path(
    axis: Axes,
    points: np.ndarray,
    *,
    path_options: Mapping[str, object] | None,
    label: str = "design path",
    with_ends: bool = True,
) -> tuple[Artist, ...]:
    """Draw a recorded design path in one projection, with its start and its end marked.

    Parameters
    ----------
    axis : Axes
        Two-dimensional axes.
    points : np.ndarray
        Projected path, shape (n_points, 2), in recorded order.
    path_options : Mapping[str, object] | None
        Caller line options that replace the defaults of the path line.
    label : str
        Legend name of the path.
    with_ends : bool
        True adds an open circle at the start and an open dark diamond around the end, so the
        marker of the final design stays visible inside it.

    Returns
    -------
    tuple[Artist, ...]
        Path line, then the start and end markers when drawn.

    Notes
    -----
    A short path shows each recorded design as a marker. A path with more than
    :data:`DENSE_POINTS` designs becomes a thin line without markers, so overlapping markers do
    not hide the route; the start and end markers still locate its two ends.
    """
    dense = points.shape[0] > DENSE_POINTS
    color = item_color(0)
    defaults: dict[str, object] = {
        "color": color,
        "linewidth": 1.0 if dense else 1.5,
        "marker": "None" if dense else "o",
        "markersize": 4.0,
        "markerfacecolor": color,
        "markeredgecolor": "white",
        "markeredgewidth": 0.5,
        "zorder": 3.0,
        "label": label,
    }
    (line,) = axis.plot(points[:, 0], points[:, 1], **_artist_options(defaults, path_options))
    if not with_ends:
        return (line,)
    (start,) = axis.plot(
        points[:1, 0],
        points[:1, 1],
        linestyle="None",
        marker="o",
        markersize=8.0,
        markerfacecolor="white",
        markeredgecolor=NEUTRAL_COLOR,
        markeredgewidth=1.5,
        zorder=3.5,
        clip_on=False,
        in_layout=False,
        label="start",
    )
    (end,) = axis.plot(
        points[-1:, 0],
        points[-1:, 1],
        linestyle="None",
        marker="D",
        markersize=9.0,
        markerfacecolor="none",
        markeredgecolor=NEUTRAL_COLOR,
        markeredgewidth=1.6,
        zorder=3.6,
        clip_on=False,
        in_layout=False,
        label="final",
    )
    return line, start, end


def _set_marker_offsets(collection: PathCollection, offsets: ArrayLike) -> PathCollection:
    """Set the positions of a marker collection, and hide it while it has none.

    Parameters
    ----------
    collection : PathCollection
        Scatter markers, which can be drawn without clipping.
    offsets : ArrayLike
        Marker positions, shape (n_markers, 2); zero rows are allowed.

    Returns
    -------
    PathCollection
        The same collection.

    Notes
    -----
    Matplotlib draws the marker shape of an empty collection once at the display origin. The
    axes clip that marker away, but markers drawn without clipping, so that a design on a bound
    stays whole, would show it in the lower-left corner of the figure. Hiding an empty
    collection avoids that stray marker.
    """
    points = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
    collection.set_offsets(points)
    collection.set_visible(points.shape[0] > 0)
    return collection


def _order_norm(count: int) -> Normalize:
    """Return the color scale of a recorded order, from the first to the last index.

    Parameters
    ----------
    count : int
        Number of ordered items, at least one.

    Returns
    -------
    Normalize
        Linear map of ``[0, count - 1]`` onto :data:`ORDER_COLORMAP`.
    """
    return Normalize(0.0, float(max(count - 1, 1)))


def _infeasible_region(
    axis: Axes,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    inequality: np.ndarray,
) -> Artist | None:
    """Shade the part of a slice where at least one inequality constraint is violated.

    Parameters
    ----------
    axis : Axes
        Two-dimensional axes.
    x_grid, y_grid : np.ndarray
        Coordinate grids, shape (n_rows, n_columns).
    inequality : np.ndarray
        Inequality residuals with one row per grid point in NumPy row order, shape
        (n_rows * n_columns, n_constraints); ``c > 0`` violates a constraint.

    Returns
    -------
    Artist | None
        Hatched red region, labeled ``"infeasible region"``; None without inequality
        columns or without a violated grid point.

    Notes
    -----
    Red marks infeasible designs, and the hatching keeps the region visible in grayscale.
    Equality constraints hold only on their boundary curves, so the shading omits them.
    The region is sampled on the grid, like the boundaries, and ignores solver tolerances.
    """
    if inequality.size == 0:
        return None
    largest = np.max(inequality, axis=1).reshape(x_grid.shape)
    if not np.any(largest > 0.0):
        return None
    region = axis.contourf(
        x_grid,
        y_grid,
        largest,
        levels=[0.0, max(float(np.max(largest)), 1e-300) * 2.0],
        colors="none",
        hatches=["///"],
        zorder=0.3,
    )
    region.set_facecolor(to_rgba(BAD_COLOR, 0.06))
    region.set_edgecolor(to_rgba(BAD_COLOR, 0.45))
    if hasattr(region, "set_hatchcolor"):
        region.set_hatchcolor(to_rgba(BAD_COLOR, 0.45))
    region.set_linewidth(0.0)
    region.set_label("infeasible region")
    return region


def _constraint_grids(
    points: np.ndarray,
    constraints: Callable[[np.ndarray], object],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate an explicit constraint callback on a contour grid.

    The function normalizes inequalities and equalities into separate matrices with one row per
    sample. It represents an absent constraint kind with zero columns. The constraint sources of
    the problem come from :func:`_objective_grid` with ``include_constraints`` instead.

    Parameters
    ----------
    points : np.ndarray
        Grid designs, shape (n_points, n_variables).
    constraints : Callable[[np.ndarray], object]
        Callback returning inequalities or an ``(inequality, equality)`` pair.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Finite inequality and equality residuals, each with n_points rows.

    Raises
    ------
    ValueError
        The callback returns a tuple of another length or a residual group that cannot align
        with the grid rows.
    """
    raw = constraints(points)
    if isinstance(raw, tuple):
        if len(raw) != 2:
            raise ValueError(
                "constraints must return inequalities or an (inequality, equality) pair."
            )
        inequality_raw, equality_raw = raw
    else:
        inequality_raw, equality_raw = raw, np.empty((points.shape[0], 0))
    inequality = normalize_constraint_matrix(
        inequality_raw, points.shape[0], name="inequality constraints"
    )
    equality = normalize_constraint_matrix(
        equality_raw, points.shape[0], name="equality constraints"
    )
    return inequality, equality


def plot_constraint_boundaries_2d(
    ax: Axes,
    x_grid: ArrayLike,
    y_grid: ArrayLike,
    inequality_values: ArrayLike | None = None,
    equality_values: ArrayLike | None = None,
    *,
    inequality_options: Mapping[str, object] | None = None,
    equality_options: Mapping[str, object] | None = None,
) -> tuple[tuple[QuadContourSet, ...], tuple[QuadContourSet, ...]]:
    """Add sampled constraint boundaries to existing two-dimensional axes.

    The function returns one zero-contour handle per constraint, with separate inequality and
    equality tuples.
    Existing axes content remains. Default inequality boundaries are solid dark grey lines;
    equality boundaries are dashed purple lines. Red is kept for infeasible designs, and a
    boundary is not a design. Each boundary has a numbered label, starting at one.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Caller-owned axes receiving the boundaries. This function creates no figure.
    x_grid, y_grid : array_like, shape (n_rows, n_columns)
        Matching finite real coordinate grids, each with at least two rows and columns.
        A typical input comes from ``numpy.meshgrid``.
    inequality_values, equality_values : array_like or None, optional
        Finite real constraint residuals with shape ``(x_grid.size, n_constraints)``.
        Row k corresponds to ``[x_grid.ravel()[k], y_grid.ravel()[k]]`` in NumPy row order.
        A vector holds one constraint. A scalar applies at every grid point.
        None or an empty array means that the corresponding constraint kind is absent.
    inequality_options, equality_options : Mapping[str, object] or None, optional
        Matplotlib contour styles, including colors, linewidths, gid, and label.
        Defaults use width 1.6 and identifiers ``OptimizationInequalityConstraintBoundary``
        and ``OptimizationEqualityConstraintBoundary``. Contour levels are fixed at zero.

    Returns
    -------
    inequality_handles, equality_handles : tuple of matplotlib.contour.QuadContourSet
        Handles in constraint-column order. An absent constraint kind returns an empty tuple.
        Default labels are ``inequality boundary <k>`` and ``equality boundary <k>``.
        A handle can contain empty paths when the grid does not cross its zero level.
        Each handle's ``legend_elements()`` method supplies Matplotlib legend symbols.

    Raises
    ------
    ValueError
        Grids are mismatched, too small, complex, or nonfinite; residuals do not align or are
        nonfinite; or style options try to change the zero contour level.

    Notes
    -----
    A residual is a constraint's signed value: ``c <= 0`` for inequalities and ``ceq = 0``
    for equalities. A boundary is the set of points where that value is zero, its zero level set.
    Matplotlib interpolates between sampled grid points. A coarse grid can miss a small region
    or a crossing between points of the same sign. An equality that touches zero without a sign
    change, such as ``(x - y)**2``, need not produce a drawn boundary.
    These contours omit nonzero solver acceptance tolerances and describe only the supplied slice.
    """

    x_values = as_float_array(x_grid, name="x_grid", ndim=2)
    y_values = as_float_array(y_grid, name="y_grid", ndim=2)
    if (
        x_values.shape != y_values.shape
        or min(x_values.shape) < 2
        or not np.all(np.isfinite(x_values))
        or not np.all(np.isfinite(y_values))
    ):
        raise ValueError("x_grid and y_grid must be matching finite grids of at least 2 by 2.")
    residuals = (
        normalize_constraint_matrix(
            inequality_values, x_values.size, name="inequality constraints"
        ),
        normalize_constraint_matrix(equality_values, x_values.size, name="equality constraints"),
    )
    styles = (
        _artist_options(
            {
                "colors": NEUTRAL_COLOR,
                "linewidths": 1.6,
                "gid": "OptimizationInequalityConstraintBoundary",
            },
            inequality_options,
        ),
        _artist_options(
            {
                "colors": item_color(3),
                "linewidths": 1.6,
                "linestyles": "dashed",
                "gid": "OptimizationEqualityConstraintBoundary",
            },
            equality_options,
        ),
    )
    if any("levels" in options for options in styles):
        raise ValueError("constraint boundary levels are fixed at zero.")
    groups: list[tuple[QuadContourSet, ...]] = []
    for values, options, kind in zip(residuals, styles, ("inequality", "equality"), strict=True):
        label = options.pop("label", None)
        handles: list[QuadContourSet] = []
        for index in range(values.shape[1]):
            handle = _plot_contour(
                ax,
                x_values,
                y_values,
                values[:, index].reshape(x_values.shape),
                levels=[0.0],
                **options,
            )
            handle.set_label(f"{kind} boundary {index + 1}" if label is None else str(label))
            handles.append(handle)
        groups.append(tuple(handles))
    return groups[0], groups[1]


def _history_renderer(renderer: str) -> HistoryRenderer:
    """Validate and normalize a history-drawing routine name.

    The function normalizes the drawing routine name with case-insensitive matching.
    It rejects names outside the supported line, step, stem, and logarithmic drawing routines.

    A renderer is the drawing routine used for a data series.
    Line, step, and stem routines connect or mark samples differently; logarithmic routines
    change axis scales.

    Parameters
    ----------
    renderer : str
        ``"line"``, ``"stairs"``, ``"stem"``, ``"semilogx"``, ``"semilogy"``, or ``"loglog"``,
        in any letter case.

    Returns
    -------
    HistoryRenderer
        Lowercase renderer name.

    Raises
    ------
    ValueError
        The name is not supported.
    """
    normalized = renderer.casefold()
    supported = {"line", "stairs", "stem", "semilogx", "semilogy", "loglog"}
    if normalized not in supported:
        raise ValueError(f"line_type must be one of {sorted(supported)}.")
    return cast(HistoryRenderer, normalized)


def _plot_history(
    axis: Axes,
    x_values: np.ndarray,
    y_values: np.ndarray,
    *,
    line_type: HistoryRenderer = "line",
    options: Mapping[str, object] | None = None,
) -> tuple[Artist, ...]:
    """Render each configured history on its matching axes.

    The function treats each value column as a separate history with one row per x coordinate.
    It dispatches to the selected Matplotlib line, step, stem, or logarithmic plotting function.

    Parameters
    ----------
    axis : Axes
        Target axes.
    x_values : np.ndarray
        Iteration identifiers or other x coordinates, shape (n_points,).
    y_values : np.ndarray
        One history, shape (n_points,), or several, shape (n_points, n_series).
    line_type : HistoryRenderer
        Normalized renderer name. ``"stairs"`` draws post steps.
    options : Mapping[str, object] | None
        Matplotlib artist options for every series.

    Returns
    -------
    tuple[Artist, ...]
        Created artists; a stem series adds its marker, stem, and baseline artists.

    Raises
    ------
    ValueError
        ``y_values`` does not have one row per x value.
    """
    x = np.asarray(x_values, dtype=np.float64).reshape(-1)
    y = np.asarray(y_values, dtype=np.float64)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    if y.ndim != 2 or y.shape[0] != x.size:
        raise ValueError("history values must have one row per x value.")
    keyword_options = _artist_options({}, options)
    artists: list[Artist] = []
    for column in range(y.shape[1]):
        values = y[:, column]
        if line_type == "line":
            created = axis.plot(x, values, **keyword_options)
        elif line_type == "stairs":
            created = axis.step(x, values, where="post", **keyword_options)
        elif line_type == "semilogx":
            created = axis.semilogx(x, values, **keyword_options)
        elif line_type == "semilogy":
            created = axis.semilogy(x, values, **keyword_options)
        elif line_type == "loglog":
            created = axis.loglog(x, values, **keyword_options)
        else:
            stem = axis.stem(x, values)
            _style_stem(stem, keyword_options)
            artists.extend((stem.markerline, stem.stemlines, stem.baseline))
            continue
        artists.extend(created)
    return tuple(artists)


def _style_stem(container: StemContainer, options: Mapping[str, object]) -> None:
    """Apply consistent colors and markers to a Matplotlib stem container.

    The function applies marker selection to the marker artist.
    It applies the remaining line options to markers and vertical stems.

    A stem plot draws each sample as a marker connected vertically to a baseline.
    Its container groups those drawable parts.

    Parameters
    ----------
    container : StemContainer
        Existing Matplotlib stem artists to modify.
    options : Mapping[str, object]
        Artist properties. The ``marker`` properties (``marker``, ``markersize``, and the other
        ``marker...`` names) apply only to markers. Other properties apply to markers and
        vertical stems.

    Returns
    -------
    None
        The function styles the existing artists in place and leaves the baseline unchanged.
    """
    line_options = dict(options)
    marker = line_options.pop("marker", None)
    if marker is not None:
        container.markerline.set_marker(cast(Any, marker))
    # Marker properties exist only on the marker line, not on the stem collection.
    marker_options = {
        key: line_options.pop(key)
        for key in tuple(line_options)
        if key.startswith("marker") or key == "drawstyle"
    }
    container.markerline.set(**marker_options)
    for artist in (container.markerline, container.stemlines):
        artist.set(**line_options)


def _population_iterations(result: PopulationOptimizationResult) -> tuple[PopulationIteration, ...]:
    """Return retained population iteration records in history order.

    The function filters the retained history by ``PopulationIteration`` type and preserves
    record order.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result with retained history, which can contain other iteration-record types.

    Returns
    -------
    tuple[PopulationIteration, ...]
        Matching retained records in history order. Empty history returns an empty tuple.
    """
    return tuple(item for item in result.history if isinstance(item, PopulationIteration))


def _population_start(
    result: PopulationOptimizationResult, frames: Sequence[PopulationIteration], frame: int
) -> np.ndarray:
    """Resolve an actual pre-step population, rejecting unavailable sparse transitions.

    The function prefers the record's starting population.
    Otherwise it uses the initial population for iteration one or the preceding consecutive
    generation. It rejects sparse transitions when their starting population cannot be
    reconstructed.

    Parameters
    ----------
    result : PopulationOptimizationResult
        Result that supplies the initial population.
    frames : Sequence[PopulationIteration]
        Retained generation records, in history order.
    frame : int
        Index into ``frames``.

    Returns
    -------
    np.ndarray
        Population before the generation of ``frames[frame]``, shape (n_population,
        n_variables).

    Raises
    ------
    ValueError
        Sparse history removed the preceding generation, and the record keeps no starting
        population. The plot would then show a population that the solver did not use.
    """
    record = frames[frame]
    if record.starting_population is not None:
        return record.starting_population
    if record.iteration == 1:
        return result.initial_population
    if frame > 0 and frames[frame - 1].iteration + 1 == record.iteration:
        return frames[frame - 1].population
    raise ValueError("starting_population is required to plot a sparse population transition.")


def _finalize_plot(
    result: PlotResult,
    options: PlotOptions | None,
    default_filename: str,
    *,
    legend_handles: Mapping[Axes, Sequence[Artist]] | None = None,
) -> PlotResult:
    """Apply local Matplotlib options and optionally save and close a figure.

    The function applies styles to this figure, its data axes, and existing line artists.
    It uses explicit legend symbols for selected axes when automatic discovery cannot represent
    them. It requires a supplied save resolution to be ``"figure"`` or finite and positive.
    If a save path is supplied, it creates the directory and exports the figure. The export
    replaces an existing file through a staged temporary file, so a failed export keeps the
    previous bytes. The function closes the figure only when saving occurred and the close option
    is enabled.

    Parameters
    ----------
    result : PlotResult
        Figure and axes of a finished plot.
    options : PlotOptions | None
        Styles and save settings, or None to return ``result`` unchanged.
    default_filename : str
        File name used when ``save_path`` has no suffix and therefore names a folder.
    legend_handles : Mapping[Axes, Sequence[Artist]] | None, optional
        Explicit legend symbols for selected axes. Other axes use automatic artist discovery.
        References to plotted lines keep legend colors consistent with later line styling.

    Returns
    -------
    PlotResult
        ``result``, after styling and optional saving.

    Raises
    ------
    ValueError
        The save resolution ``dpi`` is not ``"figure"`` and not finite and positive.
    """

    if options is None:
        return result
    if options.figure_options is not None:
        result.figure.set(**dict(options.figure_options))
    requested_dpi = (options.save_options or {}).get("dpi")
    if requested_dpi is not None and not (
        isinstance(requested_dpi, str) and requested_dpi == "figure"
    ):
        dpi = _as_real_scalar(requested_dpi, name="dpi")
        if not np.isfinite(dpi) or dpi <= 0.0:
            raise ValueError("dpi must be finite and positive")
    for axis in result.axes:
        if options.axes_options is not None:
            axis.set(**dict(options.axes_options))
        for line in axis.lines:
            if options.line_options is not None:
                line.set(**dict(options.line_options))
        axis.tick_params(labelsize=options.axis_font_size)
        axis.xaxis.label.set_fontsize(options.axis_font_size)
        axis.yaxis.label.set_fontsize(options.axis_font_size)
        axis.title.set_fontsize(options.title_font_size)
        if options.title_options is not None:
            axis.title.set(**dict(options.title_options))
        if options.xlabel_options is not None:
            axis.xaxis.label.set(**dict(options.xlabel_options))
        if options.ylabel_options is not None:
            axis.yaxis.label.set(**dict(options.ylabel_options))
        if isinstance(axis, Axes3D) and options.zlabel_options is not None:
            axis.zaxis.label.set(**dict(options.zlabel_options))
        _set_grid(axis, options.show_grid)
        legend = axis.get_legend()
        if legend is not None and options.legend_options is not None:
            caller = dict(options.legend_options)
            legend_defaults: dict[str, object] = {}
            # The rebuilt legend keeps the displayed entries (including counts written per
            # frame), the title note, and the fonts of the original. Caller font sizes apply to
            # copies of those fonts, because Matplotlib rejects a size beside font properties.
            source = _LEGEND_SOURCES.get(legend)
            if legend_handles is not None and axis in legend_handles:
                legend_defaults["handles"] = legend_handles[axis]
            elif source is not None:
                legend_defaults["handles"] = source[0]
            if "handles" in legend_defaults and "handles" not in caller:
                legend_defaults["labels"] = [text.get_text() for text in legend.get_texts()]
            if legend.get_title().get_text():
                legend_defaults["title"] = legend.get_title().get_text()
                title_font = legend.get_title().get_fontproperties().copy()
                if "title_fontsize" in caller:
                    title_font.set_size(caller.pop("title_fontsize"))
                legend_defaults["title_fontproperties"] = title_font
            if legend.get_texts():
                entry_font = legend.get_texts()[0].get_fontproperties().copy()
                if "fontsize" in caller:
                    entry_font.set_size(caller.pop("fontsize"))
                legend_defaults["prop"] = entry_font
            legend.remove()
            axis.legend(**_artist_options(legend_defaults, caller))
    # A figure of this package already uses the constrained layout, which also places
    # colorbars and legends; only a caller figure without a layout engine is tightened.
    if result.figure.get_layout_engine() is None:
        result.figure.tight_layout()
    if options.save_path is not None:
        target = Path(options.save_path)
        if target.suffix == "":
            target = target / default_filename
        # Render into a temporary sibling first; a failed export keeps the previous bytes.
        with staged_output_files((target,)) as (staged,):
            result.figure.savefig(staged, **_savefig_keywords(options.save_options))
        if options.close_after_saving:
            plt.close(result.figure)
    return result


_LINE_STYLES: tuple[str, ...] = ("-", "--", ":", "-.")
"""Line styles that tell apart the fifth and later series, which repeat the item colors."""

_MARKERS: tuple[tuple[str, float], ...] = (
    ("o", 4.5),
    ("s", 4.0),
    ("D", 3.7),
    ("^", 4.9),
    ("v", 4.9),
    ("p", 4.4),
    ("h", 4.4),
    ("<", 4.9),
)
"""Marker shapes and sizes of about equal area for the series of one panel: the first four
variables take the four item colors with the first four shapes, the next four repeat the colors
with a dashed line and the next four shapes."""


def _number(value: float, *, trailing_zeros: bool = True) -> str:
    """Format a number with three significant digits, in math text when it needs a power.

    Parameters
    ----------
    value : float
        Real number.
    trailing_zeros : bool
        True keeps the zeros that make three significant digits (``"1.40"``); False drops
        them, as tick labels do (``"1.4"``, ``"0"``).

    Returns
    -------
    str
        For example ``"0.0412"``, ``"1.40"``, ``"$-1.50$"``, or ``"$2.37 \\times 10^{-5}$"``.
        Negative values and powers of ten use math text, which has the minus sign that the
        Computer Modern text font lacks.
    """
    if not np.isfinite(value):
        return str(value)
    text = f"{value:#.3g}" if trailing_zeros and value != 0.0 else f"{value:.3g}"
    text = text.rstrip(".")
    if "e" in text:
        mantissa, exponent = text.split("e")
        return f"${mantissa} \\times 10^{{{int(exponent)}}}$"
    return f"${text}$" if value < 0.0 else text


def _plot_variable_histories(
    axis: Axes,
    iterations: np.ndarray,
    values: np.ndarray,
    names: Sequence[str],
    *,
    line_type: HistoryRenderer = "line",
    options: Mapping[str, object] | None = None,
    variables: Sequence[int] | None = None,
) -> None:
    """Draw one history per design variable, each with its own color, marker, and line style.

    Parameters
    ----------
    axis : Axes
        Target axes.
    iterations : np.ndarray
        Iteration numbers, shape (n_points,).
    values : np.ndarray
        Histories, shape (n_points, n_variables).
    names : Sequence[str]
        Legend name of each variable.
    line_type : HistoryRenderer
        Line, step, stem, or logarithmic renderer.
    options : Mapping[str, object] | None
        Caller line options that replace the defaults of every history.
    variables : Sequence[int] | None
        Zero-based variable index of each column, which selects its color, marker, and line
        style; None numbers the columns from zero. A panel of one variable passes that
        variable's index, so it keeps the look of the combined panel.

    Returns
    -------
    None
        The function draws the histories in column order, so line ``k`` of the axes is
        column ``k`` for the line renderers.

    Notes
    -----
    Variables take the four item colors in turn; later variables repeat them with another
    line style, so no two of the first sixteen variables look alike. Each variable also has
    its own marker shape, of equal area. Above :data:`DENSE_POINTS` iterations the markers
    are dropped, the lines are thinner, and neighboring variables take different line styles,
    so the curves stay readable without color.
    """
    dense = values.shape[0] > DENSE_POINTS
    identities = list(range(values.shape[1])) if variables is None else list(variables)
    for column, index in enumerate(identities):
        color = item_color(index)
        marker, size = _MARKERS[index % len(_MARKERS)]
        defaults: dict[str, object] = {
            "color": color,
            # Dense histories lose their markers, so each one also takes its own line style.
            "linestyle": _LINE_STYLES[
                ((index + index // len(ITEM_COLORS)) if dense else index // len(ITEM_COLORS))
                % len(_LINE_STYLES)
            ],
            "linewidth": 1.1 if dense else 1.5,
            "marker": "None" if dense else marker,
            "markersize": size,
            "markeredgecolor": darker_color(color, 0.6) if is_light_color(color) else color,
            "markeredgewidth": 0.8,
            "label": names[column],
        }
        _plot_history(
            axis,
            iterations,
            values[:, column],
            line_type=line_type,
            options=_artist_options(defaults, options),
        )


def _plot_objective_history(
    axis: Axes,
    iterations: np.ndarray,
    values: np.ndarray,
    *,
    label: str,
    line_type: HistoryRenderer = "line",
    options: Mapping[str, object] | None = None,
) -> None:
    """Draw an objective history with a dotted reference line at its final value.

    Parameters
    ----------
    axis : Axes
        Target axes.
    iterations : np.ndarray
        Iteration numbers, shape (n_points,).
    values : np.ndarray
        Objective values, shape (n_points,).
    label : str
        Legend name of the history and y-axis label.
    line_type : HistoryRenderer
        Line, step, stem, or logarithmic renderer.
    options : Mapping[str, object] | None
        Caller line options that replace the defaults.

    Returns
    -------
    None
        The function draws the history first, so it is the first line of the axes.

    Notes
    -----
    The vertical distance from a point to the dotted line is the remaining change to the
    final value. A positive history that spans more than two decades, drawn as a line or as
    steps, uses a logarithmic axis, so the late progress stays visible.
    """
    dense = values.size > DENSE_POINTS
    defaults: dict[str, object] = {
        "color": item_color(0),
        "linewidth": 1.1 if dense else 1.5,
        "marker": "None" if dense else "o",
        "markersize": 4.5,
        "label": label,
    }
    _plot_history(
        axis, iterations, values, line_type=line_type, options=_artist_options(defaults, options)
    )
    if line_type in {"line", "stairs"}:
        _log_if_wide(axis, values)
    if values.size:
        axis.axhline(
            float(values[-1]),
            color=NEUTRAL_COLOR,
            linestyle=":",
            linewidth=1.0,
            zorder=1.0,
            label=f"final value, {_number(float(values[-1]))}",
        )
    axis.set_ylabel(label)
    _iteration_axis(axis)


def _draw_constraint_slice(
    axis: Axes,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    inequality: np.ndarray,
    equality: np.ndarray,
    *,
    inequality_options: Mapping[str, object] | None,
    equality_options: Mapping[str, object] | None,
) -> list[Artist]:
    """Shade the inequality-infeasible region and draw every constraint boundary of a slice.

    Parameters
    ----------
    axis : Axes
        Two-dimensional axes.
    x_grid, y_grid : np.ndarray
        Coordinate grids, shape (n_rows, n_columns).
    inequality, equality : np.ndarray
        Residuals with one row per grid point, as for :func:`plot_constraint_boundaries_2d`.
    inequality_options, equality_options : Mapping[str, object] | None
        Caller boundary styles.

    Returns
    -------
    list[Artist]
        Legend symbols: the shaded region, when present, then one symbol per constraint
        kind. Boundaries of one kind share a style, so one entry names them all, with their
        count.
    """
    symbols: list[Artist] = []
    region = _infeasible_region(axis, x_grid, y_grid, inequality)
    if region is not None:
        symbols.append(
            Patch(
                facecolor=to_rgba(BAD_COLOR, 0.08),
                edgecolor=to_rgba(BAD_COLOR, 0.6),
                hatch="///",
                linewidth=0.0,
                label=str(region.get_label()),
            )
        )
    inequality_handles, equality_handles = plot_constraint_boundaries_2d(
        axis,
        x_grid,
        y_grid,
        inequality,
        equality,
        inequality_options=inequality_options,
        equality_options=equality_options,
    )
    for kind, handles, options in (
        ("inequality", inequality_handles, inequality_options),
        ("equality", equality_handles, equality_options),
    ):
        if not handles:
            continue
        boundary_symbols, _ = handles[0].legend_elements()
        if boundary_symbols:
            count = len(handles)
            # A caller label names the boundaries; otherwise the kind and count do.
            caller_label = None if options is None else options.get("label")
            boundary_symbols[0].set_label(
                str(caller_label)
                if caller_label is not None
                else f"{kind} boundary"
                if count == 1
                else f"{kind} boundaries ({count})"
            )
            symbols.append(boundary_symbols[0])
    return symbols
