# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Define figure and artist options and the drawing steps that several point plots share.

``PlotOptions`` controls figure styling and saving. ``ProgressStyleOptions`` holds Matplotlib
keyword mappings for each kind of plotted evidence. ``PlotResult`` returns a figure and its axes.
``objective_landscape`` evaluates a background once as a ``LandscapeGrid`` that several views can
draw. The helpers evaluate objective and constraint backgrounds, derive finite display limits, and
draw recorded histories. Display limits never change the optimization bounds.

A Matplotlib artist is a drawable object, such as a line, marker collection, or text label.
Axes define a plot's coordinate system inside a figure.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Literal, cast
from weakref import WeakKeyDictionary, WeakSet

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.container import StemContainer
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure, SubFigure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator
from matplotlib.transforms import blended_transform_factory
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import save_figure
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    ITEM_COLORS,
    NEUTRAL_COLOR,
    FigureColumn,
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
    ConstrainedIteration,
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
        drawn on the design-space axes. A ``corner_mask`` other than False raises
        ``ValueError`` when the lines are drawn, because the background masks whole grid
        cells around unavailable values.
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
        Dictionary-like named options forwarded to ``Figure.savefig``. Raster images have
        200 dots per inch unless ``"dpi"`` is given, and the saved image is the whole figure
        unless ``"bbox_inches"`` is given. The entry ``"pickle_file"`` is not forwarded:
        False leaves out the editable figure file (see Notes).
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
    keeps the previous bytes when rendering or replacement fails. The export goes through
    :func:`designoptpy.core.plotting.figures.save_figure`, so it also writes the editable
    figure file ``<name>.pickle.gz`` beside the image;
    :func:`designoptpy.core.plotting.load_figure` opens it again as a live figure.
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
        if isinstance(self.show_grid, str):
            object.__setattr__(
                self, "show_grid", parse_choice(self.show_grid, ("minor",), name="show_grid")
            )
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


def _save_point_figure(
    figure: Figure, target: Path, save_options: Mapping[str, Any] | None
) -> tuple[Path, ...]:
    """Save one figure of this package as an image and an editable figure file.

    Parameters
    ----------
    figure : Figure
        Figure to save; it stays open.
    target : Path
        Image destination; its suffix (for example ``.png``) names the format.
    save_options : Mapping[str, Any] | None
        Keywords for ``Figure.savefig``, plus the optional entry ``"pickle_file"`` (default
        True), which is not forwarded.

    Returns
    -------
    tuple of Path
        The image and, unless ``"pickle_file"`` is False or the figure cannot be pickled,
        the editable figure file ``<name>.pickle.gz``.

    Notes
    -----
    :func:`designoptpy.core.plotting.figures.save_figure` renders every file into a temporary
    sibling first, so a failed export keeps the previous bytes. Raster images get its default
    resolution, 200 dots per inch. The saved image is the whole figure, as
    ``Figure.savefig`` saves it, unless the options give ``"bbox_inches"``: frames of one
    sequence then keep the same size and the same axes position.
    """
    keywords = _savefig_keywords(save_options)
    pickle_file = bool(keywords.pop("pickle_file", True))
    return save_figure(
        figure,
        target,
        formats=(target.suffix,),
        savefig_options={"bbox_inches": None, **keywords},
        pickle_file=pickle_file,
    )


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
        True enables the major grid; false disables it. ``"minor"`` (choice-name rule of
        :mod:`designoptpy.core.choices`) enables both tick grids.

    Returns
    -------
    None
        The function changes the supplied axes in place. Other text values raise ValueError.
    """
    if isinstance(show_grid, bool):
        axis.grid(show_grid)
        return
    parse_choice(show_grid, ("minor",), name="show_grid")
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
        The function applies finite display limits in place: the bounds widened by
        :data:`DESIGN_MARGIN` of each span, so designs on a bound stay clear of the spines, and a
        thin grey outline at the finite bounds. Display limits describe the plotted
        view, not additional optimization constraints. When the two spans differ by at most a
        factor of :data:`EQUAL_SCALE_SPAN_RATIO`, the axes also get equal scaling (one data unit
        has the same length on both axes).

    Notes
    -----
    Equal scaling shows true distances and angles in the design space: a circle stays a circle
    and a step keeps its direction. Coordinates with very different spans usually have
    different units, and equal scaling would squeeze one axis into a sliver, so they keep
    independent scales.
    """
    x_limits = _design_limits(result, first)
    y_limits = _design_limits(result, second)
    x_span, y_span = x_limits[1] - x_limits[0], y_limits[1] - y_limits[0]
    # A margin of DESIGN_MARGIN of each span keeps designs on a bound clear of the spines; a
    # thin grey outline marks the true bounds.
    axis.set_xlim(x_limits[0] - DESIGN_MARGIN * x_span, x_limits[1] + DESIGN_MARGIN * x_span)
    axis.set_ylim(y_limits[0] - DESIGN_MARGIN * y_span, y_limits[1] + DESIGN_MARGIN * y_span)
    bounds = result.problem.bounds
    if all(
        np.isfinite(value)
        for value in (
            bounds.lower[first],
            bounds.upper[first],
            bounds.lower[second],
            bounds.upper[second],
        )
    ) and not any(patch.get_gid() == BOUNDS_GID for patch in axis.patches):
        # The outline uses the declared bounds, not the display limits, so a fixed
        # coordinate (equal bounds) shows as a line, not as a range.
        axis.add_patch(
            Rectangle(
                (float(bounds.lower[first]), float(bounds.lower[second])),
                float(bounds.upper[first] - bounds.lower[first]),
                float(bounds.upper[second] - bounds.lower[second]),
                fill=False,
                edgecolor="#9A9A9A",
                linewidth=0.8,
                zorder=0.6,
                gid=BOUNDS_GID,
            )
        )
    if (
        x_span > 0.0
        and y_span > 0.0
        and max(x_span, y_span) <= EQUAL_SCALE_SPAN_RATIO * min(x_span, y_span)
    ):
        axis.set_aspect("equal", adjustable="box")
        # One tick step on both axes: equal scaling then shows equal steps as equal lengths.
        ticks = MaxNLocator(7, steps=[1, 2, 5, 10]).tick_values(0.0, max(x_span, y_span))
        step = float(ticks[1] - ticks[0]) if len(ticks) > 1 else max(x_span, y_span)
        axis.xaxis.set_major_locator(MultipleLocator(step))
        axis.yaxis.set_major_locator(MultipleLocator(step))


DESIGN_MARGIN = 0.03
"""Display margin around the design bounds, as a fraction of each span."""

BOUNDS_GID = "design-bounds"
"""Identifier of the thin outline that marks the design bounds inside a padded panel."""

EQUAL_SCALE_SPAN_RATIO = 4.0
"""Largest ratio of two design spans that still gets equal scaling in a design-space panel."""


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


DEFAULT_MAX_LANDSCAPE_EVALUATIONS = 1_000_000
"""Default largest number of landscape grid points of one view, summed over its grids.

The cap equals the default node limit of the DesignOptRs fields (``FieldLimits::max_nodes``).
"""

LANDSCAPE_UNAVAILABLE_GID = "objective-unavailable"
"""Identifier of the hatched area over grid points whose objective value is unavailable."""


def _check_landscape_values(values: np.ndarray) -> None:
    """Apply the value rules of an objective landscape.

    Parameters
    ----------
    values : np.ndarray
        Real landscape values of any shape, with at least one value.

    Returns
    -------
    None
        The function returns when every value is finite or ``+inf`` and at least one value is
        finite.

    Raises
    ------
    ValueError
        A value is NaN or ``-inf``, or no value is finite.

    Notes
    -----
    ``+inf`` marks an unavailable value, for example a design that the model rejects
    (the DesignOptPy convention for responses). A plot masks it. NaN is malformed data, and
    ``-inf`` has no meaning as an objective value of a design, so both raise. A landscape
    without a finite value has nothing to draw.
    """
    if np.any(np.isnan(values)) or np.any(np.isneginf(values)):
        raise ValueError(
            "objective landscape values must not be NaN or negative infinity; "
            "positive infinity marks an unavailable value."
        )
    if not np.any(np.isfinite(values)):
        raise ValueError("objective landscape has no finite value.")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LandscapeGrid(ImmutableArrayRecord):
    """Prepared scalar landscape on a grid of two design coordinates.

    A landscape is the plotted scalar (the saved merit, else the problem objective) on a
    slice of the design space: two coordinates vary on a grid, and the other coordinates stay
    at fixed values. :func:`objective_landscape` evaluates one. A view that takes
    ``landscape_grid=`` draws a prepared grid without any objective call, so several views of
    one result can share one evaluation (grid reuse, also called caching).

    Attributes
    ----------
    first : int
        Zero-based design coordinate along x (the grid columns), nonnegative.
    second : int
        Zero-based design coordinate along y (the grid rows), nonnegative, not ``first``.
    x : FloatArray
        Nodes of coordinate ``first``, shape (n_columns,), finite, nondecreasing, at least two
        nodes. Clipping to a bound can repeat a node.
    y : FloatArray
        Nodes of coordinate ``second``, shape (n_rows,), with the rules of ``x``.
    values : FloatArray | None
        Scalar values with shape (n_rows, n_columns): ``values[row, column]`` is the value at
        ``(x[column], y[row])``. ``+inf`` marks an unavailable value (masking: the plots leave
        it out and hatch its area). NaN and ``-inf`` are not allowed, and at least one value
        must be finite. None (the default) gives a grid of coordinates only, for views that
        draw constraint boundaries only.

    Notes
    -----
    The views that take ``landscape_grid`` draw coordinate 0 across and coordinate 1 up, so
    they require ``(first, second) == (0, 1)``. A panel with the swapped orientation uses the
    transposed grid, not a second evaluation. The record copies its arrays into read-only
    storage, so a later change of the caller arrays does not change the landscape.
    """

    first: int
    second: int
    x: FloatArray
    y: FloatArray
    values: FloatArray | None = None

    def __post_init__(self) -> None:
        """Validate the coordinates, the nodes, and the values of a prepared landscape.

        No explicit inputs. The initialized fields are documented on :class:`LandscapeGrid`.

        Returns
        -------
        None
            The method stores ``first`` and ``second`` as built-in integers and the arrays as
            read-only float64 copies, in place.

        Raises
        ------
        TypeError
            ``first`` or ``second`` is not an integer (a Boolean is not one).
        ValueError
            ``first`` and ``second`` are negative or equal, a node vector is not
            one-dimensional, finite, and nondecreasing with at least two nodes, ``values`` has
            another shape than ``(y.size, x.size)`` or holds complex numbers, or the values
            break the rules of :func:`_check_landscape_values`.
        """
        for value in (self.first, self.second):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise TypeError("landscape first and second must be integers.")
        first, second = int(self.first), int(self.second)
        if first < 0 or second < 0 or first == second:
            raise ValueError("landscape first and second must be distinct nonnegative integers.")
        nodes: list[FloatArray] = []
        for name, source in (("x", self.x), ("y", self.y)):
            array = as_float_array(source, name=f"landscape {name}")
            if (
                array.ndim != 1
                or array.size < 2
                or not np.all(np.isfinite(array))
                or np.any(np.diff(array) < 0.0)
            ):
                raise ValueError(
                    "landscape coordinates must be finite and nondecreasing with at least two "
                    "nodes each."
                )
            nodes.append(array)
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "second", second)
        object.__setattr__(self, "x", nodes[0])
        object.__setattr__(self, "y", nodes[1])
        if self.values is not None:
            values = as_float_array(self.values, name="landscape values")
            if values.shape != (nodes[1].size, nodes[0].size):
                raise ValueError("landscape values must have shape (y.size, x.size).")
            _check_landscape_values(values)
            object.__setattr__(self, "values", values)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class _LandscapeKeywords:
    """Keyword names that the landscape messages of one public function use.

    Attributes
    ----------
    resolution : str
        Name of the grid-resolution keyword.
    coarser : str
        Advice that makes the computed grid smaller, such as ``"lower contour_resolution"``.
    max_evaluations : str
        Name of the cap keyword.
    batch_size : str
        Name of the batch keyword.
    """

    resolution: str
    coarser: str
    max_evaluations: str
    batch_size: str


_PLOT_LANDSCAPE_KEYWORDS = _LandscapeKeywords(
    "contour_resolution",
    "lower contour_resolution",
    "max_landscape_evaluations",
    "landscape_batch_size",
)
"""Landscape keyword names of the plot functions."""

_FUNCTION_LANDSCAPE_KEYWORDS = _LandscapeKeywords(
    "resolution", "lower resolution", "max_evaluations", "batch_size"
)
"""Landscape keyword names of :func:`objective_landscape`."""


@dataclass(frozen=True, slots=True)
class _LandscapeSettings:
    """Checked landscape controls of one call.

    Attributes
    ----------
    resolution : int
        Grid positions per coordinate as given; :func:`_landscape_resolution` checks it when a
        grid is computed, so a view without a computed grid keeps accepting any value.
    max_evaluations : int | None
        Largest number of grid points of the call, summed over its grids; None removes the cap.
    batch_size : int | None
        Largest number of design rows per callback call; None evaluates each grid in one call.
    grid : LandscapeGrid | None
        Prepared landscape that replaces the grid evaluation, or None.
    keywords : _LandscapeKeywords
        Keyword names of the called function, for the messages.
    """

    resolution: int
    max_evaluations: int | None
    batch_size: int | None
    grid: LandscapeGrid | None
    keywords: _LandscapeKeywords = _PLOT_LANDSCAPE_KEYWORDS


def _landscape_settings(
    resolution: int,
    max_evaluations: int | None,
    batch_size: int | None,
    grid: LandscapeGrid | None = None,
    *,
    keywords: _LandscapeKeywords = _PLOT_LANDSCAPE_KEYWORDS,
) -> _LandscapeSettings:
    """Check the landscape keywords of one call before any drawing or callback.

    Parameters
    ----------
    resolution : int
        Grid positions per coordinate; checked later, when a grid is computed.
    max_evaluations : int | None
        Nonnegative cap on the summed grid points, or None for no cap.
    batch_size : int | None
        Positive number of rows per callback call, or None for one call per grid.
    grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)``, or None.
    keywords : _LandscapeKeywords
        Keyword names that the messages use.

    Returns
    -------
    _LandscapeSettings
        The checked controls, with built-in integers.

    Raises
    ------
    TypeError
        The cap or the batch size is not an integer or None (a Boolean is not an integer), or
        ``grid`` is not a :class:`LandscapeGrid`.
    ValueError
        The cap is negative, the batch size is below one, or the grid does not describe
        coordinates ``(0, 1)``.
    """
    checked: list[int | None] = []
    for value, minimum, requirement in (
        (max_evaluations, 0, f"{keywords.max_evaluations} must be a nonnegative integer or None."),
        (batch_size, 1, f"{keywords.batch_size} must be a positive integer or None."),
    ):
        if value is None:
            checked.append(None)
            continue
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError(requirement)
        if value < minimum:
            raise ValueError(requirement)
        checked.append(int(value))
    if grid is not None:
        if not isinstance(grid, LandscapeGrid):
            raise TypeError("landscape_grid must be a LandscapeGrid or None.")
        if (grid.first, grid.second) != (0, 1):
            raise ValueError("landscape_grid must describe coordinates (0, 1) of this plot.")
    return _LandscapeSettings(resolution, checked[0], checked[1], grid, keywords)


def _landscape_resolution(settings: _LandscapeSettings) -> int:
    """Check and return the resolution of a computed landscape grid.

    Parameters
    ----------
    settings : _LandscapeSettings
        Controls of the call.

    Returns
    -------
    int
        Grid positions per coordinate, at least two.

    Raises
    ------
    TypeError
        The resolution is not an integer.
    ValueError
        The resolution is below two.
    """
    resolution = settings.resolution
    name = settings.keywords.resolution
    if isinstance(resolution, (bool, np.bool_)) or not isinstance(resolution, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    if resolution < 2:
        raise ValueError(f"{name} must be at least two.")
    return int(resolution)


def _check_landscape_budget(settings: _LandscapeSettings, grid_count: int) -> int:
    """Check the grid points of a call against its cap before the first callback.

    Parameters
    ----------
    settings : _LandscapeSettings
        Controls of the call.
    grid_count : int
        Number of distinct grids that the call computes, nonnegative. A prepared grid replaces
        all of them and counts once.

    Returns
    -------
    int
        Needed grid points: ``grid_count * resolution**2`` for computed grids,
        ``x.size * y.size`` for a prepared grid, and 0 without a grid.

    Raises
    ------
    TypeError, ValueError
        The resolution of a computed grid is invalid (:func:`_landscape_resolution`).
    ValueError
        The needed points exceed ``max_evaluations``. The message names the keywords that
        make the grid smaller: the resolution, fewer pairs when the call computes several
        grids, a smaller prepared grid, or a higher cap.

    Notes
    -----
    The cap rejects runaway callback work before any call, so a typing mistake such as a
    resolution of 10000 fails at once. A prepared grid needs no objective call, but a view can
    still evaluate constraint boundaries on its points, so the cap applies to it too.
    """
    keywords = settings.keywords
    if grid_count == 0:
        return 0
    if settings.grid is not None:
        needed = settings.grid.x.size * settings.grid.y.size
        advice = ["pass a landscape_grid with fewer points"]
    else:
        needed = grid_count * _landscape_resolution(settings) ** 2
        advice = [keywords.coarser, *(["show fewer pairs"] if grid_count > 1 else [])]
    limit = settings.max_evaluations
    if limit is not None and needed > limit:
        advice.append("raise the limit")
        joined = (
            " or ".join(advice)
            if len(advice) == 2
            else f"{', '.join(advice[:-1])}, or {advice[-1]}"
        )
        raise ValueError(
            f"objective landscape needs {needed} grid points, more than "
            f"{keywords.max_evaluations} ({limit}); {joined}."
        )
    return needed


def _landscape_batches(row_count: int, batch_size: int | None) -> list[slice]:
    """Split the rows of a landscape grid into consecutive callback batches.

    Parameters
    ----------
    row_count : int
        Number of grid rows (designs), nonnegative.
    batch_size : int | None
        Largest number of rows per batch, positive, or None for one batch.

    Returns
    -------
    list[slice]
        Consecutive row ranges in row order: ``[0, b)``, ``[b, 2b)``, and so on; the last one
        can be shorter. Concatenated batch values equal the values of one call.
    """
    if batch_size is None or batch_size >= row_count:
        return [slice(0, row_count)]
    return [
        slice(start, min(start + batch_size, row_count))
        for start in range(0, row_count, batch_size)
    ]


def _batch_values(raw: object, row_count: int) -> np.ndarray:
    """Convert the scalar values that one callback call returns for a batch of grid rows.

    Parameters
    ----------
    raw : object
        Callback output, real numbers of any shape with one value per row.
    row_count : int
        Rows of the batch.

    Returns
    -------
    np.ndarray
        Float64 values, shape (row_count,); NaN and infinity pass through.

    Raises
    ------
    ValueError
        The output holds complex values or another number of values than ``row_count``.
    """
    values = as_float_array(raw, name="objective").reshape(-1)
    if values.size != row_count:
        raise ValueError("objective must return one scalar per landscape point.")
    return values


def _stack_constraint_values(parts: Sequence[ConstraintValues]) -> ConstraintValues:
    """Join the constraint values of consecutive grid batches into one record.

    Parameters
    ----------
    parts : Sequence[ConstraintValues]
        Nonempty constraint values of consecutive batches, in row order, from one problem.

    Returns
    -------
    ConstraintValues
        The only part unchanged, or the stacked rows with the per-column tolerances of the
        first part (every batch has the tolerances of the same constraint sources).
    """
    if len(parts) == 1:
        return parts[0]
    return ConstraintValues(
        inequality=np.vstack([part.inequality for part in parts]),
        equality=np.vstack([part.equality for part in parts]),
        inequality_tolerance=parts[0].inequality_tolerance,
        equality_tolerance=parts[0].equality_tolerance,
    )


def _oriented_grid(grid: LandscapeGrid, first: int, second: int) -> LandscapeGrid:
    """Return a prepared landscape with ``first`` across and ``second`` up.

    Parameters
    ----------
    grid : LandscapeGrid
        Prepared landscape of the same two coordinates, in either order.
    first, second : int
        Coordinates of the panel along x and y.

    Returns
    -------
    LandscapeGrid
        ``grid`` itself, or its transpose (``x`` and ``y`` swapped, ``values.T``) for the
        swapped orientation, without any evaluation.

    Raises
    ------
    ValueError
        The grid describes other coordinates.
    """
    if (grid.first, grid.second) == (first, second):
        return grid
    if (grid.first, grid.second) != (second, first):
        raise ValueError("landscape_grid must describe coordinates (0, 1) of this plot.")
    return LandscapeGrid(
        first=first,
        second=second,
        x=grid.y,
        y=grid.x,
        values=None if grid.values is None else grid.values.T,
    )


def _objective_grid(
    result: OptimizationResult,
    first: int,
    second: int,
    *,
    landscape: _LandscapeSettings,
    use_design_space_limits: bool,
    evaluate_objective: bool = True,
    include_constraints: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ConstraintValues | None]:
    """Evaluate a scalar landscape, and optionally the constraints, on a two-dimensional grid.

    The function varies the two selected coordinates and holds all others at the initial design.
    A computed grid uses ``landscape.resolution`` positions per coordinate; at least two are
    required. It clips grid coordinates to the actual bounds, even when display limits include
    padding. A prepared ``landscape.grid`` replaces the nodes and the values, so the function
    calls no objective; a swapped orientation uses its transpose. If objective evaluation is
    disabled, it returns a zero-valued grid. It prefers the saved merit callback; otherwise it
    evaluates the problem objective. Merit values combine objectives into one scalar and apply
    the saved constraint penalty policy. These later callback evaluations do not alter
    completed solver counts.

    Every callback runs on consecutive row batches of at most ``landscape.batch_size`` rows,
    in row order; the values do not depend on the batch size. The caller checks the grid
    budget first (:func:`_check_landscape_budget`).

    With ``include_constraints``, the function also returns the constraint values of the grid
    rows, for constraint boundaries. The merit already evaluates every constraint source of the
    problem on the grid, so the function returns the values of that same batch. The constraint
    callbacks then run once per grid row instead of twice. Without a merit (no saved
    ``evaluation_options``, ``evaluate_objective`` False, or a prepared grid), the function
    evaluates the constraints once on the grid after the objective.

    The grid is a fixed coordinate slice. A projected path instead represents full recorded designs.
    When omitted coordinates change, a path point's recorded scalar can differ from its background
    value. The result's ``evaluation_options`` documents the saved scalarization and penalty policy.

    Parameters
    ----------
    result : OptimizationResult
        Result that supplies the problem, the initial design, and the plotted scalar.
    first, second : int
        Design coordinates on the x and y axes.
    landscape : _LandscapeSettings
        Checked resolution, batch size, and prepared grid of the call.
    use_design_space_limits : bool
        True spans a computed grid over the display limits from the bounds; False over the
        recorded history. A prepared grid ignores it.
    evaluate_objective : bool
        False skips the objective callbacks and the prepared values and returns zeros.
    include_constraints : bool
        True also returns the values of every constraint source of the problem on the grid.

    Returns
    -------
    x_grid, y_grid : np.ndarray
        Coordinate grids, shape (n_rows, n_columns); computed grids lie inside the bounds.
    values : np.ndarray
        Raw scalar values on the grid, shape (n_rows, n_columns): finite, or ``+inf`` for an
        unavailable value.
    constraints : ConstraintValues | None
        Constraint values with one row per grid point in NumPy row order of ``x_grid``, or None
        when ``include_constraints`` is False.

    Raises
    ------
    TypeError
        The resolution of a computed grid is not an integer.
    ValueError
        The resolution is below two, a callback returns another number of values than its batch
        rows, the values break the landscape value rules (NaN, ``-inf``, or no finite value),
        or the objective is needed but the prepared grid has no values.
    """
    prepared = None if landscape.grid is None else _oriented_grid(landscape.grid, first, second)
    if prepared is not None:
        if evaluate_objective and prepared.values is None:
            raise ValueError(
                "landscape_grid has no objective values; this view draws an objective background."
            )
        x_values, y_values = prepared.x, prepared.y
    else:
        resolution = _landscape_resolution(landscape)
        x_limits = _design_limits(result, first, use_design_space_limits=use_design_space_limits)
        y_limits = _design_limits(result, second, use_design_space_limits=use_design_space_limits)
        x_values = np.clip(
            np.linspace(*x_limits, resolution),
            result.problem.bounds.lower[first],
            result.problem.bounds.upper[first],
        )
        y_values = np.clip(
            np.linspace(*y_limits, resolution),
            result.problem.bounds.lower[second],
            result.problem.bounds.upper[second],
        )
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    grid = np.repeat(result.initial_point.reshape(1, -1), x_grid.size, axis=0)
    grid[:, first] = x_grid.reshape(-1)
    grid[:, second] = y_grid.reshape(-1)
    batches = _landscape_batches(grid.shape[0], landscape.batch_size)
    constraints: ConstraintValues | None = None
    if not evaluate_objective:
        values = np.zeros(grid.shape[0])
    elif prepared is not None:
        assert prepared.values is not None
        values = np.array(prepared.values, dtype=np.float64).reshape(-1)
    elif include_constraints and result.evaluation_options is not None:
        # The merit batch observes the constraints too, so the boundaries reuse that observation.
        evaluator = ObjectiveEvaluator(result.problem, result.evaluation_options)
        merits: list[np.ndarray] = []
        observed: list[ConstraintValues] = []
        for batch in batches:
            merit, batch_constraints = evaluator.values_and_constraints(grid[batch])
            merits.append(_batch_values(merit, batch.stop - batch.start))
            observed.append(batch_constraints)
        values = np.concatenate(merits)
        constraints = _stack_constraint_values(observed)
    else:
        objective = _plot_objective(result)
        values = np.concatenate(
            [_batch_values(objective(grid[batch]), batch.stop - batch.start) for batch in batches]
        )
    if evaluate_objective:
        _check_landscape_values(values)
    if include_constraints and constraints is None:
        constraints = _stack_constraint_values(
            [result.problem.evaluate_constraints(grid[batch]) for batch in batches]
        )
    return x_grid, y_grid, values.reshape(x_grid.shape), constraints


def objective_landscape(
    result: OptimizationResult,
    first: int = 0,
    second: int = 1,
    *,
    resolution: int = 100,
    use_design_space_limits: bool = True,
    max_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    batch_size: int | None = None,
) -> LandscapeGrid:
    """Evaluate the plotted scalar of a result on a grid of two design coordinates.

    The function varies coordinates ``first`` (across) and ``second`` (up) on a grid of
    ``resolution`` nodes each and holds every other coordinate at ``result.initial_point``.
    It returns the nodes and the raw values as a :class:`LandscapeGrid`, which the views take
    as ``landscape_grid=`` to draw the same landscape without any further objective call.

    Parameters
    ----------
    result : OptimizationResult
        Result that supplies the problem, the initial design, and the plotted scalar: the
        saved merit (``result.merit_function``) when ``result.evaluation_options`` exists,
        else the problem objective.
    first, second : int
        Distinct zero-based design coordinates below the problem dimension, along x and y.
        The views that take a prepared grid require ``(0, 1)``, the defaults.
    resolution : int
        Grid nodes per coordinate, at least two. Default 100.
    use_design_space_limits : bool
        True (the default) spans the nodes over the finite bounds (an infinite bound takes the
        recorded history extreme on its side, padded by five percent of the history range);
        False spans the recorded history. A constant span widens by
        ``0.05 * max(1, |value|)`` on each side. The nodes are then clipped to the bounds, so a
        clipped node can repeat.
    max_evaluations : int | None
        Largest number of grid points, ``resolution**2``, nonnegative; checked before any
        objective call. Default 1,000,000 (``DEFAULT_MAX_LANDSCAPE_EVALUATIONS``). None removes
        the cap.
    batch_size : int | None
        Largest number of design rows per objective call, positive. Rows are evaluated in
        consecutive blocks in row order; the values do not depend on the batch size.
        None (the default) evaluates the grid in one call.

    Returns
    -------
    LandscapeGrid
        ``x`` with the nodes of ``first``, ``y`` with the nodes of ``second``, and
        ``values[row, column]`` at ``(x[column], y[row])``. ``+inf`` values stay in the raw
        values; the plots mask them.

    Raises
    ------
    TypeError
        ``first``, ``second``, ``resolution``, ``max_evaluations``, or ``batch_size`` has the
        wrong type (a Boolean is not an integer).
    ValueError
        The coordinates are equal or outside the dimension, ``resolution`` is below two,
        ``max_evaluations`` is negative or below ``resolution**2``, ``batch_size`` is below
        one, the objective returns another number of values than rows, a value is NaN or
        ``-inf``, or no value is finite.

    Notes
    -----
    Each grid point is one design row, so the cost is ``resolution**2`` objective
    evaluations. They call the user callbacks again outside the completed solver counts and
    the evaluation budget. A callback batch limit bounds the memory of one call, for example
    for a simulation that takes few designs at a time.

    Masking: ``+inf`` marks an unavailable value, for example a design that the model rejects.
    The views leave such points out of the levels, the field, and the colorbar, and hatch
    their area in grey with the legend entry "objective unavailable". White is the low end of
    the field colors, so an unmasked blank area would read as low values.

    Examples
    --------
    One evaluation serves several views::

        grid = objective_landscape(result)
        plot_point_optimization_results(result, landscape_grid=grid)
        plot_point_gradient_progress(result, landscape_grid=grid)
    """
    dimension = result.problem.bounds.dimension
    for value in (first, second):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise TypeError("first and second must be integers.")
    if not (0 <= first < dimension and 0 <= second < dimension) or first == second:
        raise ValueError(
            "first and second must be distinct zero-based coordinates below the problem dimension."
        )
    settings = _landscape_settings(
        resolution, max_evaluations, batch_size, keywords=_FUNCTION_LANDSCAPE_KEYWORDS
    )
    _check_landscape_budget(settings, 1)
    x_grid, y_grid, values, _ = _objective_grid(
        result,
        int(first),
        int(second),
        landscape=settings,
        use_design_space_limits=use_design_space_limits,
    )
    return LandscapeGrid(
        first=int(first), second=int(second), x=x_grid[0], y=y_grid[:, 0], values=values
    )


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

LANDMARK_COUNT = 10
"""Number of landmark designs that a dense path marks (plus its ends) instead of every design."""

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


def _figure_context(
    owns_figure: bool, column: FigureColumn = "full"
) -> AbstractContextManager[object]:
    """Return the style context of a plot that creates its own figure.

    Parameters
    ----------
    owns_figure : bool
        True when the plot creates the figure; False when it draws into axes of the caller.
    column : {"full", "single"}
        Print width of an owned figure: ``"full"`` (6.4 inches, 12-point text) or
        ``"single"`` (one column of a two-column paper, 3.4 inches, 9-point text).

    Returns
    -------
    AbstractContextManager[object]
        ``matplotlib.pyplot.rc_context(figure_style(column=column))`` for an owned figure,
        which sets the Computer Modern font, the text sizes of the print width, the item color
        cycle, and constrained layout. A context that changes nothing for caller axes, which
        keep the font and sizes of the caller.

    Raises
    ------
    ValueError
        If ``column`` is neither ``"full"`` nor ``"single"``.

    Notes
    -----
    Matplotlib copies most settings into a figure, axes, or text when it creates them. A plot
    therefore creates its figure, axes, and texts inside this context.
    """
    if owns_figure:
        return plt.rc_context(cast(Any, figure_style(column=column)))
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


_PERSISTENT_REFERENCES: WeakSet[Artist] = WeakSet()
"""Reference artists of an end result that every animation frame draws."""


def _mark_persistent(artist: Artist) -> None:
    """Mark a reference artist of an end result that every animation frame draws.

    Parameters
    ----------
    artist : Artist
        Reference line, such as the final value or the selected step of a line search.

    Returns
    -------
    None
        :func:`_mark_end_of_run_entries` writes "(end result)" for its legend entry, not
        "(at end)": the line is visible from the first frame.
    """
    _PERSISTENT_REFERENCES.add(artist)


def _mark_end_of_run_entries(figure: Figure) -> None:
    """Mark legend entries of an animation that name a result shown only at the end.

    Parameters
    ----------
    figure : Figure
        Animated figure whose legends are complete.

    Returns
    -------
    None
        The function appends a mark to each legend entry that starts with one of
        :data:`END_OF_RUN_ENTRIES`, in place: ``" (end result)"`` for a reference artist that
        every frame draws (marked with :func:`_mark_persistent`: the final value, the selected
        or accepted step), ``" (at end)"`` for a mark that appears only at the end (the final
        design).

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
        persistent = {
            str(artist.get_label())
            for artist in axis.get_children()
            if artist in _PERSISTENT_REFERENCES
        }
        for text in legend.get_texts():
            label = text.get_text()
            end_of_run = label.startswith(END_OF_RUN_ENTRIES) or label.startswith(
                ("accepted (", "no-motion")
            )
            if (end_of_run or label == "accepted") and not label.endswith(
                ("(at end)", "(end result)")
            ):
                text.set_text(f"{label} ({'end result' if label in persistent else 'at end'})")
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
    light: bool = False,
) -> tuple[QuadContourSet | None, QuadContourSet]:
    """Draw an objective background: a light filled field under thin contour lines.

    Parameters
    ----------
    axis : Axes
        Two-dimensional axes receiving the background.
    x_grid, y_grid, values : np.ndarray
        Coordinate grids and field values of equal shape. Values are finite or ``+inf``
        (unavailable), with at least one finite value (:func:`_check_landscape_values`).
    levels : int | Sequence[float]
        Number of levels, resolved at value quantiles by :func:`_contour_levels`, or explicit
        increasing level values.
    options : Mapping[str, object] | None
        Caller contour-line options, which replace the defaults. A ``cmap`` option replaces
        the default single line color, and a ``levels`` option replaces ``levels``. A
        ``corner_mask`` option must be absent or False (see Notes).
    light : bool
        True draws the field at half opacity and the lines thinner and fainter, for panels
        whose many small markers must stand out (population and stage panels).

    Returns
    -------
    filled : QuadContourSet | None
        Filled bands behind the data, or None for a constant field.
    lines : QuadContourSet
        Contour lines at the resolved levels.

    Raises
    ------
    ValueError
        ``options`` sets ``corner_mask`` to a value other than False. The check does not
        depend on the values, so one option mapping is valid for every landscape.

    Notes
    -----
    The field uses a light single-hue map (white is low, slate grey is high), so the
    item colors and the green and red of feasibility stay readable on top. The fill adds
    the lowest and highest sample to the levels, so every grid cell is filled. Each band
    between two levels takes the next shade, independent of the value step, so quantile
    levels give an even shading from the lowest to the highest band.

    Unavailable values (``+inf``) are masked: the levels, the band limits, and the colorbar use
    the finite values only, and the field and the lines leave out every grid cell with an
    unavailable corner. Both use whole-cell masking (``corner_mask=False``). The default corner
    masking of the contour generator would still draw the triangle of a cell opposite a single
    masked corner, under the hatch. A caller ``corner_mask`` other than False would restore
    that corner masking for the lines, so it raises ``ValueError`` instead of being ignored.
    The option has no other effect, because the values have no other masked points. A light
    grey cross hatch (identifier :data:`LANDSCAPE_UNAVAILABLE_GID`, label
    ``"objective unavailable"``) covers exactly these cells, so no blank gap remains between
    the field and the hatch. White is the low end of the field, so an unmasked blank area would
    read as low values. :func:`_unavailable_symbols` gives the legend symbol of the hatch.
    """
    overrides = {} if options is None else dict(options)
    if overrides.get("corner_mask", False) is not False:
        raise ValueError(
            "contour options must leave corner_mask unset or False: the objective background "
            "masks whole grid cells, so that no contour line enters the hatch of unavailable "
            "values."
        )
    # Caller levels in the contour options replace the requested levels.
    requested = cast(int | Sequence[float], overrides.pop("levels", levels))
    resolved = _contour_levels(values, requested)
    filled: QuadContourSet | None = None
    unavailable = np.isposinf(values)
    finite = values[np.isfinite(values)]
    # The field and the lines leave the unavailable points out (masking).
    values = np.ma.masked_invalid(values) if np.any(unavailable) else values
    low, high = float(np.min(finite)), float(np.max(finite))
    if np.any(unavailable):
        # The cells that the masked field leaves out: those with an unavailable corner.
        cells = (
            unavailable[:-1, :-1]
            | unavailable[:-1, 1:]
            | unavailable[1:, :-1]
            | unavailable[1:, 1:]
        )
        rows, columns = np.nonzero(cells)
        corners = (
            (rows, columns),
            (rows, columns + 1),
            (rows + 1, columns + 1),
            (rows + 1, columns),
        )
        quads = np.stack(
            [np.column_stack((x_grid[corner], y_grid[corner])) for corner in corners], axis=1
        )
        color = to_rgba(NEUTRAL_COLOR, UNAVAILABLE_HATCH_ALPHA)
        area = PolyCollection(
            list(quads),
            facecolors="none",
            edgecolors=color,
            linewidths=0.0,
            hatch="xx",
            zorder=0.25,
            label="objective unavailable",
            gid=LANDSCAPE_UNAVAILABLE_GID,
        )
        if hasattr(area, "set_hatchcolor"):
            area.set_hatchcolor(color)
        axis.add_collection(area)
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
            alpha=0.5 if light else None,
            corner_mask=False,
        )
    defaults: dict[str, object] = {
        "linewidths": 0.35 if light else 0.5,
        "zorder": 0.2,
        "alpha": 0.6 if light else 1.0,
        # Whole-cell masking, as in the field, so no line enters a hatched cell.
        "corner_mask": False,
    }
    if "cmap" not in overrides:
        defaults["colors"] = FIELD_LINE_COLOR
    lines = _plot_contour(
        axis, x_grid, y_grid, values, levels=resolved, **_artist_options(defaults, overrides)
    )
    return filled, lines


UNAVAILABLE_HATCH_ALPHA = 0.5
"""Opacity of the grey cross hatch over unavailable objective values."""


def _unavailable_symbols(axes: Iterable[Axes]) -> list[Artist]:
    """Return the legend symbol of unavailable objective values when any axes shows them.

    Parameters
    ----------
    axes : Iterable[Axes]
        Panels of one view; their objective backgrounds are drawn already.

    Returns
    -------
    list[Artist]
        One proxy patch with the grey cross hatch and the label ``"objective unavailable"``
        when a panel has a hatch of :data:`LANDSCAPE_UNAVAILABLE_GID`; an empty list otherwise.
        A view adds it to the legend that names its background, once for all panels.
    """
    if not any(
        collection.get_gid() == LANDSCAPE_UNAVAILABLE_GID
        for axis in axes
        for collection in axis.collections
    ):
        return []
    color = to_rgba(NEUTRAL_COLOR, UNAVAILABLE_HATCH_ALPHA)
    symbol = Patch(
        facecolor="none", edgecolor=color, linewidth=0.5, hatch="xx", label="objective unavailable"
    )
    if hasattr(symbol, "set_hatchcolor"):
        symbol.set_hatchcolor(color)
    return [symbol]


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
        The function adds the colorbar as an inset just right of the axes box, so it follows
        the box of an equal-aspect panel. Bands have equal height; the ticks name every band
        limit, including the lowest and highest sampled value, with three significant digits.
    """
    # The colorbar is an inset of the axes box itself, so it stays next to an equal-aspect
    # slice that is narrower than its layout cell; the layout reserves room for the inset.
    colorbar_axis = axis.inset_axes((1.04, 0.0, 0.045, 1.0))
    colorbar = figure.colorbar(
        filled if filled is not None else lines,
        cax=colorbar_axis,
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
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(_tick_number))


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

_LEGEND_COLUMN_STARTS: WeakKeyDictionary[Axes, float] = WeakKeyDictionary()
"""Figure x position (0 left, 1 right) where the column legend above an axes starts."""


def _place_legend_in_column(axis: Axes, start: float) -> None:
    """Start the legends above an axes at the left edge of its grid column.

    Parameters
    ----------
    axis : Axes
        Axes whose present and later legends of :func:`_build_legend` are placed.
    start : float
        Figure x position of the left edge of the grid column of the axes, in ``[0, 1)``.

    Returns
    -------
    None
        The start is kept for the axes, so a rebuilt legend keeps it. Each legend built for
        the axes is then a column legend: it starts at ``start``, it is outside the layout,
        and a blank axes title reserves its height (see Notes).

    Notes
    -----
    A legend above a narrow panel can be wider than the panel. The constrained layout counts
    the overflow as a margin of the panel; a narrower panel has a larger overflow, so the
    panels shrink with every layout pass until they collapse. The layout ignores the width
    of an axes title, so a blank title with a padding of the legend height reserves the
    height above the panel without a width. The legend itself stays outside the layout and
    uses the width of its grid column, also over the y-axis labels of its panel. Keep the
    legend narrower than its grid column, for example with line breaks in long entries.
    """
    _LEGEND_COLUMN_STARTS[axis] = start


def _reserve_legend_height(axis: Axes, legend: Legend) -> None:
    """Take a column legend out of the layout and reserve its height above its axes.

    Parameters
    ----------
    axis : Axes
        Axes of the legend.
    legend : Legend
        Legend placed above the axes by :func:`_build_legend`.

    Returns
    -------
    None
        The legend leaves the layout. The axes title becomes a blank one-point text whose
        padding is the legend height plus 4 points, so the constrained layout keeps that
        height free above the axes, and nothing else. The axes must have no other title.
    """
    legend.set_in_layout(False)
    root = axis.get_figure(root=True)
    dpi = 72.0 if root is None else root.dpi
    height = legend.get_window_extent().height * 72.0 / dpi
    axis.set_title(" ", pad=height + 4.0, fontsize=1.0)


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
        so a legend with another column count is a new legend. It starts at the left edge of
        the axes, or at the left edge of the grid column of the axes for a column legend
        (:func:`_place_legend_in_column`).
    """
    entry_font, title_font = fonts if fonts is not None else (None, None)
    # A column legend (_place_legend_in_column) starts at a figure x position, just above the
    # axes.
    start = _LEGEND_COLUMN_STARTS.get(axis)
    root = axis.get_figure(root=True)
    anchor: dict[str, Any] = (
        {"bbox_to_anchor": (0.0, 1.01)}
        if start is None or root is None
        else {
            "bbox_to_anchor": (start, 1.01),
            "bbox_transform": blended_transform_factory(root.transFigure, axis.transAxes),
        }
    )
    legend = axis.legend(
        handles,
        labels,
        prop=entry_font,
        loc="lower left",
        **anchor,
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
    _show_legend_symbols(legend)
    _LEGEND_SOURCES[legend] = (list(handles), columns, heading)
    if start is not None:
        _reserve_legend_height(axis, legend)
    return legend


LEGEND_PADDING_GID = "legend-padding"
"""Identifier of an empty legend row that only keeps legends of one row at equal heights."""


def _current_ring(axis: Axes) -> PathCollection:
    """Create the empty ring that marks the current design of an animation frame.

    Parameters
    ----------
    axis : Axes
        Panel that shows a path or a history.

    Returns
    -------
    PathCollection
        Hidden open dark ring labeled "current design", above the data; frames move it with
        :func:`_set_marker_offsets`.
    """
    ring = axis.scatter(
        [],
        [],
        s=170.0,
        facecolors="none",
        edgecolors="#1A1A1A",
        linewidths=1.4,
        zorder=4.4,
        clip_on=False,
        in_layout=False,
        label="current design",
    )
    ring.set_visible(False)
    return ring


def _add_legend_entry(axis: Axes, artist: Artist, label: str) -> None:
    """Append one entry to the legend that this module built above an axes.

    Parameters
    ----------
    axis : Axes
        Axes with a legend from :func:`_build_legend`; without one nothing changes.
    artist : Artist
        Plotted artist that the new entry lists.
    label : str
        Entry text.

    Returns
    -------
    None
        The legend is rebuilt with the same columns, title, and fonts, plus the new entry.
    """
    legend = axis.get_legend()
    source = None if legend is None else _LEGEND_SOURCES.get(legend)
    if legend is None or source is None:
        return
    handles, columns, heading = source
    texts = legend.get_texts()
    title = legend.get_title().get_text() or None
    fonts = (
        texts[0].get_fontproperties().copy() if texts else FontProperties(),
        legend.get_title().get_fontproperties().copy() if title is not None else None,
    )
    _build_legend(
        axis,
        [*handles, artist],
        [*(text.get_text() for text in texts), label],
        columns,
        title,
        heading,
        fonts,
    )


_COUNTED_ENTRIES: WeakSet[Artist] = WeakSet()
"""Artists whose legend entry states a count; the entry is shown also for a count of zero."""


def _mark_counted(artist: Artist) -> None:
    """Mark an artist whose legend entry states a count of its designs.

    Parameters
    ----------
    artist : Artist
        Artist whose legend text carries a count, such as ``"target kept: 0"``.

    Returns
    -------
    None
        The legend sync shows the entry in every frame: a zero count is information, not an
        absent feature.
    """
    _COUNTED_ENTRIES.add(artist)


def _artist_has_data(artist: Artist) -> bool:
    """Tell whether a plotted artist shows anything in the current frame.

    Parameters
    ----------
    artist : Artist
        Artist that a legend entry lists.

    Returns
    -------
    bool
        False for a padding row (gid :data:`LEGEND_PADDING_GID`), an artist of an axes that
        is hidden, a marker set without a finite position, or a line without a finite segment
        (a marker line without a finite point). True otherwise,
        also for a proxy symbol outside any axes and for an entry that states a count
        (:func:`_mark_counted`).
    """
    if artist.get_gid() == LEGEND_PADDING_GID:
        return False
    if artist.axes is None or artist in _COUNTED_ENTRIES:
        return True
    if not artist.get_visible():
        return False
    if isinstance(artist, PathCollection):
        offsets = np.ma.filled(
            np.ma.asarray(artist.get_offsets(), dtype=np.float64).reshape(-1, 2), np.nan
        )
        return bool(np.any(np.all(np.isfinite(offsets), axis=1)))
    if isinstance(artist, Line2D):
        points = np.ma.filled(
            np.ma.asarray(artist.get_xydata(), dtype=np.float64).reshape(-1, 2), np.nan
        )
        finite = np.all(np.isfinite(points), axis=1)
        # A marker shows at one finite point; a line without markers needs a segment of two
        # consecutive finite points.
        if artist.get_marker() not in (None, "None", "none", "", " "):
            return bool(np.any(finite))
        return bool(np.any(finite[:-1] & finite[1:]))
    return True


ABSENT_ENTRY_ALPHA = 0.3
"""Opacity of an animation legend entry whose feature is absent in the shown frame."""


def _sync_legend_entries(figure: Figure, *, keep_slots: bool) -> int:
    """Show only the legend entries of artists that show something.

    Parameters
    ----------
    figure : Figure
        Figure whose legends were built by :func:`_build_legend`.
    keep_slots : bool
        True (animations) keeps every entry in its built slot, so no entry moves between
        frames; an absent entry stays readable but faded (:data:`ABSENT_ENTRY_ALPHA`), so the
        reader sees that its feature appears in a later frame and the legend has no blank row.
        False (a static figure) lists the shown entries in their built order and moves the
        absent entries to the end as transparent rows, so the list has no gap.

    Returns
    -------
    int
        Number of faded entries (animations only; static figures return 0). Each legend is
        rebuilt; entries without data in the shown frame (an empty marker set,
        a final design that is not reached yet, a survivor decision with no design) are faded
        or transparent as described above, and padding rows are always transparent. The legend
        keeps its height, so the panels do not move. Proxy symbols, such as arrow keys, always
        count as shown.
    """
    faded = 0
    for legend in list(figure.findobj(Legend)):
        source = _LEGEND_SOURCES.get(legend)
        axis = legend.axes
        if source is None or axis is None:
            continue
        handles, columns, heading = source
        texts = legend.get_texts()
        entries = [
            (artist, text.get_text(), _artist_has_data(artist))
            for artist, text in zip(handles, texts, strict=False)
        ]
        # The source keeps the built (canonical) order; only a static figure moves absent
        # entries to the end.
        ordered = (
            entries
            if keep_slots
            else [entry for entry in entries if entry[2]]
            + [entry for entry in entries if not entry[2]]
        )
        title = legend.get_title().get_text() or None
        fonts = (
            texts[0].get_fontproperties().copy() if texts else FontProperties(),
            legend.get_title().get_fontproperties().copy() if title is not None else None,
        )
        rebuilt = _build_legend(
            axis,
            [artist for artist, _, _ in ordered],
            [label for _, label, _ in ordered],
            columns,
            title,
            heading,
            fonts,
        )
        if keep_slots:
            # The rebuilt legend keeps the canonical order for the next frame.
            _LEGEND_SOURCES[rebuilt] = (list(handles), columns, heading)
        # Faded or transparent, not hidden: a hidden text takes no height, and the legend
        # would shrink and move the panel below it.
        for (artist, _, shown), text, symbol in zip(
            ordered, rebuilt.get_texts(), rebuilt.legend_handles, strict=False
        ):
            if not shown:
                padding = artist.get_gid() == LEGEND_PADDING_GID
                alpha = ABSENT_ENTRY_ALPHA if keep_slots and not padding else 0.0
                faded += alpha > 0.0
                text.set_alpha(alpha)
                if symbol is not None:
                    symbol.set_alpha(alpha)
    return faded


def _show_legend_symbols(legend: Legend) -> None:
    """Make every symbol of a legend visible and give scatter symbols a readable size.

    Parameters
    ----------
    legend : Legend
        New legend whose symbols are adjusted in place.

    Returns
    -------
    None
        A legend symbol copies the visibility of its artist, and an empty marker set waits
        hidden for its first frame; the symbol itself is made visible. Scatter symbols take
        their plotted size between 24 and 70 square points, so the small markers of a large
        population still show and large markers stay compact.
    """
    for symbol in legend.legend_handles:
        if symbol is None:
            continue
        symbol.set_visible(True)
        if isinstance(symbol, PathCollection):
            sizes = symbol.get_sizes()
            plotted = float(sizes[0]) if len(sizes) else 30.0
            symbol.set_sizes([float(np.clip(plotted, 24.0, 70.0))])


def _figure_legend_above(
    figure: Figure | SubFigure,
    handles: Sequence[Artist],
    labels: Sequence[str],
    *,
    max_columns: int,
) -> Legend:
    """Place one legend for all panels above them, centered, in the most columns that fit.

    Parameters
    ----------
    figure : Figure | SubFigure
        Figure with a constrained layout, or a subfigure of one; the layout reserves the legend
        height. A subfigure below the figure title keeps the legend under the title.
    handles : Sequence[Artist]
        Nonempty plotted artists that the legend lists.
    labels : Sequence[str]
        Entry texts, one per handle.
    max_columns : int
        Largest number of columns; balanced rows decide the count below it.

    Returns
    -------
    Legend
        Figure legend at ``"outside upper center"``, below the figure title, whose width is
        at most 96 percent of the figure width (one column when nothing narrower fits).

    Notes
    -----
    A figure of many equal panels shares one set of symbols. One legend across the top then
    takes one or two rows instead of a tall column above the first, narrow panel.
    """
    width = figure.bbox.width
    legend: Legend | None = None
    for columns in range(min(max_columns, len(handles)), 0, -1):
        rows = int(np.ceil(len(handles) / columns))
        if int(np.ceil(len(handles) / rows)) != columns:
            continue
        if legend is not None:
            legend.remove()
        legend = figure.legend(
            handles,
            labels,
            loc="outside upper center",
            ncols=columns,
            frameon=False,
            handlelength=1.6,
            handletextpad=0.5,
            columnspacing=1.6,
        )
        _show_legend_symbols(legend)
        if legend.get_window_extent().width <= 0.96 * width:
            break
    assert legend is not None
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


def _history_ticks(iterations: ArrayLike, maximum: int) -> FloatArray:
    """Select at most ``maximum`` retained iteration coordinates as ticks, keeping both ends.

    Parameters
    ----------
    iterations : ArrayLike
        Retained iteration coordinates of a history, any shape and order; a repeated value
        counts once.
    maximum : int
        Largest number of ticks, at least two.

    Returns
    -------
    FloatArray
        The sorted unique coordinates ``u`` when there are at most ``maximum`` of them.
        Otherwise ``u[floor(k * (u.size - 1) / (maximum - 1) + 0.5)]`` for
        ``k = 0, ..., maximum - 1``: positions spread evenly over the sorted list, which always
        keep the first and the last coordinate.

    Notes
    -----
    The index rounds halves up. ``numpy.round`` rounds halves to even and would select
    another coordinate in the half-way case, for example the second of three ticks of
    ``0, ..., 5`` (index 2.5). The integer form ``(2 k (n - 1) + m - 1) // (2 (m - 1))``, with
    ``n = u.size`` and ``m = maximum``, equals ``floor(k (n - 1) / (m - 1) + 0.5)`` exactly.
    Each tick is a retained coordinate, so a sparse history gets no label for an omitted
    iteration.
    """
    unique = np.unique(np.asarray(iterations, dtype=np.float64))
    if unique.size <= maximum:
        return unique
    steps = maximum - 1
    indices = [(2 * k * (unique.size - 1) + steps) // (2 * steps) for k in range(maximum)]
    return unique[indices]


def _iteration_axis(
    axis: Axes, maximum_ticks: int | None = None, iterations: ArrayLike | None = None
) -> None:
    """Label an iteration axis and keep its ticks on whole iterations.

    Parameters
    ----------
    axis : Axes
        Axes whose x axis counts iterations.
    maximum_ticks : int | None
        None (default) keeps at most six automatic whole-number ticks. An integer of at least
        two places the ticks at :func:`_history_ticks` of ``iterations`` with that cap.
    iterations : ArrayLike | None
        Retained iteration coordinates of the plotted history; required with ``maximum_ticks``
        and None without it.

    Returns
    -------
    None
        The function sets the label and the tick locator in place. Explicit ticks are labeled
        with their integer coordinates.

    Raises
    ------
    ValueError
        If only one of ``maximum_ticks`` and ``iterations`` is supplied.
    """
    if (maximum_ticks is None) != (iterations is None):
        raise ValueError("maximum_ticks and iterations must be supplied together.")
    axis.set_xlabel("iteration")
    if maximum_ticks is None or iterations is None:
        # At most six whole-number ticks, so long histories do not crowd the axis.
        axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        return
    # Explicit ticks change the axis decoration only; every retained sample stays drawn.
    axis.xaxis.set_major_locator(FixedLocator(_history_ticks(iterations, maximum_ticks).tolist()))
    axis.xaxis.set_major_formatter(FuncFormatter(_whole_number_tick))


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


_INEQUALITY_LINE_STYLES: tuple[str | tuple[float, tuple[float, ...]], ...] = (
    "solid",
    (0.0, (4.0, 1.5, 1.0, 1.5)),
    (0.0, (1.0, 1.5)),
    (0.0, (3.0, 1.2, 1.0, 1.2, 1.0, 1.2)),
)
"""Line styles of inequality boundaries 1, 2, 3, 4 (then repeated): solid, dash-dot, dotted,
dash-dot-dot, with short periods that show in a legend key."""

_EQUALITY_LINE_STYLES: tuple[str | tuple[float, tuple[float, ...]], ...] = (
    (0.0, (3.0, 1.5)),
    (0.0, (6.0, 2.0)),
    (0.0, (1.5, 1.5, 1.5, 3.5)),
)
"""Line styles of equality boundaries 1, 2, 3 (then repeated): dashed, long dashes, dash pairs,
with short periods that show in a legend key."""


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
        Matplotlib contour styles, including colors, linewidths, linestyles, gid, and label.
        Defaults use width 1.6 and identifiers ``OptimizationInequalityConstraintBoundary``
        and ``OptimizationEqualityConstraintBoundary``. Without a caller ``linestyles``,
        boundaries of one kind take different line styles in order (inequalities: solid,
        dash-dot, dotted, dash-dot-dot; equalities: dashed, long dashes, dash pairs), so
        each boundary has its own legend key. Contour levels are fixed at zero.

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
    caller_styles = (inequality_options or {}, equality_options or {})
    for values, options, kind, caller, cycle in zip(
        residuals,
        styles,
        ("inequality", "equality"),
        caller_styles,
        (_INEQUALITY_LINE_STYLES, _EQUALITY_LINE_STYLES),
        strict=True,
    ):
        label = options.pop("label", None)
        handles: list[QuadContourSet] = []
        for index in range(values.shape[1]):
            # Boundaries of one kind differ by line style, so each has its own legend key; a
            # caller line style applies to all of them.
            style = (
                options
                if "linestyles" in caller
                else {**options, "linestyles": [cycle[index % len(cycle)]]}
            )
            handle = _plot_contour(
                ax,
                x_values,
                y_values,
                values[:, index].reshape(x_values.shape),
                levels=[0.0],
                **style,
            )
            handle.set_label(f"{kind} boundary {index + 1}" if label is None else str(label))
            handles.append(handle)
        groups.append(tuple(handles))
    return groups[0], groups[1]


def _history_renderer(renderer: str) -> HistoryRenderer:
    """Validate and normalize a history-drawing routine name.

    The function matches the drawing routine name under the choice-name rule of
    :mod:`designoptpy.core.choices`.
    It rejects names outside the supported line, step, stem, and logarithmic drawing routines.

    A renderer is the drawing routine used for a data series.
    Line, step, and stem routines connect or mark samples differently; logarithmic routines
    change axis scales.

    Parameters
    ----------
    renderer : str
        ``"line"``, ``"stairs"``, ``"stem"``, ``"semilogx"``, ``"semilogy"``, or ``"loglog"``,
        matched under the choice-name rule of :mod:`designoptpy.core.choices`.

    Returns
    -------
    HistoryRenderer
        Canonical renderer name.

    Raises
    ------
    ValueError
        The name is not supported.
    """
    supported: tuple[HistoryRenderer, ...] = (
        "line",
        "stairs",
        "stem",
        "semilogx",
        "semilogy",
        "loglog",
    )
    return parse_choice(renderer, supported, name="line_type")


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
            # Faded or transparent entries (absent features, padding rows) keep their opacity.
            text_alphas = [text.get_alpha() for text in legend.get_texts()]
            symbol_alphas = [
                None if symbol is None else symbol.get_alpha() for symbol in legend.legend_handles
            ]
            legend.remove()
            rebuilt = axis.legend(**_artist_options(legend_defaults, caller))
            if "handles" not in caller:
                for text, alpha in zip(rebuilt.get_texts(), text_alphas, strict=False):
                    if alpha is not None:
                        text.set_alpha(alpha)
                for symbol, alpha in zip(rebuilt.legend_handles, symbol_alphas, strict=False):
                    if symbol is not None and alpha is not None:
                        symbol.set_alpha(alpha)
    # A figure of this package already uses the constrained layout, which also places
    # colorbars and legends; only a caller figure without a layout engine is tightened.
    if result.figure.get_layout_engine() is None:
        result.figure.tight_layout()
    if options.save_path is not None:
        target = Path(options.save_path)
        if target.suffix == "":
            target = target / default_filename
        _save_point_figure(result.figure, target, options.save_options)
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
        Magnitudes below 0.001 or from 100000 on use a power of ten, and magnitudes from 1000
        to 100000 are rounded integers (``"2510"``), so the numbers of one figure share one
        form.
        Negative values and powers of ten use math text, which has the minus sign that the
        Computer Modern text font lacks. NaN gives ``"unavailable"``; infinities give the
        math-text infinity sign.
    """
    if np.isnan(value):
        return "unavailable"
    if not np.isfinite(value):
        return r"$\infty$" if value > 0.0 else r"$-\infty$"
    # The branches use the magnitude after rounding to three significant digits, so 999.6
    # (shown as 1000) and 99999 (shown as 1.00 x 10^5) take the form of their shown value.
    magnitude = abs(float(f"{value:.2e}"))
    if value != 0.0 and (magnitude < 1e-3 or magnitude >= 1e5):
        mantissa, exponent = f"{value:.2e}".split("e")
        if not trailing_zeros:
            mantissa = mantissa.rstrip("0").rstrip(".")
        return f"${mantissa} \\times 10^{{{int(exponent)}}}$"
    if magnitude >= 1e3:
        # Three significant digits as a plain integer: 2510, not 2.51 x 10^3.
        text = f"{float(f'{value:.2e}'):.0f}"
        return f"${text}$" if value < 0.0 else text
    text = f"{value:#.3g}" if trailing_zeros and value != 0.0 else f"{value:.3g}"
    text = text.rstrip(".")
    if "e" in text:
        mantissa, exponent = text.split("e")
        return f"${mantissa} \\times 10^{{{int(exponent)}}}$"
    return f"${text}$" if value < 0.0 else text


def _tick_number(value: float, _position: int | None) -> str:
    """Return a tick label in the number form of the figures, without trailing zeros.

    Parameters
    ----------
    value : float
        Tick value.
    _position : int or None
        Tick index from Matplotlib; not needed.

    Returns
    -------
    str
        ``_number(value, trailing_zeros=False)``.

    Notes
    -----
    A module-level function, unlike a ``lambda``, has an import name, so a figure that uses
    it as a tick formatter can be pickled into an editable figure file.
    """
    return _number(value, trailing_zeros=False)


def _whole_number_tick(value: float, _position: int | None) -> str:
    """Return a tick label rounded to a whole number, such as an iteration number.

    Parameters
    ----------
    value : float
        Tick value.
    _position : int or None
        Tick index from Matplotlib; not needed.

    Returns
    -------
    str
        The value with no decimals, for example ``"12"``.

    Notes
    -----
    A module-level function keeps the figure picklable (see :func:`_tick_number`).
    """
    return f"{value:.0f}"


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
            # A light color (cyan, yellow) is drawn darker as a line, so a thin dense history
            # stays visible when the figure is reduced or printed.
            "color": darker_color(color, 0.8) if is_light_color(color) else color,
            # Dense histories lose their markers, so each one also takes its own line style.
            "linestyle": _LINE_STYLES[
                ((index + index // len(ITEM_COLORS)) if dense else index // len(ITEM_COLORS))
                % len(_LINE_STYLES)
            ],
            "linewidth": 1.3 if dense else 1.5,
            "marker": "None" if dense else marker,
            "markersize": size,
            "markerfacecolor": color,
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


def _mark_infeasible_history(axis: Axes, result: OptimizationResult) -> PathCollection | None:
    """Mark the objective values of infeasible recorded designs with red crosses.

    Parameters
    ----------
    axis : Axes
        Objective-history axes with iteration numbers across.
    result : OptimizationResult
        Result whose ``ConstrainedIteration`` records hold constraint values.

    Returns
    -------
    PathCollection | None
        Red crosses at ``(iteration, objective)`` of each record that is infeasible under its
        source tolerances (``ConstraintValues.feasible``), labeled "infeasible design", or None
        when no record is infeasible. The start design (iteration 0), which no record holds, is
        evaluated once with the constraint sources (``evaluate_constraints``) and marked too
        when it is infeasible. Feasible records get green circles (labeled "feasible design"),
        as in the constraint-progress views.

    Notes
    -----
    An infeasible design can have an objective below the final value only because it violates
    a constraint; the cross keeps the reader from reading that dip as progress. The start
    evaluation can run the constraint callbacks once more; it does not change solver counts.
    """
    records = [item for item in result.history if isinstance(item, ConstrainedIteration)]
    bad = [
        (float(item.iteration), float(item.objective_value))
        for item in records
        if not bool(np.asarray(item.constraints.feasible()).reshape(-1)[0])
    ]
    if records and records[0].iteration != 0 and result.problem.has_constraints:
        start = result.problem.evaluate_constraints(result.initial_point)
        if not bool(np.asarray(start.feasible()).reshape(-1)[0]):
            bad.insert(0, (0.0, float(np.asarray(result.objective_history)[0])))
    good = [
        (float(item.iteration), float(item.objective_value))
        for item in records
        if bool(np.asarray(item.constraints.feasible()).reshape(-1)[0])
    ]
    if good:
        # Feasible records are green circles, as in the constraint-progress views.
        good_points = np.asarray(good)
        axis.scatter(
            good_points[:, 0],
            good_points[:, 1],
            marker="o",
            s=34.0,
            color=GOOD_COLOR,
            edgecolors="white",
            linewidths=0.5,
            zorder=3.3,
            clip_on=False,
            label="feasible design",
        )
    if not bad:
        return None
    points = np.asarray(bad)
    return axis.scatter(
        points[:, 0],
        points[:, 1],
        marker="X",
        s=34.0,
        color=BAD_COLOR,
        edgecolors=darker_color(BAD_COLOR, 0.6),
        linewidths=0.5,
        zorder=3.3,
        clip_on=False,
        label="infeasible design",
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
        _mark_persistent(
            axis.axhline(
                float(values[-1]),
                color=NEUTRAL_COLOR,
                linestyle=":",
                linewidth=1.0,
                zorder=1.0,
                label=f"final value, {_number(float(values[-1]))}",
            )
        )
    axis.set_ylabel(label)
    _iteration_axis(axis)


MAX_BOUNDARY_ENTRIES = 4
"""Largest number of boundaries of one kind that get one legend entry each."""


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
        Legend symbols: the shaded region, when present, then one symbol per boundary, with
        its own line style. More than :data:`MAX_BOUNDARY_ENTRIES` boundaries of one kind, or a
        caller label, give one entry for that kind, with the count.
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
        count = len(handles)
        caller_label = None if options is None else options.get("label")
        if caller_label is None and count <= MAX_BOUNDARY_ENTRIES:
            for index, handle in enumerate(handles, start=1):
                own_symbols, _ = handle.legend_elements()
                if own_symbols:
                    own_symbols[0].set_label(
                        f"{kind} boundary" if count == 1 else f"{kind} boundary {index}"
                    )
                    symbols.append(own_symbols[0])
            continue
        boundary_symbols, _ = handles[0].legend_elements()
        if boundary_symbols:
            # A caller label names the boundaries; otherwise the kind and count do.
            boundary_symbols[0].set_label(
                str(caller_label)
                if caller_label is not None
                else f"{kind} boundary"
                if count == 1
                else f"{kind} boundaries ({count})"
            )
            symbols.append(boundary_symbols[0])
    return symbols
