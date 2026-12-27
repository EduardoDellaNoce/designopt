# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Figure options, objective landscapes, and the drawing steps that the point plots share.

:class:`PlotOptions` styles and saves a finished figure. :class:`ProgressStyleOptions` holds the
Matplotlib keyword mappings of each kind of plotted evidence. :class:`PlotResult` returns a
figure and its axes. A Matplotlib artist is a drawable object, such as a line, a marker
collection, or a text label. Display limits change the figure only, never the optimization
bounds.

Objective landscapes
--------------------
A landscape is a scalar field on a two-dimensional slice of the design space. Two design
coordinates vary on a grid, and every other coordinate stays at the initial design. The plotted
scalar is the merit of the saved evaluation policy
(:meth:`~designoptpy.point.results.OptimizationResult.merit_function`) when the result has
``evaluation_options``, and the problem objective otherwise. :func:`objective_landscape`
evaluates a landscape once as a :class:`LandscapeGrid`, which several views can draw.

- Cost: each grid point is one design row, so ``r`` nodes per coordinate (``contour_resolution`` in
  most views) cost ``r**2`` callback rows. A cap on the grid points rejects a large grid before the
  first call, and a batch size limits the rows of one call.
- Masking: ``+inf`` marks an unavailable value, for example a design that the model rejects.
  The views leave such points out of the levels, the field, and the colorbar, and hatch their
  grid cells in grey, with the legend entry "objective unavailable". White is the low end of
  the field colors, so an unmasked blank area would read as low values. NaN is malformed data,
  and ``-inf`` has no meaning as the value of a design, so both raise ``ValueError``, as does a
  landscape without a finite value.
- Slice: a landscape describes one slice. A recorded path is a projection of full designs, so
  the recorded value of a design can differ from the background value under it when the other
  coordinates change.

Constraint boundaries
---------------------
A residual is the signed value of a constraint. An inequality holds where ``c <= 0``, and an
equality where ``ceq = 0``. A boundary is the zero level set of a residual. Matplotlib
interpolates it between sampled grid points, so a coarse grid can miss a small region or a
crossing between points of the same sign. An equality that touches zero without a sign
change, such as ``(x - y)**2``, need not give a drawn boundary. The drawn boundaries and
regions ignore nonzero solver tolerances and describe only the sampled slice.

Cost: each constraint callback runs once per grid row. With a merit background, the merit batch
already observes the constraints, so the boundaries reuse those values and call no constraint
callback again.

Plot evaluations
----------------
A view that evaluates designs runs the callbacks of ``result.problem`` again, for example for a
landscape, a constraint boundary, a reference gradient, or a constraint check of the start design.
For a result of a point solver or of ``solve``, these are the caller's callbacks, so the calls stay
outside the counts and the evaluation budget of the finished run.
:meth:`~designoptpy.point.results.OptimizationResult.merit_function` names the exception.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import wraps
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal, cast
from weakref import WeakKeyDictionary, WeakSet

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.collections import PathCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.container import StemContainer
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure, SubFigure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, Formatter, FuncFormatter, MultipleLocator
from matplotlib.transforms import blended_transform_factory
from mpl_toolkits.mplot3d.art3d import Line3D
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import (
    DecadeLocator,
    ExactDecimalFormatter,
    save_figure,
    tick_locator,
    use_exact_decimal_ticks,
)
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    ITEMS_PER_LINE_STYLE,
    LEGEND_SPACING,
    NEUTRAL_COLOR,
    FigureColumn,
    darker_color,
    figure_style,
    is_light_color,
    item_color,
    text_size,
)
from designoptpy.point.evaluation import ObjectiveEvaluator
from designoptpy.point.methods.simplex import SimplexIteration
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
    """Matplotlib keyword mappings for the artists of the point plots.

    Each field replaces the default keywords of one kind of artist; None keeps the defaults.
    Function arguments, not these mappings, control plot behavior. Ordinary containers are copied
    into read-only storage; Matplotlib objects inside them stay shared.

    Attributes
    ----------
    contour : Mapping[str, object] | None, default=None
        Objective contour lines on the design-space axes. A ``corner_mask`` other than False
        raises ``ValueError`` when the lines are drawn, because the background masks whole grid
        cells around unavailable values.
    surface : Mapping[str, object] | None, default=None
        Objective surface of three-dimensional plots.
    surface_scatter : Mapping[str, object] | None, default=None
        Sample points over the objective surface.
    current_population : Mapping[str, object] | None, default=None
        Population at the current iteration.
    next_population : Mapping[str, object] | None, default=None
        Population produced for the next iteration.
    final_population : Mapping[str, object] | None, default=None
        Population at the final iteration.
    optimum_candidate : Mapping[str, object] | None, default=None
        Best candidate found so far.
    path : Mapping[str, object] | None, default=None
        Line through successive designs.
    objective_line : Mapping[str, object] | None, default=None
        Objective-value history line.
    direction_arrow : Mapping[str, object] | None, default=None
        Arrow of the step direction at each iteration.
    initial_point : Mapping[str, object] | None, default=None
        Marker at the initial design.
    intermediate_point : Mapping[str, object] | None, default=None
        Markers at intermediate designs.
    final_point : Mapping[str, object] | None, default=None
        Marker at the final design.
    gradient_arrow : Mapping[str, object] | None, default=None
        Arrow of the objective gradient: ``FancyArrowPatch`` properties of its shaft and
        head. The shaft is short-dashed by default; the head stays solid.
    search_direction_arrow : Mapping[str, object] | None, default=None
        Arrow of the search direction of a line search.
    violation_history : Mapping[str, object] | None, default=None
        History of the largest constraint violation.
    inequality_constraint, equality_constraint : Mapping[str, object] | None, default=None
        Inequality and equality boundary contours.
    line_search_curve : Mapping[str, object] | None, default=None
        Objective curve along the search direction of a line search.
    bracketing_point : Mapping[str, object] | None, default=None
        Line-search trials of the bracketing phase.
    sectioning_point : Mapping[str, object] | None, default=None
        Line-search trials of the sectioning phase and of every other saved phase.
    backtracking_point : Mapping[str, object] | None, default=None
        Line-search trials of sufficient-decrease backtracking, including Armijo records. None
        uses ``sectioning_point``; the trials keep their own backtracking category.
    accepted_point : Mapping[str, object] | None, default=None
        Selected design-update step of a line search, including a zero no-motion fallback.
    stage_scatter : Mapping[str, object] | None, default=None
        Marker options of every algorithm-stage scatter, applied before the stage defaults.
    stage_line : Mapping[str, object] | None, default=None
        Stage connector lines.
    donor_vector : Mapping[str, object] | None, default=None
        Differential-evolution donor vectors.
    selected_donor : Mapping[str, object] | None, default=None
        Population members drawn as mutation donors. None uses ``donor_vector``.
    trial_vector : Mapping[str, object] | None, default=None
        Differential-evolution trial vectors in the recombination and selection panels.
    target_vector : Mapping[str, object] | None, default=None
        Target rows in the differential-evolution recombination panel, applied over the
        ``current_population`` style.
    recombination_donor : Mapping[str, object] | None, default=None
        Donor vectors in the differential-evolution recombination panel, applied over the
        ``donor_vector`` style at 45 % opacity.
    population_not_maintained : Mapping[str, object] | None, default=None
        Population members replaced by a trial vector.
    trial_vector_not_maintained : Mapping[str, object] | None, default=None
        Rejected trial vectors.
    selection_parents : Mapping[str, object] | None, default=None
        Selected genetic-algorithm parents.
    crossover_offspring : Mapping[str, object] | None, default=None
        Crossover offspring.
    mutation_population_not_contributing : Mapping[str, object] | None, default=None
        Population members replaced before mutation.
    mutation_population_mutated : Mapping[str, object] | None, default=None
        Mutated population.
    selection_population_not_maintained : Mapping[str, object] | None, default=None
        Population members discarded by survivor selection.
    selection_mutated_not_maintained : Mapping[str, object] | None, default=None
        Mutated candidates discarded by survivor selection.
    individual_best_position : Mapping[str, object] | None, default=None
        Particle-swarm personal-best positions.
    global_best_position : Mapping[str, object] | None, default=None
        Particle-swarm global-best position.
    velocities : Mapping[str, object] | None, default=None
        Particle-swarm velocity arrows.

    Raises
    ------
    TypeError
        A field is neither a mapping nor None.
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
        """Validate the fields and store read-only copies; the class docstring states the rules."""
        for field_name in self.__dataclass_fields__:
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{field_name} must be a mapping when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class PlotResult:
    """Figure and axes that a plot function returns.

    The Matplotlib objects stay mutable, so the caller can adjust, save, or close the plot.

    Attributes
    ----------
    figure : Figure
        Figure that holds the axes.
    axes : tuple[Axes, ...]
        Data axes that the plot function drew.
    """

    figure: Figure
    axes: tuple[Axes, ...]


@dataclass(frozen=True, slots=True, eq=False)
class PlotOptions(ImmutableArrayRecord):
    """Styling and export of a finished figure.

    The options apply to the returned figure and its data axes only. Each ``*_options`` field is a
    mapping of Matplotlib keyword options.

    Attributes
    ----------
    save_path : str | Path | None, default=None
        Destination of the saved figure. A path without a suffix is a folder that receives the
        default file name of the plot function. None does not save. Missing folders are created.
        An existing file is replaced; a failed export keeps the previous file.
    close_after_saving : bool, default=False
        True closes the figure after it is saved.
    figure_options : Mapping[str, Any] | None, default=None
        Options for ``Figure.set``.
    save_options : Mapping[str, Any] | None, default=None
        Options for ``Figure.savefig``. Raster images have 200 dots per inch unless ``"dpi"`` is
        given; a ``"dpi"`` other than ``"figure"`` must be finite and positive. The saved image is
        the whole figure unless ``"bbox_inches"`` is given. The export also writes the editable
        figure file ``<name>.pickle.gz`` beside the image, which
        :func:`designoptpy.core.plotting.load_figure` opens again as a live figure. The entry
        ``"pickle_file"`` is not forwarded: False leaves out the editable figure file.
    line_options : Mapping[str, Any] | None, default=None
        Options for every line artist of each axes.
    axes_options : Mapping[str, Any] | None, default=None
        Options for ``Axes.set`` of each axes.
    legend_options : Mapping[str, Any] | None, default=None
        Options for rebuilding the legend of each axes that has one.
    title_options, xlabel_options, ylabel_options : Mapping[str, Any] | None, default=None
        Options for the title, the x-axis label, and the y-axis label of each axes.
    zlabel_options : Mapping[str, Any] | None, default=None
        Options for the z-axis label of each three-dimensional axes.
    show_grid : bool | str, default=True
        True shows the major grid and False hides it. ``"minor"`` also shows minor gridlines.
    axis_font_size : float | None, default=None
        Font size of tick labels and axis labels, in points, finite and positive. None keeps
        the tick-label and axis-label sizes of the shared style
        (:data:`designoptpy.core.plotting.style.TEXT_SIZE_FACTORS`).
    title_font_size : float | None, default=None
        Font size of the axes titles, in points, finite and positive. None keeps the
        panel-title size of the shared style.

    Raises
    ------
    TypeError
        A field has an unsupported type.
    ValueError
        ``show_grid`` is text other than ``"minor"``, or a font size is not finite and positive.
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
    axis_font_size: float | None = None
    title_font_size: float | None = None

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies; the class docstring states the rules."""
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
            if getattr(self, name) is None:
                continue
            value = float(getattr(self, name))
            if value <= 0.0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and positive.")
        ImmutableArrayRecord.__post_init__(self)


def _savefig_keywords(options: Mapping[str, Any] | None) -> dict[str, Any]:
    """Copy stored save options into plain dictionaries for ``Figure.savefig``.

    Option records store nested mappings as read-only snapshots. Some Matplotlib writers need plain
    dictionaries (the PNG writer calls ``pil_kwargs.copy()``), so each nested mapping, at any depth,
    becomes a new ``dict``. Other values stay the same objects. None gives an empty dictionary.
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
    """Save a figure as an image and an editable figure file; the figure stays open.

    Parameters
    ----------
    figure : Figure
        Figure to save.
    target : Path
        Image destination; its suffix, such as ``.png``, names the format.
    save_options : Mapping[str, Any] | None
        Keywords for ``Figure.savefig``, plus the optional entry ``"pickle_file"`` (default True),
        which is not forwarded.

    Returns
    -------
    tuple[Path, ...]
        The image and, unless ``"pickle_file"`` is False or the figure cannot be pickled, the
        editable figure file ``<name>.pickle.gz``.

    Notes
    -----
    The saved image is the whole figure (``bbox_inches=None``) unless the options give
    ``"bbox_inches"``, so the frames of one sequence keep the same size and axes position.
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
    """Decorate a plot function so that a failed call closes the figures it created.

    The decorator compares the open figure numbers before and after the call. Figures that existed
    before the call stay open, and the exception propagates.
    """

    @wraps(function)
    def guarded(*args: P.args, **kwargs: P.kwargs) -> T:
        """Call the plot function and close its new figures if it raises."""
        previous = set(plt.get_fignums())
        try:
            return function(*args, **kwargs)
        except BaseException:
            for number in set(plt.get_fignums()) - previous:
                plt.close(number)
            raise

    return guarded


def _target_axes(ax: Axes | None) -> tuple[Figure, Axes]:
    """Return the caller axes and their figure, or a new figure with one axes.

    Caller axes keep the artists already on them.
    """
    if ax is None:
        figure, axis = plt.subplots()
        return figure, axis
    return cast(Figure, ax.figure), ax


def _artist_options(
    defaults: Mapping[str, object],
    overrides: Mapping[str, object] | None,
) -> dict[str, Any]:
    """Return a new dictionary of the defaults, updated with the overrides.

    Neither mapping changes, and the values stay shared. None keeps every default.
    """
    options = dict(defaults)
    if overrides is not None:
        options.update(overrides)
    return cast(dict[str, Any], options)


def _variable_names(dimension: int, names: Sequence[str] | None) -> tuple[str, ...]:
    """Return one label per design coordinate: the given names, or ``$x_{1}$``, ``$x_{2}$``, ....

    Parameters
    ----------
    dimension : int
        Number of design coordinates, nonnegative.
    names : Sequence[str] | None
        One text label per coordinate, or None for one-based math-text names.

    Returns
    -------
    tuple[str, ...]
        ``dimension`` labels in coordinate order.

    Raises
    ------
    ValueError
        ``names`` has another length than ``dimension`` or holds a value that is not text.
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
    """Show or hide the grid of an axes, in place.

    Parameters
    ----------
    axis : Axes
        Axes to change.
    show_grid : bool | str
        True shows the major grid and False hides it. ``"minor"`` (matched under the choice-name
        rule of :mod:`designoptpy.core.choices`) turns on minor ticks and shows both grids.

    Raises
    ------
    ValueError
        ``show_grid`` is other text.
    """
    if isinstance(show_grid, bool):
        axis.grid(show_grid)
        return
    parse_choice(show_grid, ("minor",), name="show_grid")
    axis.minorticks_on()
    axis.grid(True, which="both")


def _finite_limits(lower: float, upper: float) -> tuple[float, float]:
    """Return limits with ``lower < upper``, widening equal limits.

    Unequal finite limits stay unchanged. Equal limits widen by ``0.05 * max(1, |lower|)`` on each
    side.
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
    """Return finite display limits of one design coordinate.

    With ``use_design_space_limits``, two finite bounds are the limits. An infinite bound takes the
    history extreme on its side, padded by five percent of the history range. Without it, the
    limits are the history range. Equal limits widen as in :func:`_finite_limits`.

    Parameters
    ----------
    result : OptimizationResult
        Result with a finite ``point_history`` (the initial design, then the retained designs).
    coordinate : int
        Zero-based design coordinate.
    use_design_space_limits : bool
        True prefers the problem bounds; False uses only the recorded history.

    Returns
    -------
    tuple[float, float]
        Finite limits with ``lower < upper``.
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
    """Set the display limits of two design coordinates on the x and y axes, in place.

    The limits are those of :func:`_design_limits`, widened by :data:`DESIGN_MARGIN` of each span,
    so designs on a bound stay clear of the spines. With four finite bounds, a thin grey outline
    marks the true bounds. When the two spans differ by at most a factor of
    :data:`EQUAL_SCALE_SPAN_RATIO`, the axes get equal scaling and one shared tick step.

    Parameters
    ----------
    axis : Axes
        Axes to change.
    result : OptimizationResult
        Result that supplies the bounds and, for an infinite bound, the recorded designs.
    first, second : int
        Zero-based design coordinates along x and y.

    Notes
    -----
    Equal scaling shows true distances and angles: a circle stays a circle, and a step keeps its
    direction. Spans that differ more usually have different units, and equal scaling would squeeze
    one axis into a sliver.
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
        ticks = tick_locator(7).tick_values(0.0, max(x_span, y_span))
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
    """Return the plotted scalar of a result: the saved merit, or else the problem objective.

    The module docstring defines the plotted scalar of a landscape.

    Parameters
    ----------
    result : OptimizationResult
        Result whose background is drawn.

    Returns
    -------
    Callable[[np.ndarray], object]
        Function of a design matrix, one design per row, that returns one value per row.
    """
    if result.evaluation_options is not None:
        return result.merit_function
    return result.problem.objective


DEFAULT_MAX_LANDSCAPE_EVALUATIONS = 1_000_000
"""Default largest number of landscape grid points of one view, summed over its grids."""

LANDSCAPE_UNAVAILABLE_GID = "objective-unavailable"
"""Identifier of the hatched area over grid points whose objective value is unavailable."""


def _check_landscape_values(values: np.ndarray) -> None:
    """Check the value rules of a landscape (see the module docstring).

    Parameters
    ----------
    values : np.ndarray
        Real landscape values of any shape.

    Raises
    ------
    ValueError
        A value is NaN or ``-inf``, or no value is finite.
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
    """Prepared landscape on a grid of two design coordinates.

    The module docstring defines a landscape; :func:`objective_landscape` evaluates one. A view that
    takes ``landscape_grid=`` draws a prepared grid without an objective call, so several views of
    one result can share one evaluation. These views draw coordinate 0 across and coordinate 1 up,
    so they require ``(first, second) == (0, 1)``. A panel with the swapped orientation uses the
    transposed grid. The record stores read-only float64 copies of its arrays, so a later change of
    the caller arrays does not change it.

    Attributes
    ----------
    first : int
        Zero-based design coordinate along x (the grid columns), nonnegative.
    second : int
        Zero-based design coordinate along y (the grid rows), nonnegative, not ``first``.
    x : FloatArray
        Nodes of coordinate ``first``, shape (n_columns,): finite, nondecreasing, at least two.
        Clipping to a bound can repeat a node.
    y : FloatArray
        Nodes of coordinate ``second``, shape (n_rows,), with the rules of ``x``.
    values : FloatArray | None
        Real values, shape (n_rows, n_columns): ``values[row, column]`` is the value at
        ``(x[column], y[row])``. Each value is finite or ``+inf`` (unavailable), and at least one
        is finite. None gives a grid of coordinates only, for views that draw only constraint
        boundaries.

    Raises
    ------
    TypeError
        ``first`` or ``second`` is not an integer (a Boolean is not one).
    ValueError
        ``first`` and ``second`` are negative or equal, a node vector breaks its rules, or
        ``values`` has another shape than ``(y.size, x.size)``, holds complex numbers, or breaks
        the value rules.
    """

    first: int
    second: int
    x: FloatArray
    y: FloatArray
    values: FloatArray | None = None

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies; the class docstring states the rules."""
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
        Grid nodes per coordinate, as given. :func:`_landscape_resolution` checks it only when a
        grid is computed, so a view without a computed grid accepts any value.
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
        Grid nodes per coordinate; checked later, when a grid is computed.
    max_evaluations : int | None
        Cap on the summed grid points, nonnegative, or None for no cap.
    batch_size : int | None
        Rows per callback call, positive, or None for one call per grid.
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
        The cap or the batch size is neither an integer nor None (a Boolean is not an integer),
        or ``grid`` is not a :class:`LandscapeGrid`.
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
    """Return the checked resolution of a computed grid, at least two.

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
        Number of distinct grids that the call computes, nonnegative. A prepared grid replaces all
        of them and counts once.

    Returns
    -------
    int
        Needed grid points: ``grid_count * resolution**2`` for computed grids, ``x.size * y.size``
        for a prepared grid, and 0 without a grid.

    Raises
    ------
    TypeError, ValueError
        The resolution of a computed grid is invalid (:func:`_landscape_resolution`).
    ValueError
        The needed points exceed the cap. The message names the keywords that make the grid
        smaller: the resolution, fewer pairs when the call computes several grids, a smaller
        prepared grid, or a higher cap.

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
    """Split ``row_count`` grid rows into consecutive batches of at most ``batch_size`` rows.

    The batches are ``[0, b)``, ``[b, 2b)``, and so on, in row order; the last one can be shorter.
    None gives one batch. The concatenated batch values equal the values of one call.
    """
    if batch_size is None or batch_size >= row_count:
        return [slice(0, row_count)]
    return [
        slice(start, min(start + batch_size, row_count))
        for start in range(0, row_count, batch_size)
    ]


def _batch_values(raw: object, row_count: int) -> np.ndarray:
    """Convert the callback output of one batch of grid rows to float64 values.

    Parameters
    ----------
    raw : object
        Callback output: real numbers of any shape, one value per row.
    row_count : int
        Rows of the batch.

    Returns
    -------
    np.ndarray
        Values, shape (row_count,); NaN and infinity pass through.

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
    """Join the constraint values of consecutive grid batches of one problem, in row order.

    A single part is returned unchanged. Stacked rows keep the tolerances of the first part, because
    every batch has the tolerances of the same constraint sources.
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
        ``grid`` itself, or its transpose (``x`` and ``y`` swapped, ``values.T``) for the swapped
        orientation, without an evaluation.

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
    """Evaluate a landscape, and optionally the constraints, on a grid of two coordinates.

    A computed grid spans the display limits of :func:`_design_limits` with
    ``landscape.resolution`` nodes per coordinate, clipped to the bounds. A prepared
    ``landscape.grid`` replaces the nodes and the values, in either orientation, and calls no
    objective. Each callback runs on consecutive row batches of at most ``landscape.batch_size``
    rows; the values do not depend on the batch size. The caller checks the grid budget first
    (:func:`_check_landscape_budget`).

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
        Constraint values with one row per grid point, in NumPy row order of ``x_grid``, or None
        when ``include_constraints`` is False.

    Raises
    ------
    TypeError
        The resolution of a computed grid is not an integer.
    ValueError
        The resolution is below two, a callback returns another number of values than its batch
        rows, the values break the landscape value rules, or the objective is needed but the
        prepared grid has no values.

    Notes
    -----
    With a saved merit and ``include_constraints``, the merit batch already evaluates every
    constraint source, so the function returns the constraint values of that same batch. The
    constraint callbacks then run once per grid row instead of twice. Without a merit (no saved
    ``evaluation_options``, ``evaluate_objective`` False, or a prepared grid), the function
    evaluates the constraints once on the grid after the objective.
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

    The module docstring defines the landscape, its cost, and its masking. The views take the
    returned :class:`LandscapeGrid` as ``landscape_grid=`` and draw the same landscape without a new
    objective call.

    Parameters
    ----------
    result : OptimizationResult
        Result that supplies the problem, the initial design, and the plotted scalar.
    first, second : int
        Distinct zero-based design coordinates below the problem dimension, along x and y. The
        views that take a prepared grid require ``(0, 1)``.
    resolution : int
        Grid nodes per coordinate, at least two.
    use_design_space_limits : bool
        True spans the nodes over the finite bounds; an infinite bound takes the recorded history
        extreme on its side, padded by five percent of the history range. False spans the recorded
        history. A constant span widens by ``0.05 * max(1, |value|)`` on each side. The nodes are
        then clipped to the bounds, so a clipped node can repeat.
    max_evaluations : int | None
        Largest number of grid points, ``resolution**2``, nonnegative, checked before any
        objective call. None removes the cap.
    batch_size : int | None
        Largest number of design rows per objective call, positive. A limit bounds the memory of
        one call, for example for a simulation that takes few designs at a time. None evaluates
        the grid in one call. The values do not depend on the batch size.

    Returns
    -------
    LandscapeGrid
        ``x`` with the nodes of ``first``, ``y`` with the nodes of ``second``, and the raw values,
        ``+inf`` included.

    Raises
    ------
    TypeError
        ``first``, ``second``, ``resolution``, ``max_evaluations``, or ``batch_size`` has the
        wrong type (a Boolean is not an integer).
    ValueError
        The coordinates are equal or outside the dimension, ``resolution`` is below two,
        ``max_evaluations`` is negative or below ``resolution**2``, ``batch_size`` is below one,
        the objective returns another number of values than rows, a value is NaN or ``-inf``, or
        no value is finite.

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
    """Draw contour lines and give the returned set the caller ``gid``.

    Matplotlib 3.8 does not apply a ``gid`` contour keyword, so the function sets it on the
    returned :class:`~matplotlib.contour.QuadContourSet`. The other ``options`` are Matplotlib
    contour keywords.
    """
    identifier = cast(str | None, options.pop("gid", None))
    contour = axis.contour(x_grid, y_grid, values, **cast(dict[str, Any], options))
    contour.set_gid(identifier)
    return contour


DENSE_POINTS = 40
"""Point count above which a series drops its per-point markers and thins its line."""

LANDMARK_COUNT = 10
"""Number of landmark designs that a dense path marks (plus its ends) instead of every design."""

FIELD_COLORMAP = LinearSegmentedColormap.from_list("designopt_field", ["#FFFFFF", "#97A8BA"])
"""Single-hue map of an objective background: white is low, slate grey is high.

The high end has CIELAB lightness L* 68, so ten bands differ by about 2.3 CIEDE2000 units each,
about two just-noticeable differences. The field stays lighter than the item colors and the red
hatch of infeasible regions, so marks on top of it stay readable.
"""

FIELD_LINE_COLOR = "#6F7E8E"
"""Color of the objective contour lines on the background field: slate grey, L* 52, darker
than every band of :data:`FIELD_COLORMAP`."""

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
        True when the plot creates the figure; False when it draws into caller axes, which keep
        the font and sizes of the caller.
    column : {"full", "single"}
        Print width of an owned figure (see :func:`designoptpy.core.plotting.style.figure_style`).

    Returns
    -------
    AbstractContextManager[object]
        ``matplotlib.pyplot.rc_context(figure_style(column=column))`` for an owned figure, and a
        context that changes nothing otherwise.

    Raises
    ------
    ValueError
        ``column`` is neither ``"full"`` nor ``"single"``.

    Notes
    -----
    Matplotlib copies most settings into a figure, axes, or text when it creates them, so a plot
    creates its figure, axes, and texts inside this context.
    """
    if owns_figure:
        return plt.rc_context(cast(Any, figure_style(column=column)))
    return nullcontext()


def _finish_owned_figure(figure: Figure) -> None:
    """Set the tick font and format of an owned figure and keep every legend inside the figure.

    Every tick label gets the Computer Modern font (``cmr10``), so tick labels that Matplotlib
    creates later, outside the style context, keep it. The scalar axes get exact tick decimals
    (:func:`~designoptpy.core.plotting.figures.use_exact_decimal_ticks`). Then
    :func:`_fit_legends` runs.
    """
    for axis in figure.axes:
        axis.tick_params(labelfontfamily="cmr10")
    use_exact_decimal_ticks(figure)
    _fit_legends(figure)


def _fit_legends(figure: Figure) -> None:
    """Remove legend columns until every legend ends inside the figure.

    A figure without a layout engine stays unchanged.

    Notes
    -----
    A legend chooses its columns before the layout places the panels, and the constrained layout
    does not move a legend that runs past the figure. Such a legend can also collapse the layout,
    so the legends are first narrowed without a layout pass. One layout pass afterward shows where
    each legend ends.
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


END_OF_RUN_ENTRIES: tuple[str, ...] = ("final", "accepted step", "accepted trial", "selected")
"""Starts of legend entries that name a result of the whole run or search."""


_PERSISTENT_REFERENCES: WeakSet[Artist] = WeakSet()
"""Reference artists of an end result that every animation frame draws."""


def _mark_persistent(artist: Artist) -> None:
    """Mark a reference artist of an end result that every animation frame draws.

    :func:`_mark_end_of_run_entries` then ends its legend entry in "(end result)", not "(at end)",
    because the artist is visible from the first frame.
    """
    _PERSISTENT_REFERENCES.add(artist)


def _mark_end_of_run_entries(figure: Figure) -> None:
    """Mark the legend entries of an animation that describe the end of the run, in place.

    An entry that starts with one of :data:`END_OF_RUN_ENTRIES` or ``"no-motion"`` gets
    ``" (end result)"`` for an artist of :func:`_mark_persistent` and ``" (at end)"`` otherwise.
    Then :func:`_fit_legends` runs.

    Notes
    -----
    A legend lists every series once, also in early frames that do not show the final design or
    the accepted step yet. The mark tells the reader that the entry describes the end of the run,
    not the current frame.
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
            end_of_run = label.startswith((*END_OF_RUN_ENTRIES, "no-motion"))
            if end_of_run and not label.endswith(("(at end)", "(end result)")):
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
        Explicit levels unchanged. For a count, about that many levels at evenly spaced quantiles
        of the finite samples, rounded to three significant digits and strictly inside the sampled
        range. The count itself when the field is constant or the rounding leaves fewer than two
        levels; Matplotlib then chooses the levels.

    Notes
    -----
    Evenly spaced values put most levels where the field is steep and few where it is flat, for
    example none inside the curved valley of a Rosenbrock function. Quantile levels give each band
    about the same area of the plotted slice, so the shape of the field stays visible everywhere.
    The bands therefore do not have equal value steps; the colorbar and the level labels state the
    values.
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
        Two-dimensional axes that receive the background.
    x_grid, y_grid, values : np.ndarray
        Coordinate grids and field values of equal shape. The values follow the landscape value
        rules (:func:`_check_landscape_values`).
    levels : int | Sequence[float]
        Number of levels, placed at value quantiles by :func:`_contour_levels`, or explicit
        increasing level values.
    options : Mapping[str, object] | None
        Caller contour-line options, which replace the defaults. A ``cmap`` option replaces the
        single default line color, and a ``levels`` option replaces ``levels``. A
        ``corner_mask`` option must be absent or False.
    light : bool
        True draws the field at half opacity and the lines thinner and fainter, for panels whose
        many small markers must stand out (population and stage panels).

    Returns
    -------
    filled : QuadContourSet | None
        Filled bands behind the data, or None for a constant field.
    lines : QuadContourSet
        Contour lines at the resolved levels.

    Raises
    ------
    ValueError
        ``options`` sets ``corner_mask`` to a value other than False. The check does not depend on
        the values, so one option mapping is valid for every landscape.

    Notes
    -----
    The field uses :data:`FIELD_COLORMAP`, a light single-hue map, so the item colors and the green
    and red of feasibility stay readable on top. The fill adds the lowest and the highest sample to
    the levels, so every grid cell is filled. Each band takes the next shade, independent of its
    value step, so quantile levels give an even shading.

    Masking (see the module docstring) uses whole cells: the field and the lines leave out every
    grid cell with an unavailable corner (``corner_mask=False``), and the hatch
    (:data:`LANDSCAPE_UNAVAILABLE_GID`) covers exactly these cells. The band limits use the finite
    values only. The default corner masking would still draw the triangle of a cell opposite
    a single masked corner, under the hatch. A caller ``corner_mask`` other than False therefore
    raises instead of being ignored; no other point is masked, so the option has no other use here.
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
        "linewidths": 0.45 if light else 0.5,
        "zorder": 0.2,
        "alpha": 0.85 if light else 1.0,
        # Whole-cell masking, as in the field, so no line enters a hatched cell.
        "corner_mask": False,
        # One line style for every level: a one-color contour set otherwise dashes the negative
        # levels, and the dash would have no meaning here.
        "negative_linestyles": "solid",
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
    """Return the legend symbol of unavailable objective values when a panel shows them.

    Parameters
    ----------
    axes : Iterable[Axes]
        Panels of one view, with their objective backgrounds drawn.

    Returns
    -------
    list[Artist]
        One proxy patch with the grey cross hatch and the label ``"objective unavailable"`` when
        a panel has a hatch of :data:`LANDSCAPE_UNAVAILABLE_GID`, and an empty list otherwise. A
        view adds it once, to the legend that names its background.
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


class _LevelLocator(FixedLocator):
    """Tick the band limits of a level key that fit one text line apart.

    Ticks are counted from the lowest limit. The stride is the smallest whole number of bands
    that is at least one text line (1.3 times the tick-label size) high, so every limit is
    labeled when the labels fit. The highest limit is always a tick; a strided tick closer than
    one text line to it is left out. The key height is read when the figure is drawn, after the
    layout has placed the key.
    """

    def __init__(self, levels: Iterable[float], label_size: float) -> None:
        self.levels = [float(level) for level in levels]
        self.label_size = label_size
        super().__init__(self.levels)

    def __call__(self) -> list[float]:
        axes = self.axis.axes if isinstance(self.axis, Axis) else None
        last = len(self.levels) - 1
        if axes is None or last < 1:
            return self.levels
        line = 1.3 * self.label_size * axes.figure.dpi / 72.0
        band = axes.get_window_extent().height / last
        stride = max(1, math.ceil(line / band)) if band > 0.0 else last
        return [
            level
            for index, level in enumerate(self.levels)
            if index == last or (index % stride == 0 and (last - index) * band >= line)
        ]


def _field_colorbar(
    figure: Figure,
    axis: Axes,
    filled: QuadContourSet | None,
    lines: QuadContourSet,
    label: str,
    *,
    quantile_levels: bool = False,
) -> None:
    """Add a colorbar inset right of the axes box, with the contour lines marked.

    The inset follows the box of an equal-aspect panel. The bands have equal height. The ticks name
    every band limit when the labels are one text line apart, otherwise every second one or the
    smallest larger stride that keeps them apart (see :class:`_LevelLocator`), with one decimal
    count (see :class:`_LevelFormatter`).

    Parameters
    ----------
    figure : Figure
        Figure that owns ``axis``.
    axis : Axes
        Axes of the background.
    filled : QuadContourSet | None
        Filled bands, or None for a constant field.
    lines : QuadContourSet
        Contour lines drawn on the colorbar.
    label : str
        Name of the plotted scalar.
    quantile_levels : bool
        True adds "levels at quantiles" to the label, because the bands then have unequal value
        steps.
    """
    # The colorbar is an inset of the axes box itself, so it stays next to an equal-aspect
    # slice that is narrower than its layout cell; the layout reserves room for the inset.
    colorbar_axis = axis.inset_axes((1.04, 0.0, 0.045, 1.0))
    colorbar = figure.colorbar(
        filled if filled is not None else lines,
        cax=colorbar_axis,
        label=f"{label}, levels at quantiles" if quantile_levels else label,
    )
    label_size = text_size("tick")
    colorbar.ax.tick_params(labelsize=label_size)
    if filled is not None:
        colorbar.add_lines(lines)
        colorbar.set_ticks(_LevelLocator(filled.levels, label_size))
    colorbar.outline.set_edgecolor("#9A9A9A")
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.yaxis.set_major_formatter(_LevelFormatter())


def _background_note(name: str, detail: str = "") -> str:
    """Return the key of an objective background that states which shade is low.

    The field always uses :data:`FIELD_COLORMAP` (white is low), also with a caller line ``cmap``,
    so the key states which shade is low.

    Parameters
    ----------
    name : str
        Name of the plotted scalar (:func:`_scalar_name`).
    detail : str
        Text after the name, such as ``", slice through the initial design"``.

    Returns
    -------
    str
        The key.
    """
    return f"background: {name}{detail} (lighter = lower)"


def _scalar_name(result: OptimizationResult) -> str:
    """Return the name of the plotted scalar: ``"merit"`` or ``"objective"``.

    The name is ``"merit"`` when the problem has constraints and ``evaluation_options`` add a
    constraint term: a positive ``penalty_constant``, or a nonzero multiplier or merit weight.
    Without such a term the merit equals the objective, so the background is named the objective.
    """
    options = result.evaluation_options
    if options is None or not result.problem.has_constraints:
        return "objective"
    constraint_term = options.penalty_constant > 0.0 or any(
        np.any(np.asarray(getattr(options, name)) != 0.0)
        for name in (
            "inequality_lagrange",
            "equality_lagrange",
            "inequality_merit_weight",
            "equality_merit_weight",
        )
    )
    return "merit" if constraint_term else "objective"


class _OverlaidHandles(tuple[Artist, ...]):
    """Legend symbols that one entry draws on top of each other, such as a ring and its dot."""


type LegendHandle = Artist | _OverlaidHandles
"""A plotted artist that a legend entry lists, or artists that one entry overlays."""


def _legend_above(
    axis: Axes,
    handles: Sequence[LegendHandle] | None = None,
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
    handles : Sequence[LegendHandle] | None
        Legend symbols; None collects the labeled artists of the axes.
    labels : Sequence[str] | None
        Entry texts; None uses the labels of ``handles``.
    title : str | None
        Legend title, centered above the entries, or None.
    max_columns : int
        Largest number of columns.
    heading : bool
        True sets the title in the panel-title size, as the name of the panel; False makes it a
        note about the panel, in the note size and color of the shared style.
    width_factor : float
        Largest width of the entries, as a multiple of the axes width. A panel with a colorbar
        beside it can take a wider legend.

    Returns
    -------
    Legend | None
        The new legend, or None when there is nothing to list.

    Notes
    -----
    The function tries the largest column count first, skips counts that give unbalanced rows, and
    keeps the first legend whose entries, without the title, fit ``width_factor`` times the axes
    width and end inside the figure. The entries then do not run far past the axes, and the legend
    takes few rows. A legend above the axes never covers data, and the constrained layout
    reserves its height. :func:`_finish_owned_figure` removes columns of a legend that the finished
    layout pushes past the figure.
    """
    if handles is None:
        found_handles, found_labels = axis.get_legend_handles_labels()
        handles, labels = found_handles, found_labels
    elif labels is None:
        labels = [
            str((handle[0] if isinstance(handle, _OverlaidHandles) else handle).get_label())
            for handle in handles
        ]
    if not handles:
        return None
    assert labels is not None
    box = axis.get_window_extent()
    root = axis.get_figure(root=True)
    figure_width = box.x1 if root is None else root.get_window_extent().width
    center = 0.5 * (box.x0 + box.x1)
    start = _LEGEND_COLUMN_STARTS.get(axis)
    # A centered legend must end inside the figure on both sides; a column legend can start at
    # the left edge of its grid column instead (see _build_legend).
    room = (
        2.0 * min(center, figure_width - center) - 12.0
        if start is None
        else (1.0 - start) * figure_width - 6.0
    )
    limit = min(width_factor * box.width, room)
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


_LEGEND_SOURCES: WeakKeyDictionary[Legend, tuple[list[LegendHandle], int, bool]] = (
    WeakKeyDictionary()
)
"""Plotted artists, column count, and title style of each legend built by this module."""

_LEGEND_COLUMN_STARTS: WeakKeyDictionary[Axes, float] = WeakKeyDictionary()
"""Figure x position (0 left, 1 right) where the column legend above an axes starts."""


def _place_legend_in_column(axis: Axes, start: float) -> None:
    """Let legends above an axes start at the left edge of its grid column when they are wide.

    A later legend of :func:`_build_legend` is centered over the axes. When that would reach
    left of the grid column, it starts at the left edge of the column instead.

    Parameters
    ----------
    axis : Axes
        Axes whose legends of :func:`_build_legend` are placed.
    start : float
        Figure x position of the left edge of the grid column of the axes, in ``[0, 1)``.

    Notes
    -----
    A legend above a narrow panel can be wider than the panel. The constrained layout counts the
    overflow as a margin of the panel; a narrower panel has a larger overflow, so the panels shrink
    with every layout pass until they collapse. The layout ignores the width of an axes title, so a
    blank title with a padding of the legend height reserves the height above the panel without a
    width (:func:`_reserve_legend_height`). The legend itself stays outside the layout and uses the
    width of its grid column, also over the y-axis labels of its panel. Keep the legend narrower
    than its grid column, for example with line breaks in long entries.
    """
    _LEGEND_COLUMN_STARTS[axis] = start


def _reserve_legend_height(axis: Axes, legend: Legend) -> None:
    """Take a column legend out of the layout and reserve its height above its axes.

    The axes title becomes a blank one-point text whose padding is the legend height plus 4
    points, so the constrained layout keeps that height free above the axes. The axes must have
    no other title.
    """
    legend.set_in_layout(False)
    root = axis.get_figure(root=True)
    dpi = 72.0 if root is None else root.dpi
    height = legend.get_window_extent().height * 72.0 / dpi
    axis.set_title(" ", pad=height + 4.0, fontsize=1.0)


def _build_legend(
    axis: Axes,
    handles: Sequence[LegendHandle],
    labels: Sequence[str],
    columns: int,
    title: str | None,
    heading: bool,
    fonts: tuple[FontProperties, FontProperties | None] | None = None,
) -> Legend:
    """Build the legend above one axes with a given number of columns.

    Matplotlib lays out the columns of a legend once, when it is built, so a legend with another
    column count is a new legend. The legend replaces an earlier legend of the axes. It is
    centered over the axes. A column legend (:func:`_place_legend_in_column`) wider than that
    allows starts at the left edge of its grid column instead, so it does not reach into the
    column to its left.

    Parameters
    ----------
    axis : Axes
        Axes whose legend is built.
    handles : Sequence[LegendHandle]
        Plotted artists that the legend lists.
    labels : Sequence[str]
        Entry texts.
    columns : int
        Number of columns, positive.
    title : str | None
        Title, centered above the entries, or None.
    heading : bool
        True sets the title in the panel-title size; False makes it a note: the note size and
        the note color of the shared style.
    fonts : tuple[FontProperties, FontProperties | None] | None
        Entry and title fonts of a legend that this one replaces, or None for the fonts of the
        current style. A rebuilt legend can be built after its style context has ended.

    Returns
    -------
    Legend
        The new legend.
    """
    entry_font, title_font = fonts if fonts is not None else (None, None)
    legend = axis.legend(
        handles,
        labels,
        prop=entry_font,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncols=columns,
        frameon=False,
        borderaxespad=0.2,
        alignment="center",
        # Explicit, because animation frames rebuild legends outside the style context.
        **LEGEND_SPACING,
        # A tuple of symbols shows them side by side, for example the first and the last color
        # of an order; an overlay draws them on top of each other.
        handler_map={
            tuple: HandlerTuple(ndivide=None, pad=0.2),
            _OverlaidHandles: HandlerTuple(ndivide=1),
        },
    )
    if title is not None:
        legend.set_title(
            title,
            prop=title_font or FontProperties(size=text_size("panel_title" if heading else "note")),
        )
        # Lines of a note title get room for subscripts and superscripts, and each line is
        # centered, not only the block.
        legend.get_title().set_linespacing(1.3)
        legend.get_title().set_multialignment("center")
        if not heading:
            legend.get_title().set_color(NEUTRAL_COLOR)
    # A column legend (_place_legend_in_column) wider than its centered place allows starts at
    # the left edge of its grid column, a figure x position, just above the axes; one that would
    # pass the right figure edge ends 6 points inside it.
    start = _LEGEND_COLUMN_STARTS.get(axis)
    root = axis.get_figure(root=True)
    if start is not None and root is not None:
        box = axis.get_window_extent()
        half = 0.5 * legend.get_window_extent().width
        center = 0.5 * (box.x0 + box.x1)
        end = 1.0 - 6.0 * root.dpi / 72.0 / root.bbox.width
        transform = blended_transform_factory(root.transFigure, axis.transAxes)
        if center - half < start * root.bbox.width:
            legend.set_loc("lower left")
            legend.set_bbox_to_anchor((start, 1.01), transform=transform)
        elif center + half > end * root.bbox.width:
            legend.set_loc("lower right")
            legend.set_bbox_to_anchor((end, 1.01), transform=transform)
    _show_legend_symbols(legend)
    _LEGEND_SOURCES[legend] = (list(handles), columns, heading)
    if start is not None:
        _reserve_legend_height(axis, legend)
    return legend


LEGEND_PADDING_GID = "legend-padding"
"""Identifier of an empty legend row that only keeps legends of one row at equal heights."""


def _current_ring(axis: Axes) -> PathCollection:
    """Create the hidden ring that marks the current design of an animation frame.

    The ring is labeled "current design", and frames move it with :func:`_set_marker_offsets`.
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
    """Append one entry to the legend that :func:`_build_legend` built above an axes.

    The legend is rebuilt with the same columns, title, and fonts, plus the new entry. An axes
    without such a legend stays unchanged.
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
    """Mark an artist whose legend entry states a count, such as ``"target kept: 0"``.

    The legend sync then shows the entry in every frame, because a zero count is information, not
    an absent feature.
    """
    _COUNTED_ENTRIES.add(artist)


def _artist_has_data(artist: LegendHandle) -> bool:
    """Tell whether a plotted artist shows anything in the current frame.

    Parameters
    ----------
    artist : LegendHandle
        Artist that a legend entry lists; overlaid artists show what their first artist shows.

    Returns
    -------
    bool
        False for a padding row (:data:`LEGEND_PADDING_GID`), a hidden artist, a marker set
        without a finite position, or a line without a finite segment (a marker line without a
        finite point). True otherwise, also for a proxy symbol outside any axes and for an entry
        that states a count (:func:`_mark_counted`).
    """
    if isinstance(artist, _OverlaidHandles):
        return _artist_has_data(artist[0])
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
        # A 3-D line projects its data to 2-D only at draw time, so its 2-D data can still
        # hold an earlier frame; its 3-D data is the current frame.
        data, dimension = (
            (np.column_stack(artist.get_data_3d()), 3)
            if isinstance(artist, Line3D)
            else (artist.get_xydata(), 2)
        )
        points = np.ma.filled(np.ma.asarray(data, dtype=np.float64).reshape(-1, dimension), np.nan)
        finite = np.all(np.isfinite(points), axis=1)
        # A marker shows at one finite point; a line without markers needs a segment of two
        # consecutive finite points.
        if artist.get_marker() not in (None, "None", "none", "", " "):
            return bool(np.any(finite))
        return bool(np.any(finite[:-1] & finite[1:]))
    return True


ABSENT_ENTRY_ALPHA = 0.3
"""Opacity of the symbol of an absent animation legend entry (no data in the shown frame)."""

ABSENT_ENTRY_TEXT_ALPHA = 0.55
"""Opacity of the label of an absent animation legend entry.

Black text at this opacity on white is gray #737373, with a contrast ratio of about 4.7:1, so
the faded label still meets the 4.5:1 minimum of the Web Content Accessibility Guidelines.
"""


def _sync_legend_entries(figure: Figure, *, keep_slots: bool) -> int:
    """Rebuild the legends of a figure so that only shown artists have visible entries.

    An entry without data in the shown frame is, for example, an empty marker set or a final design
    that is not reached yet. Padding rows are always transparent. Each legend keeps its height, so
    the panels do not move. Proxy symbols, such as arrow keys, always count as shown.

    Parameters
    ----------
    figure : Figure
        Figure whose legends :func:`_build_legend` built.
    keep_slots : bool
        True (animations) keeps every entry in its built slot, so no entry moves between frames. An
        absent entry stays readable but faded (:data:`ABSENT_ENTRY_ALPHA` for the symbol,
        :data:`ABSENT_ENTRY_TEXT_ALPHA` for the label), so the reader sees that
        its feature appears in a later frame. False (static figures) lists the shown entries in
        their built order and moves the absent entries to the end as transparent rows.

    Returns
    -------
    int
        Number of faded entries; 0 for a static figure.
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
                padding = isinstance(artist, Artist) and artist.get_gid() == LEGEND_PADDING_GID
                fade = keep_slots and not padding
                faded += fade
                text.set_alpha(ABSENT_ENTRY_TEXT_ALPHA if fade else 0.0)
                if symbol is not None:
                    symbol.set_alpha(ABSENT_ENTRY_ALPHA if fade else 0.0)
    return faded


def _show_legend_symbols(legend: Legend) -> None:
    """Make every symbol of a new legend visible and give scatter symbols a readable size.

    A legend symbol copies the visibility of its artist, and an empty marker set waits hidden for
    its first frame, so the function makes each symbol visible. Scatter symbols take their plotted
    size, clipped to 24 to 70 square points, so the small markers of a large population still show
    and large markers stay compact. A line marker, its edge included, is at most one text size
    high, so the label spacing stays white between the markers of two rows.
    """
    text_size_points = legend.prop.get_size_in_points()
    for symbol in legend.legend_handles:
        if symbol is None:
            continue
        symbol.set_visible(True)
        if isinstance(symbol, PathCollection):
            sizes = symbol.get_sizes()
            plotted = float(sizes[0]) if len(sizes) else 30.0
            symbol.set_sizes([float(np.clip(plotted, 24.0, 70.0))])
        elif isinstance(symbol, Line2D):
            # The diamond "D" is a square of side markersize turned by 45 degrees.
            extent = symbol.get_markersize() * (np.sqrt(2.0) if symbol.get_marker() == "D" else 1.0)
            limit = text_size_points - symbol.get_markeredgewidth()
            if extent > limit > 0.0:
                symbol.set_markersize(symbol.get_markersize() * limit / extent)


def _figure_legend_above(
    figure: Figure | SubFigure,
    handles: Sequence[Artist],
    labels: Sequence[str],
    *,
    max_columns: int,
) -> Legend:
    """Place one legend for all panels above them, centered, in the most columns that fit.

    A figure of many equal panels shares one set of symbols. One legend across the top then takes
    one or two rows instead of a tall column above the first, narrow panel.

    Parameters
    ----------
    figure : Figure | SubFigure
        Figure with a constrained layout, or a subfigure of one; the layout reserves the legend
        height. A subfigure below the figure title keeps the legend under the title.
    handles : Sequence[Artist]
        Plotted artists that the legend lists, at least one.
    labels : Sequence[str]
        Entry texts, one per handle.
    max_columns : int
        Largest number of columns; balanced rows decide the count below it.

    Returns
    -------
    Legend
        Figure legend at ``"outside upper center"``, at most 96 % of the figure width wide (one
        column when nothing narrower fits).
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
        )
        _show_legend_symbols(legend)
        if legend.get_window_extent().width <= 0.96 * width:
            break
    assert legend is not None
    return legend


def _narrower_legend(legend: Legend) -> Legend | None:
    """Rebuild a legend of :func:`_build_legend` with one column fewer.

    The current entry texts and title stay. The result is None for a one-column legend or a legend
    of another origin.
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
        Retained iteration coordinates of a history, any shape and order; a repeated value counts
        once.
    maximum : int
        Largest number of ticks, at least two.

    Returns
    -------
    FloatArray
        The sorted unique coordinates ``u`` when there are at most ``maximum`` of them. Otherwise
        ``u[floor(k * (u.size - 1) / (maximum - 1) + 0.5)]`` for ``k = 0, ..., maximum - 1``:
        positions spread evenly over the sorted list, which always keep the first and the last
        coordinate.

    Notes
    -----
    The index rounds halves up. ``numpy.round`` rounds halves to even and would select another
    coordinate in the half-way case, for example the second of three ticks of ``0, ..., 5`` (index
    2.5). The integer form ``(2 k (n - 1) + m - 1) // (2 (m - 1))``, with ``n = u.size`` and
    ``m = maximum``, equals ``floor(k (n - 1) / (m - 1) + 0.5)`` exactly. Each tick is a retained
    coordinate, so a sparse history gets no label for an omitted iteration.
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
        None keeps at most six automatic whole-number ticks. An integer of at least two places the
        ticks at :func:`_history_ticks` of ``iterations``, labeled as integers.
    iterations : ArrayLike | None
        Retained iteration coordinates of the plotted history; required with ``maximum_ticks`` and
        None without it.

    Raises
    ------
    ValueError
        Only one of ``maximum_ticks`` and ``iterations`` is given.
    """
    if (maximum_ticks is None) != (iterations is None):
        raise ValueError("maximum_ticks and iterations must be supplied together.")
    axis.set_xlabel("iteration")
    if maximum_ticks is None or iterations is None:
        # At most six whole-number ticks, so long histories do not crowd the axis.
        axis.xaxis.set_major_locator(tick_locator(6, integer=True))
        return
    # Explicit ticks change the axis decoration only; every retained sample stays drawn.
    axis.xaxis.set_major_locator(FixedLocator(_history_ticks(iterations, maximum_ticks).tolist()))
    axis.xaxis.set_major_formatter(FuncFormatter(_whole_number_tick))


def _log_if_wide(axis: Axes, values: ArrayLike, *, which: Literal["x", "y"] = "y") -> bool:
    """Use a logarithmic axis when positive values span more than two decades.

    Parameters
    ----------
    axis : Axes
        Axes whose scale can change.
    values : ArrayLike
        Plotted values of that axis; nonfinite entries are ignored.
    which : {"x", "y"}
        Axis to change.

    Returns
    -------
    bool
        True when the axis became logarithmic. Fewer than two finite values, a value that is not
        positive, or a span of two decades or less keep the linear axis.
    """
    finite = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2 or np.any(finite <= 0.0) or float(finite.max() / finite.min()) <= 100.0:
        return False
    _set_log_scale(axis, which)
    return True


def _set_log_scale(axis: Axes, which: Literal["x", "y"] = "y") -> None:
    """Make one axis logarithmic, with decades at one round exponent step (``DecadeLocator``).

    Parameters
    ----------
    axis : Axes
        Axes whose scale changes.
    which : {"x", "y"}
        Axis to change.
    """
    target: Axis
    if which == "y":
        axis.set_yscale("log")
        target = axis.yaxis
    else:
        axis.set_xscale("log")
        target = axis.xaxis
    target.set_major_locator(DecadeLocator())
    target.set_minor_locator(DecadeLocator(minor=True))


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
    A path with more than :data:`DENSE_POINTS` designs becomes a thin line without markers, so
    overlapping markers do not hide the route. The start and end markers still locate its ends.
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
        label="final design",
    )
    return line, start, end


def _set_marker_offsets(collection: PathCollection, offsets: ArrayLike) -> PathCollection:
    """Set the marker positions of a collection, and hide it while it has none.

    ``offsets`` has shape (n_markers, 2), and zero rows are allowed. The function returns the same
    collection.

    Notes
    -----
    Matplotlib draws the marker shape of an empty collection once at the display origin. The axes
    clip that marker away, but a collection drawn without clipping, so that a design on a bound
    stays whole, would show it in the lower-left corner of the figure.
    """
    points = np.asarray(offsets, dtype=np.float64).reshape(-1, 2)
    collection.set_offsets(points)
    collection.set_visible(points.shape[0] > 0)
    return collection


def _order_norm(count: int) -> Normalize:
    """Return the linear map of ``[0, count - 1]`` onto :data:`ORDER_COLORMAP`; ``count >= 1``."""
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
        Hatched red region labeled ``"infeasible region"``, or None without an inequality column
        or without a violated grid point.

    Notes
    -----
    Red marks infeasible designs, and the hatching keeps the region visible in grayscale. The hatch
    is fine (``"////"``, about 12 lines per inch), so it reads as a texture and not as contour
    lines when color is lost. A faint red fill under the hatch keeps the region apart from a white
    contour band. The fill is a contour color: a contour set maps its colors again when it is
    drawn, so a face color set afterwards does not show. Equality constraints hold only on their
    boundary curves, so the shading omits them.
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
        colors=[to_rgba(BAD_COLOR, 0.08)],
        hatches=["////"],
        zorder=0.3,
    )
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
    """Evaluate an explicit constraint callback on the designs of a contour grid.

    The constraint sources of the problem come from :func:`_objective_grid` with
    ``include_constraints`` instead.

    Parameters
    ----------
    points : np.ndarray
        Grid designs, shape (n_points, n_variables).
    constraints : Callable[[np.ndarray], object]
        Callback that returns inequalities, or an ``(inequality, equality)`` pair.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Finite inequality and equality residuals, each with ``n_points`` rows; an absent kind has
        zero columns.

    Raises
    ------
    ValueError
        The callback returns a tuple of another length, or a residual group that does not align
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

    The module docstring defines residuals and boundaries and states their sampling limits. The
    existing content of the axes stays. By default, inequality boundaries are dark grey lines and
    equality boundaries are dashed purple lines. Red is kept for infeasible designs, and a boundary
    is not a design.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Caller axes that receive the boundaries. The function creates no figure.
    x_grid, y_grid : array_like, shape (n_rows, n_columns)
        Matching finite real coordinate grids, each with at least two rows and two columns, for
        example from ``numpy.meshgrid``.
    inequality_values, equality_values : array_like or None, optional
        Finite real residuals, shape ``(x_grid.size, n_constraints)``. Row k belongs to
        ``[x_grid.ravel()[k], y_grid.ravel()[k]]`` in NumPy row order. A vector holds one
        constraint, and a scalar applies at every grid point. None or an empty array means that
        the constraint kind is absent.
    inequality_options, equality_options : Mapping[str, object] or None, optional
        Matplotlib contour styles, such as colors, linewidths, linestyles, gid, and label. The
        defaults use width 1.6 and the identifiers ``OptimizationInequalityConstraintBoundary``
        and ``OptimizationEqualityConstraintBoundary``. Without a caller ``linestyles``, the
        boundaries of one kind take different line styles in order (inequalities: solid,
        dash-dot, dotted, dash-dot-dot; equalities: dashed, long dashes, dash pairs), so each
        boundary has its own legend key. The contour level is fixed at zero.

    Returns
    -------
    inequality_handles, equality_handles : tuple of matplotlib.contour.QuadContourSet
        Handles in constraint-column order; an absent kind gives an empty tuple. The default
        labels are ``inequality boundary <k>`` and ``equality boundary <k>``, numbered from one. A
        handle can hold empty paths when the grid does not cross its zero level. The
        ``legend_elements()`` method of a handle gives Matplotlib legend symbols.

    Raises
    ------
    ValueError
        The grids are mismatched, too small, complex, or nonfinite; the residuals do not align or
        are nonfinite; or the style options set ``levels``.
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
    """Return the canonical history renderer name for ``renderer``.

    The names are ``"line"``, ``"stairs"``, ``"stem"``, ``"semilogx"``, ``"semilogy"``, and
    ``"loglog"``, matched under the choice-name rule of :mod:`designoptpy.core.choices`. Another
    name raises ``ValueError``.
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
    """Draw each column of ``y_values`` as one history against ``x_values``.

    Parameters
    ----------
    axis : Axes
        Target axes.
    x_values : np.ndarray
        Iteration numbers or other x coordinates, shape (n_points,).
    y_values : np.ndarray
        One history, shape (n_points,), or several, shape (n_points, n_series).
    line_type : HistoryRenderer
        Canonical renderer name. ``"stairs"`` draws post steps.
    options : Mapping[str, object] | None
        Matplotlib artist options of every series.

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


def _history_omissions(
    x_values: ArrayLike, y_values: ArrayLike, line_type: HistoryRenderer
) -> tuple[np.ndarray, np.ndarray]:
    """Return the rows that :func:`_plot_history` omits from at least one of its series.

    Matplotlib leaves out a point with a nonfinite coordinate, and a logarithmic axis leaves out
    a coordinate at or below zero. A row omitted for both reasons counts as nonfinite.

    Parameters
    ----------
    x_values : array_like
        Iteration numbers, shape (n_points,).
    y_values : array_like
        One history, shape (n_points,), or several, shape (n_points, n_series).
    line_type : HistoryRenderer
        Canonical renderer name; it sets the logarithmic axes.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Boolean masks of shape (n_points,): rows with a nonfinite value, and the other rows with
        a value that a logarithmic axis cannot show.
    """
    x = np.asarray(x_values, dtype=np.float64).reshape(-1)
    y = np.asarray(y_values, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, np.newaxis]
    nonfinite = ~(np.isfinite(x) & np.isfinite(y).all(axis=1))
    with np.errstate(invalid="ignore"):
        nonpositive = (line_type in {"semilogx", "loglog"}) & (x <= 0.0)
        nonpositive = nonpositive | ((line_type in {"semilogy", "loglog"}) & (y <= 0.0).any(axis=1))
    return nonfinite, nonpositive & ~nonfinite


def _style_stem(container: StemContainer, options: Mapping[str, object]) -> None:
    """Style the markers and the stems of a Matplotlib stem container, in place.

    The ``marker`` options (``marker``, ``markersize``, and the other ``marker...`` names) and
    ``drawstyle`` apply only to the markers. The other options apply to the markers and the stems.
    The baseline stays unchanged.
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
    """Return the ``PopulationIteration`` records of the retained history, in history order."""
    return tuple(item for item in result.history if isinstance(item, PopulationIteration))


def _population_start(
    result: PopulationOptimizationResult, frames: Sequence[PopulationIteration], frame: int
) -> np.ndarray:
    """Return the population before one retained generation.

    The function prefers the starting population of the record. Otherwise it uses the initial
    population for iteration one, or the population of the preceding consecutive generation.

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
    before_saving: Callable[[], None] | None = None,
) -> PlotResult:
    """Apply plot options to a finished plot, then save it and close it when the options say so.

    The options style the figure, its data axes, and their line artists. ``legend_options``
    rebuilds each legend; the rebuilt legend keeps the shown entries, the title, the fonts, and the
    opacity of faded entries. A caller figure without a layout engine is tightened. The figure
    closes only when it was saved and ``close_after_saving`` is True.

    Parameters
    ----------
    result : PlotResult
        Figure and axes of a finished plot.
    options : PlotOptions | None
        Styling and export, or None to return ``result`` unchanged.
    default_filename : str
        File name used when ``save_path`` has no suffix and therefore names a folder.
    legend_handles : Mapping[Axes, Sequence[Artist]] | None, optional
        Legend symbols of selected axes, for symbols that the automatic discovery cannot find.
        Other axes use the artists of their legend.
    before_saving : Callable[[], None] | None, optional
        Step that runs after the styling and before the saving, also without options. A plot
        uses it for artists that depend on the styled page layout.

    Returns
    -------
    PlotResult
        ``result``, after styling and optional saving.

    Raises
    ------
    ValueError
        The save option ``"dpi"`` is neither ``"figure"`` nor finite and positive.
    """

    if options is None:
        if before_saving is not None:
            before_saving()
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
        if options.axis_font_size is not None:
            axis.tick_params(labelsize=options.axis_font_size)
            axis.xaxis.label.set_fontsize(options.axis_font_size)
            axis.yaxis.label.set_fontsize(options.axis_font_size)
        if options.title_font_size is not None:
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
    if before_saving is not None:
        before_saving()
    if options.save_path is not None:
        target = Path(options.save_path)
        if target.suffix == "":
            target = target / default_filename
        _save_point_figure(result.figure, target, options.save_options)
        if options.close_after_saving:
            plt.close(result.figure)
    return result


_LINE_STYLES: tuple[str, ...] = ("-", "--", ":", "-.")
"""Line styles of the groups of :data:`~designoptpy.core.plotting.style.ITEMS_PER_LINE_STYLE`
series: the seventh and later series take a dashed or other line in addition to their color."""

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
"""Marker shapes and sizes of about equal area for the series of one panel: the first eight
variables take the eight item colors with the eight shapes, and later variables repeat both
with another line style."""


def _number(value: float, *, trailing_zeros: bool = True) -> str:
    """Format a number with three significant digits, in math text when it needs a power.

    Parameters
    ----------
    value : float
        Real number.
    trailing_zeros : bool
        True keeps the zeros that make three significant digits (``"1.40"``); False drops them,
        as tick labels do (``"1.4"``, ``"0"``).

    Returns
    -------
    str
        For example ``"0.0412"``, ``"1.40"``, ``"$-1.50$"``, or ``"$2.37 \\times 10^{-5}$"``.
        Magnitudes below 0.001 or from 100000 on use a power of ten, and magnitudes from 1000 to
        100000 are rounded integers (``"2510"``), so the numbers of one figure share one form.
        Negative values and powers of ten use math text, which has the minus sign that the
        Computer Modern text font lacks. NaN gives ``"unavailable"``; an infinity gives the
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

    The result is ``_number(value, trailing_zeros=False)``; Matplotlib passes the unused tick
    index ``_position``.

    Notes
    -----
    A module-level function, unlike a ``lambda``, has an import name, so a figure that uses it as
    a tick formatter can be pickled into an editable figure file.
    """
    return _number(value, trailing_zeros=False)


class _LevelFormatter(Formatter):
    """Write the labels of a level key with one decimal count.

    Each label keeps three significant digits, as :func:`_tick_number` writes it, and all labels
    take the largest decimal count of them, so the key reads ``-1.94, -2.80, -10.90`` and not
    ``-1.94, -2.8, -10.9``. A whole level has no decimals (``2`` beside ``2.25``), as on the
    tick labels. The extra digits are those of the level value, so every label stays true. A key
    with a label in power form keeps :func:`_tick_number` for each label. If two different
    levels would get the same label, all labels take more digits until they differ, so levels
    on a large offset, such as ``1000001`` and ``1000002``, keep distinct labels. Levels that 16
    decimals do not tell apart take the power form with up to 17 significant digits.
    """

    _levels: tuple[float, ...] = ()
    """Finite level values of the key, set by :meth:`set_locs`."""

    def set_locs(self, locs: Sequence[float]) -> None:
        """Keep the finite level values; the decimal count of every label depends on all of them."""
        self._levels = tuple(float(v) for v in locs if np.isfinite(v))

    def __call__(self, x: float, pos: int | None = None) -> str:
        """Return the label of level ``x``; ``pos`` is not used by this formatter."""
        values = list(self._levels)
        rounded = [abs(float(f"{v:.2e}")) for v in values]
        distinct = len(set(values))
        if values and not any(m != 0.0 and (m < 1e-3 or m >= 1e5) for m in rounded):
            decimals = max(
                (max(0, 2 - int(np.floor(np.log10(m)))) for m in rounded if m != 0.0), default=0
            )
            while decimals < 16 and len({f"{v:.{decimals}f}" for v in values}) < distinct:
                decimals += 1
            if len({f"{v:.{decimals}f}" for v in values}) == distinct:
                text = f"{x:.{decimals}f}"
                if not text.partition(".")[2].strip("0"):
                    text = text.partition(".")[0]
                if float(text) == 0.0:
                    text = text.lstrip("-")
                return f"${text}$" if text.startswith("-") else text
        # Power form; 17 significant digits tell every two different finite floats apart.
        digits = 3
        while digits < 17 and len({f"{v:.{digits - 1}e}" for v in values}) < distinct:
            digits += 1
        if digits == 3:
            return _tick_number(x, pos)
        mantissa, exponent = f"{x:.{digits - 1}e}".split("e")
        mantissa = mantissa.rstrip("0").rstrip(".")
        return f"${mantissa} \\times 10^{{{int(exponent)}}}$"


def _whole_number_tick(value: float, _position: int | None) -> str:
    """Return a tick label rounded to a whole number, such as ``"12"``.

    A module-level function keeps the figure picklable (see :func:`_tick_number`).
    """
    return f"{value:.0f}"


def _scale_large_values(values: FloatArray) -> FloatArray:
    """Scale before Matplotlib subtracts the endpoints of a near-limit range."""
    return values / 1e308


def _restore_large_values(values: FloatArray) -> FloatArray:
    """Map display positions back to data units, up to the largest finite coordinate."""
    limit = np.finfo(np.float64).max / 1e308
    return np.asarray(np.clip(values, -limit, limit) * 1e308, dtype=np.float64)


def _scale_history_axis(axis: Axes, values: np.ndarray, *, stem: bool) -> None:
    """Compute margins and ticks in scaled units when a linear history nears the float limit.

    Both subtracting opposite endpoints and expanding a single large value can overflow.
    Only the display transform rescales the histories. Artists keep their data coordinates.
    """
    if axis.get_autoscaley_on():
        finite = values[np.isfinite(values)]
        if not finite.size:
            return
        low, high = float(np.min(finite)), float(np.max(finite))
        if stem:
            low, high = min(low, 0.0), max(high, 0.0)
    else:
        low, high = sorted(axis.get_ylim())
    # Leave a decade of headroom for the tick locator's intermediate calculations.
    if max(abs(low), abs(high)) < 1e307:
        return
    axis.set_yscale("function", functions=(_scale_large_values, _restore_large_values))
    locator = tick_locator(5, min_n_ticks=3)
    low, high = locator.nonsingular(low / 1e308, high / 1e308)
    if axis.get_autoscaley_on():
        pad = axis.get_ymargin() * (high - low)
        limits = _restore_large_values(np.array([low - pad, high + pad]))
        axis.set_ylim(*limits)
        low, high = _scale_large_values(limits)
    ticks = [tick for tick in locator.tick_values(low, high) if low <= tick <= high]
    if len(ticks) < 2:
        ticks = [low, high]
    labels = ExactDecimalFormatter(useOffset=False, useMathText=True)
    labels.set_powerlimits((308, 308))
    axis.yaxis.set_major_locator(FixedLocator([tick * 1e308 for tick in ticks]))
    axis.yaxis.set_major_formatter(labels)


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

    The histories are drawn in column order, so line ``k`` of the axes is column ``k`` for the line
    renderers.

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
        Zero-based variable index of each column, which selects its color, marker, and line style;
        None numbers the columns from zero. A panel of one variable passes the index of that
        variable, so it keeps the look of the combined panel.

    Notes
    -----
    Variables take the eight item colors in turn. Every group of
    :data:`~designoptpy.core.plotting.style.ITEMS_PER_LINE_STYLE` variables takes the next line
    style, so no two of the first 24 variables look alike. Each of the first eight variables also
    has its own marker shape, of equal area. Above :data:`DENSE_POINTS` iterations, the markers
    are dropped, the lines are thinner, and neighboring variables take different line styles,
    so the curves stay readable without color.
    """
    if line_type not in {"semilogy", "loglog"} and axis.get_yscale() == "linear":
        _scale_history_axis(axis, values, stem=line_type == "stem")
    dense = values.shape[0] > DENSE_POINTS
    identities = list(range(values.shape[1])) if variables is None else list(variables)
    marker_lines: list[Line2D | None] = []
    for column, index in enumerate(identities):
        color = item_color(index)
        marker, size = _MARKERS[index % len(_MARKERS)]
        defaults: dict[str, object] = {
            # A light color (cyan, yellow) is drawn darker as a line, so a thin dense history
            # stays visible when the figure is reduced or printed.
            "color": darker_color(color, 0.8) if is_light_color(color) else color,
            # Dense histories lose their markers, so each one also takes its own line style.
            "linestyle": _LINE_STYLES[
                (
                    (index + index // ITEMS_PER_LINE_STYLE)
                    if dense
                    else index // ITEMS_PER_LINE_STYLE
                )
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
        artists = _plot_history(
            axis,
            iterations,
            values[:, column],
            line_type=line_type,
            options=_artist_options(defaults, options),
        )
        # The first line of a history carries its markers (the marker line of a stem series).
        marker_lines.append(next((a for a in artists if isinstance(a, Line2D)), None))
    if not dense:
        _nest_coincident_markers(axis, iterations, values, marker_lines)


NESTED_MARKER_LABEL = "same value as the marker inside"
"""Legend text of the open marker drawn around a history marker of equal value."""


def _same_value_tolerance(axis: Axes, values: np.ndarray) -> float:
    """Return the tolerance of :func:`_same_values`: ``1e-9`` of the span of the value positions.

    Parameters
    ----------
    axis : Axes
        Axes whose value-axis scale (linear, log, or symlog) gives the positions.
    values : np.ndarray
        Every history value of the panel, any shape.

    Returns
    -------
    float
        ``1e-9`` times the span of the finite positions; 0.0 when they are all equal or absent.
    """
    positions = _value_positions(axis, values)
    finite = positions[np.isfinite(positions)]
    if not finite.size:
        return 0.0
    # Scale before the subtraction, so the span of -1e308 and 1e308 does not overflow.
    return float(1e-9 * np.max(finite) - 1e-9 * np.min(finite))


def _value_positions(axis: Axes, values: np.ndarray) -> np.ndarray:
    """Return the positions of values on the value axis of ``axis``; NaN where none exists."""
    data = np.asarray(values, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        positions = np.asarray(
            axis.yaxis.get_transform().transform(data.reshape(-1)), dtype=np.float64
        ).reshape(data.shape)
    if axis.get_yscale() == "log":
        # The log transform clips a value at zero or below to a finite position.
        positions[~(data > 0.0)] = np.nan
    positions[~np.isfinite(positions)] = np.nan
    return positions


def _same_values(axis: Axes, first: np.ndarray, second: np.ndarray, tolerance: float) -> np.ndarray:
    """Return where two histories of one panel hold the same value.

    Two values are the same when they are equal, both NaN, or their positions on the value axis
    differ by at most ``tolerance`` (see :func:`_same_value_tolerance`). A tolerance relative to
    the span, not to the magnitude, keeps values that differ by a visible part of the panel apart,
    also on top of a large offset or near zero on a logarithmic axis.

    Parameters
    ----------
    axis : Axes
        Axes of the histories.
    first, second : np.ndarray
        Histories of equal shape.
    tolerance : float
        Largest position difference of the same value, nonnegative.

    Returns
    -------
    np.ndarray
        Boolean array of the shape of the histories.
    """
    equal = (first == second) | (np.isnan(first) & np.isnan(second))
    with np.errstate(over="ignore"):
        # An overflow gives an infinite distance, which is not the same value.
        distance = np.abs(_value_positions(axis, first) - _value_positions(axis, second))
    return np.asarray(equal | (np.nan_to_num(distance, nan=np.inf) <= tolerance), dtype=bool)


def _nest_coincident_markers(
    axis: Axes,
    iterations: np.ndarray,
    values: np.ndarray,
    marker_lines: Sequence[Line2D | None],
) -> None:
    """Draw a larger open marker of an earlier history where a later one has the same value.

    The marker of the later history would hide the earlier one at a shared value, such as two
    variables with one start value. The open marker on top nests around it, so both stay
    visible. It grows with the distance of the two columns, so three equal values give two
    rings. Histories that coincide everywhere are left to the dashed-line rule of the views. The
    first open marker carries the legend label :data:`NESTED_MARKER_LABEL`, so it does not read
    as the open ring of a feasible design. Values are the same as :func:`_same_values` decides.
    A ring needs a drawn marker of both histories at that iteration: a hidden line, a marker
    "None", or a ``markevery`` selection without that row gives no ring.

    Parameters
    ----------
    axis : Axes
        Axes of the histories, with their value-axis scale set.
    iterations : np.ndarray
        Iteration numbers, shape (n_points,).
    values : np.ndarray
        Histories, shape (n_points, n_variables).
    marker_lines : Sequence[Line2D | None]
        Drawn line of each column that carries its markers, or None. The open marker takes the
        marker shape, marker size, resolved marker edge color, and opacity of the earlier line.
    """
    label = NESTED_MARKER_LABEL
    tolerance = _same_value_tolerance(axis, values)
    shown = [_drawn_marker_rows(line, values.shape[0]) for line in marker_lines]
    for later in range(1, values.shape[1]):
        for earlier in range(later):
            first, second = values[:, earlier], values[:, later]
            same = _same_values(axis, first, second, tolerance)
            if np.all(same):
                continue
            rows = same & np.isfinite(first) & shown[earlier] & shown[later]
            line = marker_lines[earlier]
            if line is None or not np.any(rows):
                continue
            size = float(line.get_markersize())
            # A small ring needs clearance around the corners of a square marker.
            diameter = size + max(4.5, 0.5 * size) + 0.5 * size * (later - earlier - 1)
            # A marker collection, not a line, so line k of the axes stays history k.
            axis.scatter(
                iterations[rows],
                first[rows],
                s=diameter**2,
                marker=line.get_marker(),
                facecolors="none",
                edgecolors=[to_rgba(cast(Any, line.get_markeredgecolor()))],
                alpha=line.get_alpha(),
                linewidths=0.9,
                label=label,
                zorder=2.5,
            )
            label = "_nolegend_"


def _drawn_marker_rows(line: Line2D | None, count: int) -> np.ndarray:
    """Return which of ``count`` history rows show a marker of ``line``.

    A hidden line, a line without markers, or an empty ``markevery`` selection shows none.
    The rows are those that Matplotlib draws: it indexes the line vertices with the
    selection, so an integer ``n`` is ``(0, n)``, a pair ``(start, step)`` is
    ``slice(start, None, step)``, and a slice, index list, or Boolean mask indexes as NumPy
    does. Negative indices count from the end, and a negative step walks back. A float
    ``markevery`` selects by distance on the screen; its rows are not known before drawing,
    so such a line counts as showing no marker, and no ring claims a marker inside. A
    selection that Matplotlib rejects also shows none.
    """
    rows = np.zeros(count, dtype=bool)
    if (
        line is None
        or not line.get_visible()
        or line.get_marker() in ("None", "none", "", " ", None)
    ):
        return rows
    # Typed as object: the checks below follow Matplotlib's numbers.Integral and numbers.Real.
    every: object = line.get_markevery()
    if every is None:
        rows[:] = True
        return rows
    # The same conversions as matplotlib.lines._mark_every_path, before it indexes the vertices.
    if isinstance(every, Integral):
        every = (0, every)
    elif isinstance(every, Real):
        return rows
    if isinstance(every, tuple):
        if len(every) != 2 or not all(isinstance(v, Integral) for v in every):
            return rows
        every = slice(int(every[0]), None, int(every[1]))
    try:
        rows[np.arange(count)[cast("slice | list[int] | list[bool]", every)]] = True
    except (IndexError, TypeError, ValueError):
        return np.zeros(count, dtype=bool)
    return rows


def _mark_infeasible_history(axis: Axes, result: OptimizationResult) -> PathCollection | None:
    """Mark the recorded designs on an objective history as feasible or infeasible.

    Each ``ConstrainedIteration`` record is judged with its own constraint values and source
    tolerances (``ConstraintValues.feasible``). Feasible records get green rings around their
    history markers, labeled "feasible design"; infeasible records get red crosses labeled
    "infeasible design". The ring differs from the history marker in shape, so the status does
    not rest on color alone. When the first record is not iteration 0 and the problem has
    constraints, the initial design is evaluated once with ``evaluate_constraints`` and gets a
    ring or a cross. The simplex pivots of a linear program hold no constraint values, so the
    initial design and every pivot are evaluated once, in one batch. These calls run the
    constraint callbacks again (see Plot evaluations in the module docstring).

    Parameters
    ----------
    axis : Axes
        Objective-history axes with iteration numbers across.
    result : OptimizationResult
        Result whose ``ConstrainedIteration`` records hold constraint values.

    Returns
    -------
    PathCollection | None
        The red crosses, or None when no design is infeasible.

    Notes
    -----
    An infeasible design can have an objective below the final value only because it violates a
    constraint. The cross keeps the reader from reading that dip as progress.
    """
    records = [item for item in result.history if isinstance(item, ConstrainedIteration)]
    if (
        result.history
        and all(isinstance(item, SimplexIteration) for item in result.history)
        and result.problem.has_constraints
    ):
        # Simplex pivots hold no constraint values: judge the designs with one batch call.
        verdicts = np.asarray(
            result.problem.evaluate_constraints(result.point_history).feasible()
        ).reshape(-1)
        iterations = [0.0, *(float(item.iteration) for item in result.history)]
        pairs = list(zip(iterations, map(float, result.objective_history), strict=True))
        good_rows = [pair for pair, ok in zip(pairs, verdicts, strict=True) if bool(ok)]
        bad_rows = [pair for pair, ok in zip(pairs, verdicts, strict=True) if not bool(ok)]
        return _draw_feasibility_marks(axis, good_rows, bad_rows)
    bad = [
        (float(item.iteration), float(item.objective_value))
        for item in records
        if not bool(np.asarray(item.constraints.feasible()).reshape(-1)[0])
    ]
    good = [
        (float(item.iteration), float(item.objective_value))
        for item in records
        if bool(np.asarray(item.constraints.feasible()).reshape(-1)[0])
    ]
    if records and records[0].iteration != 0 and result.problem.has_constraints:
        start = result.problem.evaluate_constraints(result.initial_point)
        initial = (0.0, float(np.asarray(result.objective_history)[0]))
        if bool(np.asarray(start.feasible()).reshape(-1)[0]):
            good.insert(0, initial)
        else:
            bad.insert(0, initial)
    return _draw_feasibility_marks(axis, good, bad)


def _draw_feasibility_marks(
    axis: Axes, good: list[tuple[float, float]], bad: list[tuple[float, float]]
) -> PathCollection | None:
    """Draw green rings at the feasible and red crosses at the infeasible history points.

    Parameters
    ----------
    axis : Axes
        Objective-history axes.
    good, bad : list of tuple[float, float]
        (iteration, objective value) of the feasible and the infeasible designs.

    Returns
    -------
    PathCollection | None
        The red crosses, or None when no design is infeasible.
    """
    if good:
        # A green ring around the history marker: its shape, not only its color, tells it from
        # the marker of an unclassified record.
        good_points = np.asarray(good)
        axis.scatter(
            good_points[:, 0],
            good_points[:, 1],
            marker="o",
            s=90.0,
            facecolors="none",
            edgecolors=GOOD_COLOR,
            linewidths=1.6,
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


MARKER_EDGE_GAP = 2.0
"""Smallest gap, in points, between a history marker and the top or bottom of its axes."""


def _keep_markers_inside(axis: Axes, *, design_space: bool = False) -> None:
    """Widen an axis range until every marker ends :data:`MARKER_EDGE_GAP` inside it.

    Matplotlib pads the y range by a share of the data range, so a large marker at the lowest
    or highest value, such as a feasibility ring, can touch the axis line. The markers of lines
    and of scatter collections in data coordinates count, with their radius and half their edge
    width. Call it when the layout is final, because the room is measured in pixels.

    Parameters
    ----------
    axis : Axes
        Two-dimensional axes; a range of another scale than linear or logarithmic stays
        unchanged.
    design_space : bool
        False widens an autoscaled y range only; an axes with explicit y limits stays unchanged.
        True widens both ranges of a design-space panel, whose explicit limits are the design
        bounds with a display margin, so a start ring on a bound stays clear of the axis lines.
    """
    figure = axis.get_figure(root=True)
    if figure is None:
        return
    coordinates = (0, 1) if design_space else (1,)
    if not design_space and not axis.get_autoscaley_on():
        return
    figure.draw_without_rendering()
    extent = axis.get_window_extent()
    # (x and y data values, radius in points) of each marker group.
    marks: list[tuple[np.ndarray, float]] = []
    for line in axis.get_lines():
        if line.get_visible() and line.get_marker() not in {"None", None, "", " "}:
            radius = 0.5 * float(line.get_markersize()) + 0.5 * float(line.get_markeredgewidth())
            xy = np.column_stack(
                [
                    np.asarray(line.get_xdata(), dtype=np.float64),
                    np.asarray(line.get_ydata(), dtype=np.float64),
                ]
            )
            marks.append((xy, radius))
    for collection in axis.collections:
        if not (
            isinstance(collection, PathCollection)
            and collection.get_visible()
            and collection.get_offset_transform() == axis.transData
        ):
            continue
        offsets = np.asarray(collection.get_offsets(), dtype=np.float64)
        if offsets.size:
            radius = 0.5 * float(np.sqrt(np.max(collection.get_sizes()))) + 0.5 * float(
                np.max(collection.get_linewidth(), initial=0.0)
            )
            marks.append((offsets.reshape(-1, 2), radius))
    for coordinate in coordinates:
        scale = axis.get_yscale() if coordinate else axis.get_xscale()
        pixels = extent.height if coordinate else extent.width
        if scale not in {"linear", "log"} or pixels <= 0.0:
            continue
        log = scale == "log"
        # (scaled value, room as a share of the axis length) of every marker the axis can show.
        points: list[tuple[float, float]] = []
        for xy, radius in marks:
            values = xy[:, coordinate]
            shown = values[np.isfinite(values) & ((values > 0.0) if log else True)]
            share = (radius + MARKER_EDGE_GAP) * figure.dpi / 72.0 / pixels
            # A marker wider than the panel cannot fit at any data scale.
            # Expanding the range for it would only multiply the tick count.
            if share < 0.5:
                points.extend(
                    (float(value), share) for value in (np.log10(shown) if log else shown)
                )
        if not points:
            continue
        limits = np.asarray(axis.get_ylim() if coordinate else axis.get_xlim())
        low, high = (float(value) for value in (np.log10(limits) if log else limits))
        new_low, new_high = low, high
        # The room grows with the span, so a few passes settle the limits.
        for _ in range(5):
            span = new_high - new_low
            new_low = min(new_low, *(value - share * span for value, share in points))
            new_high = max(new_high, *(value + share * span for value, share in points))
        if (new_low, new_high) != (low, high):
            widened = np.asarray([new_low, new_high])
            widened = 10.0**widened if log else widened
            if coordinate:
                axis.set_ylim(*widened)
            else:
                axis.set_xlim(*widened)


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

    The history is drawn first, so it is the first line of the axes. A positive history that spans
    more than two decades, drawn as a line or as steps, uses a logarithmic axis, so late progress
    stays visible. The vertical distance from a point to the dotted line is the remaining change to
    the final value.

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
                label=f"final value, {_number(float(values[-1]), trailing_zeros=False)}",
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
        Legend symbols: the shaded region, when present, then one symbol per boundary with its own
        line style. More than :data:`MAX_BOUNDARY_ENTRIES` boundaries of one kind, or a caller
        label, give one entry for that kind, with the count.
    """
    symbols: list[Artist] = []
    region = _infeasible_region(axis, x_grid, y_grid, inequality)
    if region is not None:
        symbols.append(
            Patch(
                facecolor=to_rgba(BAD_COLOR, 0.08),
                edgecolor=to_rgba(BAD_COLOR, 0.6),
                hatch="////",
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
