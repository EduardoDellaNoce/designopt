# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw result dashboards, objective contours, Pareto fronts, and scalarized objective views.

The views draw recorded designs and values. Optional backgrounds evaluate the objective
landscape again (see :mod:`designoptpy.point.plotting.base`). An infinite bound has no place
on an axis, so display limits and normalization use the observed data there.

Change histories. A difference panel draws the final recorded value minus each value. It
describes the change still to come relative to the final design, not the error relative to a
known optimum. A normalized panel maps each variable affinely onto ``[0, 1]``, with the
interval of its finite bounds or with its observed range. An affine map keeps the order of the
values and the ratios of their differences, so variables of different units share one axis.

Projections. A pairwise panel selects two coordinates of every recorded design: a coordinate
projection. Designs that differ only in the other coordinates fall on one point, and the
colors belong to the full designs.

Schematic gradient arrow. The dashboard can draw the ascent direction of the plotted scalar on
its contour panel. With the gradient ``g`` and the grid spans ``s``, the arrow displacement is
``scale * s * g / ||g||``. Equal spans keep the gradient direction in design units; unequal
spans can change it. The arrow is a direction cue, not a recorded solver step. A reference
arrow differentiates the plotted scalar by finite differences at the start design. A retained
arrow shows a gradient that the solver saved: the gradient of the evaluator scalar of a
``GradientIteration`` at its ``starting_point``, or, for Gauss-Newton and
Levenberg-Marquardt, ``J.T @ r``, the gradient of half the residual sum of squares. When the
result records ``evaluation_options``, the background shows that scalar or a positive
multiple of it, which has the same direction. Otherwise the background is the problem
objective, which need not be the scalar of the saved gradient. The records of sequential
linear programming (SLP), sequential quadratic programming (SQP), and the method of moving
asymptotes (MMA) hold the objective gradient without constraint terms, not the gradient of the
drawn merit, so the retained arrow does not use them.

Pareto fronts. A Pareto archive stores the nondominated objective vectors found so far
(:mod:`designoptpy.point.methods.multiobjective` defines dominance). A projection onto two
objectives can show a full-space nondominated point as dominated. Lines between archive points
guide the eye. They do not certify a continuous front or feasible intermediate designs.

Scalarized runs. A scalarized run optimizes one scalar built from several objective columns,
for example a weighted sum. A decrease of the scalar can hide an increase of one column, so
the raw columns show which objective the scalar traded. These views describe the recorded
path; they do not establish a Pareto front or a known optimum.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.axis import XAxis, YAxis
from matplotlib.backend_bases import RendererBase
from matplotlib.collections import PathCollection
from matplotlib.colorbar import Colorbar
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, to_hex
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.text import Annotation, Text
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from matplotlib.transforms import blended_transform_factory
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.figures import ItemCount, set_omission_note, tick_locator
from designoptpy.core.plotting.style import (
    COLUMN_LAYOUTS,
    GRID_WIDTH,
    ISO_RATIO,
    NEUTRAL_COLOR,
    PHASE_COLOR,
    FigureColumn,
    darker_color,
    figure_size,
    item_color,
    nearest_shape_size,
    text_size,
)
from designoptpy.point.differentiation import (
    DEFAULT_GRADIENT_STEP,
    FirstDerivativeStencil,
    _positive_coordinate_control,
    finite_difference_gradient,
)
from designoptpy.point.problem import Bounds, ConstraintValues
from designoptpy.point.results import (
    GradientIteration,
    IterationRecord,
    MultiobjectiveOptimizationResult,
    OptimizationResult,
)

from .base import (
    _MARKERS,
    DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    DENSE_POINTS,
    ORDER_COLORMAP,
    ORDER_EDGE_COLOR,
    HistoryRenderer,
    LandscapeGrid,
    PlotOptions,
    PlotResult,
    ProgressStyleOptions,
    _artist_options,
    _background_note,
    _batch_values,
    _check_landscape_budget,
    _check_landscape_values,
    _close_new_figures_on_error,
    _constraint_grids,
    _contour_levels,
    _design_limits,
    _draw_constraint_slice,
    _draw_design_path,
    _field_colorbar,
    _figure_context,
    _finalize_plot,
    _finish_owned_figure,
    _finite_limits,
    _history_omissions,
    _history_renderer,
    _iteration_axis,
    _keep_markers_inside,
    _landscape_batches,
    _landscape_settings,
    _LandscapeKeywords,
    _legend_above,
    _mark_infeasible_history,
    _number,
    _objective_grid,
    _place_legend_in_column,
    _plot_history,
    _plot_objective,
    _plot_objective_contour,
    _plot_objective_history,
    _plot_variable_histories,
    _same_value_tolerance,
    _same_values,
    _scalar_name,
    _set_design_axis_limits,
    _set_grid,
    _set_log_scale,
    _show_legend_symbols,
    _target_axes,
    _tick_number,
    _unavailable_symbols,
    _variable_names,
)
from .stages import (
    _line_samples,
    _marker_circles,
    _Obstacles,
    _place_labels,
)

_POPULATION_RING_COLOR = "#8C8C8C"
"""Gray of final population members; the Pareto view darkens it for its open squares."""

SURFACE_COLORMAP = LinearSegmentedColormap.from_list("designopt_surface", ["#E8EDF2", "#3F5368"])
"""Single-hue slate map of a three-dimensional objective surface: light is low, dark is high."""

QUICK_SUMMARY_LEVELS = 10
"""Contour levels of the quick-summary landscape: the dashboard default, so both show one key."""

SINGLE_COLUMN_LEVELS = 5
"""Default number of contour levels of a single-column dashboard: few enough that its color key
labels every level."""

LANDSCAPE_COLUMN_WIDTH = 1.3
"""Width of the landscape column of the quick summary, relative to a history column."""

SURFACE_VIEW = (35.0, 25.0)
"""Azimuth and elevation in degrees of the three-dimensional surface panel, as in DesignOptRs."""

SURFACE_ZOOM = 0.95
"""Zoom of the three-dimensional surface box in its panel; the labels stay inside the panel."""

SPATIAL_ROW_HEIGHT = 1.6
"""Height of a dashboard grid row with a spatial panel, relative to a row of histories."""

HISTORY_ROW_HEIGHT = 1.9
"""Height in inches of a history row in a dashboard."""

SURFACE_BOX_COLOR = "#BBBBBB"
"""Color of the wire box around the three-dimensional surface."""

ARROW_GID = "summary-gradient-arrow"
"""Identifier of the schematic gradient arrow on the contour panel of the result dashboard."""

SCALARIZED_TICKS = 6
"""About how many ticks each axis of the scalarized view takes, as in DesignOptRs."""

SCALARIZED_KEY_WIDTH = 0.06
"""Width of the colorbar column of the scalarized view, relative to a panel column."""

SCALARIZED_COLUMN_PAD = 0.04
"""Padding in inches around each panel of the scalarized view; the style default is wider."""

NORMALIZED_OBJECTIVES_NOTE = "each objective scaled to [0, 1]\nover its recorded range"
"""Note above the normalized panels of the scalarized view: the reference range of each column."""

SCALARIZED_STACK_GID = "scalarized-final-stack"
"""Identifier of the note that counts the earlier records under the final marker of a pair panel."""

SCALARIZED_MAGNITUDE_LIMIT = 1e307
"""Largest finite objective magnitude that the scalarized objective view draws.

Matplotlib axes fail near the float64 limit (about ``1.8e308``): in checks, a constant value
of ``9e307`` or a range of ``1.4e308`` raised an error while the figure was drawn. The
difference panels reach twice the largest magnitude, so this limit keeps a margin of four.
"""


@dataclass(frozen=True, slots=True, eq=False)
class ReferenceGradientOptions(ImmutableArrayRecord):
    """Finite-difference controls of the reference gradient arrow of the result dashboard.

    :func:`plot_point_optimization_results` with ``gradient_policy="reference"`` passes each
    field to :func:`designoptpy.point.differentiation.finite_difference_gradient`, with the
    plotted grid box as the bounds, so every probe design stays inside the drawn slice.

    Attributes
    ----------
    relative_step : float | FloatArray, default=cbrt(eps)
        Positive finite relative step, one scalar or one value per design variable. The default
        is :data:`~designoptpy.point.differentiation.DEFAULT_GRADIENT_STEP`, about ``6.06e-6``,
        where eps is the float64 machine epsilon. Coordinate ``i`` starts with the
        step ``relative_step[i] * max(abs(x_i), typical_x[i])``.
    typical_x : float | FloatArray, default=1.0
        Positive finite typical magnitude of the design coordinates, one scalar or one value per
        design variable. It sets the step scale where ``abs(x_i)`` is smaller.
    stencil : {"three-point", "two-point"}, default="three-point"
        First-derivative stencil. ``"two-point"`` uses the one-sided difference
        ``(f(x + h e_i) - f(x)) / h``, or ``(f(x) - f(x - h e_i)) / h`` for a coordinate without
        room above, with one probe per coordinate instead of two. Tradeoff: the truncation error
        grows from ``O(h**2)`` to ``O(h)``. Its matching step is
        :data:`~designoptpy.point.differentiation.TWO_POINT_GRADIENT_STEP`, ``sqrt(eps)``, with a
        relative error near ``1e-8`` instead of about ``4e-11`` for the three-point stencil at
        ``cbrt(eps)``; with the default step ``cbrt(eps)``, the two-point error is near ``6e-6``.
    batched : bool, default=False
        False calls the plotted scalar once per design: at the arrow origin and at each probe.
        True sends all these designs in one call, as rows of one matrix. The arrow is the same
        for a callback that treats its rows independently.

    Raises
    ------
    TypeError
        ``batched`` is not a boolean.
    ValueError
        ``relative_step`` or ``typical_x`` is Boolean, complex, empty, multi-axis, not finite, or
        not positive, or ``stencil`` is not a listed name.

    Notes
    -----
    The vector lengths of ``relative_step`` and ``typical_x`` are checked when the gradient is
    computed, because the record does not know the problem dimension.
    """

    relative_step: float | FloatArray = DEFAULT_GRADIENT_STEP
    typical_x: float | FloatArray = 1.0
    stencil: FirstDerivativeStencil = "three-point"
    batched: bool = False

    def __post_init__(self) -> None:
        """Validate the fields; store a scalar control as float, a vector as a read-only array."""
        for name in ("relative_step", "typical_x"):
            object.__setattr__(self, name, _positive_coordinate_control(getattr(self, name), name))
        object.__setattr__(
            self,
            "stencil",
            parse_choice(self.stencil, ("three-point", "two-point"), name="stencil"),
        )
        if not isinstance(self.batched, bool):
            raise TypeError("batched must be a boolean.")
        ImmutableArrayRecord.__post_init__(self)


_CONTOUR_LANDSCAPE_KEYWORDS = _LandscapeKeywords(
    "grid_relative_step_size",
    "raise grid_relative_step_size",
    "max_landscape_evaluations",
    "landscape_batch_size",
)
"""Landscape keyword names of the standalone contour, whose grid size follows its step."""


@_close_new_figures_on_error
def plot_results(
    result: OptimizationResult,
    *,
    variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
) -> PlotResult:
    """Plot the design-variable and objective histories of any scalar result.

    This is the quick summary view; :func:`plot_point_optimization_results` draws the full
    dashboard. The objective panel adds a dotted line at the final value and uses a logarithmic
    axis when its positive values span more than two decades. For a two-variable result, a third
    panel draws the objective landscape on a 100-by-100 grid with 10 contour levels at value
    quantiles (the dashboard defaults, so both show one level key), the constraint boundaries with
    the violated inequality region shaded, and the recorded path from its start (open circle) to
    its final design (open diamond). It draws no gradient arrow, so it makes no derivative call.
    The module docstring of :mod:`designoptpy.point.plotting.base` states the cost of these
    evaluations.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result.
    variable_names : tuple[str, ...] | None
        One label per design variable; None gives ``$x_{1}$``, ``$x_{2}$``, and so on.
    show_contour : bool
        True adds the landscape panel for a two-variable result. An infinite bound uses finite
        limits from the recorded path.

    Returns
    -------
    PlotResult
        The figure and its axes: design variables, objective, and the optional landscape.

    Raises
    ------
    ValueError
        ``variable_names`` has another length than the dimension, or a landscape value is NaN or
        ``-inf``, or no value is finite.
    """

    dimension = result.problem.bounds.dimension
    if variable_names is not None and len(variable_names) != dimension:
        raise ValueError("variable_names must match the problem dimension.")
    names = _variable_names(dimension, variable_names)
    panel_count = 3 if dimension == 2 and show_contour else 2
    history = result.point_history
    iterations = np.asarray([0, *(item.iteration for item in result.history)])
    with _figure_context(True):
        # Near-square panels of one height, so the three share one baseline. The landscape
        # column is wider: its colorbar takes part of it, and its square slice then reaches the
        # height of the history panels.
        figure, axes_array = plt.subplots(
            1,
            panel_count,
            # The panels share the full print width.
            figsize=nearest_shape_size(
                COLUMN_LAYOUTS["full"].width,
                4.3 * COLUMN_LAYOUTS["full"].width / (3.2 * panel_count),
            ),
            width_ratios=(1.0, 1.0, LANDSCAPE_COLUMN_WIDTH) if panel_count == 3 else None,
        )
        axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
        _plot_variable_histories(axes[0], iterations, history, names)
        axes[0].set_ylabel("design variable")
        _iteration_axis(axes[0])
        axes[0].xaxis.set_major_locator(_whole_iteration_ticks())
        _legend_above(axes[0])
        _plot_objective_history(axes[1], iterations, result.objective_history, label="objective")
        _restyle_infeasible_marks(_mark_infeasible_history(axes[1], result))
        axes[1].xaxis.set_major_locator(_whole_iteration_ticks())
        if panel_count == 3:
            # Out of the layout, so two legend columns do not narrow the panel.
            _place_legend_in_column(axes[1], 1.0 / (2.0 + LANDSCAPE_COLUMN_WIDTH))
        _legend_above(axes[1], max_columns=2, width_factor=2.0)
        if panel_count == 3:
            axis = axes[2]
            # The equal-aspect slice sits on the common baseline of the history panels.
            axis.set_anchor((0.5, 0.35))
            landscape = _landscape_settings(100, DEFAULT_MAX_LANDSCAPE_EVALUATIONS, None)
            _check_landscape_budget(landscape, 1)
            x_grid, y_grid, values, grid_constraints = _objective_grid(
                result,
                0,
                1,
                landscape=landscape,
                use_design_space_limits=True,
                include_constraints=result.problem.has_constraints,
            )
            filled, lines = _plot_objective_contour(
                axis, x_grid, y_grid, values, levels=QUICK_SUMMARY_LEVELS, options=None
            )
            # The bands lie at value quantiles, so the key names their limits.
            _field_colorbar(
                figure,
                axis,
                filled,
                lines,
                _scalar_name(result),
                quantile_levels=not isinstance(_contour_levels(values, QUICK_SUMMARY_LEVELS), int),
            )
            _two_line_level_label(axis)
            symbols: list[Artist] = []
            if grid_constraints is not None:
                symbols = _draw_constraint_slice(
                    axis,
                    x_grid,
                    y_grid,
                    grid_constraints.inequality,
                    grid_constraints.equality,
                    inequality_options=None,
                    equality_options=None,
                )
            path_artists = _draw_design_path(axis, history[:, :2], path_options=None)
            axis.set_xlabel(names[0])
            axis.set_ylabel(names[1])
            # The bounds as limits, with equal scaling for comparable spans.
            _set_design_axis_limits(axis, result, 0, 1)
            # The legend stays out of the layout and takes the width of its grid column, so its
            # columns do not narrow the slice.
            _place_legend_in_column(
                axis, 1.0 - LANDSCAPE_COLUMN_WIDTH / (2.0 + LANDSCAPE_COLUMN_WIDTH)
            )
            _legend_above(
                axis,
                [*path_artists, *symbols, *_unavailable_symbols((axis,))],
                title=_background_note(_scalar_name(result)),
                max_columns=3,
                heading=False,
                width_factor=1.6,
            )
    _finish_owned_figure(figure)
    for axis in axes[:2]:
        _keep_markers_inside(axis)
    if panel_count == 3:
        _keep_markers_inside(axes[2], design_space=True)
    _center_legends(axes)
    return PlotResult(figure=figure, axes=axes)


@_close_new_figures_on_error
def plot_point_optimization_results(
    result: OptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
    show_surface: bool | None = None,
    show_surface_scatter: bool = False,
    show_constraints: bool = True,
    constraint_function: Callable[[np.ndarray], object] | None = None,
    contour_levels: int | Sequence[float] | None = None,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    landscape_grid: LandscapeGrid | None = None,
    use_design_space_as_axis_limits: bool = True,
    line_type: HistoryRenderer = "line",
    subplot_structure: Literal["horizontal", "vertical", "grid"] | None = None,
    column: FigureColumn = "full",
    gradient_arrow_scale: float = 0.25,
    gradient_policy: Literal["retained", "reference", "none"] = "reference",
    gradient_options: ReferenceGradientOptions | None = None,
    make_individual_design_variable_plots: bool = True,
    make_normalized_design_variable_plots: bool = True,
    pairwise_projections: bool | None = None,
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    maximum_history_ticks: int | None = None,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Draw a dashboard of the scalar histories and optional spatial views of a result.

    The first two panels show the design-variable and objective histories. The objective panel
    adds a dotted line at the final value and uses a logarithmic axis when its positive values
    span more than two decades. The default includes normalized, per-variable and pairwise panels. A
    two-variable result can add a contour panel and a three-dimensional surface. The contour panel
    shows the objective landscape with a colorbar, the constraint boundaries, the recorded path,
    and the schematic gradient arrow. The module docstring explains the change histories, the
    projections, and the arrow.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result.
    design_variable_names : tuple[str, ...] | None
        One label per design variable; None gives ``$x_{1}$``, ``$x_{2}$``, and so on.
    show_contour : bool
        True draws the objective landscape on the contour panel.
    show_surface : bool | None
        True adds a three-dimensional objective surface for a two-variable problem. Unavailable
        values leave holes in it. None adds it to a full-width figure only: at one column, the
        surface box fits the row height and takes about a third of the width, and the contour
        panel shows the same landscape.
    show_surface_scatter : bool
        True draws the recorded designs at their recorded values on the surface panel.
    show_constraints : bool
        True draws the zero contour of each constraint on the contour panel and shades the region
        where an inequality is violated. Without ``constraint_function``, the module docstring
        of :mod:`designoptpy.point.plotting.base` states the cost.
    constraint_function : Callable[[np.ndarray], object] | None
        Callback that returns the inequalities, or an ``(inequality, equality)`` pair, of grid
        rows. None uses the problem constraints.
    contour_levels : int | Sequence[float] | None
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order. The colorbar says "levels at quantiles"
        only when the quantile rule set the levels. A constant field, or one whose rounded
        quantiles leave fewer than two levels, leaves the choice to Matplotlib. None gives 10
        levels at full width and :data:`SINGLE_COLUMN_LEVELS` at one column, where the shorter
        key labels every level only when there are fewer.
    contour_resolution : int
        Grid points per plotted coordinate, at least 2. A ``landscape_grid`` replaces it.
    contour_use_design_space_limits : bool
        True evaluates the landscape over the bounds; False over the history limits. An infinite
        bound uses the recorded path with five percent padding, and a constant path a small
        finite span. A computed grid stays inside the bounds, also where the display limits
        add padding. A ``landscape_grid`` replaces it.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, nonnegative, checked before any callback:
        ``contour_resolution**2``, or the points of ``landscape_grid``. None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per callback call (objective, merit, constraints, and
        ``constraint_function``), positive. The values do not depend on it. None evaluates the
        grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` from :func:`objective_landscape`. The
        contour and the surface need its ``values``; constraint boundaries are still evaluated on
        its points. None evaluates the grid.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits, with the extent of the recorded path for an infinite
        bound, and does not change the problem. False uses the observed data.
    line_type : HistoryRenderer
        Renderer of the history panels.
    subplot_structure : {"horizontal", "vertical", "grid"} | None
        Panels in one row, in one column, or in a two-column grid. The grid keeps every panel
        readable at one-page width; a row of four or more panels shrinks the equal-scale design
        slice. None gives ``"grid"`` at the full width and ``"vertical"`` at the single width.
    column : {"full", "single"}
        Print width (:data:`~designoptpy.core.plotting.style.COLUMN_LAYOUTS`). ``"single"``
        stacks the panels in one column of 3.4 inches, with the text sizes of that width. The
        figure grows with the panel count and can be taller than a 1:2 portrait.
    gradient_arrow_scale : float
        Finite nonnegative scale of the schematic gradient arrow, which starts at the design where
        the gradient was evaluated. The arrow is shortened when its head would leave the grid;
        when less than half of it fits and more of the negative gradient fits, it shows the
        negative gradient, and the legend says "descent". Zero computes no gradient: the
        reference arrow then has zero length, and the retained policy draws none.
    gradient_policy : {"reference", "retained", "none"}
        Source of the arrow on the contour panel of a two-variable result (exact spelling).
        ``"reference"`` differentiates the plotted scalar by finite differences at the start
        design, clipped to the grid, only when ``show_contour`` is True; otherwise the arrow has
        zero length. ``"retained"`` draws the first saved gradient of a ``GradientIteration``
        whose two entries are finite and not both zero and whose finite ``starting_point`` lies
        in the grid box, bounds included; its legend names the iteration of that record. It
        makes no callback, so it also draws on a constraint-only panel; without such a record
        it draws nothing. ``"none"`` draws no arrow and makes no derivative call.
    gradient_options : ReferenceGradientOptions | None
        Finite-difference controls of the reference arrow; None uses the defaults. Only the
        reference policy accepts them.
    make_individual_design_variable_plots : bool, default=True
        True adds a value panel and a final-minus-current panel for each design variable. The
        difference panels share one y scale.
    make_normalized_design_variable_plots : bool, default=True
        True adds panels of the normalized values and of their final-minus-current differences.
        A variable with an infinite bound uses its observed range, and the legend says so. A
        fixed bound or a constant unbounded history maps to zero.
    pairwise_projections : bool or None
        By default, show projections for two or more variables. False omits them.
        True adds one projection panel per coordinate pair, after the per-variable panels and
        before the contour panel. A panel draws the recorded path with its start and final
        markers, and every recorded design colored by its recorded value, with a colorbar named
        "recorded objective" or "recorded merit". It has no background. A design whose recorded
        value is not finite is not drawn there. The axes have the identifier
        ``"pairwise-<first>-<second>"`` and the markers ``"pairwise-projection"``. It needs at
        least two design variables.
    selected_pairs : Sequence[tuple[int, int]] | None
        Zero-based ``(x_index, y_index)`` pairs of the pairwise panels, drawn in the given order
        and orientation; a repeated pair draws a repeated panel. None draws every pair ``(i, j)``
        with ``i < j``. It requires pairwise projections.
    maximum_history_ticks : int | None
        None keeps at most six automatic whole-number ticks on every iteration axis. An integer
        ``m >= 2`` places the ticks at retained iteration numbers: all of them when there are at
        most ``m``, otherwise ``m`` evenly spread ones that keep the first and the last. The cap
        changes the tick labels only, not the drawn samples.
    style_options : ProgressStyleOptions | None
        Overrides of the path, recorded-design, gradient-arrow, constraint, surface, and contour
        artists. The pairwise panels use ``path`` for the path line and ``optimum_candidate`` for
        the markers.
    plot_options : PlotOptions | None
        Styling and export of the figure. A folder ``save_path`` receives
        ``optimization_results.png``.

    Returns
    -------
    PlotResult
        The figure and its data axes in panel order, without the colorbar axes.
        An omission note below the panels counts the records and grid values that a panel leaves out
        (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    TypeError
        ``gradient_options`` is not a ``ReferenceGradientOptions`` record,
        ``pairwise_projections`` is not a boolean, ``maximum_history_ticks`` is a Boolean or not
        an integer, ``contour_resolution`` is not an integer, or another landscape keyword has
        the wrong type.
    ValueError
        ``gradient_arrow_scale`` is negative or not finite; ``gradient_policy``, ``line_type``,
        ``subplot_structure``, or ``column`` is not a listed name; ``column="single"`` comes with
        a ``subplot_structure`` other than ``"vertical"``; ``gradient_options`` comes without the
        reference policy; ``selected_pairs`` comes without ``pairwise_projections``, is empty, or
        holds a pair that is not two distinct valid zero-based indices; ``pairwise_projections``
        has fewer than two design variables; ``maximum_history_ticks`` is below two;
        ``design_variable_names`` has another length; ``contour_resolution`` is below two;
        another option is outside its domain; the landscape needs more points than
        ``max_landscape_evaluations``; ``landscape_grid`` describes other coordinates than
        ``(0, 1)`` or lacks the values that the contour or the surface needs; or a callback
        returns an invalid grid value, including a landscape value that is NaN or ``-inf``, or a
        landscape without a finite value.

    Notes
    -----
    The reference arrow calls the plotted scalar at the start design and twice per free
    coordinate, or once per free coordinate with the two-point stencil, also with a
    ``landscape_grid``. ``ReferenceGradientOptions.batched`` sends these rows in one call.
    ``gradient_policy="retained"`` or ``"none"``, ``gradient_arrow_scale=0``, or
    ``show_contour=False`` avoids these calls.
    """

    dimension = result.problem.bounds.dimension
    if not np.isfinite(gradient_arrow_scale) or gradient_arrow_scale < 0.0:
        raise ValueError("gradient_arrow_scale must be finite and nonnegative.")
    gradient_policy = parse_choice(
        gradient_policy, ("retained", "reference", "none"), name="gradient_policy"
    )
    if gradient_options is not None and not isinstance(gradient_options, ReferenceGradientOptions):
        raise TypeError("gradient_options must be a ReferenceGradientOptions record.")
    if gradient_options is not None and gradient_policy != "reference":
        raise ValueError("gradient_options requires gradient_policy='reference'.")
    if pairwise_projections is None:
        pairwise_projections = dimension >= 2
    pairs = _projection_pairs(dimension, pairwise_projections, selected_pairs)
    _check_history_tick_cap(maximum_history_ticks)
    landscape = _landscape_settings(
        contour_resolution, max_landscape_evaluations, landscape_batch_size, landscape_grid
    )
    has_constraints = show_constraints and (
        constraint_function is not None or result.problem.has_constraints
    )
    history = result.point_history
    names = _variable_names(dimension, design_variable_names)
    renderer = _history_renderer(line_type)
    column = parse_choice(column, ("full", "single"), name="column")
    if show_surface is None:
        show_surface = column == "full"
    if contour_levels is None:
        contour_levels = 10 if column == "full" else SINGLE_COLUMN_LEVELS
    normalized_structure = parse_choice(
        subplot_structure or ("vertical" if column == "single" else "grid"),
        ("horizontal", "vertical", "grid"),
        name="subplot_structure",
    )
    if column == "single" and normalized_structure != "vertical":
        # A row of panels at 3.4 inches leaves each panel too narrow to read.
        raise ValueError("column='single' needs subplot_structure='vertical'.")
    styles = style_options or ProgressStyleOptions()

    # Choose the panels first; the figure layout depends on their number. The number of a panel
    # is its design variable (per-variable panels) or its index in ``pairs`` (pairwise panels).
    panels: list[tuple[str, int | None]] = [("design_history", None), ("objective_history", None)]
    if make_normalized_design_variable_plots:
        panels.extend((("normalized", None), ("normalized_error", None)))
    if make_individual_design_variable_plots:
        for variable_index in range(dimension):
            panels.extend((("individual", variable_index), ("individual_error", variable_index)))
    panels.extend(("pairwise", pair_index) for pair_index in range(len(pairs)))
    if dimension == 2 and (show_contour or has_constraints):
        panels.append(("contour", None))
    if dimension == 2 and show_surface:
        panels.append(("surface", None))
    panel_count = len(panels)
    if normalized_structure == "vertical":
        rows, columns = panel_count, 1
    elif normalized_structure == "grid":
        columns = min(2, panel_count)
        rows = int(np.ceil(panel_count / columns))
    else:
        rows, columns = 1, panel_count

    iterations = np.asarray([0, *(item.iteration for item in result.history)], dtype=np.float64)
    normalized = np.zeros_like(history)
    normalized_names = list(names)
    if make_normalized_design_variable_plots:
        for coordinate in range(dimension):
            lower = result.problem.bounds.lower[coordinate]
            upper = result.problem.bounds.upper[coordinate]
            if not (np.isfinite(lower) and np.isfinite(upper)):
                lower = float(np.min(history[:, coordinate]))
                upper = float(np.max(history[:, coordinate]))
                normalized_names[coordinate] += " (history range)"
            if upper > lower:
                normalized[:, coordinate] = (history[:, coordinate] - lower) / (upper - lower)
    contour_data: tuple[np.ndarray, np.ndarray, np.ndarray, ConstraintValues | None] | None = None
    if dimension == 2 and (show_contour or show_surface or has_constraints):
        # The grid size is checked before the first callback.
        _check_landscape_budget(landscape, 1)
        # Without an explicit constraint function, the boundaries use the constraint values that
        # the merit batch of the grid observes.
        contour_data = _objective_grid(
            result,
            0,
            1,
            landscape=landscape,
            use_design_space_limits=contour_use_design_space_limits,
            evaluate_objective=show_contour or show_surface,
            include_constraints=has_constraints and constraint_function is None,
        )
    scalar = _scalar_name(result)
    show_grid = True if plot_options is None else plot_options.show_grid
    tick_iterations = None if maximum_history_ticks is None else iterations
    # One color scale for every pairwise panel, so a color means the same recorded value.
    recorded_values = np.asarray(result.objective_history, dtype=np.float64)
    recorded = np.isfinite(recorded_values)
    recorded_scale = _recorded_value_scale(recorded_values)
    recorded_norm = Normalize(0.0, 1.0) if recorded_scale is None else recorded_scale.norm
    pairwise_handles: list[Artist] = []
    pairwise_rows: dict[int, list[Axes]] = {}
    normalized_axes: list[Axes] = []
    pairwise_axes: list[Axes] = []
    pairwise_mappable: PathCollection | None = None
    # In the grid structure, the normalized row lies just below the design-variable panel and
    # draws the same curves, so one legend in one row above that panel names both rows. A
    # variable normalized by its history range keeps the legend of the normalized row, which
    # names that range.
    shared_variable_legend = (
        make_normalized_design_variable_plots
        and normalized_structure == "grid"
        and normalized_names == list(names)
    )
    row_legend_axes: list[Axes] = []

    # A row of spatial panels (equal-aspect slices, projections, the surface) is taller than a
    # row of histories: its square panels need the height, and a history reads well wider.
    spatial = {"pairwise", "contour", "surface"}
    row_heights = [
        SPATIAL_ROW_HEIGHT
        if rows > 1
        and any(name in spatial for name, _ in panels[row * columns : (row + 1) * columns])
        else 1.0
        for row in range(rows)
    ]
    paired_maps = (
        columns == 2
        and len(pairs) == 1
        and panels[-2][0] == "contour"
        and panels[-1][0] == "surface"
    )
    if paired_maps:
        # Constraint boundaries add legend rows above the contour.
        row_heights[-2] = 3.2 if has_constraints else 2.25
    with _figure_context(True, column):
        # Give each history enough height for its labels. A dashboard can exceed
        # a printed page when it includes all variables and coordinate pairs.
        width = COLUMN_LAYOUTS[column].width
        natural = HISTORY_ROW_HEIGHT * sum(row_heights)
        size = nearest_shape_size(width, min(natural, ISO_RATIO * width))
        if natural > size[1]:
            size = (width, natural)
        figure = plt.figure(figsize=size)
        # Matplotlib excludes 3D axis labels from the layout calculation.
        engine = figure.get_layout_engine()
        if paired_maps and isinstance(engine, ConstrainedLayoutEngine):
            bottom = 0.22 / size[1]
            engine.set(rect=(0.0, bottom, 1.0, 1.0 - bottom))
        grid = figure.add_gridspec(rows, columns, height_ratios=row_heights)
        axes_list: list[Axes] = []
        error_axis: Axes | None = None
        # Keep the projection and contour side by side. Give their colorbars
        # a separate grid so they do not widen the gutter between histories.
        maps = grid[-2, :].subgridspec(1, 2) if paired_maps else None
        for cell, (panel, variable) in enumerate(panels):
            projection = "3d" if panel == "surface" else None
            row, col = divmod(cell, columns)
            slot = grid[row, col]
            if maps is not None:
                if row == rows - 2:
                    slot = maps[0, col]
                elif panel == "surface":
                    slot = grid[row, :]
            axis = figure.add_subplot(slot, projection=projection)
            axes_list.append(axis)
            if panel == "design_history":
                _plot_variable_histories(
                    axis, iterations, history, names, line_type=renderer, options=styles.path
                )
                axis.set_ylabel("design variable")
                # A flat history panel gets about two automatic ticks; at least three let the
                # reader read the start and final values.
                if axis.get_yscale() == "linear":
                    axis.yaxis.set_major_locator(tick_locator(5, min_n_ticks=3))
                _legend_above(axis, max_columns=dimension if shared_variable_legend else 4)
            elif panel == "objective_history":
                _plot_objective_history(
                    axis,
                    iterations,
                    result.objective_history,
                    label="objective",
                    line_type=renderer,
                    options=styles.path,
                )
                _restyle_infeasible_marks(_mark_infeasible_history(axis, result))
                _legend_above(axis)
            elif panel == "normalized":
                _plot_variable_histories(
                    axis,
                    iterations,
                    normalized,
                    normalized_names,
                    line_type=renderer,
                    options=styles.path,
                )
                # A margin below zero keeps the markers at zero whole.
                axis.set_ylim(-0.05, 1.05)
                axis.set_ylabel("normalized\ndesign variable")
                normalized_axes.append(axis)
            elif panel == "normalized_error":
                _plot_variable_histories(
                    axis,
                    iterations,
                    normalized[-1] - normalized,
                    normalized_names,
                    line_type=renderer,
                    options=styles.path,
                )
                axis.axhline(0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1.0)
                axis.set_ylabel("final minus current,\nnormalized")
                normalized_axes.append(axis)
            elif panel in {"individual", "individual_error"}:
                assert variable is not None
                values = history[:, variable]
                if panel == "individual_error":
                    values = history[-1, variable] - values
                    # Peer error panels share one scale, so their sizes compare directly.
                    if error_axis is None:
                        error_axis = axis
                    else:
                        axis.sharey(error_axis)
                    axis.axhline(0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1.0)
                    axis.set_ylabel(f"final minus current\n{names[variable]}")
                else:
                    axis.set_ylabel(names[variable])
                    if use_design_space_as_axis_limits:
                        axis.set_ylim(*_design_limits(result, variable))
                _plot_variable_histories(
                    axis,
                    iterations,
                    values.reshape(-1, 1),
                    (names[variable],),
                    line_type=renderer,
                    options=styles.path,
                    variables=(variable,),
                )
            elif panel == "pairwise":
                assert variable is not None
                first, second = pairs[variable]
                axis.set_gid(f"pairwise-{first}-{second}")
                line, start, end = _draw_design_path(
                    axis,
                    history[:, [first, second]],
                    path_options=_artist_options(
                        {"marker": "None", "color": item_color(0)}, styles.path
                    ),
                )
                # The end markers lie under the colored markers, so the recorded color of the
                # start and the final design stays visible inside them.
                start.set_zorder(3.0)
                end.set_zorder(3.0)
                # Designs whose recorded value is not finite have no color, so they get no marker.
                recorded_designs = axis.scatter(
                    history[recorded, first],
                    history[recorded, second],
                    **_artist_options(
                        {
                            "c": recorded_values[recorded],
                            "cmap": ORDER_COLORMAP,
                            "norm": recorded_norm,
                            "s": 10.0 if history.shape[0] > DENSE_POINTS else 26.0,
                            "edgecolors": ORDER_EDGE_COLOR,
                            "linewidths": 0.5,
                            "zorder": 3.2,
                            "label": "recorded design",
                            "gid": "pairwise-projection",
                        },
                        styles.optimum_candidate,
                    ),
                )
                pairwise_axes.append(axis)
                pairwise_rows.setdefault(row, []).append(axis)
                pairwise_mappable = recorded_designs
                axis.set_xlabel(names[first])
                axis.set_ylabel(names[second])
                if use_design_space_as_axis_limits:
                    _set_design_axis_limits(axis, result, first, second)
                # One legend explains the symbols of all pairwise panels.
                if not pairwise_handles:
                    pairwise_handles = (
                        [line, recorded_designs, start, end]
                        if np.any(recorded)
                        else [line, start, end]
                    )
            elif panel == "contour":
                assert contour_data is not None
                x_grid, y_grid, objective_grid, grid_constraints = contour_data
                symbols: list[Artist] = []
                if show_contour:
                    filled, lines = _plot_objective_contour(
                        axis,
                        x_grid,
                        y_grid,
                        objective_grid,
                        levels=contour_levels,
                        options=styles.contour,
                    )
                    # When the quantile rule keeps the count, the plotting library chooses the
                    # levels, so the key names no quantiles. The extra call repeats one quantile
                    # computation on the grid; it makes no objective evaluation.
                    _field_colorbar(
                        figure,
                        axis,
                        filled,
                        lines,
                        scalar,
                        quantile_levels=isinstance(contour_levels, (int, np.integer))
                        and "levels" not in (styles.contour or {})
                        and not isinstance(_contour_levels(objective_grid, contour_levels), int),
                    )
                    _two_line_level_label(axis)
                if has_constraints:
                    if grid_constraints is not None:
                        inequality_grid = grid_constraints.inequality
                        equality_grid = grid_constraints.equality
                    else:
                        assert constraint_function is not None
                        grid_points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
                        # The caller callback runs on the same row batches as the objective.
                        parts = [
                            _constraint_grids(grid_points[batch], constraint_function)
                            for batch in _landscape_batches(
                                grid_points.shape[0], landscape.batch_size
                            )
                        ]
                        inequality_grid = np.vstack([part[0] for part in parts])
                        equality_grid = np.vstack([part[1] for part in parts])
                    symbols = _draw_constraint_slice(
                        axis,
                        x_grid,
                        y_grid,
                        inequality_grid,
                        equality_grid,
                        inequality_options=styles.inequality_constraint,
                        equality_options=styles.equality_constraint,
                    )
                # The schematic gradient arrow starts inside the grid box of the slice.
                span = np.array([np.ptp(x_grid), np.ptp(y_grid)])
                grid_low = np.array([np.min(x_grid), np.min(y_grid)])
                origin: FloatArray | None = None
                gradient = np.zeros(2)
                arrow_name = "gradient at the start"
                if gradient_policy == "reference":
                    origin = np.clip(history[0, :2], grid_low, grid_low + span)
                    if show_contour and gradient_arrow_scale > 0.0:
                        gradient = _objective_gradient(
                            result, origin, Bounds(grid_low, grid_low + span), gradient_options
                        )[:2]
                elif gradient_policy == "retained" and gradient_arrow_scale > 0.0:
                    # A saved derivative needs no callback, so it is drawn without a contour too.
                    retained = _retained_gradient(result.history, grid_low, grid_low + span)
                    if retained is not None:
                        iteration, origin, gradient = retained
                        arrow_name = f"retained gradient, iteration {iteration}"
                arrow_symbols: list[Artist] = []
                if origin is not None:
                    delta, ascent = _arrow_placement(
                        origin, gradient, grid_low, span, gradient_arrow_scale
                    )
                    arrow_label = (
                        f"{arrow_name} (ascent, schematic)"
                        if ascent
                        else f"negative {arrow_name} (descent, schematic)"
                    )
                    arrow = axis.quiver(
                        origin[0],
                        origin[1],
                        delta[0],
                        delta[1],
                        angles="xy",
                        scale_units="xy",
                        scale=1.0,
                        label=arrow_label,
                        **_artist_options(
                            {
                                "color": NEUTRAL_COLOR,
                                "width": 0.012,
                                "headwidth": 3.6,
                                "zorder": 4.0,
                                "gid": ARROW_GID,
                            },
                            styles.gradient_arrow,
                        ),
                    )
                    # An arrow-shaped key, because a quiver key would be a filled rectangle. An
                    # arrow without a visible face color gets no key.
                    # A nonzero norm, tested without the underflow of tiny entries: no NaN
                    # and one nonzero entry.
                    nonzero = bool(np.any(gradient != 0.0)) and not bool(np.any(np.isnan(gradient)))
                    arrow_colors = (
                        np.asarray(arrow.get_facecolor()).reshape(-1, 4)
                        if nonzero
                        else np.empty((0, 4))
                    )
                    if arrow_colors.size and arrow_colors[0, 3] > 0.0:
                        # The key breaks before the parenthesis, so the legend of the panel
                        # fits two columns in the width of its grid column.
                        arrow_symbols.append(
                            Line2D(
                                [],
                                [],
                                linestyle="None",
                                marker=r"$\rightarrow$",
                                markersize=14.0,
                                color=to_hex(arrow_colors[0]),
                                label=arrow_label.replace(" (", "\n(", 1),
                            )
                        )
                path_artists = _draw_design_path(
                    axis, history[:, :2], path_options=_artist_options({}, styles.path)
                )
                axis.set_xlabel(names[0])
                axis.set_ylabel(names[1])
                if use_design_space_as_axis_limits:
                    _set_design_axis_limits(axis, result, 0, 1)
                # The legend stays out of the layout and takes the width of its grid column, so
                # several legend columns neither widen the column nor shrink the slice. Two
                # columns list the path symbols, then the constraint symbols.
                _place_legend_in_column(axis, col / columns)
                contour_legend = _legend_above(
                    axis,
                    [*path_artists, *arrow_symbols, *symbols, *_unavailable_symbols((axis,))],
                    title=_background_note(scalar) if show_contour else None,
                    max_columns=2,
                    heading=False,
                    width_factor=2.0,
                )
                if contour_legend is not None:
                    for entry in contour_legend.get_texts():
                        entry.set_linespacing(1.4)
            else:
                assert contour_data is not None and isinstance(axis, Axes3D)
                x_grid, y_grid, objective_grid, _ = contour_data
                # Unavailable values become NaN in a display copy, so the surface has holes.
                surface_values = np.where(np.isposinf(objective_grid), np.nan, objective_grid)
                axis.plot_surface(
                    x_grid,
                    y_grid,
                    surface_values,
                    **_artist_options(
                        {
                            # Antialiased facets with edges in the color of their face: a
                            # smooth outline without seams between the facets. An empty edge
                            # color array makes Matplotlib draw each edge in its face color.
                            "edgecolor": np.zeros((0, 4)),
                            "linewidth": 0.3,
                            "facecolors": _shaded_surface_colors(x_grid, y_grid, surface_values),
                            "rstride": 1,
                            "cstride": 1,
                            "shade": False,
                            "antialiased": True,
                        },
                        styles.surface,
                    ),
                )
                if show_surface_scatter:
                    axis.scatter(
                        history[:, 0],
                        history[:, 1],
                        result.objective_history,
                        **_artist_options(
                            {"color": item_color(0), "s": 14.0, "depthshade": False},
                            styles.surface_scatter,
                        ),
                    )
                # Extra padding keeps each axis label clear of its tick labels. The layout does
                # not reserve room for the labels of a 3D box, so the smaller single-column
                # box keeps its labels nearer, inside the figure.
                pad = 6.0 if column == "full" else 1.0
                axis.set_xlabel(names[0], labelpad=pad)
                axis.set_ylabel(names[1], labelpad=pad)
                axis.set_zlabel(scalar, labelpad=8.0)
                # The view of DesignOptRs: orthographic, so the axes keep their scale in depth,
                # and a cube box: each axis range takes one length.
                axis.set_proj_type("ortho")
                axis.view_init(elev=SURFACE_VIEW[1], azim=SURFACE_VIEW[0])
                axis.set_box_aspect((1.0, 1.0, 1.0), zoom=SURFACE_ZOOM if column == "full" else 0.8)
                # A wire box without panes or pane grids, as in DesignOptRs. The x and y names
                # are horizontal. The z name is vertical: a horizontal name beside the z axis
                # does not fit between its tick labels and the panel at its left.
                for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
                    coordinate_axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
                    coordinate_axis.pane.set_edgecolor("none")
                    coordinate_axis.set_rotate_label(False)
                    coordinate_axis.label.set_rotation(
                        90.0 if coordinate_axis is axis.zaxis else 0.0
                    )
                axis.grid(False)
                if use_design_space_as_axis_limits:
                    axis.set_xlim(*_design_limits(result, 0))
                    axis.set_ylim(*_design_limits(result, 1))
                _surface_box(axis)
                # At least three ticks at the allowed steps give each axis a readable scale. The
                # x axis leaves out a tick at its upper end, the front corner, where the end tick
                # of the y axis stands. The box has room for three intervals per axis.
                bins = 3
                axis.yaxis.set_major_locator(tick_locator(bins, min_n_ticks=3))
                low, high = axis.get_xlim()
                x_ticks = tick_locator(bins, min_n_ticks=3).tick_values(low, high)
                axis.xaxis.set_major_locator(
                    FixedLocator(
                        [
                            float(tick)
                            for tick in x_ticks
                            if low <= tick <= high - 0.15 * (high - low)
                        ]
                    )
                )
                axis.zaxis.set_major_locator(tick_locator(bins, min_n_ticks=3))
                # Outward tick stubs of the 2D tick length, and labels next to them: Matplotlib
                # adds a fixed 8-point offset to the pad of a 3D tick label, and its default
                # stubs are about 1 point long, so a label otherwise stands far from its tick.
                for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
                    coordinate_axis._axinfo["tick"].update(inward_factor=0.0, outward_factor=0.3)
                    # Axis lines end at the box corners.
                    coordinate_axis.line.set_solid_capstyle("butt")
                axis.tick_params(pad=-3.0)
                # The vertical axis, its stubs, and its labels lie above the wire box. The overlay
                # also draws the stubs of the floor axes, so every Matplotlib stub is hidden.
                tick_color = str(plt.rcParams["ytick.color"])
                axis.tick_params(color=(0.0, 0.0, 0.0, 0.0))
                axis.tick_params(axis="z", labelcolor=(0.0, 0.0, 0.0, 0.0))
                axis.add_artist(
                    _VerticalAxisOverlay(
                        axis,
                        gap=3.0,
                        length=float(plt.rcParams["xtick.major.size"]),
                        color=tick_color,
                    )
                )
                _secondary_heading(
                    axis.set_title(
                        "orthographic view,\n"
                        f"azimuth ${SURFACE_VIEW[0]:g}^\\circ$, "
                        f"elevation ${SURFACE_VIEW[1]:g}^\\circ$;\n"
                        "each axis normalized separately",
                        linespacing=1.4,
                        pad=0.0 if paired_maps else 6.0,
                        loc="center",
                    )
                )

            if panel not in {"pairwise", "contour", "surface"}:
                # The objective panel sets automatic ticks itself; this call sets the last ones.
                _iteration_axis(axis, maximum_history_ticks, tick_iterations)
                if maximum_history_ticks is None:
                    axis.xaxis.set_major_locator(_whole_iteration_ticks())
            if panel != "surface":
                axis.yaxis.label.set_linespacing(1.4)
                _set_grid(axis, show_grid)
            if paired_maps and panel in {"pairwise", "contour"}:
                axis.set_anchor((0.5, 0.35))
        # The normalized panels share their variables, so one legend names the curves of both:
        # the design-variable legend above them, one legend centered over their grid row, or
        # one above each panel in another structure.
        if len(normalized_axes) == 2 and normalized_structure == "grid":
            if not shared_variable_legend:
                _row_legend(figure, normalized_axes, max_columns=dimension)
                row_legend_axes.append(normalized_axes[0])
        else:
            for axis in normalized_axes:
                _legend_above(axis, max_columns=4)
        # One legend explains the symbols of all pairwise panels: centered over the first row
        # when that row holds only pairwise panels, otherwise above the first pairwise panel.
        if pairwise_handles:
            first_row = pairwise_rows[min(pairwise_rows)]
            if len(first_row) == columns > 1:
                legend = _row_legend(figure, first_row, pairwise_handles, max_columns=4)
                row_legend_axes.append(first_row[0])
            else:
                if maps is not None:
                    _place_legend_in_column(first_row[0], 0.0)
                legend = _legend_above(
                    first_row[0],
                    pairwise_handles,
                    max_columns=2 if maps is not None else 4,
                    width_factor=2.0 if maps is not None else 1.0,
                )
            if legend is not None:
                _mid_ramp_swatch(legend, "recorded design")
        # One colorbar explains the colors of all pairwise panels.
        if pairwise_mappable is not None and recorded_scale is not None and np.any(recorded):
            _shared_value_colorbar(
                figure,
                pairwise_axes,
                pairwise_mappable,
                f"recorded {scalar}",
                recorded_scale,
                rows_spanned=len(pairwise_rows),
                cax=pairwise_axes[0].inset_axes((1.04, 0.0, 0.045, 1.0))
                if maps is not None
                else None,
            )

        axes = tuple(axes_list)
        # One omission note for the figure: a record counts once, as omitted when at least one
        # panel leaves it out. The surface counts its grid values separately.
        missing = np.zeros(iterations.size, dtype=bool)
        unplaced = np.zeros(iterations.size, dtype=bool)
        grid_values: list[ItemCount] = []
        for panel, variable in panels:
            drawn: np.ndarray | None = None
            if panel == "design_history":
                drawn = history
            elif panel == "objective_history":
                drawn = np.asarray(result.objective_history, dtype=np.float64)
            elif panel == "normalized":
                drawn = normalized
            elif panel == "normalized_error":
                drawn = normalized[-1] - normalized
            elif panel in {"individual", "individual_error"}:
                assert variable is not None
                drawn = history[:, variable]
                if panel == "individual_error":
                    drawn = history[-1, variable] - drawn
            elif panel == "pairwise" or (panel == "surface" and show_surface_scatter):
                # A design without a finite recorded value gets no marker.
                missing |= ~recorded
            if panel == "surface" and contour_data is not None:
                grid_values.append(ItemCount.of("grid values", ~np.isfinite(contour_data[2])))
            if drawn is not None:
                nonfinite, nonpositive = _history_omissions(iterations, drawn, renderer)
                missing |= nonfinite
                unplaced |= nonpositive
        set_omission_note(
            figure,
            [
                ItemCount.of("records", missing, unplaced, shared=len(panels) > 1),
                *grid_values,
            ],
        )
    _finish_owned_figure(figure)
    # Every history panel keeps its markers, nested rings, and feasibility rings off the axes;
    # the contour panel keeps its start ring and final diamond off both axis lines.
    for axis, (panel, _) in zip(axes_list, panels, strict=True):
        if panel == "contour":
            _keep_markers_inside(axis, design_space=True)
        elif panel not in {"pairwise", "surface"}:
            _keep_markers_inside(axis)
    _center_legends([axis for axis in axes_list if axis not in row_legend_axes])
    return _finalize_plot(
        PlotResult(figure=figure, axes=axes), plot_options, "optimization_results.png"
    )


def _row_legend(
    figure: Figure,
    row_axes: Sequence[Axes],
    handles: Sequence[Artist] | None = None,
    *,
    max_columns: int,
) -> Legend | None:
    """Place one legend centered over a grid row of panels that share its symbols.

    The legend stays out of the layout, so it neither widens a column nor shrinks a panel; a
    blank title on each panel of the row reserves its height (see
    :func:`designoptpy.point.plotting.base._place_legend_in_column`).

    Parameters
    ----------
    figure : Figure
        Figure that owns the panels; the legend is centered on its width.
    row_axes : Sequence[Axes]
        Panels of one grid row, the first one holding the legend.
    handles : Sequence[Artist] | None
        Legend symbols; None collects the labeled artists of the first panel.
    max_columns : int
        Largest number of legend columns, positive; fewer columns are used when the legend would
        be wider than 96 % of the figure.

    Returns
    -------
    Legend | None
        The legend, or None when there is nothing to list.
    """
    first = row_axes[0]
    if handles is None:
        handles, labels = first.get_legend_handles_labels()
    else:
        labels = [str(handle.get_label()) for handle in handles]
    if not handles:
        return None
    legend: Legend | None = None
    for columns in range(min(max_columns, len(handles)), 0, -1):
        legend = first.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            bbox_transform=blended_transform_factory(figure.transFigure, first.transAxes),
            ncols=columns,
            frameon=False,
            borderaxespad=0.2,
        )
        if legend.get_window_extent().width <= 0.96 * figure.bbox.width:
            break
    assert legend is not None
    _show_legend_symbols(legend)
    legend.set_in_layout(False)
    height = legend.get_window_extent().height * 72.0 / figure.dpi
    for axis in row_axes:
        axis.set_title(" ", pad=height + 4.0, fontsize=1.0)
    return legend


def _center_legends(axes: Sequence[Axes]) -> None:
    """Center the legend above each axes over its panel, inside the figure.

    Call it on a finished figure, after
    :func:`designoptpy.point.plotting.base._finish_owned_figure`, which can rebuild a legend at
    the left edge of its panel. In a figure with a layout engine, each legend leaves the layout
    and a blank title reserves its height (see
    :func:`designoptpy.point.plotting.base._place_legend_in_column`), so a legend wider than its
    panel does not narrow the panel. A legend wider than the room around its panel moves inward
    until it ends inside the figure. The title lines and the entries are centered too.

    Parameters
    ----------
    axes : Sequence[Axes]
        Panels of one figure whose legends are centered; an axes without a legend stays
        unchanged. A panel with a title of its own keeps its legend in the layout.
    """
    legends = [(axis, legend) for axis in axes if (legend := axis.get_legend()) is not None]
    figure = axes[0].get_figure(root=True) if axes else None
    if not legends or figure is None:
        return
    for axis, legend in legends:
        legend.set_alignment("center")
        legend.get_title().set_multialignment("center")
        if (
            figure.get_layout_engine() is not None
            and legend.get_in_layout()
            and not axis.get_title().strip()
        ):
            height = legend.get_window_extent().height * 72.0 / figure.dpi
            legend.set_in_layout(False)
            axis.set_title(" ", pad=height + 4.0, fontsize=1.0)
    # The layout settles first, so each panel has its final place.
    figure.draw_without_rendering()
    room = figure.bbox.width
    for axis, legend in legends:
        box = axis.get_window_extent()
        width = legend.get_window_extent().width
        center = min(max(0.5 * (box.x0 + box.x1), 0.5 * width + 4.0), room - 0.5 * width - 4.0)
        legend.set_loc("lower center")
        legend.set_bbox_to_anchor(
            (center / room, 1.01),
            transform=blended_transform_factory(figure.transFigure, axis.transAxes),
        )


def _shaded_surface_colors(
    x_grid: FloatArray, y_grid: FloatArray, values: FloatArray
) -> FloatArray:
    """Return the face colors of a surface: value color, darkened by the angle to the viewer.

    Each grid cell takes the :data:`SURFACE_COLORMAP` color of the mean of its four corner values.
    The color is darkened by Lambert shading with the light at the viewer of
    :data:`SURFACE_VIEW`, in the cube box where each axis range has one length: a face seen
    head-on keeps its color, an edge-on face is darkened to 50 %. The shading only aids depth
    perception. DesignOptRs shades its surface with the same rule.

    Parameters
    ----------
    x_grid, y_grid : FloatArray
        Grid coordinates, shape (rows, columns), at least 2 by 2.
    values : FloatArray
        Surface values, same shape; NaN marks an unavailable value.

    Returns
    -------
    FloatArray
        RGBA colors, shape (rows, columns, 4). Entry ``[i, j]`` colors the cell whose first corner
        is ``[i, j]``; the last row and column are not used.
    """
    finite = values[np.isfinite(values)]
    low, high = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 1.0)

    def unit(grid: FloatArray, lower: float, upper: float) -> FloatArray:
        return (grid - lower) / (upper - lower) if upper > lower else np.zeros_like(grid)

    x = unit(x_grid, float(np.min(x_grid)), float(np.max(x_grid)))
    y = unit(y_grid, float(np.min(y_grid)), float(np.max(y_grid)))
    z = unit(values, low, high)
    # Two edge vectors of each cell in the cube box, and the cell normal.
    first = np.stack((x[1:, 1:] - x[:-1, :-1], y[1:, 1:] - y[:-1, :-1], z[1:, 1:] - z[:-1, :-1]))
    second = np.stack((x[:-1, 1:] - x[1:, :-1], y[:-1, 1:] - y[1:, :-1], z[:-1, 1:] - z[1:, :-1]))
    normal = np.cross(first, second, axis=0)
    length = np.linalg.norm(normal, axis=0)
    azimuth, elevation = np.radians(SURFACE_VIEW[0]), np.radians(SURFACE_VIEW[1])
    view = np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ]
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        facing = np.abs(np.tensordot(view, normal, axes=1)) / length
    facing = np.where(np.isfinite(facing), facing, 1.0)
    mean = 0.25 * (z[:-1, :-1] + z[1:, :-1] + z[:-1, 1:] + z[1:, 1:])
    colors = np.ones((*values.shape, 4))
    colors[:-1, :-1] = SURFACE_COLORMAP(np.where(np.isfinite(mean), mean, 0.0))
    colors[:-1, :-1, :3] *= (0.5 + 0.5 * facing)[..., np.newaxis]
    return colors


class _VerticalAxisOverlay(Artist):
    """Vertical axis of a 3D panel above the wire box, and the stubs of the floor axes.

    Matplotlib draws the axes of a 3D panel before its artists, so the gray wire box covers the
    vertical axis line and only its projecting line caps show, as black marks beyond the box
    corners. Matplotlib also points a vertical-axis stub along a horizontal data axis, so at the
    surface view it is short and points into the box. This artist draws after the box: the axis
    line again, a horizontal stub of the 2D tick length on the label side (left, the side of the
    vertical axis at the surface view), each label right-aligned ``gap`` points left of its
    stub, and the offset or factor of the labels above the upper end of the line. It reads the
    line and the tick positions after the axis has drawn them, so it follows the layout. The axis
    keeps its own stubs and labels in a transparent color, so the layout reserves their room. The
    stubs of the two floor axes point from the axis line toward their labels, with the same
    length; Matplotlib points some of them into the floor.

    Parameters
    ----------
    axis : Axes3D
        Panel whose vertical axis is drawn.
    gap : float
        Gap between the stub end and the right edge of a label, in points.
    length : float
        Stub length in points, the 2D major tick length of the style.
    color : str
        Stub and label color, the tick color of the style.
    """

    def __init__(self, axis: Axes3D, gap: float, length: float, color: str) -> None:
        super().__init__()
        self._axis = axis
        self._gap = gap
        self._length = length
        self._color = color
        self.set_in_layout(False)
        # Above the wire box and the surface, as a 2D axis line.
        self.set_zorder(10.0)

    def draw(self, renderer: RendererBase) -> None:
        """Draw the axis line, then one stub and one label per tick inside the vertical limits."""
        figure = self._axis.get_figure(root=True)
        assert figure is not None
        zaxis = self._axis.zaxis
        zaxis.line.draw(renderer)
        low, high = sorted(self._axis.get_zlim())
        stub = self._length * figure.dpi / 72.0
        gap = self._gap * figure.dpi / 72.0
        width = zaxis.line.get_linewidth()
        for tick in zaxis.get_major_ticks():
            text = tick.label1.get_text()
            if not text or not low <= tick.get_loc() <= high:
                continue
            # The second point of a Matplotlib stub lies on the axis line (no inward part).
            xs, ys = tick.tick1line.get_data()
            x, y = tick.tick1line.get_transform().transform(
                (float(np.asarray(xs)[1]), float(np.asarray(ys)[1]))
            )
            line = Line2D(
                [x - stub, x],
                [y, y],
                color=self._color,
                linewidth=width,
                solid_capstyle="butt",
            )
            line.set_figure(figure)
            line.draw(renderer)
            label = Text(
                x - stub - gap,
                y,
                text,
                horizontalalignment="right",
                verticalalignment="center_baseline",
                fontproperties=tick.label1.get_fontproperties(),
                color=self._color,
            )
            label.set_figure(figure)
            label.draw(renderer)
        # The offset or factor of the tick labels ("+10^6", "1e-3") is part of every value, so it
        # stands above the upper end of the axis line, right-aligned with the labels.
        offset = zaxis.get_offset_text().get_text()
        line_x, line_y = zaxis.line.get_data()
        ends = zaxis.line.get_transform().transform(
            np.column_stack([np.asarray(line_x, dtype=float), np.asarray(line_y, dtype=float)])
        )
        if offset and len(ends):
            top = ends[int(np.argmax(ends[:, 1]))]
            text = Text(
                top[0] - stub - gap,
                top[1] + gap,
                offset,
                horizontalalignment="right",
                verticalalignment="bottom",
                fontproperties=zaxis.get_offset_text().get_fontproperties(),
                color=self._color,
            )
            text.set_figure(figure)
            text.draw(renderer)
        for floor_axis in (self._axis.xaxis, self._axis.yaxis):
            for tick in floor_axis.get_major_ticks():
                if not tick.label1.get_text() or not tick.label1.get_visible():
                    continue
                xs, ys = tick.tick1line.get_data()
                if len(np.asarray(xs)) < 2:
                    continue
                start = tick.tick1line.get_transform().transform(
                    (float(np.asarray(xs)[1]), float(np.asarray(ys)[1]))
                )
                toward = tick.label1.get_transform().transform(tick.label1.get_position())
                direction = np.asarray(toward, dtype=float) - start
                norm = float(np.hypot(*direction))
                if not np.isfinite(norm) or norm == 0.0:
                    continue
                end = start + stub * direction / norm
                line = Line2D(
                    [start[0], end[0]],
                    [start[1], end[1]],
                    color=self._color,
                    linewidth=width,
                    solid_capstyle="butt",
                )
                line.set_figure(figure)
                line.draw(renderer)


def _surface_box(axis: Axes3D) -> None:
    """Draw the twelve edges of the data box of a surface panel as thin gray lines.

    Parameters
    ----------
    axis : Axes3D
        Surface panel with its final limits.
    """
    corners = np.array(
        [[x, y, z] for x in axis.get_xlim() for y in axis.get_ylim() for z in axis.get_zlim()]
    )
    # The x and y axis lines run along the two front edges of the floor, a little outside the box.
    # A gray edge there would double each black axis line, so these two edges are left out.
    azimuth, elevation = np.radians(axis.azim), np.radians(axis.elev)
    front = (
        max(axis.get_xlim()) if np.cos(azimuth) > 0.0 else min(axis.get_xlim()),
        max(axis.get_ylim()) if np.sin(azimuth) > 0.0 else min(axis.get_ylim()),
        min(axis.get_zlim()) if elevation >= 0.0 else max(axis.get_zlim()),
    )
    for i, j in combinations(range(8), 2):
        # Two corners form an edge when they differ in exactly one coordinate.
        changed = np.flatnonzero(corners[i] != corners[j])
        if len(changed) != 1:
            continue
        others = [axis_index for axis_index in range(3) if axis_index != changed[0]]
        floor_axis = changed[0] < 2 and all(corners[i][k] == front[k] for k in others)
        if not floor_axis:
            axis.plot(*corners[[i, j]].T, color=SURFACE_BOX_COLOR, linewidth=0.6, zorder=0.5)


def _objective_gradient(
    result: OptimizationResult,
    point: np.ndarray,
    box: Bounds | None = None,
    options: ReferenceGradientOptions | None = None,
) -> np.ndarray:
    """Return the finite-difference gradient of the plotted scalar, with probes inside a box.

    The plotted scalar is that of :func:`_plot_objective`.

    Parameters
    ----------
    result : OptimizationResult
        Result that supplies the plotted scalar and the bounds.
    point : np.ndarray
        Design vector inside the box, shape (n_variables,).
    box : Bounds | None
        Region that holds every derivative probe, such as the plotted grid; None uses the
        problem bounds.
    options : ReferenceGradientOptions | None
        Relative step, typical magnitudes, stencil, and batch switch; None uses the defaults.

    Returns
    -------
    np.ndarray
        Finite-difference gradient, shape (n_variables,).
    """
    settings = ReferenceGradientOptions() if options is None else options
    scalar = _plot_objective(result)
    bounds = result.problem.bounds if box is None else box
    if settings.batched:
        return finite_difference_gradient(
            lambda rows: np.asarray(scalar(rows), dtype=np.float64).reshape(-1),
            point,
            relative_step=settings.relative_step,
            typical_x=settings.typical_x,
            bounds=bounds,
            batched=True,
            stencil=settings.stencil,
        )
    return finite_difference_gradient(
        lambda value: float(np.asarray(scalar(value.reshape(1, -1))).reshape(-1)[0]),
        point,
        relative_step=settings.relative_step,
        typical_x=settings.typical_x,
        bounds=bounds,
        stencil=settings.stencil,
    )


def _retained_gradient(
    history: Sequence[IterationRecord], low: FloatArray, high: FloatArray
) -> tuple[int, FloatArray, FloatArray] | None:
    """Select the first saved two-variable gradient whose origin lies in the plotted grid box.

    Parameters
    ----------
    history : Sequence[IterationRecord]
        Retained records in recorded order; only ``GradientIteration`` records count.
    low, high : FloatArray
        Finite corners of the grid box, shape (2,), with ``low <= high``.

    Returns
    -------
    tuple[int, FloatArray, FloatArray] | None
        The iteration number, ``starting_point``, and ``gradient`` (each shape (2,)) of the first
        record whose gradient has two finite entries, not both zero, and whose starting point
        has two finite entries inside the box, bounds included. None when no record qualifies.

    Notes
    -----
    An empty gradient (``retain_derivatives=False``) is unavailable evidence, not a zero
    gradient, so it is skipped. An origin outside the box would place the arrow at an undrawn
    design, so it is skipped too.
    """
    for record in history:
        if not isinstance(record, GradientIteration):
            continue
        gradient = np.asarray(record.gradient, dtype=np.float64).reshape(-1)
        origin = np.asarray(record.starting_point, dtype=np.float64).reshape(-1)
        if (
            gradient.size == 2
            and origin.size == 2
            and bool(np.all(np.isfinite(gradient)))
            and bool(np.all(np.isfinite(origin)))
            # A finite gradient has a nonzero norm exactly when one entry is nonzero. The
            # computed norm underflows to zero for entries below about 1e-162.
            and bool(np.any(gradient != 0.0))
            and bool(np.all((low <= origin) & (origin <= high)))
        ):
            return int(record.iteration), origin, gradient
    return None


def _arrow_placement(
    origin: FloatArray,
    gradient: FloatArray,
    low: FloatArray,
    span: FloatArray,
    scale: float,
) -> tuple[FloatArray, bool]:
    """Return the displacement of the schematic gradient arrow that starts at ``origin``.

    The arrow shows the gradient when at least half of its length fits in the grid box.
    Otherwise, such as at a start in a corner where the ascent leaves the box, it shows the
    negative gradient when more of that fits. So the arrow always starts at the design where the
    gradient was evaluated, as a vector is read, and stays visible.

    Parameters
    ----------
    origin : FloatArray
        Arrow origin inside the grid box, shape (2,).
    gradient : FloatArray
        Finite gradient at the origin, shape (2,); a zero vector gives a zero displacement.
    low, span : FloatArray
        Lower grid corner and nonnegative grid side lengths, shape (2,).
    scale : float
        Finite nonnegative arrow scale.

    Returns
    -------
    displacement : FloatArray
        ``t * scale * span * s * gradient / ||gradient||``, shape (2,), with the sign ``s`` of
        the shown direction and the largest ``t`` in ``[0, 1]`` that keeps the arrow inside the
        grid box.
    ascent : bool
        True when the arrow shows the gradient, False when it shows the negative gradient.

    Notes
    -----
    The unit direction divides by the largest magnitude first, so the norm neither underflows
    (entries below about 1e-162) nor overflows; the direction of a finite nonzero gradient is
    always available.
    """
    largest = float(np.max(np.abs(gradient)))
    scaled = gradient / largest if largest > 0.0 else gradient
    norm = float(np.linalg.norm(scaled))
    direction = np.zeros(2) if norm == 0.0 else scaled / norm
    delta = scale * span * direction

    def fraction(step: FloatArray) -> float:
        """Return the largest ``t`` in [0, 1] that keeps ``origin + t * step`` in the box."""
        inside = np.clip(origin + step, low, low + span)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(step != 0.0, (inside - origin) / step, 1.0)
        return float(np.clip(np.min(ratios), 0.0, 1.0))

    ascent = fraction(delta)
    if ascent >= 0.5:
        return ascent * delta, True
    descent = fraction(-delta)
    if descent > ascent:
        return -descent * delta, False
    return ascent * delta, True


def _projection_pairs(
    dimension: int,
    pairwise_projections: bool,
    selected_pairs: Sequence[tuple[int, int]] | None,
) -> tuple[tuple[int, int], ...]:
    """Validate the pairwise-projection switch and resolve its coordinate pairs.

    Parameters
    ----------
    dimension : int
        Number of design variables.
    pairwise_projections : bool
        True requests one projection panel per pair.
    selected_pairs : Sequence[tuple[int, int]] | None
        Zero-based ``(x_index, y_index)`` pairs, or None for every pair ``(i, j)`` with
        ``i < j`` in ``itertools.combinations`` order.

    Returns
    -------
    tuple[tuple[int, int], ...]
        The pairs in the given order and orientation, repeated pairs included; empty when
        ``pairwise_projections`` is False.

    Raises
    ------
    TypeError
        ``pairwise_projections`` is not a boolean.
    ValueError
        ``selected_pairs`` comes without the switch, the switch has fewer than two design
        variables, or ``selected_pairs`` is empty or holds a pair that is not two distinct valid
        zero-based indices.
    """
    if not isinstance(pairwise_projections, bool):
        raise TypeError("pairwise_projections must be a boolean.")
    if selected_pairs is not None and not pairwise_projections:
        raise ValueError("selected_pairs requires pairwise_projections=True.")
    if not pairwise_projections:
        return ()
    if dimension < 2:
        raise ValueError("pairwise projections require at least two design variables.")
    if selected_pairs is None:
        return tuple(combinations(range(dimension), 2))
    # The switch asks for at least one panel, so an empty selection is invalid too.
    if len(selected_pairs) == 0 or any(
        len(pair) != 2
        or pair[0] == pair[1]
        or any(
            isinstance(index, (bool, np.bool_))
            or not isinstance(index, (int, np.integer))
            or not 0 <= index < dimension
            for index in pair
        )
        for pair in selected_pairs
    ):
        raise ValueError("selected_pairs must contain distinct valid zero-based coordinate pairs.")
    return tuple((int(first), int(second)) for first, second in selected_pairs)


def _check_history_tick_cap(maximum_history_ticks: int | None) -> None:
    """Validate the cap of explicit history ticks: None, or an integer of at least two.

    Raises
    ------
    TypeError
        The cap is a Boolean or not an integer.
    ValueError
        The cap is below two.
    """
    if maximum_history_ticks is None:
        return
    if isinstance(maximum_history_ticks, (bool, np.bool_)) or not isinstance(
        maximum_history_ticks, (int, np.integer)
    ):
        raise TypeError("maximum_history_ticks must be an integer or None.")
    if maximum_history_ticks < 2:
        raise ValueError("maximum_history_ticks must be at least two.")


def _secondary_heading(text: Text) -> Text:
    """Set a panel heading or a legend heading to the small muted form of a secondary note.

    Parameters
    ----------
    text : Text
        Heading text; it is changed in place.

    Returns
    -------
    Text
        The same text.
    """
    text.set_fontsize(text_size("legend"))
    text.set_color(NEUTRAL_COLOR)
    return text


def _step_decimals(step: float, ticks: Sequence[float]) -> int:
    """Return the fewest decimals, up to 20, that write every tick of a step exactly.

    The decimals of the step magnitude alone round a step of 0.25 to one decimal. The
    tolerance is a thousandth of the step. For ticks on multiples of a step of 1, 2, 2.5, or 5
    times a power of ten, too few decimals miss by at least a 25th of the step. The
    floating-point error of a tick that the step can resolve is far below the tolerance.
    """
    decimals = max(0, -int(np.floor(np.log10(step) + 1e-9)))
    while decimals < 20 and any(abs(round(tick, decimals) - tick) > 1e-3 * step for tick in ticks):
        decimals += 1
    return decimals


def _tick_format(ticks: Sequence[float]) -> tuple[int, int] | None:
    """Return the shared power of ten and the decimals of the tick labels of one axis.

    Ticks whose largest magnitude is below 0.001 share the power of ten of that magnitude, as
    :func:`_number` writes such small values (``1.55 x 10^-5``). Other ticks have the power 0,
    so their labels are plain decimals. The decimals are those of :func:`_step_decimals` for
    the ticks divided by the power of ten. Fewer than two distinct finite ticks give ``None``.
    """
    values = np.asarray(ticks, dtype=np.float64)
    if values.size < 2 or not np.all(np.isfinite(values)):
        return None
    largest = float(np.max(np.abs(values)))
    exponent = int(np.floor(np.log10(largest))) if 0.0 < largest < 1e-3 else 0
    scaled = values / 10.0**exponent
    step = float(np.min(np.diff(scaled)))
    if not step > 0.0:
        return None
    return exponent, _step_decimals(step, [float(tick) for tick in scaled])


def _decimal_tick(value: float, decimals: int, exponent: int = 0) -> str:
    """Return a tick label with the decimals of its axis, or none for a whole number.

    The label writes ``value`` divided by ``10**exponent``; a nonzero ``exponent`` adds the
    factor ``x 10^exponent`` in math text. A whole number is exact as written (``0``, ``1``);
    every other label keeps all decimals of the axis (``0.50`` beside ``0.25``), so no label
    looks rounded. A negative label is math text, which has the minus sign that the Computer
    Modern text font lacks.
    """
    text = f"{value / 10.0**exponent:.{decimals}f}"
    if not text.partition(".")[2].strip("0"):
        text = text.partition(".")[0]
    if float(text) == 0.0:
        # A minus sign before zero names no negative value.
        return text.lstrip("-")
    if exponent:
        return f"${text} \\times 10^{{{exponent}}}$"
    return f"${text}$" if value < 0.0 else text


class _FixedDecimalTicks:
    """Tick formatter with one decimal count per axis and full numbers, without an offset.

    The labels follow :func:`_tick_format` and :func:`_decimal_tick`, for example ``0.010``
    beside ``0.015``, ``0`` beside ``0.5``, and ``1.00025`` beside ``1.001``. Ticks below 0.001
    share one power of ten. An axis with fewer than two ticks keeps the number form of
    :func:`_tick_number`. A class instance, unlike a closure, can be pickled into an editable
    figure file.

    Parameters
    ----------
    axis : XAxis | YAxis
        Axis whose major locator sets the ticks.
    """

    def __init__(self, axis: XAxis | YAxis) -> None:
        self.axis = axis

    def __call__(self, value: float, position: int | None) -> str:
        """Return the label of the tick ``value``; Matplotlib passes the unused ``position``."""
        form = _tick_format([float(tick) for tick in self.axis.get_major_locator()()])
        if form is None:
            return _tick_number(value, position)
        exponent, decimals = form
        return _decimal_tick(value, decimals, exponent)


@dataclass(frozen=True, slots=True)
class _RecordedValueScale:
    """Color scale of recorded scalars in the projection panels.

    Attributes
    ----------
    norm : Normalize
        Map from a scalar to the color ramp.
    label_suffix : str
        Text after the colorbar label that names a nonlinear or partial scale, or ``""``. A
        partial scale names the start value, so the first improvement can be read.
    extend : {"neither", "min", "max"}
        Colorbar end that points at a start beyond the scale.
    """

    norm: Normalize
    label_suffix: str
    extend: Literal["neither", "min", "max"]


def _recorded_value_scale(scalars: FloatArray) -> _RecordedValueScale | None:
    """Return the color scale of recorded scalars, or None when no scalar is finite.

    Positive scalars that span more than two decades, as a converging objective often does, take
    a logarithmic scale. A start far outside the range of the later records (the full range more
    than four times the later range) would give every later record one color, so the scale then
    covers the later records and the start takes the color of the nearer end. Otherwise the scale
    is the finite range, widened by 0.5 on each side for a constant scalar.

    Parameters
    ----------
    scalars : FloatArray
        Recorded scalars in record order, shape (n,); nonfinite entries take no part.

    Returns
    -------
    _RecordedValueScale | None
        The scale, or None without a finite scalar.
    """
    finite = scalars[np.isfinite(scalars)]
    if not finite.size:
        return None
    low, high = float(np.min(finite)), float(np.max(finite))
    if low > 0.0 and high / low > 100.0:
        return _RecordedValueScale(LogNorm(low, high), " (log scale)", "neither")
    start, rest = float(scalars[0]), scalars[1:][np.isfinite(scalars[1:])]
    if np.isfinite(start) and rest.size:
        rest_low, rest_high = float(np.min(rest)), float(np.max(rest))
        if (
            rest_high > rest_low
            and not rest_low <= start <= rest_high
            and high - low > 4.0 * (rest_high - rest_low)
        ):
            return _RecordedValueScale(
                Normalize(rest_low, rest_high),
                f";\nstart ({_number(start, trailing_zeros=False)}) beyond the scale",
                "max" if start > rest_high else "min",
            )
    norm = Normalize(low, high) if high > low else Normalize(low - 0.5, high + 0.5)
    return _RecordedValueScale(norm, "", "neither")


def _end_value_ticks(colorbar: Colorbar, low: float, high: float) -> None:
    """Put ticks on the two end values of a linear colorbar and keep the inner ticks between.

    An inner tick within 8 % of the range of an end value is left out, so no two labels overlap.
    The inner labels follow :func:`_tick_format`, for example ``1.60`` beside ``1.65``, as in
    DesignOptRs; a whole inner tick has no decimals (``2`` beside ``2.25``). The end
    labels have the number form of :func:`_tick_number`, padded with zeros to the decimals of
    the inner labels when they share their power of ten (``1.80``, not ``1.8``; ``1.50 x 10^-5``
    beside ``1.55 x 10^-5``), so an end value does not look rounded.

    Parameters
    ----------
    colorbar : Colorbar
        Colorbar with automatic ticks.
    low, high : float
        End values of the color scale; ``low <= high``.
    """
    if not high > low:
        colorbar.set_ticks([low])
        return
    gap = 0.08 * (high - low)
    automatic = [float(tick) for tick in colorbar.get_ticks()]
    inner = [tick for tick in automatic if low + gap < tick < high - gap]
    form = _tick_format(automatic)
    exponent, decimals = form or (0, 0)

    inner_labels = [
        _tick_number(tick, None) if form is None else _decimal_tick(tick, decimals, exponent)
        for tick in inner
    ]

    def end_label(value: float) -> str:
        """Return the end label with at least the decimals of the inner labels."""
        text = _tick_number(value, None)
        # The end label has the form of the inner labels when it has their power of ten, as
        # :func:`_number` chooses it from the three-digit rounding.
        rounded = f"{value:.2e}"
        small_or_large = value != 0.0 and not 1e-3 <= abs(float(rounded)) < 1e5
        own_exponent = int(rounded.partition("e")[2]) if small_or_large else 0
        shown = text.strip("$").split(" ")[0].partition(".")[2]
        if own_exponent != exponent or len(shown) >= decimals:
            return text
        return _decimal_tick(value, decimals, exponent)

    colorbar.set_ticks(
        [low, *inner, high],
        labels=[end_label(low), *inner_labels, end_label(high)],
    )


def _shared_value_colorbar(
    figure: Figure,
    axes: Sequence[Axes],
    mappable: PathCollection,
    label: str,
    scale: _RecordedValueScale,
    *,
    rows_spanned: int = 1,
    cax: Axes | None = None,
) -> Colorbar:
    """Add one thin colorbar of recorded values right of a group of projection panels.

    Parameters
    ----------
    figure : Figure
        Figure that owns ``axes``.
    axes : Sequence[Axes]
        Projection panels that share the color scale.
    mappable : PathCollection
        Markers colored with the scale.
    label : str
        Colorbar label before the suffix of the scale.
    scale : _RecordedValueScale
        Color scale of the markers.
    rows_spanned : int
        Number of grid rows that the panels span, positive. The colorbar keeps one width for any
        number of rows.
    cax : Axes | None
        Axes of the colorbar, for example a narrow grid column of its own; None takes room from
        the panels.

    Returns
    -------
    Colorbar
        The new colorbar. A linear scale shows its two end values as ticks.
    """
    placement: dict[str, Any] = (
        {"ax": list(axes), "aspect": 24 * rows_spanned, "pad": 0.02}
        if cax is None
        else {"cax": cax}
    )
    colorbar = figure.colorbar(
        mappable, label=label + scale.label_suffix, extend=scale.extend, **placement
    )
    colorbar.ax.tick_params(labelsize=text_size("tick"))
    colorbar.outline.set_edgecolor("#9A9A9A")
    colorbar.outline.set_linewidth(0.5)
    if not isinstance(scale.norm, LogNorm):
        low, high = scale.norm.vmin, scale.norm.vmax
        assert low is not None and high is not None
        _end_value_ticks(colorbar, float(low), float(high))
    return colorbar


def _recorded_value_colorbar(
    figure: Figure, axis: Axes, mappable: PathCollection, label: str
) -> Colorbar:
    """Add a colorbar of recorded values as an inset just right of an axes box.

    The colorbar has the placement, outline, and number form of the field colorbar of the contour
    panel. An equal-aspect box keeps it beside the panel.

    Parameters
    ----------
    figure : Figure
        Figure that owns ``axis``.
    axis : Axes
        Projection panel whose markers ``mappable`` colors.
    mappable : PathCollection
        Markers colored by recorded values.
    label : str
        Colorbar label, for example ``"recorded objective"``.

    Returns
    -------
    Colorbar
        The new colorbar.
    """
    colorbar = figure.colorbar(mappable, cax=axis.inset_axes((1.04, 0.0, 0.045, 1.0)), label=label)
    colorbar.ax.tick_params(labelsize=text_size("tick"))
    colorbar.outline.set_edgecolor("#9A9A9A")
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(_tick_number))
    return colorbar


@_close_new_figures_on_error
def plot_point_design_variable_summaries(
    result: OptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    use_design_space_as_axis_limits: bool = True,
    line_type: HistoryRenderer = "line",
    maximum_history_ticks: int | None = None,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> tuple[PlotResult, ...]:
    """Draw one three-panel summary figure per design variable.

    Each figure shows one variable in three panels that share the iteration axis: its value
    history, its final value minus each value (with a dotted zero line), and its normalized
    history (see the module docstring). The value and difference panels share one y range, the
    union of both, with the same ticks, so the remaining change compares directly with the
    variable range.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result whose ``point_history`` (initial design, then each retained record) is
        drawn.
    design_variable_names : tuple[str, ...] | None
        One label per design variable; None gives ``$x_{1}$``, ``$x_{2}$``, and so on.
    use_design_space_as_axis_limits : bool
        True includes the display limits of the variable in the shared y range: its two finite
        bounds, or the padded history extreme for an infinite bound. False uses the autoscaled
        value limits.
    line_type : HistoryRenderer
        Renderer of the three histories: ``"line"``, ``"stairs"``, ``"stem"``, ``"semilogx"``,
        ``"semilogy"``, or ``"loglog"`` (choice-name rule of :mod:`designoptpy.core.choices`).
    maximum_history_ticks : int | None
        None keeps at most six automatic whole-number iteration ticks. An integer ``m >= 2``
        places the ticks at retained iteration numbers: all of them when there are at most
        ``m``, otherwise ``m`` evenly spread ones that keep the first and the last. The cap
        changes the tick labels only, not the drawn samples.
    style_options : ProgressStyleOptions | None
        ``path`` styles the three histories. The view uses no other field.
    plot_options : PlotOptions | None
        Styling and export, applied to each figure. A folder ``save_path`` receives
        ``design_variable_summary_<k>.png`` for variable ``k`` (one-based, zero-padded to the
        digit count of the dimension). A file path is accepted only for a one-variable result.

    Returns
    -------
    tuple[PlotResult, ...]
        One result per design variable, in variable order. Each ``axes`` tuple holds the value,
        difference, and normalized panels; the normalized panel has the y range ``[0, 1.05]``.
        An omission note below the panels counts the records that a panel leaves out
        (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    TypeError
        ``maximum_history_ticks`` is a Boolean or not an integer.
    ValueError
        ``design_variable_names`` has another length, ``line_type`` is not a listed renderer,
        ``maximum_history_ticks`` is below two, or ``plot_options.save_path`` names a file while
        the result has more than one design variable.

    See Also
    --------
    plot_point_optimization_results : One dashboard with the same panels for all variables.
    """
    dimension = result.problem.bounds.dimension
    names = _variable_names(dimension, design_variable_names)
    renderer = _history_renderer(line_type)
    _check_history_tick_cap(maximum_history_ticks)
    if (
        plot_options is not None
        and plot_options.save_path is not None
        and Path(plot_options.save_path).suffix != ""
        and dimension > 1
    ):
        raise ValueError(
            "save_path must name a folder when the plot draws one figure per design variable."
        )
    styles = style_options or ProgressStyleOptions()
    history = result.point_history
    iterations = np.asarray([0, *(item.iteration for item in result.history)], dtype=np.float64)
    tick_iterations = None if maximum_history_ticks is None else iterations
    show_grid = True if plot_options is None else plot_options.show_grid
    digits = len(str(dimension))
    summaries: list[PlotResult] = []
    for variable in range(dimension):
        values = history[:, variable]
        lower = float(result.problem.bounds.lower[variable])
        upper = float(result.problem.bounds.upper[variable])
        suffix = ""
        if not (np.isfinite(lower) and np.isfinite(upper)):
            lower, upper = float(np.min(values)), float(np.max(values))
            suffix = " (history range)"
        normalized = (values - lower) / (upper - lower) if upper > lower else np.zeros_like(values)
        with _figure_context(True):
            # Three stacked summaries of one variable: a 2:1 portrait, as in DesignOptRs.
            figure, axes_array = plt.subplots(
                3, 1, sharex=True, figsize=figure_size("double_portrait")
            )
            axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
            value_axis, difference_axis, normalized_axis = axes
            # A record counts once in the omission note, as omitted when one panel leaves it out.
            missing = np.zeros(iterations.size, dtype=bool)
            unplaced = np.zeros(iterations.size, dtype=bool)
            for axis, data in (
                (value_axis, values),
                (difference_axis, values[-1] - values),
                (normalized_axis, normalized),
            ):
                nonfinite, nonpositive = _history_omissions(iterations, data, renderer)
                missing |= nonfinite
                unplaced |= nonpositive
                _plot_variable_histories(
                    axis,
                    iterations,
                    data.reshape(-1, 1),
                    (names[variable],),
                    line_type=renderer,
                    options=styles.path,
                    variables=(variable,),
                )
            difference_axis.axhline(
                0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1.0
            )
            value_axis.set_ylabel(names[variable])
            difference_axis.set_ylabel(f"final minus current\n{names[variable]}")
            normalized_axis.set_ylabel(f"normalized {names[variable]}{suffix}")
            normalized_axis.set_ylim(0.0, 1.05)
            set_omission_note(figure, [ItemCount.of("records", missing, unplaced, shared=True)])
            # One y range and one tick set for value and difference, so lengths compare directly.
            value_limits = (
                _design_limits(result, variable)
                if use_design_space_as_axis_limits
                else value_axis.get_ylim()
            )
            difference_limits = difference_axis.get_ylim()
            low = min(value_limits[0], difference_limits[0])
            high = max(value_limits[1], difference_limits[1])
            # Steps of 1, 2, or 5 times a power of ten put ticks on round bounds such as -2 and 2.
            ticks = MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(low, high)
            for axis in (value_axis, difference_axis):
                axis.set_ylim(low, high)
                axis.yaxis.set_major_locator(FixedLocator(ticks))
            for axis in axes:
                _iteration_axis(axis, maximum_history_ticks, tick_iterations)
                if maximum_history_ticks is None:
                    axis.xaxis.set_major_locator(_whole_iteration_ticks())
                _set_grid(axis, show_grid)
            # The panels share the iteration axis; only the lowest one names it.
            value_axis.set_xlabel("")
            difference_axis.set_xlabel("")
        _finish_owned_figure(figure)
        summaries.append(
            _finalize_plot(
                PlotResult(figure, axes),
                plot_options,
                f"design_variable_summary_{variable + 1:0{digits}d}.png",
            )
        )
    return tuple(summaries)


@_close_new_figures_on_error
def plot_point_optimization_contour_2d(
    objective: Callable[[np.ndarray], object] | None,
    bounds: object,
    *,
    ax: Axes | None = None,
    grid_relative_step_size: float = 0.005,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    landscape_grid: LandscapeGrid | None = None,
    contour_levels: int | Sequence[float] = 10,
    design_variable_names: tuple[str, str] | None = None,
    contour_options: Mapping[str, Any] | None = None,
    axis_font_size: float | None = None,
    show_colorbar: bool = True,
    equal_aspect: bool = True,
    show_grid: bool | str = True,
    use_design_space_as_axis_limits: bool = True,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot the contours of a two-variable scalar function over its bounds.

    The function evaluates one value per point of a Cartesian grid, then draws a light filled field
    (white is low) and contour lines. A level count places the levels at value quantiles, so each
    band covers about the same area and a steep field still shows its flat valleys; the colorbar
    states the level values. Unavailable values (``+inf``) are masked as
    :mod:`designoptpy.point.plotting.base` states; a figure that the function creates gets a legend
    entry for them, and on caller axes ``ax.legend()`` lists it.

    Parameters
    ----------
    objective : Callable[[np.ndarray], object] | None
        Callback that receives grid points, one per row, and returns one real value per row,
        finite or ``+inf`` (unavailable). None is allowed only with ``landscape_grid``.
    bounds : object
        Two-dimensional :class:`Bounds` of the grid and of the axis limits.
    ax : Axes | None
        Axes that receive the contours; they keep their artists and the font of the caller.
        None creates a figure with one axes in the package style. ``plot_options`` can restyle,
        save, and close the figure that owns ``ax``; its line options also affect the existing
        lines there.
    grid_relative_step_size : float
        Grid spacing as a fraction of each bound width, in ``(0, 1]``. The grid has ``count**2``
        points with ``count = max(2, ceil(1 / step) + 1)``: the default gives 201 by 201
        evaluations, which a narrow curved valley needs for smooth level-set tips. A larger value
        costs fewer evaluations and draws coarser contours. A ``landscape_grid`` replaces it.
    max_landscape_evaluations : int | None
        Largest number of grid points, nonnegative, checked before any callback: ``count**2``,
        or the points of ``landscape_grid``. None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per objective call, positive. The values do not depend on
        it. None evaluates the grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` with values, drawn instead of calling
        ``objective``. None evaluates the grid.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order. The colorbar says "levels at quantiles"
        only when the quantile rule set the levels. A constant field, or one whose rounded
        quantiles leave fewer than two levels, leaves the choice to Matplotlib.
    design_variable_names : tuple[str, str] | None
        Labels of the two coordinates; None gives ``$x_{1}$`` and ``$x_{2}$``.
    contour_options : Mapping[str, Any] | None
        Options for :meth:`matplotlib.axes.Axes.contour` of the contour lines. ``corner_mask``
        must be absent or False, because the field and the lines leave out whole grid cells
        around unavailable values.
    axis_font_size : float | None
        Finite positive font size of the two coordinate labels. None gives the axis-label size
        of the shared style (:data:`designoptpy.core.plotting.style.TEXT_SIZE_FACTORS`).
    show_colorbar : bool
        True adds a colorbar of the values.
    equal_aspect : bool
        True gives both coordinates the same display scale.
    show_grid : bool | str
        True shows the major grid, False hides it, and ``"minor"`` also shows minor grid lines.
    use_design_space_as_axis_limits : bool
        True uses the bounds as axis limits.
    plot_options : PlotOptions | None
        Styling and export of the figure. A folder ``save_path`` receives
        ``objective_contour.png``.

    Returns
    -------
    PlotResult
        The figure and the contour axes, which are ``ax`` when it was supplied.

    Raises
    ------
    TypeError
        A landscape keyword has the wrong type.
    ValueError
        ``objective`` is None without ``landscape_grid``, an option is outside its domain, the
        grid needs more points than ``max_landscape_evaluations``, ``landscape_grid`` describes
        other coordinates than ``(0, 1)`` or has no values, the objective returns another number
        of values than grid points, a value is NaN or ``-inf`` or no value is finite, or
        ``contour_options`` sets ``corner_mask`` to a value other than False.
    """

    from designoptpy.point.problem import Bounds

    if not isinstance(bounds, Bounds) or bounds.dimension != 2:
        raise ValueError("bounds must be a two-dimensional Bounds instance.")
    if not 0.0 < grid_relative_step_size <= 1.0:
        raise ValueError("grid_relative_step_size must lie in (0, 1].")
    if axis_font_size is not None and (not np.isfinite(axis_font_size) or axis_font_size <= 0.0):
        raise ValueError("axis_font_size must be finite and positive.")
    names = design_variable_names or ("$x_{1}$", "$x_{2}$")
    if len(names) != 2:
        raise ValueError("design_variable_names must contain two labels.")
    count = max(2, int(np.ceil(1.0 / grid_relative_step_size)) + 1)
    landscape = _landscape_settings(
        count,
        max_landscape_evaluations,
        landscape_batch_size,
        landscape_grid,
        keywords=_CONTOUR_LANDSCAPE_KEYWORDS,
    )
    if landscape.grid is None and objective is None:
        raise ValueError("objective is required without landscape_grid.")
    _check_landscape_budget(landscape, 1)
    # The level rule and the color key read this one field array.
    if landscape.grid is not None:
        if landscape.grid.values is None:
            raise ValueError(
                "landscape_grid has no objective values; this view draws an objective background."
            )
        x_grid, y_grid = np.meshgrid(landscape.grid.x, landscape.grid.y)
        field = np.asarray(landscape.grid.values, dtype=np.float64)
    else:
        assert objective is not None
        x_values = np.linspace(bounds.lower[0], bounds.upper[0], count)
        y_values = np.linspace(bounds.lower[1], bounds.upper[1], count)
        x_grid, y_grid = np.meshgrid(x_values, y_values)
        points = np.column_stack((x_grid.reshape(-1), y_grid.reshape(-1)))
        field = np.concatenate(
            [
                _batch_values(objective(points[batch]), batch.stop - batch.start)
                for batch in _landscape_batches(points.shape[0], landscape.batch_size)
            ]
        ).reshape(x_grid.shape)
        _check_landscape_values(field)
    with _figure_context(ax is None):
        figure, axis = _target_axes(ax)
        if ax is None and equal_aspect:
            # The key beside the map takes width, so a square figure would leave white bands
            # above and below the square map. The ISO landscape shape fits a square map with
            # its key.
            figure.set_size_inches(*figure_size("iso_landscape"))
        filled, lines = _plot_objective_contour(
            axis,
            x_grid,
            y_grid,
            field,
            levels=contour_levels,
            options=contour_options,
        )
        if ax is None and (symbols := _unavailable_symbols((axis,))):
            _legend_above(axis, symbols, heading=False)
        axis.set_xlabel(names[0])
        axis.set_ylabel(names[1])
        if axis_font_size is not None:
            axis.xaxis.label.set_fontsize(axis_font_size)
            axis.yaxis.label.set_fontsize(axis_font_size)
        if use_design_space_as_axis_limits:
            axis.set_xlim(*_finite_limits(bounds.lower[0], bounds.upper[0]))
            axis.set_ylim(*_finite_limits(bounds.lower[1], bounds.upper[1]))
        if equal_aspect:
            axis.set_aspect("equal", adjustable="box")
        # One tick rule on both coordinates, so equal ranges get equal ticks.
        for coordinate_axis in (axis.xaxis, axis.yaxis):
            coordinate_axis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        _set_grid(axis, show_grid)
        # The grid lies under the filled contour, so it does not cross the bands.
        axis.set_axisbelow(True)
        if show_colorbar:
            # When the quantile rule keeps the count, the plotting library chooses the levels,
            # so the key names no quantiles. The extra call repeats one quantile computation on
            # the grid; it makes no objective evaluation.
            _field_colorbar(
                figure,
                axis,
                filled,
                lines,
                "objective",
                quantile_levels=isinstance(contour_levels, (int, np.integer))
                and "levels" not in (contour_options or {})
                and not isinstance(_contour_levels(field, contour_levels), int),
            )
    if ax is None:
        _finish_owned_figure(figure)
    elif figure.get_layout_engine() is None:
        figure.tight_layout()
    return _finalize_plot(PlotResult(figure, (axis,)), plot_options, "objective_contour.png")


@_close_new_figures_on_error
def plot_point_multiobjective_optimization_results(
    result: MultiobjectiveOptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    objective_value_names: tuple[str, ...] | None = None,
    show_population: bool = True,
    line_type: HistoryRenderer = "line",
    use_design_space_as_axis_limits: bool = False,
    show_grid: bool | str = True,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a Pareto archive in objective space and its designs in design space.

    The objective panel draws the first two objectives of the archive. An archive of at most 40
    designs is also joined in the order of the first objective; the markers of a denser archive
    would cover such a line (see the module docstring for the limits of this view). The design
    panel draws the first two design coordinates of the archive designs; for one design variable,
    it draws every objective of the archive designs over that variable, one marker shape per
    objective. Each archive design has the same color in both panels: its first objective value
    on a light-to-dark blue scale, with a colorbar. The colors therefore link a point of the front
    to its design. A final member that is in the archive gets a dark open circle around its
    archive marker; a final member that is not in the archive is a dark open square. Both lie on a
    white halo, above the archive, so they stay visible on a dense archive. Their legend entries,
    "final, archived (m)" and "final, not archived (m)", count the final members, so members with
    one objective vector count separately.

    Parameters
    ----------
    result : MultiobjectiveOptimizationResult
        Result with a Pareto archive and the final population.
    design_variable_names : tuple[str, ...] | None
        One label per design variable; None gives ``$x_{1}$``, ``$x_{2}$``, and so on.
    objective_value_names : tuple[str, ...] | None
        One label per objective; None gives ``$f_{1}$``, ``$f_{2}$``, and so on.
    show_population : bool
        True draws the final population objectives behind the archive.
    line_type : HistoryRenderer
        Renderer of the line that joins the archive points.
    use_design_space_as_axis_limits : bool
        True sets the design-panel limits to the bounds of the displayed design coordinates,
        which must be finite: an infinite bound has no place on an axis. False fits the axes to
        the Pareto designs; for two or more variables, the panel title says so.
    show_grid : bool | str
        True shows the major grid, False hides it, and ``"minor"`` also shows minor grid lines.
    style_options : ProgressStyleOptions | None
        Overrides of the final population (``final_population``), the joining line
        (``objective_line``), and the Pareto designs (``optimum_candidate``).
    plot_options : PlotOptions | None
        Styling and export of the figure. A folder ``save_path`` receives
        ``multiobjective_results.png``.

    Returns
    -------
    PlotResult
        The figure and its two axes: objective space, then design space.
        An omission note below the panels counts the archive designs and final members that a panel
        leaves out (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

    Raises
    ------
    ValueError
        The archive has fewer than two objective columns, ``objective_value_names`` or
        ``design_variable_names`` has another length, ``line_type`` is not a listed renderer, or
        ``use_design_space_as_axis_limits`` is True and a displayed design coordinate has an
        infinite bound. Each check runs before the figure exists.
    """

    objective_count = result.pareto_objectives.shape[1]
    if objective_count < 2:
        raise ValueError("multiobjective plotting requires at least two objectives.")
    renderer = _history_renderer(line_type)
    styles = style_options or ProgressStyleOptions()
    objective_names = objective_value_names or tuple(
        f"$f_{{{index + 1}}}$" for index in range(objective_count)
    )
    if len(objective_names) != objective_count:
        raise ValueError("objective_value_names must match the objective count.")
    dimension = result.problem.bounds.dimension
    if design_variable_names is not None and len(design_variable_names) != dimension:
        raise ValueError("design_variable_names must match the design dimension.")
    # An axis limit must be a finite number. The design panel shows the first coordinate, and
    # the second one too when the problem has two or more.
    bounds = result.problem.bounds
    if use_design_space_as_axis_limits and not all(
        np.isfinite(bounds.lower[coordinate]) and np.isfinite(bounds.upper[coordinate])
        for coordinate in range(1 if dimension == 1 else 2)
    ):
        raise ValueError(
            "use_design_space_as_axis_limits needs finite bounds of the displayed design "
            "coordinates."
        )
    design_names = _variable_names(dimension, design_variable_names)
    order = np.argsort(result.pareto_objectives[:, 0], kind="stable")
    front = result.pareto_objectives[order]
    designs = result.pareto_designs[order]
    dense = front.shape[0] > DENSE_POINTS
    # An empty archive has no value range; its panels stay empty and get no colorbar.
    low, high = (
        (float(np.min(front[:, 0])), float(np.max(front[:, 0]))) if front.size else (0.0, 0.0)
    )
    norm = Normalize(low, high) if high > low else Normalize(low - 0.5, high + 0.5)
    # A caller color replaces the value coloring, which Matplotlib cannot combine with it.
    color_keys = {"c", "color", "facecolor", "facecolors"}
    value_colors: dict[str, object] = (
        {}
        if color_keys & set(styles.optimum_candidate or {})
        else {"c": front[:, 0], "cmap": ORDER_COLORMAP}
    )
    # Matplotlib rejects a norm beside color limits, so a caller norm, vmin, or vmax replaces
    # the default normalization.
    if value_colors and not {"norm", "vmin", "vmax"} & set(styles.optimum_candidate or {}):
        value_colors["norm"] = norm
    point_options = _artist_options(
        {
            **value_colors,
            "s": 10.0 if dense else 36.0,
            "edgecolors": "none" if dense else NEUTRAL_COLOR,
            "linewidths": 0.0 if dense else 0.6,
            "zorder": 3.0,
            "label": "archive design",
        },
        styles.optimum_candidate,
    )
    with _figure_context(True):
        figure, axes_array = plt.subplots(1, 2, figsize=figure_size("double_landscape"))
        axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
        objective_axis, design_axis = axes
        symbols: list[Artist] = []
        if show_population:
            # A member in the archive gets an open circle around its archive marker, so the
            # color of the marker stays visible; a member outside it gets an open square.
            # Membership is exact equality with an archive row, so a distinct dominated member
            # close to the front keeps its square.
            members = np.asarray(result.final_population_objectives, dtype=np.float64)
            on_front = np.array(
                [bool(np.any(np.all(row == result.pareto_objectives, axis=1))) for row in members],
                dtype=bool,
            ).reshape(-1)
            for inside, marker, zorder in ((True, "o", 3.5), (False, "s", 4.0)):
                group = members[on_front == inside] if members.size else members
                # A member with a nonfinite value has no place, so no entry counts it.
                count = int(np.sum(np.all(np.isfinite(group), axis=1))) if group.size else 0
                state = "archived" if inside else "not archived"
                marks = objective_axis.scatter(
                    group[:, 0] if group.size else [],
                    group[:, 1] if group.size else [],
                    label=f"final, {state} ({count})",
                    **_artist_options(
                        {
                            "facecolors": "none",
                            "edgecolors": darker_color(_POPULATION_RING_COLOR, 0.5),
                            "s": 42.0,
                            "marker": marker,
                            "linewidths": 1.1,
                            "zorder": zorder,
                            "path_effects": [
                                patheffects.withStroke(linewidth=2.8, foreground="white")
                            ],
                        },
                        styles.final_population,
                    ),
                )
                if count:
                    symbols.append(marks)
        # The markers of a dense archive cover a joining line, so only a sparse archive has one.
        if not dense:
            front_artists = _plot_history(
                objective_axis,
                front[:, 0],
                front[:, 1],
                line_type=renderer,
                options=_artist_options(
                    {
                        "color": NEUTRAL_COLOR,
                        "linewidth": 0.8,
                        "marker": "None",
                        "zorder": 2.0,
                        "label": "archive, in first-objective order",
                    },
                    styles.objective_line,
                ),
            )
            symbols.extend(front_artists[:1])
        archive = objective_axis.scatter(front[:, 0], front[:, 1], **point_options)
        symbols.insert(0, archive)
        objective_axis.set_xlabel(objective_names[0])
        objective_axis.set_ylabel(objective_names[1])
        _legend_above(
            objective_axis,
            symbols,
            title=(
                "objective space;\narchive: non-dominated set found,\nnot a certified Pareto front"
            ),
            # Two columns when they fit the panel column; the legend leaves the layout (see
            # _center_legends below), so a legend wider than the panel does not narrow it.
            max_columns=2,
        )
        _secondary_heading(objective_axis.get_legend().get_title())
        if value_colors:
            # A value-colored entry shows the middle of the ramp, not the first design.
            for handle, text in zip(
                objective_axis.get_legend().legend_handles,
                objective_axis.get_legend().get_texts(),
                strict=True,
            ):
                if text.get_text() == point_options.get("label") and handle is not None:
                    swatch = cast(PathCollection, handle)
                    swatch.set_array(None)
                    swatch.set_facecolor(ORDER_COLORMAP(0.5))
        design_options = dict(point_options)
        design_options.pop("label", None)
        design_points: PathCollection
        if dimension == 1:
            # One variable: every objective of the Pareto designs over that variable, so the
            # panel shows how the design trades the objectives.
            design_points = design_axis.scatter(
                designs[:, 0], front[:, 0], label=objective_names[0], **design_options
            )
            for column in range(1, objective_count):
                design_axis.scatter(
                    designs[:, 0],
                    front[:, column],
                    label=objective_names[column],
                    **_artist_options(
                        {
                            "marker": _MARKERS[column % len(_MARKERS)][0],
                            "facecolors": "none",
                            "edgecolors": darker_color(item_color(column), 0.75),
                            "s": 10.0 if dense else 30.0,
                            "linewidths": 0.8,
                            "zorder": 2.9,
                        },
                        # Caller Pareto styles apply here too, except the label, the identifier,
                        # and the color mapping of the first objective. Singular aliases take the
                        # plural names of the defaults, so a caller "facecolor" replaces the
                        # default "facecolors" instead of clashing with it.
                        {
                            {
                                "facecolor": "facecolors",
                                "edgecolor": "edgecolors",
                                "linewidth": "linewidths",
                                "size": "s",
                            }.get(key, key): value
                            for key, value in (styles.optimum_candidate or {}).items()
                            if key not in {"label", "gid", "c", "cmap", "norm", "vmin", "vmax"}
                        },
                    ),
                )
            design_axis.set_ylabel("objective")
            if use_design_space_as_axis_limits:
                design_axis.set_xlim(
                    *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
                )
        else:
            design_points = design_axis.scatter(designs[:, 0], designs[:, 1], **design_options)
            design_axis.set_ylabel(design_names[1])
            if use_design_space_as_axis_limits:
                design_axis.set_xlim(
                    *_finite_limits(result.problem.bounds.lower[0], result.problem.bounds.upper[0])
                )
                design_axis.set_ylim(
                    *_finite_limits(result.problem.bounds.lower[1], result.problem.bounds.upper[1])
                )
        design_axis.set_xlabel(design_names[0])
        # Tick labels with the decimals of the tick step, so all labels of an axis align.
        for coordinate_axis in (design_axis.xaxis, design_axis.yaxis):
            coordinate_axis.set_major_formatter(FuncFormatter(_FixedDecimalTicks(coordinate_axis)))
        magnified: tuple[int, float, float] | None = None
        if dimension == 1:
            design_title = f"objectives of the archive designs over {design_names[0]}"
        else:
            design_title = "design space of the archive designs"
            if dimension > 2:
                design_title += (
                    f"\nprojection on {design_names[0]} and {design_names[1]} "
                    f"of {dimension} variables"
                )
            if not use_design_space_as_axis_limits:
                design_title += "\naxis ranges fitted to the designs (not the bounds)"
                # Fitted ranges of different size stretch one axis; the title says how much.
                design_axis.autoscale_view()
                x_span = float(np.ptp(design_axis.get_xlim()))
                y_span = float(np.ptp(design_axis.get_ylim()))
                if x_span > 0.0 and y_span > 0.0 and not 0.25 <= x_span / y_span <= 4.0:
                    # The number follows from the drawn panel, after the layout.
                    magnified = (1 if x_span > y_span else 0, x_span, y_span)
                    wide, narrow = (
                        (design_names[0], design_names[1])
                        if x_span > y_span
                        else (design_names[1], design_names[0])
                    )
                    design_title += f"\n{narrow} axis magnified <ratio> times against {wide}"
        heading: Text | None = None
        if dimension == 1:
            # The legend names the objectives; its heading names the panel.
            _legend_above(design_axis, title=design_title, max_columns=objective_count)
            _secondary_heading(design_axis.get_legend().get_title())
        else:
            heading = _secondary_heading(
                design_axis.set_title(design_title.replace("<ratio>", "0"), loc="center")
            )
        # The colorbar explains the plotted value colors, including a caller colormap; a
        # fixed caller color or an empty archive has no value scale.
        if value_colors and front.size:
            colorbar = _recorded_value_colorbar(
                figure, design_axis, design_points, f"{objective_names[0]} of the archive design"
            )
            # About ten inner steps of 1, 2, or 5, as in DesignOptRs; the end values name the
            # range of the colors.
            colorbar.ax.yaxis.set_major_locator(MaxNLocator(nbins=10, steps=[1, 2, 5, 10]))
            _end_value_ticks(colorbar, low, high)
        for axis in axes:
            _set_grid(axis, show_grid)
        # The design panel draws every archive design; the objective panel omits a mark that a
        # logarithmic axis cannot place. Members in the archive are archive designs.
        _, archive_unplaced = _history_omissions(front[:, 0], front[:, 1], renderer)
        counts = [
            ItemCount.of(
                "archive designs",
                np.zeros(front.shape[0], dtype=bool),
                archive_unplaced,
                shared=True,
            )
        ]
        if show_population:
            outside = members[~on_front] if members.size else np.zeros((0, 2))
            counts.append(
                ItemCount.of(
                    "final members outside the archive",
                    *_history_omissions(outside[:, 0], outside[:, 1], renderer),
                )
            )
        set_omission_note(figure, counts)
    _finish_owned_figure(figure)
    # The heading and the entries are centered over the panel, as the design heading is.
    _center_legends([objective_axis])
    figure.draw_without_rendering()
    legend_title = objective_axis.get_legend().get_title()
    if heading is not None and legend_title.get_text():
        # The two headings start at one height, as in DesignOptRs. The design heading moves up
        # within the band that the taller objective heading and legend already take, so the
        # layout stays.
        rise = legend_title.get_window_extent().y1 - heading.get_window_extent().y1
        if rise > 0.0:
            size, color = heading.get_fontsize(), heading.get_color()
            with _figure_context(True):
                heading = design_axis.set_title(
                    heading.get_text(),
                    loc="center",
                    y=1.0 + rise / design_axis.get_window_extent().height,
                    fontsize=size,
                    color=color,
                )
    if magnified is not None and heading is not None:
        # Screen units per data unit of the narrow axis over those of the wide axis, so the
        # number includes the shape of the drawn panel, not only the ratio of the data spans.
        narrow_axis, x_span, y_span = magnified
        box = design_axis.get_window_extent()
        x_scale, y_scale = box.width / x_span, box.height / y_span
        ratio = y_scale / x_scale if narrow_axis == 1 else x_scale / y_scale
        heading.set_text(design_title.replace("<ratio>", _number(ratio, trailing_zeros=False)))
    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        "multiobjective_results.png",
    )


def _whole_iteration_ticks() -> MaxNLocator:
    """Return the locator of an iteration axis: whole steps of 1, 2, or 5 times a power of ten."""
    return MaxNLocator(nbins=8, steps=[1, 2, 5, 10], integer=True)


def _scalarized_value_ticks(*, integer: bool = False) -> MaxNLocator:
    """Return the locator of a scalarized-view axis: about six ticks at the allowed steps.

    DesignOptRs uses the same count and steps on its scalarized panels, so both show the same
    ticks.
    """
    return tick_locator(SCALARIZED_TICKS, integer=integer)


def _reveal_coincident_lines(axis: Axes) -> None:
    """Draw a history that covers an earlier one dashed with open markers, so both stay visible.

    Normalized objectives often share their end values (1 and 0), and two objectives that change
    in proportion share the whole line. The later line would then hide the earlier one. Values are
    the same as :func:`~designoptpy.point.plotting.base._same_values` decides.

    Parameters
    ----------
    axis : Axes
        Panel whose history lines are drawn; other lines (reference lines) do not count.
    """
    lines = [line for line in axis.get_lines() if not str(line.get_label()).startswith("_")]
    tolerance = _same_value_tolerance(
        axis,
        np.concatenate(
            [np.asarray(line.get_ydata(), dtype=np.float64).reshape(-1) for line in lines]
            or [np.empty(0)]
        ),
    )
    for later_index, later in enumerate(lines):
        later_x = np.asarray(later.get_xdata(), dtype=np.float64)
        later_y = np.asarray(later.get_ydata(), dtype=np.float64)
        for earlier in lines[:later_index]:
            earlier_x = np.asarray(earlier.get_xdata(), dtype=np.float64)
            earlier_y = np.asarray(earlier.get_ydata(), dtype=np.float64)
            if (
                earlier_x.shape == later_x.shape
                and np.array_equal(earlier_x, later_x, equal_nan=True)
                and bool(np.all(_same_values(axis, earlier_y, later_y, tolerance)))
            ):
                later.set_linestyle((0.0, (4.0, 3.0)))
                later.set_markerfacecolor("none")
                break


def _scalarized_iteration_axis(axis: Axes) -> None:
    """Label an iteration axis of the scalarized view and set the tick rule of both axes."""
    _iteration_axis(axis)
    axis.xaxis.set_major_locator(_scalarized_value_ticks(integer=True))
    if axis.get_yscale() == "linear":
        axis.yaxis.set_major_locator(_scalarized_value_ticks())


def _restyle_infeasible_marks(marks: PathCollection | None) -> None:
    """Draw the infeasible-design marks as stroked red crosses on a white halo.

    A stroked cross larger than the feasible circles differs from them by shape also in the
    color-vision-deficiency simulations, where red and green look alike. DesignOptRs draws the
    same mark.

    Parameters
    ----------
    marks : PathCollection | None
        Marks of :func:`designoptpy.point.plotting.base._mark_infeasible_history`, or None.
    """
    if marks is None:
        return
    cross = MarkerStyle("x")
    marks.set_paths([cross.get_path().transformed(cross.get_transform())])
    marks.set_edgecolor(marks.get_facecolor())
    marks.set_facecolor("none")
    marks.set_linewidth(2.0)
    marks.set_sizes(np.full(np.asarray(marks.get_offsets()).shape[0], 60.0))
    marks.set_path_effects([patheffects.withStroke(linewidth=4.0, foreground="white")])


def _two_line_level_label(axis: Axes) -> None:
    """Break the key label "<scalar>, levels at quantiles" of a contour panel into two lines.

    The two lines stay within the height of a short key.

    Parameters
    ----------
    axis : Axes
        Contour panel whose colorbar inset holds the label.
    """
    for child in axis.child_axes:
        label = child.get_ylabel()
        if label.endswith(", levels at quantiles"):
            child.set_ylabel(label.replace(", levels at quantiles", "\nlevels at quantiles"))


def _mid_ramp_swatch(legend: Legend | None, label: str) -> None:
    """Show the legend entry ``label`` of value-colored markers in the middle color of the ramp.

    Without this, the entry shows the color of the first marker, which need not occur elsewhere.

    Parameters
    ----------
    legend : Legend | None
        Legend that holds the entry; None changes nothing.
    label : str
        Text of the entry.
    """
    if legend is None:
        return
    for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=True):
        if text.get_text() == label and isinstance(handle, PathCollection):
            handle.set_array(None)
            handle.set_facecolor(ORDER_COLORMAP(0.5))


def _scalarized_columns(
    rows: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Mask unavailable objective values, then derive the differences and normalized columns.

    Parameters
    ----------
    rows : FloatArray
        Raw objective values, shape (n_designs, n_objectives), one row per recorded design in
        recorded order. Entries are finite or ``+inf``; ``+inf`` marks an unavailable value.

    Returns
    -------
    masked : FloatArray
        Copy of ``rows`` with every ``+inf`` replaced by NaN, same shape.
    differences : FloatArray
        ``masked[-1] - masked``, same shape. A column whose final value is NaN is all NaN.
    normalized : FloatArray
        ``(masked - low) / (high - low)`` per column, same shape, where ``low`` and ``high`` are
        the smallest and largest finite values of the column. Values lie in ``[0, 1]``; a
        constant column maps to zero; NaN stays NaN; a column without a finite value is all NaN.
        No finite column overflows or loses range.
    normalized_differences : FloatArray
        ``normalized[-1] - normalized``, same shape, in ``[-1, 1]`` or NaN.

    Notes
    -----
    The display copy is masked first, so an unavailable final value gives unavailable
    differences instead of infinite ones.

    Scaled normalization: each column is first multiplied by ``2**-e``, where ``e`` is the binary
    exponent of its largest finite magnitude. The scaled values lie in ``(-1, 1)``, so no
    difference overflows. A power-of-two factor changes only the exponent of a float64, so the
    scaling is exact and the quotient keeps its value. Without it, ``high - low`` overflows to
    ``inf`` for a finite range above about ``1.8e308``, and a range below ``tiny`` (the smallest
    positive normal float64, about ``2.2251e-308``) would be divided by the floor instead of by
    itself, so the column would not reach 1. After the scaling, a nonzero range is at least
    ``2**-53`` (about ``1.1e-16``), so the floor ``tiny`` acts only on a constant column, where it
    keeps the division defined. A scaled value below the normal range has an absolute rounding
    error below ``2**-1074``, which is negligible against that range.
    """
    masked = np.where(np.isposinf(rows), np.nan, rows)
    normalized = np.full_like(masked, np.nan)
    floor = float(np.finfo(np.float64).tiny)
    for column in range(masked.shape[1]):
        values = masked[:, column]
        finite = values[np.isfinite(values)]
        if finite.size:
            # Exact power-of-two scaling into (-1, 1), so no difference below overflows.
            exponent = int(np.frexp(float(np.max(np.abs(finite))))[1])
            scaled = np.ldexp(values, -exponent)
            scaled_finite = np.ldexp(finite, -exponent)
            low, high = float(np.min(scaled_finite)), float(np.max(scaled_finite))
            normalized[:, column] = (scaled - low) / max(high - low, floor)
    return masked, masked[-1] - masked, normalized, normalized[-1] - normalized


def _note_final_stack(
    axis: Axes, points: FloatArray, shown: np.ndarray, marks: PathCollection
) -> Annotation | None:
    """Count the earlier records that the final marker of a pair panel hides, in a note.

    A converged run records its last designs at almost one point, under the final marker. A
    record whose center lies within one marker diameter of the final design on the page overlaps
    its marker. A note with a leader then states the count, ``"final + 3 earlier records here"``,
    as the stack counts of the population stage views do. Call it when the styled layout is final.

    Parameters
    ----------
    axis : Axes
        Pair panel with its final position on the page.
    points : FloatArray
        Projected recorded designs, shape (n_designs, 2), in recorded order.
    shown : np.ndarray
        Boolean mask, shape (n_designs,), of the drawn designs.
    marks : PathCollection
        Colored markers of the drawn designs; the size of the final marker gives its diameter.

    Returns
    -------
    Annotation | None
        The note (identifier :data:`SCALARIZED_STACK_GID`), or None when the final design is not
        drawn or no earlier record overlaps its marker.
    """
    figure = axis.get_figure(root=True)
    if figure is None or not shown[-1]:
        return None
    # The drawn designs on the page; the final design is the last one. A collection repeats its
    # sizes over its markers, so one size or one size per marker both give the final size.
    page = axis.transData.transform(points[shown])
    sizes = marks.get_sizes()
    diameter = float(np.sqrt(sizes[(page.shape[0] - 1) % sizes.size])) * figure.dpi / 72.0
    count = int(np.count_nonzero(np.hypot(*(page[:-1] - page[-1]).T) < diameter))
    if count == 0:
        return None
    note = axis.annotate(
        f"final + {count} earlier record{'s' if count > 1 else ''} here",
        xy=(float(points[-1, 0]), float(points[-1, 1])),
        xytext=(0.0, 0.0),
        textcoords="offset points",
        fontsize=text_size("note"),
        color=NEUTRAL_COLOR,
        # A white text halo, not a box; the leader stops at the edge of the final diamond. The
        # leader takes the note color at twice the grid width: a light grey line parallel to an
        # axis would read as a grid line.
        path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")],
        arrowprops={
            "arrowstyle": "-",
            "color": NEUTRAL_COLOR,
            "linewidth": 2.0 * GRID_WIDTH,
            "shrinkA": 1.0,
            "shrinkB": 5.0,
        },
        zorder=5.0,
        annotation_clip=False,
        gid=SCALARIZED_STACK_GID,
    )
    note.set_in_layout(False)
    # The note takes the nearest free position: the recorded markers are marks to avoid, and the
    # path line is covered only when no position is free of it.
    _place_labels(
        [note],
        _Obstacles(
            marks=_marker_circles(axis, marks),
            rings=np.empty((0, 3)),
            lines=np.empty((0, 2)),
            soft=_line_samples(page),
        ),
        (10.0, 18.0, 28.0, 40.0, 55.0),
    )
    return note


@_close_new_figures_on_error
def plot_point_scalarized_objective_results(
    result: OptimizationResult,
    *,
    base_objectives: ArrayLike | None = None,
    objective_value_names: tuple[str, ...] | None = None,
    line_type: HistoryRenderer = "line",
    fit_objective_axis_limits: bool = False,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot the raw objective columns of a scalarized run along its recorded path.

    The figure shows each raw column over the recorded designs: the initial design, then each
    retained record (see the module docstring for the reason). A display copy replaces each
    unavailable (``+inf``) value with NaN, so every panel shows it as a gap and not as a large
    number. All checks run before the figure exists; the callback evaluation, when there is one,
    runs once.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result whose ``point_history`` and ``objective_history`` (the recorded scalar of
        each design) are drawn. Without ``base_objectives``, its problem objective must return
        two or more columns.
    base_objectives : ArrayLike | None
        Raw objective rows, shape ``(len(result.history) + 1, n_objectives)`` with
        ``n_objectives >= 2``: one row per recorded design, in the order of ``point_history``.
        Entries are finite with a magnitude of at most :data:`SCALARIZED_MAGNITUDE_LIMIT`, or
        ``+inf`` (unavailable). None evaluates ``result.problem.objective`` once on all recorded
        designs; its rows have the same domain. A caller whose records all hold ``evaluation``
        can stack ``evaluation.base_objectives``, with one evaluation of the initial design in
        front, and pass them here.
    objective_value_names : tuple[str, ...] | None
        One label per objective column, also when the tuple is empty. None gives ``$f_{1}$``,
        ``$f_{2}$``, and so on.
    line_type : HistoryRenderer
        Renderer of the history panels: ``"line"``, ``"stairs"``, ``"stem"``, ``"semilogx"``,
        ``"semilogy"``, or ``"loglog"`` (choice-name rule of :mod:`designoptpy.core.choices`).
    fit_objective_axis_limits : bool
        True sets every axis that shows objective ``i`` (the y axis of its history, and the x or
        y axis of its projections) to the range of the finite values of column ``i``, widened
        when constant, or ``(0, 1)`` when the column has no finite value. False lets Matplotlib
        choose the limits.
    style_options : ProgressStyleOptions | None
        ``objective_line`` styles the history lines, ``optimum_candidate`` the projection
        markers, and ``path`` the projection path line. The view uses no other field.
    plot_options : PlotOptions | None
        Styling and export of the figure. A folder ``save_path`` receives
        ``scalarized_objective_results.png``.

    Returns
    -------
    PlotResult
        Figure of ``max(n_objectives, 2)`` columns in row groups; each group starts a new row.
        The axes are, in order: the ``n_objectives`` history panels, the pair panels, the
        scalar panel when the pair rows have a free cell, the ``n_objectives`` difference
        panels, the normalized panel, and the normalized-difference panel. Colorbar axes are not
        included.
        An omission note below the panels counts the records that a panel leaves out
        (:func:`~designoptpy.core.plotting.figures.set_omission_note`).

        - History row: raw objective ``i`` against the iteration (artist identifier
          ``"scalarized-objective-history"``).
        - Pair rows, one panel per pair ``i < j``: the recorded designs at ``(f_i, f_j)``,
          colored by their recorded scalar, over a thin line in recorded order with the start
          (open circle) and final (open diamond) markers under the colored marker of their design
          (identifier ``"scalarized-objective-projection"``). One colorbar right of the pair rows
          names the scalar: "recorded merit" for a merit with constraint terms, otherwise
          "recorded scalar objective"; :func:`_recorded_value_scale` gives its scale. A design
          whose recorded scalar is not finite is not drawn there, and an undrawn start or final
          design gets no end marker and no legend entry. Without any finite scalar, the
          projections draw no markers and the figure has no colorbar. When earlier records lie
          within one marker diameter of the final design on the page, a note with a leader
          counts them: ``"final + 3 earlier records here"`` (``"scalarized-final-stack"``).
          The first free cell of the pair rows shows the recorded scalar against the iteration,
          in the same colors (``"scalarized-scalar-history"``).
        - Difference row: ``f_i(final) - f_i`` per objective with a dotted zero line
          (identifier ``"scalarized-difference"``). A panel whose final value is unavailable
          draws no curve and says "final value unavailable".
        - Last row: the normalized values of all objectives, y range ``[-0.05, 1.05]``
          (``"scalarized-normalized"``), with :data:`NORMALIZED_OBJECTIVES_NOTE` above the
          legend, and the normalized final minus current values with a
          dotted zero line (``"scalarized-normalized-difference"``); a column whose final value
          is unavailable draws no curve there. A line that covers an earlier line of its panel is
          dashed with open markers, so both stay visible.

    Raises
    ------
    TypeError
        ``result`` is a ``MultiobjectiveOptimizationResult``, or ``fit_objective_axis_limits``
        is not a boolean.
    ValueError
        ``line_type`` is not a listed renderer; ``base_objectives`` has another shape; the
        objective callback returns another row count; there are fewer than two objective
        columns; an objective value is NaN or ``-inf``; a finite objective value exceeds
        :data:`SCALARIZED_MAGNITUDE_LIMIT` in magnitude; or the name count, also of an empty
        tuple, does not match the columns.

    See Also
    --------
    plot_point_multiobjective_optimization_results : Pareto archive of a multiobjective run.
    """
    # A caller without static types can pass a Pareto result; name the view that draws it.
    if isinstance(cast(object, result), MultiobjectiveOptimizationResult):
        raise TypeError(
            "use plot_point_multiobjective_optimization_results for a Pareto archive result."
        )
    renderer = _history_renderer(line_type)
    if not isinstance(fit_objective_axis_limits, bool):
        raise TypeError("fit_objective_axis_limits must be a boolean.")
    styles = style_options or ProgressStyleOptions()
    designs = result.point_history
    design_count = designs.shape[0]
    if base_objectives is not None:
        rows = as_float_array(base_objectives, name="base_objectives")
        if rows.ndim != 2 or rows.shape[0] != design_count or rows.shape[1] < 2:
            raise ValueError(
                "base_objectives must have one row per recorded design and at least two columns."
            )
    else:
        # One callback call on every recorded design; it is outside the completed solver counts.
        rows = as_float_array(result.problem.objective(designs), name="objective")
        if rows.ndim == 1:
            rows = rows.reshape(-1, 1)
        if rows.ndim != 2 or rows.shape[0] != design_count:
            raise ValueError("objective must return one row per recorded design.")
    objective_count = rows.shape[1]
    if objective_count < 2:
        raise ValueError("scalarized objective views require at least two objective columns.")
    if np.any(np.isnan(rows) | np.isneginf(rows)):
        raise ValueError("base objectives must not contain NaN or negative infinity.")
    finite_rows = rows[np.isfinite(rows)]
    if finite_rows.size and float(np.max(np.abs(finite_rows))) > SCALARIZED_MAGNITUDE_LIMIT:
        raise ValueError("finite base objectives must not exceed 1e307 in magnitude.")
    names = (
        objective_value_names
        if objective_value_names is not None
        else tuple(f"$f_{{{index + 1}}}$" for index in range(objective_count))
    )
    if len(names) != objective_count:
        raise ValueError("objective_value_names must match the objective count.")

    masked, differences, normalized, normalized_differences = _scalarized_columns(rows)
    iterations = np.asarray([0, *(item.iteration for item in result.history)], dtype=np.float64)
    scalars = np.asarray(result.objective_history, dtype=np.float64)
    finite_scalars = np.isfinite(scalars)
    # One color scale for every projection, so a color means the same scalar in each panel.
    scale = _recorded_value_scale(scalars)
    fitted_limits: list[tuple[float, float]] = []
    for column in range(objective_count):
        finite = masked[:, column][np.isfinite(masked[:, column])]
        fitted_limits.append(
            _finite_limits(float(np.min(finite)), float(np.max(finite)))
            if finite.size
            else (0.0, 1.0)
        )
    dense = design_count > DENSE_POINTS
    show_grid = True if plot_options is None else plot_options.show_grid
    columns = max(objective_count, 2)
    # Each pair once: the swapped panel would show the same designs mirrored.
    pairs = list(combinations(range(objective_count), 2))
    pair_rows = -(-len(pairs) // columns)
    row_count = pair_rows + 3

    with _figure_context(True):
        # The columns share the full print width; more rows make the figure taller, up to
        # sqrt(2) widths.
        width = COLUMN_LAYOUTS["full"].width
        figure = plt.figure(
            figsize=nearest_shape_size(width, min(width / columns * row_count, ISO_RATIO * width))
        )
        # The colorbar of the projections has a narrow grid column of its own, so it does not
        # narrow the panels of its column in every row.
        grid = figure.add_gridspec(
            row_count, columns + 1, width_ratios=(*([1.0] * columns), SCALARIZED_KEY_WIDTH)
        )
        history_axes: list[Axes] = []
        for column in range(objective_count):
            axis = figure.add_subplot(grid[0, column])
            history_axes.append(axis)
            _plot_variable_histories(
                axis,
                iterations,
                masked[:, [column]],
                (names[column],),
                line_type=renderer,
                options=_artist_options(
                    {"gid": "scalarized-objective-history"}, styles.objective_line
                ),
                variables=(column,),
            )
            axis.set_ylabel(names[column])
            _scalarized_iteration_axis(axis)
            if fit_objective_axis_limits:
                axis.set_ylim(*fitted_limits[column])
            _set_grid(axis, show_grid)
        projection_axes: list[Axes] = []
        mappable: PathCollection | None = None
        # The pair points, drawn mask, and markers of each panel, for the final-stack notes.
        stacks: list[tuple[Axes, FloatArray, np.ndarray, PathCollection]] = []
        for index, (first, second) in enumerate(pairs):
            axis = figure.add_subplot(grid[1 + index // columns, index % columns])
            projection_axes.append(axis)
            points = np.column_stack((masked[:, first], masked[:, second]))
            # A design is drawn only with a finite scalar and two available values.
            shown = finite_scalars & np.all(np.isfinite(points), axis=1)
            line, start, final = _draw_design_path(
                axis,
                points,
                path_options=_artist_options(
                    {
                        "color": PHASE_COLOR,
                        "linewidth": 0.8,
                        "marker": "None",
                        "zorder": 2.0,
                    },
                    styles.path,
                ),
                label="recorded order",
            )
            # The start and final markers follow the same rule, so each one marks a drawn
            # design; an undrawn end loses its marker and its legend entry. They lie under the
            # colored markers, so the scalar color of their design stays visible inside them.
            handles: list[Artist] = [line]
            for drawn, marker in ((shown[0], start), (shown[-1], final)):
                if drawn:
                    marker.set_zorder(3.0)
                    handles.append(marker)
                else:
                    marker.remove()
            if scale is not None:
                scatter = axis.scatter(
                    points[shown, 0],
                    points[shown, 1],
                    **_artist_options(
                        {
                            "c": scalars[shown],
                            "cmap": ORDER_COLORMAP,
                            "norm": scale.norm,
                            "s": 10.0 if dense else 26.0,
                            "edgecolors": ORDER_EDGE_COLOR,
                            "linewidths": 0.5,
                            "zorder": 3.2,
                            "gid": "scalarized-objective-projection",
                            "label": "recorded design",
                        },
                        styles.optimum_candidate,
                    ),
                )
                mappable = scatter if mappable is None else mappable
                handles.insert(1, scatter)
                stacks.append((axis, points, shown, scatter))
            axis.set_xlabel(names[first])
            axis.set_ylabel(names[second])
            for coordinate_axis in (axis.xaxis, axis.yaxis):
                coordinate_axis.set_major_locator(_scalarized_value_ticks())
            if fit_objective_axis_limits:
                axis.set_xlim(*fitted_limits[first])
                axis.set_ylim(*fitted_limits[second])
            # The first projection explains its symbols; the others repeat them. Its legend
            # stays out of the layout, so a legend wider than the panel does not widen the column.
            if index == 0:
                _place_legend_in_column(axis, 0.0)
                _legend_above(axis, handles, max_columns=2, width_factor=1.6)
                if scale is not None:
                    _mid_ramp_swatch(axis.get_legend(), "recorded design")
            _set_grid(axis, show_grid)
        scalar_label = (
            "recorded merit" if _scalar_name(result) == "merit" else "recorded scalar objective"
        )
        scalar_axes: list[Axes] = []
        if scale is not None and len(pairs) < pair_rows * columns:
            # The first free cell of the projection rows shows the recorded scalar against the
            # iteration, in the colors of the projections, so the colorbar beside it reads with
            # a panel that uses it and the row has no empty cell.
            cell = len(pairs)
            scalar_axis = figure.add_subplot(grid[1 + cell // columns, cell % columns])
            scalar_axes.append(scalar_axis)
            scalar_axis.plot(
                iterations[finite_scalars],
                scalars[finite_scalars],
                color=PHASE_COLOR,
                linewidth=0.8,
                zorder=2.0,
            )
            scalar_axis.scatter(
                iterations[finite_scalars],
                scalars[finite_scalars],
                c=scalars[finite_scalars],
                cmap=ORDER_COLORMAP,
                norm=scale.norm,
                s=10.0 if dense else 26.0,
                edgecolors=ORDER_EDGE_COLOR,
                linewidths=0.5,
                zorder=3.0,
                gid="scalarized-scalar-history",
            )
            if isinstance(scale.norm, LogNorm):
                _set_log_scale(scalar_axis)
            scalar_axis.set_ylabel(scalar_label)
            _scalarized_iteration_axis(scalar_axis)
            _set_grid(scalar_axis, show_grid)
        if mappable is not None and scale is not None:
            _shared_value_colorbar(
                figure,
                [*projection_axes, *scalar_axes],
                mappable,
                scalar_label,
                scale,
                cax=figure.add_subplot(grid[1 : 1 + pair_rows, columns]),
            )

        difference_axes: list[Axes] = []
        for column in range(objective_count):
            axis = figure.add_subplot(grid[1 + pair_rows, column])
            difference_axes.append(axis)
            if np.isfinite(masked[-1, column]):
                _plot_variable_histories(
                    axis,
                    iterations,
                    differences[:, [column]],
                    (names[column],),
                    line_type=renderer,
                    options=_artist_options(
                        {"gid": "scalarized-difference"}, styles.objective_line
                    ),
                    variables=(column,),
                )
                axis.axhline(0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1.0)
            else:
                # Without a final value, final minus current is unavailable, not zero.
                axis.set_xlim(*_finite_limits(float(iterations[0]), float(iterations[-1])))
                axis.text(
                    0.5,
                    0.5,
                    "final value unavailable",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    color=NEUTRAL_COLOR,
                )
            axis.set_ylabel(f"final minus current {names[column]}")
            _scalarized_iteration_axis(axis)
            _set_grid(axis, show_grid)

        normalized_axis = figure.add_subplot(grid[2 + pair_rows, 0])
        _plot_variable_histories(
            normalized_axis,
            iterations,
            normalized,
            names,
            line_type=renderer,
            options=_artist_options({"gid": "scalarized-normalized"}, styles.objective_line),
        )
        _reveal_coincident_lines(normalized_axis)
        # A margin below zero keeps the markers at zero whole.
        normalized_axis.set_ylim(-0.05, 1.05)
        normalized_axis.set_ylabel("normalized objective")
        _place_legend_in_column(normalized_axis, 0.0)
        # The note names the reference range of both normalized panels.
        normalized_legend = _legend_above(
            normalized_axis,
            title=NORMALIZED_OBJECTIVES_NOTE,
            max_columns=4,
            heading=False,
            width_factor=1.6,
        )
        if normalized_legend is not None:
            _secondary_heading(normalized_legend.get_title())
        normalized_difference_axis = figure.add_subplot(grid[2 + pair_rows, 1])
        available = [int(column) for column in np.flatnonzero(np.isfinite(masked[-1]))]
        if available:
            _plot_variable_histories(
                normalized_difference_axis,
                iterations,
                normalized_differences[:, available],
                tuple(names[column] for column in available),
                line_type=renderer,
                options=_artist_options(
                    {"gid": "scalarized-normalized-difference"}, styles.objective_line
                ),
                variables=available,
            )
            _reveal_coincident_lines(normalized_difference_axis)
        normalized_difference_axis.axhline(
            0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1.0
        )
        normalized_difference_axis.set_ylabel("final minus current, normalized")
        for axis in (normalized_axis, normalized_difference_axis):
            _scalarized_iteration_axis(axis)
            _set_grid(axis, show_grid)
        # Narrower gaps between the columns leave the panels wider.
        engine = figure.get_layout_engine()
        if isinstance(engine, ConstrainedLayoutEngine):
            engine.set(w_pad=SCALARIZED_COLUMN_PAD)
        # A record counts once in the omission note, as omitted when one panel leaves it out. A
        # difference panel without a final value states that instead, so it adds no omission.
        missing = np.zeros(iterations.size, dtype=bool)
        unplaced = np.zeros(iterations.size, dtype=bool)
        for values in (
            masked,
            differences[:, available],
            normalized,
            normalized_differences[:, available],
        ):
            nonfinite, nonpositive = _history_omissions(iterations, values, renderer)
            missing |= nonfinite
            unplaced |= nonpositive
        if pairs:
            # A projection draws a design only with a finite scalar.
            missing |= ~finite_scalars
        set_omission_note(figure, [ItemCount.of("records", missing, unplaced, shared=True)])
        axes = (
            *history_axes,
            *projection_axes,
            *scalar_axes,
            *difference_axes,
            normalized_axis,
            normalized_difference_axis,
        )
    _finish_owned_figure(figure)
    _center_legends([projection_axes[0], normalized_axis])

    def note_final_stacks() -> None:
        """Add the final-stack notes to the styled figure, before it is saved."""
        # The marker overlap is measured on the page, so the notes wait for the plot options
        # (limits, fonts) and the layout that follows them.
        figure.draw_without_rendering()
        with _figure_context(True):
            for stack in stacks:
                _note_final_stack(*stack)

    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        "scalarized_objective_results.png",
        before_saving=note_final_stacks,
    )
