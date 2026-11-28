# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw result dashboards, objective contours, Pareto fronts, and scalarized objective views.

Dashboards combine recorded designs and objective values with optional callback evaluations.
Display limits and normalization can use observed data when problem bounds are infinite.
Pareto plots show designs whose objective vectors are not dominated by other archived designs.
Scalarized objective views show the raw objective columns of a run that optimized one scalar
built from several objectives.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.plotting.style import (
    NEUTRAL_COLOR,
    PHASE_COLOR,
    darker_color,
    figure_size,
    item_color,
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
    _history_renderer,
    _iteration_axis,
    _landscape_batches,
    _landscape_settings,
    _LandscapeKeywords,
    _legend_above,
    _mark_infeasible_history,
    _number,
    _objective_grid,
    _plot_history,
    _plot_objective,
    _plot_objective_contour,
    _plot_objective_history,
    _plot_variable_histories,
    _scalar_name,
    _set_design_axis_limits,
    _set_grid,
    _target_axes,
    _tick_number,
    _unavailable_symbols,
    _variable_names,
)

SURFACE_COLORMAP = LinearSegmentedColormap.from_list("designopt_surface", ["#E8EDF2", "#3F5368"])
"""Single-hue slate map of a three-dimensional objective surface: light is low, dark is high."""

ARROW_GID = "summary-gradient-arrow"
"""Identifier of the schematic gradient arrow on the contour panel of the result dashboard."""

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
    field to :func:`designoptpy.point.differentiation.finite_difference_gradient`, together with
    the plotted grid box as the bounds, so every probe design stays inside the drawn slice.

    Attributes
    ----------
    relative_step : float | FloatArray
        Positive finite relative step, one scalar or one value per design variable; default
        ``cbrt(eps)`` (:data:`~designoptpy.point.differentiation.DEFAULT_GRADIENT_STEP`, about
        ``6.06e-6``), where eps is the float64 machine epsilon. Coordinate ``i`` starts with the
        step ``relative_step[i] * max(abs(x_i), typical_x[i])``.
    typical_x : float | FloatArray
        Positive finite typical magnitude of the design coordinates, one scalar or one value per
        design variable; default ``1.0``. It sets the step scale where ``abs(x_i)`` is smaller.
    stencil : {"three-point", "two-point"}
        First-derivative stencil; default ``"three-point"``. ``"two-point"`` uses the one-sided
        difference ``(f(x + h e_i) - f(x)) / h``, or ``(f(x) - f(x - h e_i)) / h`` for a
        coordinate without room above, with one probe per coordinate instead of two. Tradeoff:
        the truncation error grows from ``O(h**2)`` to ``O(h)``. Its matching step is
        :data:`~designoptpy.point.differentiation.TWO_POINT_GRADIENT_STEP`, ``sqrt(eps)``, with
        a relative error near ``1e-8`` instead of about ``4e-11`` for the three-point stencil at
        ``cbrt(eps)``; with the default step ``cbrt(eps)`` the two-point error is near ``6e-6``.
    batched : bool
        False (default) calls the plotted scalar once per design: once at the arrow origin and
        once per probe. True sends all these designs to it in one call, as rows of one matrix.
        The arrow is the same for a callback that treats its rows independently.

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
        """Validate the steps, the typical magnitudes, the stencil, and the batch switch.

        The method has no explicit inputs. It reads the initialized fields documented on
        :class:`ReferenceGradientOptions`.

        Returns
        -------
        None
            The method validates and initializes this record in place. It stores a scalar
            control as ``float`` and a vector control as a read-only float64 array.

        Raises
        ------
        TypeError
            If ``batched`` is not a boolean.
        ValueError
            If ``relative_step`` or ``typical_x`` is Boolean, complex, empty, multi-axis, not
            finite, or not positive, or if ``stencil`` is not a listed name.
        """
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
    """Plot design-variable and objective histories for any optimizer result.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result providing ``point_history`` and ``objective_history``;
        its problem supplies bounds and the objective for an optional contour.
    variable_names : tuple[str, ...] | None
        Optional labels for design variables. The default labels are ``$x_{1}$``,
        ``$x_{2}$``, and so on.
    show_contour : bool
        Whether to draw the objective contour background. Missing bounds use
        finite display limits derived from the recorded trajectory.

    Returns
    -------
    PlotResult
        Figure with design-variable and objective-history axes and, for a
        two-variable problem when requested, a contour/path axis.

    Notes
    -----
    This is the quick summary view. ``plot_point_optimization_results`` draws the full dashboard.
    The plot uses retained iteration numbers for the design and objective histories. The
    objective panel adds a dotted line at the final value; a positive objective history that
    spans more than two decades uses a logarithmic axis. For a two-variable result, the optional
    third panel evaluates a 100-by-100 objective grid (within the default cap
    ``DEFAULT_MAX_LANDSCAPE_EVALUATIONS``). Unavailable (``+inf``) values are left out and
    hatched in grey ("objective unavailable"); NaN, ``-inf``, or a grid without a finite value
    raises ``ValueError``. It draws 12 contour levels at value
    quantiles over a light field, shades the region where an inequality constraint is
    violated, draws each constraint's zero contour, and overlays the recorded path from its
    start (open circle) to its final design (diamond). Backgrounds prefer the saved
    ``result.merit_function`` and otherwise evaluate the problem objective. A merit value
    combines objectives into one scalar and applies the saved constraint penalty policy. See
    :class:`~designoptpy.point.results.OptimizationResult` for the ``evaluation_options`` contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    The constraint boundaries use one constraint evaluation of the grid; with a merit background,
    it is the evaluation of the merit batch. Each constraint callback runs once per grid row.
    """

    dimension = result.problem.bounds.dimension
    if variable_names is not None and len(variable_names) != dimension:
        raise ValueError("variable_names must match the problem dimension.")
    names = _variable_names(dimension, variable_names)
    panel_count = 3 if dimension == 2 and show_contour else 2
    history = result.point_history
    iterations = np.asarray([0, *(item.iteration for item in result.history)])
    with _figure_context(True):
        figure, axes_array = plt.subplots(1, panel_count, figsize=(4.4 * panel_count, 4.3))
        axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
        _plot_variable_histories(axes[0], iterations, history, names)
        axes[0].set_ylabel("design variable")
        _iteration_axis(axes[0])
        _legend_above(axes[0])
        _plot_objective_history(axes[1], iterations, result.objective_history, label="objective")
        _mark_infeasible_history(axes[1], result)
        _legend_above(axes[1])
        if panel_count == 3:
            axis = axes[2]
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
            _plot_objective_contour(axis, x_grid, y_grid, values, levels=12, options=None)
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
            _legend_above(
                axis,
                [*path_artists, *symbols, *_unavailable_symbols((axis,))],
                title=f"background: {_scalar_name(result)}",
                heading=False,
            )
    _finish_owned_figure(figure)
    return PlotResult(figure=figure, axes=axes)


@_close_new_figures_on_error
def plot_point_optimization_results(
    result: OptimizationResult,
    *,
    design_variable_names: tuple[str, ...] | None = None,
    show_contour: bool = True,
    show_surface: bool = True,
    show_surface_scatter: bool = False,
    show_constraints: bool = True,
    constraint_function: Callable[[np.ndarray], object] | None = None,
    contour_levels: int | Sequence[float] = 10,
    contour_resolution: int = 100,
    contour_use_design_space_limits: bool = True,
    max_landscape_evaluations: int | None = DEFAULT_MAX_LANDSCAPE_EVALUATIONS,
    landscape_batch_size: int | None = None,
    landscape_grid: LandscapeGrid | None = None,
    use_design_space_as_axis_limits: bool = True,
    line_type: HistoryRenderer = "line",
    subplot_structure: Literal["horizontal", "vertical", "grid"] = "grid",
    gradient_arrow_scale: float = 0.25,
    gradient_policy: Literal["retained", "reference", "none"] = "reference",
    gradient_options: ReferenceGradientOptions | None = None,
    make_individual_design_variable_plots: bool = False,
    make_normalized_design_variable_plots: bool = False,
    pairwise_projections: bool = False,
    selected_pairs: Sequence[tuple[int, int]] | None = None,
    maximum_history_ticks: int | None = None,
    style_options: ProgressStyleOptions | None = None,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Draw a dashboard of scalar optimization histories and optional spatial views.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result providing design/objective histories, problem bounds,
        objective callback, and optional nonlinear constraints.
    design_variable_names : tuple[str, ...] | None
        Labels for the plotted design coordinates. The default labels are ``$x_{1}$``,
        ``$x_{2}$``, and so on.
    show_contour : bool
        Whether to draw the objective contour background.
    show_surface : bool
        Add a three-dimensional objective surface for a two-variable problem.
    show_surface_scatter : bool
        Overlay sampled objective-history points on the surface panel.
    show_constraints : bool
        Draw zero-level constraint boundaries on the two-dimensional contour panel, and shade
        the region where an inequality constraint is violated.
    constraint_function : Callable[[np.ndarray], object] | None
        Callback returning inequalities or an ``(inequality, equality)`` pair. If omitted, the plot
        uses the problem constraints.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order. The colorbar says "levels at
        quantiles" only when the quantile rule set the levels. A constant field, or a field
        whose rounded quantiles leave fewer than two levels, leaves the choice to Matplotlib,
        and the colorbar then names only the scalar.
    contour_resolution : int
        Number of grid samples per plotted design dimension, at least two. The landscape costs
        ``contour_resolution**2`` callback rows. A ``landscape_grid`` replaces it.
    contour_use_design_space_limits : bool
        Evaluate contours over finite problem bounds instead of history limits.
        Missing bounds use the recorded trajectory with five percent padding;
        constant trajectories receive a small finite fallback span. A ``landscape_grid``
        replaces it.
    max_landscape_evaluations : int | None
        Largest number of landscape grid points, nonnegative, checked before any callback:
        ``contour_resolution**2``, or the points of ``landscape_grid``. Default 1,000,000;
        None removes the cap.
    landscape_batch_size : int | None
        Largest number of grid rows per callback call (objective, merit, and constraint
        callbacks, also ``constraint_function``), positive. Rows are evaluated in consecutive
        blocks; the values do not depend on the block size. None (the default) evaluates the
        grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` from :func:`objective_landscape`, drawn
        instead of evaluating the objective. The contour and the surface need its ``values``.
        Constraint boundaries are still evaluated on its points. None (the default) evaluates
        the grid.
    use_design_space_as_axis_limits : bool
        Use finite problem bounds to set axis limits, substituting finite
        trajectory extents for missing bounds without changing the problem.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    subplot_structure : Literal['horizontal', 'vertical', 'grid']
        Arrange panels in a row, column, or two-column grid (the default). All panels share
        one figure. The grid keeps every panel readable at one-page width; a row of four or
        more panels shrinks the equal-scale design slice.
    gradient_arrow_scale : float
        Finite nonnegative scale of the schematic gradient arrow on the contour panel; default
        0.25. The plot normalizes the gradient, then stretches each component by its coordinate
        grid span and this scale. The origin depends on ``gradient_policy``. Zero computes no
        gradient: the reference arrow then has zero length, and the retained policy draws none.
    gradient_policy : {"reference", "retained", "none"}
        Source of the arrow on the contour panel of a two-variable result (exact spelling).
        ``"reference"`` (default) differentiates the plotted scalar by finite differences at
        the start design, clipped to the grid, only when ``show_contour`` is True. Its legend
        reads "gradient at the start (ascent, schematic)". ``"retained"`` draws the first
        saved gradient of a ``GradientIteration`` record whose two entries are finite and
        nonzero and whose ``starting_point`` is finite and inside the grid box (bounds
        included). Its legend reads "retained gradient, iteration <k> (ascent, schematic)".
        It makes no callback, so it also draws on a constraint-only panel; without such a
        record it draws no arrow. ``"none"`` draws no arrow and makes no derivative call.
    gradient_options : ReferenceGradientOptions | None
        Finite-difference controls of the reference arrow; None uses the defaults of
        :class:`ReferenceGradientOptions`. Only ``gradient_policy="reference"`` accepts them.
    make_individual_design_variable_plots : bool
        Add value and final-value difference panels for each design variable. The difference
        panels share one y scale.
    make_normalized_design_variable_plots : bool
        Add combined normalized-value and normalized-error panels. Coordinates
        with two finite bounds use the bound interval. Other coordinates use
        their observed history range, identified in the legend. Fixed bounds
        and constant unbounded histories map to zero.
    pairwise_projections : bool
        False (default) draws no pairwise panel. True adds one projection panel per coordinate
        pair after the per-variable panels and before the contour panel. A panel draws the
        recorded path with its start and final markers and every recorded design colored by
        its recorded objective value (``result.objective_history``), with a colorbar named
        "recorded objective" or "recorded merit". It has no background field. The axes have the
        identifier ``"pairwise-<first>-<second>"`` and the markers ``"pairwise-projection"``;
        a design whose recorded value is not finite is not drawn there. It needs at least two
        design variables.
    selected_pairs : Sequence[tuple[int, int]] | None
        Zero-based (first index is 0) ``(x_index, y_index)`` coordinate pairs of the pairwise
        panels, drawn in the given order and orientation; a repeated pair draws a repeated
        panel. None (default) draws every pair ``(i, j)`` with ``i < j``. It requires
        ``pairwise_projections=True`` and at least one pair of two distinct valid indices.
    maximum_history_ticks : int | None
        None (default) keeps at most six automatic whole-number ticks on every iteration axis.
        An integer ``m >= 2`` places the ticks at retained iteration coordinates: all of them
        when there are at most ``m``, otherwise ``m`` evenly spread ones that keep the first
        and the last. A cap at least the retained count labels every retained coordinate.
    style_options : ProgressStyleOptions | None
        Per-artist overrides for paths, points, gradients, populations, and contours. The
        pairwise panels use ``path`` for the path line and ``optimum_candidate`` for the
        recorded-design markers.
    plot_options : PlotOptions | None
        Finalization controls for grid visibility, title, size, saving, and closing.

    Returns
    -------
    PlotResult
        Dashboard figure and all generated data axes, in panel order. Colorbar axes are not
        included.

    Raises
    ------
    TypeError
        If ``gradient_options`` is not a ``ReferenceGradientOptions`` record,
        ``pairwise_projections`` is not a boolean, ``maximum_history_ticks`` is a Boolean or
        not an integer, ``contour_resolution`` is not an integer, or another landscape keyword
        has the wrong type.
    ValueError
        If ``gradient_arrow_scale`` is negative or not finite; ``gradient_policy``,
        ``line_type``, or ``subplot_structure`` is not a listed name; ``gradient_options``
        comes without the reference policy; ``selected_pairs`` comes without
        ``pairwise_projections``, is empty, or holds a pair that is not two distinct valid
        zero-based indices; ``pairwise_projections`` has fewer than two design variables;
        ``maximum_history_ticks`` is below two; ``design_variable_names`` has another length;
        ``contour_resolution`` is below two; another option is outside its domain; the
        landscape needs more points than ``max_landscape_evaluations``; ``landscape_grid``
        describes other coordinates than ``(0, 1)`` or lacks the values that the contour or the
        surface needs; or a callback returns an invalid grid value, including a landscape value
        that is NaN or ``-inf``, or a landscape without a finite value.

    Notes
    -----
    The objective panel shows the objective history and a dotted line at its final value; a
    positive history that spans more than two decades uses a logarithmic axis. History error
    curves use the final recorded value minus each earlier value. These errors describe change
    relative to the final design, not error relative to a known optimum. Normalize
    finite-bound coordinates by their bound interval and other coordinates by their observed range.
    Fixed intervals and constant histories map to zero. Contour and surface grids respect actual
    bounds even when display limits include padding. The contour panel draws the objective as a
    light field with contour lines and a colorbar. Backgrounds prefer the saved
    ``result.merit_function`` and otherwise evaluate the problem objective. A merit value combines
    objectives into one scalar and applies the saved constraint penalty policy; the colorbar then
    names the merit. See
    :class:`~designoptpy.point.results.OptimizationResult` for the ``evaluation_options`` contract.
    Recorded scalar histories follow the method's evaluation policy at the full recorded designs.
    Background evaluations can call user callbacks again; they do not alter completed solver counts.
    Without ``constraint_function``, the constraint boundaries use one constraint evaluation of the
    grid; with a merit background, it is the evaluation of the merit batch. Each constraint
    callback runs once per grid row.
    The reference arrow starts at the start design (the first recorded design, clipped to the
    grid); the retained arrow starts at the ``starting_point`` of its record. Let ``g`` be the
    gradient at the origin and ``s`` contain the coordinate grid spans. The arrow displacement
    is ``gradient_arrow_scale * s * g / ||g||``, shortened when its head would leave the grid.
    A zero gradient produces a zero displacement. Without an objective contour, or with a zero
    scale, the reference arrow has zero length.
    Equal spans preserve the gradient direction in design units. Unequal spans can change it. The
    arrow is a schematic direction cue; its displacement is not a recorded solver step.

    The reference policy calls the plotted scalar at the origin (the dashboard passes no known
    value) and twice per free coordinate, or once with the two-point stencil. With
    ``batched=True`` these rows go to one callback call. Retained arrows show the saved
    derivative at the design where the solver evaluated it; they need no callback. A
    ``GradientIteration`` keeps the gradient of the solver's evaluator scalar at
    ``starting_point``; Gauss-Newton and Levenberg-Marquardt records keep ``J.T @ r``, the
    gradient of half the residual sum of squares. When the result records
    ``evaluation_options``, the background shows that scalar, or a positive multiple of it,
    which gives the same arrow direction. Without ``evaluation_options``, the background is the
    problem objective, which need not be the scalar of the saved gradient. The retained policy
    does not use the constraint linearizations of SLP, SQP, or MMA records, because they hold
    the objective gradient without constraint terms, not the gradient of the drawn merit.

    Selecting two coordinates of every recorded design is a coordinate projection: designs that
    differ only in the other coordinates fall on one point, and the recorded colors belong to
    the full designs. Limiting tick labels changes axis decoration. It does not remove history
    samples. Sparse histories get no labels for omitted iterations.

    The reference arrow evaluates finite differences of the plotted scalar also with a
    ``landscape_grid``; ``gradient_policy="retained"`` or ``"none"``,
    ``gradient_arrow_scale=0``, or ``show_contour=False`` avoids these calls.

    Unavailable landscape values (``+inf``) are masked: levels, field, and colorbar use the
    finite values, a grey cross hatch with the legend entry "objective unavailable" covers the
    unavailable points, and the surface has holes there.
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
    normalized_structure = parse_choice(
        subplot_structure, ("horizontal", "vertical", "grid"), name="subplot_structure"
    )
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
    low, high = (
        (float(np.min(recorded_values[recorded])), float(np.max(recorded_values[recorded])))
        if np.any(recorded)
        else (0.0, 0.0)
    )
    recorded_norm = Normalize(low, high) if high > low else Normalize(low - 0.5, high + 0.5)
    pairwise_legend = False

    with _figure_context(True):
        figure = plt.figure(figsize=(4.6 * columns, 3.9 * rows))
        axes_list: list[Axes] = []
        error_axis: Axes | None = None
        for panel_index, (panel, variable) in enumerate(panels, start=1):
            projection = "3d" if panel == "surface" else None
            axis = figure.add_subplot(rows, columns, panel_index, projection=projection)
            axes_list.append(axis)
            if panel == "design_history":
                _plot_variable_histories(
                    axis, iterations, history, names, line_type=renderer, options=styles.path
                )
                axis.set_ylabel("design variable")
                _legend_above(axis, max_columns=4)
            elif panel == "objective_history":
                _plot_objective_history(
                    axis,
                    iterations,
                    result.objective_history,
                    label="objective",
                    line_type=renderer,
                    options=styles.path,
                )
                _mark_infeasible_history(axis, result)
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
                axis.set_ylim(0.0, 1.05)
                axis.set_ylabel("normalized design variable")
                _legend_above(axis, max_columns=4)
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
                axis.set_ylabel("final minus current, normalized")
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
                    axis.set_ylabel(f"final minus current {names[variable]}")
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
                if np.any(recorded):
                    _recorded_value_colorbar(figure, axis, recorded_designs, f"recorded {scalar}")
                axis.set_xlabel(names[first])
                axis.set_ylabel(names[second])
                if use_design_space_as_axis_limits:
                    _set_design_axis_limits(axis, result, first, second)
                # One legend above the first pairwise panel explains the symbols of all of them.
                if not pairwise_legend:
                    handles: list[Artist] = [line, recorded_designs, start, end]
                    _legend_above(
                        axis, handles if np.any(recorded) else [line, start, end], max_columns=2
                    )
                    pairwise_legend = True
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
                arrow_label = "gradient at the start (ascent, schematic)"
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
                        arrow_label = (
                            f"retained gradient, iteration {iteration} (ascent, schematic)"
                        )
                arrow_symbols: list[Artist] = []
                if origin is not None:
                    delta = _arrow_displacement(
                        origin, gradient, grid_low, span, gradient_arrow_scale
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
                                "width": 0.008,
                                "headwidth": 4.0,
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
                        arrow_symbols.append(
                            Line2D(
                                [],
                                [],
                                linestyle="None",
                                marker=r"$\rightarrow$",
                                markersize=14.0,
                                color=to_hex(arrow_colors[0]),
                                label=arrow_label,
                            )
                        )
                path_artists = _draw_design_path(
                    axis, history[:, :2], path_options=_artist_options({}, styles.path)
                )
                axis.set_xlabel(names[0])
                axis.set_ylabel(names[1])
                if use_design_space_as_axis_limits:
                    _set_design_axis_limits(axis, result, 0, 1)
                _legend_above(
                    axis,
                    [*path_artists, *arrow_symbols, *symbols, *_unavailable_symbols((axis,))],
                    title=f"background: {scalar}" if show_contour else None,
                    max_columns=2,
                    heading=False,
                    # In a row of panels the colorbar beside the slice leaves room for a wider
                    # legend; in a grid a wide legend would widen its whole column.
                    width_factor=2.0 if normalized_structure == "horizontal" else 1.2,
                )
            else:
                assert contour_data is not None and isinstance(axis, Axes3D)
                x_grid, y_grid, objective_grid, _ = contour_data
                axis.plot_surface(
                    x_grid,
                    y_grid,
                    # Unavailable values become NaN in a display copy, so the surface has holes.
                    np.where(np.isposinf(objective_grid), np.nan, objective_grid),
                    **_artist_options(
                        {
                            "edgecolor": "none",
                            "cmap": SURFACE_COLORMAP,
                            "alpha": 0.85,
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
                # Extra padding keeps each axis label clear of its tick labels.
                axis.set_xlabel(names[0], labelpad=8.0)
                axis.set_ylabel(names[1], labelpad=8.0)
                axis.set_zlabel(scalar, labelpad=10.0)
                # A smaller box keeps the three axis labels inside the panel.
                axis.set_box_aspect(None, zoom=0.9)
                for coordinate_axis in (axis.xaxis, axis.yaxis, axis.zaxis):
                    coordinate_axis.set_major_locator(MaxNLocator(3))
                if use_design_space_as_axis_limits:
                    axis.set_xlim(*_design_limits(result, 0))
                    axis.set_ylim(*_design_limits(result, 1))

            if panel not in {"pairwise", "contour", "surface"}:
                # The objective panel sets automatic ticks itself; this call sets the last ones.
                _iteration_axis(axis, maximum_history_ticks, tick_iterations)
            if panel != "surface":
                _set_grid(axis, show_grid)

        axes = tuple(axes_list)
    _finish_owned_figure(figure)
    return _finalize_plot(
        PlotResult(figure=figure, axes=axes), plot_options, "optimization_results.png"
    )


def _objective_gradient(
    result: OptimizationResult,
    point: np.ndarray,
    box: Bounds | None = None,
    options: ReferenceGradientOptions | None = None,
) -> np.ndarray:
    """Evaluate a bounds-aware finite-difference objective gradient.

    The function prefers the saved merit callback; otherwise it applies finite differences to the
    problem objective. A merit value combines objectives into one scalar and applies the saved
    constraint penalty policy. The result's ``evaluation_options`` records that policy. The
    function passes the box, or else the problem bounds, so derivative probes remain within it.
    These later callback evaluations do not alter completed solver counts.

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
        Relative step, typical magnitudes, stencil, and batch switch; None uses the defaults of
        :class:`ReferenceGradientOptions`. With ``batched=False`` each callback call receives one
        design row; with ``batched=True`` one call receives every design of the stencil and
        returns one value per row.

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
        Retained records in recorded order; only ``GradientIteration`` records are considered.
    low, high : FloatArray
        Finite corners of the grid box, shape (2,), with ``low <= high``.

    Returns
    -------
    tuple[int, FloatArray, FloatArray] | None
        The record's iteration number, its ``starting_point``, and its ``gradient`` (each shape
        (2,)) for the first record whose gradient has two finite entries with a nonzero norm and
        whose starting point has two finite entries inside the box, bounds included. None when
        no record qualifies.

    Notes
    -----
    An empty gradient (``retain_derivatives=False``) is unavailable evidence, not a zero
    gradient, so it is skipped. An origin outside the box would place the arrow at an undrawn
    design, so it is skipped too. The selection makes no callback.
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


def _arrow_displacement(
    origin: FloatArray,
    gradient: FloatArray,
    low: FloatArray,
    span: FloatArray,
    scale: float,
) -> FloatArray:
    """Return the displacement of the schematic gradient arrow, shortened to stay in the grid.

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
    FloatArray
        ``t * scale * span * gradient / ||gradient||``, shape (2,), with the largest ``t`` in
        ``[0, 1]`` that keeps ``origin + displacement`` inside the grid box.

    Notes
    -----
    The componentwise product with ``span`` gives the arrow the same fraction of each grid side.
    Shortening keeps the arrow head visible inside the drawn slice. The unit direction divides
    by the largest magnitude first, so the norm neither underflows (entries below about
    1e-162) nor overflows; the direction of a finite nonzero gradient is always available.
    """
    largest = float(np.max(np.abs(gradient)))
    scaled = gradient / largest if largest > 0.0 else gradient
    norm = float(np.linalg.norm(scaled))
    direction = np.zeros(2) if norm == 0.0 else scaled / norm
    delta = scale * span * direction
    end = origin + delta
    inside = np.clip(end, low, low + span)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(delta != 0.0, (inside - origin) / delta, 1.0)
    return float(np.clip(np.min(ratios), 0.0, 1.0)) * delta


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
        If ``pairwise_projections`` is not a boolean.
    ValueError
        If ``selected_pairs`` comes without the switch, if the switch has fewer than two
        design variables, or if ``selected_pairs`` is empty or holds a pair that is not two
        distinct valid zero-based indices.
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
    """Validate the cap of explicit history ticks.

    Parameters
    ----------
    maximum_history_ticks : int | None
        None for automatic ticks, or an integer of at least two.

    Returns
    -------
    None
        The function returns only for a valid cap.

    Raises
    ------
    TypeError
        If the cap is a Boolean or not an integer.
    ValueError
        If the cap is below two.
    """
    if maximum_history_ticks is None:
        return
    if isinstance(maximum_history_ticks, (bool, np.bool_)) or not isinstance(
        maximum_history_ticks, (int, np.integer)
    ):
        raise TypeError("maximum_history_ticks must be an integer or None.")
    if maximum_history_ticks < 2:
        raise ValueError("maximum_history_ticks must be at least two.")


def _recorded_value_colorbar(
    figure: Figure, axis: Axes, mappable: PathCollection, label: str
) -> None:
    """Add a colorbar of recorded values as an inset just right of an axes box.

    Parameters
    ----------
    figure : Figure
        Figure that owns ``axis``.
    axis : Axes
        Projection panel whose markers ``mappable`` colors; an equal-aspect box keeps the
        colorbar beside it.
    mappable : PathCollection
        Markers colored by recorded values.
    label : str
        Colorbar label, for example ``"recorded objective"``.

    Returns
    -------
    None
        The colorbar has the placement, outline, and number form of the objective-field
        colorbar of the contour panel.
    """
    colorbar = figure.colorbar(mappable, cax=axis.inset_axes((1.04, 0.0, 0.045, 1.0)), label=label)
    colorbar.ax.tick_params(labelsize=0.85 * plt.rcParams["font.size"])
    colorbar.outline.set_edgecolor("#9A9A9A")
    colorbar.outline.set_linewidth(0.5)
    colorbar.ax.yaxis.set_major_formatter(FuncFormatter(_tick_number))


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
    history, its final value minus each value, and its normalized history.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result whose ``point_history`` (initial design, then each retained record) is
        drawn; its problem bounds set the display and normalization ranges.
    design_variable_names : tuple[str, ...] | None
        One label per design variable; the default labels are ``$x_{1}$``, ``$x_{2}$``, and so
        on.
    use_design_space_as_axis_limits : bool
        True (default) includes the display limits of the variable in the shared y range of
        the value and difference panels: its two finite bounds, or the padded history extreme
        for an infinite bound. False uses the autoscaled value limits instead.
    line_type : HistoryRenderer
        Renderer of the three histories: ``"line"`` (default), ``"stairs"``, ``"stem"``,
        ``"semilogx"``, ``"semilogy"``, or ``"loglog"`` (choice-name rule of
        :mod:`designoptpy.core.choices`).
    maximum_history_ticks : int | None
        None (default) keeps at most six automatic whole-number iteration ticks. An integer
        ``m >= 2`` places the ticks at retained iteration coordinates: all of them when there
        are at most ``m``, otherwise ``m`` evenly spread ones that keep the first and the last.
    style_options : ProgressStyleOptions | None
        Matplotlib overrides; ``path`` styles the three histories. The view uses no other field.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls, applied to each figure. A folder
        ``save_path`` receives ``design_variable_summary_<k>.png`` for variable ``k``
        (one-based, zero-padded to the digit count of the dimension). A file path is accepted
        only for a one-variable result.

    Returns
    -------
    tuple[PlotResult, ...]
        One result per design variable, in variable order. Each ``axes`` tuple holds the value
        panel, the difference panel (``x[-1] - x`` with a dotted zero line), and the normalized
        panel (y range ``[0, 1.05]``). The value and difference panels share one y range, the
        union of both, with the same ticks.

    Raises
    ------
    TypeError
        If ``maximum_history_ticks`` is a Boolean or not an integer.
    ValueError
        If ``design_variable_names`` has another length, ``line_type`` is not a listed
        renderer, ``maximum_history_ticks`` is below two, or ``plot_options.save_path`` names a
        file while the result has more than one design variable.

    See Also
    --------
    plot_point_optimization_results : One dashboard with the same panels for all variables.

    Notes
    -----
    The normalized history divides by the interval of two finite bounds. A variable with an
    infinite bound uses its observed history range instead, and the y label says
    "(history range)". A fixed bound or a constant unbounded history maps to zero. The
    difference ``x[-1] - x`` describes the change still to come relative to the final recorded
    design, not the error relative to a known optimum. One y range for the value and
    difference panels lets the reader compare the remaining change with the variable range.
    Limiting tick labels changes axis decoration. It does not remove history samples. Sparse
    histories get no labels for omitted iterations.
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
            # Three stacked summaries of one variable: a golden portrait.
            figure, axes_array = plt.subplots(3, 1, sharex=True, figsize=figure_size("portrait"))
            axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
            value_axis, difference_axis, normalized_axis = axes
            for axis, data in (
                (value_axis, values),
                (difference_axis, values[-1] - values),
                (normalized_axis, normalized),
            ):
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
            difference_axis.set_ylabel(f"final minus current {names[variable]}")
            normalized_axis.set_ylabel(f"normalized {names[variable]}{suffix}")
            normalized_axis.set_ylim(0.0, 1.05)
            # One y range and one tick set for value and difference, so lengths compare directly.
            value_limits = (
                _design_limits(result, variable)
                if use_design_space_as_axis_limits
                else value_axis.get_ylim()
            )
            difference_limits = difference_axis.get_ylim()
            low = min(value_limits[0], difference_limits[0])
            high = max(value_limits[1], difference_limits[1])
            ticks = MaxNLocator(nbins=6).tick_values(low, high)
            for axis in (value_axis, difference_axis):
                axis.set_ylim(low, high)
                axis.yaxis.set_major_locator(FixedLocator(ticks))
            for axis in axes:
                _iteration_axis(axis, maximum_history_ticks, tick_iterations)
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
    axis_font_size: float = 14.0,
    show_colorbar: bool = True,
    equal_aspect: bool = True,
    show_grid: bool | str = True,
    use_design_space_as_axis_limits: bool = True,
    plot_options: PlotOptions | None = None,
) -> PlotResult:
    """Plot a bounded two-dimensional scalar objective contour.

    Parameters
    ----------
    objective : Callable[[np.ndarray], object] | None
        Objective callback evaluated at points with one sample per row; it returns one real
        value per row, finite or ``+inf`` (unavailable). None is allowed only with
        ``landscape_grid``.
    bounds : object
        Two-dimensional :class:`Bounds` defining the evaluation grid and the axis limits.
    ax : Axes | None
        Axes that receive the contours, keeping their existing artists and the caller's font.
        ``None`` creates a new figure with one axes in the package style.
        Finalization can restyle, save, and close the figure that owns ``ax``.
    grid_relative_step_size : float
        Grid spacing as a fraction of each bound width, in ``(0, 1]``. The default 0.005 gives
        201 by 201 objective evaluations; a narrow curved valley needs this density for smooth
        level-set tips. A larger value costs fewer evaluations and draws coarser contours.
        The grid has ``count**2`` points with ``count = max(2, ceil(1 / step) + 1)``.
        A ``landscape_grid`` replaces it.
    max_landscape_evaluations : int | None
        Largest number of grid points, nonnegative, checked before any objective call:
        ``count**2``, or the points of ``landscape_grid``. Default 1,000,000; None removes the
        cap.
    landscape_batch_size : int | None
        Largest number of grid rows per objective call, positive. Rows are evaluated in
        consecutive blocks; the values do not depend on the block size. None (the default)
        evaluates the grid in one call.
    landscape_grid : LandscapeGrid | None
        Prepared landscape of coordinates ``(0, 1)`` with values, drawn instead of evaluating
        ``objective``, which is then not called. None (the default) evaluates the grid.
    contour_levels : int | Sequence[float]
        Positive number of contour levels, placed at evenly spaced quantiles of the sampled
        values, or the level values in increasing order. The colorbar says "levels at
        quantiles" only when the quantile rule set the levels. A constant field, or a field
        whose rounded quantiles leave fewer than two levels, leaves the choice to Matplotlib,
        and the colorbar then names only the scalar.
    design_variable_names : tuple[str, str] | None
        Labels for the plotted design coordinates; default ``$x_{1}$`` and ``$x_{2}$``.
    contour_options : Mapping[str, Any] | None
        Dictionary-like named options forwarded to :meth:`matplotlib.axes.Axes.contour` for the
        contour lines. ``corner_mask`` must be absent or False, because the field and the lines
        leave out whole grid cells around unavailable values.
    axis_font_size : float
        Positive font size for the two coordinate labels.
    show_colorbar : bool
        Add an objective-value colorbar to the contour axes.
    equal_aspect : bool
        Display equal physical scaling for both design coordinates.
    show_grid : bool | str
        Whether to display axes grid lines.
    use_design_space_as_axis_limits : bool
        Use problem bounds instead of observed data to set axis limits.
    plot_options : PlotOptions | None
        Finalization controls for title, size, saving, grid policy, and closing.

    Returns
    -------
    PlotResult
        Figure and contour axes; the axes are ``ax`` when it was supplied.

    Notes
    -----
    The function builds a Cartesian grid with spacing based on each bound width. It evaluates
    one scalar objective value per point, then draws a light filled field (white is low) and
    contour lines. A level count places the levels at value quantiles, so each band covers about
    the same area and a steep field still shows its flat valleys; the colorbar states the level
    values. It updates coordinate labels and grid visibility on the selected axes. When
    requested, it sets bound-based limits and equal aspect, and adds a colorbar. It applies
    ``plot_options`` to the selected axes and figure; line options also affect existing lines
    there. If saving occurs with ``close_after_saving=True``, it closes the figure after saving.

    Unavailable values (``+inf``) are masked: levels, field, and colorbar use the finite
    values, and a grey cross hatch labeled "objective unavailable" covers the unavailable
    points. A figure that the function creates gets a legend with that entry; on caller axes,
    ``ax.legend()`` lists it.

    Raises
    ------
    TypeError
        A landscape keyword has the wrong type.
    ValueError
        ``objective`` is None without ``landscape_grid``, an option is outside its domain, the
        grid needs more points than ``max_landscape_evaluations``, ``landscape_grid``
        describes other coordinates than ``(0, 1)`` or has no values, the objective returns
        another number of values than grid points, a value is NaN or ``-inf`` or no value
        is finite, or ``contour_options`` sets ``corner_mask`` to a value other than False.
    """

    from designoptpy.point.problem import Bounds

    if not isinstance(bounds, Bounds) or bounds.dimension != 2:
        raise ValueError("bounds must be a two-dimensional Bounds instance.")
    if not 0.0 < grid_relative_step_size <= 1.0:
        raise ValueError("grid_relative_step_size must lie in (0, 1].")
    if not np.isfinite(axis_font_size) or axis_font_size <= 0.0:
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
        axis.set_xlabel(names[0], fontsize=axis_font_size)
        axis.set_ylabel(names[1], fontsize=axis_font_size)
        if use_design_space_as_axis_limits:
            axis.set_xlim(*_finite_limits(bounds.lower[0], bounds.upper[0]))
            axis.set_ylim(*_finite_limits(bounds.lower[1], bounds.upper[1]))
        if equal_aspect:
            axis.set_aspect("equal", adjustable="box")
        _set_grid(axis, show_grid)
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
    """Plot a Pareto archive in objective space and its first design projection.

    A Pareto archive stores feasible objective tradeoffs found so far.
    A design is nondominated when no stored design improves an objective without worsening another.

    Parameters
    ----------
    result : MultiobjectiveOptimizationResult
        Result providing Pareto designs/objectives and final population data.
    design_variable_names : tuple[str, ...] | None
        Labels for the plotted design coordinates; default ``$x_{1}$``, ``$x_{2}$``, and so on.
    objective_value_names : tuple[str, ...] | None
        Optional labels for objective-space axes; generated one-based (first index is 1) labels
        ``$f_{1}$``, ``$f_{2}$``, and so on are default.
    show_population : bool
        Overlay the final population objectives behind the Pareto archive.
    line_type : HistoryRenderer
        Requested Matplotlib line or trajectory representation.
    use_design_space_as_axis_limits : bool
        True sets the design-panel axis limits to the problem bounds of the displayed design
        coordinates: the first, and also the second when the problem has two or more variables.
        These bounds must be finite. False (default) fits the axes to the Pareto designs; for
        two or more variables, the panel title says so.
    show_grid : bool | str
        Whether to display axes grid lines.
    style_options : ProgressStyleOptions | None
        Overrides for final-population (``final_population``), Pareto-front line
        (``objective_line``), and Pareto-design (``optimum_candidate``) artists.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls.

    Returns
    -------
    PlotResult
        Figure with objective-space Pareto front and first design-space projection.

    Raises
    ------
    ValueError
        If the archive has fewer than two objective columns, ``objective_value_names`` or
        ``design_variable_names`` has another length, ``line_type`` is not a listed renderer,
        or ``use_design_space_as_axis_limits`` is True and a displayed design coordinate has
        an infinite bound. Each check runs before the figure exists.

    Notes
    -----
    The archive contains nondominated objective vectors. The function plots the first two
    objective coordinates, even when the archive has more objectives. The design panel uses the
    first two design coordinates. For one design variable, the design panel plots every objective
    of the Pareto designs over that variable, one marker shape per objective. With more than two
    objectives, a full-space nondominated point can be dominated in this projection. Connecting
    stored points guides the eye; it does not certify a continuous frontier or feasible
    intermediate designs.

    Each Pareto design has the same color in both panels: its first objective value on a light
    to dark blue scale, explained by the colorbar. The colors therefore link a point of the
    front to its design. Final population members that are not Pareto designs are drawn as open
    grey circles, so they do not cover the colors of the front.

    An infinite bound has no position on an axis. The function rejects it instead of drawing a
    different range under the name of the design space.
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
            "label": "Pareto design",
        },
        styles.optimum_candidate,
    )
    with _figure_context(True):
        figure, axes_array = plt.subplots(1, 2, figsize=(9.6, 4.4))
        axes = tuple(np.asarray(axes_array, dtype=object).reshape(-1))
        objective_axis, design_axis = axes
        symbols: list[Artist] = []
        if show_population:
            # Members on the front already show as Pareto designs; rings mark only the others,
            # so the colors of the front stay visible. Membership is exact equality with an
            # archive row, so a distinct dominated member close to the front keeps its ring.
            members = np.asarray(result.final_population_objectives, dtype=np.float64)
            on_front = np.array(
                [bool(np.any(np.all(row == result.pareto_objectives, axis=1))) for row in members],
                dtype=bool,
            ).reshape(-1)
            others = members[~on_front] if members.size else members
            off_front = objective_axis.scatter(
                others[:, 0] if others.size else [],
                others[:, 1] if others.size else [],
                label="final member not in the archive",
                **_artist_options(
                    {
                        "facecolors": "none",
                        "edgecolors": "#8C8C8C",
                        "s": 14.0 if dense else 30.0,
                        "marker": "o",
                        "linewidths": 0.7,
                        "zorder": 3.5,
                    },
                    styles.final_population,
                ),
            )
            if others.size:
                symbols.append(off_front)
        front_artists = _plot_history(
            objective_axis,
            front[:, 0],
            front[:, 1],
            line_type=renderer,
            options=_artist_options(
                {
                    "color": PHASE_COLOR if dense else NEUTRAL_COLOR,
                    "linewidth": 0.8,
                    "marker": "None",
                    "zorder": 2.0,
                    "label": "Pareto front (archive, joined)",
                },
                styles.objective_line,
            ),
        )
        symbols.extend(front_artists[:1])
        archive = objective_axis.scatter(front[:, 0], front[:, 1], **point_options)
        symbols.insert(0, archive)
        objective_axis.set_xlabel(objective_names[0])
        objective_axis.set_ylabel(objective_names[1])
        _legend_above(objective_axis, symbols, title="objective space", max_columns=2)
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
        # Tick labels in the number form of the figure (powers of ten below 0.001).
        for coordinate_axis in (design_axis.xaxis, design_axis.yaxis):
            coordinate_axis.set_major_formatter(FuncFormatter(_tick_number))
        if dimension == 1:
            design_title = f"objectives of the Pareto designs over {design_names[0]}"
        else:
            design_title = "design space of the Pareto designs"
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
                    wide, narrow, ratio = (
                        (design_names[0], design_names[1], x_span / y_span)
                        if x_span > y_span
                        else (design_names[1], design_names[0], y_span / x_span)
                    )
                    design_title += (
                        f"\n{narrow} axis magnified {_number(ratio, trailing_zeros=False)} "
                        f"times against {wide}"
                    )
        if dimension == 1:
            # The legend names the objectives; its heading names the panel.
            _legend_above(design_axis, title=design_title, max_columns=objective_count)
        else:
            design_axis.set_title(design_title, loc="left")
        # The colorbar explains the plotted value colors, including a caller colormap; a
        # fixed caller color or an empty archive has no value scale.
        if value_colors and front.size:
            colorbar = figure.colorbar(
                design_points, ax=design_axis, label=f"{objective_names[0]} of the Pareto design"
            )
            colorbar.outline.set_visible(False)
        for axis in axes:
            _set_grid(axis, show_grid)
    _finish_owned_figure(figure)
    return _finalize_plot(
        PlotResult(figure, axes),
        plot_options,
        "multiobjective_results.png",
    )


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
        ``masked[-1] - masked``: the final value minus each value, same shape. A column whose
        final value is NaN is all NaN.
    normalized : FloatArray
        ``(masked - low) / (high - low)`` per column, same shape, without overflow or loss of
        range for every finite column. ``low`` and ``high`` are the smallest and largest finite
        values of the column. Values lie in ``[0, 1]``; a constant column maps to zero; NaN
        stays NaN; a column without a finite value is all NaN.
    normalized_differences : FloatArray
        ``normalized[-1] - normalized``, same shape, in ``[-1, 1]`` or NaN.

    Notes
    -----
    The display copy is masked first, so an unavailable final value gives unavailable
    differences instead of infinite ones. Normalization is an affine map of each column onto
    ``[0, 1]``. It keeps the order of the values and the ratios of their differences, so the
    reader can compare the progress of columns with different units on one axis.

    Each column is first multiplied by ``2**-e``, where ``e`` is the binary exponent of its
    largest finite magnitude, so the scaled values lie in ``(-1, 1)`` and no difference
    overflows. A power-of-two factor changes only the exponent of a float64, so the scaling is
    exact and the quotient keeps its value. This technique is called scaled normalization.
    Without it, ``high - low`` overflows to ``inf`` for a finite range above about ``1.8e308``,
    and a range below ``tiny`` (the smallest positive normal float64, about ``2.2251e-308``)
    would be divided by the floor instead of by itself, so the column would not reach 1.
    After the scaling, a nonzero range is at least ``2**-53`` (about ``1.1e-16``), so the floor
    ``tiny`` acts only on a constant column, where it keeps the division defined. A scaled
    value below the normal float64 range is rounded with an absolute error below ``2**-1074``;
    against a range of at least ``2**-53``, that error is negligible.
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

    A scalarized run optimizes one scalar built from several objective columns, for example a
    weighted sum. The figure shows each raw column over the recorded designs: the initial
    design, then each retained record.

    Parameters
    ----------
    result : OptimizationResult
        Scalar result whose ``point_history`` (initial design, then each record) and
        ``objective_history`` (the recorded scalar of each of these designs) are drawn.
        Without ``base_objectives``, its problem objective must return two or more columns.
    base_objectives : ArrayLike | None
        Raw objective rows, shape ``(len(result.history) + 1, n_objectives)`` with
        ``n_objectives >= 2``: one row per recorded design, in the order of ``point_history``.
        Entries are finite with a magnitude of at most ``1e307``
        (:data:`SCALARIZED_MAGNITUDE_LIMIT`), or ``+inf``; ``+inf`` is an unavailable value
        and shows as a gap. The callback rows have the same domain.
        None (default) evaluates ``result.problem.objective`` once on all recorded designs. A
        caller whose records all hold ``evaluation`` can stack ``evaluation.base_objectives``,
        with one evaluation of the initial design in front, and pass them here.
    objective_value_names : tuple[str, ...] | None
        One label per objective column. None (default) gives ``$f_{1}$``, ``$f_{2}$``, and so
        on; a supplied tuple, also an empty one, must hold one label per column.
    line_type : HistoryRenderer
        Renderer of the history panels: ``"line"`` (default), ``"stairs"``, ``"stem"``,
        ``"semilogx"``, ``"semilogy"``, or ``"loglog"`` (choice-name rule of
        :mod:`designoptpy.core.choices`).
    fit_objective_axis_limits : bool
        True sets every axis that shows objective ``i`` (the y axis of its history, and the x or
        y axis of its projections) to the range of the finite values of column ``i``, widened
        when constant, or ``(0, 1)`` when the column has no finite value. False (default)
        lets Matplotlib choose the limits.
    style_options : ProgressStyleOptions | None
        Matplotlib overrides of three artists: ``objective_line`` (the history lines),
        ``optimum_candidate`` (the projection markers), and ``path`` (the projection path line).
        The view uses no other field.
    plot_options : PlotOptions | None
        Grid, title, figure-size, save, and close controls. A folder ``save_path`` receives
        ``scalarized_objective_results.png``.

    Returns
    -------
    PlotResult
        Figure of ``n_objectives + 2`` rows and ``max(n_objectives, 2)`` columns. The axes are,
        in order: the ``n_objectives`` by ``n_objectives`` matrix row by row, the
        ``n_objectives`` difference panels, the normalized panel, and the normalized-difference
        panel. Colorbar axes are not included.

        - Matrix diagonal ``(i, i)``: raw objective ``i`` against the iteration (artist
          identifier ``"scalarized-objective-history"``).
        - Matrix panel ``(i, j)``, ``i != j``: the recorded designs at ``(f_j, f_i)``, colored by
          their recorded scalar, over a thin line in recorded order with the start (open
          circle) and final (open diamond) markers (identifier
          ``"scalarized-objective-projection"``). One colorbar names the scalar: "recorded
          merit" for a merit with constraint terms, otherwise "recorded scalar objective". A
          design whose recorded scalar is not finite is not drawn there, and an undrawn start
          or final design gets no end marker and no legend entry; without any finite scalar,
          the projections draw no markers and the figure has no colorbar.
        - Difference row: ``f_i(final) - f_i`` per objective with a dotted zero line
          (identifier ``"scalarized-difference"``). A panel whose final value is unavailable
          draws no curve and says "final value unavailable".
        - Last row: the normalized values of all objectives, y range ``[0, 1.05]``
          (``"scalarized-normalized"``), and the normalized final minus current values with a
          dotted zero line (``"scalarized-normalized-difference"``); a column whose final value
          is unavailable draws no curve there.

    Raises
    ------
    TypeError
        ``result`` is a ``MultiobjectiveOptimizationResult``, or ``fit_objective_axis_limits``
        is not a boolean.
    ValueError
        ``line_type`` is not a listed renderer; ``base_objectives`` has another shape; the
        objective callback returns another row count; fewer than two objective columns; a
        NaN or ``-inf`` objective value; a finite objective value above ``1e307`` in
        magnitude; or a name count (also an empty tuple) that does not match the columns.

    See Also
    --------
    plot_point_multiobjective_optimization_results : Pareto archive of a multiobjective run.

    Notes
    -----
    The checks of the arguments and of ``base_objectives`` run before any callback. The checks
    of callback rows run right after the one callback call. All checks run before the figure
    exists. The callback evaluations are outside the completed solver counts. The magnitude
    limit ``1e307`` exists because Matplotlib cannot place axes near the float64 limit, and
    it would report such a value only while it draws the figure.

    Scalarization combines several objective columns into one scalar, so a decrease of the
    scalar can hide an increase of one column. Each raw column shows which objective the
    scalar traded. A display copy replaces each unavailable (``+inf``) value with NaN, so every
    panel shows it as a gap and not as a large number. The differences use the final recorded
    row. Normalization maps each column affinely onto ``[0, 1]`` with its finite range, so the
    columns share one axis; a constant column maps to zero. These views describe the recorded
    path. They do not establish a Pareto front or a known optimum. A Pareto front contains
    objective vectors that cannot improve one objective without worsening another.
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
    norm: Normalize | None = None
    if np.any(finite_scalars):
        low, high = float(np.min(scalars[finite_scalars])), float(np.max(scalars[finite_scalars]))
        norm = Normalize(low, high) if high > low else Normalize(low - 0.5, high + 0.5)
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

    with _figure_context(True):
        figure = plt.figure(figsize=(4.4 * columns, 3.6 * (objective_count + 2)))
        grid = figure.add_gridspec(objective_count + 2, columns)
        matrix_axes: list[Axes] = []
        projection_axes: list[Axes] = []
        mappable: PathCollection | None = None
        for row in range(objective_count):
            for column in range(objective_count):
                axis = figure.add_subplot(grid[row, column])
                matrix_axes.append(axis)
                if row == column:
                    _plot_variable_histories(
                        axis,
                        iterations,
                        masked[:, [row]],
                        (names[row],),
                        line_type=renderer,
                        options=_artist_options(
                            {"gid": "scalarized-objective-history"}, styles.objective_line
                        ),
                        variables=(row,),
                    )
                    axis.set_ylabel(names[row])
                    _iteration_axis(axis)
                    if fit_objective_axis_limits:
                        axis.set_ylim(*fitted_limits[row])
                else:
                    projection_axes.append(axis)
                    points = np.column_stack((masked[:, column], masked[:, row]))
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
                    # The start and final markers follow the same rule, so each one marks a
                    # drawn design; an undrawn end loses its marker and its legend entry.
                    handles: list[Artist] = [line]
                    for drawn, marker in ((shown[0], start), (shown[-1], final)):
                        if drawn:
                            handles.append(marker)
                        else:
                            marker.remove()
                    if norm is not None:
                        scatter = axis.scatter(
                            points[shown, 0],
                            points[shown, 1],
                            **_artist_options(
                                {
                                    "c": scalars[shown],
                                    "cmap": ORDER_COLORMAP,
                                    "norm": norm,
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
                    axis.set_xlabel(names[column])
                    axis.set_ylabel(names[row])
                    if fit_objective_axis_limits:
                        axis.set_xlim(*fitted_limits[column])
                        axis.set_ylim(*fitted_limits[row])
                    # The first projection explains its symbols; the others repeat them.
                    if row == 0 and column == 1:
                        _legend_above(axis, handles, max_columns=2)
                _set_grid(axis, show_grid)
        if mappable is not None:
            colorbar = figure.colorbar(
                mappable,
                ax=projection_axes,
                label="recorded merit"
                if _scalar_name(result) == "merit"
                else "recorded scalar objective",
            )
            colorbar.outline.set_visible(False)

        difference_axes: list[Axes] = []
        for column in range(objective_count):
            axis = figure.add_subplot(grid[objective_count, column])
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
            _iteration_axis(axis)
            _set_grid(axis, show_grid)

        normalized_axis = figure.add_subplot(grid[objective_count + 1, 0])
        _plot_variable_histories(
            normalized_axis,
            iterations,
            normalized,
            names,
            line_type=renderer,
            options=_artist_options({"gid": "scalarized-normalized"}, styles.objective_line),
        )
        normalized_axis.set_ylim(0.0, 1.05)
        normalized_axis.set_ylabel("normalized objective")
        _legend_above(normalized_axis, max_columns=4)
        normalized_difference_axis = figure.add_subplot(grid[objective_count + 1, 1])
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
        normalized_difference_axis.axhline(
            0.0, color=NEUTRAL_COLOR, linestyle=":", linewidth=1.0, zorder=1.0
        )
        normalized_difference_axis.set_ylabel("final minus current, normalized")
        for axis in (normalized_axis, normalized_difference_axis):
            _iteration_axis(axis)
            _set_grid(axis, show_grid)
        axes = (*matrix_axes, *difference_axes, normalized_axis, normalized_difference_axis)
    _finish_owned_figure(figure)
    return _finalize_plot(
        PlotResult(figure, axes), plot_options, "scalarized_objective_results.png"
    )
