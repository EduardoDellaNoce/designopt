# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the figures of a quadrotor product-family study.

:func:`draw_family_figures` draws the figures of a result of :func:`uav_product_family.run`,
or of its figure data (:class:`UavFigureData`, also read back from ``Results.json``). Every
drawing function reads only the figure data, so a redraw from a results file draws the
figures of the run. Importing this module imports Matplotlib.

Summary figures, for each component:

- Solution spaces: one figure with all products, then one figure per product, each at the
  full width, so a 3-D view stays readable. A dashed outline is the box solution space, a
  filled region with a solid outline the component solution space, and a darker filled region
  with a dotted outline the compensation space. The black line is the catalogue hull, the
  physical feasibility region.
- Cost against the number of component designs: each marker is one assignment with a finite
  cost, and each line joins the cheapest assignment of each number of designs. The families
  keep the line styles of their kinds of space. A dark grey cross marks the cost of the
  independent designs, one per product, when that cost is finite.
- With the metaheuristic study, the run distributions: histograms of the finite final costs,
  of the finite-cost assignment counts, and of the run times, in run counts. The title reports
  the failed runs, because the cost panel omits them.

Case figures, which number in the hundreds:

- With ``assignment_figures``, one figure per searched assignment of each family search. Each
  group of the assignment has one color, and the solution space of each product takes the
  color of its group. Each group shows its bounds (dashed), its start (cross), and its
  optimized design (circle). The optimized design appears only when the cost is finite and
  the design is finite and complete, so the figure states only verified facts. A group whose
  members match no pattern row of the commonality check has no bounds and no start.
- With ``search_metric_figures``, the convergence figures of every SSO search (with the
  compensation study also of its A-space searches) and the B-space model evaluations of each
  A-space iteration. A missing count is a gap, never zero. When consolidation iterations
  follow the exploration phase, a dashed vertical line marks the boundary.

Colors. The figures use the shared figure style
(:func:`designoptpy.core.plotting.style.figure_style`) and its color roles: green marks only
good and red only bad designs, so no figure of this module uses them. Products, and the groups
of an assignment figure, take :data:`PRODUCT_COLORS`. Reference lines, neutral legend keys,
and the independent designs are dark grey; the catalogue hull is black.

Showing and saving. :class:`~uav_product_family.UavFigureOptions` sets the sizes, the file
formats, and the display toggles. With a save folder, every figure is saved once per format.
The summary figures can also stay open (``keep_figures``) as pyplot figures, so
``plt.show()`` displays them. The case figures and the per-product solution-space figures are
saved and closed at once: they need a save folder and never stay open, so the open figures
stay few. ``product_views`` of :func:`draw_family_figures` makes the views of chosen products
summary figures, so they also open without a save folder. This module never calls ``plt.show()``;
:func:`uav_product_family.run` decides when to show.
"""

from __future__ import annotations

import functools
import textwrap
import time
from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import NDArray

from designoptpy.core.plotting import save_figure
from designoptpy.core.plotting.figures import tick_locator, use_exact_decimal_ticks
from designoptpy.core.plotting.style import (
    FONT_SIZE,
    ITEM_COLORS,
    NEUTRAL_COLOR,
    TOL_BRIGHT,
    column_layout,
    figure_size,
    figure_style,
    nearest_shape_size,
    text_size,
)
from designoptpy.sso import BoxRunMetrics, ComponentRunMetrics
from designoptpy.sso.plotting import plot_box_metrics, plot_component_metrics

if TYPE_CHECKING or __package__:
    from ._uav_product_family_results import (
        FamilyGeometry,
        MetaheuristicSummary,
        Polytope,
        UavFigureData,
        uav_figure_data,
    )
    from .quadrotor_uav import ComponentName
    from .uav_product_family import FigureFormat, UavFamilyResult, UavFigureOptions
else:
    from _uav_product_family_results import (
        FamilyGeometry,
        MetaheuristicSummary,
        Polytope,
        UavFigureData,
        uav_figure_data,
    )
    from quadrotor_uav import ComponentName
    from uav_product_family import FigureFormat, UavFamilyResult, UavFigureOptions

type FloatArray = NDArray[np.float64]
type Hull = Polytope | None
type Color = tuple[float, float, float] | str

#: Axis labels of each component, in component column order.
AXIS_LABELS: Final[dict[ComponentName, tuple[str, ...]]] = {
    "motor": ("Kv [rpm/V]", "Peak current [A]", "Mass [g]"),
    "frame": ("Frame size [inch]", "Mass [g]"),
    "esc": ("Peak current [A]", "Mass [g]"),
    "battery": ("Capacity [mAh]", "Discharge current [A]", "Mass [g]"),
    "propeller": ("Diameter [inch]", "Pitch [inch]", "Mass of four [g]"),
}
#: Color of each product (zero-based) and of each group (zero-based) of an assignment figure:
#: the first five item colors (blue, cyan, yellow, purple, periwinkle). The figure data admits
#: at most ``MAXIMUM_PRODUCTS`` products, one per color.
PRODUCT_COLORS: Final[tuple[str, ...]] = ITEM_COLORS[:5]
#: Display name, marker, color, and line style of each family search in the cost figure. The
#: line styles are those of the kinds of space in the solution-space figures.
SERIES_STYLE: Final[dict[str, tuple[str, str, str, str]]] = {
    "box": ("Box-shaped", "s", TOL_BRIGHT["yellow"], "--"),
    "component": ("Component", "o", TOL_BRIGHT["blue"], "-"),
    "compensation": ("Component + compensation", "D", TOL_BRIGHT["purple"], ":"),
}
#: Default size of the cost figure in inches, a golden landscape of 6.4 by 3.955 inches;
#: ``UavFigureOptions.figure_size`` replaces it and scales every other figure in proportion.
_COST_FIGURE_SIZE: Final[tuple[float, float]] = figure_size("golden_landscape")
#: Default width of every figure in inches, the full print width.
_FIGURE_WIDTH: Final[float] = column_layout("full").width


def _size(width: float, height: float, options: UavFigureOptions) -> tuple[float, float]:
    """Scale a default figure size in inches by ``UavFigureOptions.figure_size``."""
    if options.figure_size is None:
        return width, height
    base_width, base_height = options.figure_size
    return (
        width * base_width / _COST_FIGURE_SIZE[0],
        height * base_height / _COST_FIGURE_SIZE[1],
    )


def _text_scale(options: UavFigureOptions) -> float:
    """Return the text-size factor: the smaller of the two scale factors of :func:`_size`.

    The smaller factor keeps text that fits the default figure inside the scaled figure in
    both directions. ``UavFigureOptions.figure_size`` states the rule.
    """
    if options.figure_size is None:
        return 1.0
    base_width, base_height = options.figure_size
    return min(base_width / _COST_FIGURE_SIZE[0], base_height / _COST_FIGURE_SIZE[1])


class _FigureSink:
    """Create, save, and keep or release the figures of one figure group.

    A figure that stays open (``keep``) comes from pyplot, so ``plt.show()`` can display it.
    The sink collects it in ``kept`` when it creates it, so a failed drawing call can close it
    also before :meth:`finish`. Every other figure is a plain :class:`~matplotlib.figure.Figure`
    without a window. Pyplot does not register such a figure, so it needs no close and does
    not count toward the open pyplot figures.
    """

    def __init__(
        self,
        save_folder: Path | None,
        keep: bool,
        formats: tuple[FigureFormat, ...],
        pickle_file: bool,
    ) -> None:
        """Store the save folder (None saves nothing), the keep rule, and the file formats."""
        self.save_folder = save_folder
        self.keep = keep
        self.formats = formats
        self.pickle_file = pickle_file
        self.kept: list[Figure] = []
        self.saved = 0

    def new(self, width: float, height: float) -> Figure:
        """Return a new figure of the given size in inches; a kept figure joins ``kept``."""
        if self.keep:
            figure = plt.figure(figsize=(width, height), layout="constrained")
            self.kept.append(figure)
            return figure
        return Figure(figsize=(width, height), layout="constrained")

    def finish(self, figure: Figure, folder: str, name: str) -> None:
        """Save the figure as ``folder/name.<format>`` when saving, then keep or release it.

        ``folder`` is relative to the save folder, and ``name`` has no suffix. ``saved``
        counts figures, not files.
        """
        if self.save_folder is not None:
            save_figure(
                figure,
                self.save_folder / folder / name,
                formats=self.formats,
                pickle_file=self.pickle_file,
            )
            self.saved += 1
        # A kept figure is already in kept (see new), so it stays open.
        if not self.keep:
            # A figure without a window has no pyplot entry to close. Clearing it releases its
            # artists at once.
            figure.clear()


def draw_family_figures(
    source: UavFamilyResult | UavFigureData,
    *,
    save_folder: Path | None = None,
    assignment_figures: bool = False,
    search_metric_figures: bool = False,
    keep_figures: bool = True,
    product_views: Collection[int] = (),
    options: UavFigureOptions | None = None,
) -> tuple[Figure, ...]:
    """Draw the summary figures and, optionally, the case figures of a complete result.

    Parameters
    ----------
    source : UavFamilyResult or UavFigureData
        Complete result of :func:`uav_product_family.run`, or its figure data. A result is
        converted once with :func:`~_uav_product_family_results.uav_figure_data`.
    save_folder : pathlib.Path or None, default=None
        Folder of the figure files, one file per format of ``options.formats``; None saves
        nothing and draws only the per-product solution-space figures of ``product_views``.
    assignment_figures : bool, default=False
        Also draw one case figure per assignment of each family search that had a cost search,
        saved as ``component-<k>-<name>/<kind>/assignment-<n>``.
    search_metric_figures : bool, default=False
        Also draw the convergence figures of every SSO search, saved below
        ``product-<p>/box``, ``product-<p>/component``, and with the compensation study
        ``product-<p>/compensation``, and the evaluation count of each product of the
        compensation study (``product-<p>/compensation/evaluations-per-iteration``).
    keep_figures : bool, default=True
        Keep the summary figures open as pyplot figures and return them, also after they are
        saved: per component, the all-products solution-space figure, the cost figure, and
        the run-distribution figure. ``False`` releases each summary figure after it is saved.
    product_views : collection of int, default=()
        One-based products, each in ``1..len(products)``, whose solution-space figures are
        summary figures: they are drawn also without a save folder and, with
        ``keep_figures``, stay open. Each product adds one figure per component (five).
        The other per-product figures are saved and released at once.
    options : UavFigureOptions or None, default=None
        Display settings. None uses ``source.options.figures`` for a result and
        ``UavFigureOptions()`` for figure data.

    Returns
    -------
    tuple of Figure
        Summary figures kept open; empty with ``keep_figures=False``. Case figures are never
        returned.

    Raises
    ------
    ValueError
        If a result is not complete, if ``assignment_figures`` or ``search_metric_figures``
        is True without a save folder (each case figure is saved into ``save_folder`` and
        closed at once), or if a ``product_views`` entry is not a product number.

    Notes
    -----
    Pyplot interactive mode (``plt.ion()``) displays a figure when it is created, so the
    function draws with interactive mode off and restores the previous mode before it returns.
    No figure therefore displays during the call. A call that fails closes the summary figures
    that it created before the error propagates. The text size scales with
    ``options.figure_size`` (see :class:`~uav_product_family.UavFigureOptions`).

    The drawing order and the progress lines are fixed. With ``search_metric_figures``, the
    convergence figures are drawn first. Then, for each component in design-column order,
    the solution-space figures (``solution-spaces-all-products``, then
    ``solution-spaces-product-<p>`` for each one-based product ``p`` that is saved or in
    ``product_views``), the cost figure
    (``cost-vs-number-of-designs``), with ``assignment_figures`` the assignment
    figures of each family (box, component, then compensation), and with the metaheuristic
    study the run-distribution figure (``metaheuristic-run-distributions``). Each SSO search
    opens all its convergence views before it saves and closes them. Because this happens
    before the kept summary figures exist, and only the per-product solution-space figures of
    ``product_views`` are kept, the number of open pyplot figures stays at most 20, the limit
    above which Matplotlib warns (``figure.max_open_warning``), with one product view.

    The figure data holds each region as a polytope with precomputed faces, so the drawing
    computes no hull: it rebuilds the closed outline or the facet polygons from the faces.
    """
    if isinstance(source, UavFigureData):
        data = source
        settings = UavFigureOptions() if options is None else options
    else:
        if source.status != "complete" or source.component_family is None:
            raise ValueError("draw_family_figures needs a complete study result")
        settings = source.options.figures if options is None else options
        data = None
    if (assignment_figures or search_metric_figures) and save_folder is None:
        raise ValueError("case figures need a save folder: they are saved and closed at once")
    if data is None:
        assert isinstance(source, UavFamilyResult)
        data = uav_figure_data(source)
    views = frozenset(product_views)
    if not views <= set(range(1, len(data.products) + 1)):
        raise ValueError(
            f"product_views must hold product numbers from 1 to {len(data.products)}, "
            f"not {sorted(views)}"
        )
    summary = _FigureSink(save_folder, keep_figures, settings.formats, settings.pickle_file)
    # The case figures number in the hundreds; each one is saved and released at once.
    cases = _FigureSink(save_folder, False, settings.formats, settings.pickle_file)
    try:
        # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
        # a pyplot figure when it is created. It would display the kept summary figures before
        # the caller shows them, and the convergence figures, which are only saved, at all.
        # plt.ioff() turns it off here and restores it on exit. The figures, axes, and texts
        # are created inside the style context, because Matplotlib copies most settings when
        # it creates an artist. The text scales with the base size (see the Notes) of the
        # shared style, FONT_SIZE.
        base_size = FONT_SIZE * _text_scale(settings)
        with plt.ioff(), plt.rc_context(figure_style(font_size=base_size)):
            if search_metric_figures and data.search_metrics is not None:
                started = time.perf_counter()
                print("Drawing the convergence figures of every SSO search.", flush=True)
                _draw_search_metrics(cases, data, settings)
                print(f"Convergence figures: {time.perf_counter() - started:.1f} s.", flush=True)
            for index, component in enumerate(data.components):
                name = component.name
                started = time.perf_counter()
                print(f"Drawing the figures of component {name}.", flush=True)
                folder = f"component-{index + 1}-{name}"
                _draw_solution_spaces(summary, cases, data, index, folder, views, settings)
                _draw_cost_comparison(summary, data, index, folder, settings)
                if assignment_figures:
                    for family in component.families:
                        _draw_assignments(cases, data, family, index, folder, settings)
                if component.metaheuristic is not None:
                    _draw_run_distributions(summary, component.metaheuristic, folder, settings)
                print(
                    f"Figures of component {name}: {time.perf_counter() - started:.1f} s.",
                    flush=True,
                )
    except BaseException:
        # A failed call returns no figure, so the summary figures that it created, also one
        # that is not finished, do not stay open.
        for figure in summary.kept:
            plt.close(figure)
        raise
    if save_folder is not None:
        print(f"Saved {summary.saved + cases.saved} figures in {save_folder}.", flush=True)
    return tuple(summary.kept)


def _draw_hull(
    axes: Axes, hull: Hull, color: Color, *, fill: float, line_style: str, line_width: float
) -> None:
    """Draw a polytope into 2-D or 3-D axes; ``None`` draws nothing.

    ``fill`` is the face opacity in ``[0, 1]``; zero draws the edges only.
    """
    if hull is None:
        return
    vertices = hull.vertices
    polygons = hull.outlines()
    if vertices.shape[1] == 2:
        polygon = polygons[0]
        if fill > 0.0:
            axes.fill(polygon[:, 0], polygon[:, 1], color=color, alpha=fill, linewidth=0)
        axes.plot(polygon[:, 0], polygon[:, 1], color=color, linestyle=line_style, lw=line_width)
        return
    collection = Poly3DCollection(
        list(polygons),
        facecolor=color if fill > 0.0 else "none",
        edgecolor=color,
        alpha=None,
        linewidths=line_width * 0.3,
        linestyles=line_style,
    )
    if fill > 0.0:
        collection.set_facecolor((*_rgb(color), fill))
    if isinstance(axes, Axes3D):
        # The facet polygons have different vertex counts. The automatic limits of a 3-D
        # collection read its padded face array, so the vertices set the limits instead.
        axes.add_collection3d(collection, autolim=False)
        axes.auto_scale_xyz(vertices[:, 0], vertices[:, 1], vertices[:, 2], had_data=True)


def _rgb(color: Color) -> tuple[float, float, float]:
    """Return the red, green, and blue fractions in ``[0, 1]`` of a Matplotlib color."""
    from matplotlib.colors import to_rgb

    return to_rgb(color)


def _draw_box(
    axes: Axes,
    lower: FloatArray,
    upper: FloatArray,
    color: Color,
    style: str,
    *,
    line_width: float,
) -> None:
    """Draw the edges of an axis-aligned box into 2-D or 3-D axes as one line artist."""
    width = lower.size
    corners, edges = _box_edges(width)
    points = np.where(corners == 1, upper, lower)
    # One line holds every edge: the two end corners of each edge, then a NaN row. Matplotlib
    # draws no segment to or from a NaN row, so the edges stay separate. A dash pattern can
    # start each edge at another phase than a separate line would.
    segments = np.full((len(edges), 3, width), np.nan)
    segments[:, 0] = points[edges[:, 0]]
    segments[:, 1] = points[edges[:, 1]]
    path = segments.reshape(-1, width)
    if width == 3 and isinstance(axes, Axes3D):
        axes.plot(path[:, 0], path[:, 1], path[:, 2], color=color, ls=style, lw=line_width)
    else:
        axes.plot(path[:, 0], path[:, 1], color=color, ls=style, lw=line_width)


@functools.cache
def _box_edges(width: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return the corners and the edges of a box with ``width`` coordinates, read-only.

    Returns
    -------
    corners : ndarray of shape (2**width, width)
        One row per corner: 0 selects the lower bound of a coordinate, 1 the upper bound.
    edges : ndarray of shape (width * 2**(width - 1), 2)
        Corner index pairs that differ in exactly one coordinate.
    """
    corners = np.array(np.meshgrid(*[(0, 1)] * width, indexing="ij")).reshape(width, -1).T
    edges = [
        (first, second)
        for first in range(len(corners))
        for second in range(first + 1, len(corners))
        if np.sum(corners[first] != corners[second]) == 1
    ]
    pairs = np.array(edges, dtype=np.int64)
    # The cache shares these arrays between calls, so they are read-only.
    corners.setflags(write=False)
    pairs.setflags(write=False)
    return corners, pairs


def _new_axes(figure: Figure, width: int, *, zoom: float, scale: float) -> Axes:
    """Add the one axes of a figure; 3-D for three coordinates.

    A 3-D box takes ``zoom`` (a zoom below 1 leaves room for the axis names), and its label
    offsets scale with the text scale ``scale`` (:func:`_text_scale`).

    Notes
    -----
    Matplotlib places a 3-D tick label 8 points beyond its pad and a 3-D axis name 21 points
    beyond its label pad (``mpl_toolkits/mplot3d/axis3d.py``), and leaves both out of the
    constrained layout. These fixed offsets do not scale with the text. In a reduced figure,
    an axis name therefore reaches past the figure edge. The pads subtract the unscaled part
    of each offset, so the tick labels sit ``8 * scale`` points and the axis names
    ``29 * scale`` points beyond the axis.
    """
    axes: Axes = figure.add_subplot(projection="3d" if width == 3 else None)
    if isinstance(axes, Axes3D):
        axes.set_box_aspect(None, zoom=zoom)
        # A 3-D axis is short on the page: at most four ticks keep its labels apart, and the
        # tick labels sit close to the axis, so the axis names have room inside the figure.
        for axis in (axes.xaxis, axes.yaxis, axes.zaxis):
            axis.set_major_locator(tick_locator(3))
            # A rotated tick label reaches farther from its axis than its pad. The extra
            # 8 points (29 in all) keep the axis name clear of the tick labels.
            axis.labelpad = 29.0 * scale - 21.0
        axes.tick_params(pad=8.0 * scale - 8.0)
    return axes


def _label_axes(axes: Axes, name: ComponentName) -> None:
    """Label the axes of one component and turn on the grid."""
    labels = AXIS_LABELS[name]
    axes.set_xlabel(labels[0])
    axes.set_ylabel(labels[1])
    if len(labels) == 3 and isinstance(axes, Axes3D):
        axes.set_zlabel(labels[2])
    axes.grid(True)


def _draw_solution_spaces(
    summary: _FigureSink,
    cases: _FigureSink,
    data: UavFigureData,
    index: int,
    folder: str,
    product_views: frozenset[int],
    options: UavFigureOptions,
) -> None:
    """Draw the solution-space figures of one component: all products, then one per product.

    ``summary`` receives the all-products figure and the per-product figures of the one-based
    ``product_views``; ``cases`` receives the other per-product figures, which are drawn only
    with a save folder. ``index`` is the zero-based component index, and ``folder`` the
    relative output folder of the component. The module docstring describes the encoding.
    """
    component = data.components[index]
    name = component.name
    width = len(component.columns)
    products = data.products
    colors = [PRODUCT_COLORS[product] for product in range(len(products))]
    regions = [space.component for space in component.spaces]
    # The compensation spaces exist only with step 4, which adds its family search.
    compensation = (
        [space.compensation for space in component.spaces]
        if any(family.kind == "compensation" for family in component.families)
        else None
    )
    catalogue = component.catalogue_hull
    # The keys of the kinds of space are dark grey and drawn as the elements: line style,
    # line width, and fill opacity.
    neutral = _rgb(NEUTRAL_COLOR)
    kind_handles: list[Patch | Line2D] = [
        Line2D([], [], color=NEUTRAL_COLOR, ls="--", lw=1.8, label="Box-shaped"),
        Patch(facecolor=(*neutral, 0.15), edgecolor=NEUTRAL_COLOR, lw=1.2, label="Component"),
    ]
    if compensation is not None:
        kind_handles.append(
            Patch(
                facecolor=(*neutral, 0.3),
                edgecolor=NEUTRAL_COLOR,
                ls=":",
                lw=0.8,
                label="Compensation",
            )
        )
    kind_handles.append(Line2D([], [], color="black", lw=2.0, label="Physical feasibility"))
    # View 0 shows all products; view p shows product p (one-based).
    for view in range(len(products) + 1):
        summary_view = view == 0 or view in product_views
        if not summary_view and cases.save_folder is None:
            continue
        shown = range(len(products)) if view == 0 else (view - 1,)
        handles = kind_handles
        if view == 0:
            handles = [
                *(
                    Patch(facecolor=color, edgecolor=color, alpha=0.4, label=product)
                    for color, product in zip(colors, products, strict=True)
                ),
                *kind_handles,
            ]
        legend_columns = min(len(handles), 3 if view == 0 else 4)
        legend_rows = int(np.ceil(len(handles) / legend_columns))
        # A 2-D view takes the shape nearest to the height of its axes and its legend rows: the
        # golden landscape for one row, the ISO landscape for three; the axes take the added
        # height. The axis names of a 3-D view reach past its box on the right, so the width
        # limits the box to about a 5.1-inch square with a 10-point margin. The figure keeps
        # that square plus its title and legend bands (locked_aspect): added height cannot
        # reach the box.
        natural = 5.92 + 0.17 * legend_rows if width == 3 else 3.7 + 0.25 * legend_rows
        shape = nearest_shape_size(_FIGURE_WIDTH, natural, locked_aspect=width == 3)
        sink = summary if summary_view else cases
        figure = sink.new(*_size(*shape, options))
        figure.suptitle(
            f"Component {index + 1}: {name} solution spaces, "
            + ("all products" if view == 0 else products[view - 1])
        )
        axes = _new_axes(figure, width, zoom=1.0, scale=_text_scale(options))
        for product in shown:
            space = component.spaces[product]
            _draw_box(axes, space.box_lower, space.box_upper, colors[product], "--", line_width=1.8)
            _draw_hull(
                axes, regions[product], colors[product], fill=0.15, line_style="-", line_width=1.2
            )
            if compensation is not None:
                _draw_hull(
                    axes,
                    compensation[product],
                    colors[product],
                    fill=0.3,
                    line_style=":",
                    line_width=0.8,
                )
        _draw_hull(axes, catalogue, "black", fill=0.0, line_style="-", line_width=2.0)
        _label_axes(axes, name)
        figure.legend(handles=handles, loc="outside lower center", ncols=legend_columns)
        if width == 2:
            use_exact_decimal_ticks(figure)
        sink.finish(
            figure,
            folder,
            "solution-spaces-all-products" if view == 0 else f"solution-spaces-product-{view}",
        )


def _draw_cost_comparison(
    sink: _FigureSink,
    data: UavFigureData,
    index: int,
    folder: str,
    options: UavFigureOptions,
) -> None:
    """Draw the family cost of each assignment against its number of component designs.

    The module docstring describes the figure; ``UavFigureOptions.cost_parameters_in_title``
    selects the title.
    """
    component = data.components[index]
    name = component.name
    figure = sink.new(*_size(*_COST_FIGURE_SIZE, options))
    axes = figure.add_subplot()
    for family in component.families:
        label, marker, color, style = SERIES_STYLE[family.kind]
        # A finite cost belongs to a verified design.
        candidates = [item for item in family.assignments if np.isfinite(item.cost)]
        if not candidates:
            continue
        counts = np.array([max(candidate.groups) + 1 for candidate in candidates])
        costs = np.array([candidate.cost for candidate in candidates])
        axes.plot(counts, costs, marker, color=color, ls="none", ms=7, label=f"{label} assignments")
        unique = np.unique(counts)
        minima = [float(np.min(costs[counts == count])) for count in unique]
        axes.plot(unique, minima, color=color, ls=style, lw=2, label=f"{label} cheapest")
    independent_cost = component.independent_total_cost
    if np.isfinite(independent_cost):
        axes.plot(
            len(data.products),
            independent_cost,
            "x",
            color=NEUTRAL_COLOR,
            ms=10,
            mew=2,
            label="Independent designs",
        )
    if options.cost_parameters_in_title:
        axes.set_title(
            f"{name}: e = {data.economies_of_scale_factor:.4g}, complexity cost "
            f"{component.complexity_cost:.4g}"
        )
    else:
        axes.set_title(f"{name}: cost against the number of designs")
    axes.set_xlabel("Number of component designs")
    axes.set_ylabel("Cost [$]")
    # Design counts are whole numbers, also when only one count occurs.
    axes.xaxis.set_major_locator(tick_locator(integer=True, min_n_ticks=1))
    axes.grid(True)
    axes.legend(loc="best")
    use_exact_decimal_ticks(figure)
    sink.finish(figure, folder, "cost-vs-number-of-designs")


def _draw_assignments(
    sink: _FigureSink,
    data: UavFigureData,
    family: FamilyGeometry,
    index: int,
    folder: str,
    options: UavFigureOptions,
) -> None:
    """Draw one figure per searched assignment of one component of one family search.

    The module docstring describes the figure. Assignments without a cost search (an empty
    group intersection or a failed pattern) are not drawn. The title gives the one-based group
    label of each product and the cost, or ``unavailable``.
    """
    component = data.components[index]
    name = component.name
    catalogue = component.catalogue_hull
    width = len(component.columns)
    products = data.products
    # The solution space of each product in the kind of this family search.
    product_hulls = (
        None
        if family.kind == "box"
        else [
            space.component if family.kind == "component" else space.compensation
            for space in component.spaces
        ]
    )
    for number, candidate in enumerate(family.assignments, start=1):
        if not candidate.searched:
            continue
        labels = candidate.groups
        number_of_groups = max(labels) + 1
        # The full width holds the legend in two columns below the axes. The legend has one
        # entry per group and up to four keys; each legend row adds height, and the figure
        # takes the nearest shape. The width limits a 3-D box, so a taller shape would only
        # leave a blank band (locked_aspect).
        legend_rows = int(np.ceil((number_of_groups + 4) / 2))
        natural = nearest_shape_size(
            _FIGURE_WIDTH, 4.2 + 0.25 * legend_rows, locked_aspect=width == 3
        )
        figure = sink.new(*_size(*natural, options))
        axes = _new_axes(figure, width, zoom=0.8, scale=_text_scale(options))
        for product in range(len(products)):
            color = PRODUCT_COLORS[labels[product]]
            if product_hulls is None:
                space = component.spaces[product]
                _draw_box(axes, space.box_lower, space.box_upper, color, "-", line_width=1.0)
            else:
                _draw_hull(
                    axes, product_hulls[product], color, fill=0.1, line_style="-", line_width=1.0
                )
        _draw_hull(axes, catalogue, "black", fill=0.0, line_style="-", line_width=1.5)
        cost = candidate.cost
        design = candidate.design
        # Only a checked, finite, complete design is an optimized design.
        optimized = (
            bool(np.isfinite(cost))
            and design is not None
            and design.size == number_of_groups * width
            and bool(np.all(np.isfinite(design)))
        )
        drew_bounds = drew_start = False
        for group, bounds in enumerate(candidate.group_bounds):
            color = PRODUCT_COLORS[group]
            points: list[tuple[FloatArray, str]] = []
            if bounds is not None:
                lower, upper, start = bounds.lower, bounds.upper, bounds.start
                _draw_box(axes, lower, upper, color, "--", line_width=1.8)
                drew_bounds = True
                if start is not None and np.all(np.isfinite(start)):
                    points.append((start, "x"))
                    drew_start = True
            if optimized and design is not None:
                points.append((design[group * width : (group + 1) * width], "o"))
            for point, marker in points:
                if width == 3 and isinstance(axes, Axes3D):
                    axes.plot([point[0]], [point[1]], [point[2]], marker, color=color, ms=7, mew=2)
                else:
                    axes.plot([point[0]], [point[1]], marker, color=color, ms=7, mew=2)
        groups_text = ", ".join(str(label + 1) for label in labels)
        axes.set_title(
            f"{name}, {SERIES_STYLE[family.kind][0]}\ngroups [{groups_text}]; "
            f"cost {f'{cost:.4g}' if np.isfinite(cost) else 'unavailable'}"
        )
        _label_axes(axes, name)
        # Label-only legend entries: one per group with its members, then the neutral keys of
        # the drawn elements.
        handles: list[Patch | Line2D] = [
            Patch(
                facecolor=(*_rgb(PRODUCT_COLORS[group]), 0.1),
                edgecolor=PRODUCT_COLORS[group],
                # A group of many products wraps, so the legend keeps two columns.
                label=textwrap.fill(
                    f"Group {group + 1}: "
                    + ", ".join(
                        product
                        for product, label in zip(products, labels, strict=True)
                        if label == group
                    ),
                    width=34,
                ),
            )
            for group in range(number_of_groups)
        ]
        if drew_bounds:
            handles.append(
                Line2D([], [], color=NEUTRAL_COLOR, ls="--", lw=1.8, label="Group bounds")
            )
        if drew_start:
            handles.append(
                Line2D(
                    [], [], color=NEUTRAL_COLOR, marker="x", ls="none", ms=7, mew=2, label="Start"
                )
            )
        if optimized:
            handles.append(
                Line2D(
                    [],
                    [],
                    color=NEUTRAL_COLOR,
                    marker="o",
                    ls="none",
                    ms=7,
                    mew=2,
                    label="Optimized design",
                )
            )
        if catalogue is not None:
            handles.append(Line2D([], [], color="black", lw=1.5, label="Physical feasibility"))
        # Inside the axes, the legend would cover the regions: a 3-D view has no free corner,
        # and a 2-D view has up to nine entries. The constrained layout reserves rows for it
        # below the axes.
        figure.legend(handles=handles, loc="outside lower center", ncols=2)
        if not isinstance(axes, Axes3D):
            use_exact_decimal_ticks(figure)
        sink.finish(figure, f"{folder}/{family.kind}", f"assignment-{number}")


def _draw_run_distributions(
    sink: _FigureSink, study: MetaheuristicSummary, folder: str, options: UavFigureOptions
) -> None:
    """Draw the cost, assignment-count, and runtime distributions of the metaheuristic runs.

    The cost panel has a solid ``Best`` line, and the cost and runtime panels have a dashed
    ``Median`` line (``UavFigureOptions.metaheuristic_median``). A panel without values shows
    ``No finite results``.

    Notes
    -----
    The cost and runtime panels use the square-root rule for the number of bins, at most 10.
    The assignment counts are integers, so their panel uses unit bins centered on the
    integers; the square-root rule would merge neighboring counts into one fractional bin.
    Nearly equal large values, such as converged final costs, get a tick offset under the
    right end of their axis; the axis label of that panel then moves below it, so the offset
    and the label do not overlap.
    """
    costs = study.costs
    finite = costs[np.isfinite(costs)]
    counts = study.finite_cost_assignments.astype(np.float64)
    show_median = options.metaheuristic_median
    # Each panel: values, x label, best line, median line, and bins (None: the square-root rule).
    panels: list[tuple[FloatArray, str, float, float | None, list[float] | None]] = [
        (
            finite,
            "Final cost [$]",
            study.best_cost,
            float(np.median(finite)) if show_median and finite.size else None,
            None,
        ),
        (
            counts,
            "Finite-cost assignments",
            np.nan,
            None,
            np.arange(np.min(counts) - 0.5, np.max(counts) + 1.5, 1.0).tolist()
            if counts.size
            else None,
        ),
    ]
    if options.metaheuristic_runtime:
        panels.append(
            (
                study.runtimes,
                "Runtime [s]",
                np.nan,
                study.runtime_median if show_median else None,
                None,
            )
        )
    # One histogram per row at the full width, so each value axis has room for its ticks.
    figure = sink.new(*_size(*nearest_shape_size(_FIGURE_WIDTH, 2.0 * len(panels) + 0.4), options))
    figure.suptitle(
        f"{study.name} metaheuristic runs (N = {costs.size}, failed = "
        f"{costs.size - study.finite_runs})"
    )
    for number, (values, label, best, median, bins) in enumerate(panels, start=1):
        axes = figure.add_subplot(len(panels), 1, number)
        if values.size == 0:
            axes.text(
                0.5,
                0.5,
                "No finite results",
                ha="center",
                transform=axes.transAxes,
                color=NEUTRAL_COLOR,
                fontsize=text_size("legend"),
            )
            axes.set_axis_off()
            continue
        heights, _, _ = axes.hist(
            values,
            bins=min(10, max(1, int(np.ceil(np.sqrt(values.size))))) if bins is None else bins,
            color=TOL_BRIGHT["blue"],
            edgecolor="white",
        )
        if bins is not None:
            # Unit bins hold whole counts, so the ticks are whole numbers, also when only one
            # count occurs.
            axes.xaxis.set_major_locator(tick_locator(integer=True, min_n_ticks=1))
        if np.isfinite(best):
            axes.axvline(best, color=NEUTRAL_COLOR, lw=1.5, label="Best")
        if median is not None and np.isfinite(median):
            axes.axvline(median, color=NEUTRAL_COLOR, ls="--", lw=1.5, label="Median")
        axes.set_xlabel(label)
        # Nearly equal large values, such as the final costs of converged runs, get a tick
        # offset (for example +3.58e7) under the right end of the axis. It sits on the row of
        # the axis label, so the label must move below the offset text.
        formatter = axes.xaxis.get_major_formatter()
        if isinstance(formatter, ScalarFormatter):
            formatter.set_locs(axes.xaxis.get_majorticklocs().tolist())
            if formatter.get_offset():
                offset_size = float(axes.xaxis.get_offset_text().get_fontsize())
                axes.xaxis.labelpad += axes.xaxis.OFFSETTEXTPAD + 1.5 * offset_size
        axes.set_ylabel("Number of runs")
        # Run counts are whole numbers.
        axes.yaxis.set_major_locator(tick_locator(integer=True))
        axes.grid(True)
        if axes.get_legend_handles_labels()[0]:
            # The top 40 % of the panel stays free of bars, so the legend covers none.
            axes.set_ylim(0.0, float(np.max(heights)) / 0.6)
            axes.legend(loc="upper right")
    sink.finish(figure, folder, "metaheuristic-run-distributions")


def _draw_search_metrics(sink: _FigureSink, data: UavFigureData, options: UavFigureOptions) -> None:
    """Draw the convergence figures of every SSO search and the compensation counts.

    ``sink`` has a save folder and keeps no figure. The views draw the plain run histories
    with the target purity of each search; the study keeps no per-iteration box, so the views
    draw no ``IntervalBounds``. The SSO plotting functions return pyplot figures, and each one
    is saved and closed at once.
    """
    assert data.search_metrics is not None and sink.save_folder is not None
    for product, runs in enumerate(data.search_metrics, start=1):
        assert isinstance(runs.box.metrics, BoxRunMetrics)
        assert isinstance(runs.component.metrics, ComponentRunMetrics)
        box_figures = plot_box_metrics(
            runs.box.metrics,
            target_accepted_fraction=runs.box.target_accepted_fraction,
            save_folder=_metric_folder(sink.save_folder, product, "box"),
            close_after_saving=True,
            save_options={"formats": options.formats, "pickle_file": options.pickle_file},
        )
        component_figures = plot_component_metrics(
            runs.component.metrics,
            target_accepted_fraction=runs.component.target_accepted_fraction,
            save_folder=_metric_folder(sink.save_folder, product, "component"),
            close_after_saving=True,
            save_options={"formats": options.formats, "pickle_file": options.pickle_file},
        )
        sink.saved += len(box_figures) + len(component_figures)
        if runs.compensation is not None:
            assert isinstance(runs.compensation.metrics, ComponentRunMetrics)
            compensation_figures = plot_component_metrics(
                runs.compensation.metrics,
                target_accepted_fraction=runs.compensation.target_accepted_fraction,
                save_folder=_metric_folder(sink.save_folder, product, "compensation"),
                close_after_saving=True,
                save_options={"formats": options.formats, "pickle_file": options.pickle_file},
            )
            sink.saved += len(compensation_figures)
        series = runs.compensation_evaluations
        if series is not None:
            figure = sink.new(*_size(*figure_size("golden_landscape"), options))
            axes = figure.add_subplot()
            axes.plot(
                np.arange(1, series.iteration_evaluations.size + 1),
                series.iteration_evaluations,
                "--.",
                color=TOL_BRIGHT["blue"],
                ms=8,
            )
            end = series.exploration_end
            # The boundary line is drawn only when a consolidation iteration follows.
            if end is not None and end + 1 < series.iteration_evaluations.size:
                axes.axvline(end + 1.5, color=NEUTRAL_COLOR, ls="--")
            subtotal = (
                "no available counts"
                if series.observed_subtotal is None
                else f"observed subtotal {series.observed_subtotal}"
            )
            axes.set_title(f"Compensation evaluations per iteration ({subtotal})")
            axes.set_xlabel("Iteration")
            axes.set_ylabel("Base-model evaluations")
            axes.grid(True)
            sink.finish(figure, f"product-{product}/compensation", "evaluations-per-iteration")


def _metric_folder(save_folder: Path, product: int, kind: str) -> Path:
    """Create and return ``save_folder/product-<product>/<kind>`` (one-based ``product``)."""
    folder = save_folder / f"product-{product}" / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder
