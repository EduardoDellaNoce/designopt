# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the figures of a quadrotor product-family study.

:func:`draw_family_figures` draws the summary figures of a result of
:func:`uav_product_family.run`, or of its figure data (:class:`UavFigureData`, also read back from
``Results.json``): for each component, the solution spaces of all products and of
each product, and the family cost against the number of component designs; with the
metaheuristic study, a run-distribution figure. It also draws two groups of case figures:
with ``assignment_figures``, one figure per searched assignment of each family search; with
``search_metric_figures``, the convergence figures of every SSO search (with the compensation
study also of its A-space searches) and the evaluation count of each product of the
compensation study.

With a save folder, every figure is saved once per format of ``UavFigureOptions.formats``,
with the same name: by default as a Portable Network Graphics (PNG) file at 200 dots per inch
and a Portable Document Format (PDF) file; Scalable Vector Graphics (SVG) is the third choice.
Each saved figure also gets the editable figure file ``<name>.pickle.gz``, unless
``UavFigureOptions.pickle_file`` is false.
The SSO convergence views use the same formats. The summary figures can also stay open
(``keep_figures``). They are then pyplot figures, so ``plt.show()`` displays them. The case
figures number in the hundreds, so each one is saved and closed at once: they need a save
folder and never stay open. This module never calls ``plt.show()``;
:func:`uav_product_family.run` decides when to show. The drawing runs with pyplot interactive
mode off, so no figure displays before that step, also after ``plt.ion()``. Importing this
module imports Matplotlib.

The display record :class:`~uav_product_family.UavFigureOptions` sets the sizes and the
display toggles. Its ``figure_size`` is the size of the cost figure; every other figure keeps
its proportion to it, and the text size scales with it. The figures use the shared figure style
(:func:`designoptpy.core.plotting.style.figure_style`) and its color roles: green marks only
good and red only bad designs, so no figure of this module uses them. Products, and the
groups of an assignment figure, take :data:`PRODUCT_COLORS` (the four item colors, then dark
grey). The kinds of solution space differ by line style: dashed for the box solution space,
solid for the component solution space, and dotted for the compensation space. Reference
lines, neutral legend keys, and the independent designs are dark grey; the catalogue hull is
black.
"""

from __future__ import annotations

import functools
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import NDArray

from designoptpy.core.plotting import save_figure
from designoptpy.core.plotting.style import (
    GOLDEN_RATIO,
    ITEM_COLORS,
    NEUTRAL_COLOR,
    TOL_BRIGHT,
    figure_size,
    figure_style,
)
from designoptpy.sso import BoxRunMetrics, ComponentRunMetrics
from designoptpy.sso.plotting import plot_box_metrics, plot_component_metrics

if TYPE_CHECKING or __package__:
    from .quadrotor_uav import ComponentName
    from .uav_product_family import FigureFormat, UavFamilyResult, UavFigureOptions
    from .uav_product_family_results import (
        FamilyGeometry,
        MetaheuristicSummary,
        Polytope,
        UavFigureData,
        uav_figure_data,
    )
else:
    from quadrotor_uav import ComponentName
    from uav_product_family import FigureFormat, UavFamilyResult, UavFigureOptions
    from uav_product_family_results import (
        FamilyGeometry,
        MetaheuristicSummary,
        Polytope,
        UavFigureData,
        uav_figure_data,
    )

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
#: the four item colors (blue, cyan, yellow, purple), then dark grey. None is green or red,
#: which mark only good and bad designs. The figure-data decoder of the results module admits
#: at most ``MAXIMUM_PRODUCTS`` (five) products, one per color.
PRODUCT_COLORS: Final[tuple[str, ...]] = (*ITEM_COLORS, NEUTRAL_COLOR)
#: Display name, marker, color, and line style of each family search in the cost figure. The
#: line styles are those of the kinds of space in the solution-space figures.
SERIES_STYLE: Final[dict[str, tuple[str, str, str, str]]] = {
    "box": ("Box-shaped", "s", TOL_BRIGHT["yellow"], "--"),
    "component": ("Component", "o", TOL_BRIGHT["blue"], "-"),
    "compensation": ("Component + compensation", "D", TOL_BRIGHT["purple"], ":"),
}
#: Default size of the cost figure in inches, a golden landscape of 6.4 by 3.955 inches;
#: ``UavFigureOptions.figure_size`` replaces it and scales every other figure in proportion.
_COST_FIGURE_SIZE: Final[tuple[float, float]] = figure_size("landscape")


def _size(width: float, height: float, options: UavFigureOptions) -> tuple[float, float]:
    """Return the size of a figure under the base size of the display settings.

    Parameters
    ----------
    width, height : float
        Default size of the figure in inches, positive.
    options : UavFigureOptions
        Display settings; ``figure_size`` is the size of the cost figure or ``None``.

    Returns
    -------
    tuple of (float, float)
        ``(width, height)`` for ``figure_size=None``; else ``width * W / 6.4`` and
        ``height * H / 3.955`` for ``figure_size=(W, H)``, so the cost figure gets ``(W, H)``
        and every other figure keeps its proportion to it.
    """
    if options.figure_size is None:
        return width, height
    base_width, base_height = options.figure_size
    return (
        width * base_width / _COST_FIGURE_SIZE[0],
        height * base_height / _COST_FIGURE_SIZE[1],
    )


def _text_scale(options: UavFigureOptions) -> float:
    """Return the factor of the text size under the base size of the display settings.

    Parameters
    ----------
    options : UavFigureOptions
        Display settings; ``figure_size`` is the size of the cost figure or ``None``.

    Returns
    -------
    float
        Positive factor: 1 for ``figure_size=None``; else ``min(W / 6.4, H / 3.955)`` for
        ``figure_size=(W, H)``, the smaller of the two scale factors of :func:`_size`. For
        example, 0.5 for ``(3.2, 2.2)`` and 2 for ``(12.8, 7.91)``.

    Notes
    -----
    The text of every figure is 12 points times this factor (see
    :func:`draw_family_figures`). The smaller factor keeps text that fits the default figure
    inside the scaled figure in both directions.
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
    not count toward the open pyplot figures. With a save folder, each figure is saved in every
    requested format before it is kept or released.
    """

    def __init__(
        self,
        save_folder: Path | None,
        keep: bool,
        formats: tuple[FigureFormat, ...],
        pickle_file: bool,
    ) -> None:
        """Store the save folder, the keep rule, and the file formats.

        Parameters
        ----------
        save_folder : pathlib.Path or None
            Folder of the saved files; ``None`` saves nothing.
        keep : bool
            Keep the figures open as pyplot figures and collect them in ``kept`` when they are
            created, also after saving. ``False`` releases each figure after it is saved.
        formats : tuple of {"png", "pdf", "svg"}
            File formats of each saved figure, nonempty.
        pickle_file : bool
            Also write the editable figure file ``<name>.pickle.gz`` of each saved figure.

        Returns
        -------
        None
            No return value.
        """
        self.save_folder = save_folder
        self.keep = keep
        self.formats = formats
        self.pickle_file = pickle_file
        self.kept: list[Figure] = []
        self.saved = 0

    def new(self, width: float, height: float) -> Figure:
        """Return a new figure of the given size in inches.

        Parameters
        ----------
        width, height : float
            Positive figure size in inches.

        Returns
        -------
        Figure
            Pyplot figure, also added to ``kept``, when the sink keeps its figures, else a
            figure without a window.
        """
        if self.keep:
            figure = plt.figure(figsize=(width, height), layout="constrained")
            self.kept.append(figure)
            return figure
        return Figure(figsize=(width, height), layout="constrained")

    def finish(self, figure: Figure, folder: str, name: str) -> None:
        """Save the figure as ``folder/name.<format>`` when saving, then keep or release it.

        Parameters
        ----------
        figure : Figure
            Finished figure.
        folder : str
            Relative subfolder of the save folder.
        name : str
            File name without suffix.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        :func:`~designoptpy.core.plotting.save_figure` writes one file per format at 200 dots
        per inch, each showing the whole figure, and with ``pickle_file`` the editable figure
        file ``<name>.pickle.gz``. It renders every format before it replaces a file, so a
        failed export leaves no partial set. ``saved`` counts figures, not files.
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
    options: UavFigureOptions | None = None,
) -> tuple[Figure, ...]:
    """Draw the summary figures and, optionally, the case figures of a complete result.

    Parameters
    ----------
    source : UavFamilyResult or UavFigureData
        Complete result of :func:`uav_product_family.run`, or its figure data. A result is
        converted once with :func:`~uav_product_family_results.uav_figure_data`; every
        drawing function reads only the figure data.
    save_folder : pathlib.Path or None, default=None
        Folder of the figure files, one file per format of ``options.formats`` (PNG and PDF by
        default); ``None`` saves nothing.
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
        saved. ``False`` releases each summary figure after it is saved.
    options : UavFigureOptions or None, default=None
        Display settings: the base size, the file formats, and the median, runtime, and
        cost-title toggles. ``None`` uses ``source.options.figures`` for a result and
        ``UavFigureOptions()`` for figure data.

    Returns
    -------
    tuple of Figure
        Summary figures kept open; empty with ``keep_figures=False``. Case figures are never
        returned.

    Raises
    ------
    ValueError
        If a result is not complete, or if ``assignment_figures`` or
        ``search_metric_figures`` is True without a save folder: each case figure is saved
        into ``save_folder`` and closed at once.

    Notes
    -----
    The function never calls ``plt.show()``; the caller shows the returned figures. Pyplot
    interactive mode (``plt.ion()``) displays a figure when it is created, so the function
    draws with interactive mode off and restores the previous mode before it returns. No
    figure therefore displays during the call. A call that fails closes the summary figures
    that it created before the error propagates. Every figure is drawn inside
    ``plt.rc_context(figure_style(font_size=...))``, with the text size of the next paragraph.

    The drawing order and the progress lines are fixed. With ``search_metric_figures``, the
    convergence figures are drawn first. Then, for each component in design-column order,
    the solution-space figure, the cost figure, with ``assignment_figures`` the assignment
    figures of each family (box, component, then compensation), and with the metaheuristic
    study the run-distribution figure. Each SSO search opens all its convergence views
    before it saves and closes them. When this happens before the kept summary figures exist,
    the number of open pyplot figures stays below 20, the limit above which Matplotlib warns
    (``figure.max_open_warning``).

    Sizes: ``options.figure_size = (W, H)`` scales every figure width by ``W / 6.4`` and every
    height by ``H / 3.955``, so the cost figure has the size ``(W, H)`` and every other figure
    keeps its proportion to it. The text scales with the figure: the base text size is
    ``12 * min(W / 6.4, H / 3.955)`` points (:func:`_text_scale`), so the default size keeps
    12 points and ``(3.2, 2.2)`` gives 6 points. A figure at another base size is then close to
    the default figure drawn larger or smaller, and the text keeps its share of the figure.
    This rule is needed for the 3-D figures: Matplotlib leaves the labels of 3-D axes out of
    the constrained layout (``mpl_toolkits/mplot3d/axis3d.py``, ``Axis.get_tightbbox`` with
    ``for_layout_only``), so the layout reserves no room for them. At a fixed text size, the
    labels of a small figure reach the legend below the axes or the title of the next tile.
    Tradeoff: markers, line widths, tick lengths, and layout pads keep their point sizes, so
    they are relatively larger in a smaller figure. For the same reason, a reduced 3-D
    solution-space figure gets a small right margin (:func:`_draw_solution_spaces`). The SSO
    convergence views keep their own sizes and their own style.

    Every drawing function reads only the figure data, so a redraw from a results file draws
    the figures of the run. The figure data holds each region as a polytope: a planar region
    enumerates the intersections of its planes
    (:meth:`~designoptpy.sso.PlanarRegion.convex_hull`), and a convex hull of these vertices
    gives the drawn faces. The catalogue hull (black) comes from its facets by half-space
    intersection. The drawing computes no hull: it rebuilds the closed outline or the facet
    polygons from the faces.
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
    summary = _FigureSink(save_folder, keep_figures, settings.formats, settings.pickle_file)
    # The case figures number in the hundreds; each one is saved and released at once.
    cases = _FigureSink(save_folder, False, settings.formats, settings.pickle_file)
    try:
        # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
        # a pyplot figure when it is created. It would display the kept summary figures before
        # the caller shows them, and the convergence figures, which are only saved, at all.
        # plt.ioff() turns it off here and restores it on exit. The figures, axes, and texts
        # are created inside the style context, because Matplotlib copies most settings when
        # it creates an artist. The text scales with the base size (see the Notes); 12 points
        # is the default text size of the shared style.
        with plt.ioff(), plt.rc_context(figure_style(font_size=12.0 * _text_scale(settings))):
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
                _draw_solution_spaces(summary, data, index, folder, settings)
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
    """Draw a reconstructed hull into 2-D or 3-D axes.

    Parameters
    ----------
    axes : Axes
        Target axes; 3-D axes for three coordinates.
    hull : Polytope or None
        Drawn convex polytope; ``None`` draws nothing. Its faces give the closed 2-D outline or
        the 3-D facet polygons (:meth:`~uav_product_family_results.Polytope.outlines`).
    color : str
        Edge and face color.
    fill : float
        Face opacity in ``[0, 1]``.
    line_style : str
        Matplotlib line style of the edges.
    line_width : float
        Edge width in points.

    Returns
    -------
    None
        No return value.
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
    """Return the red, green, and blue fractions of a Matplotlib color.

    Parameters
    ----------
    color : str
        Matplotlib color.

    Returns
    -------
    tuple of float
        Fractions in ``[0, 1]``.
    """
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
    """Draw the edges of an axis-aligned box into 2-D or 3-D axes as one line artist.

    Parameters
    ----------
    axes : Axes
        Target axes.
    lower, upper : ndarray of shape (2,) or (3,)
        Box bounds.
    color : str
        Edge color.
    style : str
        Matplotlib line style.
    line_width : float
        Edge width in points, positive: 1.8 for a box solution space and for group bounds,
        1.0 for a product box of an assignment figure.

    Returns
    -------
    None
        No return value.
    """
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
    """Return the corners and the edges of a box with ``width`` coordinates.

    Parameters
    ----------
    width : int
        Number of box coordinates, 2 or 3 in the figures.

    Returns
    -------
    corners : ndarray of shape (2**width, width)
        One row per corner: 0 selects the lower bound of a coordinate, 1 the upper bound.
    edges : ndarray of shape (width * 2**(width - 1), 2)
        Corner index pairs that differ in exactly one coordinate: 4 edges in two dimensions,
        12 in three. The function computes them once per width (read-only arrays).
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


def _new_axes(figure: Figure, rows: int, columns: int, index: int, width: int) -> Axes:
    """Add 2-D or 3-D axes to a figure grid.

    Parameters
    ----------
    figure : Figure
        Target figure.
    rows, columns, index : int
        Grid shape and one-based tile index.
    width : int
        Number of component coordinates (2 or 3).

    Returns
    -------
    Axes
        New axes; 3-D for three coordinates.
    """
    axes: Axes = figure.add_subplot(rows, columns, index, projection="3d" if width == 3 else None)
    if isinstance(axes, Axes3D):
        # A smaller 3-D box leaves room for the axis labels inside the tile.
        axes.set_box_aspect(None, zoom=0.8)
    return axes


def _label_axes(axes: Axes, name: ComponentName) -> None:
    """Label the axes of one component and turn on the grid.

    Parameters
    ----------
    axes : Axes
        Target axes.
    name : ComponentName
        Component type.

    Returns
    -------
    None
        No return value.
    """
    labels = AXIS_LABELS[name]
    axes.set_xlabel(labels[0])
    axes.set_ylabel(labels[1])
    if len(labels) == 3 and isinstance(axes, Axes3D):
        axes.set_zlabel(labels[2])
    axes.grid(True)


def _draw_solution_spaces(
    sink: _FigureSink,
    data: UavFigureData,
    index: int,
    folder: str,
    options: UavFigureOptions,
) -> None:
    """Draw the solution spaces of one component: all products, then each product.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the call.
    data : UavFigureData
        Figure data of the study.
    index : int
        Zero-based component index.
    folder : str
        Relative output folder of the component.
    options : UavFigureOptions
        Display settings; ``figure_size`` scales the figure (:func:`_size`).

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The color names the product (:data:`PRODUCT_COLORS`). A dashed outline is the box solution
    space, a filled region with a solid outline the component solution space, and a darker
    filled region with a dotted outline the compensation space. The black solid line is the
    catalogue hull. One legend below the tiles explains the encoding of all tiles; its keys
    for the kinds of space are dark grey.

    Matplotlib places a 3-D axis label about 25 points beyond its axis line (the label pad of
    4 points plus a fixed offset of 21 points in ``mpl_toolkits/mplot3d/axis3d.py``) and
    leaves the label out of the constrained layout. The tiles and the text scale with the base
    size (:func:`_text_scale`), but this offset does not. Below the default size, the z label
    of the right column therefore reaches past the right edge of the figure. A right margin
    of the unscaled part of the offset, ``(1 - scale) * 25`` points, keeps it inside: about
    12 points at ``figure_size=(3.2, 2.2)``, none at the default size and above.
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
    tile_columns = 3 if width == 2 else 2
    tile_rows = int(np.ceil((len(products) + 1) / tile_columns))
    figure = sink.new(
        *_size(4.2 * tile_columns, (3.6 if width == 2 else 4.6) * tile_rows + 0.8, options)
    )
    figure.suptitle(f"Component {index + 1}: {name} solution spaces")
    for tile in range(len(products) + 1):
        axes = _new_axes(figure, tile_rows, tile_columns, tile + 1, width)
        shown = range(len(products)) if tile == 0 else (tile - 1,)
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
        axes.set_title("All products" if tile == 0 else products[tile - 1])
    handles: list[Patch | Line2D] = [
        Patch(facecolor=color, edgecolor=color, alpha=0.4, label=product)
        for color, product in zip(colors, products, strict=True)
    ]
    # The keys of the kinds of space are dark grey and drawn as the elements: line style,
    # line width, and fill opacity.
    neutral = _rgb(NEUTRAL_COLOR)
    handles.append(Line2D([], [], color=NEUTRAL_COLOR, ls="--", lw=1.8, label="Box-shaped"))
    handles.append(
        Patch(facecolor=(*neutral, 0.15), edgecolor=NEUTRAL_COLOR, lw=1.2, label="Component")
    )
    if compensation is not None:
        handles.append(
            Patch(
                facecolor=(*neutral, 0.3),
                edgecolor=NEUTRAL_COLOR,
                ls=":",
                lw=0.8,
                label="Compensation",
            )
        )
    handles.append(Line2D([], [], color="black", lw=2.0, label="Physical feasibility"))
    figure.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 5))
    if width == 3:
        # The z label of the right column lies beyond the layout box (see the Notes). The
        # layout area (rect, in figure fractions) stops (1 - text scale) * 25 points short of
        # the right edge; the default size has no margin.
        margin = max(0.0, 1.0 - _text_scale(options)) * 25.0 / 72.0
        figure.set_layout_engine(
            "constrained", rect=(0.0, 0.0, 1.0 - margin / figure.get_figwidth(), 1.0)
        )
    sink.finish(figure, folder, "solution-spaces")


def _draw_cost_comparison(
    sink: _FigureSink,
    data: UavFigureData,
    index: int,
    folder: str,
    options: UavFigureOptions,
) -> None:
    """Draw the family cost of each assignment against its number of component designs.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the call.
    data : UavFigureData
        Figure data of the study.
    index : int
        Zero-based component index.
    folder : str
        Relative output folder of the component.
    options : UavFigureOptions
        Display settings: the figure size (default ``(6.4, 3.955)`` inches) and
        ``cost_parameters_in_title``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each marker is one assignment with a finite cost; each line joins the cheapest assignment
    of each number of designs. The families keep the order box, component, compensation, and
    the line styles of their kinds of space (dashed, solid, dotted). The dark grey cross marks
    the cost of the independent designs, one per product, when that cost is finite. The
    title states the economies-of-scale exponent ``e`` and the complexity cost with four
    significant digits (``cost_parameters_in_title``), or ``cost against the number of
    designs``.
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
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(True)
    axes.legend(loc="best", fontsize="small")
    sink.finish(figure, folder, "cost-vs-number-of-designs")


def _draw_assignments(
    sink: _FigureSink,
    data: UavFigureData,
    family: FamilyGeometry,
    index: int,
    folder: str,
    options: UavFigureOptions,
) -> None:
    """Draw one figure per solved assignment of one component of one family search.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the call.
    data : UavFigureData
        Figure data of the study.
    family : FamilyGeometry
        Assignments of the component in one family search.
    index : int
        Zero-based component index.
    folder : str
        Relative output folder of the component.
    options : UavFigureOptions
        Display settings; ``figure_size`` scales the figure (default ``(4.8, 4.8)`` inches, a
        square, for three coordinates and ``(6.4, 5.0)`` inches for two).

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each group ``g`` (zero-based) of the assignment has one color, ``PRODUCT_COLORS[g]``. The
    figure draws the solution space of each product in the color of its group: the product
    box (box family, outline only) or the planar region (fill 0.1). So the members of one
    group share one color, and the legend names them. For each group, it draws the group
    bounds (dashed), the start (cross), and the optimized design (circle). A group whose
    members match no pattern row of the commonality check has no bounds and no start, and
    draws neither. The optimized design is drawn only when the candidate cost is finite and
    the design is finite and complete, so the figure states only verified facts. The title
    gives the one-based group label of each product and the cost with four significant
    digits, or ``unavailable``. A 2-D figure places the legend at the best free spot inside
    the axes; a 3-D figure puts it in two columns below the axes, because a 3-D view leaves
    no free corner. Assignments without a cost search (an empty group intersection or a
    failed pattern) are not drawn.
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
        # A three-dimensional view is square. A two-coordinate view keeps 6.4 by 5.0 inches: its
        # axes have different units, and its legend of up to nine entries lies inside them.
        figure = sink.new(*_size(*(figure_size("square") if width == 3 else (6.4, 5.0)), options))
        axes = _new_axes(figure, 1, 1, 1, width)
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
            f"{name}, {SERIES_STYLE[family.kind][0]}: groups [{groups_text}]; "
            f"cost {f'{cost:.4g}' if np.isfinite(cost) else 'unavailable'}",
            fontsize="small",
        )
        _label_axes(axes, name)
        # Label-only legend entries: one per group with its members, then the neutral keys of
        # the drawn elements.
        handles: list[Patch | Line2D] = [
            Patch(
                facecolor=(*_rgb(PRODUCT_COLORS[group]), 0.1),
                edgecolor=PRODUCT_COLORS[group],
                label=f"Group {group + 1}: "
                + ", ".join(
                    product
                    for product, label in zip(products, labels, strict=True)
                    if label == group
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
        if isinstance(axes, Axes3D):
            # A 3-D view fills its axes, so no corner is free: inside the axes the legend
            # covers the plot or the tick labels. The constrained layout reserves rows for it
            # below the axes. Two columns fit the longest group label (one group of all
            # products) in the default figure width.
            figure.legend(handles=handles, loc="outside lower center", ncols=2, fontsize="small")
        else:
            axes.legend(handles=handles, loc="best", fontsize="small")
        sink.finish(figure, f"{folder}/{family.kind}", f"assignment-{number}")


def _draw_run_distributions(
    sink: _FigureSink, study: MetaheuristicSummary, folder: str, options: UavFigureOptions
) -> None:
    """Draw the cost, assignment-count, and runtime distributions of the metaheuristic runs.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the call.
    study : MetaheuristicSummary
        Runs of one component.
    folder : str
        Relative output folder of the component.
    options : UavFigureOptions
        Display settings: ``metaheuristic_runtime`` adds the runtime panel,
        ``metaheuristic_median`` the median lines, and ``figure_size`` scales the figure
        (default ``(4.0 * panels, 4.0 / GOLDEN_RATIO)`` inches: golden landscape panels,
        4.0 by 2.472 inches each).

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One row of panels: the histogram of the finite final costs with a solid ``Best`` line at
    the best cost and a dashed ``Median`` line at their median; the histogram of the
    finite-cost assignment counts of the runs; and the histogram of the run times with a
    dashed ``Median`` line. Bar heights are run counts. The cost and runtime panels use
    ``min(10, max(1, ceil(sqrt(n))))`` equal bins for ``n`` values. The counts are integers,
    so their panel uses unit bins centered on the integers from the smallest to the largest
    count; the square-root rule would merge neighboring counts into one fractional bin. The
    title reports the failed runs, because the cost panel omits them. A panel without values
    shows ``No finite results`` and no axes. Nearly equal large values, such as converged
    final costs, get a tick offset under the right end of their axis; the axis labels of all
    panels then move below it, so the offset and the labels do not overlap.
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
    figure = sink.new(*_size(4.0 * len(panels), 4.0 / GOLDEN_RATIO, options))
    figure.suptitle(
        f"{study.name} metaheuristic runs (N = {costs.size}, failed = "
        f"{costs.size - study.finite_runs})"
    )
    # Extra space between the tick labels and the axis label of every panel, in points.
    label_pad = 0.0
    drawn: list[Axes] = []
    for number, (values, label, best, median, bins) in enumerate(panels, start=1):
        axes = figure.add_subplot(1, len(panels), number)
        if values.size == 0:
            axes.text(0.5, 0.5, "No finite results", ha="center", transform=axes.transAxes)
            axes.set_axis_off()
            continue
        axes.hist(
            values,
            bins=min(10, max(1, int(np.ceil(np.sqrt(values.size))))) if bins is None else bins,
            color=TOL_BRIGHT["blue"],
            edgecolor="white",
        )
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
                label_pad = max(label_pad, axes.xaxis.OFFSETTEXTPAD + 1.5 * offset_size)
        axes.set_ylabel("Number of runs")
        axes.grid(True)
        if axes.get_legend_handles_labels()[0]:
            axes.legend(fontsize="small")
        drawn.append(axes)
    # Every panel moves its axis label by the same amount, so the labels stay on one line.
    for axes in drawn:
        axes.xaxis.labelpad += label_pad
    sink.finish(figure, folder, "metaheuristic-run-distributions")


def _draw_search_metrics(sink: _FigureSink, data: UavFigureData, options: UavFigureOptions) -> None:
    """Draw the convergence figures of every SSO search and the compensation counts.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the case figures. It has a save folder and keeps no figure.
    data : UavFigureData
        Figure data of the study with its run histories (``search_metrics``).
    options : UavFigureOptions
        Display settings; ``figure_size`` scales the work-count figure (default
        ``(6.4, 3.955)`` inches), and ``formats`` sets the file formats of every figure. The
        convergence views keep their own sizes.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    For each product, the function draws the convergence views of the box search
    (``product-<p>/box``) and of the component search (``product-<p>/component``). With the
    compensation study, it also draws the views of the A-space component search of that
    product (``product-<p>/compensation``) and its work counts: the B-space model evaluations
    of each A-space iteration as a dashed line with dot markers. A missing count is a gap
    (NaN), never zero. When consolidation iterations follow the exploration phase, a dashed
    vertical line at ``exploration_end + 1.5`` marks the boundary between the last
    exploration and the first consolidation iteration on the one-based iteration axis.

    The views draw the plain run histories with the target purity of each search, the views of
    the live result: the study keeps no per-iteration box, so neither path draws
    ``IntervalBounds``. The SSO plotting functions return pyplot figures. Each one is saved and
    then closed, so no convergence figure stays open.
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
            figure = sink.new(*_size(*figure_size("landscape"), options))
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
            axes.set_title(f"Compensation evaluations per iteration ({subtotal})", fontsize="small")
            axes.set_xlabel("Iteration")
            axes.set_ylabel("Base-model evaluations")
            axes.grid(True)
            sink.finish(figure, f"product-{product}/compensation", "evaluations-per-iteration")


def _metric_folder(save_folder: Path, product: int, kind: str) -> Path:
    """Create and return the save folder of the convergence figures of one search.

    Parameters
    ----------
    save_folder : pathlib.Path
        Folder of the saved files of the call.
    product : int
        One-based product number.
    kind : str
        ``"box"``, ``"component"``, or ``"compensation"``.

    Returns
    -------
    pathlib.Path
        Created folder ``save_folder/product-<product>/<kind>``.
    """
    folder = save_folder / f"product-{product}" / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder
