# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Draw the figures of a quadrotor product-family study.

:func:`draw_family_figures` draws the summary figures of a result of
:func:`uav_product_family.run`: for each component, the solution spaces of all products and of
each product, and the family cost against the number of component designs; with the
metaheuristic study, a run-distribution figure. With ``case_figures``, it also draws the case
figures: one figure per assignment of each family search, the convergence figures of every SSO
search, and, with the compensation study, the evaluation count of each product.

With a save folder, every figure is saved as a Portable Network Graphics (PNG) file. The
summary figures can also stay open (``keep_figures``). They are then pyplot figures, so
``plt.show()`` displays them. The case figures number in the hundreds, so each one is saved and
closed at once: they need a save folder and never stay open. This module never calls
``plt.show()``; :func:`uav_product_family.run` decides when to show. The drawing runs with
pyplot interactive mode off, so no figure displays before that step, also after
``plt.ion()``. Importing this module imports Matplotlib.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

from designoptpy.core.plotting import color_palette_okabe_ito, color_palette_tol
from designoptpy.sso import PlanarRegion
from designoptpy.sso.plotting import plot_box_metrics, plot_component_metrics

if TYPE_CHECKING or __package__:
    from .quadrotor_uav import QUADROTOR_COMPONENTS, ComponentName, component_hull_facets
    from .uav_product_family import (
        COMPONENT_NAMES,
        ComponentFamily,
        ComponentMetaheuristic,
        FamilySearch,
        UavFamilyResult,
    )
else:
    from quadrotor_uav import QUADROTOR_COMPONENTS, ComponentName, component_hull_facets
    from uav_product_family import (
        COMPONENT_NAMES,
        ComponentFamily,
        ComponentMetaheuristic,
        FamilySearch,
        UavFamilyResult,
    )

type FloatArray = NDArray[np.float64]
type Hull = _DrawableHull | None
type Color = tuple[float, float, float] | str

#: Axis labels of each component, in component column order.
AXIS_LABELS: Final[dict[ComponentName, tuple[str, ...]]] = {
    "motor": ("Kv [rpm/V]", "Peak current [A]", "Mass [g]"),
    "frame": ("Frame size [inch]", "Mass [g]"),
    "esc": ("Peak current [A]", "Mass [g]"),
    "battery": ("Capacity [mAh]", "Discharge current [A]", "Mass [g]"),
    "propeller": ("Diameter [inch]", "Pitch [inch]", "Mass of four [g]"),
}
#: Display name, marker, color name, and line style of each family search.
SERIES_STYLE: Final[dict[str, tuple[str, str, str, str]]] = {
    "component": ("Component", "o", "blue", "-"),
    "box": ("Box-shaped", "s", "yellow", "--"),
    "compensation": ("Component + compensation", "D", "purple", "-."),
}


class _FigureSink:
    """Create, save, and keep or release the figures of one figure group.

    A figure that stays open (``keep``) comes from pyplot, so ``plt.show()`` can display it.
    The sink collects it in ``kept`` when it creates it, so a failed drawing call can close it
    also before :meth:`finish`. Every other figure is a plain :class:`~matplotlib.figure.Figure`
    without a window. Pyplot does not register such a figure, so it needs no close and does
    not count toward the open pyplot figures. With a save folder, each figure is saved before
    it is kept or released.
    """

    def __init__(self, save_folder: Path | None, keep: bool) -> None:
        """Store the save folder and the keep rule.

        Parameters
        ----------
        save_folder : pathlib.Path or None
            Folder of the saved files; ``None`` saves nothing.
        keep : bool
            Keep the figures open as pyplot figures and collect them in ``kept`` when they are
            created, also after saving. ``False`` releases each figure after it is saved.

        Returns
        -------
        None
            No return value.
        """
        self.save_folder = save_folder
        self.keep = keep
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
        """Save the figure into ``folder/name.png`` when saving, then keep or release it.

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
        """
        if self.save_folder is not None:
            target = self.save_folder / folder
            target.mkdir(parents=True, exist_ok=True)
            figure.savefig(target / f"{name}.png", dpi=150)
            self.saved += 1
        # A kept figure is already in kept (see new), so it stays open.
        if not self.keep:
            # A figure without a window has no pyplot entry to close. Clearing it releases its
            # artists at once.
            figure.clear()


def draw_family_figures(
    result: UavFamilyResult,
    *,
    save_folder: Path | None = None,
    case_figures: bool = False,
    keep_figures: bool = True,
) -> tuple[Figure, ...]:
    """Draw the summary figures and, optionally, the case figures of a complete result.

    Parameters
    ----------
    result : UavFamilyResult
        Complete result of :func:`uav_product_family.run`.
    save_folder : pathlib.Path or None, default=None
        Folder of the PNG files; ``None`` saves nothing.
    case_figures : bool, default=False
        Also draw the case figures: one figure per assignment, the convergence figures of
        every SSO search, and, with the compensation study, the evaluation count of each
        product. Each case figure is saved into ``save_folder`` and closed at once, so they
        need a save folder.
    keep_figures : bool, default=True
        Keep the summary figures open as pyplot figures and return them, also after they are
        saved. ``False`` releases each summary figure after it is saved.

    Returns
    -------
    tuple of Figure
        Summary figures kept open; empty with ``keep_figures=False``. Case figures are never
        returned.

    Raises
    ------
    ValueError
        If the result is not complete, or if ``case_figures`` is True without a save folder.

    Notes
    -----
    The function never calls ``plt.show()``; the caller shows the returned figures. Pyplot
    interactive mode (``plt.ion()``) displays a figure when it is created, so the function
    draws with interactive mode off and restores the previous mode before it returns. No
    figure therefore displays during the call. A call that fails closes the summary figures
    that it created before the error propagates.

    The convergence figures are drawn first. Each SSO search opens all its convergence views
    before it saves and closes them. When this happens before the kept summary figures exist,
    the number of open pyplot figures stays below 20, the limit above which Matplotlib warns
    (``figure.max_open_warning``).

    A planar region is drawn from its vertices: the region enumerates the intersections of
    its planes (:meth:`~designoptpy.sso.PlanarRegion.convex_hull`), and a convex hull of these
    vertices gives the drawn facets. Each region and the catalogue hull (black, from its facets
    by half-space intersection) are reconstructed once per call, together with their drawn
    polygons; every figure of the call reuses them.
    """
    if result.status != "complete" or result.component_family is None:
        raise ValueError("draw_family_figures needs a complete study result")
    if case_figures and save_folder is None:
        raise ValueError("case figures need a save folder: they are saved and closed at once")
    summary = _FigureSink(save_folder, keep_figures)
    # The case figures number in the hundreds; each one is saved and released at once.
    cases = _FigureSink(save_folder, keep=False)
    # Drawable region hulls of this call, keyed by region identity (see _cached_region_hull).
    hulls: dict[int, Hull] = {}
    data_folder = result.options.feasibility_data_folder
    try:
        # Interactive mode (plt.ion(), for example in IPython with a window backend) displays
        # a pyplot figure when it is created. It would display the kept summary figures before
        # the caller shows them, and the convergence figures, which are only saved, at all.
        # plt.ioff() turns it off here and restores it on exit.
        with plt.ioff():
            if case_figures and result.solution_spaces is not None:
                started = time.perf_counter()
                print("Drawing the convergence figures of every SSO search.", flush=True)
                _draw_search_metrics(cases, result)
                print(f"Convergence figures: {time.perf_counter() - started:.1f} s.", flush=True)
            for index, name in enumerate(COMPONENT_NAMES):
                started = time.perf_counter()
                print(f"Drawing the figures of component {name}.", flush=True)
                folder = f"component-{index + 1}-{name}"
                catalogue = _catalogue_hull(name, data_folder)
                _draw_solution_spaces(summary, result, index, name, catalogue, hulls, folder)
                _draw_cost_comparison(summary, result, index, name, folder)
                if case_figures:
                    for family in result.families:
                        _draw_assignments(
                            cases, result, family, index, name, catalogue, hulls, folder
                        )
                if result.metaheuristic is not None:
                    _draw_run_distributions(summary, result.metaheuristic[index], folder)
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


@dataclass(frozen=True, slots=True)
class _DrawableHull:
    """Store a convex polytope in the form that the figures draw.

    Attributes
    ----------
    vertices : ndarray of shape (n, width)
        Extreme points of the polytope; they set the limits of 3-D axes.
    polygons : tuple of ndarray
        In two dimensions, one closed polygon of shape ``(n + 1, 2)`` in boundary order. In
        three dimensions, one ordered polygon of shape ``(k, 3)`` per facet. The arrays are
        read-only, because the artists of every figure of the call share them.
    """

    vertices: FloatArray
    polygons: tuple[FloatArray, ...]


def _drawable(points: FloatArray) -> Hull:
    """Return the drawable form of the convex hull of 2-D or 3-D points.

    Parameters
    ----------
    points : ndarray of shape (n, width)
        Points whose convex hull is drawn; ``width`` is 2 or 3.

    Returns
    -------
    _DrawableHull or None
        Extreme points and drawn polygons; ``None`` for a degenerate hull without area or
        volume.

    Notes
    -----
    One Qhull run gives both forms. In two dimensions, the hull lists its vertices in boundary
    order. In three dimensions, :func:`_facet_polygons` joins its triangles into facets.
    """
    try:
        hull = ConvexHull(points)
    except QhullError:
        return None
    vertices = np.array(points[hull.vertices], dtype=np.float64)
    polygons: tuple[FloatArray, ...]
    if points.shape[1] == 2:
        polygons = (np.array(points[np.append(hull.vertices, hull.vertices[0])], dtype=np.float64),)
    else:
        polygons = tuple(_facet_polygons(points, hull))
    for array in (vertices, *polygons):
        array.setflags(write=False)
    return _DrawableHull(vertices, polygons)


def _catalogue_hull(name: ComponentName, data_folder: Path | None) -> Hull:
    """Reconstruct the drawable hull of a component catalogue.

    Parameters
    ----------
    name : ComponentName
        Component type.
    data_folder : pathlib.Path or None
        Catalogue folder.

    Returns
    -------
    _DrawableHull or None
        Drawable catalogue hull; ``None`` when the reconstruction fails.

    Notes
    -----
    The facet half-spaces ``-n @ x + n @ p <= 0`` intersect in the hull. A linear program
    finds its Chebyshev center, a strictly interior point, which the half-space intersection
    needs.
    """
    points, normals = component_hull_facets(name, data_folder=data_folder)
    offsets = np.sum(normals * points, axis=1)
    halfspaces = np.column_stack((-normals, offsets))
    norms = np.linalg.norm(normals, axis=1)
    width = points.shape[1]
    center = linprog(
        np.append(np.zeros(width), -1.0),
        A_ub=np.column_stack((-normals, norms)),
        b_ub=-offsets,
        bounds=[(None, None)] * width + [(0.0, None)],
    )
    if not center.success:
        return None
    try:
        vertices = HalfspaceIntersection(halfspaces, center.x[:width]).intersections
    except QhullError:
        return None
    return _drawable(np.asarray(vertices, dtype=np.float64))


def _region_hull(region: object) -> Hull:
    """Reconstruct the drawable hull of one planar region.

    Parameters
    ----------
    region : object
        Candidate region; only a :class:`~designoptpy.sso.PlanarRegion` is reconstructed.

    Returns
    -------
    _DrawableHull or None
        Drawable region hull; ``None`` for another region type or a degenerate region.
    """
    if not isinstance(region, PlanarRegion):
        return None
    vertices, _, _ = region.convex_hull(1e-9, maximum_candidates=None)
    if vertices.shape[0] <= vertices.shape[1]:
        return None
    return _drawable(np.asarray(vertices, dtype=np.float64))


def _cached_region_hull(hulls: dict[int, Hull], region: object) -> Hull:
    """Return the drawable hull of a region, reconstructed once per drawing call.

    Parameters
    ----------
    hulls : dict of int to _DrawableHull or None
        Hulls of the call, keyed by the identity of the region object. The result holds the
        regions during the call, so no identity is reused.
    region : object
        Candidate region.

    Returns
    -------
    _DrawableHull or None
        Stored or new result of :func:`_region_hull`.
    """
    key = id(region)
    if key not in hulls:
        hulls[key] = _region_hull(region)
    return hulls[key]


def _draw_hull(
    axes: Axes, hull: Hull, color: Color, *, fill: float, line_style: str, line_width: float
) -> None:
    """Draw a reconstructed hull into 2-D or 3-D axes.

    Parameters
    ----------
    axes : Axes
        Target axes; 3-D axes for three coordinates.
    hull : _DrawableHull or None
        Drawable convex polytope; ``None`` draws nothing.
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
    if vertices.shape[1] == 2:
        polygon = hull.polygons[0]
        if fill > 0.0:
            axes.fill(polygon[:, 0], polygon[:, 1], color=color, alpha=fill, linewidth=0)
        axes.plot(polygon[:, 0], polygon[:, 1], color=color, linestyle=line_style, lw=line_width)
        return
    collection = Poly3DCollection(
        list(hull.polygons),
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


def _facet_polygons(points: FloatArray, hull: ConvexHull) -> list[FloatArray]:
    """Return one ordered polygon per facet of the convex hull of 3-D points.

    Parameters
    ----------
    points : ndarray of shape (n, 3)
        Points of a convex polytope with a nonzero volume.
    hull : scipy.spatial.ConvexHull
        Convex hull of ``points``.

    Returns
    -------
    list of ndarray
        Facet polygons, each of shape ``(k, 3)`` with its vertices in angular order.

    Notes
    -----
    The convex hull triangulates every facet. Triangles with the same plane equation form one
    facet, so the figure draws the facet edges without the inner triangulation edges.
    """
    groups: dict[tuple[float, ...], set[int]] = {}
    scale = float(np.max(np.abs(hull.equations[:, -1]))) or 1.0
    for simplex, equation in zip(hull.simplices, hull.equations, strict=True):
        key = tuple(np.round(np.append(equation[:-1], equation[-1] / scale), 6))
        groups.setdefault(key, set()).update(int(index) for index in simplex)
    polygons: list[FloatArray] = []
    for key, members in groups.items():
        facet = points[sorted(members)]
        center = np.mean(facet, axis=0)
        normal = np.asarray(key[:3])
        axis = facet[0] - center
        axis = axis / (np.linalg.norm(axis) or 1.0)
        other = np.cross(normal, axis)
        angles = np.arctan2((facet - center) @ other, (facet - center) @ axis)
        polygons.append(facet[np.argsort(angles)])
    return polygons


def _tol(selection: int | str) -> tuple[float, float, float]:
    """Return one color of the bright Paul Tol palette.

    Parameters
    ----------
    selection : int or str
        Zero-based index (wrapping) or qualitative color name.

    Returns
    -------
    tuple of float
        Red, green, and blue fractions in ``[0, 1]``.
    """
    row = color_palette_tol(selection)[0]
    return (float(row[0]), float(row[1]), float(row[2]))


def _okabe_ito(index: int) -> tuple[float, float, float]:
    """Return one color of the Okabe-Ito palette.

    Parameters
    ----------
    index : int
        Zero-based index; it wraps around the palette.

    Returns
    -------
    tuple of float
        Red, green, and blue fractions in ``[0, 1]``.
    """
    row = color_palette_okabe_ito(index)[0]
    return (float(row[0]), float(row[1]), float(row[2]))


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


def _draw_box(axes: Axes, lower: FloatArray, upper: FloatArray, color: Color, style: str) -> None:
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
        axes.plot(path[:, 0], path[:, 1], path[:, 2], color=color, ls=style)
    else:
        axes.plot(path[:, 0], path[:, 1], color=color, ls=style)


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
    result: UavFamilyResult,
    index: int,
    name: ComponentName,
    catalogue: Hull,
    hulls: dict[int, Hull],
    folder: str,
) -> None:
    """Draw the solution spaces of one component: all products, then each product.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the call.
    result : UavFamilyResult
        Complete study result.
    index : int
        Zero-based component index.
    name : ComponentName
        Component type.
    catalogue : _DrawableHull or None
        Drawable catalogue hull.
    hulls : dict of int to _DrawableHull or None
        Drawable region hulls of the call (:func:`_cached_region_hull`); filled on first use.
    folder : str
        Relative output folder of the component.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The color names the product. A dashed outline is the box solution space, a filled solid
    region the component solution space, and an unoutlined darker region the compensation
    space. One legend below the tiles explains the encoding of all tiles.
    """
    assert result.solution_spaces is not None
    columns = list(QUADROTOR_COMPONENTS[name].indices)
    width = len(columns)
    products = result.problem.variant_names
    colors = [_tol(product) for product in range(len(products))]
    regions = [
        _cached_region_hull(hulls, space.component.candidate_regions[index])
        for space in result.solution_spaces
    ]
    compensation = (
        None
        if result.compensation is None
        else [
            _cached_region_hull(hulls, region)
            for region in result.compensation.family.components[index].regions
        ]
    )
    tile_columns = 3 if width == 2 else 2
    tile_rows = int(np.ceil((len(products) + 1) / tile_columns))
    figure = sink.new(4.2 * tile_columns, (3.6 if width == 2 else 4.6) * tile_rows + 0.8)
    figure.suptitle(f"Component {index + 1}: {name} solution spaces")
    for tile in range(len(products) + 1):
        axes = _new_axes(figure, tile_rows, tile_columns, tile + 1, width)
        shown = range(len(products)) if tile == 0 else (tile - 1,)
        for product in shown:
            box = result.solution_spaces[product].box.candidate_box.as_array()[:, columns]
            _draw_box(axes, box[0], box[1], colors[product], "--")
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
    handles.append(Line2D([], [], color="0.35", ls="--", label="Box-shaped"))
    handles.append(Patch(facecolor="0.35", alpha=0.15, edgecolor="0.35", label="Component"))
    if compensation is not None:
        handles.append(Patch(facecolor="0.35", alpha=0.3, label="Compensation"))
    handles.append(Line2D([], [], color="black", lw=2.0, label="Physical feasibility"))
    figure.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 5))
    sink.finish(figure, folder, "solution-spaces")


def _draw_cost_comparison(
    sink: _FigureSink, result: UavFamilyResult, index: int, name: ComponentName, folder: str
) -> None:
    """Draw the family cost of each assignment against its number of component designs.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the call.
    result : UavFamilyResult
        Complete study result.
    index : int
        Zero-based component index.
    name : ComponentName
        Component type.
    folder : str
        Relative output folder of the component.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each marker is one assignment with a finite cost; each line joins the cheapest assignment
    of each number of designs. The cross marks the cost of the independent designs, one per
    product.
    """
    assert result.independent is not None
    figure = sink.new(6.4, 4.4)
    axes = figure.add_subplot()
    for family in result.families:
        label, marker, color_name, style = SERIES_STYLE[family.kind]
        color = _tol(color_name)
        candidates = family.components[index].finite_candidates
        if not candidates:
            continue
        counts = np.array([candidate.assignment.number_of_groups for candidate in candidates])
        costs = np.array([candidate.optimization.cost for candidate in candidates])
        axes.plot(counts, costs, marker, color=color, ls="none", ms=7, label=f"{label} assignments")
        unique = np.unique(counts)
        minima = [float(np.min(costs[counts == count])) for count in unique]
        axes.plot(unique, minima, color=color, ls=style, lw=2, label=f"{label} cheapest")
    axes.plot(
        len(result.problem.variant_names),
        result.independent.component_total_costs[index],
        "x",
        color=_tol("green"),
        ms=10,
        mew=2,
        label="Independent designs",
    )
    problem = result.problem
    axes.set_title(
        f"{name}: e = {problem.economies_of_scale_factor:.4g}, complexity cost "
        f"{problem.complexity_cost[index]:.4g}"
    )
    axes.set_xlabel("Number of component designs")
    axes.set_ylabel("Cost [$]")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(True)
    axes.legend(loc="best", fontsize="small")
    sink.finish(figure, folder, "cost-vs-number-of-designs")


def _draw_assignments(
    sink: _FigureSink,
    result: UavFamilyResult,
    family: FamilySearch,
    index: int,
    name: ComponentName,
    catalogue: Hull,
    hulls: dict[int, Hull],
    folder: str,
) -> None:
    """Draw one figure per solved assignment of one component of one family search.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the call.
    result : UavFamilyResult
        Complete study result.
    family : FamilySearch
        Family search.
    index : int
        Zero-based component index.
    name : ComponentName
        Component type.
    catalogue : _DrawableHull or None
        Drawable catalogue hull.
    hulls : dict of int to _DrawableHull or None
        Drawable region hulls of the call (:func:`_cached_region_hull`); filled on first use.
    folder : str
        Relative output folder of the component.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The figure shows the solution space of each product, the bounds of each group (dashed,
    one color per group), the start of each group (cross), and its optimized design (circle).
    Assignments without a cost search (an empty group intersection) are not drawn.
    """
    component = family.components[index]
    width = len(QUADROTOR_COMPONENTS[name].indices)
    products = result.problem.variant_names
    product_hulls = (
        None
        if component.validation is None
        else [_cached_region_hull(hulls, region) for region in component.regions]
    )
    for number, candidate in enumerate(component.result.candidates, start=1):
        evidence = candidate.optimization.evidence
        if evidence is not None and evidence.reason is not None:
            continue
        figure = sink.new(6.4, 5.0)
        axes = _new_axes(figure, 1, 1, 1, width)
        for product in range(len(products)):
            color = _tol(product)
            if product_hulls is None:
                boxes = np.asarray(component.regions)
                _draw_box(axes, boxes[0, :, product], boxes[1, :, product], color, "-")
            else:
                _draw_hull(
                    axes, product_hulls[product], color, fill=0.1, line_style="-", line_width=1.0
                )
        _draw_hull(axes, catalogue, "black", fill=0.0, line_style="-", line_width=1.5)
        for group, (lower, upper, start) in enumerate(
            _group_bounds(component, candidate.assignment.groups)
        ):
            color = _okabe_ito(group)
            _draw_box(axes, lower, upper, color, "--")
            points = [(start, "x")]
            if candidate.optimization.design is not None:
                points.append(
                    (candidate.optimization.design[group * width : (group + 1) * width], "o")
                )
            for point, marker in points:
                if point is None:
                    continue
                if width == 3 and isinstance(axes, Axes3D):
                    axes.plot([point[0]], [point[1]], [point[2]], marker, color=color, mew=2)
                else:
                    axes.plot([point[0]], [point[1]], marker, color=color, mew=2)
        cost = candidate.optimization.cost
        axes.set_title(
            f"{name}, {SERIES_STYLE[family.kind][0]}: {list(candidate.assignment.groups)}; "
            f"cost {'unavailable' if not np.isfinite(cost) else f'{cost:.4g}'}",
            fontsize="small",
        )
        _label_axes(axes, name)
        sink.finish(figure, f"{folder}/{family.kind}", f"assignment-{number}")


def _group_bounds(
    component: ComponentFamily, groups: Sequence[int]
) -> list[tuple[FloatArray, FloatArray, FloatArray | None]]:
    """Return the bounds and the start of each group of one assignment.

    Parameters
    ----------
    component : ComponentFamily
        Family search of one component.
    groups : sequence of int
        Group label of each product.

    Returns
    -------
    list of (ndarray, ndarray, ndarray or None)
        Lower bounds, upper bounds, and start of each group. Box groups use the exact box
        intersection and its midpoint; component groups use the witnessed pattern row.
    """
    labels = np.asarray(groups)
    bounds: list[tuple[FloatArray, FloatArray, FloatArray | None]] = []
    for group in range(int(labels.max()) + 1):
        members = labels == group
        if component.validation is None:
            boxes = np.asarray(component.regions)[:, :, members]
            lower, upper = np.max(boxes[0], axis=1), np.min(boxes[1], axis=1)
            bounds.append((lower, upper, (lower + upper) / 2.0))
            continue
        rows = np.flatnonzero(np.all(component.validation.patterns == members, axis=1))
        if rows.size:
            row = int(rows[0])
            bounds.append(
                (
                    component.validation.lower_bounds[row],
                    component.validation.upper_bounds[row],
                    component.validation.designs[row],
                )
            )
    return bounds


def _draw_run_distributions(sink: _FigureSink, study: ComponentMetaheuristic, folder: str) -> None:
    """Draw the cost, assignment-count, and runtime distributions of the metaheuristic runs.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the call.
    study : ComponentMetaheuristic
        Runs of one component.
    folder : str
        Relative output folder of the component.

    Returns
    -------
    None
        No return value.
    """
    statistics = study.statistics
    costs = np.array([run.candidate.optimization.cost for run in study.runs])
    finite = costs[np.isfinite(costs)]
    figure = sink.new(12.0, 4.0)
    figure.suptitle(
        f"{study.name} metaheuristic runs (N = {len(study.runs)}, failed = "
        f"{len(study.runs) - statistics.number_finite_runs})"
    )
    panels = (
        (
            finite,
            "Final cost [$]",
            statistics.best_cost,
            None if finite.size == 0 else float(np.median(finite)),
        ),
        (study.finite_cost_assignments.astype(np.float64), "Finite-cost assignments", np.nan, None),
        (study.elapsed_seconds, "Runtime [s]", np.nan, statistics.runtime_summary.median),
    )
    for number, (values, label, best, median) in enumerate(panels, start=1):
        axes = figure.add_subplot(1, 3, number)
        if values.size == 0:
            axes.text(0.5, 0.5, "No finite results", ha="center", transform=axes.transAxes)
            axes.set_axis_off()
            continue
        axes.hist(
            values,
            bins=min(10, max(1, int(np.ceil(np.sqrt(values.size))))),
            color=_tol("blue"),
            edgecolor="white",
        )
        if np.isfinite(best):
            axes.axvline(best, color=_tol("green"), lw=1.5, label="Best")
        if median is not None:
            axes.axvline(median, color=_tol("red"), ls="--", lw=1.5, label="Median")
        axes.set_xlabel(label)
        axes.set_ylabel("Number of runs")
        axes.grid(True)
        if axes.get_legend_handles_labels()[0]:
            axes.legend(fontsize="small")
    sink.finish(figure, folder, "metaheuristic-run-distributions")


def _draw_search_metrics(sink: _FigureSink, result: UavFamilyResult) -> None:
    """Draw the convergence figures of every SSO search and the compensation counts.

    Parameters
    ----------
    sink : _FigureSink
        Figure handling of the case figures. It has a save folder and keeps no figure.
    result : UavFamilyResult
        Complete study result.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The SSO plotting functions return pyplot figures. Each one is saved and then closed, so no
    convergence figure stays open.
    """
    assert result.solution_spaces is not None and sink.save_folder is not None
    for product, space in enumerate(result.solution_spaces, start=1):
        box_figures = plot_box_metrics(
            space.box,
            save_folder=_metric_folder(sink.save_folder, product, "box"),
            close_after_saving=True,
        )
        component_figures = plot_component_metrics(
            space.component,
            save_folder=_metric_folder(sink.save_folder, product, "component"),
            close_after_saving=True,
        )
        sink.saved += len(box_figures) + len(component_figures)
        if result.compensation is not None:
            series = result.compensation.evaluation_series[product - 1]
            figure = sink.new(6.4, 4.0)
            axes = figure.add_subplot()
            axes.plot(
                np.arange(1, series.iteration_evaluations.size + 1),
                series.iteration_evaluations,
                "--.",
                ms=8,
            )
            if series.exploration_end is not None:
                axes.axvline(series.exploration_end + 1.5, color="black", ls="--")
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
        ``"box"`` or ``"component"``.

    Returns
    -------
    pathlib.Path
        Created folder ``save_folder/product-<product>/<kind>``.
    """
    folder = save_folder / f"product-{product}" / kind
    folder.mkdir(parents=True, exist_ok=True)
    return folder
