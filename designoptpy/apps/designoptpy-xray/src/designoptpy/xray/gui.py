# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Display solution-box projections and controls in a Qt graphical user interface (GUI).

The module binds an XRayDomain configuration to an XRaySession. The interface evaluates or optimizes
the box, moves bounds, activates requirements, and inspects samples. It exports current projection
and optimization evidence with the figures. The engine retains model configuration and numeric
evidence. The controller retains the window. Matplotlib draws the projections on one canvas inside
that window. A hidden window supports tests, batch rendering, and use inside another application.
Recorded evidence cannot capture hidden state inside custom model functions.
"""

from __future__ import annotations

import argparse
import html
import io
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from math import ceil, floor
from pathlib import Path
from threading import get_ident
from typing import Any, cast
from weakref import ReferenceType, WeakKeyDictionary, WeakValueDictionary, ref

import matplotlib as mpl
import matplotlib.image as mpimg
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import Event, MouseButton, MouseEvent
from matplotlib.collections import Collection, PathCollection
from matplotlib.colors import to_hex, to_rgba
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MarkerPath
from matplotlib.patheffects import Normal, Stroke
from matplotlib.ticker import EngFormatter, FixedLocator
from matplotlib.transforms import Bbox
from PySide6.QtCore import QSize, Qt, QThread, QTimer
from PySide6.QtGui import QGuiApplication, QPainter, QPixmap
from PySide6.QtWidgets import QLineEdit

from designoptpy.core.configuration import (
    ConfigurationCapture,
    capture_configuration,
    configuration_status,
)
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    GOOD_COLOR,
    NEUTRAL_COLOR,
    darker_color,
    figure_style,
)
from designoptpy.sso.models import ProjectionPanel, StoredProjectionEvaluation
from designoptpy.sso.plotting import plot_projection
from designoptpy.sso.xray import (
    XRayDomain,
    XRayOptimizationResult,
    XRayProjectionResult,
    XRaySession,
    XRayStoredBoxResult,
    parse_xray_workbook,
)
from designoptpy.xray._services import _filename_component, _import_evaluator, _record_index

from ._export import _staged_export
from ._jobs import (
    XRayJobCancelled,
    XRayJobCompleted,
    XRayJobFailed,
    XRayJobHandle,
    XRayJobKind,
    XRayJobProgress,
    XRayJobService,
    XRayJobTimedOut,
)
from ._rendering import XRayRenderPlan, XRayRenderPolicy
from ._widgets import (
    TICK_INTERVALS,
    line_icon,
    marker_icon,
    patch_icon,
    tick_formatter,
    tick_values,
)
from ._window import (
    ERROR_COLOR,
    MARKER_SCALES,
    SCRIPT_MARK,
    WARNING_COLOR,
    FigureCanvasQTAgg,
    XRayWindow,
    exact_text,
    qt_application,
    requirement_marker,
    rich_text,
)

type SelectionCallback = Callable[[np.ndarray], None]

# Space around each square projection, in inches. The space holds the tick labels and axis labels.
# Each projection has a title line: the counts inside the box of its samples, or the row count
# of stored rows.
_MARGIN_LEFT = 0.62
_MARGIN_RIGHT = 0.16
_MARGIN_BOTTOM = 0.52
_MARGIN_TOP = 0.32
# Font size, in points, of the title of a projection, the smallest size that a narrow tile may
# give it, and the estimated width of one title character in font sizes; see _fit_titles.
_TITLE_SIZE = 9.5
_TITLE_SMALLEST = 7.0
# Title size below which the projection titles drop their prefix, and that prefix.
_TITLE_COMPACT = 8.5
_TITLE_PREFIX = "Solid box: "
_TITLE_CHARACTER_WIDTH = 0.5
# Hatches of the requirement classes in the class-share views, in requirement order and repeated.
# A hatch keeps the classes apart without color; valid shares have none, and physically
# infeasible shares use the other diagonal ("////") on white.
_SHARE_HATCHES = ("\\\\\\", "...", "|||", "---", "+++", "xxx")
# Hatch of physically infeasible shares: small circles, the area version of the open ring.
_INFEASIBLE_HATCH = "ooo"
# Line width, in points, of the hatches of the share views: thin, so the hatches stay a cue
# and do not darken a region.
_HATCH_WIDTH = 0.6
# Hatch and hatch color of a cell with too few samples for a share.
# Hatch of a cell whose most frequent failure does not lead the next one by more than sampling
# noise, and its class number in the share drawing.
_MIXED_HATCH = "xx"
# Hatch color of mixed failures: a light gray, so cells without a clear failure stay quiet.
_MIXED_COLOR = "#909090"
# Opacity of the unclear crosses on every cell: a mid-gray at this opacity stays visible on the
# green shades and stays quieter than a failure hatch.
_UNCLEAR_ALPHA = 0.6
# Width, in points, of an unclear cross (at most half its cell).
_CROSS_SIZE = 6.0
# The result line of an export legend wraps at this many characters: wider than the class
# labels, so it takes fewer lines.
_RESULT_CHARACTERS = 40
_MIXED_FAILURES = -9
# Opacity of the light failure hatch in cells where at least half of the samples are good.
_LIGHT_HATCH_ALPHA = 0.3
_SPARSE_COLOR = "#d0d0d0"
# Strength of the good color (mixed with white) of the good-share levels of the Class shares
# display: all good, 75 to 99 %, 50 to 74 %, 25 to 49 %, 1 to 24 %, and none good.
_SHARE_TINTS = (1.0, 0.78, 0.54, 0.34, 0.18, 0.0)
# Samples per cell that the Class shares display aims at.
_CELL_SAMPLES = 100.0
# Smallest number of cells across the box in each axis of the Class shares display.
_BOX_CELLS = 6
# Samples per cell that a finer grid across the box must keep; see XRayController._plot_shares.
_MIN_CELL_SAMPLES = 50.0
# Smallest number of samples in a bin of a class-share profile of the matrix view. A bin with
# fewer samples shows no share, because a share of very few samples varies too much.
_PROFILE_MINIMUM = 5
# Space between the legend and the edges of its tile, in inches.
_LEGEND_INSET = 0.12
# Legend labels wrap at this many characters, so the legend fits one tile.
_LEGEND_CHARACTERS = 28
# Smallest and largest legend font sizes, in points. The legend takes the largest size in this
# range that fits its tile, so it fills a large tile and stays inside a small one.
_LEGEND_FONT_RANGE = (8.0, 10.0)
# Font size, in points, of the note below the projections of an export.
_NOTE_SIZE = 8.5
# Longest line of that note, in characters.
_NOTE_CHARACTERS = 150
# Line widths, in points, of the solution box at the last plot update and of the current box. The
# solid box is wider, so it stays visible on both sides of the dashed box when the two match.
_SAMPLE_BOX_WIDTH = 1.9
_CURRENT_BOX_WIDTH = 1.6
# Line width, in points, of a moved side of the current box: a side whose bound differs from the
# box of the shown samples. It crosses the samples alone, so it is wider than a resting side.
_MOVED_BOX_WIDTH = 2.2
# Width, in points, that a white halo adds to the dashed current box where it no longer lies on
# the box of the shown samples, so the moved outline stays visible over dense samples.
_EDITED_HALO_WIDTH = 2.0
# Each axis extends this fraction of its design-space length beyond the design space. A bound at
# the edge of the design space then stays visible beside the axes frame.
_AXIS_PADDING = 0.02
# Color outside the design space, inside the padded axes.
_OUTSIDE_COLOR = "#ececec"
# Line width of line-shaped requirement markers, such as a configured x or +. The default width
# makes them hard to see on a small tile.
_REQUIREMENT_LINE_WIDTH = 1.8
# Edge width, in points, of the filled requirement shapes at marker scale 1.
_FILLED_EDGE_WIDTH = 0.5
# Marker area, in square points, of the model-rejected class and of a requirement shape that is not
# listed in _SHAPE_AREAS.
_REQUIREMENT_AREA = 20.0
# Marker areas of the filled requirement shapes. Matplotlib sizes each shape by its bounding
# square, and a triangle fills half of it, a cross or plus about two thirds, and a square or a
# diamond all of it. The areas give each shape about the ink of a 16 square-point valid circle.
_SHAPE_AREAS: dict[str, float] = {"^": 25.0, "v": 25.0, "s": 13.0, "D": 13.0, "X": 18.0, "P": 18.0}
# Drawing order of the sample classes. Valid samples lie lowest, so a bad sample in a mixed
# region stays visible: a box that holds bad designs must not look good. Physically infeasible
# rings follow, then the requirement classes, then the rare model-rejected rows.
_VALID_ZORDER = 1.0
_INFEASIBLE_ZORDER = 1.1
_REQUIREMENT_ZORDER = 1.2
_REJECTED_ZORDER = 1.4
# Drawing order of the few bad, infeasible, and rejected samples inside a nearly clean box: above
# every interleaved layer (up to 1.9) and above the box outlines (2), so a failure on a box edge
# stays visible. They are few, so they hide only a few short pieces of the outline.
_LIFTED_ZORDER = 2.05
# A box holds rare failures, which the drawing lifts above the good samples, when at most this
# many, or this share, of its samples are not good.
_RARE_FAILURES = 10
_RARE_SHARE = 0.05
# Factor on the marker area of a lifted failure.
_LIFTED_SIZE = 2.5
# Edge width, in points, of a lifted failure.
_LIFTED_EDGE_WIDTH = 1.0
# Edge color of a good-design dot, as a fraction of its fill color. A darker edge of the same hue
# separates a dot from the markers around it and keeps the full fill saturation.
_VALID_EDGE_SHADE = 0.55
# Default look of the sample classes; the plot options of the domain override each key. Green
# filled circles are valid designs and red open rings are physically infeasible designs, so the
# fill (filled or open) separates the two classes also in grayscale. A ring stays open, so a
# requirement shape drawn on the same row stays visible inside it. The ring is wider than the
# requirement shapes, so a small gap separates it from a shape inside, and a darker shade of the
# red separates it from a red requirement shape. Model-rejected rows have no model result,
# which is neither good nor bad, so they are dark gray open squares.
_VALID_STYLE: dict[str, object] = {"c": GOOD_COLOR, "marker": "o", "s": 16, "linewidths": 0.5}
_INFEASIBLE_STYLE: dict[str, object] = {
    "facecolors": "none",
    "edgecolors": darker_color(BAD_COLOR, 0.75),
    "marker": "o",
    "s": 36,
    "linewidths": 1.0,
    "zorder": _INFEASIBLE_ZORDER,
}
_REJECTED_MARKER = "s"
# Matplotlib keyword names of the scatter colors, edge colors, and line widths, with their aliases.
# "c" and "color" belong to the face colors here; _class_style treats them as both.
_FACE_COLOR_KEYS = frozenset({"c", "color", "facecolor", "facecolors", "fc"})
_EDGE_COLOR_KEYS = frozenset({"edgecolor", "edgecolors", "ec"})
_LINE_WIDTH_KEYS = frozenset({"linewidth", "linewidths", "lw"})
# Marker area, in square points, of every sample class in the export legend at marker scale 1.
_LEGEND_MARKER_AREA = 30.0
# Largest number of drawing layers of a projection, and the smallest number of samples per layer.
# A projection with fewer than two layers of samples draws each class in one piece.
_DRAW_LAYERS = 16
_LAYER_SAMPLES = 100
# Marker coverages of the Auto marker size: above the first, the markers shrink until they cover
# that share of the plot area (down to the Tiny factor); below the second, Large markers. See
# XRayController._auto_marker_scale.
_AUTO_COVERAGE = 0.35
_AUTO_SPARSE_COVERAGE = 0.08
# Smallest Auto factor while shapes can still be read, and the coverage above which no shape can
# be read and the factor may go down to Tiny.
_AUTO_SMALLEST = 0.45
_AUTO_DENSE_COVERAGE = 2.5
# Plain-language meaning of each termination reason of a box optimization, and whether the stop
# is a convergence. The reason states why the stochastic search stopped. It is not a proof that
# every design in the box is good. Every other stop is reported as a warning, because the box is
# then the state of an unfinished search.
_TERMINATION_TEXT = {
    "not-run": ("did not run (no batch evaluated)", False),
    "no-valid-sample": ("stopped: no valid sample supports the box", False),
    "consolidation-complete": ("finished: consolidation met its purity target", True),
    "exploration-converged": ("finished: exploration converged", True),
    "work-limit": ("stopped at a work limit (not converged)", False),
    "geometry-unavailable": ("stopped: box geometry unavailable", False),
    "evaluation-limit": ("stopped at the evaluation limit (not converged)", False),
    "consolidation-evaluation-limit": (
        "stopped at the consolidation evaluation limit (purity not reached)",
        False,
    ),
    "exploration-evaluation-limit": (
        "stopped at the exploration evaluation limit (not converged)",
        False,
    ),
    "geometry-incomplete": ("stopped: last convergence check unavailable", False),
    "iteration-limit": ("stopped at the iteration limit (not converged)", False),
}
# A bound line accepts a press at least this close, even when its patch is thinner.
_MINIMUM_GRAB_PIXELS = 8.0
# Prefix of the identifier (gid) of a requirement class collection; the requirement number follows.
_REQUIREMENT_GID = "xray-requirement-"
# Axis length in pixels per tick interval on a long axis, and the largest interval count there.
_PIXELS_PER_TICK = 60.0
_MOST_TICK_INTERVALS = 10

_SESSION_CONTROLLERS: WeakValueDictionary[int, XRayController] = WeakValueDictionary()

# A shown window stays open while the user works with it, also when the caller keeps no
# reference to its controller.
_SHOWN_CONTROLLERS: set[XRayController] = set()

# Each session maps to a weak reference to the job service of its newest controller. A weak
# reference does not keep its object alive. A dropped session releases its entry, and a job
# service lives only while its controller or its running worker thread uses it. A worker holds
# its service until its job returns, so the entry still finds a service whose worker runs the
# model after its window closed.
_SESSION_JOB_SERVICES: WeakKeyDictionary[XRaySession, ReferenceType[XRayJobService]] = (
    WeakKeyDictionary()
)


@dataclass(frozen=True, slots=True)
class _Boundary:
    """Identify a design variable, its lower or upper bound, and the line orientation.

    The controller uses this record to move the same bound across its projections.

    Attributes
    ----------
    variable : int
        Zero-based design-variable index.
    is_lower : bool
        True for the lower solution bound, False for the upper one.
    vertical : bool
        True when the bound line is vertical, that is, when the variable is on the
        horizontal axis.
    """

    variable: int
    is_lower: bool
    vertical: bool


@dataclass(frozen=True, slots=True)
class _RenderStamp:
    """Record the projection result that a completely rendered controller figure shows.

    A render stamp lets the controller check that the figure and the retained numeric
    evidence describe the same samples before it reports readiness or exports both.

    Attributes
    ----------
    projection_result : XRayProjectionResult or None
        Session result whose samples the figure shows, or None when the figure shows no
        projection result.
    """

    projection_result: XRayProjectionResult | None


@dataclass(frozen=True, slots=True)
class _Freshness:
    """Record the freshness of the retained results, from one capture of the current inputs.

    One user-interface event, such as one pointer move of a bound drag, changes no input after
    its edit. Every freshness check of that event therefore reads this record, instead of
    capturing the domain again and comparing it again with the producing inputs.

    Attributes
    ----------
    current : ConfigurationCapture
        Capture of the domain after the last edit of the event.
    projection : dict[str, bool | str]
        :meth:`XRaySession.result_configuration_status` of the projection result.
    optimization_current : bool
        :meth:`XRaySession.is_current` of the optimization result; False without one.
    """

    current: ConfigurationCapture
    projection: dict[str, bool | str]
    optimization_current: bool


@dataclass(frozen=True, slots=True)
class _PreparedExport:
    """Hold every input of the file writes of one save, so that any thread can write them.

    The controller renders the figure on its own thread. The files then need only these inputs
    and no figure, so the background worker can encode and write them.

    Attributes
    ----------
    pixels : ndarray of shape (rows, columns, 4)
        Red, green, blue, and alpha (RGBA) bytes of the whole figure at the export resolution.
    dpi : float
        Export resolution in dots per inch (DPI). Each image file records it.
    images : tuple of tuple[str, tuple[int, int, int, int] | bytes]
        File name of each image and its source: the ``(top, left, height, width)`` pixel box of
        a crop of ``pixels``, or the Portable Network Graphics (PNG) bytes of a separate render.
    session : XRaySession
        Session whose current results the table and the archive store.
    current : ConfigurationCapture
        Capture of the declared inputs of ``session.domain``, taken on the controller thread
        when the save was prepared. The writers check freshness and write the session record
        against it, so they never read the configuration of a shared evaluator or sampler
        again.
    """

    pixels: np.ndarray
    dpi: float
    images: tuple[tuple[str, tuple[int, int, int, int] | bytes], ...]
    session: XRaySession
    current: ConfigurationCapture

    @property
    def file_count(self) -> int:
        """Return the number of files: the images, the table with projections, and the archive.

        No explicit inputs.

        Returns
        -------
        int
            Positive number of files that :func:`_write_export_files` writes.
        """
        return len(self.images) + (2 if self.session.projections else 1)


def _write_export_files(
    staging: Path,
    export: _PreparedExport,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    """Write the images, the results table, and the archive of one save into a folder.

    The function encodes each image as Portable Network Graphics (PNG). It writes the
    comma-separated values (CSV) table when the session holds projections, and then the NumPy
    archive (NPZ). It reads only ``export`` and uses no figure, so the background worker can
    run it while the window stays responsive. The freshness checks and the session record use
    the capture ``export.current``, so the writers read no live evaluator or sampler
    configuration.

    Parameters
    ----------
    staging : pathlib.Path
        Existing staging folder of the save.
    export : _PreparedExport
        Rendered pixels, image sources, session, and input capture of the save.
    progress : Callable[[int, int], None] or None, default=None
        Callback that receives the written and the total file counts after each file. None
        reports nothing.

    Returns
    -------
    None
        No return value.

    Raises
    ------
    OSError
        If a file cannot be written.
    ValueError
        If a retained result of the session is stale.
    TypeError
        If an archive member has an object data type.

    Notes
    -----
    A crop of the whole-figure pixels and the whole figure use the same encoder call, so a
    save gives the same image bytes on the controller thread and on the worker.
    """
    total = export.file_count
    written = 0
    for filename, source in export.images:
        if isinstance(source, bytes):
            (staging / filename).write_bytes(source)
        else:
            top, left, height, width = source
            crop = export.pixels[top : top + height, left : left + width]
            mpimg.imsave(
                staging / filename,
                np.ascontiguousarray(crop),
                format="png",
                origin="upper",
                dpi=export.dpi,
            )
        written += 1
        if progress is not None:
            progress(written, total)
    if export.session.projections:
        export.session.export_results_table(staging / "results.csv", current=export.current)
        written += 1
        if progress is not None:
            progress(written, total)
    export.session.export_npz(staging / "data.npz", current=export.current)
    if progress is not None:
        progress(total, total)


@dataclass(eq=False, slots=True, weakref_slot=True)
class XRayController:
    """Coordinate an X-Ray domain, session, and Qt graphical user interface (GUI).

    The window has three regions: configuration tabs on the left, a legend strip and a grid of
    square projections on the right, and a status row below.
    Quantities of interest (QoIs) are model outputs with configured acceptance limits. A handle
    is a Python reference to a window, widget, or plotted object. The controller stores its window
    handle; the engine session stores the numeric evidence. Synchronous work finishes before its
    method returns. Asynchronous work continues after return.

    Parameters
    ----------
    domain : XRayDomain
        Changeable domain configuration containing variables, quantities of interest,
        solution/design boxes, and display options.
    runtime : XRaySession
        Evaluation and optimization state associated with ``domain``.
    rng : numpy.random.Generator | int | None, default=None
        Source of the child seeds of projection sampling, random requirement-color
        selection, and box optimization. A seed is an integer that sets the initial state of
        a random generator. Each model computation draws one child seed. Construction converts
        ``rng`` once with ``numpy.random.default_rng``: a Generator is used directly, a
        nonnegative integer seed creates a new generator, and None draws fresh
        operating-system entropy. The field keeps the supplied value.
    selection_callbacks : list of callable, optional
        Observers called with a defensive copy of a selected full design.
    job_service : XRayJobService, optional
        Worker service owned and shut down by this controller. The default creates one.
    render_policy : XRayRenderPolicy, optional
        Canvas sizes and the window and export resolutions. The default is
        ``XRayRenderPolicy()``.
    synchronous_initial : bool, default=True
        Whether direct controller construction completes its first evaluation before
        returning. :func:`create_xray_gui` selects its default from its ``show`` argument
        instead.
    initial_evaluation : bool, default=True
        Whether construction evaluates the projections of the first view. False draws the
        figure without samples and submits no job; ``synchronous_initial`` then has no
        effect. Use it when the next call, such as :meth:`optimize`, replaces those
        projections anyway.

    Attributes
    ----------
    window : XRayWindow
        Main window with the tabs, the buttons, and the status row. Reading it before
        construction finishes or after ``close`` raises ``RuntimeError``.
    figure : matplotlib.figure.Figure
        Figure of the projections, shown on the canvas of the window. Reading it before
        construction finishes or after ``close`` raises ``RuntimeError``.
    axes : dict[tuple[int, int], matplotlib.axes.Axes]
        Projection axes of the shown view, keyed by zero-based design-variable pairs in grid
        order. Empty after ``close``.
    legend_axes : matplotlib.axes.Axes or None
        Hidden axes that hold the one legend of all projections. A save shows them as an extra
        tile of the exported figure. The window shows the same legend in a fixed strip above the
        projections. None without projection pairs and after ``close``.
    last_error : Exception or None
        Most recent recoverable evaluation, rendering, optimization, input, or save failure.
    last_render_plan : XRayRenderPlan or None
        Most recent accepted canvas plan of the main window, or None before the first plan.

    Notes
    -----
    Construction builds the window. ``synchronous_initial=True`` completes the initial
    projection before returning; false starts a background job. The public factory defaults
    to asynchronous initial work when ``show=True`` and synchronous work when ``show=False``.
    Inspect ``ready``, ``active_job`` and ``last_error``; a Qt event loop polls automatically,
    while a caller without an event loop uses ``poll_jobs()``. ``initial_evaluation=False``
    skips this first evaluation: ``ready`` stays False until a later evaluation.

    Every model computation, synchronous or in the background, draws one child seed from
    the supplied random number generator (RNG) and computes with a new generator from that
    seed. One derivation for both paths means that the same seed gives the same samples with
    and without a display.

    Model work runs one computation at a time. Widgets submit background jobs. The public
    methods that edit model inputs or evaluate (the ``set_*`` methods, ``refresh`` with
    evaluation, and ``optimize``) work synchronously and raise ``RuntimeError`` while a
    background job runs. The job evaluates a copy of the earlier inputs with the same model
    object, so a second evaluation would call that model from two threads at once. The Save
    button and the S key render the images on the controller thread and write the files in a
    background job; :meth:`save` writes them before it returns.

    A session owns one controller at a time. Reusing a session closes its previous
    controller before binding the new domain. Earlier windows and worker events
    therefore cannot change replacement session evidence. A worker can still run the model
    after its controller closed, for example after the user closed the window, because
    Python cannot stop a running thread. Construction therefore raises ``RuntimeError``,
    before it closes or rebinds anything, while the worker of an earlier controller of the
    same session still runs.

    The figure and the retained evidence must show the same samples. Every redraw first
    invalidates a render stamp, a record of the projection result that the figure shows. It
    commits the stamp only when every retained projection has its own axes and the canvas
    finished drawing. ``ready`` and ``save`` require a committed stamp that names the
    session's current projection result.

    Moving a bound redraws only the bound lines, which makes dragging fast. The sample markers
    change only when a redraw draws them, so the canvas keeps one copy of the pixels without
    the bound lines. A bound change restores those pixels, draws the lines on them, and shows
    the result. This method is called blitting.

    The window has two views. The normal view shows ``domain.desired_pairs``. The matrix view
    shows every ordered pair as a scatterplot matrix: row ``i`` holds variable ``i`` on the
    vertical axis, column ``j`` holds variable ``j`` on the horizontal axis, and the diagonal
    tiles show the class shares along each variable. A reader therefore compares the
    projections of one row or one column at the same axis scale. ``domain.initial_view``
    selects the first view, so a session that starts in the matrix view evaluates its pairs
    once. A view change shows, without new samples, the
    last result of the target view when it is current, or else the shown result rearranged for
    the target pairs when that result is current. A rearranged result takes each missing pair
    from its transpose, with the axes swapped (``reuse_transposed_pair_samples``). Without a
    current candidate, the change shows an earlier candidate, which the notice reports as
    outdated. Without any candidate, a background job evaluates the target pairs, and the plots
    change when it completes. Leaving the matrix view therefore returns to the earlier normal
    projections, not to a selection of matrix projections.

    Controllers use identity equality and hashing. Callback registries can therefore retain
    weak references to these mutable owners without hashing their arrays or session fields.
    """

    domain: XRayDomain
    runtime: XRaySession
    rng: np.random.Generator | int | None = None
    selection_callbacks: list[SelectionCallback] = field(default_factory=list)
    job_service: XRayJobService = field(default_factory=XRayJobService, repr=False)
    render_policy: XRayRenderPolicy = field(default_factory=XRayRenderPolicy)
    last_render_plan: XRayRenderPlan | None = field(init=False, default=None)
    axes: dict[tuple[int, int], Axes] = field(init=False, default_factory=dict, repr=False)
    legend_axes: Axes | None = field(init=False, default=None, repr=False)
    last_error: Exception | None = field(init=False, default=None)
    # Window state that only the controller methods use.
    _window: XRayWindow | None = field(init=False, default=None, repr=False)
    _figure: Figure | None = field(init=False, default=None, repr=False)
    _grid_shape: tuple[int, int] = field(init=False, default=(1, 1), repr=False)
    # The handles and the labels of the legend. The window shows them in its legend strip, and
    # ``legend_axes`` holds the same legend for exports.
    _legend_entries: tuple[list[Any], list[str]] = field(
        init=False, default_factory=lambda: ([], []), repr=False
    )
    # Legend handlers of the entries that show a marker and an area side by side, keyed by the
    # handle tuple; see _draw_legend.
    _legend_handlers: dict[object, HandlerTuple] = field(
        init=False, default_factory=dict, repr=False
    )
    # Height, in inches, of the band at the bottom of an export that holds the sampling note; 0
    # outside a save. See _export_layout.
    _footer_inches: float = field(init=False, default=0.0, repr=False)
    _boundary_lines: dict[Line2D, _Boundary] = field(init=False, default_factory=dict, repr=False)
    _boundary_patches: dict[Rectangle, _Boundary] = field(
        init=False, default_factory=dict, repr=False
    )
    # The two dashed lines of the current solution box in each projection, with their pair and
    # part: False for the sides that lie on the box of the shown samples, True for the moved
    # sides, which have a white halo. See _outline_parts.
    _box_outlines: dict[Line2D, tuple[tuple[int, int], bool]] = field(
        init=False, default_factory=dict, repr=False
    )
    # The two rings (a white halo under a black ring) that mark the selected design.
    _selection_markers: dict[tuple[int, int], tuple[Line2D, ...]] = field(
        init=False, default_factory=dict, repr=False
    )
    # The overlay artists of each projection in draw order: the bound rectangles, the bound
    # lines, the box outline, and the selection rings. A redraw of some projections then visits
    # only their overlays.
    _overlays: dict[Axes, list[Artist]] = field(init=False, default_factory=dict, repr=False)
    # Duration of the job whose result the next redraw shows, or None outside a job result.
    _job_seconds: float | None = field(init=False, default=None, repr=False)
    _job_started: float = field(init=False, default=0.0, repr=False)
    # Outcome of a committed model optimization, shown with the plot update that follows it.
    _pending_optimization_outcome: tuple[str, bool] | None = field(
        init=False, default=None, repr=False
    )
    # Factor on the marker areas, from the marker size choice of the window. None selects Auto;
    # see _auto_marker_scale.
    _marker_scale: float | None = field(init=False, default=None, repr=False)
    # True while the projections show class shares in grid cells instead of sample markers,
    # from the Show choice of the window; see _plot_shares.
    _share_view: bool = field(init=False, default=False, repr=False)
    # Good-share levels and dominant failures that the Class shares display drew since the last
    # redraw began, as ("level", index) and ("failure", class number); the legend lists them.
    _share_drawn: set[tuple[str, int]] = field(init=False, default_factory=set, repr=False)
    # Mean samples per shaded cell of each projection of the last share drawing; the note
    # states their mean.
    _cell_samples: list[float] = field(init=False, default_factory=list, repr=False)
    # Full title of each projection; a narrow tile shows it without its prefix (_fit_titles).
    _full_titles: dict[Axes, str] = field(init=False, default_factory=dict, repr=False)
    # Shortest title of each projection and profile, for the narrowest tiles (_fit_titles).
    _short_titles: dict[Axes, str] = field(init=False, default_factory=dict, repr=False)
    # True when a redraw enlarged the few failures inside a nearly clean box; the note says so.
    _lifted_failures: bool = field(init=False, default=False, repr=False)
    # Factor that each projection's markers currently use, so a new tile size can rescale them.
    _applied_marker_scale: dict[Axes, float] = field(init=False, default_factory=dict, repr=False)
    # Reason why Save is unavailable, or the empty text while a save can succeed.
    _save_reason: str = field(init=False, default="", repr=False)
    # Rich-text note about the field whose last entry was rejected, or the empty text. Every
    # status message repeats it while the field keeps its error mark.
    _rejected_note: str = field(init=False, default="", repr=False)
    # Projection pair and row of the selected sample, for keyboard steps to a neighbor.
    _selected_pair: tuple[int, int] | None = field(init=False, default=None, repr=False)
    # Key of the class collection of the selected design; see _selected_class.
    _selected_key: str = field(init=False, default="", repr=False)
    # Marker outline, color, and fill of the class of the selected design.
    _selected_marker: tuple[MarkerPath, str, bool] | None = field(
        init=False, default=None, repr=False
    )
    # Canvas pixels without the bound lines, or None when a redraw must create them.
    _background: Any = field(init=False, default=None, repr=False)
    _active_drag: _Boundary | None = field(init=False, default=None, repr=False)
    _drag_axes: Axes | None = field(init=False, default=None, repr=False)
    _cursor_shape: Qt.CursorShape = field(
        init=False, default=Qt.CursorShape.ArrowCursor, repr=False
    )
    _job_timer: QTimer = field(init=False)
    _active_job: XRayJobHandle | None = field(init=False, default=None)
    _ui_thread_identifier: int = field(init=False)
    _closed: bool = field(init=False, default=False)
    _render_stamp: _RenderStamp | None = field(init=False, default=None)
    # The stamp of a figure whose canvas changed size, until the canvas finished drawing again.
    _resized_stamp: _RenderStamp | None = field(init=False, default=None)
    # The generator converted from rng; every model computation draws its child seed here.
    _generator: np.random.Generator = field(init=False, repr=False)
    _stored_source: bool = field(init=False, repr=False)
    # True while the figure shows the matrix view; see the class notes.
    _matrix_view: bool = field(init=False, default=False, repr=False)
    # View that the running projection job will show, or None without a pending view change.
    _requested_view: bool | None = field(init=False, default=None, repr=False)
    # Last projection result of each view (False: normal, True: matrix) that the other view
    # replaced. A change back to that view can show it without new samples.
    _view_results: dict[bool, XRayProjectionResult] = field(
        init=False, default_factory=dict, repr=False
    )
    # Every projection axes that the figure holds, shown or hidden, keyed by its pair. A view
    # change hides the axes of the earlier view and reuses them when that view returns.
    _axes_pool: dict[tuple[int, int], Axes] = field(init=False, default_factory=dict, repr=False)
    # One axes per design variable on the diagonal of the matrix view. Each shows the class
    # shares along the variable of its row and its column. Hidden in the normal view.
    _diagonal_axes: list[Axes] = field(init=False, default_factory=list, repr=False)

    synchronous_initial: bool = True
    initial_evaluation: bool = True

    def __post_init__(self) -> None:
        """Validate domain state, claim the session, build controls, and evaluate projections.

        No explicit inputs.

        The method reads the domain, runtime, rng, selection callbacks, job service, render
        policy, synchronous_initial, and initial_evaluation fields documented by
        XRayController.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the domain has no design variables or the canvas size is not a positive
            finite number.
        TypeError
            If ``render_policy`` is not an ``XRayRenderPolicy``.
        RuntimeError
            If the worker of an earlier controller of the same session still runs its model.
            The earlier controller and the session stay unchanged.

        Notes
        -----
        The session check uses ``_SESSION_JOB_SERVICES``, not the earlier controller. A
        closed controller leaves the controller registry at once, but its worker can still be
        inside a model call; the job service records that call until it returns. A save job
        of the earlier controller does not block: it writes from a copy and calls no model.
        """

        if not self.domain.variables:
            raise ValueError("Box X-Ray GUI requires at least one design variable")
        if not isinstance(self.render_policy, XRayRenderPolicy):
            raise TypeError("render_policy must be XRayRenderPolicy")
        self._generator = np.random.default_rng(self.rng)
        self._stored_source = self.domain.sample_data is not None
        self._matrix_view = self.domain.initial_view == "matrix" and len(self.domain.variables) >= 2
        self._ui_thread_identifier = get_ident()
        previous_reference = _SESSION_JOB_SERVICES.get(self.runtime)
        previous_service = None if previous_reference is None else previous_reference()
        if previous_service is not None and previous_service.runs_model():
            # Release only this controller's own worker. A service shared with the earlier
            # controller belongs to its running job, so this refusal must not cancel it.
            if self.job_service is not previous_service:
                self.job_service.shutdown(wait=False)
            self._closed = True
            raise RuntimeError(
                "a background job of an earlier X-Ray controller still runs the model of this "
                "session; cancel it and wait until it returns before creating a new controller"
            )
        previous_controller = _SESSION_CONTROLLERS.get(id(self.runtime))
        if previous_controller is not None:
            previous_controller.close(wait=False)
        _SESSION_CONTROLLERS[id(self.runtime)] = self
        _SESSION_JOB_SERVICES[self.runtime] = ref(self.job_service)
        source_mode = "stored" if self._stored_source else "model"
        if self.runtime.source_mode != source_mode:
            self.runtime.reset_for_new_domain(self.domain)
        else:
            self.runtime.bind_domain(self.domain)
        try:
            self._build_window()
            if not self.initial_evaluation:
                # The skipped evaluation still draws its child seed, so every later
                # computation gets the same child seed as after an initial evaluation. A
                # seeded optimization and its projections then do not depend on the skip.
                self._child_rng()
                self.refresh(evaluate=False)
            else:
                self.refresh(evaluate=self.synchronous_initial)
                if not self.synchronous_initial:
                    self._start_job(XRayJobKind.PROJECTION_EVALUATION)
        except Exception:
            self.close()
            raise

    @property
    def window(self) -> XRayWindow:
        """Return the main window owned by this controller.

        No explicit inputs.

        Returns
        -------
        XRayWindow
            Main window handle.

        Raises
        ------
        RuntimeError
            If the window does not exist yet (during construction) or no longer exists
            (after ``close``).
        """
        if self._window is None:
            raise RuntimeError("the X-Ray window does not exist before construction or after close")
        return self._window

    @property
    def figure(self) -> Figure:
        """Return the main figure owned by this controller.

        No explicit inputs.

        Returns
        -------
        matplotlib.figure.Figure
            Main window handle.

        Raises
        ------
        RuntimeError
            If the figure does not exist yet (during construction) or no longer exists
            (after ``close``).

        Notes
        -----
        The controller creates the figure during construction and releases it in
        ``close``. Between these two events the figure always exists. For this reason the
        accessor returns a ``Figure`` instead of ``Figure | None``. A closed controller
        reports its state instead of returning a released window.
        """
        if self._figure is None:
            raise RuntimeError("the X-Ray figure does not exist before construction or after close")
        return self._figure

    @property
    def active_job(self) -> XRayJobHandle | None:
        """Return the active background-job handle, or None.

        No explicit inputs.

        The handle identifies the queue messages that this controller can apply.

        Returns
        -------
        XRayJobHandle or None
            Current background operation, or None when no controller job is active.
        """

        return self._active_job

    @property
    def ready(self) -> bool:
        """Return whether current projection evidence is ready for use.

        No explicit inputs.

        The controller is ready when it is open, has no active job, and holds nonempty
        projections. The figure must show those projections, and the producing inputs must
        match the current inputs.

        Returns
        -------
        bool
            Whether retained samples are current for projection exports. Selection needs a
            weaker condition, which a bound edit keeps; see :meth:`select_nearest`.

        Notes
        -----
        ``last_error`` does not affect readiness. A failed evaluation keeps the earlier
        projections, and a failed save changes no evidence, so the retained projections stay
        usable while they are current.

        The producing inputs of the retained result are compared with the current inputs
        once. The domain declares its identity and revision among these inputs, so a match
        also excludes domain replacement and recorded edits. Declared model inputs detect
        changes that bypass domain setters. Hidden model state remains unverifiable unless
        the model declares it.
        """
        return (
            not self._closed
            and self.active_job is None
            and bool(self.runtime.projections)
            and self._figure_shows_retained_projections()
            and bool(self.runtime.result_configuration_status("projection")["inputs_match"])
        )

    def _figure_shows_retained_projections(self) -> bool:
        """Return whether the last complete redraw shows the session's projection result.

        No explicit inputs.

        Returns
        -------
        bool
            True when the render stamp names the current ``runtime.projection_result``.

        Notes
        -----
        A missing render stamp means that a redraw is in progress or failed. A stamp for
        another result means that the session changed its projections after the redraw.
        """
        stamp = self._render_stamp
        return stamp is not None and stamp.projection_result is self.runtime.projection_result

    def _selection_available(self) -> bool:
        """Return whether a shown sample can be selected and its values reported.

        No explicit inputs.

        Returns
        -------
        bool
            True when the controller is open, no job runs, the figure shows the retained
            projections, and no input other than a bound changed since they were computed.

        Notes
        -----
        A bound decides only where samples are drawn, so after a bound edit each shown sample
        still holds the model values of its design; see
        :meth:`designoptpy.sso.xray.XRaySession.projection_rows_current`. An edit of a parameter, a
        limit, or a requirement can change those values, so it blocks selection until Update
        Plot. :attr:`ready` keeps the stronger condition, because an export describes the
        projections as a whole.
        """
        return (
            not self._closed
            and self.active_job is None
            and bool(self.runtime.projections)
            and self._figure_shows_retained_projections()
            and self.runtime.projection_rows_current()
        )

    def refresh(self, *, evaluate: bool = True) -> tuple[ProjectionPanel, ...]:
        """Re-evaluate projections and redraw plots and box boundaries.

        Parameters
        ----------
        evaluate : bool, default=True
            If true, request new projection samples from the runtime for the pairs of the
            shown view: ``domain.desired_pairs``, or every ordered pair in the matrix view. If
            false, redraw the runtime's cached projections without model evaluation.

        Returns
        -------
        tuple[ProjectionEvaluation | StoredProjectionEvaluation, ...]
            The drawn projection records in the runtime's configured order: new records
            after a successful evaluation, otherwise the retained records.

        Raises
        ------
        ValueError
            If the current canvas size or resolution is not a positive finite number.
        RuntimeError
            If ``evaluate`` is true while a background job runs.

        Notes
        -----
        Model errors are captured in :attr:`last_error` and shown in the status area so an
        interactive window remains usable. They are not re-raised. The figure then keeps
        showing the retained projections, which the session also keeps, so the figure and an
        export describe the same samples. Redrawing cached evidence moves boundaries without
        resampling. Edited numerical inputs therefore leave those samples historical until
        evaluation replaces them.

        The redraw first invalidates the render stamp. It commits the stamp, with the drawn
        projection result, only when every retained projection has its own axes and the canvas
        finished drawing. The canvas draws at once, not at the next idle event, because
        Matplotlib parses texts such as legend labels only while it draws. A rendering failure,
        and axes for other pairs after a ``desired_pairs`` edit, are stored in
        :attr:`last_error` and leave the stamp invalid. ``ready`` is then False and ``save``
        refuses until a later redraw succeeds.
        """

        self._require_source_mode()
        if evaluate:
            self._require_no_active_job()
        self._render_stamp = None
        self._resized_stamp = None
        self.last_error = None
        self.window.mark_invalid(None)
        self._rejected_note = ""
        self._admit_canvas()
        seconds = self._job_seconds
        if evaluate:
            started = time.perf_counter()
            try:
                self.runtime.evaluate_projections(rng=self._child_rng(), pairs=self._view_pairs())
            except Exception as error:
                # Retain the error so the window remains available for correction; the
                # session keeps its earlier projections.
                self.last_error = error
            seconds = time.perf_counter() - started
        self.window.show_domain(self.domain)
        if self.runtime.selected_values is None:
            self._selected_marker = None
            self.window.clear_selection()
        projections = self.runtime.projections
        # The redraw changes no input, so one capture serves every freshness check below.
        freshness = self._freshness()
        self._update_freshness_notice(freshness)
        drawn_result = self.runtime.projection_result
        rendered = True
        projection_map = {item.dimensions: item for item in projections}
        self._boundary_lines.clear()
        self._boundary_patches.clear()
        self._box_outlines.clear()
        self._selection_markers.clear()
        self._overlays.clear()
        self._background = None
        self._share_drawn.clear()
        self._cell_samples.clear()
        self._lifted_failures = False
        # The artists take the font of the DesignOptPy figures when they are created.
        with _plot_style():
            for pair, axes in self.axes.items():
                axes.clear()
                projection = projection_map.get(pair)
                if projection is not None:
                    try:
                        self._plot_projection(axes, projection)
                    except Exception as error:
                        self.last_error = error
                        rendered = False
                        axes.clear()
                        axes.text(
                            0.5,
                            0.5,
                            "Rendering failed; edit settings and refresh",
                            transform=axes.transAxes,
                            ha="center",
                            wrap=True,
                        )
                self._format_axes(axes, pair)
                self._plot_boundaries(axes, pair)
                self._plot_selection_marker(axes, pair)
            if self._matrix_view:
                # The diagonal of the matrix shows the class shares along each variable.
                for variable, axes in enumerate(self._diagonal_axes):
                    try:
                        self._plot_profile(axes, variable)
                    except Exception as error:
                        self.last_error = error
                        rendered = False
        selected_pair = self._selected_pair
        if (
            self.runtime.selected_values is not None
            and selected_pair is not None
            and self._selected_key
            and selected_pair in self.axes
        ):
            # A redraw can change the class color, so the selection takes the drawn marker.
            self._selected_marker = _artist_marker(self.axes[selected_pair], self._selected_key)
            self.window.show_class_marker(self._selected_marker)
        self._place_selection_markers()
        # One Auto marker factor for the whole figure; see _rescale_auto_markers.
        self._rescale_auto_markers()
        self._fit_titles()
        if projection_map and set(projection_map) != set(self.axes):
            # The axes come from the pairs of the shown view. After a later desired_pairs edit,
            # the figure has no axes for some retained projections, so it cannot show them.
            rendered = False
            if self.last_error is None:
                self.last_error = ValueError(
                    "the figure axes show other design-variable pairs than the retained "
                    "projections; create a new controller to show the changed pairs"
                )
        try:
            with _plot_style():
                self._draw_legend()
        except Exception as error:  # Keep the window available for correction.
            self.last_error = error
            rendered = False
        if self.last_error is None:
            if projections and not self.runtime.is_current("projection", current=freshness.current):
                self._set_status("Plot update required before saving", warning=True)
            else:
                outcome, message, warning = self._completion_message(
                    len(projections), seconds, new_samples=evaluate or self._job_seconds is not None
                )
                if outcome is None:
                    self._set_status(message)
                else:
                    self._set_status(outcome, warning=warning, detail=message)
        else:
            self._pending_optimization_outcome = None
            self._set_status(str(self.last_error), error=True)
        self._update_optimization_state(freshness)
        try:
            # Render now, not at the next idle event: Matplotlib parses texts such as legend
            # labels only while it draws, so only a completed draw proves the figure.
            self.figure.canvas.draw()
        except Exception as error:  # Keep the window available for correction.
            self.last_error = error
            self._set_status(str(error), error=True)
            rendered = False
        if rendered:
            self._render_stamp = _RenderStamp(drawn_result)
        self._update_save_state(freshness)
        return projections

    def _completion_message(
        self, count: int, seconds: float | None, *, new_samples: bool
    ) -> tuple[str | None, str, bool]:
        """Return the status texts of a completed plot update and whether the first is a warning.

        Parameters
        ----------
        count : int
            Number of drawn projections.
        seconds : float or None
            Duration of the evaluation, or None for a redraw without evaluation.
        new_samples : bool
            True when the redraw shows samples that an evaluation just produced. Only then does
            the text report a pending optimization outcome.

        Returns
        -------
        tuple[str or None, str, bool]
            The optimization outcome or None, the plot text, such as ``Plot completed in 1.2 s:
            10 projections ready. Inside the box: 982 of 1,000 samples are valid (98.2 %).``, and
            whether the outcome is a warning. An outcome exists only for the first plot update
            after a model optimization. It is a warning when the optimization stopped without
            convergence. The method then consumes the outcome, so a later update does not repeat
            it.
        """
        duration = "" if seconds is None else f" in {_duration(seconds)}"
        result = self.runtime.projection_result
        reused = 0 if result is None else result.work_plan.reused_pair_count
        copied = 0 if result is None else result.work_plan.copied_pair_count
        # Transposed and copied pairs show earlier samples, so the text states that they needed
        # no model evaluation.
        notes = [
            *([f"{reused} show the samples of their transposed pair"] if reused else []),
            *([f"{copied} keep the samples of the last update"] if copied else []),
        ]
        shared = f" ({'; '.join(notes)})" if notes and not self._stored_source else ""
        message = (
            f"Plot completed{duration}: {count} projections ready{shared}. "
            f"{self._inside_box_summary()}"
        )
        outcome = self._pending_optimization_outcome
        if outcome is None or not new_samples:
            return None, message, False
        self._pending_optimization_outcome = None
        text, converged = outcome
        return text, message, not converged

    def _inside_box_summary(self) -> str:
        """Return how many shown samples inside the solution box are valid.

        No explicit inputs.

        Returns
        -------
        str
            Text such as ``Inside the solid box, pooled over 10 projections: 982 of 1,000 samples
            are valid (98 %).``, the same sentence as the result line of an export.

        Notes
        -----
        A sample lies inside the box when its two plotted coordinates lie inside the box. Its
        other coordinates lie inside the box already, because they were sampled there. For a
        model source, the count pools the samples of all projections, and a transposed pair
        that reuses the samples of its pair counts once (see :meth:`_pooled_text`). Stored rows
        are the exception: every stored projection holds
        the same rows inside the box, so the text counts those rows once, as the legend strip
        and the saved note do (see :meth:`_stored_box_text`). It is a sampled estimate: it is
        evidence, not a proof that every design in the box is valid. The class word follows the
        legend: valid when physical feasibility requirements exist, good otherwise.
        """
        if self._stored_source:
            return self._stored_box_text() or "No stored point lies inside the box."
        # The window and an export state the same pooled count; see _pooled_text.
        return self._pooled_text()

    def _pooled_tallies(self) -> list[tuple[int, int, bool]]:
        """Return the box counts of the projections, each sample set once.

        No explicit inputs.

        Returns
        -------
        list of tuple[int, int, bool]
            :func:`_box_counts` of each projection. A transposed pair that reuses the samples of
            its pair shows the same samples again, so then each unordered pair counts once.
        """
        projections = list(self.runtime.projections)
        result = self.runtime.projection_result
        if result is not None and result.work_plan.reused_pair_count:
            seen: set[frozenset[int]] = set()
            kept = []
            for item in projections:
                pair = frozenset(item.dimensions)
                if pair not in seen:
                    seen.add(pair)
                    kept.append(item)
            projections = kept
        return [_box_counts(item) for item in projections]

    def _pooled_text(self) -> str:
        """Return the pooled count of the good samples inside the solid box, as one sentence.

        No explicit inputs.

        Returns
        -------
        str
            Text such as ``Inside the solid box, pooled over 10 projections: 1,452 of 7,483
            samples are good (19 %).``, or that no sample lies inside the box.

        Notes
        -----
        Every sample inside the box, in any projection, is a uniform sample of the whole box,
        because its other variables were drawn inside the box. The pooled count therefore
        estimates the share of good designs in the box. It is a sampled estimate, not a proof.
        """
        tallies = self._pooled_tallies()
        inside = sum(count for count, _, _ in tallies)
        accepted = sum(count for _, count, _ in tallies)
        if not inside:
            return "No sample lies inside the solid box."
        word = "valid" if any(physical for _, _, physical in tallies) else "good"
        return (
            f"Inside the solid box, pooled over {len(tallies)} projections: {accepted:,} of "
            f"{inside:,} samples are {word} ({_share_text(accepted, inside)})."
        )

    def _optimization_outcome(
        self, seconds: float | None, before: float
    ) -> tuple[str, bool] | None:
        """Return the outcome text of the stored model optimization result.

        Parameters
        ----------
        seconds : float or None
            Duration of the optimization in seconds, or None when unknown.
        before : float
            Fraction of the design space that the solution box covered before the optimization.

        Returns
        -------
        tuple[str, bool] or None
            Text that states, in plain words, why the optimization stopped, and on a second line
            its iteration count, its duration, and the box volume before and after; and whether
            the stop is a convergence. None for a stored-row result, which
            ``_show_stored_optimization_outcome`` reports instead. The Export tab shows the reason
            code.

        Notes
        -----
        The termination reason states why the stochastic search stopped. It is not a proof
        that every design in the box is good, so the text adds no verdict. A stop without
        convergence, such as the iteration limit, makes the status a warning, and the text states
        that the shown box is the last candidate of the stopped search. The volume
        fraction is the product of the box widths divided by the design-space widths. It shows
        how much the box grew or shrank, independent of the units of the variables.
        """
        result = self.runtime.optimization
        reason = getattr(result, "termination_reason", None)
        if reason is None:
            return None
        count = len(getattr(result, "iterations", ()))
        duration = "" if seconds is None else f" in {_duration(seconds)}"
        meaning, converged = _TERMINATION_TEXT.get(str(reason), (f"stopped ({reason})", False))
        retained = "" if converged else "; the box shown is its last candidate"
        text = (
            f"Optimization {meaning}{retained}.\n"
            f"{count} {'iteration' if count == 1 else 'iterations'}"
            f"{duration}. Box volume: {100 * self._box_coverage():.3g} % of the design-space "
            f"volume (was {100 * before:.3g} %)."
        )
        return text, converged

    def _box_coverage(self) -> float:
        """Return the fraction of the design space that the current solution box covers.

        No explicit inputs.

        Returns
        -------
        float
            Product over the variables of the box width divided by the design-space width, in
            the range 0 to 1.
        """
        fraction = 1.0
        for variable in self.domain.variables:
            fraction *= (variable.box_upper - variable.box_lower) / (
                variable.upper - variable.lower
            )
        return fraction

    def _update_optimization_state(self, freshness: _Freshness | None = None) -> None:
        """Show on the Export tab whether an optimization result is stored and current.

        Parameters
        ----------
        freshness : _Freshness or None, default=None
            Freshness of the current event from :meth:`_freshness`. None checks the stored
            optimization result directly.

        Returns
        -------
        None
            No return value. A stored result that no longer matches the inputs blocks a
            combined export, so the text tells the user how to continue.
        """
        reason = getattr(self.runtime.optimization, "termination_reason", None)
        code = "" if reason is None else f" Its termination reason code is {reason}."
        if self.runtime.optimization_result is None:
            self.window.show_optimization_state("No optimization result is stored.", False)
        elif (
            self.runtime.is_current("optimization")
            if freshness is None
            else freshness.optimization_current
        ):
            self.window.show_optimization_state(
                "An optimization result is stored. It matches the current inputs, so a save "
                f"includes it.{code}",
                True,
            )
        else:
            self.window.show_optimization_state(
                "An optimization result is stored, but the inputs changed after the "
                "optimization. A save requires a current result: discard it or optimize "
                f"again.{code}",
                True,
            )

    def optimize(self) -> None:
        """Run box Solution Space Optimization (SSO), update sliders, and evaluate projections.

        No explicit inputs.

        Optimization changes the session's solution box. The method stores a failure in
        :attr:`last_error` and shows it in the status area instead of raising it, which keeps
        the graphical user interface (GUI) available for correction.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        RuntimeError
            If a background job runs; see the class notes.

        Notes
        -----
        With a model, exploration grows the box before sampling; consolidation samples its
        current bounds. With stored data, trimming starts from the valid rows and never grows
        the box. Regions without rows remain untested. Both paths draw one child seed from
        ``rng``, as their background jobs do.

        The status then states why a model optimization stopped, with its iteration count and
        the box coverage before and after, on a line before the plot outcome. Stored-row
        trimming reports its row counts.
        """

        self._require_no_active_job()
        self._set_status("Optimizing…")
        try:
            started = time.perf_counter()
            before = self._box_coverage()
            self.runtime.optimize(rng=self._child_rng())
            self._pending_optimization_outcome = self._optimization_outcome(
                time.perf_counter() - started, before
            )
            self.refresh()
            self._show_stored_optimization_outcome()
        except Exception as error:
            # Keep the graphical user interface usable after a model failure.
            self.last_error = error
            self._set_status(str(error), error=True)

    def set_solution_box(self, variable: int, lower: float, upper: float) -> None:
        """Set one variable's solution bounds and refresh projections.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            New finite solution-box bounds with ``lower <= upper``, inside the variable's
            design-space interval. Domain validation enforces these conditions.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``variable`` is not a non-Boolean integer.
        ValueError
            If ``variable`` is outside the configured design dimensions, or the interval
            violates the domain's box constraints.
        RuntimeError
            If a background job runs; see the class notes.
        """

        variable = _record_index(variable, len(self.domain.variables), name="variable")
        self._require_no_active_job()
        bounds = self.domain.solution_box.as_array()
        bounds[:, variable] = (lower, upper)
        self.domain.set_solution_box(bounds)
        self.refresh()

    def set_design_space(self, variable: int, lower: float, upper: float) -> None:
        """Set one design-space interval and rebuild the graphical user interface (GUI) controls.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            New finite outer design-space bounds. They must continue to contain the current
            solution interval.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``variable`` is not a non-Boolean integer.
        ValueError
            If ``variable`` is outside the configured design dimensions, the new design space
            excludes part of the solution box, or the bounds fail domain validation.
        RuntimeError
            If a background job runs; see the class notes.
        """

        variable = _record_index(variable, len(self.domain.variables), name="variable")
        self._require_no_active_job()
        current = self.domain.variables[variable]
        if lower > current.box_lower or upper < current.box_upper:
            raise ValueError("new design space must continue to contain the solution box")
        variables = list(self.domain.variables)
        variables[variable] = replace(current, lower=lower, upper=upper)
        self.domain.set_design_variables(variables)
        self.refresh()

    def set_qoi_limits(self, quantity: int, lower: float, upper: float) -> None:
        """Set one raw-measure quantity-of-interest acceptance interval and redraw.

        The method requires an ordinary evaluator callable or a ``response`` method that
        returns raw measures. An evaluator with an ``evaluate`` method controls its own
        deficit conversion, so it rejects this edit.

        Parameters
        ----------
        quantity : int
            Zero-based quantity-of-interest (QoI) index.
        lower, upper : float
            Inclusive acceptable limits, not NaN, with ``lower <= upper``. A lower limit of
            ``-inf`` or an upper limit of ``+inf`` leaves that side unbounded. This method
            accepts a restrictive infinite limit (``lower = +inf`` or ``upper = -inf``). For
            an active quantity, the deficit conversion then raises ValueError, and
            :meth:`refresh` stores that error in :attr:`last_error`. An inactive quantity
            uses unbounded effective limits, so its stored limits take effect only when it
            becomes active.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``quantity`` is not a non-Boolean integer.
        ValueError
            If ``quantity`` does not identify a configured QoI, ``lower`` exceeds ``upper``, a
            limit is otherwise invalid, or the evaluator has an ``evaluate`` method.
        RuntimeError
            If a background job runs; see the class notes.

        Notes
        -----
        A raw measure is an original model output. The domain compares it with these limits
        to obtain a normalized deficit. A deficit at or below zero satisfies its requirement.
        An evaluator's ``evaluate`` method already supplies deficits. Its owner controls the
        underlying limits, so changing displayed measure limits cannot change that conversion.
        """

        quantity = _record_index(quantity, len(self.domain.quantities_of_interest), name="quantity")
        self._require_no_active_job()
        current = self.domain.quantities_of_interest[quantity]
        if hasattr(self.domain.evaluator, "evaluate"):
            raise ValueError("measure limits are unavailable for normalized-deficit evaluators")
        quantities = list(self.domain.quantities_of_interest)
        quantities[quantity] = replace(current, lower=lower, upper=upper)
        self.domain.set_quantities_of_interest(quantities)
        self.refresh()

    def set_qoi_active(self, quantity: int, active: bool) -> None:
        """Enable or disable one quantity of interest and refresh labels.

        Parameters
        ----------
        quantity : int
            Zero-based quantity-of-interest (QoI) index.
        active : bool
            Whether this requirement participates in goodness classification.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If quantity is not a non-Boolean integer or active is not Boolean.
        ValueError
            If quantity is outside the configured requirements.
        RuntimeError
            If a background job runs; see the class notes.

        Notes
        -----
        The domain records requirement activation as a model-input edit. Re-evaluation computes
        labels under the new active set instead of presenting previous labels as current.
        """

        quantity = _record_index(quantity, len(self.domain.quantities_of_interest), name="quantity")
        if not isinstance(active, (bool, np.bool_)):
            raise TypeError("active must be bool")
        self._require_no_active_job()
        quantities = list(self.domain.quantities_of_interest)
        quantities[quantity] = replace(quantities[quantity], active=bool(active))
        self.domain.set_quantities_of_interest(quantities)
        self.refresh()

    def set_parameter(self, parameter: int, value: float) -> None:
        """Set one shared model parameter and redraw function-based mappings.

        Parameters
        ----------
        parameter : int
            Zero-based design-parameter index.
        value : float
            Finite replacement parameter value passed to subsequent mapping calls.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If parameter is not a non-Boolean integer.
        ValueError
            If parameter is outside the configured records or value is not finite.
        RuntimeError
            If a background job runs; see the class notes.

        Notes
        -----
        The parameter belongs to every sampled design. A change can affect all raw quantities,
        so refresh requests complete new projections rather than editing cached labels alone.
        """

        parameter = _record_index(parameter, len(self.domain.parameters), name="parameter")
        self._require_no_active_job()
        parameters = list(self.domain.parameters)
        parameters[parameter] = replace(parameters[parameter], value=float(value))
        self.domain.set_system_parameters(parameters)
        self.refresh()

    def select_nearest(self, pair: tuple[int, int], x: float, y: float) -> np.ndarray | None:
        """Select the projected sample nearest an axes coordinate.

        The status text shows the clicked pair's named coordinates first, followed by up to two
        named quantities. Raw measures show their configured units. Normalized deficits are
        dimensionless. The text reports counts of omitted design coordinates and quantities.
        The method retains all selected arrays. Then it calls each function in
        ``selection_callbacks``. A function that the controller calls after an event is a
        callback. The row arrays are defensive copies: editing a returned row cannot change
        retained selection data.

        The status text shows model response and physical feasibility as separate states. A
        model rejection has no physical feasibility classification because the model gave no
        response. Zero physical deficit columns mean that physical feasibility is not
        required.

        Parameters
        ----------
        pair : tuple[int, int]
            Design-variable dimensions shown on the projection axes.
        x, y : float
            Cursor coordinate in the pair's design units.

        Returns
        -------
        ndarray of shape (n_variables,) or None
            Defensive copy of the selected full design, or ``None`` when the projection is
            unavailable or contains no samples. An active job also prevents selection, and so
            does an edit of an input other than a bound until the next plot update.

        Notes
        -----
        A bound edit keeps selection available. The bounds decide only where samples are
        drawn, so each shown sample still holds the model values of its design.

        Distance is normalized by each axis span of the shown projection, preventing a
        large-unit variable from dominating selection. The axes keep the design space of their
        last draw, so a design-space edit changes this measure only after the next draw. Each
        callback receives its own copy of the selected row. Replacing projection
        evidence clears the retained selection and its quantities.
        """

        if not self._selection_available():
            return None
        projection = next(
            (item for item in self.runtime.projections if item.dimensions == pair),
            None,
        )
        if projection is None or projection.samples.shape[0] == 0:
            return None
        dimensions = np.asarray(pair)
        scale = np.ptp([self.axes[pair].get_xlim(), self.axes[pair].get_ylim()], axis=1)
        target = np.asarray([x, y])
        distance = np.linalg.norm((projection.samples[:, dimensions] - target) / scale, axis=1)
        return self._select_row(pair, projection, int(np.argmin(distance)))

    def _select_row(
        self, pair: tuple[int, int], projection: ProjectionPanel, row: int
    ) -> np.ndarray:
        """Select one sample row of a shown projection and report it.

        Parameters
        ----------
        pair : tuple[int, int]
            Design-variable dimensions of the projection.
        projection : ProjectionEvaluation or StoredProjectionEvaluation
            Retained projection of ``pair`` with at least one sample.
        row : int
            Zero-based sample row in ``projection``.

        Returns
        -------
        ndarray of shape (n_variables,)
            Defensive copy of the selected full design.

        Notes
        -----
        The method retains the row and its quantities, updates the Inspect tab, places the
        selection rings, and calls each function in ``selection_callbacks`` with its own copy.
        The caller checks that selection is available; see :meth:`select_nearest`.
        """
        selected = cast(np.ndarray, projection.samples[row].copy())
        self.runtime.selected_values = selected.copy()
        metadata = projection.evaluation_metadata
        quantities: dict[str, object] = {}
        for name in ("performance_measure", "physical_feasibility_measure"):
            values = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            array = np.asarray(values) if values is not None else None
            quantities[name] = array[row].copy() if array is not None and array.ndim == 2 else None
        for name in ("performance_deficit", "physical_feasibility_deficit"):
            values = np.asarray(getattr(projection, name))
            quantities[name] = values[row].copy()
        self.runtime.selected_quantities = quantities
        rejected = projection.model_rejected
        response_status = (
            "unavailable" if rejected is None else "rejected" if rejected[row] else "available"
        )
        physical_deficit = projection.physical_feasibility_deficit
        if response_status == "rejected" or physical_deficit is None:
            physical_status = "unavailable"
        elif physical_deficit.shape[1] == 0:
            physical_status = "not required"
        else:
            physical_status = "feasible" if np.all(physical_deficit[row] <= 0) else "infeasible"
        raw = quantities["performance_measure"]
        values = cast(np.ndarray, quantities["performance_deficit"] if raw is None else raw)
        prefix = "Deficit (dimensionless): " if raw is None else ""
        classification, marker_key = self._selected_class(projection, row)
        marker = _artist_marker(self.axes[pair], marker_key)
        self._selected_marker = marker
        self._selected_key = marker_key
        names = [self.domain.variables[index].display_name or "" for index in pair]
        self.window.show_selection(
            [
                *(exact_text(value) for value in selected),
                *(prefix + exact_text(value) for value in values),
            ],
            response_status,
            physical_status,
            raw is None,
            classification=classification,
            classification_marker=marker,
            quantity_states=self._quantity_states(
                np.asarray(quantities["performance_deficit"]), raw is None
            ),
            projection=f"{rich_text(names[0])} (horizontal) vs. {rich_text(names[1])} (vertical)",
        )
        self._selected_pair = pair
        self._place_selection_markers()
        self._blit_overlays()
        for callback in self.selection_callbacks:
            callback(selected.copy())
        return selected

    def _on_clear_selection(self) -> None:
        """Remove the selected sample, its values, and its rings.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        if self._closed:
            return
        self.runtime.selected_values = None
        self.runtime.selected_quantities.clear()
        self._selected_pair = None
        self._selected_marker = None
        self.window.clear_selection()
        self._place_selection_markers()
        self._blit_overlays()

    def _on_selection_step(self, horizontal: int, vertical: int) -> None:
        """Select the nearest sample in one direction from the selected sample.

        Parameters
        ----------
        horizontal, vertical : int
            Direction in the projection of the selection: -1, 0, or 1 on each axis.

        Returns
        -------
        None
            No return value. Without a sample in that direction, the selection stays. Without a
            selection, the step selects a first sample; see :meth:`_select_first_sample`.

        Notes
        -----
        The step gives a keyboard path to every sample. It measures distances in fractions of
        the shown axis spans, as a click does. It first looks inside a 90-degree cone around
        the direction, so the step follows the arrow, and then anywhere ahead of the selection.
        """
        pair, selected = self._selected_pair, self.runtime.selected_values
        if not self._selection_available():
            return
        if pair is None or selected is None:
            self._select_first_sample()
            return
        projection = next(
            (item for item in self.runtime.projections if item.dimensions == pair), None
        )
        if projection is None:
            return
        dimensions = np.asarray(pair)
        scale = np.ptp([self.axes[pair].get_xlim(), self.axes[pair].get_ylim()], axis=1)
        offsets = (projection.samples[:, dimensions] - selected[dimensions]) / scale
        along = offsets @ np.asarray([horizontal, vertical], dtype=float)
        across = np.abs(offsets @ np.asarray([-vertical, horizontal], dtype=float))
        distance = np.linalg.norm(offsets, axis=1)
        for candidates in (
            np.flatnonzero((along > 0) & (across <= along)),
            np.flatnonzero(along > 0),
        ):
            if candidates.size:
                # The availability check above holds for the whole step, so the found row is
                # selected directly. It is the first row with the smallest step distance, which
                # is also the row that a click on its coordinates selects.
                self._select_row(pair, projection, int(candidates[np.argmin(distance[candidates])]))
                return

    def _select_first_sample(self) -> None:
        """Select the sample nearest to the box center of the first projection, on Inspect.

        No explicit inputs.

        Returns
        -------
        None
            No return value. Outside the Inspect tab, or without samples, nothing changes.

        Notes
        -----
        The arrow keys step from the selected sample, so a keyboard user needs a first
        selection. The box center lies among the samples that the box encloses.
        """
        if not self.window.values_tab_active():
            return
        for projection in self.runtime.projections:
            pair = projection.dimensions
            if pair not in self.axes or projection.samples.shape[0] == 0:
                continue
            box = projection.solution_box
            center = (box.lower + box.upper) / 2.0
            self.select_nearest(pair, float(center[pair[0]]), float(center[pair[1]]))
            return

    def _on_revert_box(self) -> None:
        """Return the design space and the solution box to those of the shown samples.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The revert undoes bound edits since the last plot update, so the user can try a bound and
        go back. It changes no other input, such as a limit or a parameter.
        """
        projections = self.runtime.projections
        if self._closed or not projections:
            return
        space, box = projections[0].design_space, projections[0].solution_box

        def edit() -> None:
            """Install the bounds of the shown samples. The function has no inputs or output."""
            records = [
                replace(
                    variable,
                    lower=float(space.lower[index]),
                    upper=float(space.upper[index]),
                    box_lower=float(box.lower[index]),
                    box_upper=float(box.upper[index]),
                )
                for index, variable in enumerate(self.domain.variables)
            ]
            if records != list(self.domain.variables):
                self.domain.set_design_variables(records)
                self._set_status("Bounds reverted to those of the shown samples.")

        self._apply_user_edit(edit, "the reverted bounds")

    def _on_bound_revert(self, variable: int, box: bool, bound: int) -> None:
        """Return one bound to its value at the last plot update.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        box : bool
            True for a solution-box bound, False for a design-space bound.
        bound : int
            0 for the lower bound, 1 for the upper bound.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The revert passes the exact text of the plotted value through the edit of the field, so
        it uses the same checks and messages as a typed value. Python's ``repr`` writes the
        shortest text that converts back to the same number, so no digit is lost.
        """
        projections = self.runtime.projections
        if self._closed or not projections:
            return
        source = projections[0].solution_box if box else projections[0].design_space
        value = float((source.lower if bound == 0 else source.upper)[variable])
        if box:
            self._on_box_bound_edited(variable, bound, repr(value))
        else:
            self._on_space_bound_edited(variable, bound, repr(value))

    def _on_row_revert(self, variable: int, box: bool) -> None:
        """Return one row of bounds to its values at the last plot update.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        box : bool
            True for the solution box, False for the design space.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Both bounds of the row change in one edit. Two separate edits could clip the first bound
        at the other bound, which has not been reverted yet. A reverted design space keeps the box
        inside it, and a reverted box that lies outside a changed design space is rejected with
        a message.
        """
        projections = self.runtime.projections
        if self._closed or not projections:
            return
        source = projections[0].solution_box if box else projections[0].design_space
        lower, upper = float(source.lower[variable]), float(source.upper[variable])
        name = self._variable_name(variable)
        part = "solution box" if box else "design space"

        def edit() -> None:
            """Install the plotted row. The function has no inputs and no output."""
            record = self.domain.variables[variable]
            if box:
                bounds = self.domain.solution_box.as_array()
                if (bounds[0, variable], bounds[1, variable]) == (lower, upper):
                    return
                bounds[:, variable] = (lower, upper)
                self.domain.set_solution_box(bounds)
            else:
                if (record.lower, record.upper) == (lower, upper):
                    return
                records = list(self.domain.variables)
                records[variable] = replace(
                    record,
                    lower=lower,
                    upper=upper,
                    box_lower=min(max(record.box_lower, lower), upper),
                    box_upper=min(max(record.box_upper, lower), upper),
                )
                self.domain.set_design_variables(records)
            self._set_status(
                f"Reverted the {name} {part} to its values at the last plot update.", rich=True
            )

        self._apply_user_edit(edit, f"the {name} {part}")

    def _on_marker_scale_changed(self, scale: float | None) -> None:
        """Draw the sample markers with a new size factor, without model evaluation.

        Parameters
        ----------
        scale : float or None
            Positive factor on the marker areas, or None for Auto; see
            :meth:`_auto_marker_scale`.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A marker size changes the display only, so current samples stay current. During a job,
        the next redraw applies the new size.
        """
        self._marker_scale = scale
        if not self._closed and self._active_job is None:
            self.refresh(evaluate=False)

    def _on_share_view_changed(self, shares: bool) -> None:
        """Show sample markers or class shares in grid cells, without model evaluation.

        Parameters
        ----------
        shares : bool
            True shows the class shares of each projection in grid cells (see
            :meth:`_plot_shares`); False shows one marker per sample.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The choice changes the display only, so current samples stay current, and a save
        exports the shown display. During a job, the next redraw applies the choice.
        """
        self._share_view = shares
        if not self._closed and self._active_job is None:
            self.refresh(evaluate=False)

    def _selected_class(self, projection: ProjectionPanel, row: int) -> tuple[str, str]:
        """Return the class text of one projection row and the legend label of its marker.

        Parameters
        ----------
        projection : ProjectionEvaluation or StoredProjectionEvaluation
            Retained projection that holds the row.
        row : int
            Zero-based row index.

        Returns
        -------
        tuple[str, str]
            The class text, such as ``Valid design`` (the library label ``valid design`` with a
            capital letter) or the violation text of a requirement,
            and the key of the marker on top, which gives the class color: the identifier of a
            requirement class, because violation texts can repeat, or a legend label.

        Notes
        -----
        The class follows the categories of ``plot_projection``. A model rejection has no
        requirement class. A row can violate a requirement and be physically infeasible at
        once; the text then names both, as the plot draws both markers.
        """
        rejected = projection.model_rejected
        if rejected is not None and rejected[row]:
            label = "rejected row" if self._stored_source else "model rejected"
            return label.capitalize(), label
        parts: list[str] = []
        labels: list[str] = []
        violated = int(projection.requirement_violated[row])
        if violated > 0:
            quantities = self.domain.quantities_of_interest
            if self.domain.marker_colors_criterion is None:
                parts.append("Bad design")
                # The merged class is requirement class 1; its id survives a configured label.
                labels.append(f"{_REQUIREMENT_GID}1")
            elif violated <= len(quantities):
                parts.append(quantities[violated - 1].violation_text)
                labels.append(f"{_REQUIREMENT_GID}{violated}")
            else:
                # plot_projection names an index without a quantity record this way; the class
                # keeps its id when a configured label renames it.
                parts.append(f"violates requirement {violated}")
                labels.append(f"{_REQUIREMENT_GID}{violated}")
        if not projection.is_feasible[row]:
            parts.append("physically infeasible")
            labels.append("physically infeasible")
        if not parts:
            # The text starts with a capital letter, as the legend does; the key is the label.
            label = next(
                (
                    str(artist.get_label())
                    for axes in self.axes.values()
                    for artist in axes.collections
                    if artist.get_label() in ("valid design", "good design")
                ),
                "valid design",
            )
            return label[:1].upper() + label[1:], label
        text = "; ".join(parts)
        return text[:1].upper() + text[1:], labels[0]

    def _quantity_states(
        self, deficits: np.ndarray, dimensionless: bool
    ) -> list[tuple[str, bool | None]]:
        """Return, for each quantity of interest, whether the selected sample meets its limits.

        Parameters
        ----------
        deficits : ndarray of shape (n_quantities,)
            Normalized performance deficits of the selected sample.
        dimensionless : bool
            True when the shown values are deficits, so the limits are stated as deficits.

        Returns
        -------
        list of tuple[str, bool or None]
            State text and whether the sample meets the limits. None marks a quantity that is
            not applied or a value that is unavailable.

        Notes
        -----
        A deficit at or below zero meets the requirement, and a positive deficit violates it.
        A positive infinite deficit is a model rejection. The text states the limits in the
        units of the shown value, so the user can check the value against them.
        """
        states: list[tuple[str, bool | None]] = []
        for quantity, deficit in zip(self.domain.quantities_of_interest, deficits, strict=False):
            if not quantity.active:
                states.append(("not applied", None))
                continue
            if np.isnan(deficit):
                states.append(("unavailable", None))
                continue
            if deficit == np.inf:
                states.append(("rejected", False))
                continue
            meets = bool(deficit <= 0)
            verb = "meets" if meets else "violates"
            if dimensionless:
                text = f"{verb} deficit ≤ 0"
            elif quantity.lower == -np.inf:
                text = f"{verb} limit ≤ {exact_text(quantity.upper)}"
            elif quantity.upper == np.inf:
                text = f"{verb} limit ≥ {exact_text(quantity.lower)}"
            else:
                text = f"{verb} limits [{exact_text(quantity.lower)}, {exact_text(quantity.upper)}]"
            states.append((text, meets))
        return states

    def save(self, directory: str | Path | None = None) -> Path:
        """Save a timestamped combined figure, per-axis images, results table, and numeric archive.

        The method requires current projection evidence and a current result for any retained
        optimization. It writes ``projections.png`` and one Portable Network Graphics (PNG)
        image per projection. Per-axis filenames are ``plot_axis_x-{name}_y-{name}.png``;
        export resolution defaults to 300 dots per inch. It also writes a comma-separated
        values (CSV) table to ``results.csv`` and a compressed NumPy archive to ``data.npz``.

        The application writes the table as CSV. ``XRaySession.export_results_workbook``
        writes the same rows as an Excel workbook.

        Parameters
        ----------
        directory : str or pathlib.Path, optional
            Parent output directory. The default is ``RESULTS/XRay`` below the
            current working directory.

        Returns
        -------
        pathlib.Path
            Newly created timestamped folder containing ``projections.png``,
            one ``plot_axis_x-*_y-*.png`` file per projection, ``results.csv``
            (when projections have been evaluated), and ``data.npz``.

        Raises
        ------
        FileExistsError
            If the timestamped destination already exists.
        OSError
            If the directory, image, table, or archive cannot be written.
        ValueError
            If retained evidence is stale, or the figure does not show the retained projection
            result. Also if an export image has a size that is not a positive finite number.

        Notes
        -----
        The images and the numeric files must describe the same samples. The render stamp
        records which projection result the figure shows; a missing or different stamp,
        for example after a rendering failure, rejects the save before anything is written.

        The images omit the selection ring, because it marks an interactive choice and not a
        result. The save validates the size of every export image before writing. No pixel or byte
        limit applies to the images or the written files. An image that does not fit in memory
        raises the Matplotlib error or ``MemoryError``. The figure is rendered once at the
        export resolution, and the per-axis images are crops of that image. The writers fill a
        staged folder. The folder is renamed into the destination only when every writer
        finished. Failed writers remove their staging folder and do not publish an
        incomplete export.

        This method does all the work before it returns, so a caller without an event loop
        can use it. The Save button and the S key run the same steps, but they write the files
        on the background worker; see :meth:`_start_save`.
        """

        root, folder = self._export_destination(directory)
        with self._export_layout():
            extents = self._admit_save_canvases()
            self._write_export(folder, extents)
        self.runtime.save_directory = root
        self._set_status(f"Saved to {folder}")
        return folder

    def _export_destination(self, directory: str | Path | None) -> tuple[Path, Path]:
        """Check that the retained evidence can be saved and name the new export folder.

        Parameters
        ----------
        directory : str or pathlib.Path or None
            Parent output directory. None selects ``RESULTS/XRay`` below the current working
            directory.

        Returns
        -------
        tuple[pathlib.Path, pathlib.Path]
            The parent directory and the new timestamped folder below it. Neither is created.

        Raises
        ------
        ValueError
            If retained evidence is stale, or the figure does not show the retained projection
            result.
        FileExistsError
            If the timestamped folder already exists.
        """
        self.runtime.validate_export()
        if not self._figure_shows_retained_projections():
            raise ValueError(
                "the X-Ray figure does not show the retained projection result; "
                "redraw it with refresh before saving"
            )
        root = Path.cwd() / "RESULTS" / "XRay" if directory is None else Path(directory)
        folder = root / f"XRay-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        if folder.exists():
            raise FileExistsError(f"X-Ray save destination already exists: {folder}")
        return root, folder

    def _start_save(self, directory: str | Path | None) -> None:
        """Render a save on the controller thread and write its files on the background worker.

        The Save button and the S key call this method. It runs the checks of :meth:`save` and
        renders the images with Matplotlib, which must stay on the controller thread. The worker
        then encodes the Portable Network Graphics (PNG) images and writes the table and the
        archive, so the window stays responsive. The controls stay locked as during other jobs,
        and the progress row counts the written files. :meth:`poll_jobs` reports
        ``Saved to ...`` when the folder is published, or stores the write error in
        :attr:`last_error` and the status, as :meth:`save_safely` does. A request while a job
        runs or after closure is ignored.

        Parameters
        ----------
        directory : str or pathlib.Path or None
            Parent output directory, as for :meth:`save`.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The worker reads only inputs that no other thread changes: the rendered pixels, the
        image file names and crop boxes, a copy of the session with a snapshot of the domain,
        and one capture of the declared inputs, taken on the controller thread at the click.
        The writers check freshness and write the session record against this capture. An
        evaluator or sampler without ``clone_configuration`` stays shared with the snapshot,
        but the worker does not read its configuration again. A domain or model edit during
        the write therefore cannot change or reject the saved evidence. As
        in :meth:`save`, the staged folder is renamed into the destination only after every
        file is written. An export job cannot be cancelled; see
        :class:`~designoptpy.xray._jobs.XRayJobService`. The total work equals that of
        :meth:`save`; only its place changes.
        """
        if self._active_job is not None or self._closed:
            return
        try:
            # poll_jobs records the parent of the published folder as the save directory.
            _, folder = self._export_destination(directory)
            # A copy with the same results and a snapshot of the domain (same identity and
            # revision), so the worker reads evidence that later edits cannot change.
            session = XRaySession(
                self.domain.snapshot(),
                projection_result=self.runtime.projection_result,
                optimization_result=self.runtime.optimization_result,
                optimization_configuration=self.runtime.optimization_configuration,
            )
            with self._export_layout():
                export = self._prepare_export(self._admit_save_canvases(), session)

            def write(progress: Callable[[int, int], None]) -> Path:
                """Write the prepared files into a staged folder and publish it, on the worker.

                Parameters
                ----------
                progress : Callable[[int, int], None]
                    Callback that receives the written and total file counts.

                Returns
                -------
                pathlib.Path
                    The published export folder.
                """
                with _staged_export(folder) as staging:
                    _write_export_files(staging, export, progress)
                return folder

            handle = self.job_service.submit_export(write, export.file_count)
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)
            return
        self._active_job = handle
        self._job_started = time.perf_counter()
        self._set_background_controls(False)
        self.window.show_progress(0, export.file_count)
        self._update_freshness_notice()
        self._set_status("Saving…")

    @contextmanager
    def _export_layout(self) -> Iterator[None]:
        """Show the legend in the figure while a save writes it.

        No explicit inputs.

        Yields
        ------
        None
            The figure holds the export layout until the block ends.

        Notes
        -----
        The window shows the legend in a strip outside the figure, but a saved figure must hold
        its own legend. The method adds one tile for the legend, before the first projection,
        grows the figure by the rows that this tile needs, so every tile keeps its size, and
        places the axes again. When the projections fill at most one row, the legend takes one
        more column of that row instead, so the export has no row that holds the legend alone.
        In the matrix view, the legend takes one more column at the right, as high as the matrix,
        so row ``i`` still holds variable ``i`` on every vertical axis, also when the window shows
        one projection. A band below the projections, across the whole width, holds the note of
        :meth:`_sampling_note` at ``_NOTE_SIZE``; the figure grows by the height of the band, so
        the tiles keep their size, and the legend keeps a readable size. At the end it
        restores the size and the layout of the window and redraws the canvas, so the kept pixels
        of the window match the window again.
        """
        figure, legend_axes = self.figure, self.legend_axes
        if legend_axes is None:
            yield
            return
        width, height = figure.get_size_inches()
        grid = self._grid_shape
        rows, columns = grid
        export_width = width
        matrix_grid = self._default_grid(len(self.axes))
        if self._matrix_view and grid != matrix_grid:
            # The single-projection view reports one column, but a matrix export keeps one row
            # per variable, with square tiles of the current tile height.
            columns = matrix_grid[1]
            self._grid_shape = matrix_grid
            export_width = height * columns / rows
        if self._matrix_view:
            # The legend column at the right has the width of one tile.
            export_width = export_width / columns * (columns + 1)
        elif len(self.axes) <= columns:
            # One row of projections: the legend takes one more column in the same row, so the
            # export has no row that holds the legend alone.
            export_width = width / columns * (len(self.axes) + 1)
            columns = len(self.axes) + 1
            self._grid_shape = (rows, columns)
        export_rows = (
            matrix_grid[0]
            if self._matrix_view
            else ceil((len(self.axes) + self._legend_tiles()) / columns)
        )
        # The note on what each projection samples lies in a band below the projections, across
        # the whole width, so the legend keeps a readable size and the note is not squeezed into
        # the narrow legend column.
        note = self._sampling_note().replace(" %", "\x00%")
        # Lines of at most _NOTE_CHARACTERS characters scan more easily than full-width lines.
        characters = min(
            max(int((export_width - 2 * _LEGEND_INSET) * 72.0 / (0.47 * _NOTE_SIZE)), 40),
            _NOTE_CHARACTERS,
        )
        note = wrap_text_to_limit(note, characters).replace("\x00", " ")
        footer = (note.count("\n") + 1) * _NOTE_SIZE * 1.3 / 72.0 + 2 * _LEGEND_INSET
        figure.set_size_inches(export_width, height * export_rows / rows + footer, forward=False)
        self._footer_inches = footer
        with _plot_style():
            note_text = figure.text(
                _LEGEND_INSET / export_width,
                (footer - _LEGEND_INSET) / (height * export_rows / rows + footer),
                note,
                ha="left",
                va="top",
                fontsize=_NOTE_SIZE,
                color=NEUTRAL_COLOR,
                linespacing=1.3,
            )
        legend_axes.set_visible(True)
        # A saved figure shows current evidence, so the dashed current box normally lies on the
        # solid box of the samples. The export then draws the solid box alone, as one clean line.
        hidden = list(self._box_outlines) if self._boxes_coincide() else []
        for outline in hidden:
            outline.set_visible(False)
        try:
            self._place_axes(legend_tile=True)
            with _plot_style():
                self._fit_legend_tile()
            _even_legend_markers(legend_axes.get_legend())
            yield
        finally:
            note_text.remove()
            self._footer_inches = 0.0
            for outline in hidden:
                outline.set_visible(True)
            legend_axes.set_visible(False)
            self._grid_shape = grid
            figure.set_size_inches(width, height, forward=False)
            self._place_axes()
            self._background = None
            cast(Any, figure.canvas).draw()

    def _write_export(self, folder: Path, extents: Mapping[tuple[int, int], Bbox]) -> None:
        """Write the images, the results table, and the archive into a new export folder.

        Parameters
        ----------
        folder : pathlib.Path
            New timestamped destination. A staged folder receives the files first.
        extents : Mapping[tuple[int, int], Bbox]
            Tight bounding box of each projection in inches, from
            :meth:`_admit_save_canvases`.

        Returns
        -------
        None
            No return value.
        """
        with _staged_export(folder) as staging:
            _write_export_files(staging, self._prepare_export(extents, self.runtime))

    def save_safely(self, directory: str | Path | None = None) -> Path | None:
        """Save outputs while retaining write failures as controller state.

        Parameters
        ----------
        directory : str or pathlib.Path, optional
            Parent output directory forwarded to :meth:`save`.

        Returns
        -------
        pathlib.Path or None
            The new output folder, or ``None`` when saving fails. A failure is
            exposed through :attr:`last_error` and the controller status.
        """

        try:
            return self.save(directory)
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)
            return None

    def discard_optimization(self) -> None:
        """Discard previous optimizer evidence without changing manual bounds or samples.

        No explicit inputs.

        If a job is active, retain all evidence and report in the status area that the caller
        must wait. Otherwise clear the optimization result and its producing metadata, then
        redraw the cached projections. Projection freshness remains independent: removing a
        historical optimizer result permits a combined export only when the retained
        projections themselves are current.
        If no optimization result is stored, show a warning and keep the current display.

        Returns
        -------
        None
            No return value.
        """
        if self.active_job is not None:
            self._set_status("Wait for the active job before discarding optimization", warning=True)
            return
        if self.runtime.optimization_result is None:
            self._set_status("Nothing discarded: no optimization result is stored", warning=True)
            return
        self.runtime.discard_optimization()
        self.refresh(evaluate=False)
        self._set_status("Optimization result discarded: current box and projections preserved")

    def _admit_save_canvases(self) -> dict[tuple[int, int], Bbox]:
        """Validate the size and resolution of every export image of a save before writing.

        No explicit inputs.

        Returns
        -------
        dict[tuple[int, int], Bbox]
            Tight bounding box of each projection in inches, keyed by its pair, from one draw of
            the export layout at the current figure resolution. A projection without a box has
            no entry. The images of the save crop these boxes.

        Raises
        ------
        ValueError
            If the current canvas, the full export canvas, or a cropped projection has a size
            or resolution that is not a positive finite number.

        Notes
        -----
        Validating every image first means that a save with an invalid image size fails
        before any file is written. No pixel or memory limit applies. The layout does not
        change until the save ends, so the image writer uses these boxes and needs no second
        draw. The selection rings are clipped to their axes, so they cannot enlarge a box.
        """
        self._admit_canvas()
        dpi = self.render_policy.export_dpi
        figure_size = self.figure.get_size_inches()
        self.render_policy.plan(
            len(self.axes),
            float(figure_size[0]),
            float(figure_size[1]),
            dpi=dpi,
        )
        extents: dict[tuple[int, int], Bbox] = {}
        if self.axes:
            self.figure.canvas.draw()
            renderer = cast(Any, self.figure.canvas).get_renderer()
            for pair, axes in self.axes.items():
                bbox = axes.get_tightbbox(renderer)
                if bbox is None:
                    continue
                extent = bbox.transformed(self.figure.dpi_scale_trans.inverted())
                self.render_policy.plan(1, extent.width, extent.height, dpi=dpi)
                extents[pair] = extent
        return extents

    def _prepare_export(
        self, extents: Mapping[tuple[int, int], Bbox], session: XRaySession
    ) -> _PreparedExport:
        """Render the figure once for a save and plan one cropped image per projection axes.

        The method renders the whole figure once at ``render_policy.export_dpi``, which
        defaults to 300 dots per inch (DPI). The render becomes ``projections.png``, and each
        projection image is a crop of it. Files are named after their variable pairs. The
        method filters invalid filename characters. When names would collide without regard
        to letter case, it adds the pair indices, then a counter. The method encodes and
        writes no file; :func:`_write_export_files` does that from the returned record.

        Parameters
        ----------
        extents : Mapping[tuple[int, int], Bbox]
            Tight bounding box of each projection in inches, from
            :meth:`_admit_save_canvases`. A pair without a box gets no image.
        session : XRaySession
            Session whose results the table and the archive of the save store: the live
            session for :meth:`save`, or a copy for :meth:`_start_save`.

        Returns
        -------
        _PreparedExport
            Whole-figure pixels, the source of each image file, ``session``, and one capture
            of the declared inputs of ``session.domain``, taken now on this thread.

        Raises
        ------
        RuntimeError
            If the render does not have the pixel size of the figure at the export resolution.

        Notes
        -----
        :meth:`save` validates every image size first, in ``_admit_save_canvases``. The
        selection ring marks an interactive choice, not a result, so the render omits it.

        Each projection image holds the pixels of the render inside the tight bounding box of
        its axes. This box is the smallest rectangle around the axes, its labels, and its tick
        labels. The box comes from the draw of ``_admit_save_canvases`` at the current figure
        resolution and is converted to export pixels. Its corner is rounded to the nearest
        pixel, and its width and height are truncated, as Matplotlib sizes an image with
        ``bbox_inches``. A crop therefore
        matches a separate ``savefig(..., bbox_inches=extent)`` render to within half a pixel
        of position, and it costs no second render.

        Two cases keep a separate render, which the method encodes at once. In the first case,
        a box extends outside the figure, for example with a long axis label at the figure
        edge. The figure render does not hold the pixels outside the figure, so that
        projection image is rendered with ``bbox_inches=extent``. In the second case, the
        Matplotlib setting ``savefig.bbox="tight"`` crops a saved figure. Then
        ``projections.png`` comes from its own ``savefig`` call, and the crops still come from
        the whole-figure render.
        """

        dpi = self.render_policy.export_dpi
        markers = [ring for pair in self._selection_markers.values() for ring in pair]
        shown = [ring.get_visible() for ring in markers]
        for ring in markers:
            ring.set_visible(False)
        try:
            buffer = io.BytesIO()
            # The crops need the whole figure, whatever the savefig.bbox setting. The explicit
            # figure bounds override that setting for this call only.
            self.figure.savefig(buffer, format="rgba", dpi=dpi, bbox_inches=self.figure.bbox_inches)
            width_inches, height_inches = self.figure.get_size_inches()
            # Matplotlib truncates the render size, but it rounds up a size within 1e-8 pixel
            # below an integer, so that a floating-point error does not lose a pixel row. The
            # check uses the same rule; plain truncation rejected sizes such as
            # 902.9999999999999 pixels.
            rows, columns = (int(size * dpi + 1e-8) for size in (height_inches, width_inches))
            if buffer.getbuffer().nbytes != rows * columns * 4:
                raise RuntimeError("the export render does not have the expected pixel size")
            pixels = np.frombuffer(buffer.getbuffer(), dtype=np.uint8).reshape(rows, columns, 4)
            images: list[tuple[str, tuple[int, int, int, int] | bytes]] = []
            if mpl.rcParams["savefig.bbox"] is None:
                images.append(("projections.png", (0, 0, rows, columns)))
            else:
                stream = io.BytesIO()
                self.figure.savefig(stream, format="png", dpi=dpi)
                images.append(("projections.png", stream.getvalue()))
            names = tuple(item.name for item in self.domain.variables)
            used_filenames: set[str] = set()
            for pair in self.axes:
                extent = extents.get(pair)
                if extent is None:
                    continue
                x_name = _filename_component(names[pair[0]])
                y_name = _filename_component(names[pair[1]])
                stem = f"plot_axis_x-{x_name}_y-{y_name}"
                filename = f"{stem}.png"
                if filename.casefold() in used_filenames:
                    candidate = f"{stem}_x-{pair[0]}_y-{pair[1]}"
                    filename = f"{candidate}.png"
                    suffix = 1
                    while filename.casefold() in used_filenames:
                        filename = f"{candidate}_{suffix}.png"
                        suffix += 1
                used_filenames.add(filename.casefold())
                left = round(extent.x0 * dpi)
                width = int(extent.width * dpi)
                height = int(extent.height * dpi)
                top = rows - round(extent.y0 * dpi) - height
                if left < 0 or top < 0 or left + width > columns or top + height > rows:
                    # Part of the box lies outside the figure, so only its own render draws it.
                    stream = io.BytesIO()
                    self.figure.savefig(stream, format="png", dpi=dpi, bbox_inches=extent)
                    images.append((filename, stream.getvalue()))
                    continue
                images.append((filename, (top, left, height, width)))
        finally:
            for ring, visible in zip(markers, shown, strict=True):
                ring.set_visible(visible)
        # The writers compare this capture, so a worker never reads shared collaborators again.
        return _PreparedExport(
            pixels, dpi, tuple(images), session, capture_configuration(session.domain)
        )

    def show(self, *, block: bool | None = None) -> None:
        """Maximize the window on the configured monitor and optionally run the Qt event loop.

        Parameters
        ----------
        block : bool or None, optional
            True runs the event loop until the last window closes. False returns at once. None
            blocks except in an interactive Python session, which keeps the prompt available.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The window uses monitor ``domain.monitor`` (one-based), or the last monitor when fewer
        exist. An event loop that already runs, for example in a host application, already
        serves this window, so the method does not start another. Qt's ``offscreen`` platform
        has no user who could close the window, so the method never blocks there.
        """
        window = self.window
        screens = QGuiApplication.screens()
        if screens:
            target = screens[min(self.domain.monitor - 1, len(screens) - 1)]
            window.setGeometry(target.availableGeometry())
        window.showMaximized()
        window.raise_()
        _SHOWN_CONTROLLERS.add(self)
        if block is None:
            block = not (hasattr(sys, "ps1") or sys.flags.interactive or "IPython" in sys.modules)
        if (
            block
            and QThread.currentThread().loopLevel() == 0
            and QGuiApplication.platformName() != "offscreen"
        ):
            qt_application().exec()

    def close(self, *, wait: bool | None = None) -> None:
        """Request cancellation and close the controller's window.

        By default, the method waits for the worker until it returns or the job deadline passes. A
        model function that runs past the deadline can continue, but its isolated result is
        discarded. A save job has no deadline and ignores cancellation, so by default the method
        waits until its files are written and its folder is published. The ``wait`` argument
        overrides the waiting rule.

        Parameters
        ----------
        wait : bool | None, default=None
            True waits until the worker returns, False does not wait, and None waits at most
            until the job deadline.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Clear owned window references and unregister this session owner. Repeated closure returns
        immediately. A worker uses isolated evidence, so a late return cannot commit into the
        closed controller or its replacement.
        """
        if self._closed:
            return
        self._closed = True
        if _SESSION_CONTROLLERS.get(id(self.runtime)) is self:
            del _SESSION_CONTROLLERS[id(self.runtime)]
        _SHOWN_CONTROLLERS.discard(self)
        if hasattr(self, "_job_timer"):
            self._job_timer.stop()
        self.job_service.shutdown(wait=wait)
        self._active_job = None
        window, self._window = self._window, None
        self._figure = None
        self.axes.clear()
        self._axes_pool.clear()
        self._diagonal_axes.clear()
        self._view_results.clear()
        self._requested_view = None
        self.legend_axes = None
        self._boundary_lines.clear()
        self._boundary_patches.clear()
        self._box_outlines.clear()
        self._selection_markers.clear()
        self._overlays.clear()
        self._applied_marker_scale.clear()
        self._legend_entries = ([], [])
        self._background = None
        self._active_drag = None
        self._drag_axes = None
        if window is not None:
            window.retire()

    def _on_window_closing(self) -> None:
        """Release an already-closing window without waiting on user functions.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self.close(wait=False)

    def cancel_background_job(self) -> bool:
        """Request cancellation of the active projection or optimization job.

        No explicit inputs.

        Returns
        -------
        bool
            True when an unfinished controller job received the request.

        Notes
        -----
        Cancellation is cooperative: projection work checks the request between evaluation
        batches and between variable pairs. Optimization checks it before each evaluator
        batch and after the optimizer returns; the job then ends without a proposal. A save
        job cannot be cancelled, because it publishes its folder in its last step. The method
        then returns False and states this in the status as a warning.
        """
        if self._active_job is None:
            return False
        cancelled = self.job_service.cancel(self._active_job)
        if cancelled:
            self._set_status("Cancelling…")
        elif self._active_job.kind is XRayJobKind.EXPORT:
            self._set_status(
                "A save cannot be cancelled; the controls unlock when its files are written",
                warning=True,
            )
        return cancelled

    def _child_rng(self) -> np.random.Generator:
        """Create the random generator of one model computation from a child seed.

        No explicit inputs.

        A seed is an integer that fixes the start state of a random generator, so the same
        seed gives the same random draws.

        Returns
        -------
        numpy.random.Generator
            New generator seeded with one integer in ``[0, 2**63 - 1)`` drawn from the
            controller generator, which construction converted from ``rng``.

        Notes
        -----
        Synchronous calls and background jobs both use this derivation, so the same
        controller seed gives the same samples on both paths. The computation advances only
        its own generator; a worker thread therefore never shares a generator with the
        controller thread.
        """
        seed = int(self._generator.integers(0, np.iinfo(np.int64).max))
        return np.random.default_rng(seed)

    def _require_no_active_job(self) -> None:
        """Raise RuntimeError while a background job evaluates the model.

        No explicit inputs.

        The worker evaluates a copy of the inputs with the same model object. A synchronous
        evaluation at the same time would call that model from two threads, and an input
        edit would make the running job obsolete. Widgets are disabled during a job for the
        same reason.

        Returns
        -------
        None
            No return value.
        """
        self._require_source_mode()
        if self._active_job is not None:
            raise RuntimeError(
                "an X-Ray background job is running; wait for it or cancel it before model work"
            )

    def _require_source_mode(self) -> None:
        """Reject a source-mode change before the window edits or redraws its inputs.

        The method has no inputs and returns None. A model window and a stored-data window
        have different controls. A replacement mode therefore needs a new controller.
        """
        if (self.domain.sample_data is not None) != self._stored_source:
            raise ValueError("an X-Ray window keeps its source mode; create a new controller")

    def _start_job(self, kind: XRayJobKind) -> None:
        """Submit projection evaluation or optimization to the background worker.

        Update, Optimize, shortcuts, a committed optimization, and a view change without
        retained samples request computation through this method. A projection job evaluates
        the pairs of the requested view, or else of the shown view. Ignore the request while a
        job runs or after closure.
        Reserve a worker generator, disable the controls that change model inputs, and report
        submission errors in the status. All Matplotlib updates stay on the controller thread.

        Parameters
        ----------
        kind : XRayJobKind
            ``PROJECTION_EVALUATION`` or ``OPTIMIZATION``.

        Returns
        -------
        None
            No return value.
        """
        if self._active_job is not None or self._closed:
            return
        self.last_error = None
        try:
            self._require_source_mode()
            if kind is XRayJobKind.OPTIMIZATION:
                handle = self.job_service.submit_optimization(self.runtime, rng=self._child_rng())
            else:
                handle = self.job_service.submit_projection_evaluation(
                    self.runtime,
                    rng=self._child_rng(),
                    pairs=self._view_pairs(self._requested_view),
                )
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)
            return
        self._active_job = handle
        self._job_started = time.perf_counter()
        self.window.mark_invalid(None)
        self._rejected_note = ""
        self._set_background_controls(False)
        self.window.show_progress(0, 0)
        self._update_freshness_notice()
        self._set_status(
            "Optimizing…" if kind is XRayJobKind.OPTIMIZATION else "Updating projections…"
        )

    def poll_jobs(self) -> None:
        """Read worker events and apply them on the controller thread.

        No explicit inputs.

        The method ignores events for other jobs and shows progress events in the status area.
        After a final event, it restores the controls and applies the outcome. A cancellation
        shows a status. A timeout or a failure is stored in :attr:`last_error`. A completed
        result is committed. A completed export records its parent folder as the save
        directory and reports ``Saved to ...``, as :meth:`save` does. An interactive canvas
        calls this method on a timer.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        RuntimeError
            If called from a thread other than the one that created the controller.

        Notes
        -----
        A revision counts changes to model inputs. The method discards a completed result, with
        a status message, when the domain identity or revision differs from the result's
        producing domain. A direct domain edit during the job causes this difference.
        Comparing revisions prevents the controller from accepting outdated results.
        """
        if get_ident() != self._ui_thread_identifier:
            raise RuntimeError("X-Ray job events must be applied on the controller thread")
        for event in self.job_service.poll_events():
            if self._active_job is None or event.handle != self._active_job:
                continue
            if isinstance(event, XRayJobProgress):
                elapsed = time.perf_counter() - self._job_started
                if event.handle.kind is XRayJobKind.OPTIMIZATION:
                    self._set_status("Optimizing…")
                    self.window.show_progress(0, 0, elapsed)
                else:
                    self.window.show_progress(event.completed, event.total, elapsed)
                continue
            self._active_job = None
            seconds = time.perf_counter() - self._job_started
            self._set_background_controls(True)
            self.window.show_progress(None, None)
            if not isinstance(event, XRayJobCompleted):
                self._pending_optimization_outcome = None
            if isinstance(event, XRayJobCancelled):
                self._set_status("Background job cancelled", warning=True)
            elif isinstance(event, XRayJobTimedOut):
                self.last_error = TimeoutError(
                    f"Background job exceeded {event.timeout_seconds:g} seconds; "
                    "its result was discarded"
                )
                self._set_status(str(self.last_error), error=True)
            elif isinstance(event, XRayJobFailed):
                self.last_error = event.error
                self._set_status(str(event.error), error=True)
            elif isinstance(event, XRayJobCompleted):
                result = event.result
                if isinstance(result, Path):
                    # An export job published this folder; see _start_save.
                    self.runtime.save_directory = result.parent
                    self._set_status(f"Saved to {result}")
                elif (result.domain_identity, result.domain_revision) != (
                    self.domain.identity,
                    self.domain.revision,
                ):
                    self._pending_optimization_outcome = None
                    self._set_status("Discarded stale background result", warning=True)
                else:
                    try:
                        self._apply_background_result(result, seconds)
                    except Exception as error:
                        self.last_error = error
                        self._set_status(str(error), error=True)
            self._end_view_request()
            self._update_freshness_notice()

    def _apply_background_result(
        self,
        result: XRayProjectionResult | XRayOptimizationResult,
        seconds: float,
    ) -> None:
        """Commit a worker result into the session and redraw on the controller thread.

        Projection results redraw cached samples. Optimization results update sliders, then
        queue fresh projection evaluation.

        Parameters
        ----------
        result : XRayProjectionResult | XRayOptimizationResult
            Completed worker result whose producing domain matches the current domain.
        seconds : float
            Duration of the job in seconds. The status reports it.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the session rejects the result or the canvas size is not a positive finite
            number.

        Notes
        -----
        The outcome of a model optimization waits until the plot update that follows it
        completes. The status then reports both, so the redraw does not hide the termination
        reason of the optimization.

        An optimization changes only the solution box, and the projection job that follows it
        redraws the figure with new samples. The method therefore moves the box overlays of the
        shown samples and does not rebuild the figure in between.
        """
        before = self._box_coverage()
        shown = self.runtime.projection_result
        self.runtime.commit_result(result)
        requested = self._requested_view
        if isinstance(result, XRayProjectionResult) and requested is not None:
            # The job evaluated the pairs of a requested view change: the earlier result stays
            # available for a change back.
            if shown is not None:
                self._view_results[self._matrix_view] = shown
            self._set_view(requested)
            self._requested_view = None
        if isinstance(result, XRayProjectionResult):
            self._job_seconds = seconds
            try:
                self.refresh(evaluate=False)
            finally:
                self._job_seconds = None
            self._show_stored_optimization_outcome()
            return
        self._pending_optimization_outcome = self._optimization_outcome(seconds, before)
        self.last_error = None
        self.window.show_domain(self.domain)
        self._update_optimization_state()
        self._move_boundaries()
        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _show_stored_optimization_outcome(self) -> None:
        """Show stored-row trimming counts and the limits of that evidence.

        The method has no inputs and returns None. A stored-data optimization evaluates no new
        design. Remaining nonvalid rows or an incomplete search produce a warning.
        """
        result = self.runtime.optimization
        if (
            self.last_error is not None
            or not isinstance(result, XRayStoredBoxResult)
            or not self.runtime.is_current("optimization")
        ):
            return
        message = (
            f"The box holds {result.number_valid_rows} of {result.total_valid_rows} valid stored "
            f"rows and {result.number_other_rows} other rows. No new design was evaluated, "
            "so a region without rows is untested."
        )
        if result.trimming_complete is None:
            message += " The custom trimmer did not report whether its pass search completed."
        elif not result.trimming_complete:
            message += " The trimming pass limit was reached."
        self._set_status(
            message,
            warning=result.number_other_rows > 0 or not result.trimming_complete,
        )

    def _set_background_controls(self, active: bool) -> None:
        """Enable or disable model-affecting widgets during isolated work.

        Parameters
        ----------
        active : bool
            True enables model-edit controls and disables Cancel. False applies the opposite
            state, so Cancel works only while a job runs.

        Returns
        -------
        None
            No return value.
        """
        self.window.set_controls_enabled(active)

    def _build_window(self) -> None:
        """Create the projection figure, its canvas, the window, and the event connections.

        No explicit inputs.

        The method sizes the grid from the pairs of the first view: ``domain.desired_pairs`` and
        the maximum plots per row, or every ordered pair on a square grid of one row and one
        column per variable for the matrix view, with one hidden name tile per variable on its
        diagonal. The window shows the legend in a strip above the grid, so it stays visible
        while the grid scrolls. A shown window later chooses its own column count for the panel
        size; see ``_on_grid_changed``. The method validates the render plan before it creates the
        figure. The figure is not registered with ``matplotlib.pyplot``, so no global plotting
        state changes. A callback is a function that Matplotlib or Qt calls when an input event
        occurs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the planned canvas size or resolution is not a positive finite number.
        """
        pairs = self._view_pairs()
        rows, columns = self._default_grid(max(len(pairs), 1))
        self._grid_shape = (rows, columns)
        size = self.render_policy.panel_inches
        self.last_render_plan = self.render_policy.plan(
            len(pairs), size * columns, size * rows, dpi=self.render_policy.render_dpi
        )
        qt_application()
        figure = Figure(figsize=(size * columns, size * rows), dpi=self.render_policy.render_dpi)
        canvas: Any = cast(Any, FigureCanvasQTAgg)(figure)
        self._figure = figure
        with _plot_style():
            self.axes = {pair: self._pooled_axes(pair) for pair in pairs}
            if pairs:
                self.legend_axes = figure.add_axes((0.1, 0.1, 0.8, 0.8))
                # Only an export shows these axes; the window shows the legend strip.
                self.legend_axes.set_visible(False)
                self._diagonal_axes = [
                    figure.add_axes((0.1, 0.1, 0.8, 0.8), visible=False)
                    for _ in self.domain.variables
                ]
            else:
                figure.text(
                    0.5, 0.5, "At least two variables are needed for projections", ha="center"
                )
        self._place_axes()
        save_root = self.runtime.save_directory or Path.cwd() / "RESULTS" / "XRay"
        tiles = max(len(self.domain.desired_pairs), 1)
        window = XRayWindow(self.domain, canvas, tiles, str(save_root))
        self._window = window
        if self._matrix_view:
            window.show_view(True, pairs)
        window.grid_changed.connect(self._on_grid_changed)
        window.matrix_view_requested.connect(self._on_matrix_view_requested)
        self._job_timer = QTimer(window)
        self._job_timer.setInterval(50)
        self._job_timer.timeout.connect(self.poll_jobs)
        self._job_timer.start()
        window.box_bound_edited.connect(self._on_box_bound_edited)
        window.space_bound_edited.connect(self._on_space_bound_edited)
        window.box_interval_edited.connect(self._on_box_interval_edited)
        window.parameter_edited.connect(self._on_parameter_edited)
        window.limit_edited.connect(self._on_limit_edited)
        window.active_toggled.connect(self._on_active_toggled)
        window.color_edited.connect(self._on_color_edited)
        window.samples_edited.connect(self._on_samples_edited)
        window.update_option_toggled.connect(self._on_update_option_toggled)
        window.save_path_edited.connect(self._on_save_path_edited)
        window.closing.connect(self._on_window_closing)
        window.buttons["update"].clicked.connect(self._on_update)
        if "relabel" in window.buttons:
            window.buttons["relabel"].clicked.connect(self._on_relabel)
        window.buttons["optimize"].clicked.connect(self._on_optimize)
        window.buttons["cancel"].clicked.connect(self._on_cancel)
        window.buttons["save"].clicked.connect(self._on_save)
        window.buttons["discard_optimization"].clicked.connect(self._on_discard)
        window.marker_scale_changed.connect(self._on_marker_scale_changed)
        window.share_view_changed.connect(self._on_share_view_changed)
        window.revert_requested.connect(self._on_revert_box)
        window.bound_revert_requested.connect(self._on_bound_revert)
        window.row_revert_requested.connect(self._on_row_revert)
        window.set_notice_texts([text for text, _ in self._notice_messages().values()])
        window.clear_selection_requested.connect(self._on_clear_selection)
        window.selection_step_requested.connect(self._on_selection_step)
        window.connect_shortcuts(
            {
                "U": self._on_update,
                "O": self._on_optimize,
                "S": self._on_save,
                "Esc": self._on_cancel,
                "Ctrl+Left": partial(self._on_selection_step, -1, 0),
                "Ctrl+Right": partial(self._on_selection_step, 1, 0),
                "Ctrl+Down": partial(self._on_selection_step, 0, -1),
                "Ctrl+Up": partial(self._on_selection_step, 0, 1),
            }
        )
        canvas.mpl_connect("draw_event", self._on_draw)
        canvas.mpl_connect("resize_event", self._on_canvas_resized)
        canvas.mpl_connect("button_press_event", self._on_mouse_press)
        canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        canvas.mpl_connect("button_release_event", self._on_mouse_release)

    def _view_pairs(self, matrix: bool | None = None) -> tuple[tuple[int, int], ...]:
        """Return the pairs of the normal or the matrix view, in grid order.

        Parameters
        ----------
        matrix : bool or None, default=None
            True for the matrix view, False for the normal view, and None for the shown view.

        Returns
        -------
        tuple of tuple[int, int]
            ``domain.desired_pairs`` for the normal view. For the matrix view, every ordered
            pair ``(j, i)`` with ``j != i``, row by row: row ``i`` puts variable ``i`` on the
            vertical axis and the other variables, in order, on the horizontal axes. The grid
            places pair ``(j, i)`` in row ``i`` and column ``j``, so every projection of a
            column shares its horizontal variable; see :meth:`_tile_index`.
        """
        if not (self._matrix_view if matrix is None else matrix):
            return self.domain.desired_pairs
        count = len(self.domain.variables)
        return tuple(
            (column, row) for row in range(count) for column in range(count) if column != row
        )

    def _default_grid(self, tiles: int) -> tuple[int, int]:
        """Return the rows and the columns of the shown view before the window fits its panel.

        Parameters
        ----------
        tiles : int
            Positive number of projections of the shown view.

        Returns
        -------
        tuple[int, int]
            Rows and columns: the configured maximum per row, at most ``tiles``, or one row
            and one column per design variable in the matrix view.
        """
        if self._matrix_view:
            count = max(len(self.domain.variables), 1)
            return count, count
        columns = min(self.domain.maximum_number_of_plots_per_row, tiles)
        return ceil(tiles / columns), columns

    def _tile_index(self, position: int) -> int:
        """Return the grid tile of the projection at a position of :attr:`axes`.

        Parameters
        ----------
        position : int
            Zero-based position of the projection in :attr:`axes`.

        Returns
        -------
        int
            Zero-based tile, row by row. In the normal view, the tile is the position. In the
            matrix view, pair ``(j, i)`` takes tile ``i * n + j`` of the ``n`` by ``n`` grid,
            so the projections skip the diagonal tiles, which name the variables.
        """
        if not self._matrix_view:
            return position
        column, row = list(self.axes)[position]
        return row * len(self.domain.variables) + column

    def _plot_profile(self, axes: Axes, variable: int) -> None:
        """Draw the class shares along one design variable on its diagonal tile of the matrix.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Diagonal axes of the variable. The method clears them.
        variable : int
            Zero-based design-variable index.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The tile shows, for each interval (bin) of the variable over its design space, the
        share of each sample class among the samples in that bin, as stacked areas from 0 to
        100 %: valid (or good) at the bottom, then each violated requirement, then physically
        infeasible, then model rejected. The fills take the colors of the drawn markers and
        the hatch of the class (see :meth:`_share_styles`), so the classes stay apart without
        color. This view is a one-variable profile: it shows directly where along the variable
        each requirement starts to fail, and so which bound of the box it limits.

        The samples come from the projections of the column of the variable, pairs
        ``(variable, j)``: there the variable varies over its design space and every other
        variable but ``j`` lies inside the box. Only samples with variable ``j`` inside the box
        count, so every counted sample has all other variables inside the box. The column holds
        each other variable once, so no sample counts twice. A bin with fewer than
        ``_PROFILE_MINIMUM`` samples has no area, so a share from very few samples is not
        drawn. The solid black lines mark the box of the shown samples, and the gray bands
        lie outside the design space, as in the projections.
        """
        record = self.domain.variables[variable]
        lower, upper = record.lower, record.upper
        values: list[np.ndarray] = []
        classes: list[np.ndarray] = []
        box_bounds: tuple[float, float] | None = None
        for panel in self.runtime.projections:
            if panel.dimensions[0] != variable:
                continue
            projection = (
                panel.as_projection_evaluation()
                if isinstance(panel, StoredProjectionEvaluation)
                else panel
            )
            x, y = projection.dimensions
            sample_x, sample_y = (0, 1) if projection.samples_are_projected else (x, y)
            box = projection.solution_box
            box_bounds = (float(box.lower[x]), float(box.upper[x]))
            points = projection.samples
            inside = (points[:, sample_y] >= box.lower[y]) & (points[:, sample_y] <= box.upper[y])
            values.append(points[inside, sample_x])
            classes.append(self._sample_classes(projection)[inside])
            if self._stored_source:
                # Every stored projection of the column holds the same rows inside the box, so
                # one projection counts each row once.
                break
        axes.clear()
        axes.set_visible(self._matrix_view)
        pad = _AXIS_PADDING * (upper - lower)
        axes.set_xlim(lower - pad, upper + pad)
        axes.set_ylim(0.0, 1.0)
        axes.set_facecolor(_OUTSIDE_COLOR)
        axes.add_patch(
            Rectangle(
                (lower, 0.0), upper - lower, 1.0, facecolor="white", edgecolor="none", zorder=0
            )
        )
        for spine in axes.spines.values():
            spine.set_visible(False)
        axes.tick_params(direction="out", length=3, labelsize=9.5, pad=3, color="0.5")
        name = _axis_label(record.display_name, record.unit)
        axes.set_title(f"Class share along {name}", fontsize=_TITLE_SIZE, pad=4)
        self._full_titles[axes] = f"Class share along {name}"
        self._short_titles[axes] = "Class shares"
        label_options = dict(self.domain.axis_labels_options)
        if "size" not in label_options:
            label_options.setdefault("fontsize", 12)
        axes.set_xlabel(name, **cast(dict[str, Any], label_options))
        self._set_profile_ticks(axes, variable)
        if tick_formatter(lower, upper) is not None:
            axes.xaxis.set_major_formatter(EngFormatter(sep="", useMathText=True))
        if not values:
            return
        position = np.concatenate(values)
        code = np.concatenate(classes)
        bins = int(min(max(len(position) // 60, 8), 30))
        edges = np.linspace(lower, upper, bins + 1)
        place = np.clip(np.searchsorted(edges, position, side="right") - 1, 0, bins - 1)
        counts = np.bincount(place, minlength=bins).astype(float)
        shown = counts >= _PROFILE_MINIMUM
        denominator = np.where(shown, counts, 1.0)
        base = np.zeros(bins)
        for number, style, _ in self._share_styles([*self.axes.values()]):
            rows = code == number
            if not np.any(rows):
                continue
            top = base + np.bincount(place[rows], minlength=bins) / denominator
            axes.stairs(
                np.where(shown, top, np.nan),
                edges,
                baseline=np.where(shown, base, np.nan),
                fill=True,
                zorder=1,
                **style,
            )
            base = top
        if box_bounds is not None:
            for bound in box_bounds:
                axes.axvline(bound, color="black", linewidth=_SAMPLE_BOX_WIDTH * 0.7, zorder=2)

    def _plot_shares(self, axes: Axes, projection: ProjectionPanel) -> None:
        """Shade the cells of one projection by their share of good samples, in place of markers.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that already hold the styled class collections of the projection.
        projection : ProjectionEvaluation
            Projection whose samples the cells count.

        Returns
        -------
        None
            No return value. The class collections stay in the axes for the legend and the
            selection, but they are hidden.

        Notes
        -----
        The **Class shares** display divides the design space of the two plotted variables into
        cells, about ``k`` per axis, with ``k`` about the square root of the sample count
        divided by ``_CELL_SAMPLES`` (100), from 5 to 24, so a cell holds about 100 samples, and
        the sampling noise of a share stays below the width of a shade level. The
        bounds of the box of the shown samples are cell edges, and the box holds the finest of 6
        to 2 cells per axis for which a cell of every projection keeps about
        ``_MIN_CELL_SAMPLES`` (50) samples, one value for the whole figure (see
        :meth:`_figure_box_cells` and :func:`_cell_edges`), so every cell lies inside or outside
        the box, and the cells inside the box describe the box alone. The note of an export
        states the mean count per cell, so the reader can judge the noise of a share.

        Each cell has one of six shades of green by the share of its good (valid) samples: all
        good (the full good color), 75 to 99 %, 50 to 74 %, 25 to 49 %, under 25 %, or none
        (white). This encoding has no position inside a cell, so it cannot suggest where in the
        cell the good samples lie. In every cell that is not all good, a hatch in a darker shade
        of the color of the most frequent failure shows which class limits that region; in a
        cell where at least half are good, the same hatch has a low contrast
        (``_LIGHT_HATCH_ALPHA``), so the green shade stays the main signal. The failure is a
        violated requirement, physical infeasibility (a sample that is infeasible and also bad
        counts as infeasible), or a rejected row. A failure counts as the most frequent only when
        its count ``a`` leads the next count ``b`` by at least ``2 sqrt(a + b)``, about two
        standard deviations of the difference of two counts of a multinomial sample; otherwise
        the cell shows one small gray cross at its center (unclear: two failures nearly tied),
        so a near tie that a
        new sample could flip draws no false pattern. A cell with one failure kind shows it. A
        cell with fewer than ``_PROFILE_MINIMUM`` samples is plain gray
        instead of a shade, so a share from very few samples is not drawn, and the cell differs
        from a cell with no good sample. Thin white lines separate the cells. This view replaces
        a dense texture of markers, where markers cover one another
        and shapes cannot be read. It shows no single sample: the Samples display shows those.
        """
        x, y = projection.dimensions
        sample_x, sample_y = (0, 1) if projection.samples_are_projected else (x, y)
        points = projection.samples
        variables = self.domain.variables
        box = projection.solution_box
        count = int(min(max(round(float(np.sqrt(len(points) / _CELL_SAMPLES))), 5), 24))
        # One grid rule for every tile of the figure, so the tiles compare cell for cell; see
        # _figure_box_cells.
        box_cells = self._figure_box_cells()
        x_edges = _cell_edges(
            variables[x].lower, variables[x].upper, box.lower[x], box.upper[x], count, box_cells
        )
        y_edges = _cell_edges(
            variables[y].lower, variables[y].upper, box.lower[y], box.upper[y], count, box_cells
        )
        columns, rows = len(x_edges) - 1, len(y_edges) - 1
        column = _cell_index(x_edges, points[:, sample_x], float(box.upper[x]))
        row = _cell_index(y_edges, points[:, sample_y], float(box.upper[y]))
        cell = column * rows + row
        size = columns * rows
        totals = np.bincount(cell, minlength=size).astype(float)
        shown = totals >= _PROFILE_MINIMUM
        code = self._sample_classes(projection)
        good = np.bincount(cell[code == 0], minlength=size) / np.where(shown, totals, 1.0)
        column_index, row_index = np.divmod(np.arange(size), rows)
        corners = np.stack(
            [
                np.column_stack([x_edges[column_index], y_edges[row_index]]),
                np.column_stack([x_edges[column_index + 1], y_edges[row_index]]),
                np.column_stack([x_edges[column_index + 1], y_edges[row_index + 1]]),
                np.column_stack([x_edges[column_index], y_edges[row_index + 1]]),
            ],
            axis=1,
        )

        def fill(
            selected: np.ndarray,
            facecolor: str | tuple[float, ...],
            zorder: float,
            edgecolor: str | tuple[float, ...] = "none",
            hatch: str = "",
            alpha: float = 1.0,
        ) -> None:
            """Draw the selected cells as one compound path with the given patch style.

            Parameters
            ----------
            selected : numpy.ndarray of bool
                One flag per cell.
            facecolor : str or tuple of float
                Matplotlib fill color, or ``"none"``.
            zorder : float
                Drawing order of the path.
            edgecolor : str or tuple of float, default="none"
                Color of the hatch; the path has no outline.
            hatch : str, default=""
                Matplotlib hatch, or no hatch.
            alpha : float, default=1.0
                Opacity of the path, from 0 to 1.

            Returns
            -------
            None
                No return value. A renderer fills and hatches one path in one pass, which is
                much faster than one patch per cell.
            """
            if np.any(selected):
                path = MarkerPath.make_compound_path_from_polys(corners[selected])
                axes.add_patch(
                    PathPatch(
                        path,
                        label="_share",
                        linewidth=0.0,
                        facecolor=facecolor,
                        edgecolor=edgecolor,
                        hatch=hatch or None,
                        hatch_linewidth=_HATCH_WIDTH,
                        zorder=zorder,
                        alpha=alpha,
                    )
                )

        # All good, then four bands of the good share; a cell with no good sample stays white,
        # so the design space shows through.
        levels = (
            good >= 1.0,
            (good >= 0.75) & (good < 1.0),
            (good >= 0.5) & (good < 0.75),
            (good >= 0.25) & (good < 0.5),
            (good > 0.0) & (good < 0.25),
        )
        for level, selected in enumerate((*levels, good <= 0.0)):
            if np.any(shown & selected):
                # The legend lists only the levels and the failures that a projection shows.
                self._share_drawn.add(("level", level))
            if level < len(levels):
                fill(shown & selected, facecolor=self._share_shade(level), zorder=1.5)
        # A cell with too few samples is plain gray, so it differs from a white cell with no good
        # sample and from every hatch.
        if np.any(~shown):
            self._share_drawn.add(("sparse", 0))
            fill(~shown, facecolor=_SPARSE_COLOR, zorder=1.5)
        self._cell_samples.append(float(np.mean(totals[shown])) if np.any(shown) else 0.0)
        # In every cell that is not all good, the most frequent failure gives the hatch.
        failing = shown & (good < 1.0)
        styles = self._share_styles([axes])
        numbers = [number for number, _, _ in styles if number != 0]
        if numbers and np.any(failing):
            tallies = np.stack(
                [np.bincount(cell[code == number], minlength=size) for number in numbers]
            )
            # The most frequent failure must lead the next one by more than sampling noise:
            # by at least 2 sqrt(a + b) for counts a and b. Otherwise the cell shows the neutral
            # mixed-failures hatch, so a near tie that sampling could flip draws no false pattern.
            ordered = np.sort(tallies, axis=0)
            first, second = ordered[-1], ordered[-2] if len(numbers) > 1 else np.zeros(size)
            # A single observed failure kind is the only candidate, so it is shown.
            clear = (second == 0) | ((first - second) >= 2.0 * np.sqrt(first + second))
            dominant = np.where(
                clear, np.asarray(numbers)[np.argmax(tallies, axis=0)], _MIXED_FAILURES
            )
            mixed = (
                _MIXED_FAILURES,
                {"edgecolor": _MIXED_COLOR, "hatch": _MIXED_HATCH, "alpha": _UNCLEAR_ALPHA},
                "",
            )
            for number, style, _ in (*styles, mixed):
                if number == 0:
                    continue
                # A class without a hatch, such as rejected rows, shows its fill instead.
                hatch = str(style.get("hatch", ""))
                if np.any(failing & (dominant == number)):
                    self._share_drawn.add(("failure", number))
                # Under half good: the full hatch. Half or more good: the same hatch at a low
                # contrast, so the green shade stays the main signal of a mostly good cell.
                # The unclear class is always pale: it is the least informative hatch.
                strong = float(style.get("alpha", 1.0))
                # The unclear crosses keep one opacity on every cell, so they stay visible on a
                # green cell too; the failure hatches are pale where at least half are good.
                unclear = number == _MIXED_FAILURES
                for selected, strength, pale in (
                    (good <= 0.0, strong, False),
                    ((good > 0.0) & (good < 0.5), strong, False),
                    (good >= 0.5, strong if unclear else min(strong, _LIGHT_HATCH_ALPHA), True),
                ):
                    # The legend keys the pale hatch only where cells at least half good show it.
                    # A class without a hatch (rejected rows) shows a plain fill, with no key.
                    if (
                        pale
                        and hatch
                        and not unclear
                        and np.any(failing & selected & (dominant == number))
                    ):
                        self._share_drawn.add(("light", 0))
                    chosen = failing & selected & (dominant == number)
                    if unclear:
                        # One small cross at the center of the cell: a cross over the whole
                        # cell would read as crossed out.
                        _draw_cell_crosses(axes, corners[chosen], strength)
                        continue
                    fill(
                        chosen,
                        facecolor="none" if hatch else style.get("facecolor", "none"),
                        edgecolor=style["edgecolor"],
                        hatch=hatch,
                        zorder=1.55,
                        alpha=strength,
                    )
        # Thin white lines separate the cells; many cells get thinner lines, so the lines do not
        # dominate the shades.
        separator = 0.8 if max(columns, rows) <= 12 else 0.4
        for position in x_edges[1:-1]:
            axes.axvline(position, color="white", linewidth=separator, zorder=1.6)
        for position in y_edges[1:-1]:
            axes.axhline(position, color="white", linewidth=separator, zorder=1.6)
        for collection in list(axes.collections):
            if isinstance(collection, PathCollection):
                collection.set_visible(False)

    def _figure_box_cells(self) -> int:
        """Return the number of share cells across the box, one value for the whole figure.

        No explicit inputs.

        Returns
        -------
        int
            The finest of ``_BOX_CELLS`` (6), 5, 4, 3, and 2 cells across the box for which a
            cell of every projection keeps about ``_MIN_CELL_SAMPLES`` samples, or 1 (no
            minimum) when none does.

        Notes
        -----
        A finer grid shows more spatial detail, and a coarser one gives each share more
        support. The smallest value over the projections applies to every tile, so the tiles
        of one figure compare cell for cell.
        """
        best = _BOX_CELLS
        variables = self.domain.variables
        for projection in self.runtime.projections:
            box = projection.solution_box
            fractions = [
                float(box.upper[index] - box.lower[index])
                / float(variables[index].upper - variables[index].lower)
                for index in projection.dimensions
            ]
            samples = len(projection.samples)
            cells = next(
                (
                    candidate
                    for candidate in range(best, 1, -1)
                    if samples
                    / (
                        (candidate / max(fractions[0], 1e-12))
                        * (candidate / max(fractions[1], 1e-12))
                    )
                    >= _MIN_CELL_SAMPLES
                ),
                1,
            )
            best = min(best, cells)
        return best

    def _typical_cell_samples(self) -> str:
        """Return the mean number of samples per shaded cell of the last share drawing, as text.

        No explicit inputs.

        Returns
        -------
        str
            The mean over the projections of the mean count of the cells with a share, rounded
            to whole samples with a thousands separator, such as ``104``.
        """
        counts = [count for count in self._cell_samples if count > 0]
        return f"{round(float(np.mean(counts))) if counts else 0:,}"

    def _share_shade(self, level: int) -> tuple[float, float, float]:
        """Return the fill color of one good-share level of the Class shares display.

        Parameters
        ----------
        level : int
            Index into ``_SHARE_TINTS``: 0 all good, then 75 to 99 %, 50 to 74 %, 25 to 49 %,
            and 1 to 24 % good, and 5 none good.

        Returns
        -------
        tuple of float
            Red, green, and blue in ``[0, 1]``: the good color mixed with white by
            ``_SHARE_TINTS``, so a larger share of good samples is a stronger green.
        """
        tint = _SHARE_TINTS[level]
        green = np.asarray(to_rgba(GOOD_COLOR)[:3])
        mixed = tint * green + (1.0 - tint) * np.ones(3)
        return (float(mixed[0]), float(mixed[1]), float(mixed[2]))

    def _sample_classes(self, projection: ProjectionPanel) -> np.ndarray:
        """Return one exclusive class number per sample of a projection.

        Parameters
        ----------
        projection : ProjectionEvaluation
            Projection with its sample classes.

        Returns
        -------
        numpy.ndarray of int
            0 for a valid (good) sample, ``k >= 1`` for a feasible sample whose shown violated
            requirement is ``k`` (1 for every bad sample with ``marker_colors_criterion``
            None), -1 for a physically infeasible sample, and -2 for a model-rejected row.

        Notes
        -----
        The projections draw an infeasible and bad sample as a ring around a shape. A share
        needs one class per sample, so such a sample counts as physically infeasible, the
        class that no box can repair by a performance requirement. A feasible bad sample
        without a requirement index counts with the first requirement.
        """
        rows = len(projection.samples)
        refused = (
            np.zeros(rows, dtype=bool)
            if projection.model_rejected is None
            else np.asarray(projection.model_rejected, dtype=bool)
        )
        feasible = np.asarray(projection.is_feasible, dtype=bool) & ~refused
        accepted = feasible & np.asarray(projection.is_good, dtype=bool)
        index = np.asarray(projection.requirement_violated, dtype=int)
        if self.domain.marker_colors_criterion is None:
            index = np.minimum(index, 1)
        code = np.where(feasible & ~accepted, np.maximum(index, 1), 0)
        code = np.where(~feasible & ~refused, -1, code)
        return np.where(refused, -2, code)

    def _share_styles(self, axes_list: Sequence[Axes]) -> list[tuple[int, dict[str, Any], str]]:
        """Return the class numbers, the fill styles, and the legend texts of the share views.

        Parameters
        ----------
        axes_list : Sequence[matplotlib.axes.Axes]
            Projection axes whose drawn class collections give the colors and the texts.

        Returns
        -------
        list of tuple[int, dict[str, Any], str]
            In stacking order, from the bottom: valid (class 0), each requirement (``k``),
            physically infeasible (-1), and model rejected (-2). Each entry holds the class
            number of :meth:`_sample_classes`, Matplotlib fill keywords, and the legend text.

        Notes
        -----
        A fill takes the face color of the class markers, with an opacity of 0.8 and no
        outline, so the shares stay lighter than markers. Each requirement has its own hatch in
        a darker shade of its color (``_SHARE_HATCHES``), so the classes stay apart without
        color, as the marker shapes keep them apart in the Samples display.
        Physically infeasible shares are white with a dense hatch in the ring color, the fill
        version of the open ring. Rejected rows are light gray.
        """
        collected: dict[str, tuple[Any, Any, str]] = {}
        for axes in axes_list:
            for collection in axes.collections:
                if not isinstance(collection, PathCollection):
                    continue
                label = str(collection.get_label())
                key = str(collection.get_gid() or "")
                if label in ("valid design", "good design"):
                    key = "valid"
                elif label == "physically infeasible":
                    key = "infeasible"
                elif label in ("model rejected", "rejected row"):
                    key = "rejected"
                if not key or key in collected:
                    continue
                faces = [c for c in np.atleast_2d(collection.get_facecolor()) if c[3] > 0]
                edges = [c for c in np.atleast_2d(collection.get_edgecolor()) if c[3] > 0]
                face = tuple(faces[0]) if faces else tuple(edges[0]) if edges else BAD_COLOR
                edge = tuple(edges[0]) if edges else face
                collected[key] = (face, edge, label[:1].upper() + label[1:])
        styles: list[tuple[int, dict[str, Any], str]] = []
        face, _, text = collected.get("valid", (GOOD_COLOR, GOOD_COLOR, "Good design"))
        styles.append((0, {"facecolor": face, "edgecolor": "none", "alpha": 0.8}, text))
        numbers = sorted(
            int(key[len(_REQUIREMENT_GID) :])
            for key in collected
            if key.startswith(_REQUIREMENT_GID)
        )
        # A requirement without a drawn class of its own (no quantity record, or a configured
        # label) still gets a style, so its cells never show another class.
        observed = max(
            (
                int(np.max(item.requirement_violated, initial=0))
                for item in self.runtime.projections
            ),
            default=0,
        )
        if self.domain.marker_colors_criterion is None:
            observed = min(observed, 1)
        for number in range(1, observed + 1):
            key = f"{_REQUIREMENT_GID}{number}"
            if key not in collected:
                text = (
                    "Bad design"
                    if self.domain.marker_colors_criterion is None
                    else f"Violates requirement {number}"
                )
                collected[key] = (BAD_COLOR, darker_color(BAD_COLOR), text)
                numbers.append(number)
        numbers.sort()
        for number in numbers:
            face, edge, text = collected[f"{_REQUIREMENT_GID}{number}"]
            hatch = _SHARE_HATCHES[(number - 1) % len(_SHARE_HATCHES)]
            styles.append(
                (
                    number,
                    {
                        "facecolor": face,
                        "edgecolor": darker_color(to_hex(face), 0.6),
                        "hatch": hatch,
                        "hatch_linewidth": _HATCH_WIDTH,
                        "linewidth": 0.0,
                        "alpha": 0.8,
                    },
                    text,
                )
            )
        _, ring, text = collected.get(
            "infeasible", (BAD_COLOR, darker_color(BAD_COLOR, 0.75), "Physically infeasible")
        )
        styles.append(
            (
                -1,
                {
                    "facecolor": "white",
                    "edgecolor": ring,
                    "hatch": _INFEASIBLE_HATCH,
                    "hatch_linewidth": _HATCH_WIDTH,
                    "linewidth": 0.0,
                },
                text,
            )
        )
        _, _, text = collected.get("rejected", (NEUTRAL_COLOR, NEUTRAL_COLOR, "Model rejected"))
        styles.append((-2, {"facecolor": "#bbbbbb", "edgecolor": "none", "alpha": 0.8}, text))
        return styles

    def _set_profile_ticks(self, axes: Axes, variable: int) -> None:
        """Set the ticks of a class-share profile: the column ticks and three share ticks.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Diagonal axes of the matrix view, at their current size.
        variable : int
            Zero-based design-variable index of the diagonal tile.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The horizontal ticks follow the rule of the projections for the tile size, so the
        profile and the projections of its column show the same ticks. The vertical axis is a
        share, with ticks at 0, 50, and 100 %.
        """
        self._set_ticks(axes, (variable, variable))
        axes.set_yticks([0.0, 0.5, 1.0], ["0 %", "50 %", "100 %"])

    def _pooled_axes(self, pair: tuple[int, int]) -> Axes:
        """Return the axes of a pair, and create them at the first use.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based design-variable pair.

        Returns
        -------
        matplotlib.axes.Axes
            Axes that the figure keeps for this pair, so a view change creates no axes twice.
        """
        axes = self._axes_pool.get(pair)
        if axes is None:
            axes = self.figure.add_axes((0.1, 0.1, 0.8, 0.8))
            self._axes_pool[pair] = axes
        return axes

    def _set_view(self, matrix: bool) -> None:
        """Show the axes and the grid of the normal or the matrix view.

        Parameters
        ----------
        matrix : bool
            True for the matrix view, False for the normal view.

        Returns
        -------
        None
            No return value. The caller redraws the projections.

        Notes
        -----
        The axes of the earlier view are cleared and hidden. A hidden window keeps the figure
        size of the default grid, so a save of the new view keeps the tile size; a shown window
        sizes the canvas from its panel.
        """
        self._matrix_view = matrix
        pairs = self._view_pairs()
        with _plot_style():
            for axes in self.axes.values():
                axes.clear()
                axes.set_visible(False)
            self.axes = {pair: self._pooled_axes(pair) for pair in pairs}
        for axes in self.axes.values():
            axes.set_visible(True)
        for axes in self._diagonal_axes:
            axes.set_visible(matrix)
        rows, columns = self._default_grid(max(len(pairs), 1))
        self._grid_shape = (rows, columns)
        if not cast(Any, self.figure.canvas).isVisible():
            size = self.render_policy.panel_inches
            self.figure.set_size_inches(size * columns, size * rows, forward=False)
        self.window.show_view(matrix, pairs)
        self._place_axes()

    def _is_current(self, result: XRayProjectionResult) -> bool:
        """Return whether a projection result belongs to the current inputs.

        Parameters
        ----------
        result : XRayProjectionResult
            Retained or cached projection result.

        Returns
        -------
        bool
            True when the domain identity and every declared input value match the producing
            inputs of ``result``, as :meth:`XRaySession.is_current` decides for the retained
            result.
        """
        if result.domain_identity != self.domain.identity:
            return False
        status = configuration_status(
            capture_configuration(self.domain), result.producing_configuration
        )
        return bool(status["inputs_match"])

    def _on_matrix_view_requested(self, matrix: bool) -> None:
        """Change between the normal and the matrix view, with new samples only when needed.

        Parameters
        ----------
        matrix : bool
            True requests the matrix view, False the normal view.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The class notes give the order of the candidates. A current candidate is preferred, so
        a view change never replaces current samples with outdated ones. An outdated candidate
        is still preferred to an evaluation, because an evaluation would also apply input edits
        that the user did not yet submit with Update Plot. A running job keeps its view: the
        window then selects the shown view again.
        """
        if self._closed:
            return
        if matrix == self._matrix_view or self._active_job is not None:
            self.window.show_view(self._matrix_view, tuple(self.axes))
            if self._active_job is not None:
                self._set_status("Wait until the running job ends to change the view", warning=True)
            return
        pairs = self._view_pairs(matrix)
        shown = self.runtime.projection_result
        # Candidate order: the current cached result, the current rearranged result, then the
        # first usable outdated one. The rearrangement copies the transposed pairs, so it is
        # built only when the cached result is missing, holds other pairs, or is outdated.
        cached = self._view_results.get(matrix)
        if cached is not None and cached.work_plan.pairs != pairs:
            cached = None
        chosen = cached if cached is not None and self._is_current(cached) else None
        if chosen is None:
            rearranged = None if shown is None else self.runtime.rearranged_result(shown, pairs)
            if rearranged is not None and rearranged.work_plan.pairs != pairs:
                rearranged = None
            if rearranged is not None and self._is_current(rearranged):
                chosen = rearranged
            else:
                chosen = cached if cached is not None else rearranged
        if chosen is None:
            # No retained samples hold these pairs, so a job evaluates them. The plots change
            # when the job completes; see _apply_background_result.
            self._requested_view = matrix
            self._start_job(XRayJobKind.PROJECTION_EVALUATION)
            if self._active_job is None:
                self._end_view_request()
            return
        if shown is not None:
            self._view_results[self._matrix_view] = shown
        self.runtime.restore_projection_result(chosen)
        self._set_view(matrix)
        self.refresh(evaluate=False)

    def _end_view_request(self) -> None:
        """End a view change whose job ended without a result: the window shows the shown view.

        No explicit inputs.

        Returns
        -------
        None
            No return value. Nothing changes without a pending view change.
        """
        if self._requested_view is None:
            return
        self._requested_view = None
        if self._window is not None:
            self._window.show_view(self._matrix_view, tuple(self.axes))

    def _admit_canvas(self) -> XRayRenderPlan:
        """Validate the current canvas size and resolution before drawing.

        No explicit inputs.

        The method builds a render plan from inches and dots per inch (DPI) with
        ``render_policy``. It stores the validated plan in :attr:`last_render_plan`.

        Returns
        -------
        XRayRenderPlan
            Plan of the current main-window canvas.

        Raises
        ------
        ValueError
            If the canvas size or resolution is not a positive finite number.
        """
        width, height = self.figure.get_size_inches()
        self.last_render_plan = self.render_policy.plan(
            len(self.axes),
            float(width),
            float(height),
            dpi=self.figure.dpi,
        )
        return self.last_render_plan

    def _place_axes(self, *, legend_tile: bool = False) -> None:
        """Place each projection, and optionally the legend tile, on the grid.

        Parameters
        ----------
        legend_tile : bool, default=False
            True places the legend axes in the first tile, as an export shows them. False lays out
            the projections only, as the window shows them.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Each projection is a square, so the grid compares the projections at one scale. The
        single-projection view is the exception: the canvas then holds one wide tile, and its
        one projection takes the full width of it. Every projection takes this tile, so each
        keeps the tile size for its ticks and markers, but only the chosen projection is
        visible. A draw therefore renders one projection, and a step to another projection
        changes only which axes are visible. An export shows every projection again.

        The margins have fixed physical sizes, because tick labels and axis labels keep their font
        size when the canvas changes. A proportional margin would crop the labels on a small
        canvas. An automatic layout would measure every text at each resize, which costs time.

        In an export, the legend takes the first tile. It has no tick labels, so it uses the
        whole tile, with a small inset, instead of the square plot area. The grid then has one
        more tile; see :meth:`_export_layout`. In the matrix view, the legend takes one more
        column at the right instead, as high as the whole matrix.

        The matrix view is a scatterplot matrix: pair ``(j, i)`` takes row ``i`` and column
        ``j`` (:meth:`_tile_index`), and the diagonal tiles name the variables. The diagonal
        tiles take the whole tile, as the legend does.
        """
        rows, columns = self._grid_shape
        lead = self._legend_tiles() if legend_tile else 0
        if lead:
            rows = ceil((len(self.axes) + lead) / columns)
        # The matrix export holds the legend in one more column at the right.
        side_legend = legend_tile and self._matrix_view and self.legend_axes is not None
        width, height = self.figure.get_size_inches()
        top = _MARGIN_TOP
        # An export reserves a band at the bottom for its note; see _export_layout.
        footer = self._footer_inches
        tile_width = width / (columns + int(side_legend))
        tile_height = (height - footer) / rows
        horizontal = tile_width - _MARGIN_LEFT - _MARGIN_RIGHT
        vertical = tile_height - _MARGIN_BOTTOM - top
        side = max(min(horizontal, vertical), 0.1)
        # The single-projection view shows one large projection in a wide tile, so its plot
        # takes the full tile width instead of a square. An export keeps square plots.
        focus = None if legend_tile else self._focused_tile()
        wide = focus is not None
        plot_width = max(horizontal, 0.1) if wide else side
        plot_height = max(vertical, 0.1) if wide else side
        tiles: list[Axes | None] = list(self.axes.values())
        if lead and self.legend_axes is not None:
            tiles[:0] = [self.legend_axes]
        if side_legend and self.legend_axes is not None:
            self.legend_axes.set_position(
                (
                    (columns * tile_width + _LEGEND_INSET) / width,
                    (footer + _LEGEND_INSET) / height,
                    max(tile_width - 2.0 * _LEGEND_INSET, 0.1) / width,
                    max(height - footer - top - _LEGEND_INSET, 0.1) / height,
                )
            )
        count = len(self.domain.variables)
        pairs = {id(axes): pair for pair, axes in self.axes.items()}
        for variable, cell in enumerate(self._diagonal_axes):
            cell.set_visible(self._matrix_view and not wide)
            # A saved matrix labels its columns in the bottom row only; see _show_outer_labels.
            cell.xaxis.label.set_visible(not legend_tile or variable == count - 1)
            row, column = divmod(variable * count + variable, columns)
            cell.set_position(
                (
                    (column * tile_width + _MARGIN_LEFT + (horizontal - side) / 2.0) / width,
                    (height - (row + 1) * tile_height + _MARGIN_BOTTOM + (vertical - side) / 2.0)
                    / height,
                    side / width,
                    side / height,
                )
            )
        for index, axes in enumerate(tiles):
            if axes is not None and axes is not self.legend_axes:
                axes.set_visible(focus is None or index == focus)
            tile = index if lead or wide else self._tile_index(index)
            row, column = divmod(0 if wide else tile, columns)
            if axes is None:
                continue
            if axes is self.legend_axes:
                left = column * tile_width + _LEGEND_INSET
                bottom = height - (row + 1) * tile_height + _LEGEND_INSET
                axes.set_position(
                    (
                        left / width,
                        bottom / height,
                        max(tile_width - 2.0 * _LEGEND_INSET, 0.1) / width,
                        max(tile_height - top - _LEGEND_INSET, 0.1) / height,
                    )
                )
                continue
            left = column * tile_width + _MARGIN_LEFT + (horizontal - plot_width) / 2.0
            bottom = (
                height - (row + 1) * tile_height + _MARGIN_BOTTOM + (vertical - plot_height) / 2.0
            )
            axes.set_box_aspect(None if wide else 1)
            axes.set_position(
                (left / width, bottom / height, plot_width / width, plot_height / height)
            )
            self._show_outer_labels(axes, pairs[id(axes)], wide, export=legend_tile)
        self._fit_titles()

    def _fit_titles(self) -> None:
        """Shrink the title of a narrow projection or profile so it stays inside its tile.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A title is centered on its plot. It may use the plot width and the right margin on each
        side, so it stays inside its tile and does not reach the next tile. The width of a text
        grows in proportion to its font size, so the method estimates the width of the longest
        title line from its characters (``_TITLE_CHARACTER_WIDTH`` font sizes per character) and
        reduces the size below ``_TITLE_SIZE`` when needed, down to ``_TITLE_SMALLEST``. When
        the full titles would shrink below ``_TITLE_COMPACT``, every projection title shortens
        its prefix ``Solid box:`` to ``Solid:`` first, so a four-digit count stays readable and
        the title still names the counted box. When that is still too long, as in the matrix
        window, every title takes its short form: the share alone (``Solid: 19 % good``), the
        shown-row count of stored
        rows, or ``Class shares`` on the diagonal. Every title of the figure takes the size of
        the narrowest fit, so the titles look alike. An
        estimate needs no text layout, so a resize stays fast.
        """
        width = float(self.figure.get_size_inches()[0])
        titled = [
            axes
            for axes in (*self.axes.values(), *self._diagonal_axes)
            if axes.get_visible() and axes.get_title()
        ]

        def form(axes: Axes, level: int) -> str:
            """Return the title of one axes in form 0 (full), 1 (compact), or 2 (short)."""
            full = self._full_titles.get(axes, axes.get_title())
            if level == 2:
                return self._short_titles.get(axes, _compact_title(full))
            return _compact_title(full) if level == 1 else full

        def fitting(level: int) -> float:
            """Return the largest common title size for one title form."""
            size = _TITLE_SIZE
            for axes in titled:
                room = (axes.get_position().width * width + 2.0 * _MARGIN_RIGHT) * 72.0
                longest = max(len(line) for line in form(axes, level).split("\n"))
                size = min(size, room / (_TITLE_CHARACTER_WIDTH * max(longest, 1)))
            return size

        # Narrow tiles first drop the "Solid box: " prefix, then use the short form (the share
        # alone, such as "19 % good"), before the text shrinks below _TITLE_COMPACT; the legend
        # entry names the solid box, and a wider tile shows the counts again.
        level = 0
        size = fitting(level)
        while size < _TITLE_COMPACT and level < 2:
            level += 1
            size = fitting(level)
        # One size and one form for every title of the figure, so no title looks more important.
        for axes in titled:
            if axes in self._full_titles:
                axes.set_title(form(axes, level))
            axes.title.set_fontsize(max(size, _TITLE_SMALLEST))

    def _show_outer_labels(
        self, axes: Axes, pair: tuple[int, int], wide: bool, export: bool = False
    ) -> None:
        """Show the axis labels of a projection, in the matrix view only on the outer tiles.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes.
        pair : tuple[int, int]
            Zero-based horizontal and vertical design-variable indices of the axes.
        wide : bool
            True in the single-projection view, which always shows both labels.
        export : bool, default=False
            True while a save lays out the figure, False in the window.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        In the matrix view, every tile of a row shares its vertical variable, so only the
        leftmost projection of a row shows the vertical label. A saved matrix shows the
        horizontal labels only in its bottom row, where the last diagonal tile carries the label
        of the last column. The window grid scrolls vertically, so its bottom row can lie out of
        view; every tile of the window therefore keeps its horizontal label. The tick labels
        stay on every tile, because each tile has its own bounds to read. The other views show
        both labels on every tile.
        """
        x, y = pair
        last = len(self.domain.variables) - 1
        matrix = self._matrix_view and not wide
        axes.xaxis.label.set_visible(not matrix or not export or y == last)
        axes.yaxis.label.set_visible(not matrix or x == (0 if y != 0 else 1))

    def _legend_tiles(self) -> int:
        """Return the number of export tiles before the first projection.

        No explicit inputs.

        Returns
        -------
        int
            1 for the legend tile, or 0 in the matrix view, where the legend takes a column at
            the right, so row ``i`` keeps variable ``i`` on its vertical axes.
        """
        return 0 if self._matrix_view else 1

    def _focused_tile(self) -> int | None:
        """Return the projection that the single-projection view shows, or None for the grid.

        No explicit inputs.

        Returns
        -------
        int or None
            Zero-based index into :attr:`axes` in the single-projection view of an open window,
            else None.
        """
        return None if self._window is None else self._window.focused_projection()

    def _on_grid_changed(self, rows: int, columns: int, resized: bool) -> None:
        """Place the tiles on the grid that a shown window chose for its panel size.

        Parameters
        ----------
        rows, columns : int
            Positive grid shape. The grid holds every projection, or the one tile of the
            single-projection view.
        resized : bool
            True when the visible canvas changes size right after this report. Its resize
            event then places the tiles at the new size.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A narrow panel uses fewer columns of readable tiles, and a short panel uses more columns,
        so the tiles stay as large as the panel allows. The canvas size usually changes with the
        grid, and its resize event places the tiles and redraws, so the method stores only the
        shape. For an unchanged size, or a hidden canvas, the method places the tiles and
        requests a redraw itself. One layout pass therefore runs per grid change, at the final
        size. Until that draw finishes, the render stamp stays suspended, as after any resize.

        In the single-projection view, a report with the same one-tile grid can still show
        another projection, so the method then always places the tiles. A step between two
        projections therefore costs one draw of the new projection.
        """
        if self._closed or ((rows, columns) == self._grid_shape and self._focused_tile() is None):
            return
        self._grid_shape = (rows, columns)
        if resized:
            return
        self._on_canvas_resized(None)
        cast(Any, self.figure.canvas).draw_idle()

    def _auto_marker_scale(self, axes: Axes, applied: float) -> float:
        """Return the marker-size factor that the Auto choice gives one projection.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes with its sample markers, at its current size on the canvas.
        applied : float
            Positive factor that the markers of the axes use now. Their areas divided by it
            give the normal areas.

        Returns
        -------
        float
            The marker factor from the coverage ``c``, the summed normal marker area divided by
            the plot area: ``_AUTO_COVERAGE / c`` (0.35 / c) above 0.35, at least
            ``_AUTO_SMALLEST`` (0.45), or at least the Tiny factor above
            ``_AUTO_DENSE_COVERAGE`` (2.5); the Large factor below
            ``_AUTO_SPARSE_COVERAGE`` (0.08); and else 1.0 (Normal).

        Notes
        -----
        The coverage is the sum of the normal marker areas, in square points, divided by the
        plot area in square points. Above about 0.35, the markers of random samples overlap so much
        that most shapes touch another shape. Auto then scales the marker areas down until the
        markers cover 35 % of the plot area again, so a small window tile and a large export
        tile show about the same density. The factor stays at least 0.45, where the shapes can
        still be read, unless the coverage is above 2.5, where no shape can be read anyway; then
        the smallest factor is the Tiny factor, below which a marker would shrink to a dot. Tiny
        markers, with edges thinned in proportion, show the share of each class as a fine
        texture, and the dark edges no longer dominate it. Below
        0.08, for example on the large tile of the single-projection view, normal markers look
        sparse and their shapes are hard to see, so Large markers show the shapes. The rule
        depends on the tile size and on the number of samples. Only the display changes: every
        sample stays drawn.
        """
        points = 72.0 / self.figure.dpi
        area = axes.bbox.width * axes.bbox.height * points * points
        covered = sum(
            float(np.asarray(collection.get_offsets()).shape[0])
            * float(np.mean(collection.get_sizes()))
            / applied
            for collection in axes.collections
            if isinstance(collection, PathCollection) and np.size(collection.get_sizes())
        )
        scales = cast(dict[str, float], dict(MARKER_SCALES))
        if area <= 0:
            return scales["Small"]
        if covered > _AUTO_COVERAGE * area:
            # Shapes stay readable down to _AUTO_SMALLEST; only where no shape can be read
            # anyway (coverage above _AUTO_DENSE_COVERAGE) do the markers shrink to Tiny.
            smallest = scales["Tiny"] if covered > _AUTO_DENSE_COVERAGE * area else _AUTO_SMALLEST
            return max(_AUTO_COVERAGE * area / covered, smallest)
        if covered < _AUTO_SPARSE_COVERAGE * area:
            return scales["Large"]
        return 1.0

    def _rescale_auto_markers(self) -> None:
        """Give every projection the one marker factor that Auto chooses for the figure.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Auto finds the factor of each projection from its coverage (see
        :meth:`_auto_marker_scale`) and applies the smallest of them to every projection. One
        factor per figure keeps one marker size across the projections, so a reader cannot take
        a size difference for a density difference; the densest projection decides, so no
        projection gets markers too large for its samples. The method multiplies the marker
        areas by the ratio of the new factor to the applied one, so no projection needs a new
        plot. It runs after a redraw and after a tile size change. A fixed size choice keeps its
        factor.
        """
        if self._marker_scale is not None:
            return
        applied = {
            axes: self._applied_marker_scale[axes]
            for axes in self.axes.values()
            if axes in self._applied_marker_scale
        }
        if not applied:
            return
        scale = min(self._auto_marker_scale(axes, factor) for axes, factor in applied.items())
        for axes, factor in applied.items():
            if scale == factor:
                continue
            for collection in axes.collections:
                # The few lifted failures keep their own size; see _lift_inside_box.
                if (
                    isinstance(collection, PathCollection)
                    and collection.get_zorder() != _LIFTED_ZORDER
                ):
                    _scale_markers(collection, scale / factor)
            self._applied_marker_scale[axes] = scale

    def _plot_projection(self, axes: Axes, panel: ProjectionPanel) -> None:
        """Draw one projection with the sample categories of ``plot_projection``.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Destination axes for the selected dimension pair.
        panel : ProjectionEvaluation or StoredProjectionEvaluation
            Retained projection: samples, labels, model rejections, and the one-based
            ``requirement_violated`` index of each bad row. A stored panel is read once into
            a ``ProjectionEvaluation`` of its rows for the drawing.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        :func:`designoptpy.sso.plotting.plot_projection` decides which rows are physically
        infeasible, violate a requirement, are model rejected, or are valid, so the window and
        the library plots apply one rule. The domain plot options style the categories.
        Model-rejected rows use the bad-sample options.

        The session computed ``requirement_violated`` with the domain's color criterion.
        Drawing reads these retained indices and draws no random numbers, so a redraw cannot
        recolor samples. Each requirement uses its quantity's violation color and text. With
        the criterion None, every violated row is drawn as one class in one common color.

        The solid black box shows the box of these samples, and thin gray dotted guides extend its
        bounds across the plot. They stay when the user moves a draggable line. A difference
        between the two shows that the samples do not describe the current box. The title counts
        the samples inside this box and how many of them are good (valid, with physical
        feasibility requirements); see ``_box_counts``. A stored-row title counts the shown
        rows instead: every stored projection holds the same rows inside the box, so the
        legend note and the status state that count once.

        The window changes these defaults of the library plot, and the domain plot options still
        override each of them. The colors follow :mod:`designoptpy.core.plotting.style`: green
        means good and red means bad in every DesignOptPy figure.

        - Valid samples are green filled circles with a thin edge in a darker shade of their
          fill color, so they keep their full color and stay visible among the crosses.
        - Physically infeasible samples are open rings in a darker shade of the red. The open
          shape separates them from the filled valid circles also in grayscale. A row that also
          violates a requirement shows its requirement shape inside the ring; the ring is larger
          than the shapes, so a small gap separates the two.
        - Each violated requirement has its own filled marker shape as well as its own color, so
          a reader who cannot separate the colors can still separate the classes; see
          ``requirement_marker``. A darker edge of the fill color outlines each shape. A
          configured line-shaped marker, such as ``x``, is slightly thicker instead. The quantity
          records set the colors. A missing color, and the one common bad class, use red.
        - Model-rejected samples are dark gray open squares. Such a row has no model result, so
          it is neither good nor bad.
        - The guides are thin gray dotted lines behind the samples, so the two box outlines
          stand out.

        The classes have about the same marker area, so no class looks more frequent only
        because its marker is larger. The valid samples lie lowest, and the bad classes lie on
        top of them, so a region that holds bad designs never looks good. Among the requirement
        classes, the most frequent one lies lowest, so a rare class stays visible. A dense class
        is drawn in up to 16 interleaved layers, so in a crowded region each class shows about in
        proportion to its sample count; see ``_interleave_layers``. When a box holds only a few
        samples that are not good (at most ``_RARE_FAILURES``, or ``_RARE_SHARE`` of its
        samples), those samples lie above every layer, so the title count of a nearly clean box
        can be checked by eye; see ``_lift_inside_box``. Many such samples stay interleaved,
        because lifting them would hide the good samples inside the box and draw a false edge
        at the box outline. The marker size choice of
        the window then scales every marker area and every edge width.
        """

        projection = (
            panel.as_projection_evaluation()
            if isinstance(panel, StoredProjectionEvaluation)
            else panel
        )
        quantities = self.domain.quantities_of_interest
        colors: tuple[object, ...] = tuple(item.violation_color for item in quantities)
        labels = tuple(
            wrap_text_to_limit(item.violation_text, _LEGEND_CHARACTERS) for item in quantities
        )
        if self.domain.marker_colors_criterion is None:
            # One common color: merge every violated requirement into class 1.
            projection = replace(
                projection,
                requirement_violated=np.minimum(projection.requirement_violated, 1),
            )
            colors, labels = (BAD_COLOR,), ("Bad design",)
        artists = plot_projection(
            axes,
            projection,
            requirement_colors=colors or (BAD_COLOR,),
            requirement_labels=labels,
            rejected_color=NEUTRAL_COLOR,
            plot_intervals=True,
            plot_solution_box=False,
            valid_options=_class_style(_VALID_STYLE, self.domain.plot_options_valid),
            bad_options=self.domain.plot_options_bad,
            infeasible_options=_class_style(
                _INFEASIBLE_STYLE, self.domain.plot_options_physically_infeasible
            ),
            interval_options={
                "color": NEUTRAL_COLOR,
                "alpha": 0.7,
                "linewidth": 0.8,
                "linestyle": (0, (1, 2)),
                "zorder": 0.5,
                **dict(self.domain.plot_options_intervals),
            },
            fix_navigation=False,
        )
        # plot_projection returns the classes in a fixed order: physically infeasible, one per
        # requirement, model rejected (only with a rejected row), and valid. A configured label
        # can rename a class, so the positions identify the classes.
        infeasible_artist, valid_artist = artists[0], artists[-1]
        rejected_rows = projection.model_rejected
        rejected_artist = (
            artists[-2]
            if rejected_rows is not None and bool(np.any(rejected_rows)) and len(artists) > 2
            else None
        )
        if not _EDGE_COLOR_KEYS & set(self.domain.plot_options_valid):
            faces = np.atleast_2d(valid_artist.get_facecolor())
            # Unfilled valid markers have no face color to shade, so they keep their edge.
            if faces.size:
                shade = (*(np.asarray(faces[0][:3]) * _VALID_EDGE_SHADE), 1.0)
                valid_artist.set_edgecolor([shade])
        configured = set(self.domain.plot_options_bad)
        # The collections after the physically infeasible one hold the requirement classes, in
        # requirement order: one per requirement up to the largest violated index of this
        # projection. The position, not the label, identifies a class, because a configured
        # label renames every requirement class.
        requirement_count = int(np.max(projection.requirement_violated, initial=0))
        requirement_artists: list[PathCollection] = []
        for index, artist in enumerate(artists[1 : 1 + requirement_count]):
            # Violation texts need not be unique, so the selection finds a class by this id.
            artist.set_gid(f"{_REQUIREMENT_GID}{index + 1}")
            if index >= len(labels):
                # A requirement without a quantity record keeps the library mark.
                continue
            requirement_artists.append(artist)
            # A configured marker keeps its own value, which can be a number or a path.
            code: Any = (
                self.domain.plot_options_bad["marker"]
                if "marker" in configured
                else requirement_marker(index, self.domain)
            )
            if "marker" not in configured:
                marker = MarkerStyle(code)
                artist.set_paths([marker.get_path().transformed(marker.get_transform())])
            if "s" not in configured:
                artist.set_sizes([_SHAPE_AREAS.get(str(code), _REQUIREMENT_AREA)])
            if MarkerStyle(code).is_filled() and not configured & _FACE_COLOR_KEYS:
                # The window fills each requirement shape with the requirement color, whatever
                # mark the library plot gives the class (it draws some classes as open shapes).
                palette = colors or (BAD_COLOR,)
                artist.set_facecolor([to_rgba(cast(Any, palette[min(index, len(palette) - 1)]))])
            shown = [color for color in np.atleast_2d(artist.get_facecolor()) if color[3] > 0]
            if MarkerStyle(code).is_filled() and shown:
                # A filled shape keeps its outline at a small size, where the strokes of a
                # cross would merge into a dot. A darker edge separates touching shapes.
                if not configured & (_EDGE_COLOR_KEYS | {"color"}):
                    artist.set_edgecolor([darker_color(to_hex(shown[0]), _VALID_EDGE_SHADE)])
                if not configured & _LINE_WIDTH_KEYS:
                    artist.set_linewidth(_FILLED_EDGE_WIDTH)
            elif not configured & _LINE_WIDTH_KEYS:
                artist.set_linewidth(_REQUIREMENT_LINE_WIDTH)
        # The most frequent requirement class lies lowest, so a rare class stays visible on top
        # of a frequent one. The legend keeps the requirement order. A configured drawing order
        # (zorder) replaces this order.
        if "zorder" not in configured:
            counts = [len(np.asarray(artist.get_offsets())) for artist in requirement_artists]
            ranking = sorted(range(len(counts)), key=lambda position: -counts[position])
            for rank, position in enumerate(ranking):
                requirement_artists[position].set_zorder(_REQUIREMENT_ZORDER + 0.01 * rank)
        if "zorder" not in self.domain.plot_options_valid:
            valid_artist.set_zorder(_VALID_ZORDER)
        if rejected_artist is not None:
            artist = rejected_artist
            if "zorder" not in configured:
                artist.set_zorder(_REJECTED_ZORDER)
            # An open dark gray square: the row has no model result, so it has no class color.
            # Each configured property replaces its default alone.
            if "marker" not in configured:
                marker = MarkerStyle(_REJECTED_MARKER)
                artist.set_paths([marker.get_path().transformed(marker.get_transform())])
                if not configured & _FACE_COLOR_KEYS:
                    artist.set_facecolor("none")
            if not configured & (_FACE_COLOR_KEYS | _EDGE_COLOR_KEYS):
                artist.set_edgecolor(NEUTRAL_COLOR)
            if not configured & _LINE_WIDTH_KEYS:
                artist.set_linewidth(1.0)
            if "s" not in configured:
                artist.set_sizes([_REQUIREMENT_AREA])
        scale = self._marker_scale
        if scale is None:
            scale = self._auto_marker_scale(axes, 1.0)
        self._applied_marker_scale[axes] = scale
        if scale != 1.0:
            for artist in artists:
                _scale_markers(artist, scale)
        rows = sum(len(np.asarray(artist.get_offsets())) for artist in artists)
        layers = max(min(_DRAW_LAYERS, rows // _LAYER_SAMPLES), 1)
        x, y = projection.dimensions
        box = projection.solution_box
        inside, accepted, _ = _box_counts(projection)
        # Only a few failures inside the box are lifted above the good samples. Lifting many
        # would hide the good samples inside the box and draw a false edge at the box outline.
        rare_failures = 0 < inside - accepted <= max(_RARE_FAILURES, _RARE_SHARE * inside)
        # The Class shares display, and the upper triangle of the matrix view, draw cells in
        # place of the markers; see _plot_shares. The upper triangle would otherwise repeat the
        # lower one with the axes swapped.
        shares = self._share_view or (self._matrix_view and x > y)
        self._lifted_failures |= rare_failures and not shares
        if shares:
            self._plot_shares(axes, projection)
        for artist in [] if shares else artists:
            if artist is valid_artist:
                options = self.domain.plot_options_valid
            elif artist is infeasible_artist:
                options = self.domain.plot_options_physically_infeasible
            else:
                options = self.domain.plot_options_bad
            if "zorder" not in options:
                if artist is not valid_artist and rare_failures:
                    # In a nearly clean box, a bad, infeasible, or rejected sample inside the box
                    # lies above every good one, so the title count can be checked by eye.
                    _lift_inside_box(
                        axes,
                        artist,
                        (float(box.lower[x]), float(box.upper[x])),
                        (float(box.lower[y]), float(box.upper[y])),
                        scale,
                    )
                _interleave_layers(axes, artist, layers)
        cast(Any, axes).plot(
            [box.lower[x], box.upper[x], box.upper[x], box.lower[x], box.lower[x]],
            [box.lower[y], box.lower[y], box.upper[y], box.upper[y], box.lower[y]],
            **{
                "color": "black",
                "linewidth": _SAMPLE_BOX_WIDTH,
                **dict(self.domain.plot_options_box),
            },
        )
        inside, accepted, physical = _box_counts(projection)
        noun = "point" if self._stored_source else "sample"
        title = (
            f"Solid box: {accepted:,} of {inside:,} {'valid' if physical else 'good'}"
            f" ({_share_text(accepted, inside)})"
            if inside
            else f"Solid box: no {noun}"
        )
        if self.domain.sample_data is not None:
            # Every stored projection holds the same rows inside the box, so the box count is
            # stated once, in the legend note and the status, and the title counts the rows.
            count = projection.samples.shape[0]
            total = self.domain.sample_data.number_rows
            title = f"{count:,} of {total:,} {'point' if total == 1 else 'points'} shown"
            for collection in axes.collections:
                if collection.get_label() == "model rejected":
                    collection.set_label("rejected row")
        axes.set_title(title, fontsize=_TITLE_SIZE, linespacing=1.25, pad=4)
        self._full_titles[axes] = title
        self._short_titles[axes] = (
            f"Solid: {_share_text(accepted, inside)} {'valid' if physical else 'good'}"
            if inside and self.domain.sample_data is None
            else title.split(" of ")[0] + " shown"
            if self.domain.sample_data is not None
            else f"no {noun}"
        )

    def _draw_legend(self) -> None:
        """Draw one legend with the first drawn entry of each sample class, in the strip.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A projection can lack a class that another projection shows, so the legend collects the
        classes over all projections. A class without any sample has no legend entry. The order is
        the valid class, then the other classes in drawing order, then the combined mark of an
        infeasible and bad sample (see :meth:`_compound_entry`), then the two box outlines, the
        selection ring, and the gray band. The solid black line is the solution box of the shown
        samples (points, for stored rows): the box at the last plot update. The window and an
        export use this one name. The dashed line is the current solution
        box. Both entries are needed, because the two boxes separate after an edit, and the reader
        must know which one the samples describe. The texts name what a mark means, not what a
        click does, because a click on a projection has another meaning on each tab.

        The window shows the legend in a strip above the projections, with as many columns as fit
        the strip. Its icons come from the drawn artists, so they show the plotted shapes and
        colors. The hidden ``legend_axes`` hold the same legend for an export, which shows it as
        a tile; see :meth:`_fit_legend_tile`. The method lays out the hidden legend, so an
        invalid label fails here, before the window shows it.
        """
        legend_axes = self.legend_axes
        if legend_axes is None:
            return
        legend_axes.clear()
        legend_axes.set_axis_off()
        self._legend_entries = ([], [])
        entries: dict[str, Any] = {}
        for axes in self.axes.values():
            for artist in axes.collections:
                label = str(artist.get_label())
                # A drawn marker is preferred: the share tiles of the matrix hide theirs, and a
                # legend copies the visibility of its handle.
                if (
                    np.shape(artist.get_offsets())[0]
                    and not label.startswith("_")
                    and (
                        label not in entries
                        or (artist.get_visible() and not entries[label].get_visible())
                    )
                ):
                    entries[label] = artist
        if not entries:
            self.window.legend_strip.set_entries([])
            return
        valid_labels = ("valid design", "good design")
        keys = sorted(entries, key=lambda label: label not in valid_labels)
        handles = [entries[key] for key in keys]
        # Every legend text starts with a capital letter, also the class names of the library
        # plot, such as "physically infeasible".
        labels = [key[:1].upper() + key[1:] for key in keys]
        compound = None if self._share_view else self._compound_entry(handles, labels)
        if compound is not None:
            handles.append(compound[0])
            labels.append(compound[1])
        self._legend_handlers = {}
        styles = self._share_styles(list(self.axes.values()))
        if self._share_view or self._matrix_view:
            # The Class shares display and the upper triangle of the matrix shade each cell by
            # its good share and hatch the most frequent failure where not all are good; see
            # _plot_shares.
            word = next(
                (text.split()[0].lower() for _, _, text in styles[:1] if text in labels), "good"
            )
            # Exact, non-overlapping intervals of the good share.
            names = (
                "100 %",
                "75 to under 100 %",
                "50 to under 75 %",
                "25 to under 50 %",
                "Above 0, under 25 %",
                "0 %",
            )
            noun = "points" if self._stored_source else "samples"
            # Groups under headings without a mark: the shades, then the failures.
            heading = Line2D([], [], linestyle="none", marker="none")
            title = f"Share of {word} {noun}:"
            if not self._share_view:
                title = f"Upper triangle, share of {word} {noun}:"
            shades: list[tuple[Any, str]] = [
                (
                    Patch(
                        facecolor=self._share_shade(level),
                        edgecolor="#bbbbbb" if level == len(names) - 1 else "none",
                    ),
                    name,
                )
                # Every level is listed, so the scale reads the same in every figure.
                for level, name in enumerate(names)
            ]
            if ("sparse", 0) in self._share_drawn:
                shades.append(
                    (
                        Patch(facecolor=_SPARSE_COLOR, edgecolor="none"),
                        f"Fewer than {_PROFILE_MINIMUM} {noun}",
                    )
                )
            failures = [item for item in styles[1:] if ("failure", item[0]) in self._share_drawn]
            if ("failure", _MIXED_FAILURES) in self._share_drawn:
                failures.append(
                    (
                        _MIXED_FAILURES,
                        {
                            "edgecolor": _MIXED_COLOR,
                            "hatch": "x",
                            "alpha": _UNCLEAR_ALPHA,
                        },
                        "Unclear: two failures nearly tied",
                    )
                )
            if ("light", 0) in self._share_drawn:
                failures.append(
                    (
                        0,
                        {
                            "edgecolor": NEUTRAL_COLOR,
                            "hatch": _SHARE_HATCHES[0],
                            "alpha": _LIGHT_HATCH_ALPHA,
                        },
                        f"Pale hatch: half or more {word}",
                    )
                )
            if not self._share_view:
                # In the matrix, the class keys already show each failure hatch beside its
                # marker; the shade group adds only the unclear and the pale hatches.
                failures = [item for item in failures if item[0] in (_MIXED_FAILURES, 0)]
            hatch_keys: list[tuple[Any, str]] = []
            for number, style, text in failures:
                if number == -1:
                    # An infeasible sample that is also bad counts as infeasible.
                    text = f"{text} (bad or not)"
                key: Any
                if number == _MIXED_FAILURES:
                    # One whole cross: a hatched swatch would show an arbitrary piece of the
                    # pattern, because a hatch is aligned with the figure, not with the swatch.
                    key = Line2D(
                        [],
                        [],
                        linestyle="none",
                        marker="x",
                        markersize=8,
                        markeredgewidth=1.2,
                        color=_blend_with_white(_MIXED_COLOR, _UNCLEAR_ALPHA),
                    )
                elif number == 0:
                    # The pale hatch as the cells show it: a low-contrast hatch on a green shade.
                    key = Patch(
                        facecolor=self._share_shade(2),
                        edgecolor=_blend_over(
                            NEUTRAL_COLOR, self._share_shade(2), _LIGHT_HATCH_ALPHA
                        ),
                        hatch=str(style.get("hatch", "")),
                        hatch_linewidth=_HATCH_WIDTH,
                        linewidth=0.0,
                    )
                else:
                    key = Patch(
                        facecolor="white" if style.get("hatch") else style["facecolor"],
                        edgecolor=style["edgecolor"],
                        hatch=str(style.get("hatch", "")),
                        hatch_linewidth=_HATCH_WIDTH,
                        linewidth=0.0,
                        alpha=float(style.get("alpha", 1.0)),
                    )
                hatch_keys.append(
                    (key, wrap_text_to_limit(text.replace("\n", " "), _LEGEND_CHARACTERS))
                )
            if self._share_view:
                shares = [(heading, title), *shades]
                if hatch_keys:
                    shares += [(heading, "Most frequent failure:"), *hatch_keys]
                handles, labels = [area for area, _ in shares], [text for _, text in shares]
            else:
                # The diagonal of the matrix draws the classes as areas, so each class entry
                # shows its marker and its area side by side.
                areas_by_text = {text: Patch(**style) for _, style, text in styles}
                for index, text in enumerate(labels):
                    area = areas_by_text.get(text)
                    if area is not None and not isinstance(handles[index], tuple):
                        pair = (handles[index], area)
                        handles[index] = pair
                        self._legend_handlers[pair] = HandlerTuple(ndivide=None, pad=0.4)
                if shades:
                    extra = [(heading, wrap_text_to_limit(title, _LEGEND_CHARACTERS)), *shades]
                    extra += hatch_keys
                    handles += [area for area, _ in extra]
                    labels += [text for _, text in extra]
        handles.append(
            Line2D(
                [],
                [],
                **cast(
                    dict[str, Any],
                    {
                        "color": "black",
                        "linewidth": _SAMPLE_BOX_WIDTH,
                        **dict(self.domain.plot_options_box),
                    },
                ),
            )
        )
        # One name for the box of the samples in the window and in an export.
        labels.append(
            f"Solution box of the shown {'points' if self._stored_source else 'samples'} (solid)"
        )
        handles.append(Line2D([], [], **self._draggable_style(_CURRENT_BOX_WIDTH)))
        labels.append("Current solution box")
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=9,
                markerfacecolor="none",
                markeredgecolor="black",
                markeredgewidth=2.0,
            )
        )
        labels.append("Selected point" if self._stored_source else "Selected sample")
        handles.append(Patch(facecolor=_OUTSIDE_COLOR, edgecolor="0.7"))
        labels.append("Outside the design space")
        self._legend_entries = (handles, labels)
        legend = cast(Any, legend_axes).legend(handles, labels, **self._legend_options())
        # Matplotlib parses label texts, such as math text, only while it lays them out. The
        # hidden export legend is laid out here, so an invalid label fails in this redraw.
        legend.get_window_extent(cast(Any, self.figure.canvas).get_renderer())
        # The sample classes form the first group; the box outlines, the ring, and the band the
        # second. The marks entries are the last four.
        classes = len(handles) - 4
        # A heading of the Class shares legend starts a group of its own, so the shades and the
        # failures take separate rows; the box marks follow in the next group.
        group = 0
        strip: list[tuple[QPixmap, str, int]] = []
        for index, (handle, label) in enumerate(zip(handles, labels, strict=True)):
            if index and (index == classes or label.endswith(":")):
                group += 1
            strip.append((_legend_icon(handle), label.replace("\n", " "), group))
        result = self._result_text()
        if result:
            # The result of the shown projections (the stored-row count, or the pooled count of
            # a model source) stays in a row of its own, so a status message cannot hide it.
            strip.append((QPixmap(0, 16), result, group + 1))
        self.window.legend_strip.set_entries(strip)
        tallies = self._pooled_tallies()
        self.window.set_class_word(
            "valid" if any(physical for _, _, physical in tallies) else "good"
        )

    def _legend_options(self) -> dict[str, Any]:
        """Return the legend options of the domain over the window defaults.

        No explicit inputs.

        Returns
        -------
        dict[str, Any]
            Matplotlib legend keywords.
        """
        return {
            "loc": "upper left",
            "borderaxespad": 0.0,
            "frameon": False,
            # Entries that show a marker and an area side by side; see _draw_legend.
            "handler_map": self._legend_handlers,
            **dict(self.domain.legend_options),
        }

    def _fit_legend_tile(self) -> None:
        """Draw the export legend with the largest font size that fits its tile.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Without a configured font size, the legend uses the largest size in
        ``_LEGEND_FONT_RANGE`` that fits the tile, so it fills a large tile and never covers the
        labels of the next projection. The legend size grows in proportion to its font size,
        because its spacing is defined in font units. One measurement at a reference size
        therefore gives the fitting size, and a second measurement confirms it. Saved images omit
        the selection ring, so the export legend omits its entry. The note on what each
        projection samples lies in a band below the projections; see :meth:`_export_layout`. An
        export needs current evidence, so its current solution box
        normally lies on the box of the shown samples. The export then draws only the solid box
        (see :meth:`_export_layout`), and the legend shows that line once, as the solution box of
        the shown samples.
        """
        legend_axes, (all_handles, all_labels) = self.legend_axes, self._legend_entries
        if legend_axes is None or not all_handles:
            return
        # The last four entries are the marks: the box of the shown samples, the current box,
        # the selection ring, and the band outside the design space. A violation text can
        # repeat one of their texts, so their positions identify them.
        handles, labels = list(all_handles[:-4]), list(all_labels[:-4])
        sampled, current, _, band = all_handles[-4:]
        if self._boxes_coincide():
            # The two outlines lie on each other, so the export draws the solid box alone.
            handles.append(sampled)
            labels.append(all_labels[-4])
        else:
            handles += [sampled, current]
            labels += list(all_labels[-4:-2])
        handles.append(band)
        labels.append(all_labels[-1])
        if self._lifted_failures:
            # The few failures inside a nearly clean box are drawn larger; the key shows a large
            # neutral mark with the thick edge of these marks.
            handles.append(
                Line2D(
                    [],
                    [],
                    linestyle="none",
                    marker="o",
                    markersize=8.0,
                    markerfacecolor="white",
                    markeredgecolor=NEUTRAL_COLOR,
                    markeredgewidth=_LIFTED_EDGE_WIDTH,
                )
            )
            noun = "point" if self._stored_source else "sample"
            labels.append(
                wrap_text_to_limit(
                    f"Enlarged: a {noun} that is not good, inside a nearly clean box",
                    _LEGEND_CHARACTERS,
                )
            )
        result = self._result_text()
        if result:
            # The result of the figure, without a mark, as the last legend entry.
            handles.append(Line2D([], [], linestyle="none", marker="none"))
            labels.append(
                wrap_text_to_limit(result.replace(" %", "\x00%"), _RESULT_CHARACTERS).replace(
                    "\x00", " "
                )
            )
        options = self._legend_options()
        if "fontsize" in options or "prop" in options:
            cast(Any, legend_axes).legend(handles, labels, **options)
            return
        # A legend wider than its tile would cover the labels of the next projection.
        renderer = cast(Any, self.figure.canvas).get_renderer()
        room = legend_axes.get_window_extent(renderer)
        smallest, largest = _LEGEND_FONT_RANGE
        size = 10.0
        for _ in range(4):
            legend = cast(Any, legend_axes).legend(
                handles, labels, **{"fontsize": size, "markerscale": size / 9.0, **options}
            )
            extent = legend.get_window_extent(renderer)
            fits = extent.width <= room.width and extent.height <= room.height
            if fits and size == largest:
                return
            scale = min(room.width / max(extent.width, 1.0), room.height / max(extent.height, 1.0))
            # Round down to half points, so the scaled legend fits despite rounding of the text.
            proposal = min(max(np.floor(2.0 * size * scale * 0.98) / 2.0, smallest), largest)
            if fits and proposal <= size:
                return
            if proposal == size:
                if fits or size == smallest:
                    return
                proposal = max(size - 0.5, smallest)
            size = proposal
        cast(Any, legend_axes).legend(
            handles, labels, **{"fontsize": size, "markerscale": size / 9.0, **options}
        )

    def _boxes_coincide(self) -> bool:
        """Return whether the current solution box equals the box of every shown projection.

        No explicit inputs.

        Returns
        -------
        bool
            True when every retained projection was sampled with the current solution box, so
            its solid and dashed outlines lie on each other.
        """
        box = self.domain.solution_box
        return all(
            np.array_equal(item.solution_box.lower, box.lower)
            and np.array_equal(item.solution_box.upper, box.upper)
            for item in self.runtime.projections
        )

    def _compound_entry(
        self, handles: Sequence[object], labels: Sequence[str]
    ) -> tuple[tuple[object, object], str] | None:
        """Return the legend entry of a sample that is physically infeasible and also bad.

        Parameters
        ----------
        handles : Sequence[object]
            Legend handles of the export, in legend order.
        labels : Sequence[str]
            Legend texts of the export, one per handle.

        Returns
        -------
        tuple of (tuple of two handles, str) or None
            A pair of handles, the ring and the first requirement shape, which the legend draws
            on top of each other, and its text, wrapped as the other legend texts. The text
            says that the ring can surround the shape of any violated requirement. None when no
            shown row is both physically infeasible and bad, or the legend has no such classes.

        Notes
        -----
        A row can be physically infeasible and violate a requirement at once. The projection
        then draws the requirement shape inside the ring. The legend lists the two classes
        separately, so this entry shows the combined mark and names its meaning.
        """
        both = any(
            bool(np.any(~item.is_feasible & (item.requirement_violated > 0)))
            for item in self.runtime.projections
        )
        if not both or "Physically infeasible" not in labels:
            return None
        ring = handles[labels.index("Physically infeasible")]
        shapes = [
            handle
            for handle in handles
            if isinstance(handle, PathCollection)
            and (
                str(handle.get_gid() or "").startswith(_REQUIREMENT_GID)
                or handle.get_label() == "Bad design"
            )
        ]
        if not shapes:
            return None
        text = "Physically infeasible and bad (ring around the mark)"
        return (ring, shapes[0]), wrap_text_to_limit(text, _LEGEND_CHARACTERS)

    def _result_text(self) -> str:
        """Return the result sentence of an export: the stored-row count or optimization outcome.

        No explicit inputs.

        Returns
        -------
        str
            For stored rows, the count of the rows inside the box in every variable (see
            :meth:`_stored_box_text`). After a current box optimization, how many samples
            inside the box are not good, and in how many projections. Otherwise the pooled count
            of the good samples inside the box over all projections. The empty text without
            projections.

        Notes
        -----
        A saved figure states its result as the last legend entry, next to the marks it
        explains, and the method in the note below the projections; see
        :meth:`_fit_legend_tile` and :meth:`_export_layout`.
        """
        if self._stored_source:
            return self._stored_box_text()
        # Each sample set counts once; see _pooled_tallies.
        tallies = self._pooled_tallies()
        if not tallies:
            return ""
        word = "valid" if any(physical for _, _, physical in tallies) else "good"
        inside = sum(count for count, _, _ in tallies)
        accepted = sum(count for _, count, _ in tallies)
        if self.runtime.optimization_result is None or not self._freshness().optimization_current:
            return self._pooled_text()
        failing = sum(1 for count, good, _ in tallies if good < count)
        if failing:
            return (
                f"Box from an optimization: {inside - accepted:,} of {inside:,} samples inside "
                f"it are not {word}, in {failing} of {len(tallies)} projections."
            )
        return (
            f"Box from an optimization: all {inside:,} samples inside it are {word}, in all "
            f"{len(tallies)} projections."
        )

    def _stored_box_text(self) -> str:
        """Return the count of the stored rows inside the box in every variable, or nothing.

        No explicit inputs.

        Returns
        -------
        str
            For stored rows, a sentence such as ``Inside the box in every variable: 11 of 59
            stored points are good (19 %).``, or that no stored point lies there. The empty
            text for a model source or without projections.

        Notes
        -----
        A stored projection shows the rows whose other variables lie inside the box, so the
        rows inside the box in its two plotted variables are the rows inside the box in every
        variable. Every projection therefore holds the same such rows, and the window and the
        saved note state their count once instead of on every tile.
        """
        if not self._stored_source or not self.runtime.projections:
            return ""
        inside, accepted, physical = _box_counts(self.runtime.projections[0])
        if not inside:
            return "No stored point lies inside the box in every variable."
        return (
            f"Inside the box in every variable: {accepted:,} of {inside:,} stored points are "
            f"{'valid' if physical else 'good'} ({_share_text(accepted, inside)})."
        )

    def _sampling_note(self) -> str:
        """Return the sentence that states what the samples of each projection are.

        No explicit inputs.

        Returns
        -------
        str
            For a model source, the number of samples of each projection, or their range, and
            the box of the other variables, if any. For stored rows, the rule that selects the
            rows. Then the enlarged marks, when shown, that samples are evidence and not proof,
            how the class-share cells and the matrix diagonal count, when shown, and the
            requirement that a bad sample shows when it violates several. The result of the
            figure stands in the legend instead; see :meth:`_result_text`.
        """
        others = len(self.domain.variables) > 2
        noun = "point" if self._stored_source else "sample"
        tallies = [_box_counts(item) for item in self.runtime.projections]
        if not tallies and not self._stored_source:
            return "No samples."
        word = "valid" if any(physical for _, _, physical in tallies) else "good"
        # The result comes first: the box count of stored rows, or the outcome of an optimization.
        # The result (the stored-row count or the outcome of an optimization) stands in the
        # legend of an export; see _result_text. The note states the method.
        note = ""
        if self._stored_source:
            note += (
                "Each projection shows the stored points inside the solution box in the other "
                "variables."
                if others
                else "Each projection shows every stored point."
            )
        else:
            counts = sorted({len(item.samples) for item in self.runtime.projections})
            amount = f"{counts[0]:,}" if len(counts) == 1 else f"{counts[0]:,} to {counts[-1]:,}"
            note += f"Each projection: {amount} random samples"
            note += "; the other variables vary inside the solution box." if others else "."
        if self._lifted_failures:
            note += (
                f" Enlarged marks: the few {noun}s inside a nearly clean box that are not {word}."
            )
        note += f" The {noun}s are evidence, not proof that every design in the box is {word}."
        if self._share_view or self._matrix_view:
            # The upper triangle of the matrix shows class shares in cells as well.
            note += " Upper triangle: class shares." if not self._share_view else ""
            note += (
                f" Cell shade: share of {word} {noun}s, about {self._typical_cell_samples()} "
                f"{noun}s per cell; hatch: most frequent failure where not all are {word} (pale "
                "where at least half are), shown only when it leads the next failure by more "
                "than two standard deviations of sampling noise, else gray crosses (unclear). "
                "Box bounds are cell edges."
            )
            if ("sparse", 0) in self._share_drawn:
                note += f" Gray cells: fewer than {_PROFILE_MINIMUM} {noun}s, no share."
        if self._matrix_view:
            note += (
                " A diagonal tile shows the share of each class along its variable, from the "
                f"{noun}s of its column whose other plotted variable lies inside the box."
            )
        criterion = self.domain.marker_colors_criterion
        if len(self.domain.quantities_of_interest) > 1 and criterion == "worst":
            note += f" A bad {noun} shows its worst violated requirement."
        elif len(self.domain.quantities_of_interest) > 1 and criterion == "random":
            note += f" A bad {noun} shows one violated requirement, chosen at random."
        return note

    def _format_axes(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Apply variable limits, labels, units, tick format, and a square axes aspect.

        ``axes`` shows the design-variable ``pair`` (x index, y index). Its white area is the
        design space of these variables.

        Parameters
        ----------
        axes : Axes
            Projection axes whose limits, labels, and aspect are updated.
        pair : tuple[int, int]
            Zero-based horizontal and vertical design-variable indices.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The axis limits extend the design space by ``_AXIS_PADDING`` on each side, and a gray
        band fills the extension. A bound at the edge of the design space therefore stays
        visible, and the gray band shows where no sample can lie. Large values use the tick
        formatter of the sliders, for example ``250k``, so a tick reads the same on both, and no
        separate power-of-ten factor collides with the axis label. Each axis has at most
        ``TICK_INTERVALS`` round intervals, chosen by the slider rule, so an axis and its slider
        show the same ticks. A small projection then has no crowded labels, and a redraw creates
        fewer tick artists, which takes less time.
        """

        x, y = pair
        variables = self.domain.variables
        x_lower, x_upper = variables[x].lower, variables[x].upper
        y_lower, y_upper = variables[y].lower, variables[y].upper
        x_pad, y_pad = _AXIS_PADDING * (x_upper - x_lower), _AXIS_PADDING * (y_upper - y_lower)
        axes.set_xlim(x_lower - x_pad, x_upper + x_pad)
        axes.set_ylim(y_lower - y_pad, y_upper + y_pad)
        axes.set_facecolor(_OUTSIDE_COLOR)
        axes.add_patch(
            Rectangle(
                (x_lower, y_lower),
                x_upper - x_lower,
                y_upper - y_lower,
                facecolor="white",
                edgecolor="none",
                zorder=0,
                label="_design_space",
            )
        )
        label_options = dict(self.domain.axis_labels_options)
        if "size" not in label_options:
            label_options.setdefault("fontsize", 12)
        axes.set_xlabel(
            _axis_label(variables[x].display_name, variables[x].unit),
            **cast(dict[str, Any], label_options),
        )
        axes.set_ylabel(
            _axis_label(variables[y].display_name, variables[y].unit),
            **cast(dict[str, Any], label_options),
        )
        axes.set_box_aspect(None if self._focused_tile() is not None else 1)
        self._show_outer_labels(axes, pair, self._focused_tile() is not None)
        for spine in axes.spines.values():
            spine.set_visible(False)
        axes.grid(False)
        axes.tick_params(direction="out", length=3, labelsize=9.5, pad=3, color="0.5")
        axes.ticklabel_format(useMathText=True)
        self._set_ticks(axes, pair)
        for axis, (lower, upper) in (
            (axes.xaxis, (x_lower, x_upper)),
            (axes.yaxis, (y_lower, y_upper)),
        ):
            if tick_formatter(lower, upper) is not None:
                # The prefix rule of the sliders, written as math text: the text font of the
                # projections has no minus sign, and math text draws it from the math font.
                axis.set_major_formatter(EngFormatter(sep="", useMathText=True))

    def _set_ticks(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Choose round ticks for the design spaces of a projection and its current size.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes.
        pair : tuple[int, int]
            Zero-based horizontal and vertical design-variable indices.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The method tries up to ``TICK_INTERVALS`` round intervals, chosen by the slider rule, and
        keeps the largest count whose labels stay apart. A long axis, such as the axes of the
        single-projection view, may use one interval per ``_PIXELS_PER_TICK`` pixels, up to
        ``_MOST_TICK_INTERVALS``. The horizontal axis needs the width of
        its longest label between two ticks; the vertical axis needs one text line. Short labels,
        such as ``0.2``, therefore keep four intervals on a small projection, while long labels,
        such as ``250k``, drop to fewer intervals.
        """
        width = axes.get_position().width * self.figure.bbox.width
        height = axes.get_position().height * self.figure.bbox.height
        # Approximate size, in pixels, of one character and one line of the 9-point tick labels.
        character = 0.65 * 9.0 * self.figure.dpi / 72.0
        line = 1.4 * 9.0 * self.figure.dpi / 72.0
        for axis, variable, side in ((axes.xaxis, pair[0], width), (axes.yaxis, pair[1], height)):
            # A long axis, as in the single-projection view, may use more intervals.
            most = min(max(TICK_INTERVALS, int(side // _PIXELS_PER_TICK)), _MOST_TICK_INTERVALS)
            record = self.domain.variables[variable]
            lower, upper = record.lower, record.upper
            formatter = tick_formatter(lower, upper)
            span = (upper - lower) * (1.0 + 2.0 * _AXIS_PADDING)
            for count in range(most, 0, -1):
                candidate = tick_values(lower, upper, count)
                if len(candidate) < 2:
                    continue
                spacing = side * (candidate[1] - candidate[0]) / span
                if axis is axes.xaxis:
                    labels = [
                        f"{value:.4g}" if formatter is None else formatter(value)
                        for value in candidate
                    ]
                    needed = character * max(len(label) for label in labels) + 10.0
                else:
                    needed = line
                if spacing >= needed:
                    ticks = candidate
                    break
            else:
                # No interval count keeps the labels apart: one interval shows the two limits.
                ticks = tick_values(lower, upper, 1)
            axis.set_major_locator(FixedLocator(ticks))
            # A draw creates the missing tick labels with the settings of that moment, so the
            # labels are created here, in the font of the other texts.
            with _plot_style():
                axis.get_major_ticks(len(ticks))

    def _plot_boundaries(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Draw four draggable solution-box lines and register their bound identities.

        Each line is registered with its variable, its lower or upper end, and its
        orientation, so a bound edit moves the same bound in every projection that shows the
        variable. The method draws a translucent selection rectangle behind each line. The
        rectangle spans the full opposite-axis range. Its half-width is
        ``patch_relative_width`` times the design-space length of the line's variable.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that receive the lines and rectangles.
        pair : tuple[int, int]
            Zero-based design-variable indices on the horizontal and vertical axes.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The lines and rectangles are marked as animated. A normal draw then skips them, so the
        pixels that the canvas keeps do not contain them; see :meth:`_on_draw`. An export draws
        them, because Matplotlib draws animated artists into saved files.

        Full-length lines show where a bound lies across the whole plot, but four crossing lines
        read as a grid. The method therefore draws a thick dashed outline of the current box,
        which reads as one rectangle, and shows the thin full-length line of a bound only while
        the user drags it. A press still grabs a bound anywhere along its full length.
        """

        x, y = pair
        box = self.domain.solution_box
        style = self._draggable_style(1.0)
        boundaries = (
            _Boundary(x, True, True),
            _Boundary(x, False, True),
            _Boundary(y, True, False),
            _Boundary(y, False, False),
        )
        positions = (box.lower[x], box.upper[x], box.lower[y], box.upper[y])
        for boundary, position in zip(boundaries, positions, strict=True):
            self._plot_boundary_patch(axes, boundary, position)
        lines = (
            axes.axvline(box.lower[x], **style),
            axes.axvline(box.upper[x], **style),
            axes.axhline(box.lower[y], **style),
            axes.axhline(box.upper[y], **style),
        )
        for line, boundary in zip(lines, boundaries, strict=True):
            line.set_animated(True)
            line.set_visible(boundary == self._active_drag)
            self._boundary_lines[line] = boundary
        resting, moved = self._outline_parts(pair)
        outlines = []
        for part, data in ((False, resting), (True, moved)):
            # A moved side crosses the samples alone, so it is wider than a resting side.
            width = _MOVED_BOX_WIDTH if part else _CURRENT_BOX_WIDTH
            (outline,) = cast(Any, axes).plot(*data, **self._draggable_style(width))
            outline.set_label("_nolegend_")
            outline.set_animated(True)
            if part and "path_effects" not in self.domain.draggable_line_options:
                width = float(outline.get_linewidth()) + _EDITED_HALO_WIDTH
                outline.set_path_effects([Stroke(linewidth=width, foreground="white"), Normal()])
            self._box_outlines[outline] = (pair, part)
            outlines.append(outline)
        self._overlays.setdefault(axes, []).extend((*lines, *outlines))

    def _outline_parts(
        self, pair: tuple[int, int]
    ) -> tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]:
        """Split the current box outline of one projection into resting and moved sides.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based design-variable pair of the projection.

        Returns
        -------
        tuple of two (list[float], list[float])
            Horizontal and vertical coordinates of the sides whose bound equals the bound of
            the shown samples, and of the sides whose bound moved. NaN separates two sides, so
            one line draws several sides without joining them.

        Notes
        -----
        While a side lies on the solid box of the shown samples, the two outlines read as one
        black line with blue dashes, and a halo would only add white edges. After an edit, a
        moved side crosses the samples alone, where it can vanish between markers of a similar
        darkness. The moved sides therefore form their own line with a white stroke under each
        dash; this drawing method is called a halo. The halo follows the dashes, so the samples
        stay visible in the gaps. A configured ``path_effects`` option of
        ``draggable_line_options`` replaces the halo. Each side keeps its own dash pattern from
        its first corner, so the dashes of the two lines never overlap.
        """
        x, y = pair
        box = self.domain.solution_box
        sampled = next(
            (item.solution_box for item in self.runtime.projections if item.dimensions == pair),
            box,
        )
        x_lower, x_upper = float(box.lower[x]), float(box.upper[x])
        y_lower, y_upper = float(box.lower[y]), float(box.upper[y])
        sides = (
            (box.lower[y] != sampled.lower[y], [x_lower, x_upper], [y_lower, y_lower]),
            (box.upper[x] != sampled.upper[x], [x_upper, x_upper], [y_lower, y_upper]),
            (box.upper[y] != sampled.upper[y], [x_upper, x_lower], [y_upper, y_upper]),
            (box.lower[x] != sampled.lower[x], [x_lower, x_lower], [y_upper, y_lower]),
        )
        parts: tuple[tuple[list[float], list[float]], ...] = (([], []), ([], []))
        for moved, xs, ys in sides:
            target = parts[int(bool(moved))]
            if target[0]:
                target[0].append(np.nan)
                target[1].append(np.nan)
            target[0].extend(xs)
            target[1].extend(ys)
        return parts[0], parts[1]

    def _draggable_style(self, linewidth: float) -> dict[str, Any]:
        """Return the line style of the current solution box.

        Parameters
        ----------
        linewidth : float
            Default line width in points. ``draggable_line_options`` of the domain can replace it.

        Returns
        -------
        dict[str, Any]
            Matplotlib line keywords: the draggable-lines color, a dashed style, the width, and
            the domain options. Where the current box lies on the wider black box of the last
            plot update, the black line shows in the gaps, so the two read as one dashed line.
        """
        return cast(
            dict[str, Any],
            {
                "color": self.domain.draggable_lines_color,
                "linestyle": (0, (3.0, 2.0)),
                "linewidth": linewidth,
                **dict(self.domain.draggable_line_options),
            },
        )

    def _plot_selection_marker(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Create the hidden rings that mark the selected design in one projection.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that receive the rings.
        pair : tuple[int, int]
            Zero-based design-variable indices on the horizontal and vertical axes.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A white halo lies under a black ring, so the ring stays visible on markers of every
        color. The rings are animated, so a selection redraws only the overlays, as a drag does.
        Every projection shows the selected design at its own two coordinates. The design is
        one sample of the projection where the user clicked. In another projection, the ring
        marks where that same design lies; that projection holds other samples. The class marker
        of the design inside the ring therefore shows its class in every projection.
        """
        rings = []
        for color, width in (("white", 5.0), ("black", 2.4)):
            (ring,) = cast(Any, axes).plot(
                [],
                [],
                linestyle="none",
                marker="o",
                markersize=14,
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=width,
                label="_nolegend_",
            )
            ring.set_animated(True)
            rings.append(ring)
        (mark,) = cast(Any, axes).plot(
            [], [], linestyle="none", marker="o", markersize=7, label="_nolegend_"
        )
        mark.set_animated(True)
        self._selection_markers[pair] = (rings[0], rings[1], mark)
        self._overlays.setdefault(axes, []).extend((rings[0], rings[1], mark))

    def _place_selection_markers(self) -> None:
        """Move the selection rings to the selected design, or hide them without a selection.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        selected = self.runtime.selected_values
        marker = self._selected_marker
        for (x, y), rings in self._selection_markers.items():
            for ring in rings:
                # An invisible artist costs nothing when a drag redraws the overlays.
                ring.set_visible(selected is not None)
                if selected is not None:
                    ring.set_data([selected[x]], [selected[y]])
            mark = rings[-1]
            mark.set_visible(selected is not None and marker is not None)
            if marker is not None:
                path, color, filled = marker
                mark.set_marker(MarkerStyle(path))
                mark.set_markeredgecolor(color)
                mark.set_markerfacecolor(color if filled else "none")
                mark.set_markeredgewidth(1.6)

    def _plot_boundary_patch(self, axes: Axes, boundary: _Boundary, position: float) -> None:
        """Draw and register a rectangular selection area around one solution bound.

        The rectangle is centered on the bound line. Its thickness across the line is
        ``2 * patch_relative_width`` times the design-space length of the bound's variable,
        which is also the grab distance of the line. Along the line, it spans the full axis
        range, so a thin line remains easy to select.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that receive the rectangle.
        boundary : _Boundary
            Variable, end, and orientation of the bound.
        position : float
            Bound value in the variable's design units.

        Returns
        -------
        None
            No return value.
        """

        x_lower, x_upper = axes.get_xlim()
        y_lower, y_upper = axes.get_ylim()
        record = self.domain.variables[boundary.variable]
        half_width = self.domain.patch_relative_width * (record.upper - record.lower)
        style = cast(
            dict[str, Any],
            {
                "facecolor": self.domain.draggable_lines_color,
                "edgecolor": "none",
                "alpha": self.domain.patch_alpha,
                **dict(self.domain.patch_options),
            },
        )
        if boundary.vertical:
            rectangle = Rectangle(
                (position - half_width, y_lower),
                2.0 * half_width,
                y_upper - y_lower,
                **style,
            )
        else:
            rectangle = Rectangle(
                (x_lower, position - half_width),
                x_upper - x_lower,
                2.0 * half_width,
                **style,
            )
        rectangle.set_label("_nolegend_")
        rectangle.set_animated(True)
        axes.add_patch(rectangle)
        self._boundary_patches[rectangle] = boundary
        self._overlays.setdefault(axes, []).append(rectangle)

    def _on_draw(self, _event: Event) -> None:
        """Keep the canvas pixels of a finished draw, then draw the bound lines on them.

        Parameters
        ----------
        _event : Event
            Unused Matplotlib draw event.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A save draws at the export resolution. Its pixels do not fit the window, so the method
        keeps nothing during a save. A finished draw also restores the render stamp that a canvas
        resize suspended, because the canvas then shows the stamped result again.
        """
        canvas = self.figure.canvas
        if canvas.is_saving():
            return
        self._background = cast(Any, canvas).copy_from_bbox(self.figure.bbox)
        self._draw_boundaries()
        if self._resized_stamp is not None:
            self._render_stamp, self._resized_stamp = self._resized_stamp, None
            self._update_save_state()

    def _draw_boundaries(self, only: set[Axes] | None = None) -> None:
        """Draw the bound rectangles, the bound lines, the box outlines, and the selection rings.

        Parameters
        ----------
        only : set of Axes or None, default=None
            Projections whose overlays are drawn. None draws the overlays of every projection.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Each projection keeps its overlays in draw order, so the method visits only the
        overlays of the requested projections. Every overlay is clipped to its axes, so the
        order between projections does not change a pixel. Hidden axes, such as the other
        projections of the single-projection view, draw nothing.
        """
        for axes in self._overlays if only is None else only:
            if not axes.get_visible():
                continue
            for artist in self._overlays.get(axes, ()):
                axes.draw_artist(artist)

    def _blit_overlays(self, only: set[Axes] | None = None) -> None:
        """Show moved overlays: the box lines, the box outlines, and the selection rings.

        Parameters
        ----------
        only : set of Axes or None, default=None
            Projections whose overlays changed. None redraws the overlays of every projection.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        With kept pixels, the method restores them and draws only the overlays, which takes a
        small fraction of the time of a full draw. Without kept pixels, it requests a full draw.
        A moved bound changes only the projections that show its variable. For a given set, the
        method therefore restores, draws, and shows only the areas of those projections. Every
        overlay is clipped to its axes, so no pixel outside these areas changes. A display box
        counts rows from the bottom of the canvas, and the kept pixel buffer counts them from
        the top, so the method converts the rows of each area before it restores the area.
        Matplotlib places a partial area relative to the origin of the kept buffer, so the
        method passes that origin as the destination. A hidden projection shares the tile of the
        single-projection view, so restoring its area would erase the overlays of the shown
        projection; the method skips it.
        """
        if self._figure is None:
            return
        canvas = cast(Any, self.figure.canvas)
        if self._background is None:
            canvas.draw_idle()
            return
        if only is None:
            canvas.restore_region(self._background)
            self._draw_boundaries()
            canvas.blit(self.figure.bbox)
            return
        height = self.figure.bbox.height
        origin = self._background.get_extents()[:2]
        for axes in only:
            if not axes.get_visible():
                continue
            # One pixel of margin keeps the antialiased edge of a line at the axes border.
            area = Bbox.intersection(axes.bbox.padded(1.0), self.figure.bbox)
            if area is None:
                continue
            left, bottom, right, top = area.extents
            buffer_rows = (floor(left), floor(height - top), ceil(right), ceil(height - bottom))
            canvas.restore_region(self._background, bbox=buffer_rows, xy=origin)
            self._draw_boundaries({axes})
            canvas.blit(area)

    def _on_canvas_resized(self, _event: Event | None) -> None:
        """Place the axes for the new canvas size, drop the kept pixels, and suspend the stamp.

        Parameters
        ----------
        _event : Event or None
            Unused Matplotlib resize event, or None after a grid change. The figure already
            holds the new size.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Qt redraws after a resize at the next idle event, and Matplotlib only prints an error of
        that draw. ``ready`` therefore stays False until a draw finishes. After a failed draw, it
        stays False, and ``save`` refuses, until a later redraw succeeds.
        """
        if self._render_stamp is not None:
            self._resized_stamp, self._render_stamp = self._render_stamp, None
        self._background = None
        self._place_axes()
        for pair, axes in self.axes.items():
            self._set_ticks(axes, pair)
        self._rescale_auto_markers()
        if self._matrix_view:
            for variable, cell in enumerate(self._diagonal_axes):
                self._set_profile_ticks(cell, variable)

    def _move_boundaries(self, freshness: _Freshness | None = None) -> None:
        """Move registered lines and patches to the current domain bounds without sampling.

        Each boundary record identifies its variable, endpoint, and orientation. Shared-variable
        projections therefore move together. Patches keep their width or height so the visible
        selection area follows its line. The notice about input changes is also updated.

        Parameters
        ----------
        freshness : _Freshness or None, default=None
            Freshness of the current event from :meth:`_freshness`, passed to the notice. None
            computes it.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The redraw uses :meth:`_blit_overlays` for the projections whose bound lines moved. A drag
        of one bound therefore redraws only the overlays of the projections that show its
        variable.
        """
        changed: set[Axes] = set()
        for line, boundary in self._boundary_lines.items():
            variable = self.domain.variables[boundary.variable]
            value = variable.box_lower if boundary.is_lower else variable.box_upper
            shown = line.get_xdata() if boundary.vertical else line.get_ydata()
            if cast(Sequence[float], shown)[0] == value:
                continue
            changed.add(cast(Axes, line.axes))
            if boundary.vertical:
                line.set_xdata([value, value])
            else:
                line.set_ydata([value, value])
        for patch, boundary in self._boundary_patches.items():
            variable = self.domain.variables[boundary.variable]
            value = variable.box_lower if boundary.is_lower else variable.box_upper
            if boundary.vertical:
                patch.set_x(value - patch.get_width() / 2.0)
            else:
                patch.set_y(value - patch.get_height() / 2.0)
        for outline, (pair, part) in self._box_outlines.items():
            outline.set_data(*self._outline_parts(pair)[int(part)])
        self._update_freshness_notice(freshness)
        if changed:
            self._blit_overlays(changed)

    def _apply_user_edit(
        self, edit: Callable[[], None], target: str, field: QLineEdit | None = None
    ) -> None:
        """Run one edit from a control, report a rejection, and show the accepted values.

        Parameters
        ----------
        edit : callable
            Function that validates the proposed value and installs it in the domain. It raises an
            exception to reject the value. It changes nothing for a value equal to the current
            one, because the changed domain revision would mark current samples as historical.
        target : str
            Rich-text name of the edited value, such as the F_1 solution-box upper bound, with a
            rendered subscript. A rejection message names it, so the user knows which field to
            correct.
        field : QLineEdit or None, default=None
            Field that holds the edited text. After a rejection, it gets a red border and an error
            symbol until the next accepted edit, and the message states the value that it keeps.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A closed controller ignores the edit. An edit during a job restores the accepted value,
        because a job evaluates a copy of the earlier inputs. Input edits do not evaluate the
        model. The samples stay historical until Update Plot, and the notice states this. An
        accepted change is also reported in the status, unless the edit reported an adjustment
        itself. After a rejection, the field shows the value in use again, and the message says
        so.
        """
        if self._closed:
            return
        report = False
        if self._active_job is None:
            revision, shown = self.domain.revision, self.window.status_field.text()
            # The edit reports its own outcome, such as an adjustment, so the note of an earlier
            # rejection must not follow it.
            self._rejected_note = ""
            try:
                self._require_source_mode()
                edit()
            except Exception as error:
                self.last_error = error
                self.window.show_domain(self.domain)
                kept = "" if field is None else f" The field keeps {html.escape(field.text())}."
                self._set_status(
                    f"Invalid input for {target}: {html.escape(str(error))}.{kept}",
                    error=True,
                    rich=True,
                )
                marked = self.window.mark_invalid(field)
                self._rejected_note = (
                    f"{target}: the last entry was rejected; the field keeps "
                    f"{html.escape(field.text())}."
                    if marked and field is not None
                    else ""
                )
            else:
                self.window.mark_invalid(None)
                self._rejected_note = ""
                report = (
                    self.domain.revision != revision and self.window.status_field.text() == shown
                )
        # The rest of the event changes no input, so one capture serves every check.
        freshness = self._freshness()
        if report:
            self._set_status(self._edit_message(target, freshness), rich=True)
        self.window.show_domain(self.domain)
        self._update_optimization_state(freshness)
        self._move_boundaries(freshness)

    def _edit_message(self, target: str, freshness: _Freshness) -> str:
        """Return the status message of an accepted edit, with the steps that it makes available.

        Parameters
        ----------
        target : str
            Rich-text name of the edited value.
        freshness : _Freshness
            Freshness of the edit event from :meth:`_freshness`.

        Returns
        -------
        str
            Rich-text message. It names the Save condition only while the plot does not show the
            current inputs, and the revert button only while a bound differs from the last plot
            update. The notice above the projections asks for Update Plot.

        Notes
        -----
        A display-only edit, such as a color, keeps the plot current. The message then states
        only the change, so it never asks for an update that is not needed.
        """
        message = f"Changed {target}."
        if freshness.projection["inputs_changed"]:
            # The notice above the projections already asks for Update Plot, so the status
            # names only the consequence for Save.
            message += " Save needs a plot update first."
        if any(any(flags) for flags in self._changed_bounds()):
            # The arrow glyph is small at the text size, so it uses the size of the button glyph.
            # A non-breaking hyphen and non-breaking spaces keep the right-click phrase on one line.
            message += (
                ' The <span style="font-size:12pt; font-weight:700;">↶</span> button beside a '
                "changed row restores both bounds of that row; "
                "right\u2011click\u00a0a\u00a0changed\u00a0field to revert one bound."
            )
        return message

    def _variable_name(self, index: int) -> str:
        """Return the rich-text display name of one design variable for status messages.

        Parameters
        ----------
        index : int
            Zero-based design-variable index.

        Returns
        -------
        str
            Display name, or the record name when the display name is empty.
        """
        record = self.domain.variables[index]
        return rich_text(record.display_name or record.name)

    def _quantity_name(self, index: int) -> str:
        """Return the rich-text display name of one QoI for status messages.

        Parameters
        ----------
        index : int
            Zero-based quantity-of-interest (QoI) index.

        Returns
        -------
        str
            Display name, or the record name when the display name is empty.
        """
        record = self.domain.quantities_of_interest[index]
        return rich_text(record.display_name or record.name)

    def _on_box_bound_edited(self, variable: int, bound: int, text: str) -> None:
        """Apply a solution-box bound typed into a field.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        bound : int
            0 for the lower bound, 1 for the upper bound.
        text : str
            Proposed numeric text.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A value outside the allowed interval moves to its nearest end: a lower bound lies in
        [space lower, box upper], and an upper bound lies in [box lower, space upper]. The status
        reports this as a warning, so the user sees that the box differs from the typed value.
        """
        target = f"{self._variable_name(variable)} solution-box {('lower', 'upper')[bound]} bound"

        def edit() -> None:
            """Clip the proposed bound and install it. The function has no inputs and no output."""
            value = _parse_number(text)
            if not np.isfinite(value):
                raise ValueError("a solution-box bound must be a finite number")
            record = self.domain.variables[variable]
            allowed = (
                (record.lower, record.box_upper) if bound == 0 else (record.box_lower, record.upper)
            )
            clipped = min(max(value, allowed[0]), allowed[1])
            if clipped != value:
                self._set_status(
                    f"Input adjusted for {target}: {exact_text(value)} lies outside "
                    f"[{exact_text(allowed[0])}, {exact_text(allowed[1])}]. "
                    f"Using {exact_text(clipped)}.",
                    warning=True,
                    rich=True,
                )
            bounds = self.domain.solution_box.as_array()
            if clipped != bounds[bound, variable]:
                bounds[bound, variable] = clipped
                self.domain.set_solution_box(bounds)

        self._apply_user_edit(edit, target, self.window.box_fields[variable][bound])

    def _on_space_bound_edited(self, variable: int, bound: int, text: str) -> None:
        """Apply a design-space bound typed into a field, and keep the box inside the new space.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        bound : int
            0 for the lower bound, 1 for the upper bound.
        text : str
            Proposed numeric text.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The record holds the space and the box together, so one validated record replaces both.
        This avoids an intermediate state with a box outside its space.
        """

        def edit() -> None:
            """Validate the proposed bound and install it. The function has no inputs or output."""
            value = _parse_number(text)
            record = self.domain.variables[variable]
            lower = value if bound == 0 else record.lower
            upper = value if bound == 1 else record.upper
            if not np.isfinite(value) or lower >= upper:
                raise ValueError(f"design-space bound {text} would leave no finite interval")
            if (lower, upper) != (record.lower, record.upper):
                records = list(self.domain.variables)
                records[variable] = replace(
                    record,
                    lower=lower,
                    upper=upper,
                    box_lower=min(max(record.box_lower, lower), upper),
                    box_upper=min(max(record.box_upper, lower), upper),
                )
                self.domain.set_design_variables(records)

        self._apply_user_edit(
            edit,
            f"{self._variable_name(variable)} design-space {('lower', 'upper')[bound]} bound",
            self.window.space_fields[variable][bound],
        )

    def _on_box_interval_edited(self, variable: int, lower: float, upper: float) -> None:
        """Apply both solution-box bounds of one variable from its range slider.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            Proposed ordered bounds inside the design space.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install the proposed interval. The function has no inputs and no output."""
            bounds = self.domain.solution_box.as_array()
            if (bounds[0, variable], bounds[1, variable]) != (lower, upper):
                bounds[:, variable] = (lower, upper)
                self.domain.set_solution_box(bounds)

        self._apply_user_edit(edit, f"{self._variable_name(variable)} solution box")

    def _on_parameter_edited(self, parameter: int, text: str) -> None:
        """Apply a constant-parameter value typed into a field.

        Parameters
        ----------
        parameter : int
            Zero-based design-parameter index.
        text : str
            Proposed numeric text.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install a changed value. The function has no inputs and no output."""
            value = _parse_number(text)
            if value != self.domain.parameters[parameter].value:
                records = list(self.domain.parameters)
                records[parameter] = replace(records[parameter], value=value)
                self.domain.set_system_parameters(records)

        record = self.domain.parameters[parameter]
        self._apply_user_edit(
            edit,
            f"{rich_text(record.display_name or record.name)} value",
            self.window.parameter_fields[parameter],
        )

    def _on_limit_edited(self, quantity: int, bound: int, text: str) -> None:
        """Apply a quantity-of-interest (QoI) limit typed into a field.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index.
        bound : int
            0 for the lower limit, 1 for the upper limit.
        text : str
            Proposed numeric text. ``Inf`` and ``-Inf`` are valid unbounded limits.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install a changed limit. The function has no inputs and no output."""
            if hasattr(self.domain.evaluator, "evaluate"):
                raise ValueError("measure limits are unavailable for normalized-deficit evaluators")
            value = _parse_number(text)
            records = list(self.domain.quantities_of_interest)
            current = records[quantity]
            if value != (current.lower if bound == 0 else current.upper):
                records[quantity] = (
                    replace(current, lower=value) if bound == 0 else replace(current, upper=value)
                )
                self.domain.set_quantities_of_interest(records)

        self._apply_user_edit(
            edit,
            f"{self._quantity_name(quantity)} {('lower', 'upper')[bound]} limit",
            self.window.limit_fields[quantity][bound],
        )

    def _on_active_toggled(self, quantity: int, active: bool) -> None:
        """Apply the activation checkbox of one quantity of interest (QoI).

        Parameters
        ----------
        quantity : int
            Zero-based QoI index. The checkbox position identifies the record, so equal display
            names stay unambiguous.
        active : bool
            Requested activation.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install the changed flag. The function has no inputs and no output."""
            records = list(self.domain.quantities_of_interest)
            if records[quantity].active != active:
                records[quantity] = replace(records[quantity], active=active)
                self.domain.set_quantities_of_interest(records)

        self._apply_user_edit(edit, f"{self._quantity_name(quantity)} Apply limits")

    def _on_color_edited(self, quantity: int, color: tuple[float, float, float]) -> None:
        """Apply a violation color, and redraw the retained samples without model evaluation.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index.
        color : tuple[float, float, float]
            Red, green, and blue components in the range 0 to 1.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A color changes the display only, so current samples stay current.
        """
        if self._closed:
            return
        if self._active_job is not None:
            self.window.show_domain(self.domain)
            return
        records = list(self.domain.quantities_of_interest)
        records[quantity] = replace(records[quantity], violation_color=color)
        try:
            self._require_source_mode()
            self.domain.set_quantities_of_interest(records)
            self.refresh(evaluate=False)
        except Exception as error:
            self.last_error = error
            self._set_status(
                f"Invalid input for {self._quantity_name(quantity)} violation color: "
                f"{html.escape(str(error))}",
                error=True,
                rich=True,
            )

    def _on_samples_edited(self, text: str) -> None:
        """Apply the Samples per projection field.

        Parameters
        ----------
        text : str
            Proposed positive integer text. Empty text selects the automatic count.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install a changed count. The function has no inputs and no output."""
            try:
                count = int(text) if text.strip() else None
            except ValueError:
                raise ValueError(f"{text.strip()!r} is not a whole number") from None
            if count != self.domain.number_samples_per_plot:
                self.domain.configure(number_samples_per_plot=count)

        self._apply_user_edit(edit, "Samples per projection", self.window.samples_field)

    def _on_update_option_toggled(self, name: str, checked: bool) -> None:
        """Install one choice of the Update Options menu in the domain.

        Parameters
        ----------
        name : str
            Domain option name, such as ``"reuse_unchanged_projections"``.
        checked : bool
            New option value.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The option changes how the next Update Plot computes, not a declared input, so the
        shown projections stay current. During a job the menu is locked; a toggle that still
        arrives is undone, because the job uses a copy of the earlier domain.
        """
        if self._closed:
            return
        if self._active_job is not None:
            self.window.show_domain(self.domain)
            return
        self.domain.configure(**{name: checked})
        text = self.window.update_options[name].text()
        self._set_status(f"{text}: {'on' if checked else 'off'}. The next Update Plot uses it.")

    def _on_save_path_edited(self, text: str) -> None:
        """Store the parent folder of exports. This edit does not change any model input.

        Parameters
        ----------
        text : str
            Folder path. Empty text selects the default folder.

        Returns
        -------
        None
            No return value.
        """
        if not self._closed:
            self.runtime.save_directory = Path(text).expanduser() if text.strip() else None

    def _on_update(self) -> None:
        """Handle Update Plot by starting a projection job.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _on_relabel(self) -> None:
        """Handle Relabel: label the shown samples again without a model run.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The command runs on the controller thread, because a relabel is array arithmetic on
        the retained rows (:meth:`designoptpy.sso.xray.XRaySession.compute_relabeled_projections`).
        It keeps the samples of the last update and labels them for the current limits and
        activation. An edit that a relabel cannot cover, such as a bound or a parameter, leaves
        the plot unchanged and the status says that Update Plot draws new samples.
        """
        if self._active_job is not None or self._closed:
            return
        self.last_error = None
        started = time.perf_counter()
        try:
            self._require_source_mode()
            result = self.runtime.compute_relabeled_projections(rng=self._child_rng())
            self.runtime.commit_result(result)
        except ValueError as error:
            self.last_error = error
            self._set_status(f"No relabel: {error}. Update Plot draws new samples.", warning=True)
            return
        self.refresh(evaluate=False)
        self._set_status(
            f"Plot relabeled in {_duration(time.perf_counter() - started)}: "
            f"{len(result.projections)} projections of the shown samples. No model ran; the "
            "samples and the model evaluation counts are those of the last update. "
            f"{self._inside_box_summary()}"
        )

    def _on_optimize(self) -> None:
        """Handle Optimize by starting an optimization job.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self._start_job(XRayJobKind.OPTIMIZATION)

    def _on_cancel(self) -> None:
        """Handle Cancel by requesting that the active job stops.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        if not self._closed:
            self.cancel_background_job()

    def _on_save(self) -> None:
        """Handle Save: render the images, then write the files on the background worker.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The S key works also while the Save button is disabled. The status then gives the reason
        as a warning, so the user does not need the tooltip of the button to learn it. A write
        error reaches :attr:`last_error` and the status when the job ends; see
        :meth:`_start_save`.
        """
        if self._closed:
            return
        if self._save_reason:
            self._set_status(f"Save is not available: {self._save_reason}", warning=True)
            return
        self._start_save(self.runtime.save_directory)

    def _on_discard(self) -> None:
        """Handle Discard Optimization Result.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        if not self._closed:
            self.discard_optimization()

    def _pair_at(self, axes: Axes | None) -> tuple[int, int] | None:
        """Return the design-variable pair of projection axes.

        Parameters
        ----------
        axes : Axes or None
            Axes under the pointer.

        Returns
        -------
        tuple[int, int] or None
            Zero-based pair, or None for the legend tile and outside every axes.
        """
        return next((pair for pair, item in self.axes.items() if item is axes), None)

    def _boundary_at(self, pair: tuple[int, int], x: float, y: float) -> _Boundary | None:
        """Return the solution bound nearest to the pointer when the pointer can grab it.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based design-variable pair of the projection under the pointer.
        x, y : float
            Pointer position in the data coordinates of the projection.

        Returns
        -------
        _Boundary or None
            Nearest bound, or None when no bound lies within its grab distance.

        Notes
        -----
        The grab distance of a coordinate is ``patch_relative_width`` times its design-space range,
        and at least ``_MINIMUM_GRAB_PIXELS``. The minimum keeps a thin line usable on small axes.
        Distances are divided by the grab distance, so the two axes compare in one measure.
        """
        axes = self.axes[pair]
        x_record, y_record = (self.domain.variables[index] for index in pair)
        x_span, y_span = x_record.upper - x_record.lower, y_record.upper - y_record.lower
        relative = self.domain.patch_relative_width
        grab_x = max(relative * x_span, _MINIMUM_GRAB_PIXELS * x_span / axes.bbox.width)
        grab_y = max(relative * y_span, _MINIMUM_GRAB_PIXELS * y_span / axes.bbox.height)
        candidates = (
            (abs(x - x_record.box_lower) / grab_x, _Boundary(pair[0], True, True)),
            (abs(x - x_record.box_upper) / grab_x, _Boundary(pair[0], False, True)),
            (abs(y - y_record.box_lower) / grab_y, _Boundary(pair[1], True, False)),
            (abs(y - y_record.box_upper) / grab_y, _Boundary(pair[1], False, False)),
        )
        distance, boundary = min(candidates, key=lambda item: item[0])
        return boundary if distance <= 1.0 else None

    def _on_mouse_press(self, event: MouseEvent) -> None:
        """Select a sample on the Inspect tab, and otherwise start dragging a bound.

        A separate tab for selection means that a press near a bound always has one meaning. An
        active job, another mouse button, or a press outside the projection axes is ignored.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            Mouse press with the pressed axes and data coordinates.

        Returns
        -------
        None
            No return value.
        """
        pair = self._pair_at(event.inaxes)
        if (
            self._closed
            or self._active_job is not None
            or pair is None
            or event.button != MouseButton.LEFT
            or event.xdata is None
            or event.ydata is None
        ):
            return
        if self.window.values_tab_active():
            if (
                self.select_nearest(pair, event.xdata, event.ydata) is None
                and not self._selection_available()
            ):
                self._set_status(
                    "Selection unavailable: an input other than a bound changed since the "
                    "shown samples were computed. Press Update Plot first.",
                    warning=True,
                )
            return
        boundary = self._boundary_at(pair, event.xdata, event.ydata)
        if boundary is not None:
            self._active_drag = boundary
            self._drag_axes = event.inaxes
            self._show_drag_lines()

    def _on_mouse_motion(self, event: MouseEvent) -> None:
        """Move the dragged bound, or show which action a press would start.

        The drag converts the pointer position with the axes where the drag started, so a position
        over another projection cannot supply a coordinate of another variable. A lower bound stays
        between the design-space lower bound and the current upper bound. The symmetric rule applies
        to an upper bound. A pointer that leaves the axes therefore moves the bound to its limit.
        Motion does not evaluate the model.

        Parameters
        ----------
        event : MouseEvent
            Mouse-motion event.

        Returns
        -------
        None
            No return value.
        """
        if self._closed:
            return
        boundary, axes = self._active_drag, self._drag_axes
        if boundary is None or axes is None or self._active_job is not None:
            if boundary is not None:
                self._active_drag = self._drag_axes = None
                self._show_drag_lines()
            self._update_cursor(event)
            return

        def edit() -> None:
            """Install the clamped pointer coordinate. The function has no inputs and no output."""
            x, y = axes.transData.inverted().transform((event.x, event.y))
            coordinate = x if boundary.vertical else y
            variable = self.domain.variables[boundary.variable]
            bounds = self.domain.solution_box.as_array()
            row = 0 if boundary.is_lower else 1
            allowed = (
                (variable.lower, variable.box_upper)
                if boundary.is_lower
                else (variable.box_lower, variable.upper)
            )
            value = float(np.clip(coordinate, *allowed))
            if value != bounds[row, boundary.variable]:
                bounds[row, boundary.variable] = value
                self.domain.set_solution_box(bounds)

        side = "lower" if boundary.is_lower else "upper"
        self._apply_user_edit(
            edit, f"{self._variable_name(boundary.variable)} solution-box {side} bound"
        )

    def _update_cursor(self, event: MouseEvent) -> None:
        """Set the pointer shape from the action that a press at the pointer would start.

        Parameters
        ----------
        event : MouseEvent
            Mouse-motion event.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A cross marks sample selection, and a resize arrow marks a bound that can move. This shape
        shows the action before the press, because a bound line is thin.
        """
        pair = self._pair_at(event.inaxes)
        shape = Qt.CursorShape.ArrowCursor
        if (
            pair is not None
            and self._active_job is None
            and event.xdata is not None
            and event.ydata is not None
        ):
            if self.window.values_tab_active():
                shape = Qt.CursorShape.CrossCursor
            else:
                boundary = self._boundary_at(pair, event.xdata, event.ydata)
                if boundary is not None:
                    shape = (
                        Qt.CursorShape.SizeHorCursor
                        if boundary.vertical
                        else Qt.CursorShape.SizeVerCursor
                    )
        if shape != self._cursor_shape:
            self._cursor_shape = shape
            cast(Any, self.figure.canvas).setCursor(shape)

    def _on_mouse_release(self, _event: MouseEvent) -> None:
        """Finish an active drag and leave classifications historical until Update Plot.

        Parameters
        ----------
        _event : MouseEvent
            Unused mouse-release event. The retained projection rows stay unchanged.

        Returns
        -------
        None
            No return value.
        """
        dragged = self._active_drag is not None
        self._active_drag = None
        self._drag_axes = None
        if dragged:
            self._show_drag_lines()

    def _show_drag_lines(self) -> None:
        """Show the full-length lines of the dragged bound, and hide all others.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        While the user drags a bound, its line crosses every projection that shows its variable,
        so the user can read the bound against the samples and the ticks of the whole plot.
        """
        changed: set[Axes] = set()
        for line, boundary in self._boundary_lines.items():
            visible = boundary == self._active_drag
            if line.get_visible() != visible:
                line.set_visible(visible)
                changed.add(cast(Axes, line.axes))
        if changed:
            self._blit_overlays(changed)

    def _freshness(self) -> _Freshness:
        """Capture the current inputs once and compare them with both retained results.

        No explicit inputs.

        Returns
        -------
        _Freshness
            The capture, the projection status, and whether a stored optimization is current.

        Notes
        -----
        Call this method after the last input change of an event. The checks of the event then
        share one capture and one comparison per result. A later event takes a new record, so
        a declared collaborator edit that bypasses the domain setters is seen at the next event.
        """
        current = capture_configuration(self.domain)
        return _Freshness(
            current,
            self.runtime.result_configuration_status("projection", current=current),
            self.runtime.is_current("optimization", current=current),
        )

    def _update_freshness_notice(self, freshness: _Freshness | None = None) -> None:
        """Show whether current inputs changed since the last retained plot update.

        Parameters
        ----------
        freshness : _Freshness or None, default=None
            Freshness of the current event from :meth:`_freshness`. None computes it.

        Returns
        -------
        None
            No return value. The method reads the session's projection configuration evidence
            and updates the persistent text above the projections. An unchanged opaque model
            remains unverifiable because its hidden inputs cannot be inspected. While a job
            runs, the notice states what the job does, because Update Plot is then disabled.

        Notes
        -----
        The notice has four colors. Green means that the plot shows the current inputs. Amber
        means that the inputs changed, so the samples describe earlier inputs. Blue means that a
        job runs. Gray means that no samples exist or their inputs cannot be compared. The
        method also marks each bound field that differs from the bounds of the shown samples,
        offers Revert Box for such a difference, and enables Save only when a save can succeed.
        """
        messages = self._notice_messages()
        job = self._active_job
        changed = self._changed_bounds()
        self.window.show_changed_bounds(changed)
        if job is not None:
            if job.kind is XRayJobKind.OPTIMIZATION:
                key = "optimizing"
            elif job.kind is XRayJobKind.EXPORT:
                key = "saving"
            else:
                key = "updating"
            self.window.show_freshness(*messages[key])
            self._update_save_state(freshness)
            return
        if freshness is None:
            freshness = self._freshness()
        status = freshness.projection
        tooltip = ""
        if not status["producing_inputs_available"]:
            key = "empty"
        elif status["inputs_changed"]:
            key = "changed"
            tooltip = (
                "The plots show the samples of the earlier inputs, and Save needs an updated plot. "
                "The ↶ button beside a changed row reverts that row; Revert Box reverts every "
                "bound."
            )
        elif not status["inputs_match"]:
            key = "unchecked"
        elif status["provenance_verifiable"]:
            key = "current"
        else:
            key = "current_opaque"
        self.window.show_freshness(
            *messages[key], revert=any(any(flags) for flags in changed), tooltip=tooltip
        )
        self._update_save_state(freshness)

    def _notice_messages(self) -> dict[str, tuple[str, str]]:
        """Return every text of the notice above the projections, with its color state.

        No explicit inputs.

        Returns
        -------
        dict[str, tuple[str, str]]
            Text and state (``current``, ``changed``, ``running``, or ``neutral``) for each
            situation. The texts are short, so the notice usually needs one line.

        Notes
        -----
        The window keeps the notice at the height of the longest of these texts, so the
        projections do not move when the state changes.
        """
        stored = self._stored_source
        evaluate = "select and label the stored rows" if stored else "evaluate the new inputs"
        first = "select and label the stored rows" if stored else "evaluate the inputs"
        updating = (
            "Selecting and labeling the stored rows. The projections show the previous result "
            "until the update ends."
            if stored
            else "Updating the projections. They show the previous result until the update ends."
        )
        unchanged = "Inputs unchanged since the last plot update."
        return {
            "optimizing": (
                "Optimizing. The projections show the previous result until the update after the "
                "optimization ends.",
                "running",
            ),
            "updating": (updating, "running"),
            "saving": (
                "Saving the shown projections. The controls unlock when the files are written.",
                "running",
            ),
            "empty": (f"No samples are shown. Press Update Plot to {first}.", "neutral"),
            "changed": (
                f"Inputs changed since the last plot update. Press Update Plot to {evaluate}.",
                "changed",
            ),
            "unchecked": (
                "Inputs of the last plot update cannot be checked. Press Update Plot.",
                "neutral",
            ),
            "current": (unchanged, "current"),
            "current_opaque": (
                f"{unchanged} Hidden changes inside the model code cannot be detected.",
                "current",
            ),
        }

    def _changed_bounds(self) -> list[tuple[bool, bool, bool, bool]]:
        """Return, for each variable, which bounds differ from those of the shown samples.

        No explicit inputs.

        Returns
        -------
        list of tuple of bool
            For each variable: the design-space lower and upper bounds, then the solution-box
            lower and upper bounds. Without shown samples, every flag is False.

        Notes
        -----
        Every retained projection holds the design space and the solution box of its samples,
        and one plot update draws all projections with one box, so the first one suffices.
        """
        projections = self.runtime.projections
        if not projections:
            return [(False, False, False, False)] * len(self.domain.variables)
        space, box = projections[0].design_space, projections[0].solution_box
        return [
            (
                bool(variable.lower != space.lower[index]),
                bool(variable.upper != space.upper[index]),
                bool(variable.box_lower != box.lower[index]),
                bool(variable.box_upper != box.upper[index]),
            )
            for index, variable in enumerate(self.domain.variables)
        ]

    def _update_save_state(self, freshness: _Freshness | None = None) -> None:
        """Enable Save only when a save can succeed, and state the reason otherwise.

        Parameters
        ----------
        freshness : _Freshness or None, default=None
            Freshness of the current event from :meth:`_freshness`, when the caller already
            computed it. None computes it when the decision needs it.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A save requires the conditions that :meth:`save` checks: no running job, shown samples
        whose inputs match the current inputs, a figure that shows them, and a current
        optimization result if one is stored. The S key then reports the same reason in the
        status; see :meth:`_on_save`.
        """
        if self._closed:
            return
        if freshness is None:
            freshness = self._freshness()
        if self._active_job is not None:
            available, reason = False, "a background job is running."
        elif not self.runtime.projections or not freshness.projection["inputs_match"]:
            available, reason = (
                False,
                "the plot does not show the current inputs. Press Update Plot.",
            )
        elif not self._figure_shows_retained_projections():
            available, reason = False, "the figure is not drawn completely yet."
        elif self.runtime.optimization_result is not None and not freshness.optimization_current:
            available = False
            reason = "the optimization result is out of date. Discard it or optimize again."
        else:
            available, reason = True, ""
        self._save_reason = reason
        self.window.set_save_available(available, reason)

    def _set_status(
        self,
        message: str,
        *,
        error: bool = False,
        warning: bool = False,
        rich: bool = False,
        detail: str = "",
    ) -> None:
        """Show the last outcome, using red for errors and dark orange for warnings.

        ``message`` replaces the status text. An error takes precedence over a warning.
        Neither outcome opens a dialog, so hidden and visible windows report the same way.

        Parameters
        ----------
        message : str
            Replacement status text.
        error : bool, optional
            True adds an Error prefix and uses red text.
        warning : bool, optional
            True adds a Warning prefix and uses dark orange text when error is False.
        rich : bool, optional
            True when ``message`` and ``detail`` are Qt rich text, for example with rendered
            subscripts in a variable name. The caller then escapes every other part of the text.
        detail : str, optional
            Second part in the normal text color, on its own line, such as the plot outcome
            after an optimization warning.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        While a field keeps the mark of a rejected entry, every message ends with a line that
        names the field and the value that it keeps. A later message therefore never leaves the
        mark without an explanation on screen.
        """

        if self._rejected_note:
            if not rich:
                message, detail, rich = html.escape(message), html.escape(detail), True
            detail = f"{detail}<br>{self._rejected_note}" if detail else self._rejected_note
        prefix = "Error: " if error else "Warning: " if warning else ""
        color = ERROR_COLOR if error else WARNING_COLOR if warning else None
        self.window.show_status(prefix + message, color, rich=rich, detail=detail)


def create_xray_gui(
    domain_configuration: XRayDomain,
    gui_runtime_state: XRaySession | None = None,
    *,
    show: bool = True,
    block: bool | None = None,
    rng: np.random.Generator | int | None = None,
    synchronous_initial: bool | None = None,
    render_policy: XRayRenderPolicy | None = None,
    initial_evaluation: bool = True,
) -> XRayController:
    """Create a validated Box X-Ray graphical user interface (GUI) controller.

    The function builds the window and its figure. It then computes initial projections
    synchronously or submits a background job. Synchronous work completes before return;
    asynchronous work completes later through worker messages. The default follows ``show``: visible
    windows start work asynchronously; undisplayed windows complete it before returning. Domain
    validation prevents the controller from using invalid model or box configuration. The controller
    creates and closes its window.

    Parameters
    ----------
    domain_configuration : XRayDomain
        Design variables, quantities of interest, mapping, solution box, and
        visualization options for the session.
    gui_runtime_state : XRaySession, optional
        Existing session to reuse. If omitted, a new session is constructed for
        ``domain_configuration``. A caller-supplied session is rebound to the supplied
        domain before controller construction.
    show : bool, default=True
        Display the figure while initial work runs. Pass false for tests, rendering without a
        display, or embedding in another application.
    block : bool or None, default=None
        Blocking behavior forwarded to :meth:`XRayController.show` when ``show`` is true.
    rng : numpy.random.Generator | int | None, default=None
        Source of the child seeds of projection sampling and optimization. It is a Generator,
        a nonnegative integer seed, or None for a fresh generator. A seed is an integer that
        sets the initial state of a random generator. The controller converts ``rng`` with
        ``numpy.random.default_rng``. Each model computation, synchronous or in the
        background, draws one child seed from it. One seed therefore gives the same samples
        on both paths.
    synchronous_initial : bool or None, default=None
        Complete initial evaluation before returning when true. False submits it in the
        background. None selects false for ``show=True`` and true for ``show=False``. Inspect
        ``ready``, ``active_job`` and ``last_error``; asynchronous callers without a display
        apply queue messages with ``poll_jobs``.
    render_policy : XRayRenderPolicy or None, default=None
        Panel sizes and the window and export resolutions in dots per inch (DPI). ``None``
        uses the default policy. The size and resolution check runs before a canvas is
        created or exported; no panel or raster-memory limit applies.
    initial_evaluation : bool, default=True
        Evaluate the projections of the first view during construction. False builds the
        window without samples and submits no job, so ``synchronous_initial`` has no effect.
        A caller that optimizes or evaluates next then saves one projection evaluation and
        one figure draw of samples, whose result it would replace. The skipped evaluation
        still draws its child seed from ``rng``, so a seeded optimization and the projections
        after it are the same with and without the skip.

    Returns
    -------
    XRayController
        Controller with its window initialized; initial evidence
        is ready after synchronous work or a successful queued result is committed.

    Raises
    ------
    TypeError
        If ``domain_configuration`` is not :class:`XRayDomain` or
        ``gui_runtime_state`` is neither :class:`XRaySession` nor ``None``.
    ValueError
        If the domain has no design variables or contains invalid state.
    RuntimeError
        If the worker of an earlier controller of ``gui_runtime_state`` still runs the
        model. Cancel that job and wait until it returns, then create the controller.
    """

    if not isinstance(domain_configuration, XRayDomain):
        raise TypeError("domain_configuration must be XRayDomain")
    runtime = XRaySession(domain_configuration) if gui_runtime_state is None else gui_runtime_state
    if not isinstance(runtime, XRaySession):
        raise TypeError("gui_runtime_state must be XRaySession or None")
    controller = XRayController(
        domain_configuration,
        runtime,
        rng,
        synchronous_initial=not show if synchronous_initial is None else synchronous_initial,
        render_policy=XRayRenderPolicy() if render_policy is None else render_policy,
        initial_evaluation=initial_evaluation,
    )
    if show:
        controller.show(block=block)
    return controller


def main(argv: Sequence[str] | None = None) -> int:
    """Read a workbook, bind an optional evaluator, and open the Box X-Ray window.

    The function configures variables and requirements with
    :func:`~designoptpy.sso.xray.parse_xray_workbook`. Stored-data workbooks need no evaluator.
    Otherwise it imports the evaluator selected by ``--evaluator`` from the running
    environment. A seed sets the initial random-generator state; reusing it reproduces
    sampling for unchanged inputs. Unless ``--seed`` is supplied, the function creates an
    unseeded projection generator.

    Parameters
    ----------
    argv : Sequence[str], optional
        Ordered command-line argument strings without the program name. ``sys.argv[1:]`` is
        parsed when omitted.

    Returns
    -------
    int
        Process exit status; zero once the interactive window is closed.

    Raises
    ------
    SystemExit
        If argument parsing displays help or rejects invalid command-line arguments.
    ImportError
        If the selected evaluator module cannot be imported.
    ValueError
        If the evaluator reference, workbook configuration, or rendering plan is invalid.
    OSError
        If the workbook cannot be read.

    Notes
    -----
    Use a trusted evaluator module. Importing the selected target executes Python with the
    process's permissions. Close the controller in finally so ordinary closure or an error
    releases its window ownership. Worker threads cannot forcibly stop arbitrary model functions.
    """

    parser = argparse.ArgumentParser(
        prog="designoptpy-xray",
        description="Open the interactive Box X-Ray window for a workbook-configured problem.",
    )
    parser.add_argument(
        "workbook",
        help="Path to the Box X-Ray .xlsx or .ods workbook and optional stored rows.",
    )
    parser.add_argument(
        "--evaluator",
        metavar="MODULE:ATTRIBUTE",
        help="Evaluator import reference; omit when the workbook contains stored samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the projection generator; omitted draws a fresh unseeded generator.",
    )
    arguments = parser.parse_args(argv)
    evaluator = None if arguments.evaluator is None else _import_evaluator(arguments.evaluator)
    domain, session = parse_xray_workbook(arguments.workbook, evaluator=evaluator)
    if domain.evaluator is None and domain.sample_data is None:
        parser.error("--evaluator is required when the workbook has no Stored Samples sheet")
    controller = create_xray_gui(
        domain,
        session,
        show=False,
        rng=arguments.seed,
        synchronous_initial=False,
    )
    try:
        controller.show(block=True)
    finally:
        controller.close(wait=False)
    return 0


_MATH_TEXT_PARSER = MathTextParser("path")


def _duration(seconds: float) -> str:
    """Return a duration with two significant digits below one second.

    Parameters
    ----------
    seconds : float
        Nonnegative duration.

    Returns
    -------
    str
        Text such as ``0.043 s`` or ``4.1 s``. A fast step then does not read as ``0.0 s``.
    """
    return f"{seconds:.2g} s" if seconds < 1.0 else f"{seconds:.1f} s"


def _parse_number(text: str) -> float:
    """Convert field text to a number, with a message that a user can act on.

    Parameters
    ----------
    text : str
        Field text. Python's ``float`` rules apply, so ``Inf``, ``-Inf``, and exponents such as
        ``1e6`` are accepted.

    Returns
    -------
    float
        Converted number. Callers apply their own finiteness rules.

    Raises
    ------
    ValueError
        If the text is not a number. The message quotes the text, for example
        ``'abc' is not a number``.
    """
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{text.strip()!r} is not a number") from None


def _class_style(
    defaults: Mapping[str, object], configured: Mapping[str, object]
) -> dict[str, Any]:
    """Merge the plot options of a domain over the window style of one sample class.

    Parameters
    ----------
    defaults : Mapping[str, object]
        Window style of the class, as ``Axes.scatter`` keywords, such as ``_VALID_STYLE``.
    configured : Mapping[str, object]
        Plot options of the domain for the class. Each key replaces the default key.

    Returns
    -------
    dict[str, Any]
        ``Axes.scatter`` keywords. A configured face color (``facecolors`` or an alias) removes
        the default face color, a configured edge color (``edgecolors`` or an alias) removes the
        default edge color, and ``c`` or ``color`` removes both, so a configured color applies
        alone. A blue ``edgecolors`` on the open infeasible ring therefore gives a blue ring.
        A configured line width key, such as ``lw``, removes the default line widths. A
        configured line marker, such as ``x``, turns an open default (no face color) into the
        marker color, because Matplotlib draws a line marker with its face color. The marker
        color is then the configured edge color, or else the default edge color.

    Notes
    -----
    Matplotlib rejects ``c`` together with ``color``, and ``linewidth`` together with
    ``linewidths``, and it ignores ``facecolors`` when ``c`` is given. A default next to a
    configured alias could therefore raise an error or hide the configured value.
    """
    style = dict(defaults)
    keys = set(configured)
    # "c" and "color" set the fill and the edge; the other keys set one of them.
    replaced: frozenset[str] = frozenset()
    if keys & _FACE_COLOR_KEYS:
        replaced |= _FACE_COLOR_KEYS
    if keys & ({"c", "color"} | _EDGE_COLOR_KEYS):
        replaced |= _EDGE_COLOR_KEYS
    if keys & {"c", "color"}:
        replaced |= _FACE_COLOR_KEYS
    style = {key: value for key, value in style.items() if key not in replaced}
    if _LINE_WIDTH_KEYS & keys:
        style = {key: value for key, value in style.items() if key not in _LINE_WIDTH_KEYS}
    line_marker = "marker" in keys and not MarkerStyle(cast(Any, configured["marker"])).is_filled()
    if line_marker and style.get("facecolors") == "none":
        # A line marker, such as x, takes its color from the face color, so an open face would
        # hide it. The edge color becomes the marker color: a configured one, or the default.
        edges = [configured[key] for key in ("edgecolors", "edgecolor", "ec") if key in configured]
        style["c"] = edges[0] if edges else style.pop("edgecolors")
        style.pop("edgecolors", None)
        del style["facecolors"]
    return {**style, **configured}


def _cell_index(edges: np.ndarray, values: np.ndarray, box_upper: float) -> np.ndarray:
    """Return the cell of each value, with a value on the upper box bound inside the box.

    Parameters
    ----------
    edges : numpy.ndarray
        Increasing cell edges, with the box bounds among them (see :func:`_cell_edges`).
    values : numpy.ndarray
        Coordinates inside ``[edges[0], edges[-1]]``.
    box_upper : float
        Upper bound of the box on this axis, one of the edges.

    Returns
    -------
    numpy.ndarray of int
        Zero-based cell index of each value. A cell holds its lower edge. A value on the upper
        box bound counts in the cell below it, inside the box, as the box counts of the titles
        do (bounds included); a value on the upper end of the interval counts in the last cell.
    """
    cells = len(edges) - 1
    index = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, cells - 1)
    bound = int(np.searchsorted(edges, box_upper, side="left"))
    return np.where((values == box_upper) & (bound > 0), bound - 1, index)


def _cell_edges(
    lower: float,
    upper: float,
    box_lower: float,
    box_upper: float,
    count: int,
    box_cells: int = _BOX_CELLS,
) -> np.ndarray:
    """Return cell edges over a design-space interval with the box bounds among the edges.

    Parameters
    ----------
    lower, upper : float
        Finite design-space bounds with ``lower < upper``.
    box_lower, box_upper : float
        Box bounds inside ``[lower, upper]``.
    count : int
        Positive number of cells that the whole interval should have, about.
    box_cells : int, default=_BOX_CELLS
        Smallest number of cells across the box; 1 sets no minimum.

    Returns
    -------
    numpy.ndarray
        Increasing edges from ``lower`` to ``upper``. The three parts below, inside, and above
        the box each get equal cells, at least one for a part of positive length, so no cell
        straddles a box bound. The cells outside the box have about the width of the interval
        divided by ``count``. The cells inside the box have that width, or a smaller one, so the
        box holds at least ``box_cells`` cells; a narrow box therefore does not refine the whole
        interval.
    """
    width = (float(upper) - float(lower)) / count
    box_length = float(box_upper) - float(box_lower)
    # At least box_cells cells across the box; the cells outside keep the plain width.
    inner = min(width, box_length / max(box_cells, 1)) if box_length > 0.0 else width
    edges = [float(lower)]
    for start, stop, step in (
        (lower, box_lower, width),
        (box_lower, box_upper, inner),
        (box_upper, upper, width),
    ):
        length = float(stop) - float(start)
        if length <= 0.0:
            continue
        cells = max(round(length / step), 1)
        edges.extend(np.linspace(float(start), float(stop), cells + 1)[1:].tolist())
    return np.asarray(edges)


def _compact_title(title: str) -> str:
    """Return a projection title with the short prefix ``Solid:`` for a narrow tile.

    Parameters
    ----------
    title : str
        Full title, such as ``Solid box: 57 of 256 good (22 %)``.

    Returns
    -------
    str
        The title with ``Solid:`` in place of ``Solid box:``, so it keeps its scope; another
        title unchanged.
    """
    if title.startswith(_TITLE_PREFIX):
        return "Solid: " + title.removeprefix(_TITLE_PREFIX)
    return title


def _draw_cell_crosses(axes: Axes, corners: np.ndarray, alpha: float) -> None:
    """Draw one small cross of a fixed size at the center of each given cell.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Projection axes.
    corners : numpy.ndarray
        Corners of the cells, shape ``(cells, 4, 2)``, in data coordinates.
    alpha : float
        Opacity of the crosses, from 0 to 1.

    Returns
    -------
    None
        No return value. Each cross is ``_CROSS_SIZE`` points wide, or half its cell when the
        cell is smaller, so a large cell does not get a large cross that reads as crossed out.
    """
    if not len(corners):
        return
    middle = (corners.min(axis=1) + corners.max(axis=1)) / 2.0
    # The width of one cell in points, from the data width and the axes width.
    span = float(corners[0, :, 0].max() - corners[0, :, 0].min())
    x_low, x_high = axes.get_xlim()
    width_points = axes.get_window_extent().width * 72.0 / float(axes.figure.dpi)
    cell_points = span / max(x_high - x_low, 1e-12) * width_points
    axes.plot(
        middle[:, 0],
        middle[:, 1],
        linestyle="none",
        marker="x",
        markersize=min(_CROSS_SIZE, 0.5 * cell_points),
        markeredgewidth=0.8,
        color=_MIXED_COLOR,
        alpha=alpha,
        zorder=1.55,
        label="_share",
    )


def _blend_over(
    color: str, background: tuple[float, float, float], opacity: float
) -> tuple[float, float, float]:
    """Return a color mixed with a background color, as a translucent mark on it looks.

    Parameters
    ----------
    color : str
        Matplotlib color of the mark.
    background : tuple of float
        Red, green, and blue of the background in ``[0, 1]``.
    opacity : float
        Opacity of the mark in ``[0, 1]``.

    Returns
    -------
    tuple of float
        Red, green, and blue in ``[0, 1]``.
    """
    mixed = opacity * np.asarray(to_rgba(color)[:3]) + (1.0 - opacity) * np.asarray(background)
    return (float(mixed[0]), float(mixed[1]), float(mixed[2]))


def _blend_with_white(color: str, opacity: float) -> tuple[float, float, float]:
    """Return a color mixed with white, as a translucent mark on a white background looks.

    Parameters
    ----------
    color : str
        Matplotlib color.
    opacity : float
        Opacity in ``[0, 1]``; 1 keeps the color, 0 gives white.

    Returns
    -------
    tuple of float
        Red, green, and blue in ``[0, 1]``.
    """
    mixed = opacity * np.asarray(to_rgba(color)[:3]) + (1.0 - opacity)
    return (float(mixed[0]), float(mixed[1]), float(mixed[2]))


def _share_text(part: int, whole: int) -> str:
    """Return a percent share that never rounds a partial share to 0 or 100 %.

    Parameters
    ----------
    part, whole : int
        Counts with ``0 <= part <= whole`` and ``whole > 0``.

    Returns
    -------
    str
        Text such as ``25 %``: whole percents from 1 to 99 %, rounded to the nearest. Up to
        0.5 %, one decimal rounded up, such as ``0.4 %``; from 99.5 %, one decimal rounded
        down, such as ``99.6 %``. Only an empty or a complete count reads 0 or 100 %.

    Notes
    -----
    A title that reads 100 % for 243 of 245 good samples would hide the bad ones. Near the two
    ends the text therefore keeps one decimal and rounds away from the end. The text uses no
    ``<`` or ``>`` sign: the Computer Modern text font draws other glyphs in their places.
    """
    if part == whole:
        return "100 %"
    if part == 0:
        return "0 %"
    share = 100.0 * part / whole
    if share <= 0.5:
        return f"{ceil(share * 10.0) / 10.0:.1f} %"
    if share >= 99.5:
        return f"{min(floor(share * 10.0) / 10.0, 99.9):.1f} %"
    return f"{share:.0f} %"


def _box_counts(projection: ProjectionPanel) -> tuple[int, int, bool]:
    """Count the samples of one projection inside its solution box, and the accepted ones.

    Parameters
    ----------
    projection : ProjectionEvaluation or StoredProjectionEvaluation
        Retained projection with its samples, classes, and the box that drew them.

    Returns
    -------
    tuple[int, int, bool]
        The number of samples inside the box, the number of those that are good, physically
        feasible, and not model rejected, and whether the projection has physical feasibility
        requirements. The last value selects the class word: valid with such requirements,
        good without them.

    Notes
    -----
    A sample lies inside the box when its two plotted coordinates lie inside the box, bounds
    included. Its other coordinates lie inside the box already, because they were sampled
    there, or, for stored data, because the projection shows only such rows. The count is a
    sampled estimate: it is evidence, not a proof that every design in the box is good.
    """
    x, y = projection.dimensions
    sample_x, sample_y = (0, 1) if projection.samples_are_projected else (x, y)
    box = projection.solution_box
    points = projection.samples
    inside = (
        (points[:, sample_x] >= box.lower[x])
        & (points[:, sample_x] <= box.upper[x])
        & (points[:, sample_y] >= box.lower[y])
        & (points[:, sample_y] <= box.upper[y])
    )
    rejected = (
        np.zeros(len(points), dtype=bool)
        if projection.model_rejected is None
        else projection.model_rejected
    )
    accepted = projection.is_good & projection.is_feasible & ~rejected
    required = projection.physical_feasibility_required
    if required is None:
        deficit = projection.physical_feasibility_deficit
        required = deficit is None or deficit.shape[1] > 0
    return (
        int(np.count_nonzero(inside)),
        int(np.count_nonzero(inside & accepted)),
        bool(required),
    )


def _lift_inside_box(
    axes: Axes,
    collection: PathCollection,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    scale: float = 1.0,
) -> None:
    """Move the markers of one class that lie inside the box into a collection on top.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Projection axes that hold the collection.
    collection : matplotlib.collections.PathCollection
        Scatter collection of one class that is not valid (good), with its final style.
    x_bounds, y_bounds : tuple[float, float]
        Lower and upper bounds of the box of the shown samples on the two plotted axes.
    scale : float, default=1.0
        Marker factor that the collection uses now; the lifted markers take the normal area
        times ``_LIFTED_SIZE`` whatever this factor.

    Returns
    -------
    None
        No return value. The collection keeps the markers outside the box, and the axes
        receive one new collection, with the same style, label, and identifier, that holds the
        markers inside the box at ``_LIFTED_ZORDER``. Nothing changes without such markers.

    Notes
    -----
    Interleaved layers show each class about in proportion to its count, so a single bad
    sample inside a box of good samples can lie under a later layer of good markers. The title
    then counts a bad sample that a reader cannot find. Inside the box, bad markers therefore
    lie above all good markers and above the box outlines, so a failure on a box edge stays
    visible; the caller lifts only a few markers. Inside the box a bad class can then
    look more frequent than it is; this is the safe side, because a box that holds bad designs
    must not look good. A class with a property per sample, such as configured sizes or mapped
    colors, or with a configured drawing order (``zorder``), stays in one piece.
    """
    offsets = np.asarray(collection.get_offsets())
    if not len(offsets) or collection.get_array() is not None:
        return
    if any(
        len(np.atleast_1d(values)) > 1
        for values in (
            collection.get_sizes(),
            np.atleast_2d(collection.get_facecolor()),
            np.atleast_2d(collection.get_edgecolor()),
            np.atleast_1d(collection.get_linewidth()),
        )
    ):
        return
    inside = (
        (offsets[:, 0] >= x_bounds[0])
        & (offsets[:, 0] <= x_bounds[1])
        & (offsets[:, 1] >= y_bounds[0])
        & (offsets[:, 1] <= y_bounds[1])
    )
    if not inside.any():
        return
    collection.set_offsets(offsets[~inside])
    lifted = PathCollection(
        collection.get_paths(),
        # A lifted marker is larger, so a single failure in a clean box is easy to find.
        # The normal area times _LIFTED_SIZE, whatever the marker size choice, so a single
        # failure stays easy to find among smaller markers.
        sizes=np.asarray(collection.get_sizes()) / max(scale, 1e-12) * _LIFTED_SIZE,
        offsets=offsets[inside],
        offset_transform=collection.get_offset_transform(),
    )
    lifted.update_from(collection)
    # A thicker dark edge separates the lifted mark from the markers and the box line around it.
    lifted.set_linewidth(_LIFTED_EDGE_WIDTH)
    lifted.set_rasterized(collection.get_rasterized())
    lifted.set_zorder(_LIFTED_ZORDER)
    lifted.set_gid(collection.get_gid())
    axes.add_collection(lifted, autolim=False)


def _scale_markers(collection: PathCollection, factor: float) -> None:
    """Scale the marker areas and the edge widths of one scatter collection.

    Parameters
    ----------
    collection : matplotlib.collections.PathCollection
        Scatter collection of one sample class.
    factor : float
        Positive factor on the marker areas.

    Returns
    -------
    None
        No return value. The collection changes in place.

    Notes
    -----
    The edge widths take the same factor. A smaller factor is a denser projection, where the
    markers touch; thinner dark edges then cover less of the fill colors, so a crowded region
    keeps about the colors of the legend. A larger factor gives thicker edges for large markers.
    """
    collection.set_sizes(np.asarray(collection.get_sizes()) * factor)
    collection.set_linewidth((np.asarray(collection.get_linewidth()) * factor).tolist())


def _interleave_layers(axes: Axes, collection: PathCollection, layers: int) -> None:
    """Split a sample class into layers that interleave with the layers of the other classes.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Projection axes that hold the collection.
    collection : matplotlib.collections.PathCollection
        Scatter collection of one sample class, with its final style and drawing order
        (``zorder``) between 1 and 2.
    layers : int
        Positive number of layers of the projection, the same for every class. One keeps the
        class in one piece.

    Returns
    -------
    None
        No return value. The collection keeps its first layer, and the axes receive one new
        collection, with the same style, label, and identifier, for each further layer.

    Notes
    -----
    Markers drawn later cover markers drawn earlier. If each class were drawn in one piece, the
    class drawn last would cover a crowded region, and it would look more frequent than it is.
    The function therefore deals the rows of the class to ``k = layers`` layers, row ``i`` to
    layer ``i mod k``. The caller chooses ``k`` from the samples of the whole projection, at most
    ``_DRAW_LAYERS`` and with at least ``_LAYER_SAMPLES`` samples per layer, so every class of
    a projection has the same layers, and a rare class is spread over them like a frequent one.
    Layer ``j`` of every class lies above layer ``j - 1`` of every class, and the class order
    holds only inside one layer. Every layer lies below the box outlines and the selection
    ring, so the boxes stay visible on any number of samples. The top layer then holds about
    the same fraction of each class, so the visible area of a class follows its sample count.
    The rows are dealt by their index, so a redraw gives the same picture and draws no random
    numbers.

    A copied layer takes the style, the label, and the identifier of the class, so the legend,
    the selection, and the marker size choice treat it as part of the class. A class with a
    property per sample, such as configured sizes or mapped colors, stays in one piece, and
    the caller keeps a class with a configured drawing order (``zorder``) in one piece.
    """
    offsets = np.asarray(collection.get_offsets())
    # Every layer lies between 1 and 1.9, below the box outlines at 2. The class order, from 1 to
    # 1.4, shrinks to a fifth of one layer step, so it holds only inside one layer.
    step = 0.9 / layers
    collection.set_zorder(1.0 + 0.5 * step * (collection.get_zorder() - 1.0))
    # A property with one value per sample, such as configured sizes or mapped colors, would
    # need the same split as the coordinates. Such a class stays in one piece.
    per_sample = collection.get_array() is not None or any(
        len(np.atleast_1d(values)) > 1
        for values in (
            collection.get_sizes(),
            np.atleast_2d(collection.get_facecolor()),
            np.atleast_2d(collection.get_edgecolor()),
            np.atleast_1d(collection.get_linewidth()),
        )
    )
    if layers < 2 or per_sample:
        return
    collection.set_offsets(offsets[0::layers])
    for layer in range(1, min(layers, len(offsets))):
        copy = PathCollection(
            collection.get_paths(),
            sizes=collection.get_sizes(),
            offsets=offsets[layer::layers],
            offset_transform=collection.get_offset_transform(),
        )
        # The copy takes the colors, the widths, the transform, the clipping, and the label of
        # the class. Scatter markers are sized in points, so the transform matters.
        copy.update_from(collection)
        copy.set_rasterized(collection.get_rasterized())
        copy.set_zorder(collection.get_zorder() + step * layer)
        copy.set_gid(collection.get_gid())
        axes.add_collection(copy, autolim=False)


def _even_legend_markers(legend: Legend | None) -> None:
    """Give every sample-class marker of a legend one readable area.

    Parameters
    ----------
    legend : matplotlib.legend.Legend or None
        Export legend, or None when the figure has no legend.

    Returns
    -------
    None
        No return value. The markers of the legend change in place.

    Notes
    -----
    A legend copies the marker areas of its scatter collections. The marker size choice of the
    window shrinks these areas for a dense projection, so a cross in the legend would shrink to
    a dot that no reader can match with a class. The legend therefore shows each class at
    ``_LEGEND_MARKER_AREA`` times the square of its marker scale, so the markers grow with the
    legend font and have equal areas.
    """
    if legend is None:
        return
    area = _LEGEND_MARKER_AREA * float(legend.markerscale) ** 2
    for handle in legend.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_sizes([area])


def _plot_style() -> AbstractContextManager[None]:
    """Return the Matplotlib settings context in which the window creates its plot artists.

    No inputs.

    Returns
    -------
    contextlib.AbstractContextManager[None]
        ``matplotlib.rc_context`` with :func:`designoptpy.core.plotting.style.figure_style`.

    Notes
    -----
    An artist reads the font and the math font when it is created, so every text that the
    window creates inside this context uses Computer Modern, as the other DesignOptPy figures
    do. The context sets no layout engine: the window places its axes itself, and the figure
    exists before the first context. The explicit font sizes of the window stay.
    """
    return cast(AbstractContextManager[None], mpl.rc_context(cast(Any, figure_style())))


def _legend_icon(handle: object) -> QPixmap:
    """Draw the icon of one legend entry from its Matplotlib handle.

    Parameters
    ----------
    handle : object
        Scatter collection, line, or patch of the legend, or a tuple of them for a combined
        mark.

    Returns
    -------
    QPixmap
        Marker icon for a sample class or a ring, line icon for a box outline, rectangle icon
        for an area, and the icons of its parts on top of each other for a tuple, with a later
        marker drawn smaller, so it shows inside the first. A tuple of a marker and an area
        shows the two icons side by side. Other
        handles give an empty icon.

    Notes
    -----
    The icons use the renderer of the Quantities and Inspect pages, so a class marker has one
    look everywhere in the window.
    """
    if isinstance(handle, tuple) and any(isinstance(part, Patch) for part in handle):
        # A marker and an area side by side: the class in the projections and on the diagonal.
        icon = QPixmap(44, 16)
        icon.fill(Qt.GlobalColor.transparent)
        painter = QPainter(icon)
        for index, part in enumerate(handle):
            painter.drawPixmap(22 * index, 0, _legend_icon(part))
        painter.end()
        return icon
    if isinstance(handle, tuple):
        # A combined mark: the icons of its parts, drawn on top of each other. A marker after the
        # first is drawn at 9 of 16 pixels, so the ring of the first shows around it.
        icon = QPixmap(22, 16)
        icon.fill(Qt.GlobalColor.transparent)
        painter = QPainter(icon)
        for index, part in enumerate(handle):
            marker = _collection_marker(part) if isinstance(part, Collection) else None
            if index and marker is not None:
                painter.drawPixmap(0, 4, marker_icon(*marker, size=9, width=22))
            else:
                painter.drawPixmap(0, 0, _legend_icon(part))
        painter.end()
        return icon
    if isinstance(handle, Collection):
        marker = _collection_marker(handle)
        if marker is not None:
            return marker_icon(*marker, size=16, width=22)
    if isinstance(handle, Line2D):
        if str(handle.get_linestyle()) in ("None", "none", "", " ") and str(
            handle.get_marker()
        ) in ("None", "none", "", " "):
            # A heading or a note: text without a mark.
            return QPixmap(0, 16)
        if str(handle.get_linestyle()) in ("None", "none", "", " "):
            style = MarkerStyle(cast(Any, handle.get_marker()))
            path = style.get_path().transformed(style.get_transform())
            filled = str(handle.get_markerfacecolor()) not in ("none", "None")
            return marker_icon(path, to_hex(handle.get_markeredgecolor()), filled, 16, 22)
        gap = cast(Any, handle).get_gapcolor()
        return line_icon(
            to_hex(handle.get_color()),
            float(handle.get_linewidth()),
            dashed=str(handle.get_linestyle()) not in ("-", "solid"),
            gap=None if gap is None else to_hex(gap),
        )
    if isinstance(handle, Patch):
        hatch = handle.get_hatch() or ""
        # A hatched share draws no outline; its hatch takes the edge color. An area without a
        # visible edge, such as a share shade, takes its own fill color as the border.
        edge = handle.get_edgecolor()
        if to_rgba(edge)[3] == 0:
            edge = handle.get_facecolor()
        elif not (handle.get_linewidth() > 0 or hatch):
            edge = "#bbbbbb"
        # A translucent area, such as a pale hatch, is mixed with the white legend background,
        # so the icon shows the contrast that the figure shows.
        opacity = handle.get_alpha()
        if opacity is not None and opacity < 1.0:
            mixed = opacity * np.asarray(to_rgba(edge)[:3]) + (1.0 - opacity)
            edge = (float(mixed[0]), float(mixed[1]), float(mixed[2]))
        # A hatched area takes a wider icon, so it shows several repeats of its pattern.
        return patch_icon(
            to_hex(handle.get_facecolor()),
            to_hex(edge),
            QSize(34, 16) if hatch else None,
            hatch=hatch,
        )
    return QPixmap(22, 16)


def _collection_marker(collection: Collection) -> tuple[MarkerPath, str, bool] | None:
    """Return the drawn marker of a scatter collection.

    Parameters
    ----------
    collection : matplotlib.collections.Collection
        Scatter collection of one sample class.

    Returns
    -------
    tuple of (matplotlib.path.Path, str, bool) or None
        Marker outline, hexadecimal color, and whether the marker is filled, or None for a
        collection without a path or a visible color. A cross has no visible face, so its edge
        color is the drawn color, and it is not filled.
    """
    if not collection.get_paths():
        return None
    faces = [color for color in np.atleast_2d(collection.get_facecolor()) if color[3] > 0]
    edges = [color for color in np.atleast_2d(collection.get_edgecolor()) if color[3] > 0]
    colors = faces or edges
    if not colors:
        return None
    return collection.get_paths()[0], to_hex(colors[0]), bool(faces)


def _artist_marker(axes: Axes, key: str) -> tuple[MarkerPath, str, bool] | None:
    """Return the drawn marker of one sample class in one projection.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Projection axes that hold the scatter collections.
    key : str
        Identifier (gid) of a requirement class, or the legend label of another class. Violation
        texts can repeat, so a requirement class is found by its identifier.

    Returns
    -------
    tuple of (matplotlib.path.Path, str, bool) or None
        Marker outline, hexadecimal color, and whether the marker is filled, or None when the
        projection has no such class. A cross has no visible face, so its edge color is the
        drawn color, and it is not filled.
    """
    # A requirement key matches only an identifier, so a violation text equal to an identifier
    # cannot select another class.
    by_gid = key.startswith(_REQUIREMENT_GID)
    for artist in axes.collections:
        if key == (artist.get_gid() if by_gid else artist.get_label()):
            marker = _collection_marker(artist)
            if marker is not None:
                return marker
    return None


def _math_text(text: str) -> str:
    """Return text with TeX-style subscripts and superscripts rendered, when it parses.

    Parameters
    ----------
    text : str
        Name or unit, such as ``d_{1c}`` or ``m/s^2``.

    Returns
    -------
    str
        Matplotlib math text in upright letters, such as ``$\\mathrm{d_{1c}}$``. Text without ``_``
        or ``^``, text that already holds ``$``, and text that does not parse stay unchanged.

    Notes
    -----
    The marks follow the TeX convention: ``_`` starts a subscript and ``^`` a superscript. An
    underscore inside a word, as in ``energy_balance``, is a separator and not a subscript, so such
    a name stays literal. Parsing first keeps a name such as ``a_b_c``, which has no single
    subscript meaning, as a readable literal label. A parse failure in the draw would otherwise stop
    the whole figure.
    """
    if ("_" not in text and "^" not in text) or "$" in text:
        return text
    remainder = SCRIPT_MARK.sub("", text)
    if "_" in remainder or "^" in remainder or text.startswith(("_", "^")):
        return text
    escaped = text.replace(" ", r"\ ")
    candidate = rf"$\mathrm{{{escaped}}}$"
    try:
        _MATH_TEXT_PARSER.parse(candidate)
    except ValueError:
        return text
    return candidate


def _axis_label(name: str | None, unit: str) -> str:
    """Format an axes label with an optional display name and bracketed unit.

    The label is ``"name [unit]"``, or only the name when ``unit`` is empty. A None name
    gives an empty name part. Subscripts and superscripts render as Matplotlib math text.

    Parameters
    ----------
    name : str | None
        Optional display name. None supplies an empty name part.
    unit : str
        Unit text. Empty text omits the unit suffix.

    Returns
    -------
    str
        Display name followed by a bracketed unit when unit is nonempty.
    """

    label = _math_text("" if name is None else name)
    return f"{label} [{_math_text(unit)}]" if unit else label


def wrap_text_to_limit(text: str, character_limit: int) -> str:
    """Wrap text at spaces without splitting words.

    Parameters
    ----------
    text : str
        Text to wrap. Existing spaces delimit words; an empty string is returned
        unchanged.
    character_limit : int
        Positive preferred maximum line width.

    Returns
    -------
    str
        Lines joined with newline characters. A single word longer than the
        preferred limit remains intact on its own line.

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    ValueError
        If ``character_limit`` is Boolean, non-integral, or less than one.

    Notes
    -----
    The function appends each space-delimited word while the proposed line fits. Otherwise it
    starts a new line. The limit is a preference because splitting a long word would change its
    readable form.
    """

    if (
        isinstance(character_limit, bool)
        or not isinstance(character_limit, (int, np.integer))
        or int(character_limit) < 1
    ):
        raise ValueError("character_limit must be a positive integer")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return text
    words = text.split(" ")
    lines = [words[0]]
    for word in words[1:]:
        proposed = f"{lines[-1]} {word}"
        if len(proposed) <= int(character_limit):
            lines[-1] = proposed
        else:
            lines.append(word)
    return "\n".join(lines)
