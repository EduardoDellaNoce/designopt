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
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Patch, Rectangle
from matplotlib.path import Path as MarkerPath
from matplotlib.ticker import EngFormatter, FixedLocator
from matplotlib.transforms import Bbox
from PySide6.QtCore import Qt, QThread, QTimer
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
# Stored-row projections also have a title with their row count, so they need more space on top.
_MARGIN_LEFT = 0.62
_MARGIN_RIGHT = 0.16
_MARGIN_BOTTOM = 0.52
_MARGIN_TOP = 0.14
_MARGIN_TOP_WITH_TITLE = 0.34
# Space between the legend and the edges of its tile, in inches.
_LEGEND_INSET = 0.12
# Legend labels wrap at this many characters, so the legend fits one tile.
_LEGEND_CHARACTERS = 28
# Smallest and largest legend font sizes, in points. The legend takes the largest size in this
# range that fits its tile, so it fills a large tile and stays inside a small one.
_LEGEND_FONT_RANGE = (7.0, 12.0)
# Line widths, in points, of the solution box at the last plot update and of the current box. The
# solid box is wider, so it stays visible on both sides of the dashed box when the two match.
_SAMPLE_BOX_WIDTH = 2.2
_CURRENT_BOX_WIDTH = 1.6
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
_SHAPE_AREAS: dict[str, float] = {"^": 22.0, "v": 22.0, "s": 13.0, "D": 13.0, "X": 18.0, "P": 18.0}
# Drawing order of the sample classes. Valid samples lie lowest, so a bad sample in a mixed
# region stays visible: a box that holds bad designs must not look good. Physically infeasible
# rings follow, then the requirement classes, then the rare model-rejected rows.
_VALID_ZORDER = 1.0
_INFEASIBLE_ZORDER = 1.1
_REQUIREMENT_ZORDER = 1.2
_REJECTED_ZORDER = 1.4
# Edge color of a good-design dot, as a fraction of its fill color. A darker edge of the same hue
# separates a dot from the markers around it and keeps the full fill saturation.
_VALID_EDGE_SHADE = 0.55
# Default look of the sample classes; the plot options of the domain override each key. Green
# filled circles are valid designs and red open rings are physically infeasible designs, so the
# fill (filled or open) separates the two classes also in grayscale. A ring stays open, so a
# requirement cross drawn on the same row stays visible inside it. Model-rejected rows have no
# model result, which is neither good nor bad, so they are dark gray open squares.
_VALID_STYLE: dict[str, object] = {"c": GOOD_COLOR, "marker": "o", "s": 16, "linewidths": 0.5}
_INFEASIBLE_STYLE: dict[str, object] = {
    "facecolors": "none",
    "edgecolors": BAD_COLOR,
    "marker": "o",
    "s": 22,
    "linewidths": 0.9,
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
# Marker coverage above which the Auto marker size chooses Small markers.
_AUTO_COVERAGE = 0.5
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
    shows every ordered pair: row ``i`` holds variable ``i`` on the vertical axis against each
    other variable. ``domain.initial_view`` selects the first view, so a session that starts in
    the matrix view evaluates its pairs once. A view change shows, without new samples, the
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
    # The sampling note of the export legend, so the export can find and quiet its text.
    _export_note: str = field(init=False, default="", repr=False)
    _boundary_lines: dict[Line2D, _Boundary] = field(init=False, default_factory=dict, repr=False)
    _boundary_patches: dict[Rectangle, _Boundary] = field(
        init=False, default_factory=dict, repr=False
    )
    # The dashed outline of the current solution box in each projection, keyed by its pair.
    _box_outlines: dict[Line2D, tuple[int, int]] = field(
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
            Text such as ``Inside the box (summed over 10 projections): 982 of 1,000 samples are
            valid (98.2 %).``

        Notes
        -----
        A sample lies inside the box when its two plotted coordinates lie inside the box. Its
        other coordinates lie inside the box already, because they were sampled there, or, for
        stored data, because the projection shows only such rows. The count adds the samples of
        all projections, so the text names that scope. A stored point can appear in several
        projections, so with stored data the text says that it counts once per projection. A
        transposed pair that reuses the samples of its pair counts those samples again, and the
        text then says so. It is
        a sampled estimate: it is evidence, not a proof that every design in the box is valid.
        Both modes use the phrase "summed over", so the two texts describe the count alike.
        The class word follows the legend: valid when physical feasibility requirements exist,
        good otherwise.
        """
        total = valid = 0
        physical = False
        for projection in self.runtime.projections:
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
            total += int(np.count_nonzero(inside))
            valid += int(np.count_nonzero(inside & accepted))
            required = projection.physical_feasibility_required
            if required is None:
                deficit = projection.physical_feasibility_deficit
                required = deficit is None or deficit.shape[1] > 0
            physical = physical or bool(required)
        noun = "points" if self._stored_source else "samples"
        if total == 0:
            return f"No {noun[:-1]} lies inside the box."
        word = "valid" if physical else "good"
        count = len(self.runtime.projections)
        scope = f"summed over {count} projection{'' if count == 1 else 's'}"
        if self._stored_source:
            scope += "; a point counts once per projection"
        elif self.runtime.projection_result is not None and (
            self.runtime.projection_result.work_plan.reused_pair_count
        ):
            scope += "; a transposed pair counts the samples of its pair again"
        # Non-breaking spaces keep "N of M samples" on one line when the status wraps.
        return (
            f"Inside the box ({scope}): {valid:,}\u00a0of\u00a0{total:,}\u00a0{noun} are {word} "
            f"({100 * valid / total:.3g}\u00a0%)."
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
            The class text, such as ``Valid design`` or the violation text of a requirement,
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
                labels.append("Bad design")
            elif violated <= len(quantities):
                parts.append(quantities[violated - 1].violation_text)
                labels.append(f"{_REQUIREMENT_GID}{violated}")
            else:
                # plot_projection names an index without a quantity record this way.
                parts.append(f"requirement {violated}")
                labels.append(f"requirement {violated}")
        if not projection.is_feasible[row]:
            parts.append("physically infeasible")
            labels.append("physically infeasible")
        if not parts:
            label = next(
                (
                    str(artist.get_label())
                    for axes in self.axes.values()
                    for artist in axes.collections
                    if artist.get_label() in ("Valid design", "Good design")
                ),
                "Valid design",
            )
            return label, label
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

        The application has no workbook writer, so its table uses CSV.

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
        one projection. At the end it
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
        export_rows = ceil((len(self.axes) + self._legend_tiles()) / columns)
        figure.set_size_inches(export_width, height * export_rows / rows, forward=False)
        legend_axes.set_visible(True)
        try:
            self._place_axes(legend_tile=True)
            with _plot_style():
                self._fit_legend_tile()
            _even_legend_markers(legend_axes.get_legend())
            _quiet_entry(legend_axes.get_legend(), self._export_note)
            yield
        finally:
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
        the maximum plots per row, or every ordered pair in rows of the variable count minus one
        for the matrix view. The window shows the legend in a strip above the grid, so it stays
        visible while the grid
        scrolls. A shown window later chooses its own column count for the panel size; see
        ``_on_grid_changed``. The method validates the render plan before it creates the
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
            vertical axis and the other variables, in order, on the horizontal axes.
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
            Rows and columns: the configured maximum per row, at most ``tiles``, or the
            variable count minus one in the matrix view.
        """
        if self._matrix_view:
            columns = max(len(self.domain.variables) - 1, 1)
        else:
            columns = min(self.domain.maximum_number_of_plots_per_row, tiles)
        return ceil(tiles / columns), columns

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
        """
        rows, columns = self._grid_shape
        lead = self._legend_tiles() if legend_tile else 0
        if legend_tile:
            rows = ceil((len(self.axes) + lead) / columns)
        # The matrix export holds the legend in one more column at the right.
        side_legend = legend_tile and self._matrix_view and self.legend_axes is not None
        width, height = self.figure.get_size_inches()
        top = _MARGIN_TOP_WITH_TITLE if self._stored_source else _MARGIN_TOP
        tile_width, tile_height = width / (columns + int(side_legend)), height / rows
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
                    _LEGEND_INSET / height,
                    max(tile_width - 2.0 * _LEGEND_INSET, 0.1) / width,
                    max(height - top - _LEGEND_INSET, 0.1) / height,
                )
            )
        for index, axes in enumerate(tiles):
            if axes is not None and axes is not self.legend_axes:
                axes.set_visible(focus is None or index == focus)
            row, column = divmod(0 if wide else index, columns)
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
            The Small factor when the normal markers would together cover more than half of
            the plot area (``_AUTO_COVERAGE``), else 1.0 (Normal).

        Notes
        -----
        The coverage is the sum of the normal marker areas, in square points, divided by the
        plot area in square points. Above one half, the markers of random samples overlap so much
        that most shapes touch another shape, so small markers show more single shapes; below
        it, normal markers stay readable. The rule depends on the
        tile size and on the number of samples, so a large tile or a small sample keeps normal
        markers. Only the display changes: every sample stays drawn.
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
        small = cast(float, dict(MARKER_SCALES)["Small"])
        return small if area <= 0 or covered > _AUTO_COVERAGE * area else 1.0

    def _rescale_auto_markers(self, axes: Axes) -> None:
        """Resize the markers of one projection after its tile size changed, for Auto.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes at its new size.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A new tile size changes the coverage, so Auto can choose another factor. The method
        multiplies the marker areas by the ratio of the new factor to the applied one, so the
        projection needs no new plot. A fixed size choice keeps its factor.
        """
        applied = self._applied_marker_scale.get(axes)
        if self._marker_scale is not None or applied is None:
            return
        scale = self._auto_marker_scale(axes, applied)
        if scale == applied:
            return
        for collection in axes.collections:
            if isinstance(collection, PathCollection):
                _scale_markers(collection, scale / applied)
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
        between the two shows that the samples do not describe the current box.

        The window changes these defaults of the library plot, and the domain plot options still
        override each of them. The colors follow :mod:`designoptpy.core.plotting.style`: green
        means good and red means bad in every DesignOptPy figure.

        - Valid samples are green filled circles with a thin edge in a darker shade of their
          fill color, so they keep their full color and stay visible among the crosses.
        - Physically infeasible samples are red open rings. The open shape separates them from
          the filled valid circles also in grayscale. A row that also violates a requirement
          shows its requirement cross inside the ring.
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
        proportion to its sample count; see ``_interleave_layers``. The marker size choice of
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
        # requirement order, so each requirement keeps its shape in every projection.
        requirement_artists: list[PathCollection] = []
        for index, artist in enumerate(artists[1 : 1 + len(labels)]):
            if artist.get_label() != labels[index]:
                continue
            requirement_artists.append(artist)
            # Violation texts need not be unique, so the selection finds a class by this id.
            artist.set_gid(f"{_REQUIREMENT_GID}{index + 1}")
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
        for artist in artists:
            if artist is valid_artist:
                options = self.domain.plot_options_valid
            elif artist is infeasible_artist:
                options = self.domain.plot_options_physically_infeasible
            else:
                options = self.domain.plot_options_bad
            if "zorder" not in options:
                _interleave_layers(axes, artist, layers)
        x, y = projection.dimensions
        box = projection.solution_box
        cast(Any, axes).plot(
            [box.lower[x], box.upper[x], box.upper[x], box.lower[x], box.lower[x]],
            [box.lower[y], box.lower[y], box.upper[y], box.upper[y], box.lower[y]],
            **{
                "color": "black",
                "linewidth": _SAMPLE_BOX_WIDTH,
                **dict(self.domain.plot_options_box),
            },
        )
        if self.domain.sample_data is not None:
            count = projection.samples.shape[0]
            total = self.domain.sample_data.number_rows
            axes.set_title(
                f"{count:,} of {total:,} {'point' if total == 1 else 'points'} shown", fontsize=10
            )
            for collection in axes.collections:
                if collection.get_label() == "model rejected":
                    collection.set_label("rejected row")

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
        selection ring, and the gray band. The solid black line is the solution box at the last
        plot update, which the shown samples describe. The dashed line is the current solution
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
                if np.shape(artist.get_offsets())[0] and not label.startswith("_"):
                    entries.setdefault(label, artist)
        if not entries:
            self.window.legend_strip.set_entries([])
            return
        valid_labels = ("Valid design", "Good design")
        keys = sorted(entries, key=lambda label: label not in valid_labels)
        handles = [entries[key] for key in keys]
        # Every legend text starts with a capital letter, also the class names of the library
        # plot, such as "physically infeasible".
        labels = [key[:1].upper() + key[1:] for key in keys]
        compound = self._compound_entry(handles, labels)
        if compound is not None:
            handles.append(compound[0])
            labels.append(compound[1])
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
        labels.append("Solution box at last plot update")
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
        self.window.legend_strip.set_entries(
            [
                (_legend_icon(handle), label.replace("\n", " "), int(index >= classes))
                for index, (handle, label) in enumerate(zip(handles, labels, strict=True))
            ]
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
        the selection ring, so the export legend omits its entry. A saved figure has no status
        line, so the last entry, without a marker, states what each projection samples; see
        :meth:`_sampling_note`. An export needs current evidence, so its current solution box
        normally lies on the box of the shown samples. The two outlines then draw one black line
        with blue dashes, and the legend shows that line once, as the solution box of the shown
        samples.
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
            # The two outlines lie on each other, so the legend shows them as they are drawn.
            handles.append((sampled, current))
            labels.append("Solution box of the shown samples")
        else:
            handles += [sampled, current]
            labels += list(all_labels[-4:-2])
        handles.append(band)
        labels.append(all_labels[-1])
        # A saved figure has no status line, so the legend states what each projection samples.
        handles.append(Line2D([], [], linestyle="none"))
        labels.append(wrap_text_to_limit(self._sampling_note(), _LEGEND_CHARACTERS))
        self._export_note = labels[-1]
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

    def _sampling_note(self) -> str:
        """Return the sentence that states what the samples of each projection are.

        No explicit inputs.

        Returns
        -------
        str
            For a model source, the number of samples of each projection, or their range, and
            the box of the other variables, if any. For stored rows, the rule that selects the
            rows. Then the requirement that a bad sample shows when it violates several.
        """
        others = len(self.domain.variables) > 2
        if self._stored_source:
            note = (
                "Each projection shows the stored points inside the solution box in the other "
                "variables."
                if others
                else "Each projection shows every stored point."
            )
        else:
            counts = sorted({len(item.samples) for item in self.runtime.projections})
            if not counts:
                return "No samples."
            amount = f"{counts[0]:,}" if len(counts) == 1 else f"{counts[0]:,} to {counts[-1]:,}"
            note = f"Each projection: {amount} random samples"
            note += "; the other variables vary inside the solution box." if others else "."
        criterion = self.domain.marker_colors_criterion
        noun = "point" if self._stored_source else "sample"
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
        (outline,) = cast(Any, axes).plot(
            *_outline(box.lower[x], box.upper[x], box.lower[y], box.upper[y]),
            **self._draggable_style(_CURRENT_BOX_WIDTH),
        )
        outline.set_label("_nolegend_")
        outline.set_animated(True)
        self._box_outlines[outline] = pair
        self._overlays.setdefault(axes, []).extend((*lines, outline))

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
            self._rescale_auto_markers(axes)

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
        box = self.domain.solution_box
        for outline, (x, y) in self._box_outlines.items():
            outline.set_data(*_outline(box.lower[x], box.upper[x], box.lower[y], box.upper[y]))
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
        help="Path to the Box X-Ray .xlsx workbook and optional stored rows.",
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


def _quiet_entry(legend: Legend | None, note: str) -> None:
    """Draw the legend text of the sampling note smaller and in gray.

    Parameters
    ----------
    legend : matplotlib.legend.Legend or None
        Export legend, or None when the figure has no legend.
    note : str
        Text of the sampling note, as the legend shows it.

    Returns
    -------
    None
        No return value. The legend text equal to ``note`` changes in place; the legend can
        list its entries in any order, for example with ``reverse=True``.

    Notes
    -----
    The note explains the samples; the entries above it identify the marks. A smaller gray
    note keeps the marks first in the reading order. The legend was fitted with the larger
    note, so the smaller note still fits its tile.
    """
    if legend is None:
        return
    for text in legend.get_texts():
        if text.get_text() == note:
            text.set_fontsize(0.85 * float(text.get_fontsize()))
            text.set_color(NEUTRAL_COLOR)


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


def _outline(
    x_lower: float, x_upper: float, y_lower: float, y_upper: float
) -> tuple[list[float], list[float]]:
    """Return the corner coordinates of a closed rectangle outline.

    Parameters
    ----------
    x_lower, x_upper, y_lower, y_upper : float
        Rectangle bounds in data coordinates.

    Returns
    -------
    tuple[list[float], list[float]]
        Horizontal and vertical coordinates of five corners. The last corner repeats the first,
        so a line through them closes the rectangle.
    """
    return (
        [x_lower, x_upper, x_upper, x_lower, x_lower],
        [y_lower, y_lower, y_upper, y_upper, y_lower],
    )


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
        marker drawn smaller, so it shows inside the first. Other
        handles give an empty icon.

    Notes
    -----
    The icons use the renderer of the Quantities and Inspect pages, so a class marker has one
    look everywhere in the window.
    """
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
        return patch_icon(to_hex(handle.get_facecolor()), to_hex(handle.get_edgecolor()))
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
