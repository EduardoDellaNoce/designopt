# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Show solution-box projections and their controls in a Qt graphical user interface (GUI).

The X-Ray window shows how a solution box sits in its design space. The design space is the outer
box of the allowed designs, and the solution box is an axis-parallel box inside it. Each projection
is a scatter plot of two design variables. Its samples vary the two plotted variables over the
design space and keep every other variable inside the solution box, so a sample whose two plotted
coordinates lie inside the box is a sample of the whole box. A design is good when it meets every
active performance requirement, physically feasible when it meets every physical feasibility
requirement, and valid when it is both. A quantity of interest (QoI) is a model output with
acceptance limits. The model returns a raw measure for each QoI, and the domain converts it to a
normalized deficit; a deficit at or below zero meets the requirement. The user moves bounds, edits
limits and parameters, runs box Solution Space Optimization (SSO), inspects single samples, and
saves the evidence.

:class:`XRayController` binds an :class:`XRayDomain`, the editable configuration, to an
:class:`XRaySession`, which keeps the numeric evidence. The controller owns one window, and
Matplotlib draws the projections on one canvas inside it. A session has one controller at a time: a
new controller closes the earlier one, so an earlier window or worker cannot change the new
evidence. A hidden window serves tests, batch rendering, and use inside another application.
:func:`create_xray_gui` creates a controller, and :func:`main` runs the ``designoptpy-xray``
command.

The model runs one computation at a time. The buttons submit background jobs to one worker thread.
The public methods that edit inputs or evaluate work synchronously and raise RuntimeError while a
job runs, because the job evaluates a copy of the inputs with the same model object, and a second
evaluation would call that model from two threads at once. Python cannot stop a running thread, so a
model call can continue after its window closed; its result is then discarded. All Matplotlib and Qt
work stays on the controller thread.

Every model computation, synchronous or in the background, draws one child seed from the controller
generator and computes with a new generator from that seed. A seed is an integer that fixes the
start state of a random generator. One derivation for both paths gives the same samples with and
without a display.

A retained result is current when its producing inputs (the domain identity, its revision, and the
declared model inputs) match the current inputs; otherwise it is outdated. Edits in the window do
not evaluate the model, so the shown samples stay outdated until Update Plot, and a save refuses
outdated evidence. The public ``set_*`` methods of :class:`XRayController` evaluate after the
edit. The solid box outlines the box of the shown samples, and the dashed box is the current box;
they separate after a bound edit. A bound decides only where samples are drawn, so the
shown samples stay selectable after a bound edit. Recorded evidence cannot capture hidden state
inside custom model functions.

The figure and the retained evidence must show the same samples. Each redraw first invalidates the
render stamp, a record of the projection result that the figure shows. It commits the stamp only
when every retained projection has its own axes and the canvas finished drawing. Readiness and
saving require a stamp that names the current projection result.

Moving a bound redraws only the overlays: the bound lines, the box outlines, and the selection
rings. The canvas keeps one copy of its pixels without the overlays. A bound change restores those
pixels, draws the overlays on them, and shows the result. This method is called blitting, and it
keeps dragging fast.

The normal view shows ``domain.desired_pairs``. The matrix view is a scatterplot matrix of every
ordered pair: row ``i`` holds variable ``i`` on the vertical axis, and column ``j`` holds variable
``j`` on the horizontal axis, so the tiles of one row or column share an axis scale. The upper
triangle repeats the lower one with the axes swapped, so it shows class shares instead. Each
diagonal tile shows a class-share profile: the share of each class along one variable. A view change
shows, without new samples, the last result of the target view when it is current, or else the shown
result rearranged for the target pairs; with ``domain.reuse_transposed_pair_samples``, a missing
pair then takes the samples of its transposed pair with the axes swapped. Without a current
candidate, the change shows an outdated one, which the notice reports. Without any candidate, a
background job evaluates the target pairs. Leaving the matrix view therefore returns to the earlier
normal projections when they are current, not to a selection of matrix projections.

The Samples display draws one marker per sample. Valid samples lie lowest and failures on top, so a
region that holds bad designs never looks good. The Class shares display divides each projection
into cells whose edges include the box bounds, so each cell lies inside or outside the box. A cell
is shaded by its share of good samples and hatched by its most frequent failure. A failure counts as
the most frequent only when it leads the next one by more than sampling noise; otherwise the cell
shows an unclear cross. A cell with too few samples shows no share. The Auto marker size scales the
markers by the area that they cover, so a small tile and a large export show about the same density.

A save writes Portable Network Graphics (PNG) images, a comma-separated values (CSV) table, and a
NumPy archive (NPZ) of the current evidence; see :meth:`XRayController.save`. The counts that the
window and an export state are sampled estimates. They are evidence, not proof that every design in
the box is good.
"""

from __future__ import annotations

import argparse
import html
import io
import re
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import cache, partial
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
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import Collection, PathCollection
from matplotlib.colors import to_hex, to_rgba
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.legend import Legend
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Patch, PathPatch, Rectangle
from matplotlib.path import Path as MarkerPath
from matplotlib.patheffects import Normal, Stroke
from matplotlib.ticker import EngFormatter, FixedLocator
from matplotlib.transforms import Bbox, IdentityTransform
from PySide6.QtCore import QSize, Qt, QThread, QTimer
from PySide6.QtGui import QGuiApplication, QPainter, QPixmap
from PySide6.QtWidgets import QLineEdit

from designoptpy.core.configuration import (
    ConfigurationCapture,
    capture_configuration,
    configuration_status,
)
from designoptpy.core.plotting.figures import ExactDecimalFormatter
from designoptpy.core.plotting.style import (
    BAD_COLOR,
    COLUMN_LAYOUTS,
    FONT_SIZE,
    GOOD_COLOR,
    INFEASIBLE_RING_COLOR,
    MINIMUM_TEXT_SIZE,
    NEUTRAL_COLOR,
    TEXT_SIZE_FACTORS,
    darker_color,
    figure_style,
    nearest_shape_size,
)
from designoptpy.sso.models import ProjectionPanel, StoredProjectionEvaluation
from designoptpy.sso.plotting import plot_projection
from designoptpy.sso.xray import (
    QuantityOfInterest,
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
from ._rendering import XRayRenderPlan, XRayRenderPolicy, export_shape_size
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
# Text sizes, in points, of the full-width size table (designoptpy.core.plotting.style): tick
# labels, axis labels, projection titles, notes, and keys. A title is as large as the axis
# labels, so the result that it states is never the weakest text of its projection.
_TICK_SIZE = TEXT_SIZE_FACTORS["tick"] * FONT_SIZE
_LABEL_SIZE = TEXT_SIZE_FACTORS["axis_label"] * FONT_SIZE
_TITLE_SIZE = TEXT_SIZE_FACTORS["panel_title"] * FONT_SIZE
_NOTE_SIZE = TEXT_SIZE_FACTORS["note"] * FONT_SIZE
_KEY_SIZE = TEXT_SIZE_FACTORS["legend"] * FONT_SIZE
# Prefix of the projection titles, which a narrow tile shortens; see _fit_titles. The title counts
# only the samples inside the box, and the prefix states that scope; the legend counts all samples.
_TITLE_PREFIX = "Inside the solid box: "
# Title prefix of an export that draws one box: the solid box alone, when the dashed current box
# lies on it. "Solid" then separates nothing, so the title names the solution box.
_SINGLE_BOX_PREFIX = "Inside the solution box: "
# Estimated width of one title character and height of one title line, in font sizes, and the
# padding in points between a title and its plot; see _fit_titles.
_TITLE_CHARACTER_WIDTH = 0.5
_TITLE_LINE_HEIGHT = 1.15
_TITLE_PAD = 6.0
# Hatches of the requirement classes in the class-share views, in requirement order and repeated.
# A hatch keeps the classes apart without color; valid shares have none, and physically
# infeasible shares use _INFEASIBLE_HATCH on white.
_SHARE_HATCHES = ("\\\\\\", "...", "|||", "---", "+++", "xxx")
# Hatch of physically infeasible shares: small circles, the area version of the open ring. Two
# rings per hatch unit keep the pattern about as heavy as the line hatches.
_INFEASIBLE_HATCH = "oo"
# Line width, in points, of the hatches of the share views: thin, so the hatches stay a cue
# and do not darken a region.
_HATCH_WIDTH = 0.6
# Color of the unclear crosses (_draw_cell_crosses): a dark gray, so the cross reads on white and
# on every green shade. An unclear cell is one whose most frequent failure does not lead the next
# one by more than sampling noise.
_MIXED_COLOR = "#555555"
# Opacity of the unclear crosses on every cell.
_UNCLEAR_ALPHA = 0.9
# Width and line width, in points, of an unclear cross (the width is at most half its cell).
_CROSS_SIZE = 6.0
_CROSS_LINE_WIDTH = 1.3
# The result line of an export legend wraps at this many characters: wider than the class
# labels, so it takes fewer lines.
_RESULT_CHARACTERS = 40
# Class number of the unclear cells in the share drawing.
_MIXED_FAILURES = -9
# Opacity of the light failure hatch in cells where at least half of the samples are good.
_LIGHT_HATCH_ALPHA = 0.3
# Fill color of a cell with too few samples for a share.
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
# Default violation text of a quantity, which names no requirement; see _violation_label.
_DEFAULT_VIOLATION_TEXT = "violated"
# Legend labels wrap at this many characters, so the legend fits one tile.
_LEGEND_CHARACTERS = 28
# Smallest and largest legend font sizes, in points. The legend takes the largest size in this
# range that fits its tile, so it fills a large tile and stays inside a small one.
_LEGEND_FONT_RANGE = (8.0, 10.0)
# Gap, in inches, between the projection of a single-projection image of an export and its key.
_KEY_GAP = 0.15
# Height, in inches, of the projection of a single-projection image of an export, with its title
# and labels. At the export resolution of 200 DPI, the image is at least 600 pixels high.
_SINGLE_HEIGHT = 3.0
# Width, in inches, of a combined export: the full print width, so its text has the size of the
# style table at report width.
_EXPORT_WIDTH = COLUMN_LAYOUTS["full"].width
# Largest and smallest side, in inches, of one tile of an export: a projection with its labels
# and title. The tile size does not follow the window size, so every saved figure has about the
# same text-to-plot ratio. A smaller tile crowds the two-line title and the tick labels, so an
# export with more tiles takes more rows.
_EXPORT_TILE = 2.4
_EXPORT_TILE_MIN = 2.0
# Tile side, in inches, of an export with one projection: its plot then has about the side of the
# plot of a single-projection image (_SINGLE_HEIGHT with its title and labels).
_ALONE_TILE = 3.1
# Width of the legend tile of a one-row export, in tiles. The legend needs less width than a
# projection, so the projections take the larger share of the row.
_ROW_LEGEND_SHARE = 0.8
# Legend columns of the legend band below a matrix export.
_MATRIX_LEGEND_COLUMNS = 4
# Largest row pitch of a matrix export, in column pitches.
_MATRIX_ROW_PITCH = 1.1
# Left and right margins, in inches, of a tile of a matrix export. A saved matrix shows the vertical
# label only on the first projection of a row, so the left margin holds the tick labels and one
# label, and the right margin only the overhang of the last tick label. The plots then take about
# three quarters of the column pitch. A gutter, in inches, at both sides of the grid holds the
# labels of the first column and the overhang of the last one.
_MATRIX_MARGINS = (0.56, 0.04)
_MATRIX_GUTTER = 0.1
# Samples of one projection above which its marks overlap so much on the plot of a
# single-projection image that the share of each class is hard to judge. The DesignOptRs
# projection export uses the same count.
_DENSE_SAMPLES = 1500
# Side, in inches, of the plot of a single-projection image of an export: about _SINGLE_HEIGHT
# without the title and the horizontal label.
_SINGLE_PLOT_SIDE = 2.36
# Marks per square inch of plot above which a projection is dense: _DENSE_SAMPLES marks on the
# plot of a single-projection image. A smaller plot of a combined export is dense with fewer marks.
_DENSE_DENSITY = _DENSE_SAMPLES / _SINGLE_PLOT_SIDE**2
# Line widths, in points, of the solution box at the last plot update and of the current box. The
# solid box is wider, so it stays visible on both sides of the dashed box when the two match.
_SAMPLE_BOX_WIDTH = 1.9
# Over the samples, the box of the shown samples is two lines: the full stroke below every sample
# class and a centerline of this width, in points, above them. A mark on the outline then keeps
# its shape, and the outline stays continuous among the marks. A dense scatter (see
# _dense_scatter), and every projection of a combined export with the share table, draws the full
# stroke above the marks instead.
_BOX_CENTER_WIDTH = 0.6
_BOX_UNDER_ZORDER = 0.9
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
# Outline of that band: the axes frame. The legend key has the same outline, so the light band
# reads as the region of its key and not as a plain margin.
_OUTSIDE_EDGE = "0.7"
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
# Drawing order of the failures just outside a box that holds no failure: above the box outlines,
# so a mark that touches the outline keeps its whole shape and reads as outside. Such a box holds
# only good marks, so the lifted marks cannot hide a failure inside it.
_OUTLINE_ZORDER = 2.02
# Distance from the box outline, as a share of the axis span, within which a failure outside a
# box without failures lies above the outline: about one marker radius on an export tile.
_OUTLINE_MARGIN = 0.03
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
# requirement shapes, so a small gap separates it from a shape inside, and the much darker red
# INFEASIBLE_RING_COLOR separates it from a red requirement shape.
# Model-rejected rows have no model result,
# which is neither good nor bad, so they are dark gray open squares.
_VALID_STYLE: dict[str, object] = {"c": GOOD_COLOR, "marker": "o", "s": 16, "linewidths": 0.5}
_INFEASIBLE_STYLE: dict[str, object] = {
    "facecolors": "none",
    "edgecolors": INFEASIBLE_RING_COLOR,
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
# Identifiers (gid) of the valid (or good), physically infeasible, and model-rejected class
# collections, whose labels a domain can configure.
_VALID_GID = "xray-valid"
_INFEASIBLE_GID = "xray-infeasible"
_REJECTED_GID = "xray-rejected"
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
    """Identify one bound line: its design variable, its side, and its orientation.

    The controller uses this record to move the same bound in every projection.

    Attributes
    ----------
    variable : int
        Zero-based design-variable index.
    is_lower : bool
        True for the lower solution bound, False for the upper one.
    vertical : bool
        True when the bound line is vertical, that is, when the variable is on the horizontal axis.
    """

    variable: int
    is_lower: bool
    vertical: bool


@dataclass(frozen=True, slots=True)
class _RenderStamp:
    """Name the projection result that a completely rendered figure shows.

    This record is the render stamp; see the module docstring.

    Attributes
    ----------
    projection_result : XRayProjectionResult or None
        Session result whose samples the figure shows. None when the figure shows no projection
        result.
    """

    projection_result: XRayProjectionResult | None


@dataclass(frozen=True, slots=True)
class _Freshness:
    """Record the freshness of the retained results, from one capture of the current inputs.

    One user-interface event, such as one pointer move of a bound drag, changes no input after its
    edit. Every freshness check of that event therefore reads this record, instead of capturing the
    domain again and comparing it again with the producing inputs.

    Attributes
    ----------
    current : ConfigurationCapture
        Capture of the domain after the last edit of the event.
    projection : dict[str, bool | str]
        :meth:`XRaySession.result_configuration_status` of the projection result.
    optimization_current : bool
        :meth:`XRaySession.is_current` of the optimization result. False without one.
    """

    current: ConfigurationCapture
    projection: dict[str, bool | str]
    optimization_current: bool


@dataclass(frozen=True, slots=True)
class _KeyedImage:
    """Hold one single-projection image of an export: the projection, its key, and its note.

    A single projection in a report has no legend tile and no figure note, so its image carries
    its own key and note.

    Attributes
    ----------
    source : ndarray of shape (rows, columns, 4)
        Red, green, blue, and alpha (RGBA) bytes of the projection, rendered alone; see
        :meth:`XRayController._render_alone`.
    key : ndarray of shape (rows, columns, 4)
        RGBA bytes of the key: the classes that the projection draws and the box entries.
    note : ndarray of shape (rows, columns, 4)
        RGBA bytes of the note: what the projection samples, its box bounds, and how to read it.
    """

    source: np.ndarray
    key: np.ndarray
    note: np.ndarray

    def compose(self, background: tuple[int, int, int, int], gap: int) -> np.ndarray:
        """Return the projection and its key side by side, and the note below them.

        Parameters
        ----------
        background : tuple of (int, int, int, int)
            RGBA bytes of the space around the parts.
        gap : int
            Space between the projection and the key, and between them and the note, in pixels.
            Nonnegative.

        Returns
        -------
        ndarray of shape (height, width, 4)
            The projection on the left and the key on the right, both centered vertically in
            their row, and the note centered below that row.
        """
        image, key, note = self.source, self.key, self.note
        top_rows = max(image.shape[0], key.shape[0])
        rows = top_rows + gap + note.shape[0]
        columns = max(image.shape[1] + gap + key.shape[1], note.shape[1])
        joined = np.empty((rows, columns, 4), dtype=np.uint8)
        joined[...] = background
        for part, left in ((image, 0), (key, image.shape[1] + gap)):
            top = (top_rows - part.shape[0]) // 2
            joined[top : top + part.shape[0], left : left + part.shape[1]] = part
        left = (columns - note.shape[1]) // 2
        joined[top_rows + gap :, left : left + note.shape[1]] = note
        return joined


@dataclass(frozen=True, slots=True)
class _PreparedExport:
    """Hold every input of the file writes of one save, so that any thread can write them.

    The controller renders the figure on its own thread. The files then need only these inputs and
    no figure, so the background worker can encode and write them.

    Attributes
    ----------
    pixels : ndarray of shape (rows, columns, 4)
        Red, green, blue, and alpha (RGBA) bytes of the whole figure at the export resolution.
    dpi : float
        Export resolution in dots per inch (DPI). Each image file records it.
    images : tuple of tuple[str, tuple[int, int, int, int] | _KeyedImage | bytes]
        File name of each image and its source: the ``(top, left, height, width)`` pixel box of
        ``projections.png`` in ``pixels``, a projection with its key (:class:`_KeyedImage`), or
        the finished PNG bytes of a ``projections.png`` that the Matplotlib setting
        ``savefig.bbox`` crops.
    background : tuple of (int, int, int, int)
        RGBA bytes of the figure background. The writer fills the margin that gives an image
        its figure shape with this color.
    session : XRaySession
        Session whose current results the table and the archive store.
    current : ConfigurationCapture
        Capture of the declared inputs of ``session.domain``, taken on the controller thread when
        the save was prepared. The writers check freshness and write the session record against it,
        so they never read the configuration of a shared evaluator or sampler again.
    """

    pixels: np.ndarray
    dpi: float
    images: tuple[tuple[str, tuple[int, int, int, int] | _KeyedImage | bytes], ...]
    background: tuple[int, int, int, int]
    session: XRaySession
    current: ConfigurationCapture

    @property
    def file_count(self) -> int:
        """Return the number of files that :func:`_write_export_files` writes, at least 1.

        The files are the images, the table when the session holds projections, and the archive.
        """
        return len(self.images) + (2 if self.session.projections else 1)


_CROP_MARGIN = 0.05
"""Smallest background margin around a cropped projection image, in inches."""


def _padded_to_shape(
    image: np.ndarray, background: tuple[int, int, int, int], margin: int = 0
) -> np.ndarray:
    """Center an RGBA image on a ``background`` margin that gives it the nearest figure shape.

    Parameters
    ----------
    image : ndarray of shape (rows, columns, 4)
        RGBA bytes of one image, at least one pixel in each direction.
    background : tuple of (int, int, int, int)
        RGBA bytes of the margin.
    margin : int, default=0
        Smallest margin on each side, in pixels. Nonnegative.

    Returns
    -------
    ndarray of shape (height, width, 4)
        A contiguous array whose size is :func:`~designoptpy.xray._rendering.export_shape_size`
        of the image size plus ``2 * margin``, rounded up to whole pixels. An image that already
        has a figure shape and no margin keeps its size.
    """
    rows, columns = image.shape[:2]
    width, height = export_shape_size(columns + 2 * margin, rows + 2 * margin)
    # The tolerance keeps a rounding error from adding a pixel to a side that already fits.
    width, height = ceil(width - 1e-6), ceil(height - 1e-6)
    padded = np.empty((height, width, 4), dtype=np.uint8)
    padded[...] = background
    top, left = (height - rows) // 2, (width - columns) // 2
    padded[top : top + rows, left : left + columns] = image
    return padded


def _write_export_files(
    staging: Path,
    export: _PreparedExport,
    progress: Callable[[int, int], None] | None = None,
) -> None:
    """Write the images, the results table, and the archive of one save into a folder.

    The function writes the CSV table only when the session holds projections. It reads only
    ``export`` and no figure, so the background worker can run it while the window stays responsive.
    The freshness checks and the session record use the capture ``export.current``, so the writers
    read no live evaluator or sampler configuration.

    Parameters
    ----------
    staging : pathlib.Path
        Existing staging folder of the save.
    export : _PreparedExport
        Rendered pixels, image sources, session, and input capture of the save.
    progress : Callable[[int, int], None] or None, default=None
        Called after each file with the written and the total file counts. None reports nothing.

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
    A crop and the whole figure use the same encoder call, so a save gives the same image bytes on
    the controller thread and on the worker. ``projections.png`` is the whole figure as rendered.
    A single-projection image is the tight render of its projection with its key beside it and its
    note below (:class:`_KeyedImage`), so the writer centers it on a margin of the figure
    background, up to the smallest figure shape of
    :func:`~designoptpy.xray._rendering.export_shape_size`. That margin is at least
    ``_CROP_MARGIN`` wide, so a tick label at the edge of the tight box keeps clear of the image
    edge, as with the padding of Matplotlib ``bbox_inches="tight"``.
    """
    total = export.file_count
    written = 0
    for filename, source in export.images:
        if isinstance(source, bytes):
            (staging / filename).write_bytes(source)
        else:
            if isinstance(source, _KeyedImage):
                image = source.compose(export.background, round(_KEY_GAP * export.dpi))
            else:
                top, left, height, width = source
                image = export.pixels[top : top + height, left : left + width]
            # The whole figure already has the size of its content (see _export_layout).
            if filename != "projections.png":
                image = _padded_to_shape(image, export.background, round(_CROP_MARGIN * export.dpi))
            mpimg.imsave(
                staging / filename,
                image,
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
    """Coordinate an X-Ray domain, its session, and the Qt window that shows them.

    The window has configuration tabs on the left, a legend strip and a grid of square projections
    on the right, and a status row below. The controller keeps the window, and the session keeps the
    numeric evidence. The module docstring explains the background jobs, the child seeds, the render
    stamp, and the views.

    Parameters
    ----------
    domain : XRayDomain
        Editable configuration: design variables, quantities of interest, design space, solution
        box, and display options.
    runtime : XRaySession
        Evaluation and optimization evidence of ``domain``. A new controller of the same session
        closes the earlier controller.
    rng : numpy.random.Generator or int or None, default=None
        Source of the child seeds of projection sampling, random requirement-color selection, and
        box optimization. Construction converts it once with ``numpy.random.default_rng``: a
        Generator is used directly, a nonnegative integer seeds a new generator, and None draws
        fresh operating-system entropy. The field keeps the given value.
    selection_callbacks : list of callable, default=[]
        Functions called with a copy of each selected full design.
    job_service : XRayJobService, default=XRayJobService()
        Worker service that this controller owns and shuts down.
    render_policy : XRayRenderPolicy, default=XRayRenderPolicy()
        Canvas sizes and the window and export resolutions.
    synchronous_initial : bool, default=True
        True completes the first evaluation before construction returns. False runs it as a
        background job. :func:`create_xray_gui` selects this value from its ``show`` argument.
    initial_evaluation : bool, default=True
        Whether construction evaluates the projections of the first view. False draws the figure
        without samples and submits no job, so :attr:`ready` stays False until a later evaluation,
        and ``synchronous_initial`` has no effect. Use it when the next call, such as
        :meth:`optimize`, replaces those projections anyway.

    Attributes
    ----------
    window : XRayWindow
        Main window with the tabs, the buttons, and the status row.
    figure : matplotlib.figure.Figure
        Figure of the projections, shown on the canvas of the window.
    axes : dict[tuple[int, int], matplotlib.axes.Axes]
        Projection axes of the shown view, keyed by zero-based design-variable pairs in grid order.
        Empty after :meth:`close`.
    legend_axes : matplotlib.axes.Axes or None
        Hidden axes that hold the one legend of all projections. A save shows them as an extra tile;
        the window shows the same legend in a strip above the projections. None without projection
        pairs and after :meth:`close`.
    last_error : Exception or None
        Most recent recoverable evaluation, rendering, optimization, input, or save failure.
    last_render_plan : XRayRenderPlan or None
        Most recent accepted canvas plan of the main window, or None before the first plan.

    Raises
    ------
    ValueError
        If the domain has no design variables, or the canvas size is not a positive finite number.
    TypeError
        If ``render_policy`` is not an :class:`XRayRenderPolicy`.
    RuntimeError
        If the worker of an earlier controller of the same session still runs its model. The earlier
        controller and the session stay unchanged.

    Notes
    -----
    Inspect :attr:`ready`, :attr:`active_job`, and :attr:`last_error` to follow the state. A running
    Qt event loop applies background results on a timer; a caller without an event loop calls
    :meth:`poll_jobs`.

    A controller keeps the source mode of its construction: a model source or stored data
    (``domain.sample_data``). The two modes have different controls. If the domain later changes
    between them, the public methods that evaluate, optimize, or edit inputs raise ValueError.
    Create a new controller for the new source mode.

    Controllers use identity equality and hashing, so callback registries can hold weak references
    to these mutable owners without hashing their arrays or session fields.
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
    # Height, in inches, of the legend band of a matrix export, above the note band; 0 outside a
    # save. See _export_layout.
    _legend_band_inches: float = field(init=False, default=0.0, repr=False)
    # Height, in inches, by which the share-table tile of an export reaches below the last row of
    # projections, so the table fits; 0 outside a save. See _export_layout.
    _table_extra_inches: float = field(init=False, default=0.0, repr=False)
    # Number of grid rows that the legend tile of an export spans: 2 when its entries do not fit
    # one tile and the grid has a free slot below it; 1 otherwise. See _export_layout.
    _legend_rows: int = field(init=False, default=1, repr=False)
    # True while an export draws the solid box alone, because the current box lies on it; the
    # texts then name it the solution box. See _export_layout.
    _single_box: bool = field(init=False, default=False, repr=False)
    # Tile of the class-share table of an export with dense projections, or None. See
    # _export_layout and _draw_share_table.
    _share_table_axes: Axes | None = field(init=False, default=None, repr=False)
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
    # Full title of each projection; a narrow tile wraps or shortens it (_fit_titles).
    _full_titles: dict[Axes, str] = field(init=False, default_factory=dict, repr=False)
    # Shortest title of each projection and profile, for the narrowest tiles (_fit_titles).
    _short_titles: dict[Axes, str] = field(init=False, default_factory=dict, repr=False)
    # Height in inches above each plot of the grid that its title may take (_place_axes).
    _title_room: float = field(init=False, default=_MARGIN_TOP, repr=False)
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
    # True while the figure shows the matrix view; see the module docstring.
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
        """Validate the inputs, claim the session, build the window, and run the first evaluation.

        The errors are listed on :class:`XRayController`.

        Notes
        -----
        The session check asks the job service of the earlier controller, not that controller. A
        closed controller leaves the controller registry at once, but its worker can still be inside
        a model call. A save job of the earlier controller does not block, because it writes from a
        copy and calls no model.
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
        """Return the main window of this controller.

        Raises
        ------
        RuntimeError
            During construction or after :meth:`close`.
        """
        if self._window is None:
            raise RuntimeError("the X-Ray window does not exist before construction or after close")
        return self._window

    @property
    def figure(self) -> Figure:
        """Return the figure of the projections, shown on the canvas of the window.

        Raises
        ------
        RuntimeError
            During construction or after :meth:`close`.
        """
        if self._figure is None:
            raise RuntimeError("the X-Ray figure does not exist before construction or after close")
        return self._figure

    @property
    def active_job(self) -> XRayJobHandle | None:
        """Return the handle of the running background job, or None when no job runs.

        The handle identifies the worker events that this controller applies; see :meth:`poll_jobs`.
        """

        return self._active_job

    @property
    def ready(self) -> bool:
        """Return whether the retained projections are current and shown, so a save can use them.

        The controller is ready when it is open, runs no job, and holds nonempty projections. The
        figure must show them (see the render stamp in the module docstring), and their producing
        inputs must match the current inputs. Selection needs a weaker condition; see
        :meth:`select_nearest`.

        Notes
        -----
        ``last_error`` does not affect readiness. A failed evaluation keeps the earlier projections,
        and a failed save changes no evidence, so the retained projections stay usable while they
        are current.

        The compared inputs include the identity and the revision of the domain, so a match also
        excludes a domain replacement and recorded edits. Declared model inputs detect changes that
        bypass the domain setters.
        """
        return (
            not self._closed
            and self.active_job is None
            and bool(self.runtime.projections)
            and self._figure_shows_retained_projections()
            and bool(self.runtime.result_configuration_status("projection")["inputs_match"])
        )

    def _figure_shows_retained_projections(self) -> bool:
        """Return whether the render stamp names the session's current projection result.

        A missing stamp means that a redraw runs or failed. A stamp for another result means that
        the session changed its projections after the redraw.
        """
        stamp = self._render_stamp
        return stamp is not None and stamp.projection_result is self.runtime.projection_result

    def _selection_available(self) -> bool:
        """Return whether a shown sample can be selected and its values reported.

        Selection needs an open controller, no running job, a figure that shows the retained
        projections, and no changed input other than a bound since they were computed.

        Notes
        -----
        A bound decides only where samples are drawn, so after a bound edit each shown sample still
        holds the model values of its design; see
        :meth:`designoptpy.sso.xray.XRaySession.projection_rows_current`. An edit of a parameter, a
        limit, or a requirement can change those values, so it blocks selection until Update Plot.
        :attr:`ready` keeps the stronger condition, because an export describes the projections as a
        whole.
        """
        return (
            not self._closed
            and self.active_job is None
            and bool(self.runtime.projections)
            and self._figure_shows_retained_projections()
            and self.runtime.projection_rows_current()
        )

    def refresh(self, *, evaluate: bool = True) -> tuple[ProjectionPanel, ...]:
        """Evaluate new projections, or redraw the retained ones, and redraw the box bounds.

        Parameters
        ----------
        evaluate : bool, default=True
            True requests new samples for the pairs of the shown view: ``domain.desired_pairs``, or
            every ordered pair in the matrix view. False redraws the retained projections without
            model evaluation.

        Returns
        -------
        tuple[ProjectionEvaluation | StoredProjectionEvaluation, ...]
            The drawn projection records in the configured order: the new records after a successful
            evaluation, otherwise the retained records.

        Raises
        ------
        ValueError
            If the canvas size or resolution is not a positive finite number, or the source mode
            changed; see :class:`XRayController`.
        RuntimeError
            If ``evaluate`` is true while a background job runs.

        Notes
        -----
        The method does not raise a model error or a rendering error. It stores the error in
        :attr:`last_error` and shows it in the status row, so an interactive window stays usable.
        The session and the figure then keep the earlier projections, so the figure and an export
        describe the same samples. A rendering failure, or a ``desired_pairs`` edit that leaves a
        retained projection without axes, leaves the render stamp invalid: :attr:`ready` is then
        False and :meth:`save` refuses until a later redraw succeeds.

        A redraw without evaluation keeps the samples, so edited model inputs leave them outdated
        until an evaluation replaces them. The canvas draws at once, not at the next idle event,
        because Matplotlib parses texts such as legend labels only while it draws.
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
            True when the redraw shows samples that an evaluation just produced. Only then does the
            text report a pending optimization outcome.

        Returns
        -------
        tuple[str or None, str, bool]
            The optimization outcome or None; the plot text, such as ``Plot completed in 1.2 s: 10
            projections ready. Inside the box: 982 of 1,000 samples are valid (98.2 %).``; and
            whether the outcome is a warning. An outcome exists only for the first plot update after
            a model optimization, and it is a warning when the optimization stopped without
            convergence. The method consumes the outcome, so a later update does not repeat it.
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
        """Return the status sentence on the shown samples inside the solution box.

        For a model source, it is the pooled count of :meth:`_pooled_text`. For stored rows, it is
        the text of :meth:`_stored_box_text`: every stored projection holds the same rows inside the
        box, so those rows count once.

        Returns
        -------
        str
            Text such as ``Inside the solid box, pooled over 10 projections: 982 of 1,000 samples
            are valid (98 %).``, the same sentence as the result line of an export.
        """
        if self._stored_source:
            return self._stored_box_text() or "No stored point lies inside the box."
        # The window and an export state the same pooled count; see _pooled_text.
        return self._pooled_text()

    def _pooled_tallies(self) -> list[tuple[int, int, bool]]:
        """Return the box counts of the projections, each sample set once.

        Returns
        -------
        list of tuple[int, int, bool]
            :func:`_box_counts` of each projection. A transposed pair that reuses the samples of its
            pair shows the same samples again, so then each unordered pair counts once.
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

        Returns
        -------
        str
            Text such as ``Inside the solid box, pooled over 10 projections: 1,452 of 7,483 samples
            are good (19 %).``, or that no sample lies inside the box. The class word is "valid"
            when a projection has physical feasibility requirements, and "good" otherwise. One
            projection has no pooling clause, and an export that draws one box names the
            solution box instead of the solid box.

        Notes
        -----
        Every sample inside the box (see :func:`_box_counts`), in any projection, is a uniform
        sample of the whole box, because its other variables were drawn inside the box. The pooled
        count therefore estimates the share of good designs in the box. It is a sampled estimate,
        not a proof.
        """
        tallies = self._pooled_tallies()
        inside = sum(count for count, _, _ in tallies)
        accepted = sum(count for _, count, _ in tallies)
        box = "solution box" if self._single_box else "solid box"
        if not inside:
            return f"No sample lies inside the {box}."
        word = "valid" if any(physical for _, _, physical in tallies) else "good"
        scope = f", pooled over {len(tallies)} projections" if len(tallies) > 1 else ""
        return (
            f"Inside the {box}{scope}: {accepted:,} of {inside:,} samples are {word} "
            f"({_share_text(accepted, inside)})."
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
            Fraction of the design space that the solution box covered before the optimization; see
            :meth:`_box_coverage`.

        Returns
        -------
        tuple[str, bool] or None
            The text and whether the stop is a convergence. The first line states in plain words why
            the optimization stopped. The second line gives the iteration count, the duration, and
            the box volume before and after. None for a stored-row result, which
            :meth:`_show_stored_optimization_outcome` reports instead.

        Notes
        -----
        A termination reason states why the stochastic search stopped. It is not a proof that every
        design in the box is good, so the text adds no verdict. After a stop without convergence,
        the text states that the shown box is the last candidate of the stopped search.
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

        Returns
        -------
        float
            Product over the variables of the box width divided by the design-space width, in [0,
            1]. It does not depend on the units of the variables.
        """
        fraction = 1.0
        for variable in self.domain.variables:
            fraction *= (variable.box_upper - variable.box_lower) / (
                variable.upper - variable.lower
            )
        return fraction

    def _update_optimization_state(self, freshness: _Freshness | None = None) -> None:
        """Show on the Export tab whether an optimization result is stored and current.

        A stored result that no longer matches the inputs blocks a combined export, so the text
        tells the user how to continue.

        Parameters
        ----------
        freshness : _Freshness or None, default=None
            Freshness of the current event from :meth:`_freshness`. None checks the stored
            optimization result directly.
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
        """Run box Solution Space Optimization (SSO), then evaluate the projections of the new box.

        Optimization changes the session's solution box. With a model, exploration grows the box
        before sampling, and consolidation samples its current bounds. With stored data, trimming
        starts from the valid rows and never grows the box, so regions without rows stay untested.
        The status states why a model optimization stopped, its iteration count, and the box volume
        before and after. Stored-row trimming reports its row counts.

        Raises
        ------
        ValueError
            If the source mode changed; see :class:`XRayController`.
        RuntimeError
            If a background job runs; see the module docstring.

        Notes
        -----
        The method stores an optimization or evaluation failure in :attr:`last_error` and shows it
        in the status row instead of raising it, so the window stays available for correction.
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
        """Set the solution-box bounds of one variable and evaluate new projections.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            Finite bounds with ``lower <= upper``, inside the design-space interval of the variable.

        Raises
        ------
        TypeError
            If ``variable`` is not a non-Boolean integer.
        ValueError
            If ``variable`` is outside the configured design dimensions, the interval violates the
            box constraints of the domain, or the source mode changed; see :class:`XRayController`.
        RuntimeError
            If a background job runs; see the module docstring.
        """

        variable = _record_index(variable, len(self.domain.variables), name="variable")
        self._require_no_active_job()
        bounds = self.domain.solution_box.as_array()
        bounds[:, variable] = (lower, upper)
        self.domain.set_solution_box(bounds)
        self.refresh()

    def set_design_space(self, variable: int, lower: float, upper: float) -> None:
        """Set the design-space interval of one variable and evaluate new projections.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            Finite design-space bounds. They must contain the current solution-box interval.

        Raises
        ------
        TypeError
            If ``variable`` is not a non-Boolean integer.
        ValueError
            If ``variable`` is outside the configured design dimensions, the new design space
            excludes part of the solution box, the bounds fail domain validation, or the source mode
            changed; see :class:`XRayController`.
        RuntimeError
            If a background job runs; see the module docstring.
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
        """Set the acceptance limits of one quantity of interest (QoI) and evaluate new projections.

        The limits apply to raw measures; see the module docstring. An evaluator with an
        ``evaluate`` method returns deficits and owns the limits of its conversion, so the method
        rejects this edit for it.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index.
        lower, upper : float
            Inclusive limits, not NaN, with ``lower <= upper``. ``lower = -inf`` or ``upper = +inf``
            leaves that side unbounded. The method accepts a restrictive infinite limit (``lower =
            +inf`` or ``upper = -inf``). For an active quantity, the deficit conversion then raises
            ValueError, and :meth:`refresh` stores that error in :attr:`last_error`. An inactive
            quantity uses unbounded limits, so its stored limits take effect only when it becomes
            active.

        Raises
        ------
        TypeError
            If ``quantity`` is not a non-Boolean integer.
        ValueError
            If ``quantity`` does not identify a configured QoI, ``lower`` exceeds ``upper``, a limit
            is otherwise invalid, the evaluator has an ``evaluate`` method, or the source mode
            changed; see :class:`XRayController`.
        RuntimeError
            If a background job runs; see the module docstring.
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
        """Activate or deactivate one quantity of interest and evaluate new projections.

        The domain records the change as a model-input edit, so the shown classes follow the new set
        of active requirements.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index.
        active : bool
            Whether this requirement takes part in the good/bad classification.

        Raises
        ------
        TypeError
            If ``quantity`` is not a non-Boolean integer or ``active`` is not Boolean.
        ValueError
            If ``quantity`` is outside the configured requirements, or the source mode changed; see
            :class:`XRayController`.
        RuntimeError
            If a background job runs; see the module docstring.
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
        """Set one shared model parameter and evaluate new projections.

        The parameter applies to every sampled design and can change every raw measure, so the
        method evaluates complete new projections.

        Parameters
        ----------
        parameter : int
            Zero-based design-parameter index.
        value : float
            Finite parameter value for the later model calls.

        Raises
        ------
        TypeError
            If ``parameter`` is not a non-Boolean integer.
        ValueError
            If ``parameter`` is outside the configured records, ``value`` is not finite, or the
            source mode changed; see :class:`XRayController`.
        RuntimeError
            If a background job runs; see the module docstring.
        """

        parameter = _record_index(parameter, len(self.domain.parameters), name="parameter")
        self._require_no_active_job()
        parameters = list(self.domain.parameters)
        parameters[parameter] = replace(parameters[parameter], value=float(value))
        self.domain.set_system_parameters(parameters)
        self.refresh()

    def select_nearest(self, pair: tuple[int, int], x: float, y: float) -> np.ndarray | None:
        """Select the shown sample nearest to a point of one projection.

        The Inspect tab then shows the design variables and the QoI values of the sample, its class,
        its model response, and its physical feasibility state. Raw measures carry their units;
        normalized deficits are dimensionless. A model rejection has no physical feasibility state,
        because the model gave no response. Without physical feasibility requirements, the state is
        "not required". The method then calls each function in ``selection_callbacks`` with its own
        copy of the design.

        Parameters
        ----------
        pair : tuple[int, int]
            Design-variable indices of the projection axes.
        x, y : float
            Point in the design units of the pair.

        Returns
        -------
        ndarray of shape (n_variables,) or None
            Copy of the selected full design. None when the projection does not exist or has no
            samples, while a job runs, and after an edit of an input other than a bound until the
            next plot update.

        Notes
        -----
        The distance is measured in fractions of each axis span, so a variable with large units does
        not dominate the selection. The axes keep the design space of their last draw, so a
        design-space edit changes this measure only after the next draw. New projection evidence
        clears the retained selection.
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

        The method retains the row and its quantities, updates the Inspect tab, places the selection
        rings, and calls each function in ``selection_callbacks`` with its own copy. The caller
        checks that selection is available; see :meth:`select_nearest`.

        Parameters
        ----------
        pair : tuple[int, int]
            Design-variable indices of the projection.
        projection : ProjectionEvaluation or StoredProjectionEvaluation
            Retained projection of ``pair`` with at least one sample.
        row : int
            Zero-based sample row in ``projection``.

        Returns
        -------
        ndarray of shape (n_variables,)
            Copy of the selected full design.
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
        """Remove the selected sample, its values, and its rings."""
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

        Without a sample in that direction, the selection stays. Without a selection, the step
        selects a first sample; see :meth:`_select_first_sample`.

        Parameters
        ----------
        horizontal, vertical : int
            Direction in the projection of the selection: -1, 0, or 1 on each axis.

        Notes
        -----
        The step gives a keyboard path to every sample. It measures distances in fractions of the
        shown axis spans, as a click does. It first looks inside a 90-degree cone around the
        direction, so the step follows the arrow, and then anywhere ahead of the selection.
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
        """Select the sample nearest to the box center of the first projection, on the Inspect tab.

        Outside the Inspect tab, or without samples, nothing changes. The arrow keys step from the
        selected sample, so a keyboard user needs a first selection. The box center lies among the
        samples that the box encloses.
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

        The revert undoes the bound edits since the last plot update, so the user can try a bound
        and go back. It changes no other input, such as a limit or a parameter.
        """
        projections = self.runtime.projections
        if self._closed or not projections:
            return
        space, box = projections[0].design_space, projections[0].solution_box

        def edit() -> None:
            """Install the bounds of the shown samples."""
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

        Notes
        -----
        The revert passes the text of the plotted value through the edit of the field, so it uses
        the same checks and messages as a typed value. Python's ``repr`` writes the shortest text
        that converts back to the same number, so no digit is lost.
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

        Notes
        -----
        Both bounds of the row change in one edit. Two separate edits could clip the first bound at
        the other bound, which is not reverted yet. A reverted design space keeps the box inside it.
        A reverted box that lies outside a changed design space is rejected with a message.
        """
        projections = self.runtime.projections
        if self._closed or not projections:
            return
        source = projections[0].solution_box if box else projections[0].design_space
        lower, upper = float(source.lower[variable]), float(source.upper[variable])
        name = self._variable_name(variable)
        part = "solution box" if box else "design space"

        def edit() -> None:
            """Install the plotted row."""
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

        A marker size changes the display only, so current samples stay current. During a job, the
        next redraw applies the new size.

        Parameters
        ----------
        scale : float or None
            Positive factor on the marker areas. None selects Auto; see :meth:`_auto_marker_scale`.
        """
        self._marker_scale = scale
        if not self._closed and self._active_job is None:
            self.refresh(evaluate=False)

    def _on_share_view_changed(self, shares: bool) -> None:
        """Show sample markers or class shares in grid cells, without model evaluation.

        The choice changes the display only, so current samples stay current, and a save exports the
        shown display. During a job, the next redraw applies the choice.

        Parameters
        ----------
        shares : bool
            True shows the class shares of each projection in grid cells (see :meth:`_plot_shares`).
            False shows one marker per sample.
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
                parts.append(_violation_label(quantities[violated - 1]))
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

        The text states the limits in the units of the shown value, so the user can check the value
        against them. A positive infinite deficit is a model rejection.

        Parameters
        ----------
        deficits : ndarray of shape (n_quantities,)
            Normalized performance deficits of the selected sample.
        dimensionless : bool
            True when the shown values are deficits, so the limits are stated as deficits.

        Returns
        -------
        list of tuple[str, bool or None]
            State text and whether the sample meets the limits. None marks a quantity that is not
            applied or a value that is unavailable.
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
        """Save the combined figure, one image per projection, the results table, and the archive.

        The method requires current projection evidence, a figure that shows it (see the render
        stamp in the module docstring), and a current result for any retained optimization. It does
        all the work before it returns, so a caller without an event loop can use it. The Save
        button and the S key run the same steps but write the files on the background worker; see
        :meth:`_start_save`. :meth:`XRaySession.export_results_workbook` writes the same table as an
        Excel workbook.

        Parameters
        ----------
        directory : str or pathlib.Path or None, default=None
            Parent output directory. None selects ``RESULTS/XRay`` below the current working
            directory.

        Returns
        -------
        pathlib.Path
            New timestamped folder ``XRay-YYYYmmdd-HHMMSS-ffffff``. It holds ``projections.png``,
            one ``plot_axis_x-<name>_y-<name>.png`` per projection, ``results.csv`` when the session
            holds projections, and ``data.npz``. The images have the resolution
            ``render_policy.export_resolution`` gives for the size of ``projections.png``.

        Raises
        ------
        FileExistsError
            If the timestamped folder already exists.
        OSError
            If the directory, an image, the table, or the archive cannot be written.
        ValueError
            If retained evidence is stale, the figure does not show the retained projection result,
            or the size of an export image is not a positive finite number.

        Notes
        -----
        The method checks every image size before it writes a file. No pixel or byte limit applies,
        so an image that does not fit in memory raises the Matplotlib error or ``MemoryError``. A
        failure publishes no incomplete export: the folder appears only with every file. The images
        omit the selection rings, because they mark an interactive choice and not a result.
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

        The Save button and the S key call this method. Matplotlib renders the images on the
        controller thread. The worker then encodes them and writes the table and the archive, so the
        window stays responsive. The controls stay locked as during other jobs, and the progress row
        counts the written files. A failed check or render goes to :attr:`last_error` and the
        status; :meth:`poll_jobs` reports the published folder or the write error. The method
        ignores a request while a job runs or after :meth:`close`.

        Parameters
        ----------
        directory : str or pathlib.Path or None
            Parent output directory, as for :meth:`save`.

        Notes
        -----
        The worker reads only inputs that no other thread changes: the rendered pixels, the image
        sources, a copy of the session with a snapshot of the domain, and one capture of the
        declared inputs, taken at the click. A domain or model edit during the write therefore
        cannot change or reject the saved evidence. An evaluator or sampler without
        ``clone_configuration`` stays shared with the snapshot, but the worker does not read its
        configuration again. An export job cannot be cancelled; see
        :class:`~designoptpy.xray._jobs.XRayJobService`.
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
                """Write the prepared files into a staging folder and publish it, on the worker.

                Parameters
                ----------
                progress : Callable[[int, int], None]
                    Called with the written and the total file counts.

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
        """Give the figure its export layout until the block ends.

        The window shows the legend in a strip outside the figure, but a saved figure must hold its
        own legend and the sampling note of :meth:`_sampling_note`. The method lays out tiles,
        whatever the window size, with one legend tile before the first projection and a note band
        below the projections. The tiles fill at most the full print width (``_EXPORT_WIDTH``),
        with sides from ``_EXPORT_TILE_MIN`` to ``_EXPORT_TILE``, so more tiles take more rows.
        When one row of projections fits that width, the legend takes a narrower column at the end
        of that row (``_ROW_LEGEND_SHARE`` of a tile), so no row holds the legend alone, and one
        projection takes a tile of ``_ALONE_TILE``. In the matrix view, the legend lies in a band
        below the grid, so row ``i`` still holds variable ``i``; a matrix of more than three
        variables has no readable tile at that width and grows wider, with tiles of
        ``_EXPORT_TILE_MIN``. A legend that does not fit one tile also takes the
        slot below it when the last row has a free slot. The figure has the size of its content;
        a portrait export takes the next tall-figure shape (see
        :func:`~designoptpy.core.plotting.style.nearest_shape_size`), and its rows share the
        added height, so it has no blank band. When the dashed current box lies on the solid
        box, the export draws the solid box alone and its texts name it the solution box. When a
        projection is dense at the plot size of the export (see :meth:`_dense_scatter`), a table
        of the class shares inside the box takes one more tile after the projections, and it
        reaches below the last row when one tile is too short for it; see
        :meth:`_draw_share_table`. Every projection of such an export then draws the full box
        stroke above its marks, as a dense single image does. At the end, the method restores the
        window layout and redraws the canvas, so the kept pixels match the window again.
        """
        figure, legend_axes = self.figure, self.legend_axes
        if legend_axes is None:
            yield
            return
        width, height = figure.get_size_inches()
        grid = self._grid_shape
        rows, columns = grid
        # Every export tile has a side from _EXPORT_TILE_MIN to _EXPORT_TILE, whatever the window
        # size, so every saved figure has about the same ratio of text to plot.
        tile = _EXPORT_TILE
        # Overlapping marks hide the mix of classes in a dense projection, so a table of the class
        # shares inside the box takes one tile after the projections.
        table = not self._matrix_view and self._share_table_needed(
            _ALONE_TILE if len(self.axes) == 1 else tile
        )
        if table:
            self._share_table_axes = figure.add_axes((0.0, 0.0, 0.1, 0.1))
            self._share_table_axes.set_axis_off()
        if self._matrix_view:
            # One row and one column per variable, also when the window shows one projection.
            # The legend lies in a band below the grid, so row i holds variable i.
            rows, columns = self._default_grid(len(self.axes))
            self._grid_shape = (rows, columns)
            room = (_EXPORT_WIDTH - 2.0 * _MATRIX_GUTTER) / columns
            tile = max(_EXPORT_TILE_MIN, min(tile, room))
            export_width = tile * columns + 2.0 * _MATRIX_GUTTER
            export_rows = rows
        elif len(self.axes) <= columns and (
            _EXPORT_WIDTH / (len(self.axes) + _ROW_LEGEND_SHARE + table) >= _EXPORT_TILE_MIN
        ):
            # One row of projections: the legend takes a narrower column at the end of the same
            # row, so the export has no row that holds the legend alone. One projection has the
            # plot size of a single-projection image. The row fits the export width.
            units = len(self.axes) + _ROW_LEGEND_SHARE + table
            tile = min(_ALONE_TILE if len(self.axes) == 1 else tile, _EXPORT_WIDTH / units)
            columns = len(self.axes) + 1 + table
            self._grid_shape = (rows, columns)
            export_width = tile * units
            export_rows = 1
        else:
            # The rows hold as many tiles as the export width holds at the smallest tile side,
            # at most the columns of the window.
            columns = min(columns, floor(_EXPORT_WIDTH / _EXPORT_TILE_MIN))
            export_rows = ceil((len(self.axes) + self._legend_tiles() + table) / columns)
            self._grid_shape = (export_rows, columns)
            tile = min(tile, _EXPORT_WIDTH / columns)
            export_width = tile * columns
        # A saved figure shows current evidence, so the dashed current box normally lies on the
        # solid box of the samples. The export then draws the solid box alone, as one clean line,
        # and its texts name it the solution box.
        single = self._boxes_coincide()
        hidden = list(self._box_outlines) if single else []
        titles = (dict(self._full_titles), dict(self._short_titles))
        self._single_box = single
        if single:
            for axes, title in titles[0].items():
                if title.startswith(_TITLE_PREFIX):
                    self._full_titles[axes] = _SINGLE_BOX_PREFIX + title.removeprefix(_TITLE_PREFIX)
            for axes, title in titles[1].items():
                if title.startswith("Solid: "):
                    self._short_titles[axes] = "Box: " + title.removeprefix("Solid: ")
        band = 0.0
        if self._matrix_view:
            # The legend band holds the entries in _MATRIX_LEGEND_COLUMNS columns; each text line
            # takes about 1.75 font sizes at the largest legend size.
            handles, labels = self._export_legend_entries()
            # The result line takes the last column; see _matrix_legend_columns.
            handles.append(Line2D([], [], linestyle="none", marker="none"))
            labels.append(wrap_text_to_limit(self._result_text(), _RESULT_CHARACTERS))
            _, _, lines = self._matrix_legend_columns(handles, labels)
            band = lines * _LEGEND_FONT_RANGE[1] * 1.75 / 72.0 + 2 * _LEGEND_INSET
        # The note on what each projection samples lies in a band below the projections, across
        # the whole width, so the legend keeps a readable size and the note is not squeezed into
        # the narrow legend column.
        # The note uses the full width of the export, so it takes few lines.
        note = self._wrapped_note(self._sampling_note(), export_width - 2 * _LEGEND_INSET)
        footer = (note.count("\n") + 1) * _NOTE_SIZE * 1.3 / 72.0 + 2 * _LEGEND_INSET
        # The share table holds a two-line heading, the column heads, and one row per
        # projection, at least at MINIMUM_TEXT_SIZE (see _draw_share_table). Its tile reaches
        # below the last row of projections when one tile is too short for it.
        extra = 0.0
        if table:
            table_lines = 2 + 1.4 + len(self.axes) + 1
            needed = table_lines * 1.3 * MINIMUM_TEXT_SIZE / 72.0 + _MARGIN_TOP + _LEGEND_INSET
            extra = max(needed - tile, 0.0)
        # The figure has the size of its content, so no blank band lies between the tiles and the
        # note. Many projections can make it taller than sqrt(2) x width: the tiles keep the
        # smallest readable side, _EXPORT_TILE_MIN, and the rows hold no more of them. A portrait
        # export takes the next tall-figure shape; _place_axes gives the added height to the rows.
        export_height = tile * export_rows + extra + band + footer
        if export_height > export_width:
            export_height = nearest_shape_size(
                export_width, export_height, minimum_height=export_height
            )[1]
        figure.set_size_inches(export_width, export_height, forward=False)
        self._footer_inches = footer
        self._legend_band_inches = band
        self._table_extra_inches = extra
        with _plot_style():
            note_text = figure.text(
                0.5,
                (footer - _LEGEND_INSET) / export_height,
                note,
                ha="center",
                va="top",
                fontsize=_NOTE_SIZE,
                color=NEUTRAL_COLOR,
                linespacing=1.3,
            )
        legend_axes.set_visible(True)
        for outline in hidden:
            outline.set_visible(False)
        # The note of an export with the share table says that the marks overlap, so the full box
        # stroke lies above the marks of every projection, as in a dense scatter.
        lifted = [
            line
            for axes in self.axes.values()
            for line in axes.lines
            if table and line.get_zorder() == _BOX_UNDER_ZORDER
        ]
        for line in lifted:
            line.set_zorder(Line2D.zorder)
        try:
            self._place_axes(legend_tile=True)
            # The export tiles can differ in size from the window tiles, so the ticks and the
            # Auto marker size are chosen again for them.
            self._fit_ticks()
            self._rescale_auto_markers()
            # One column first: a legend that does not fit takes a second slot or a larger
            # figure before it splits into two columns.
            with _plot_style():
                fits = self._fit_legend_tile(two_columns=False)
            renderer = cast(Any, figure.canvas).get_renderer()
            one_row = export_rows == 1 and not self._matrix_view
            if not fits and one_row:
                # A one-row export has no slot below its legend, so the figure grows by the
                # missing legend height.
                need = cast(Legend, legend_axes.get_legend()).get_window_extent(renderer).height
                room = legend_axes.get_window_extent(renderer).height
                export_height += (need - room) / figure.dpi + _LEGEND_INSET
                figure.set_size_inches(export_width, export_height, forward=False)
                note_text.set_position((0.5, (footer - _LEGEND_INSET) / export_height))
                self._place_axes(legend_tile=True)
                self._fit_ticks()
                self._rescale_auto_markers()
                with _plot_style():
                    self._fit_legend_tile()
            if one_row and self.axes and legend_axes.get_legend() is not None:
                # The legend and the projection beside it share one vertical center: the shorter
                # of the two moves, inside its tile.
                extent = cast(Legend, legend_axes.get_legend()).get_window_extent(renderer)
                legend_height = extent.height / figure.bbox.height
                legend_top = extent.y1 / figure.bbox.height
                # Every projection of the row has the same height and bottom.
                plot = next(iter(self.axes.values())).get_position()
                if legend_height < plot.height:
                    tile_box = legend_axes.get_position()
                    shift = plot.y0 + 0.5 * (plot.height + legend_height) - legend_top
                    legend_axes.set_position(
                        (tile_box.x0, tile_box.y0 + shift, tile_box.width, tile_box.height)
                    )
                else:
                    lowest = (footer + _MARGIN_BOTTOM) / export_height
                    highest = 1.0 - _MARGIN_TOP / export_height - plot.height
                    middle = legend_top - 0.5 * legend_height
                    bottom = min(max(middle - 0.5 * plot.height, lowest), highest)
                    for axes in self.axes.values():
                        box = axes.get_position()
                        axes.set_position((box.x0, bottom, box.width, box.height))
            if not fits and export_rows > 1 and not self._matrix_view:
                if export_rows * columns >= len(self.axes) + 2 + table:
                    # The legend does not fit one tile, and the last row has a free slot, so the
                    # legend also takes the slot below it. The figure keeps its size.
                    self._legend_rows = 2
                    self._place_axes(legend_tile=True)
                    self._fit_ticks()
                    self._rescale_auto_markers()
                with _plot_style():
                    self._fit_legend_tile()
            _even_legend_markers(legend_axes.get_legend())
            if self._share_table_axes is not None:
                with _plot_style():
                    self._draw_share_table(self._share_table_axes)
            yield
        finally:
            if self._share_table_axes is not None:
                self._share_table_axes.remove()
                self._share_table_axes = None
            note_text.remove()
            self._footer_inches = 0.0
            self._legend_band_inches = 0.0
            self._table_extra_inches = 0.0
            self._legend_rows = 1
            self._single_box = False
            self._full_titles.clear()
            self._full_titles.update(titles[0])
            self._short_titles.clear()
            self._short_titles.update(titles[1])
            for outline in hidden:
                outline.set_visible(True)
            for line in lifted:
                line.set_zorder(_BOX_UNDER_ZORDER)
            legend_axes.set_visible(False)
            self._grid_shape = grid
            figure.set_size_inches(width, height, forward=False)
            self._place_axes()
            self._fit_ticks()
            self._rescale_auto_markers()
            self._background = None
            cast(Any, figure.canvas).draw()

    def _write_export(self, folder: Path, extents: Mapping[tuple[int, int], Bbox]) -> None:
        """Write the images, the results table, and the archive into a new export folder.

        Parameters
        ----------
        folder : pathlib.Path
            New timestamped destination. :func:`_staged_export` publishes it complete or not at all.
        extents : Mapping[tuple[int, int], Bbox]
            Tight bounding box of each projection in inches, from :meth:`_admit_save_canvases`.
        """
        with _staged_export(folder) as staging:
            _write_export_files(staging, self._prepare_export(extents, self.runtime))

    def save_safely(self, directory: str | Path | None = None) -> Path | None:
        """Save as :meth:`save` does, but keep a failure as controller state instead of raising it.

        Parameters
        ----------
        directory : str or pathlib.Path or None, default=None
            Parent output directory forwarded to :meth:`save`.

        Returns
        -------
        pathlib.Path or None
            The new output folder, or None when the save fails. :attr:`last_error` and the status
            row then hold the failure.
        """

        try:
            return self.save(directory)
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)
            return None

    def discard_optimization(self) -> None:
        """Discard the stored optimization result without changing the bounds or the samples.

        The method clears the result and its producing metadata, then redraws the retained
        projections. A combined export then needs only current projections. While a job runs, or
        without a stored result, the method keeps everything and shows a warning.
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

        Returns
        -------
        dict[tuple[int, int], Bbox]
            Tight bounding box of each projection in inches, keyed by its pair, from one draw of the
            export layout at the current figure resolution. A projection without a box has no entry.
            The images of the save crop these boxes.

        Raises
        ------
        ValueError
            If the current canvas, the full export canvas, or a cropped projection has a size or
            resolution that is not a positive finite number.

        Notes
        -----
        Validating every image first means that a save with an invalid image size fails before any
        file is written. No pixel or memory limit applies. The layout does not change until the save
        ends, so the image writer uses these boxes and needs no second draw. The selection rings are
        clipped to their axes, so they cannot enlarge a box.
        """
        self._admit_canvas()
        figure_size = self.figure.get_size_inches()
        dpi = self.render_policy.export_resolution(float(figure_size[0]), float(figure_size[1]))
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
        """Render the figure once for a save and plan one cropped image per projection.

        The method renders the whole figure once at the export resolution of ``render_policy``
        (:meth:`~designoptpy.xray._rendering.XRayRenderPolicy.export_resolution`). The render
        becomes ``projections.png``, and each projection image is a crop of it. Files are named
        after their variable pairs, without invalid filename characters. When two names differ only
        in letter case or are equal, the method adds the pair indices, then a counter. It encodes
        and writes no file; :func:`_write_export_files` does that from the returned record.

        Parameters
        ----------
        extents : Mapping[tuple[int, int], Bbox]
            Tight bounding box of each projection in inches, from :meth:`_admit_save_canvases`. A
            pair without a box gets no image.
        session : XRaySession
            Session whose results the table and the archive store: the live session for
            :meth:`save`, or a copy for :meth:`_start_save`.

        Returns
        -------
        _PreparedExport
            Whole-figure pixels, the source of each image file, ``session``, and one capture of the
            declared inputs of ``session.domain``, taken now on this thread.

        Raises
        ------
        RuntimeError
            If the render does not have the pixel size of the figure at the export resolution.

        Notes
        -----
        Each projection image is a separate render of its projection alone, with a larger plot
        and both axis labels (:meth:`_render_alone`), the key of :meth:`_projection_key`
        beside it, and the note of :meth:`_sampling_note` below. The Matplotlib setting
        ``savefig.bbox="tight"`` crops a saved figure, so ``projections.png`` then comes from its
        own ``savefig`` call.
        """

        figure_width, figure_height = (float(size) for size in self.figure.get_size_inches())
        dpi = self.render_policy.export_resolution(figure_width, figure_height)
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
            face = mpl.rcParams["savefig.facecolor"]
            face = self.figure.get_facecolor() if face == "auto" else face
            background = cast(
                tuple[int, int, int, int], tuple(round(255 * value) for value in to_rgba(face))
            )
            images: list[tuple[str, tuple[int, int, int, int] | _KeyedImage | bytes]] = []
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
                key = self._projection_key(pair, dpi, face)
                render = self._render_alone(pair, dpi)
                # The note spans the projection and its key.
                width = (render.shape[1] + key.shape[1]) / dpi + _KEY_GAP
                note = self._note_pixels(self._sampling_note(pair), width, dpi, face)
                images.append((filename, _KeyedImage(render, key, note)))
        finally:
            for ring, visible in zip(markers, shown, strict=True):
                ring.set_visible(visible)
        # The writers compare this capture, so a worker never reads shared collaborators again.
        return _PreparedExport(
            pixels,
            dpi,
            tuple(images),
            background,
            session,
            capture_configuration(session.domain),
        )

    def _projection_key(self, pair: tuple[int, int], dpi: float, face: object) -> np.ndarray:
        """Render the key of one single-projection image of an export.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based horizontal and vertical variables of the projection.
        dpi : float
            Export resolution in dots per inch (DPI). Positive and finite.
        face : object
            Matplotlib color of the figure background.

        Returns
        -------
        ndarray of shape (rows, columns, 4)
            Red, green, blue, and alpha (RGBA) bytes of the key, cropped to the entries of
            :meth:`_projection_key_entries`.
        """
        kept_handles, kept_labels = self._projection_key_entries(pair)
        # The class shares of a dense projection form a second block, headed by a text without
        # a mark; see _projection_key_entries.
        split = next(
            (
                index
                for index, handle in enumerate(kept_handles)
                if isinstance(handle, Line2D)
                and handle.get_marker() == "none"
                and handle.get_linestyle() == "None"
            ),
            len(kept_handles),
        )
        stream = io.BytesIO()
        with _plot_style():
            figure = Figure(facecolor=cast(Any, face))
            FigureCanvasAgg(figure)
            # Both blocks anchor in figure fractions, which the tight crop of savefig keeps
            # consistent; the default anchor, the figure box, moves with the crop.
            options = {
                "loc": "upper left",
                "bbox_to_anchor": (0.0, 1.0),
                "bbox_transform": figure.transFigure,
                "frameon": False,
                "borderaxespad": 0.0,
                "fontsize": _KEY_SIZE,
                "markerscale": _KEY_SIZE / 9.0,
                "handler_map": self._legend_handlers,
                **dict(self.domain.legend_options),
            }
            legend: Legend = cast(Any, figure).legend(
                kept_handles[:split], kept_labels[:split], **options
            )
            _even_legend_markers(legend)
            if split < len(kept_handles):
                # The heading starts at the key column, half a line below the first block, so the
                # two blocks read apart.
                cast(Any, figure).canvas.draw()
                above = legend.get_window_extent()
                gap = 0.5 * _KEY_SIZE * figure.dpi / 72.0
                shares: Legend = cast(Any, figure).legend(
                    kept_handles[split + 1 :],
                    kept_labels[split + 1 :],
                    **{
                        **options,
                        "bbox_to_anchor": figure.transFigure.inverted().transform(
                            (above.x0, above.y0 - gap)
                        ),
                        "title": kept_labels[split],
                        "title_fontsize": _KEY_SIZE,
                        "alignment": "left",
                    },
                )
                _even_legend_markers(shares)
            figure.savefig(
                stream, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.02, facecolor=face
            )
        stream.seek(0)
        return _png_pixels(stream)

    def _projection_key_entries(self, pair: tuple[int, int]) -> tuple[list[Any], list[str]]:
        """Return the handles and texts of the key of one single-projection image of an export.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based horizontal and vertical variables of the projection.

        Returns
        -------
        tuple of (list, list[str])
            Legend handles and their texts, in key order.

        Notes
        -----
        The key holds the entries of :meth:`_export_legend_entries`: the classes that this
        projection draws, each with its number of marks in this projection; the valid (or good)
        class also with 0 marks, so the key shows that it is missing; the box entries, the
        band outside the design space, and the enlarged marks when this projection has any. A
        matrix tile lists only what it draws: a scatter tile its class markers, and a share tile
        of the upper triangle its class hatches and the shade levels, without counts. The note
        below the image states the box bounds; see :meth:`_sampling_note`. Above
        ``_DENSE_SAMPLES`` marks, the marks overlap, so a scatter key ends with the samples inside
        the box and the share of each class among them; see :meth:`_inside_counts`.
        """
        axes = self.axes[pair]
        handles, labels = self._export_legend_entries()
        if self._matrix_view:
            handles, labels = self._matrix_tile_entries(handles, labels, pair[0] > pair[1])
        # Marks of each drawn class, over its interleaved and lifted layers, as a DesignOptRs
        # projection export counts them.
        counts: dict[str, int] = {}
        for collection in axes.collections:
            rows = np.shape(collection.get_offsets())[0]
            if (
                isinstance(collection, PathCollection)
                and rows
                and not str(collection.get_label()).startswith("_")
            ):
                key = _class_key(collection)
                counts[key] = counts.get(key, 0) + rows
        lifted = any(collection.get_zorder() == _LIFTED_ZORDER for collection in axes.collections)
        # The valid (or good) class always has an entry, with the count 0 when the projection
        # draws none, so the key shows which class is missing.
        valid = next(
            (
                collection
                for collection in axes.collections
                if isinstance(collection, PathCollection) and collection.get_gid() == _VALID_GID
            ),
            None,
        )
        if valid is not None and not (self._matrix_view or self._share_view):
            valid_key = _class_key(valid)
            counts.setdefault(valid_key, 0)
            if not any(
                isinstance(handle, PathCollection) and _class_key(handle) == valid_key
                for handle in handles
            ):
                handles.insert(0, valid)
                labels.insert(0, valid_key[:1].upper() + valid_key[1:])
        kept_handles: list[Any] = []
        kept_labels: list[str] = []
        for handle, label in zip(handles, labels, strict=True):
            first = handle[0] if isinstance(handle, tuple) else handle
            if isinstance(first, PathCollection) and _class_key(first) not in counts:
                continue
            if label.startswith("Enlarged") and not lifted:
                continue
            if isinstance(handle, PathCollection) and not self._share_view:
                # The count stays on the line of the word before it.
                text = f"{label.replace(chr(10), ' ')}\x00({counts[_class_key(handle)]:,})"
                label = wrap_text_to_limit(text, _LEGEND_CHARACTERS).replace("\x00", " ")
            kept_handles.append(handle)
            kept_labels.append(label)
        if self._dense_scatter(pair):
            inside, total = self._inside_counts(pair)
            noun = "point" if self._stored_source else "sample"
            name = "solution box" if self._single_box else "solid box"
            blank = Line2D([], [], linestyle="none", marker="none")
            kept_handles.append(blank)
            kept_labels.append(f"Inside the {name}: {total:,} {noun}{'' if total == 1 else 's'}")
            physical = _box_counts(self._panel(pair))[2]
            texts = _class_share_texts(inside, total) if total else {}
            for key, handle, text in _share_classes(handles, labels, inside, physical):
                if total:
                    share = texts[key]
                    kept_handles.append(blank if handle is None else handle)
                    kept_labels.append(
                        wrap_text_to_limit(f"{text}:\x00{share}", _LEGEND_CHARACTERS).replace(
                            "\x00", " "
                        )
                    )
        return kept_handles, kept_labels

    def _panel(self, pair: tuple[int, int]) -> ProjectionPanel:
        """Return the retained projection of a variable pair.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based horizontal and vertical variables of a shown projection.

        Returns
        -------
        ProjectionEvaluation or StoredProjectionEvaluation
            The projection of ``pair``.
        """
        return next(item for item in self.runtime.projections if item.dimensions == pair)

    def _dense_scatter(self, pair: tuple[int, int], side: float = _SINGLE_PLOT_SIDE) -> bool:
        """Return whether a projection draws more marks than read one by one on its plot.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based horizontal and vertical variables of a shown projection.
        side : float, default=_SINGLE_PLOT_SIDE
            Side of the square plot, in inches. Positive. The default is the plot of a
            single-projection image, which is dense above ``_DENSE_SAMPLES`` marks.

        Returns
        -------
        bool
            True when the projection is a scatter, not share cells, and its samples or shown rows
            per square inch of plot exceed ``_DENSE_DENSITY``. The key of a single image, or the
            table of a combined export, then lists the share of each class inside the box, and the
            note says so.
        """
        if self._share_view or (self._matrix_view and pair[0] > pair[1]):
            return False
        projection = self._panel(pair)
        shown = (
            projection.source_row_indices
            if isinstance(projection, StoredProjectionEvaluation)
            else projection.samples
        )
        return len(shown) / side**2 > _DENSE_DENSITY

    def _share_table_needed(self, tile: float) -> bool:
        """Return whether a combined export needs the table of :meth:`_draw_share_table`.

        Parameters
        ----------
        tile : float
            Side of an export tile, in inches. Positive. The plot side is the tile without the
            margins of :meth:`_place_axes`.

        Returns
        -------
        bool
            True when the Samples display is shown and at least one projection is dense at that
            plot side.
        """
        if self._share_view or self._matrix_view or not self.axes:
            return False
        side = min(tile - _MARGIN_LEFT - _MARGIN_RIGHT, tile - _MARGIN_BOTTOM - _MARGIN_TOP)
        return any(self._dense_scatter(pair, max(side, 0.1)) for pair in self.axes)

    def _inside_counts(self, pair: tuple[int, int]) -> tuple[dict[str, int], int]:
        """Count the samples inside the box of one projection by class.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based horizontal and vertical variables of a shown projection.

        Returns
        -------
        tuple of (dict[str, int], int)
            Samples inside or on the box by class, and their number (:func:`_box_counts`, as in
            the title). The performance classes give each sample one class: ``"good"`` (always
            present), the identifier ``f"{_REQUIREMENT_GID}{k}"`` of each violated requirement
            ``k``, and ``"rejected"`` (model rejected); their counts add up to the number of
            samples. ``"infeasible"`` counts the physically infeasible samples of every class.
            A class other than ``"good"`` has an entry only with at least one sample. The key and
            the table round the performance shares together (largest-remainder method, at the
            coarsest precision that gives each class with samples at least one unit and keeps
            each text within one unit), so they add up to exactly 100 %; see
            :func:`_class_share_texts`.

        Notes
        -----
        A bad sample counts with the requirement that its mark shows (see
        ``marker_colors_criterion``), so a share describes what the plot shows. A model-rejected
        row has no model result, so it has no performance. Physical feasibility is a separate
        question, so its share overlaps the others: a physically infeasible sample that is also
        bad has a ring around its requirement mark.
        """
        projection = self._panel(pair)
        inside = _inside_box(projection)
        rejected = (
            np.zeros(len(inside), dtype=bool)
            if projection.model_rejected is None
            else np.asarray(projection.model_rejected, dtype=bool)
        )
        good = np.asarray(projection.is_good, dtype=bool) & ~rejected
        violated = np.asarray(projection.requirement_violated, dtype=int)
        if self.domain.marker_colors_criterion is None:
            violated = np.minimum(violated, 1)
        # A bad sample without a requirement index counts with the first requirement.
        requirement = np.where(good | rejected, 0, np.maximum(violated, 1))[inside]
        counts = {"good": int(np.count_nonzero(inside & good))}
        for number in np.unique(requirement[requirement > 0]):
            counts[f"{_REQUIREMENT_GID}{number}"] = int(np.count_nonzero(requirement == number))
        for key, mask in (
            ("rejected", rejected),
            ("infeasible", ~np.asarray(projection.is_feasible, dtype=bool)),
        ):
            if np.any(inside & mask):
                counts[key] = int(np.count_nonzero(inside & mask))
        return counts, int(np.count_nonzero(inside))

    def _share_rule(self, pairs: Sequence[tuple[int, int]]) -> str:
        """Return the note sentences that say which shares of :meth:`_inside_counts` add up.

        Parameters
        ----------
        pairs : Sequence[tuple[int, int]]
            Shown projections whose shares the key or the table lists.

        Returns
        -------
        str
            One or two sentences. The rejected class and the physically infeasible share are
            named only when a listed projection has such a sample inside its box.
        """
        classes = {key for pair in pairs for key in self._inside_counts(pair)[0]}
        parts = ["good", "the violated requirements"]
        if "rejected" in classes:
            parts.append("rejected rows" if self._stored_source else "model rejected")
        total = (
            " and ".join(parts) if len(parts) == 2 else ", ".join(parts[:-1]) + f", and {parts[-1]}"
        )
        rule = f"{total[:1].upper()}{total[1:]} add up to 100 %."
        if "infeasible" in classes:
            rule += " The physically infeasible share overlaps them."
        return rule

    def _draw_share_table(self, axes: Axes) -> None:
        """Draw the share of each class inside the box of each projection as a table.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Tile of the table, without axis lines; see :meth:`_place_axes`.

        Notes
        -----
        A dense projection hides the mix of its classes under overlapping marks. The table counts
        as the projection keys do (:meth:`_inside_counts`). It has one row per projection: its two
        variables, the samples inside the box, and the share of each class among them, in
        percent. The good column has a word as its heading; each other class column has the legend
        mark of its class. The physically infeasible column comes last, after a wider gap,
        because its share overlaps the others. The text takes the legend font size and shrinks,
        to ``MINIMUM_TEXT_SIZE`` at least, until the table fits its tile.
        """
        axes.clear()
        axes.set_axis_off()
        axes.set_xlim(0.0, 1.0)
        axes.set_ylim(0.0, 1.0)
        handles, labels = self._export_legend_entries()
        counts = {pair: self._inside_counts(pair) for pair in self.axes}
        physical = any(_box_counts(self._panel(pair))[2] for pair in self.axes)
        classes = _share_classes(
            handles, labels, {key for inside, _ in counts.values() for key in inside}, physical
        )

        def name(label: str) -> str:
            # The axis label without its unit.
            return re.sub(r"\s*\[[^\]]*\]\s*$", "", label)

        rows: list[list[str]] = []
        for pair, projection in self.axes.items():
            inside, total = counts[pair]
            # An absent class counts as an empty class, so its cell has the row's decimals.
            every_class = {**{key: 0 for key, _, _ in classes}, **inside}
            texts = _class_share_texts(every_class, total) if total else {}
            # The heading names the unit, so a cell holds the number alone.
            shares = [texts[key].removesuffix(" %") if total else "" for key, _, _ in classes]
            pair_name = f"{name(projection.get_xlabel())}, {name(projection.get_ylabel())}"
            rows.append([pair_name, f"{total:,}", *shares])
        box = "solution box" if self._single_box else "solid box"
        heading = f"Share (%) of the samples inside the {box}"
        # A class column without a mark has its name as the heading.
        header = ["Projection", "In box"] + [
            text if handle is None else "" for _, handle, text in classes
        ]
        legend = self.legend_axes.get_legend() if self.legend_axes is not None else None
        largest = (
            legend.get_texts()[0].get_fontsize() if legend and legend.get_texts() else _KEY_SIZE
        )
        renderer = cast(Any, self.figure.canvas).get_renderer()
        extent = axes.get_window_extent(renderer)
        room_width = extent.width * 72.0 / self.figure.dpi
        room_height = extent.height * 72.0 / self.figure.dpi

        def width(text: str, size: float) -> float:
            # Drawn width of one text, in points.
            pixels = renderer.get_text_width_height_descent(
                text, FontProperties(size=size), ismath="$" in text
            )[0]
            return float(pixels) * 72.0 / self.figure.dpi

        size = float(largest)
        while True:
            gap = 0.5 * size
            columns = [
                max(width(text, size) for text in column)
                for column in zip(header, *rows, strict=True)
            ]
            # A class column is at least as wide as its header mark.
            columns[2:] = [max(column, size) for column in columns[2:]]
            # gaps[index] lies before column index + 1. A wider gap sets the overlapping
            # physically infeasible column apart.
            gaps = [gap] * (len(columns) - 1)
            for index, (key, _, _) in enumerate(classes):
                if key == "infeasible":
                    gaps[index + 1] = 2.0 * gap
            lines = (
                heading
                if width(heading, size) <= room_width
                else heading.replace(" inside", "\ninside", 1)
            )
            pitch = 1.3 * size
            needed = (lines.count("\n") + 1.4 + len(rows) + 1) * pitch
            if (sum(columns) + sum(gaps) <= room_width and needed <= room_height) or (
                size <= MINIMUM_TEXT_SIZE
            ):
                break
            size = max(size - 0.5, MINIMUM_TEXT_SIZE)
        lefts = [sum(columns[:index]) + sum(gaps[:index]) for index in range(len(columns))]
        y = room_height
        axes.text(
            0.0,
            1.0,
            lines,
            ha="left",
            va="top",
            fontsize=size,
            linespacing=1.25,
            transform=axes.transAxes,
        )
        y -= (lines.count("\n") + 1.4) * pitch
        for index, text in enumerate(header):
            if not text:
                continue
            x, align = (
                (lefts[0], "left")
                if index == 0
                else (lefts[1] + columns[1], "right")
                if index == 1
                else (lefts[index] + 0.5 * columns[index], "center")
            )
            axes.text(
                x / room_width,
                (y - 0.5 * pitch) / room_height,
                text,
                ha=align,
                va="center",
                fontsize=size,
            )
        area = _LEGEND_MARKER_AREA * (size / 9.0) ** 2
        for index, (_, handle, _) in enumerate(classes):
            if handle is None:
                continue
            center = lefts[index + 2] + 0.5 * columns[index + 2]
            mark = PathCollection(
                handle.get_paths(),
                sizes=[area],
                offsets=[(center / room_width, (y - 0.5 * pitch) / room_height)],
                offset_transform=axes.transAxes,
                facecolors=handle.get_facecolor()[:1],
                edgecolors=handle.get_edgecolor()[:1],
                linewidths=np.atleast_1d(handle.get_linewidth())[:1],
            )
            mark.set_transform(IdentityTransform())
            axes.add_collection(mark)
        for row in rows:
            y -= pitch
            for index, text in enumerate(row):
                if index == 0:
                    x, align = lefts[0], "left"
                elif index == 1:
                    x, align = lefts[1] + columns[1], "right"
                else:
                    x, align = lefts[index] + 0.5 * columns[index], "center"
                axes.text(
                    x / room_width,
                    (y - 0.5 * pitch) / room_height,
                    text,
                    ha=align,
                    va="center",
                    fontsize=size,
                )

    def _note_pixels(self, note: str, width: float, dpi: float, face: object) -> np.ndarray:
        """Render the note of one single-projection image of an export.

        Parameters
        ----------
        note : str
            Note text of :meth:`_sampling_note`.
        width : float
            Width that the note may take, in inches. Positive.
        dpi : float
            Export resolution in dots per inch (DPI). Positive and finite.
        face : object
            Matplotlib color of the figure background.

        Returns
        -------
        ndarray of shape (rows, columns, 4)
            Red, green, blue, and alpha (RGBA) bytes of the note, cropped to its text, with the
            font size and color of the note of a whole export.
        """
        # The note wraps outside the plot style, which writes the bounds in another form.
        text = self._wrapped_note(note, width)
        stream = io.BytesIO()
        with _plot_style():
            figure = Figure(facecolor=cast(Any, face))
            FigureCanvasAgg(figure)
            figure.text(
                0.0,
                1.0,
                text,
                ha="left",
                va="top",
                multialignment="center",
                fontsize=_NOTE_SIZE,
                color=NEUTRAL_COLOR,
                linespacing=1.3,
            )
            figure.savefig(
                stream, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.02, facecolor=face
            )
        stream.seek(0)
        return _png_pixels(stream)

    def _matrix_tile_entries(
        self, handles: list[Any], labels: list[str], shares: bool
    ) -> tuple[list[Any], list[str]]:
        """Return the matrix legend entries that one tile draws, for the key of its single image.

        Parameters
        ----------
        handles, labels : list
            Entries of :meth:`_export_legend_entries` in the matrix view, one text per handle.
        shares : bool
            True for a share tile of the upper triangle, False for a scatter tile.

        Returns
        -------
        tuple of (list, list[str])
            A scatter tile keeps the class markers and drops the shade levels, the unclear and pale
            hatches, and their heading. A share tile keeps the class hatches and the shades under
            the heading of the Class shares display, and its box bounds lose the dotted guide,
            because the bounds are cell edges there.
        """
        heading = next(
            (index for index, text in enumerate(labels) if text.startswith("Upper triangle")),
            None,
        )
        boxes = next(
            (index for index, text in enumerate(labels) if text.startswith("Solution box")),
            len(labels),
        )
        kept_handles, kept_labels = [], []
        for index, (handle, label) in enumerate(zip(handles, labels, strict=True)):
            if isinstance(handle, tuple) and isinstance(handle[1], Patch):
                # A class entry: its marker beside its area; a tile draws one of the two.
                handle = handle[1] if shares else handle[0]
            in_shades = heading is not None and heading <= index < boxes
            if in_shades and not shares:
                continue
            if index == heading:
                label = label.replace("Upper triangle, share", "Share").replace("\n", " ")
                label = wrap_text_to_limit(label, _LEGEND_CHARACTERS)
            if shares and label.startswith("Box bounds"):
                handle = Line2D([], [], linestyle="none", marker="none")
            kept_handles.append(handle)
            kept_labels.append(label)
        return kept_handles, kept_labels

    def _render_alone(self, pair: tuple[int, int], dpi: float) -> np.ndarray:
        """Render one projection without the other tiles, larger and with both axis labels.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based horizontal and vertical variables of a projection of the export layout.
        dpi : float
            Export resolution in dots per inch (DPI). Positive and finite.

        Returns
        -------
        ndarray of shape (rows, columns, 4)
            Red, green, blue, and alpha (RGBA) bytes of the tight box of the projection.

        Notes
        -----
        A single image stands alone in a report, so its plot grows until the tight box is
        ``_SINGLE_HEIGHT`` high, with the text sizes of the export. The ticks are chosen again
        for the larger plot, and the title takes its full form; a stored-data title states the
        box result instead of the shown rows, which the note counts. A matrix tile shows only the
        labels of the outer tiles, but a single image must name both axes, so both labels are
        shown. The other axes and the figure texts are hidden during the render. The method
        restores every position, tick, and visibility before it returns.
        """
        axes = self.axes[pair]
        hidden = [
            item
            for item in (*self.figure.axes, *self.figure.texts)
            if item is not axes and item.get_visible()
        ]
        labels = [(label, label.get_visible()) for label in (axes.xaxis.label, axes.yaxis.label)]
        position = axes.get_position()
        title = (axes.get_title(), axes.title.get_fontsize())
        width, height = self.figure.get_size_inches()
        canvas = cast(Any, self.figure.canvas)
        try:
            for item in hidden:
                item.set_visible(False)
            for label, _ in labels:
                label.set_visible(True)
            # The larger plot has room for the full title, which a dense grid may shorten.
            full = self._full_titles.get(axes, title[0])
            projection = next(
                (item for item in self.runtime.projections if item.dimensions == pair), None
            )
            if self._stored_source and projection is not None:
                # A single stored image states the box result in its title, as a model image
                # does, and its note counts the shown rows. Its rows inside the box in its two
                # variables are the rows inside the box in every variable; see _box_counts.
                inside, accepted, physical = _box_counts(projection)
                prefix = _SINGLE_BOX_PREFIX if self._single_box else _TITLE_PREFIX
                full = prefix + (
                    f"{accepted:,} of {inside:,} {'valid' if physical else 'good'}"
                    f" ({_share_text(accepted, inside)})"
                    if inside
                    else "no point"
                )
            axes.set_title(full, fontsize=_TITLE_SIZE)
            # A draw places the labels that were hidden, so the tight box holds them.
            canvas.draw()
            extent = cast(Bbox, axes.get_tightbbox(canvas.get_renderer())).transformed(
                self.figure.dpi_scale_trans.inverted()
            )
            # The text bands keep their size, so the plot side grows by the missing height.
            side = position.height * height + max(_SINGLE_HEIGHT - extent.height, 0.0)
            axes.set_position(
                (_MARGIN_LEFT / width, _MARGIN_BOTTOM / height, side / width, side / height)
            )
            self._set_ticks(axes, pair)
            canvas.draw()
            extent = cast(Bbox, axes.get_tightbbox(canvas.get_renderer())).transformed(
                self.figure.dpi_scale_trans.inverted()
            )
            stream = io.BytesIO()
            self.figure.savefig(stream, format="png", dpi=dpi, bbox_inches=extent)
        finally:
            axes.set_position(position)
            axes.set_title(title[0], fontsize=title[1])
            self._set_ticks(axes, pair)
            for item in hidden:
                item.set_visible(True)
            for label, visible in labels:
                label.set_visible(visible)
        stream.seek(0)
        return _png_pixels(stream)

    def show(self, *, block: bool | None = None) -> None:
        """Maximize the window on the configured monitor and optionally run the Qt event loop.

        The window uses monitor ``domain.monitor`` (one-based), or the last monitor when fewer
        exist.

        Parameters
        ----------
        block : bool or None, default=None
            True runs the event loop until the last window closes. False returns at once. None
            blocks except in an interactive Python session, which keeps the prompt available.

        Notes
        -----
        An event loop that already runs, for example in a host application, already serves this
        window, so the method does not start another. Qt's ``offscreen`` platform has no user who
        could close the window, so the method never blocks there.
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
        """Request cancellation of the running job and close the window.

        A model function can run past the job deadline, but its isolated result is discarded, so a
        late return cannot change this controller or its replacement. A save job has no deadline and
        ignores cancellation. A second call returns at once.

        Parameters
        ----------
        wait : bool or None, default=None
            True waits until the worker returns, and False does not wait. None waits until the
            worker returns or the job deadline passes; for a save job, until its folder is
            published.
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
        """Release a closing window without waiting on user functions."""
        self.close(wait=False)

    def cancel_background_job(self) -> bool:
        """Request cancellation of the running projection or optimization job.

        Returns
        -------
        bool
            True when an unfinished job received the request.

        Notes
        -----
        Cancellation is cooperative. Projection work checks the request between evaluation batches
        and between variable pairs. Optimization checks it before each evaluator batch and after the
        optimizer returns; the job then ends without a proposal. A save job cannot be cancelled,
        because it publishes its folder in its last step. The method then returns False and shows a
        warning.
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
        """Create the generator of one model computation from a new child seed.

        Returns
        -------
        numpy.random.Generator
            New generator seeded with one integer in ``[0, 2**63 - 1)``, drawn from the controller
            generator. A worker advances only this generator, so it never shares a generator with
            the controller thread.
        """
        seed = int(self._generator.integers(0, np.iinfo(np.int64).max))
        return np.random.default_rng(seed)

    def _require_no_active_job(self) -> None:
        """Raise RuntimeError while a background job runs.

        The worker evaluates a copy of the inputs with the same model object. A synchronous
        evaluation at the same time would call that model from two threads, and an input edit would
        make the running job obsolete. The method also raises ValueError after a source-mode change;
        see :meth:`_require_source_mode`.
        """
        self._require_source_mode()
        if self._active_job is not None:
            raise RuntimeError(
                "an X-Ray background job is running; wait for it or cancel it before model work"
            )

    def _require_source_mode(self) -> None:
        """Raise ValueError when the domain changed between a model source and stored data.

        A model window and a stored-data window have different controls, so a new source mode needs
        a new controller.
        """
        if (self.domain.sample_data is not None) != self._stored_source:
            raise ValueError("an X-Ray window keeps its source mode; create a new controller")

    def _start_job(self, kind: XRayJobKind) -> None:
        """Submit a projection evaluation or an optimization to the background worker.

        A projection job evaluates the pairs of the requested view, or else of the shown view. The
        method draws a child seed for the worker, locks the controls that change model inputs, and
        reports a submission error in the status. It ignores the request while a job runs or after
        :meth:`close`.

        Parameters
        ----------
        kind : XRayJobKind
            ``PROJECTION_EVALUATION`` or ``OPTIMIZATION``.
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
        """Read the worker events and apply them on the controller thread.

        The method ignores the events of other jobs and shows progress events. After a final event,
        it unlocks the controls and applies the outcome: a cancellation shows a status, a timeout or
        a failure goes to :attr:`last_error`, and a completed result is committed. A completed
        export records its parent folder as the save directory. A Qt event loop calls this method on
        a timer; a caller without an event loop calls it directly.

        Raises
        ------
        RuntimeError
            If called from a thread other than the one that created the controller.

        Notes
        -----
        A revision counts the changes to model inputs. The method discards a completed result, with
        a status message, when the domain identity or revision differs from those of the producing
        domain of the result, for example after a direct domain edit during the job.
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

        A projection result redraws the figure with its samples. An optimization result updates the
        bound fields and starts a projection job for the new box.

        Parameters
        ----------
        result : XRayProjectionResult | XRayOptimizationResult
            Completed worker result whose producing domain matches the current domain.
        seconds : float
            Duration of the job in seconds. The status reports it.

        Raises
        ------
        ValueError
            If the session rejects the result, or the canvas size is not a positive finite number.

        Notes
        -----
        The outcome of a model optimization waits until the plot update that follows it completes.
        The status then reports both, so the redraw does not hide the termination reason. An
        optimization changes only the solution box, and the projection job that follows redraws the
        figure, so the method moves only the box overlays in between.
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
        """Show the row counts of a stored-row trimming result and the limits of that evidence.

        A stored-data optimization evaluates no new design. Rows inside the box that are not valid,
        or a trimming search that is incomplete or does not report completion, give a warning.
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
        """Lock or unlock the controls that change model inputs.

        Parameters
        ----------
        active : bool
            True unlocks the model-edit controls and disables Cancel. False does the opposite, so
            Cancel works only while a job runs.
        """
        self.window.set_controls_enabled(active)

    def _build_window(self) -> None:
        """Create the projection figure, its canvas, the window, and the event connections.

        The grid comes from the pairs of the first view: ``domain.desired_pairs`` with at most
        ``domain.maximum_number_of_plots_per_row`` columns, or one row and one column per variable
        in the matrix view. The window shows the legend in a strip above the grid, so it stays
        visible while the grid scrolls. A shown window later chooses its own column count; see
        :meth:`_on_grid_changed`. The figure is not registered with ``matplotlib.pyplot``, so no
        global plotting state changes.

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
            Zero-based tile, row by row. In the normal view, the tile is the position. In the matrix
            view, pair ``(j, i)`` takes tile ``i * n + j`` of the ``n`` by ``n`` grid, so the
            projections skip the diagonal tiles, which hold the class-share profiles.
        """
        if not self._matrix_view:
            return position
        column, row = list(self.axes)[position]
        return row * len(self.domain.variables) + column

    def _plot_profile(self, axes: Axes, variable: int) -> None:
        """Draw the class shares along one design variable on its diagonal tile of the matrix view.

        The tile divides the design space of the variable into bins. In each bin, stacked areas from
        0 to 100 % show the share of each sample class: valid (or good) at the bottom, then each
        violated requirement, then physically infeasible, then model rejected. The fills use the
        class styles of :meth:`_share_styles`. The profile shows where along the variable each
        requirement starts to fail, and so which bound of the box it limits. Solid black lines mark
        the box of the shown samples, and gray bands lie outside the design space.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Diagonal axes of the variable. The method clears them.
        variable : int
            Zero-based design-variable index.

        Notes
        -----
        The samples come from the projections ``(variable, j)`` of the column of the variable. There
        the variable spans its design space, and every other variable except ``j`` lies inside the
        box. Only samples with variable ``j`` inside the box count, so every counted sample has all
        other variables inside the box. The column holds each other variable once, so no sample
        counts twice. For stored rows, one projection of the column holds every such row. A bin with
        fewer than ``_PROFILE_MINIMUM`` samples shows no area, because a share of very few samples
        varies too much.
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
            spine.set(visible=True, color=_OUTSIDE_EDGE, linewidth=0.8)
        axes.tick_params(direction="out", length=3, labelsize=_TICK_SIZE, pad=3, color="0.5")
        name = _axis_label(record.display_name, record.unit)
        axes.set_title(f"Class share along {name}", fontsize=_TITLE_SIZE, pad=4)
        self._full_titles[axes] = f"Class share along {name}"
        self._short_titles[axes] = "Class shares"
        label_options = dict(self.domain.axis_labels_options)
        if "size" not in label_options:
            label_options.setdefault("fontsize", _LABEL_SIZE)
        axes.set_xlabel(name, **cast(dict[str, Any], label_options))
        self._set_profile_ticks(axes, variable)
        axes.xaxis.set_major_formatter(
            ExactDecimalFormatter(useMathText=True)
            if tick_formatter(lower, upper) is None
            else EngFormatter(sep="", useMathText=True)
        )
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

        This is the Class shares display; see the module docstring. The class collections stay in
        the axes for the legend and the selection, but they are hidden.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that already hold the styled class collections of the projection.
        projection : ProjectionEvaluation
            Projection whose samples the cells count.

        Notes
        -----
        For ``n`` samples, the design space of the two plotted variables splits into about ``k =
        round(sqrt(n / _CELL_SAMPLES))`` cells per axis, clipped to [5, 24]. A cell then holds about
        ``_CELL_SAMPLES`` samples, so the sampling noise of a share stays below the width of a shade
        level. :meth:`_figure_box_cells` and :func:`_cell_edges` choose the cells across the box.
        The note of an export states the mean count per cell, so the reader can judge the noise.

        Each cell takes one of six levels of green by its share of good (valid) samples: all good,
        75 to 99 %, 50 to 74 %, 25 to 49 %, under 25 %, or none (white). A cell with fewer than
        ``_PROFILE_MINIMUM`` samples is plain gray, so it differs from a cell with no good sample.

        In every cell that is not all good, the hatch of the most frequent failure shows which class
        limits that region: a violated requirement, physical infeasibility (an infeasible and bad
        sample counts as infeasible), or a rejected row. Where at least half of the samples are
        good, the hatch is pale (``_LIGHT_HATCH_ALPHA``), so the green stays the main signal. A
        failure with count ``a`` is the most frequent only when it leads the next count ``b`` by at
        least ``2 sqrt(a + b)``, about two standard deviations of the difference of two multinomial
        counts. Otherwise the cell shows one small gray cross (unclear). A cell with one failure
        kind shows it.
        """
        x, y = projection.dimensions
        # A stored panel holds full-dimensional rows; a sampled projection can hold its pair only.
        projected = (
            not isinstance(projection, StoredProjectionEvaluation)
            and projection.samples_are_projected
        )
        sample_x, sample_y = (0, 1) if projected else (x, y)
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

            One path fills and hatches all cells in one pass, which is much faster than one patch
            per cell.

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
                Matplotlib hatch. The empty text draws no hatch.
            alpha : float, default=1.0
                Opacity of the path, in [0, 1].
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
            # by at least 2 sqrt(a + b) for counts a and b. Otherwise the cell shows an unclear
            # cross, so a near tie that sampling could flip draws no false pattern.
            ordered = np.sort(tallies, axis=0)
            first, second = ordered[-1], ordered[-2] if len(numbers) > 1 else np.zeros(size)
            # A single observed failure kind is the only candidate, so it is shown.
            clear = (second == 0) | ((first - second) >= 2.0 * np.sqrt(first + second))
            dominant = np.where(
                clear, np.asarray(numbers)[np.argmax(tallies, axis=0)], _MIXED_FAILURES
            )
            mixed = (
                _MIXED_FAILURES,
                {"edgecolor": _MIXED_COLOR, "alpha": _UNCLEAR_ALPHA},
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

        Returns
        -------
        int
            The finest of ``_BOX_CELLS``, ..., 3, 2 cells across the box for which a cell of every
            projection keeps about ``_MIN_CELL_SAMPLES`` samples, or 1 (no minimum) when none does.

        Notes
        -----
        A finer grid shows more spatial detail, and a coarser one gives each share more support. The
        smallest value over the projections applies to every tile, so the tiles of one figure
        compare cell for cell.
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

        Returns
        -------
        str
            The mean over the projections of the mean count of the cells with a share, rounded to
            whole samples with a thousands separator, such as ``104``.
        """
        counts = [count for count in self._cell_samples if count > 0]
        return f"{round(float(np.mean(counts))) if counts else 0:,}"

    def _share_shade(self, level: int) -> tuple[float, float, float]:
        """Return the fill color of one good-share level of the Class shares display.

        Parameters
        ----------
        level : int
            Index into ``_SHARE_TINTS``: 0 for all good, then 75 to 99 %, 50 to 74 %, 25 to 49 %,
            and 1 to 24 % good, and 5 for none good.

        Returns
        -------
        tuple of float
            Red, green, and blue in [0, 1]: the good color mixed with white by ``_SHARE_TINTS``, so
            a larger share of good samples is a stronger green.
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
            requirement is ``k`` (1 for every bad sample when ``marker_colors_criterion`` is None),
            -1 for a physically infeasible sample, and -2 for a model-rejected row.

        Notes
        -----
        The projections draw an infeasible and bad sample as a ring around a shape. A share needs
        one class per sample, so such a sample counts as physically infeasible: no performance
        requirement can repair it. A feasible bad sample without a requirement index counts with the
        first requirement.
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
            physically infeasible (-1), and model rejected (-2). Each entry holds the class number
            of :meth:`_sample_classes`, Matplotlib fill keywords, and the legend text.

        Notes
        -----
        A fill takes the face color of the class markers, translucent and without an outline, so the
        shares stay lighter than markers. Each requirement has its own hatch (``_SHARE_HATCHES``) in
        a darker shade of its color, so the classes stay apart without color, as the marker shapes
        keep them apart in the Samples display. Physically infeasible shares are white with a dense
        hatch in the ring color, the area version of the open ring. Rejected rows are light gray.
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
            "infeasible", (BAD_COLOR, INFEASIBLE_RING_COLOR, "Physically infeasible")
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

        The horizontal ticks follow the rule of the projections for the tile size, so the profile
        and the projections of its column show the same ticks. The vertical axis is a share, with
        ticks at 0, 50, and 100 %.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Diagonal axes of the matrix view, at their current size.
        variable : int
            Zero-based design-variable index of the diagonal tile.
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

        The axes of the earlier view are cleared and hidden. The caller redraws the projections.

        Parameters
        ----------
        matrix : bool
            True for the matrix view, False for the normal view.

        Notes
        -----
        A hidden window keeps the figure size of the default grid, so a save of the new view keeps
        the tile size. A shown window sizes the canvas from its panel.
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

        The module docstring gives the order of the candidate results. While a job runs, the view
        stays, and the window selects the shown view again.

        Parameters
        ----------
        matrix : bool
            True requests the matrix view, False the normal view.

        Notes
        -----
        A current candidate is preferred, so a view change never replaces current samples with
        outdated ones. An outdated candidate is still preferred to an evaluation, because an
        evaluation would also apply input edits that the user did not yet submit with Update Plot.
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
        """End a view change whose job ended without a result, and show the shown view again."""
        if self._requested_view is None:
            return
        self._requested_view = None
        if self._window is not None:
            self._window.show_view(self._matrix_view, tuple(self.axes))

    def _admit_canvas(self) -> XRayRenderPlan:
        """Validate the current canvas size and resolution before drawing.

        The method stores the validated plan of ``render_policy`` in :attr:`last_render_plan`.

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
            True places the legend axes as an export shows them; see :meth:`_export_layout`. False
            lays out the projections only, as the window shows them.

        Notes
        -----
        Each projection is a square, so the grid compares the projections at one scale. The
        single-projection view is the exception: the canvas then holds one wide tile, and its
        projection takes the full width. Every projection takes this tile, so each keeps the tile
        size for its ticks and markers, but only the chosen projection is visible. A step to another
        projection therefore changes only which axes are visible. An export shows every projection.

        The margins have fixed physical sizes, because tick labels and axis labels keep their font
        size when the canvas changes. A proportional margin would crop the labels on a small canvas.
        An automatic layout would measure every text at each resize, which costs time. The legend
        tile has no tick labels, so it uses the whole tile with a small inset.
        """
        rows, columns = self._grid_shape
        lead = self._legend_tiles() if legend_tile else 0
        # A tall legend tile also takes the slot below it; see _export_layout.
        span = self._legend_rows if lead else 1
        # The class-share table of an export takes the tile after the last projection.
        table = self._share_table_axes if legend_tile else None
        if lead:
            rows = ceil((len(self.axes) + lead + (table is not None) + span - 1) / columns)
        # The matrix export holds the legend in a band below the grid.
        band_legend = legend_tile and self._matrix_view and self.legend_axes is not None
        width, height = (float(value) for value in self.figure.get_size_inches())
        top = _MARGIN_TOP
        # An export reserves a band at the bottom for its note, and a matrix export a legend band
        # above it; see _export_layout.
        footer = self._footer_inches
        band = self._legend_band_inches if band_legend else 0.0
        # The share table of an export may reach below the last row; see _export_layout.
        extra = self._table_extra_inches if table is not None else 0.0
        # A one-row export gives its legend tile a smaller share of the row than a projection, and
        # puts it after the projections, as the key beside a single-projection image.
        trail = bool(lead) and rows == 1
        share = _ROW_LEGEND_SHARE if trail else 1.0
        # A saved matrix keeps a gutter at both sides for its outer labels; see _MATRIX_MARGINS.
        gutter = _MATRIX_GUTTER if band_legend else 0.0
        tile_width = (width - 2.0 * gutter) / (columns - lead + lead * share)
        legend_width = share * tile_width
        tile_height = (height - footer - band - extra) / rows
        if band_legend:
            # The rows of a matrix export keep about the pitch of the columns, with a small gap
            # for the titles; any height left over lies between the grid and the legend band.
            tile_height = min(tile_height, _MATRIX_ROW_PITCH * tile_width)

        def left_of(column: int) -> float:
            """Return the left edge of a grid column, in inches."""
            if trail:
                # Only a table column comes after the narrower legend column.
                return column * tile_width - (tile_width - legend_width) * max(
                    column - len(self.axes), 0
                )
            return gutter + column * tile_width - (tile_width - legend_width) * min(column, lead)

        # A saved matrix has no gap for axis labels between most tiles, so its plots take more of
        # the column pitch; see _MATRIX_MARGINS.
        margin_left, margin_right = (
            _MATRIX_MARGINS if band_legend else (_MARGIN_LEFT, _MARGIN_RIGHT)
        )
        horizontal = tile_width - margin_left - margin_right
        vertical = tile_height - _MARGIN_BOTTOM - top
        side = max(min(horizontal, vertical), 0.1)
        # The single-projection view shows one large projection in a wide tile, so its plot
        # takes the full tile width instead of a square. An export keeps square plots.
        focus = None if legend_tile else self._focused_tile()
        wide = focus is not None
        plot_width = max(horizontal, 0.1) if wide else side
        plot_height = max(vertical, 0.1) if wide else side
        tiles: list[Axes | None] = list(self.axes.values())
        if trail and self.legend_axes is not None:
            tiles.append(self.legend_axes)
        elif lead and self.legend_axes is not None:
            tiles[:0] = [self.legend_axes]
            for below in range(1, span):
                tiles.insert(below * columns, None)
        if table is not None:
            tiles.append(table)
        if band_legend and self.legend_axes is not None:
            self.legend_axes.set_position(
                (
                    _LEGEND_INSET / width,
                    (footer + _LEGEND_INSET) / height,
                    max(width - 2.0 * _LEGEND_INSET, 0.1) / width,
                    max(band - 2.0 * _LEGEND_INSET, 0.1) / height,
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
                    (left_of(column) + margin_left + (horizontal - side) / 2.0) / width,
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
            if axes is table:
                axes.set_position(
                    (
                        (left_of(column) + _LEGEND_INSET) / width,
                        (height - (row + 1) * tile_height - extra + _LEGEND_INSET) / height,
                        max(tile_width - 2.0 * _LEGEND_INSET, 0.1) / width,
                        max(tile_height + extra - top - _LEGEND_INSET, 0.1) / height,
                    )
                )
                continue
            if axes is self.legend_axes:
                left = left_of(column) + _LEGEND_INSET
                bottom = height - (row + span) * tile_height + _LEGEND_INSET
                axes.set_position(
                    (
                        left / width,
                        bottom / height,
                        max(legend_width - 2.0 * _LEGEND_INSET, 0.1) / width,
                        max(span * tile_height - top - _LEGEND_INSET, 0.1) / height,
                    )
                )
                continue
            left = left_of(column) + margin_left + (horizontal - plot_width) / 2.0
            bottom = (
                height - (row + 1) * tile_height + _MARGIN_BOTTOM + (vertical - plot_height) / 2.0
            )
            axes.set_box_aspect(None if wide else 1)
            axes.set_position(
                (left / width, bottom / height, plot_width / width, plot_height / height)
            )
            self._show_outer_labels(axes, pairs[id(axes)], wide, export=legend_tile)
        # A square plot is centered in its tile, so half the spare height lies above it.
        self._title_room = top + (vertical - plot_height) / 2.0
        self._fit_titles(margin_right)

    def _fit_titles(self, margin: float = _MARGIN_RIGHT) -> None:
        """Fit the titles of the projections and profiles inside their tiles.

        A title is centered on its plot and may use the plot width and the right margin
        ``margin`` (in inches) on each side. Above the plot it may use the height that
        :meth:`_place_axes` leaves (``_title_room``). The method tries the title forms in this
        order, each at ``_TITLE_SIZE``, the axis-label size: the full title on one line, the full
        title on two lines, the compact title (``Solid:`` in place of ``Inside the solid box:``)
        on one line and then on two, and the short title (the share alone, such as
        ``Solid: 19 % good``, the shown-row count of stored rows, or ``Class shares`` on the
        diagonal) on one line and then on two. The first form that fits is used. Only when no
        form fits, as in a dense matrix view, does the text shrink: the form that fits the
        largest size is used, at that size, but at least
        :data:`~designoptpy.core.plotting.style.MINIMUM_TEXT_SIZE`.

        Notes
        -----
        Every title of the figure takes one size and one form, so no title looks more important.
        The method estimates the width of a line from its characters (``_TITLE_CHARACTER_WIDTH``
        font sizes per character) and the height of a title from its lines
        (``_TITLE_LINE_HEIGHT`` font sizes per line). An estimate needs no text layout, so a
        resize stays fast.
        """
        width = float(self.figure.get_size_inches()[0])
        titled = [
            axes
            for axes in (*self.axes.values(), *self._diagonal_axes)
            if axes.get_visible() and axes.get_title()
        ]

        def form(axes: Axes, level: int) -> str:
            """Return the title of one axes in form 0 (full), 1 (compact), or 2 (short)."""
            full = self._full_titles.get(axes, axes.get_title().replace("\n", " "))
            if level == 2:
                return self._short_titles.get(axes, _compact_title(full))
            return _compact_title(full) if level == 1 else full

        def fitting(level: int, wrap: bool) -> float:
            """Return the largest common title size for one title form, up to _TITLE_SIZE."""
            size = _TITLE_SIZE
            for axes in titled:
                text = _wrap_title(form(axes, level)) if wrap else form(axes, level)
                room = (axes.get_position().width * width + 2.0 * margin) * 72.0
                # The math markup of a variable name draws fewer characters than it holds.
                longest = max(
                    len(re.sub(r"\\[A-Za-z]+|[${}_^]", "", line)) for line in text.split("\n")
                )
                size = min(size, room / (_TITLE_CHARACTER_WIDTH * max(longest, 1)))
                lines = text.count("\n") + 1
                if lines > 1:
                    height = (self._title_room * 72.0 - _TITLE_PAD) / (_TITLE_LINE_HEIGHT * lines)
                    size = min(size, height)
            return size

        candidates = [(level, wrap) for level in range(3) for wrap in (False, True)]
        sizes = [fitting(level, wrap) for level, wrap in candidates]
        # The first form that keeps the full size, or else the form that shrinks least.
        best = next(
            (index for index, size in enumerate(sizes) if size >= _TITLE_SIZE),
            max(range(len(sizes)), key=lambda index: sizes[index]),
        )
        level, wrap = candidates[best]
        size = max(sizes[best], MINIMUM_TEXT_SIZE)
        for axes in titled:
            text = form(axes, level)
            axes.set_title(_wrap_title(text) if wrap else text)
            axes.title.set_fontsize(size)
            axes.title.set_linespacing(1.25)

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

        Notes
        -----
        In the matrix view, every tile of a row shares its vertical variable, so only the leftmost
        projection of a row shows the vertical label. A saved matrix shows the horizontal labels
        only in its bottom row. The window grid scrolls vertically, so its bottom row can lie out of
        view; every tile of the window therefore keeps its horizontal label. The tick labels stay on
        every tile, because each tile has its own bounds to read.
        """
        x, y = pair
        last = len(self.domain.variables) - 1
        matrix = self._matrix_view and not wide
        axes.xaxis.label.set_visible(not matrix or not export or y == last)
        axes.yaxis.label.set_visible(not matrix or x == (0 if y != 0 else 1))

    def _legend_tiles(self) -> int:
        """Return the number of export tiles before the first projection.

        Returns
        -------
        int
            1 for the legend tile, or 0 in the matrix view, where the legend takes a column at the
            right, so row ``i`` keeps variable ``i`` on its vertical axes.
        """
        return 0 if self._matrix_view else 1

    def _focused_tile(self) -> int | None:
        """Return the projection that the single-projection view shows, or None for the grid.

        Returns
        -------
        int or None
            Zero-based index into :attr:`axes` in the single-projection view of an open window, else
            None.
        """
        return None if self._window is None else self._window.focused_projection()

    def _on_grid_changed(self, rows: int, columns: int, resized: bool) -> None:
        """Place the tiles on the grid that a shown window chose for its panel size.

        A narrow panel uses fewer columns of readable tiles, and a short panel uses more columns, so
        the tiles stay as large as the panel allows.

        Parameters
        ----------
        rows, columns : int
            Positive grid shape. The grid holds every projection, or the one tile of the
            single-projection view.
        resized : bool
            True when the visible canvas changes size right after this report. Its resize event then
            places the tiles at the new size.

        Notes
        -----
        When the canvas size changes, its resize event places the tiles and redraws, so the method
        stores only the shape. For an unchanged size, or a hidden canvas, the method places the
        tiles and requests a redraw itself. One layout pass therefore runs per grid change, at the
        final size. In the single-projection view, a report with the same one-tile grid can show
        another projection, so the method then always places the tiles.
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

        The coverage ``c`` is the summed normal marker area divided by the plot area, both in square
        points. Above ``_AUTO_COVERAGE``, the factor is ``_AUTO_COVERAGE / c``, so the markers cover
        that share of the plot area again. It stays at least ``_AUTO_SMALLEST``, or at least the
        Tiny factor when ``c`` exceeds ``_AUTO_DENSE_COVERAGE``. Below ``_AUTO_SPARSE_COVERAGE``,
        the factor is the Large factor. Otherwise it is 1 (Normal).

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes with their sample markers, at their current size on the canvas.
        applied : float
            Positive factor that the markers of the axes use now. Their areas divided by it give the
            normal areas.

        Returns
        -------
        float
            Positive marker factor.

        Notes
        -----
        Above ``_AUTO_COVERAGE``, the markers of random samples overlap so much that most shapes
        touch another shape. ``_AUTO_SMALLEST`` is the smallest factor at which the shapes can still
        be read. Above ``_AUTO_DENSE_COVERAGE``, no shape can be read anyway, so tiny markers with
        thin edges show the share of each class as a fine texture instead. Below
        ``_AUTO_SPARSE_COVERAGE``, for example on the large tile of the single-projection view,
        normal markers look sparse and their shapes are hard to see. Only the display changes: every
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

        Auto finds the factor of each projection with :meth:`_auto_marker_scale` and applies the
        smallest of them to every projection. The method multiplies the marker areas by the ratio of
        the new factor to the applied one, so no projection needs a new plot. A fixed size choice
        keeps its factor.

        Notes
        -----
        One factor per figure keeps one marker size across the projections, so a reader cannot take
        a size difference for a density difference. The densest projection decides, so no projection
        gets markers too large for its samples.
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
        """Draw one projection with the sample classes of ``plot_projection``.

        :func:`designoptpy.sso.plotting.plot_projection` decides which rows are valid, violate a
        requirement, are physically infeasible, or are model rejected, so the window and the library
        plots apply one rule. The method then restyles the classes, draws the solid box of the shown
        samples, and sets the title: the samples inside that box and how many are good (valid, with
        physical feasibility requirements); see :func:`_box_counts`. A stored-row title counts the
        shown rows instead. In the Class shares display, and in the upper triangle of the matrix
        view, :meth:`_plot_shares` draws cells in place of the markers.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Destination axes for the pair of the projection.
        panel : ProjectionEvaluation or StoredProjectionEvaluation
            Retained projection: samples, classes, model rejections, and the one-based
            ``requirement_violated`` index of each bad row. A stored panel is converted once into a
            ``ProjectionEvaluation`` of its rows.

        Notes
        -----
        Drawing reads the retained ``requirement_violated`` indices, which the session computed with
        the color criterion of the domain, and draws no random numbers, so a redraw cannot recolor
        samples. With the criterion None, every violated row is one class in one common color.

        The window changes these defaults of the library plot. The domain plot options still
        override each of them, and model-rejected rows use the bad-sample options. Green means good
        and red means bad, as in every DesignOptPy figure (:mod:`designoptpy.core.plotting.style`).

        - Valid samples are green filled circles with a darker edge of their fill color.
        - Physically infeasible samples are open rings in a darker red. The open shape separates
          them from the valid circles also in grayscale. A row that also violates a requirement
          shows its requirement shape inside the larger ring.
        - Each violated requirement has its own filled marker shape and color, so a reader who
          cannot separate the colors can still separate the classes; see ``requirement_marker``. The
          quantity records set the colors. A missing color, and the one common bad class, use red.
        - Model-rejected samples are dark gray open squares. Such a row has no model result, so it
          is neither good nor bad.
        - Thin gray dotted guides extend the bounds of the solid box behind the samples.

        The classes have about the same marker area, so no class looks more frequent only because
        its marker is larger. Among the requirement classes, the most frequent one lies lowest, so a
        rare class stays visible. A dense class is drawn in up to ``_DRAW_LAYERS`` interleaved
        layers (see :func:`_interleave_layers`), so in a crowded region each class shows about in
        proportion to its count. When a box holds only a few samples that are not good (at most
        ``_RARE_FAILURES``, or ``_RARE_SHARE`` of its samples), :func:`_lift_inside_box` draws them
        above every layer, so the title count of a nearly clean box can be checked by eye. Many such
        samples stay interleaved, because lifting them would hide the good samples and draw a false
        edge at the box outline.
        """

        projection = (
            panel.as_projection_evaluation()
            if isinstance(panel, StoredProjectionEvaluation)
            else panel
        )
        quantities = self.domain.quantities_of_interest
        colors: tuple[object, ...] = tuple(item.violation_color for item in quantities)
        labels = tuple(
            wrap_text_to_limit(_violation_label(item), _LEGEND_CHARACTERS) for item in quantities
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
            interval_options=self._interval_style(),
            fix_navigation=False,
        )
        # plot_projection returns the classes in a fixed order: physically infeasible, one per
        # requirement, model rejected (only with a rejected row), and valid. A configured label
        # can rename a class, so the positions identify the classes.
        infeasible_artist, valid_artist = artists[0], artists[-1]
        valid_artist.set_gid(_VALID_GID)
        infeasible_artist.set_gid(_INFEASIBLE_GID)
        rejected_rows = projection.model_rejected
        rejected_artist = (
            artists[-2]
            if rejected_rows is not None and bool(np.any(rejected_rows)) and len(artists) > 2
            else None
        )
        if rejected_artist is not None:
            rejected_artist.set_gid(_REJECTED_GID)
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
        # A box without failures: a failure mark on its outline lies outside it.
        clean = 0 < inside == accepted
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
                elif artist is not valid_artist and clean:
                    variables = self.domain.variables
                    _lift_at_outline(
                        axes,
                        artist,
                        (float(box.lower[x]), float(box.upper[x])),
                        (float(box.lower[y]), float(box.upper[y])),
                        (
                            _OUTLINE_MARGIN
                            * (1.0 + 2.0 * _AXIS_PADDING)
                            * (variables[x].upper - variables[x].lower),
                            _OUTLINE_MARGIN
                            * (1.0 + 2.0 * _AXIS_PADDING)
                            * (variables[y].upper - variables[y].lower),
                        ),
                    )
                _interleave_layers(axes, artist, layers)
        outline = (
            [box.lower[x], box.upper[x], box.upper[x], box.lower[x], box.lower[x]],
            [box.lower[y], box.lower[y], box.upper[y], box.upper[y], box.lower[y]],
        )
        box_style = {
            "color": "black",
            "linewidth": _SAMPLE_BOX_WIDTH,
            **dict(self.domain.plot_options_box),
        }
        if shares or self._dense_scatter((x, y)):
            # Share cells have no marks to keep. In a dense scatter the marks overlap, the key
            # counts the classes inside the box, and the whole outline above them shows the box.
            cast(Any, axes).plot(*outline, **box_style)
        else:
            # The full stroke lies below the samples, so a mark on the outline keeps its shape.
            # A thin centerline above the samples keeps the outline continuous among the marks.
            cast(Any, axes).plot(*outline, **{"zorder": _BOX_UNDER_ZORDER, **box_style})
            cast(Any, axes).plot(*outline, **{**box_style, "linewidth": _BOX_CENTER_WIDTH})
        inside, accepted, physical = _box_counts(projection)
        noun = "point" if self._stored_source else "sample"
        title = (
            f"{_TITLE_PREFIX}{accepted:,} of {inside:,} {'valid' if physical else 'good'}"
            f" ({_share_text(accepted, inside)})"
            if inside
            else f"{_TITLE_PREFIX}no {noun}"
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
        """Collect one legend entry per drawn sample class and show the legend in the strip.

        A projection can lack a class that another projection shows, so the legend collects the
        classes over all projections. A class without samples has no entry. Each requirement class
        has its own entry, also when two requirements share a violation text. The order is the valid
        class, the other classes in drawing order, the combined mark of :meth:`_compound_entry`,
        then the solid box of the shown samples, the dashed current box, the selection ring, and the
        band outside the design space. The Class shares display and the matrix view add the shade
        levels and the failure hatches. The strip icons come from the drawn artists, so they show
        the plotted shapes and colors. The hidden ``legend_axes`` hold the same legend for an
        export; see :meth:`_fit_legend_tile`.

        Notes
        -----
        Both box entries are needed, because the two boxes separate after an edit, and the reader
        must know which one the samples describe. The texts name what a mark means, not what a click
        does, because a click has another meaning on each tab. Matplotlib parses label texts only
        during layout, so the method lays out the hidden legend: an invalid label then fails in this
        redraw, before the window shows it.
        """
        legend_axes = self.legend_axes
        if legend_axes is None:
            return
        legend_axes.clear()
        legend_axes.set_axis_off()
        self._legend_entries = ([], [])
        # Requirement classes can share a violation text, so each one is keyed by its identifier
        # (gid) and keeps its own entry. Other classes are keyed by their label.
        entries: dict[str, Any] = {}
        texts: dict[str, str] = {}
        for axes in self.axes.values():
            for artist in axes.collections:
                label = str(artist.get_label())
                gid = str(artist.get_gid() or "")
                class_key = gid if gid.startswith(_REQUIREMENT_GID) else label
                # A drawn marker is preferred: the share tiles of the matrix hide theirs, and a
                # legend copies the visibility of its handle.
                if (
                    np.shape(artist.get_offsets())[0]
                    and not label.startswith("_")
                    and (
                        class_key not in entries
                        or (artist.get_visible() and not entries[class_key].get_visible())
                    )
                ):
                    entries[class_key] = artist
                    texts[class_key] = label
        if not entries:
            self.window.legend_strip.set_entries([])
            return
        valid_labels = ("valid design", "good design")
        keys = sorted(entries, key=lambda class_key: texts[class_key] not in valid_labels)
        handles = [entries[class_key] for class_key in keys]
        # Every legend text starts with a capital letter, also the class names of the library
        # plot, such as "physically infeasible".
        labels = [texts[class_key][:1].upper() + texts[class_key][1:] for class_key in keys]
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
            # The shade counts the accepted samples: valid with physical feasibility
            # requirements, else good (see _box_counts), as the title and the note say.
            word = "valid" if any(physical for _, _, physical in self._pooled_tallies()) else "good"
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
                        markeredgewidth=_CROSS_LINE_WIDTH,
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
                # A requirement class finds its area by its number, because texts can repeat.
                areas_by_number = {number: Patch(**style) for number, style, _ in styles}
                areas_by_text = {text: Patch(**style) for _, style, text in styles}
                for index, text in enumerate(labels):
                    handle = handles[index]
                    gid = "" if isinstance(handle, tuple) else str(handle.get_gid() or "")
                    area = (
                        areas_by_number.get(int(gid[len(_REQUIREMENT_GID) :]))
                        if gid.startswith(_REQUIREMENT_GID)
                        else areas_by_text.get(text)
                    )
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
        handles.append(Patch(facecolor=_OUTSIDE_COLOR, edgecolor=_OUTSIDE_EDGE, linewidth=0.8))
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

    def _fit_legend_tile(self, *, two_columns: bool = True) -> bool:
        """Draw the export legend with the largest font size that fits its tile.

        Without a configured font size, the legend uses the largest size in ``_LEGEND_FONT_RANGE``
        that fits the tile, so it fills a large tile and never covers the labels of the next
        projection. Every entry of a legend tile wraps at one width, the width of the tile without
        the key column, so the entries of one legend have one shape in every export. When one
        column does not fit at the smallest size, the legend tries two columns. In the matrix
        view, the columns of the legend band spread over its width and start at one height. The
        export legend omits the selection ring, because saved images omit it. When the two boxes
        coincide, it shows one box entry, because the export then draws the solid box alone (see
        :meth:`_export_layout`). Its last entry is the result text of :meth:`_result_text`, except
        for one model projection, whose title states it.

        Parameters
        ----------
        two_columns : bool, default=True
            False keeps one column, also when it does not fit.

        Returns
        -------
        bool
            True when the legend fits its tile, or when the legend options set the font size.
        """
        legend_axes = self.legend_axes
        if legend_axes is None or not self._legend_entries[0]:
            return True
        handles, labels = self._export_legend_entries()
        # The title of a single model projection states its result already.
        single = len(self.axes) == 1 and not self._stored_source
        result = "" if single else self._result_text()
        if result:
            # The result of the figure, without a mark, as the last legend entry.
            handles.append(Line2D([], [], linestyle="none", marker="none"))
            labels.append(
                wrap_text_to_limit(result.replace(" %", "\x00%"), _RESULT_CHARACTERS).replace(
                    "\x00", " "
                )
            )
        options = self._legend_options()
        if self._matrix_view:
            # The legend band below the matrix holds the entries in columns.
            handles, labels, _ = self._matrix_legend_columns(handles, labels)
            options = {"ncols": _MATRIX_LEGEND_COLUMNS, **options}
        if "fontsize" in options or "prop" in options:
            cast(Any, legend_axes).legend(handles, labels, **options)
            return True
        # A legend wider than its tile would cover the labels of the next projection, and a
        # taller one the projection below it.
        renderer = cast(Any, self.figure.canvas).get_renderer()
        room = legend_axes.get_window_extent(renderer)
        smallest, largest = _LEGEND_FONT_RANGE
        sizes = np.arange(largest, smallest - 0.25, -0.5)

        def draw(size: float, texts: list[str], choice: dict[str, Any]) -> bool:
            # Draw the legend at one font size and return whether it fits its tile.
            legend = cast(Any, legend_axes).legend(
                handles, texts, **{"fontsize": size, "markerscale": size / 9.0, **choice}
            )
            if self._matrix_view:
                # The band columns start at one height, whatever their entry heights. Matplotlib
                # has no public option for this, so the private box is changed when it exists.
                if hasattr(legend, "_legend_handle_box"):
                    legend._legend_handle_box.align = "top"
                else:
                    _warn_baseline_legend_columns()
            extent = legend.get_window_extent(renderer)
            return bool(extent.width <= room.width and extent.height <= room.height)

        if self._matrix_view:
            # The columns spread over the full width of the band.
            options = {"mode": "expand", **options}
            size = next((size for size in sizes if draw(size, labels, options)), smallest)
            return draw(size, labels, options)

        def wrapped(size: float, columns: int) -> list[str]:
            # Every entry wraps at one width: the width of a legend column without its key,
            # measured in the font of the legend.
            points = (room.width * 72.0 / self.figure.dpi) / columns - (
                (columns - 1) / columns * mpl.rcParams["legend.columnspacing"] * size
            )
            # The key column, and the border padding that the legend keeps without a frame.
            points -= (
                mpl.rcParams["legend.handlelength"]
                + mpl.rcParams["legend.handletextpad"]
                + 2.0 * mpl.rcParams["legend.borderpad"] / columns
            ) * size
            limit = points * self.figure.dpi / 72.0 - 1.0
            font = FontProperties(size=size)

            def fits(line: str) -> bool:
                text = line.replace("\x00", " ")
                width = renderer.get_text_width_height_descent(text, font, ismath="$" in text)[0]
                return bool(width <= limit)

            texts = []
            for label in labels:
                # No break splits a percent from its number.
                words = label.replace("\n", " ").replace(" %", "\x00%").split(" ")
                lines = [words[0]]
                for word in words[1:]:
                    if fits(f"{lines[-1]} {word}"):
                        lines[-1] = f"{lines[-1]} {word}"
                    else:
                        lines.append(word)
                texts.append("\n".join(lines).replace("\x00", " "))
            return texts

        # The largest font size that fits wins; two columns only when one column does not fit
        # at the smallest size.
        for columns in (1, 2) if two_columns else (1,):
            choice = options if columns == 1 else {"ncols": 2, **options}
            for size in sizes:
                if draw(size, wrapped(size, columns), choice):
                    return True
        return draw(smallest, wrapped(smallest, 1), options)

    def _matrix_legend_columns(
        self, handles: list[Any], labels: list[str]
    ) -> tuple[list[Any], list[str], int]:
        """Arrange the matrix legend entries in columns of one group each.

        Parameters
        ----------
        handles, labels : list
            Matrix export entries of :meth:`_export_legend_entries`, optionally followed by the
            result line, one text per handle.

        Returns
        -------
        tuple of (list, list[str], int)
            Handles and texts padded with empty entries, so that a legend of
            ``_MATRIX_LEGEND_COLUMNS`` columns, which fills one column after the other, gives each
            group its own column: the sample classes, the shade levels under their heading, the
            hatch and box marks, and the result line. Then the largest number of text lines of a
            column. Without a shade heading, the entries stay as they are.
        """
        heading = next(
            (index for index, text in enumerate(labels) if text.startswith("Upper triangle")),
            None,
        )
        if heading is None:
            lines = sum(label.count("\n") + 1 for label in labels)
            return handles, labels, ceil(lines / _MATRIX_LEGEND_COLUMNS)
        # The shade levels are plain patches without a hatch.
        shades = heading + 1
        while (
            shades < len(labels)
            and isinstance(handles[shades], Patch)
            and not handles[shades].get_hatch()
        ):
            shades += 1
        # The result line is the last entry, without a mark.
        last = handles[-1]
        blank = isinstance(last, Line2D) and str(last.get_linestyle()).lower() == "none"
        result = len(labels) - (1 if blank else 0)
        groups = [
            range(heading),
            range(heading, shades),
            range(shades, result),
            range(result, len(labels)),
        ]
        rows = max(len(group) for group in groups)
        padded_handles: list[Any] = []
        padded_labels: list[str] = []
        for group in groups:
            for slot in range(rows):
                if slot < len(group):
                    padded_handles.append(handles[group[slot]])
                    padded_labels.append(labels[group[slot]])
                else:
                    padded_handles.append(Line2D([], [], linestyle="none", marker="none"))
                    padded_labels.append("")
        lines = max(sum(labels[index].count("\n") + 1 for index in group) for group in groups)
        return padded_handles, padded_labels, max(lines, rows)

    def _export_legend_entries(self) -> tuple[list[Any], list[str]]:
        """Return the legend entries of an export, without its result line.

        Returns
        -------
        tuple of (list, list[str])
            Handles and texts: the sample classes of :meth:`_draw_legend`, the box entries, the
            band outside the design space, the key of the enlarged marks (when the figure has
            any), and the dotted box-bound guides. A share view has no guides, so it has no guide
            entry. The selection ring is left out, because saved images omit it. The note of the
            export states the bound values; see :meth:`_sampling_note`.

        Notes
        -----
        When the two boxes coincide, the export draws the solid box alone (see
        :meth:`_export_layout`), so one entry names it the solution box.
        """
        all_handles, all_labels = self._legend_entries
        # The last four entries are the marks: the box of the shown samples, the current box,
        # the selection ring, and the band outside the design space. A violation text can
        # repeat one of their texts, so their positions identify them.
        handles, labels = list(all_handles[:-4]), list(all_labels[:-4])
        sampled, current, _, band = all_handles[-4:]
        if self._boxes_coincide():
            # The two outlines lie on each other, so the export draws the solid box alone.
            handles.append(sampled)
            labels.append("Solution box")
        else:
            handles += [sampled, current]
            labels += list(all_labels[-4:-2])
        handles.append(band)
        labels.append(all_labels[-1])
        lifted = next(
            (
                collection
                for axes in self.axes.values()
                for collection in axes.collections
                if isinstance(collection, PathCollection)
                and collection.get_zorder() == _LIFTED_ZORDER
            ),
            None,
        )
        if self._lifted_failures and lifted is not None:
            # A normal mark beside an enlarged mark with the thick edge, both of a lifted class.
            key = _lifted_key(lifted)
            self._legend_handlers[key] = HandlerTuple(ndivide=None, pad=0.4)
            handles.append(key)
            noun = "point" if self._stored_source else "sample"
            physical = any(physical for _, _, physical in self._pooled_tallies())
            text = (
                f"Enlarged: a {noun} that is not valid, inside a box with few such {noun}s"
                if physical
                else f"Enlarged: a bad {noun} inside a box with few bad {noun}s"
            )
            labels.append(wrap_text_to_limit(text, _LEGEND_CHARACTERS))
        if not self._share_view:
            handles.append(Line2D([], [], **self._interval_style()))
            labels.append("Box bounds")
        return handles, labels

    def _interval_style(self) -> dict[str, Any]:
        """Return the line keywords of the dotted guides at the box bounds.

        Returns
        -------
        dict[str, Any]
            Matplotlib ``Line2D`` keywords: thin gray dotted lines below the samples, with the
            interval options of the domain over them.
        """
        return {
            "color": NEUTRAL_COLOR,
            "alpha": 0.7,
            "linewidth": 0.8,
            "linestyle": (0, (1, 2)),
            "zorder": 0.5,
            **dict(self.domain.plot_options_intervals),
        }

    def _box_bounds(self, variables: Sequence[int]) -> list[str]:
        """Return the box bounds of design variables as legend texts.

        Parameters
        ----------
        variables : Sequence[int]
            Zero-based design variables, in the order of the texts.

        Returns
        -------
        list[str]
            One text per variable that a shown projection plots, such as ``F_1 [N] 250k to
            750k``, with the bounds of the solid box of the first such projection, written by
            :func:`_bound_text`.
        """
        texts = []
        for variable in variables:
            projection = next(
                (item for item in self.runtime.projections if variable in item.dimensions), None
            )
            if projection is None:
                continue
            record = self.domain.variables[variable]
            box = projection.solution_box
            texts.append(
                f"{_axis_label(record.display_name, record.unit)} "
                f"{_bound_text(float(box.lower[variable]))} to "
                f"{_bound_text(float(box.upper[variable]))}"
            )
        return texts

    def _boxes_coincide(self) -> bool:
        """Return whether the current solution box equals the box of every shown projection.

        When it does, the solid and the dashed outlines lie on each other.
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

        The projection draws the requirement shape of such a row inside the infeasible ring. The
        legend lists the two classes separately, so this entry shows the combined mark and names its
        meaning.

        Parameters
        ----------
        handles : Sequence[object]
            Legend handles of the export, in legend order.
        labels : Sequence[str]
            Legend texts of the export, one per handle.

        Returns
        -------
        tuple of (tuple of two handles, str) or None
            The ring and the first requirement shape, which the legend draws on top of each other,
            and the wrapped text. None when no shown row is both physically infeasible and bad, or
            the legend has no such classes.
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
        """Return the result sentence of an export.

        A saved figure states this result as its last legend entry, next to the marks that it
        explains, and the method in the note below the projections; see :meth:`_sampling_note`.

        Returns
        -------
        str
            For stored rows, the text of :meth:`_stored_box_text`. After a current box optimization,
            how many samples inside the box are not good, and in how many projections. Otherwise the
            pooled count of :meth:`_pooled_text`. The empty text without projections.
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
        """Return the count of the stored rows inside the box in every variable.

        Returns
        -------
        str
            A sentence such as ``Inside the box in every variable: 11 of 59 stored points are good
            (19 %).``, or that no stored point lies there. The empty text for a model source or
            without projections.

        Notes
        -----
        A stored projection shows the rows whose other variables lie inside the box. The rows inside
        the box in its two plotted variables are therefore the rows inside the box in every
        variable. Every projection holds the same such rows, so the window and the saved note state
        their count once instead of on every tile.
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

    def _wrapped_note(self, note: str, width: float) -> str:
        """Wrap a note of :meth:`_sampling_note` to a width at the note font size.

        Parameters
        ----------
        note : str
            Note text.
        width : float
            Width of the note, in inches. Positive.

        Returns
        -------
        str
            The note with line breaks. No break splits a percent from its number, or a box bound
            from its variable label. A one-letter word or "the" stays on the line of the word after
            it.

        Notes
        -----
        A stand-in with the visible length of each bound replaces it while the note wraps, because
        the math markup of a label is longer than the label that it draws. The note keeps the line
        count of a greedy wrap at ``width``, but takes the narrowest width with that count, so its
        lines have about one length and the last line is not a single word.
        """
        note = note.replace(" %", "\x00%")
        stand_ins = {}
        for index, bound in enumerate(self._box_bounds(range(len(self.domain.variables)))):
            visible = len(re.sub(r"\\[A-Za-z]+|[${}_^]", "", bound))
            stand_in = f"\x01{index:03d}".ljust(visible, "\x02")
            stand_ins[stand_in] = bound
            note = note.replace(bound, stand_in)
        note = re.sub(r"(?<!\S)(\S|[Tt]he) ", "\\1\x00", note)
        characters = max(int(width * 72.0 / (0.47 * _NOTE_SIZE)), 40)
        lines = wrap_text_to_limit(note, characters).count("\n")
        # The narrowest limit with the line count of the greedy wrap balances the line lengths.
        while characters > 1 and wrap_text_to_limit(note, characters - 1).count("\n") == lines:
            characters -= 1
        note = wrap_text_to_limit(note, characters)
        for stand_in, bound in stand_ins.items():
            note = note.replace(stand_in, bound)
        return note.replace("\x00", " ")

    def _sampling_note(self, pair: tuple[int, int] | None = None) -> str:
        """Return the note of an export that states what the samples of each projection are.

        Parameters
        ----------
        pair : tuple[int, int] or None, default=None
            Zero-based variables of the projection of a single-projection image, or None for the
            note of the whole figure.

        Returns
        -------
        str
            For a model source, the number of samples of each projection, or their range, and the
            box of the other variables, if any. For stored rows, the rule that selects the rows;
            a single image also counts its shown rows. Then the bounds of the solution box: all
            variables for the figure, the two variables of ``pair`` for a single image. Then that
            the samples are evidence and not proof, and, when they apply: the display for dense
            projections, how the share cells and the matrix diagonal count, and which violated
            requirement a bad sample shows (not where cells show their most frequent failure).
            The legend explains the enlarged marks, and it states the result of the figure; see
            :meth:`_result_text`. A single image uses the sentences of a DesignOptRs projection
            export, in the same order.
        """
        others = len(self.domain.variables) > 2
        noun = "point" if self._stored_source else "sample"
        projections = [
            item for item in self.runtime.projections if pair is None or item.dimensions == pair
        ]
        tallies = [_box_counts(item) for item in projections]
        if not tallies and not self._stored_source:
            return "No samples."
        word = "valid" if any(physical for _, _, physical in tallies) else "good"
        # The share cells of a single image: the Class shares display, or the upper triangle of
        # the matrix view (see _plot_projection).
        cells = self._share_view or (self._matrix_view and (pair is None or pair[0] > pair[1]))
        # The result (the stored-row count or the outcome of an optimization) stands in the
        # legend of an export, or in the title of a single image; see _result_text. The note
        # states the method.
        note = ""
        if pair is not None:
            if self._stored_source and self.domain.sample_data is not None:
                shown = sum(item.samples.shape[0] for item in projections)
                total = self.domain.sample_data.number_rows
                note += (
                    f"Shown: the {shown:,} of {total:,} stored points inside the solution box in"
                    " the other variables."
                    if others
                    else f"Shown: all {total:,} stored points."
                )
            else:
                amount = sum(len(item.samples) for item in projections)
                note += f"{amount:,} random samples"
                note += "; the other variables vary inside the solution box." if others else "."
            if not self._share_view:
                # The title counts only the box; the legend counts every shown mark.
                note += (
                    f" The legend counts all shown {noun}s; the title counts those inside the box."
                )
        elif self._stored_source:
            each = "The projection" if len(projections) == 1 else "Each projection"
            note += (
                f"{each} shows the stored points inside the solution box in the other variables."
                if others
                else f"{each} shows every stored point."
            )
        else:
            each = "The projection" if len(projections) == 1 else "Each projection"
            counts = sorted({len(item.samples) for item in projections})
            span = f"{counts[0]:,}" if len(counts) == 1 else f"{counts[0]:,} to {counts[-1]:,}"
            note += f"{each}: {span} random samples"
            note += "; the other variables vary inside the solution box." if others else "."
        bounds = self._box_bounds(range(len(self.domain.variables)) if pair is None else pair)
        if bounds:
            note += " Box bounds: " + "; ".join(bounds) + "."
        note += f" The {noun}s are evidence, not proof that every design in the box is {word}."
        if pair is not None and projections and self._dense_scatter(pair):
            shown = len(
                projections[0].source_row_indices
                if isinstance(projections[0], StoredProjectionEvaluation)
                else projections[0].samples
            )
            box = "solution box" if self._single_box else "solid box"
            note += (
                f" The {shown:,} {noun}s overlap at this density; the legend lists the share of"
                f" each class inside the {box}. {self._share_rule([pair])}"
            )
        elif pair is None and self._share_table_axes is not None:
            box = "solution box" if self._single_box else "solid box"
            note += (
                " The marks overlap at this density; the table lists the share of each class"
                f" inside the {box} of each projection. {self._share_rule(list(self.axes))}"
            )
        elif not cells and any(
            len(
                item.source_row_indices
                if isinstance(item, StoredProjectionEvaluation)
                else item.samples
            )
            > _DENSE_SAMPLES
            for item in projections
        ):
            note += (
                f" Where marks overlap, the Class shares display shows the share of {word} {noun}s"
                " and the most frequent failure, where one failure clearly leads."
            )
        if cells:
            # The legend names the shades and the hatches; the note states how the cells count.
            note += (
                " Upper triangle: class shares." if pair is None and not self._share_view else ""
            )
            note += (
                f" A cell holds about {self._typical_cell_samples()} {noun}s."
                " A hatch shows the most frequent failure only when it leads the next failure"
                " by more than two standard deviations of the sampling noise."
                " The box bounds are cell edges."
            )
            if ("sparse", 0) in self._share_drawn:
                note += f" Gray cells: fewer than {_PROFILE_MINIMUM} {noun}s, no share."
        if self._matrix_view and pair is None:
            note += (
                " A diagonal tile shows the share of each class along its variable."
                f" It counts the {noun}s of its column whose other variable lies inside the box."
            )
        criterion = self.domain.marker_colors_criterion
        if self._share_view or (pair is not None and cells):
            # A share cell shows its most frequent failure, not the class of one sample.
            criterion = None
        if len(self.domain.quantities_of_interest) > 1 and criterion == "worst":
            note += f" A bad {noun} shows its worst violated requirement."
        elif len(self.domain.quantities_of_interest) > 1 and criterion == "random":
            note += f" A bad {noun} shows one violated requirement, chosen at random."
        return note.strip()

    def _format_axes(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Apply the variable limits, labels, units, tick format, and square aspect of a projection.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes whose limits, labels, and aspect are updated. Their white area is the
            design space of the pair.
        pair : tuple[int, int]
            Zero-based horizontal and vertical design-variable indices.

        Notes
        -----
        The axis limits extend the design space by ``_AXIS_PADDING`` on each side, and a gray band
        fills the extension. A bound at the edge of the design space therefore stays visible, and
        the gray band shows where no sample can lie. Large values use the tick formatter of the
        sliders, for example ``250k``, so a tick reads the same on both, and no separate
        power-of-ten factor collides with the axis label. The tick rule is that of
        :meth:`_set_ticks`.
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
            label_options.setdefault("fontsize", _LABEL_SIZE)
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
            spine.set(visible=True, color=_OUTSIDE_EDGE, linewidth=0.8)
        axes.grid(False)
        axes.tick_params(direction="out", length=3, labelsize=_TICK_SIZE, pad=3, color="0.5")
        axes.ticklabel_format(useMathText=True)
        self._set_ticks(axes, pair)
        for axis, (lower, upper) in (
            (axes.xaxis, (x_lower, x_upper)),
            (axes.yaxis, (y_lower, y_upper)),
        ):
            # The prefix rule of the sliders, written as math text: the text font of the
            # projections has no minus sign, and math text draws it from the math font. Other
            # axes write every tick with one exact decimal count ("0, 0.5, 1").
            axis.set_major_formatter(
                ExactDecimalFormatter(useMathText=True)
                if tick_formatter(lower, upper) is None
                else EngFormatter(sep="", useMathText=True)
            )

    def _fit_ticks(self) -> None:
        """Choose the ticks of every projection, and of the matrix profiles, for their plot size."""
        for pair, axes in self.axes.items():
            self._set_ticks(axes, pair)
        if self._matrix_view:
            for variable, cell in enumerate(self._diagonal_axes):
                self._set_profile_ticks(cell, variable)

    def _set_ticks(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Choose round ticks for the design spaces of a projection at its current size.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes.
        pair : tuple[int, int]
            Zero-based horizontal and vertical design-variable indices.

        Notes
        -----
        The method tries up to ``TICK_INTERVALS`` round intervals, chosen by the slider rule, and
        keeps the largest count whose labels stay apart, so an axis and its slider show the same
        ticks. A long axis, such as in the single-projection view, may use one interval per
        ``_PIXELS_PER_TICK`` pixels, up to ``_MOST_TICK_INTERVALS``. The horizontal axis needs the
        width of its longest label between two ticks; the vertical axis needs one text line. Short
        labels, such as ``0.2``, therefore keep more intervals on a small projection than long
        labels, such as ``250k``. Fewer ticks also make a redraw faster.
        """
        width = axes.get_position().width * self.figure.bbox.width
        height = axes.get_position().height * self.figure.bbox.height
        # Approximate size, in pixels, of one character and one line of the tick labels.
        character = 0.65 * _TICK_SIZE * self.figure.dpi / 72.0
        line = 1.4 * _TICK_SIZE * self.figure.dpi / 72.0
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
                    if formatter is None:
                        # The labels of the exact-decimal formatter, without math-text markup.
                        measure = ExactDecimalFormatter(useMathText=False)
                        measure.set_axis(axis)
                        labels = measure.format_ticks(list(candidate))
                    else:
                        labels = [formatter(value) for value in candidate]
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
        """Draw the draggable bounds and the current box outline of one projection.

        Each bound line is registered with its variable, its side, and its orientation, so a bound
        edit moves the same bound in every projection that shows the variable. Each line gets a
        selection rectangle; see :meth:`_plot_boundary_patch`. The outline of the current box is
        split into resting and moved sides; see :meth:`_outline_parts`.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that receive the lines and rectangles.
        pair : tuple[int, int]
            Zero-based design-variable indices on the horizontal and vertical axes.

        Notes
        -----
        These overlays are animated. A normal draw then skips them, so the kept canvas pixels do not
        contain them (see blitting in the module docstring). An export draws them, because
        Matplotlib draws animated artists into saved files.

        Full-length lines show where a bound lies across the whole plot, but four crossing lines
        read as a grid. The method therefore draws a dashed outline of the current box, which reads
        as one rectangle, and shows the full-length line of a bound only while the user drags it. A
        press still grabs a bound anywhere along its full length.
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
            Matplotlib line keywords: the draggable-lines color, a dashed style, the width, and the
            domain options. Where the current box lies on the wider solid box, the black line shows
            in the gaps, so the two read as one dashed line.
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

        Notes
        -----
        A white halo lies under a black ring, so the ring stays visible on markers of every color.
        The rings are animated, so a selection redraws only the overlays, as a drag does. Every
        projection shows the selected design at its own two coordinates. In a projection other than
        the clicked one, the ring marks where that same design lies among other samples. The class
        marker inside the ring therefore shows the class of the design in every projection.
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
        """Move the selection rings to the selected design, or hide them without a selection."""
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
        """Draw and register the selection rectangle around one solution bound.

        The rectangle is centered on the bound line. Its thickness across the line is ``2 *
        patch_relative_width`` times the design-space length of the variable of the bound, which is
        also the grab distance of the line (see :meth:`_boundary_at`). Along the line, it spans the
        full axis range, so a thin line stays easy to select.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that receive the rectangle.
        boundary : _Boundary
            Variable, side, and orientation of the bound.
        position : float
            Bound value in the design units of the variable.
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
        """Keep the canvas pixels of a finished draw, then draw the bound overlays on them.

        Parameters
        ----------
        _event : matplotlib.backend_bases.Event
            Matplotlib draw event. The method does not read it.

        Notes
        -----
        A save draws at the export resolution. Its pixels do not fit the window, so the method keeps
        nothing during a save. A finished draw also restores the render stamp that a canvas resize
        suspended, because the canvas then shows the stamped result again.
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

        Each projection keeps its overlays in draw order, so the method visits only the overlays of
        the requested projections. Hidden axes, such as the other projections of the
        single-projection view, draw nothing.

        Parameters
        ----------
        only : set of Axes or None, default=None
            Projections whose overlays are drawn. None draws the overlays of every projection.
        """
        for axes in self._overlays if only is None else only:
            if not axes.get_visible():
                continue
            for artist in self._overlays.get(axes, ()):
                axes.draw_artist(artist)

    def _blit_overlays(self, only: set[Axes] | None = None) -> None:
        """Show moved overlays by blitting: bound lines, box outlines, and selection rings.

        With kept pixels, the method restores them and draws only the overlays, which takes a small
        fraction of the time of a full draw. Without kept pixels, it requests a full draw.

        Parameters
        ----------
        only : set of Axes or None, default=None
            Projections whose overlays changed. None redraws the overlays of every projection.

        Notes
        -----
        A moved bound changes only the projections that show its variable, so for a given set the
        method restores, draws, and shows only the areas of those projections. Every overlay is
        clipped to its axes, so no pixel outside these areas changes. A display box counts rows from
        the bottom of the canvas, and the kept pixel buffer counts them from the top, so the method
        converts the rows of each area. Matplotlib places a partial area relative to the origin of
        the kept buffer, so the method passes that origin as the destination. A hidden projection
        shares the tile of the single-projection view, so restoring its area would erase the
        overlays of the shown projection; the method skips it.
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
        _event : matplotlib.backend_bases.Event or None
            Matplotlib resize event, which the method does not read, or None after a grid change.
            The figure already holds the new size.

        Notes
        -----
        Qt redraws after a resize at the next idle event, and Matplotlib only prints an error of
        that draw. :attr:`ready` therefore stays False until a draw finishes. After a failed draw,
        it stays False, and :meth:`save` refuses, until a later redraw succeeds.
        """
        if self._render_stamp is not None:
            self._resized_stamp, self._render_stamp = self._render_stamp, None
        self._background = None
        self._place_axes()
        self._fit_ticks()
        self._rescale_auto_markers()

    def _move_boundaries(self, freshness: _Freshness | None = None) -> None:
        """Move the bound overlays to the current domain bounds, without sampling.

        The bound records move every projection that shares a variable together. The rectangles keep
        their size, so the selection area follows its line. The method also updates the notice about
        input changes, and it blits only the projections whose bound lines moved.

        Parameters
        ----------
        freshness : _Freshness or None, default=None
            Freshness of the current event from :meth:`_freshness`, passed to the notice. None
            computes it.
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

        Input edits do not evaluate the model. The samples stay outdated until Update Plot, and the
        notice states this. An accepted change is reported in the status, unless the edit reported
        an adjustment itself. After a rejection, the field shows the value in use again, and the
        message says so. A closed controller ignores the edit.

        Parameters
        ----------
        edit : callable
            Function that validates the proposed value and installs it in the domain. It raises an
            exception to reject the value. It changes nothing for a value equal to the current one,
            because a new domain revision would mark current samples as outdated.
        target : str
            Rich-text name of the edited value, such as the F_1 solution-box upper bound with a
            rendered subscript. A rejection message names it, so the user knows which field to
            correct.
        field : QLineEdit or None, default=None
            Field that holds the edited text. After a rejection, it gets a red border and an error
            symbol until the next accepted edit, and the message states the value that it keeps.

        Notes
        -----
        An edit during a job restores the accepted value, because the job evaluates a copy of the
        earlier inputs.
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

        A value outside the allowed interval moves to its nearest end: a lower bound lies in [space
        lower, box upper], and an upper bound in [box lower, space upper]. The status reports this
        as a warning, so the user sees that the box differs from the typed value.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        bound : int
            0 for the lower bound, 1 for the upper bound.
        text : str
            Proposed numeric text.
        """
        target = f"{self._variable_name(variable)} solution-box {('lower', 'upper')[bound]} bound"

        def edit() -> None:
            """Clip the proposed bound and install it."""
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

        The variable record holds the space and the box together, so one validated record replaces
        both. No intermediate state has a box outside its space.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        bound : int
            0 for the lower bound, 1 for the upper bound.
        text : str
            Proposed numeric text.
        """

        def edit() -> None:
            """Validate the proposed bound and install it."""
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
        """

        def edit() -> None:
            """Install the proposed interval."""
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
        """

        def edit() -> None:
            """Install a changed value."""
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
        """Apply a QoI limit typed into a field.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index.
        bound : int
            0 for the lower limit, 1 for the upper limit.
        text : str
            Proposed numeric text. ``Inf`` and ``-Inf`` are valid unbounded limits.
        """

        def edit() -> None:
            """Install a changed limit."""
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
        """Apply the activation checkbox of one QoI.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index. The checkbox position identifies the record, so equal display
            names stay unambiguous.
        active : bool
            Requested activation.
        """

        def edit() -> None:
            """Install the changed flag."""
            records = list(self.domain.quantities_of_interest)
            if records[quantity].active != active:
                records[quantity] = replace(records[quantity], active=active)
                self.domain.set_quantities_of_interest(records)

        self._apply_user_edit(edit, f"{self._quantity_name(quantity)} Apply limits")

    def _on_color_edited(self, quantity: int, color: tuple[float, float, float]) -> None:
        """Apply a violation color, and redraw the retained samples without model evaluation.

        A color changes the display only, so current samples stay current.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index.
        color : tuple[float, float, float]
            Red, green, and blue components in [0, 1].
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
        """

        def edit() -> None:
            """Install a changed count."""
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

        Notes
        -----
        The option changes how the next Update Plot computes, not a declared input, so the shown
        projections stay current. During a job the menu is locked; a toggle that still arrives is
        undone, because the job uses a copy of the earlier domain.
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
        """Store the parent folder of exports. This edit changes no model input.

        Parameters
        ----------
        text : str
            Folder path. Empty text selects the default folder of :meth:`save`.
        """
        if not self._closed:
            self.runtime.save_directory = Path(text).expanduser() if text.strip() else None

    def _on_update(self) -> None:
        """Handle Update Plot by starting a projection job."""
        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _on_relabel(self) -> None:
        """Handle Relabel: label the shown samples again without a model run.

        The relabel keeps the samples of the last update and labels them for the current limits and
        activation. It runs on the controller thread, because it is array arithmetic on the retained
        rows; see :meth:`designoptpy.sso.xray.XRaySession.compute_relabeled_projections`. An edit
        that a relabel cannot cover, such as a bound or a parameter, leaves the plot unchanged, and
        the status says that Update Plot draws new samples.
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
        """Handle Optimize by starting an optimization job."""
        self._start_job(XRayJobKind.OPTIMIZATION)

    def _on_cancel(self) -> None:
        """Handle Cancel by requesting that the running job stops."""
        if not self._closed:
            self.cancel_background_job()

    def _on_save(self) -> None:
        """Handle Save: render the images, then write the files on the background worker.

        The S key works also while the Save button is disabled. The status then gives the reason as
        a warning, so the user does not need the tooltip of the button. A write error reaches
        :attr:`last_error` and the status when the job ends; see :meth:`_start_save`.
        """
        if self._closed:
            return
        if self._save_reason:
            self._set_status(f"Save is not available: {self._save_reason}", warning=True)
            return
        self._start_save(self.runtime.save_directory)

    def _on_discard(self) -> None:
        """Handle Discard Optimization Result; see :meth:`discard_optimization`."""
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
        The grab distance of a coordinate is ``patch_relative_width`` times its design-space length,
        and at least ``_MINIMUM_GRAB_PIXELS``, so a thin line stays usable on small axes. Distances
        are divided by the grab distance, so the two axes compare in one measure.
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

        A separate tab for selection gives a press near a bound one meaning. The method ignores a
        press while a job runs, with another mouse button, or outside the projection axes.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            Mouse press with the pressed axes and data coordinates.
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
        between the design-space lower bound and the current upper bound, and an upper bound between
        the current lower bound and the design-space upper bound. A pointer that leaves the axes
        therefore moves the bound to its limit. Motion does not evaluate the model.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            Mouse-motion event.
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
            """Install the clamped pointer coordinate."""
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

        A cross marks sample selection, and a resize arrow marks a bound that can move. The shape
        shows the action before the press, because a bound line is thin.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            Mouse-motion event.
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
        """Finish an active drag. The samples stay outdated until Update Plot.

        Parameters
        ----------
        _event : matplotlib.backend_bases.MouseEvent
            Mouse-release event. The method does not read it.
        """
        dragged = self._active_drag is not None
        self._active_drag = None
        self._drag_axes = None
        if dragged:
            self._show_drag_lines()

    def _show_drag_lines(self) -> None:
        """Show the full-length lines of the dragged bound, and hide all others.

        While the user drags a bound, its line crosses every projection that shows its variable, so
        the user can read the bound against the samples and the ticks of the whole plot.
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

        Call this method after the last input change of an event. The checks of the event then share
        one capture and one comparison per result. A later event takes a new record, so a declared
        collaborator edit that bypasses the domain setters is seen at the next event.

        Returns
        -------
        _Freshness
            The capture, the projection status, and whether a stored optimization is current.
        """
        current = capture_configuration(self.domain)
        return _Freshness(
            current,
            self.runtime.result_configuration_status("projection", current=current),
            self.runtime.is_current("optimization", current=current),
        )

    def _update_freshness_notice(self, freshness: _Freshness | None = None) -> None:
        """Show above the projections whether the inputs changed since the last plot update.

        While a job runs, the notice states what the job does, because Update Plot is then disabled.
        The method also marks each bound field that differs from the bounds of the shown samples,
        offers Revert Box for such a difference, and updates the Save state; see
        :meth:`_update_save_state`.

        Parameters
        ----------
        freshness : _Freshness or None, default=None
            Freshness of the current event from :meth:`_freshness`. None computes it.

        Notes
        -----
        The notice has four color states. ``current`` means that the plot shows the current inputs.
        ``changed`` means that the inputs changed, so the samples describe earlier inputs.
        ``running`` means that a job runs. ``neutral`` means that no samples exist or their inputs
        cannot be compared. A current plot of a model with hidden inputs adds that hidden changes
        cannot be detected.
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

        Returns
        -------
        dict[str, tuple[str, str]]
            Text and state (``current``, ``changed``, ``running``, or ``neutral``) for each
            situation. The texts are short, so the notice usually needs one line.

        Notes
        -----
        The window keeps the notice at the height of the longest of these texts, so the projections
        do not move when the state changes.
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

        Returns
        -------
        list of tuple of bool
            For each variable: the design-space lower and upper bounds, then the solution-box lower
            and upper bounds. Without shown samples, every flag is False.

        Notes
        -----
        One plot update draws all projections with one design space and one box, so the first
        retained projection gives the bounds of the shown samples.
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

        A save requires the conditions that :meth:`save` checks: no running job, shown samples whose
        inputs match the current inputs, a figure that shows them, and a current optimization result
        if one is stored. The S key reports the same reason in the status; see :meth:`_on_save`.

        Parameters
        ----------
        freshness : _Freshness or None, default=None
            Freshness of the current event from :meth:`_freshness`. None computes it when the
            decision needs it.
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
        """Show the last outcome in the status row: red for errors, dark orange for warnings.

        ``message`` replaces the status text. An error takes precedence over a warning. Neither
        outcome opens a dialog, so hidden and visible windows report the same way.

        Parameters
        ----------
        message : str
            Replacement status text.
        error : bool, default=False
            True adds an Error prefix and uses red text.
        warning : bool, default=False
            True adds a Warning prefix and uses dark orange text, unless ``error`` is True.
        rich : bool, default=False
            True when ``message`` and ``detail`` are Qt rich text, for example with rendered
            subscripts in a variable name. The caller then escapes every other part of the text.
        detail : str, default=""
            Second part in the normal text color, on its own line, such as the plot outcome after an
            optimization warning.

        Notes
        -----
        While a field keeps the mark of a rejected entry, every message ends with a line that names
        the field and the value that it keeps. A later message therefore never leaves the mark
        without an explanation on screen.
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
    """Create an X-Ray controller, optionally show its window, and start the first evaluation.

    By default, a shown window runs the first evaluation as a background job, and a hidden window
    completes it before the function returns.

    Parameters
    ----------
    domain_configuration : XRayDomain
        Design variables, quantities of interest, model, solution box, and display options.
    gui_runtime_state : XRaySession or None, default=None
        Session to reuse. The controller binds it to ``domain_configuration``. None creates a new
        session.
    show : bool, default=True
        True shows the window. False keeps it hidden, for tests, rendering without a display, or use
        inside another application.
    block : bool or None, default=None
        Passed to :meth:`XRayController.show` when ``show`` is True.
    rng : numpy.random.Generator or int or None, default=None
        Source of the child seeds; see the ``rng`` parameter of :class:`XRayController`.
    synchronous_initial : bool or None, default=None
        True completes the first evaluation before the function returns. False runs it as a
        background job. None selects ``not show``. A caller without a Qt event loop applies a
        background result with :meth:`XRayController.poll_jobs`.
    render_policy : XRayRenderPolicy or None, default=None
        Panel size and the window and export resolutions. None selects ``XRayRenderPolicy()``. The
        sizes are checked before a canvas is created or exported; no memory limit applies.
    initial_evaluation : bool, default=True
        False builds the window without samples and submits no job, so ``synchronous_initial`` has
        no effect. A caller that optimizes or evaluates next then saves one evaluation and one draw.
        The skipped evaluation still draws its child seed, so a seeded optimization and the
        projections after it are the same with and without the skip.

    Returns
    -------
    XRayController
        Controller with its window. The first projections are ready when
        :attr:`XRayController.ready` is True.

    Raises
    ------
    TypeError
        If ``domain_configuration`` is not an :class:`XRayDomain`, or ``gui_runtime_state`` is
        neither an :class:`XRaySession` nor None.
    ValueError
        If the domain has no design variables or holds invalid state.
    RuntimeError
        If the worker of an earlier controller of ``gui_runtime_state`` still runs the model. Cancel
        that job and wait until it returns, then create the controller.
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
    """Run the ``designoptpy-xray`` command: read a workbook and open the X-Ray window.

    The workbook configures the variables and the requirements; see
    :func:`~designoptpy.sso.xray.parse_xray_workbook`. A workbook with stored samples needs no
    evaluator. Otherwise ``--evaluator MODULE:ATTRIBUTE`` names the evaluator to import. ``--seed``
    sets the controller seed, so the same seed reproduces the samples for unchanged inputs. Without
    it, each run draws fresh samples.

    Parameters
    ----------
    argv : Sequence[str] or None, default=None
        Command-line arguments without the program name. None reads ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit status 0 after the window closes.

    Raises
    ------
    SystemExit
        If argument parsing shows help or rejects an argument, or the workbook has neither stored
        samples nor an ``--evaluator``.
    ImportError
        If the evaluator module cannot be imported.
    ValueError
        If the evaluator reference, the workbook configuration, or the render plan is invalid.
    OSError
        If the workbook cannot be read.

    Notes
    -----
    Use a trusted evaluator module. The import runs its Python code with the permissions of the
    process.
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
        Text such as ``0.043 s`` or ``4.1 s``, so a fast step does not read as ``0.0 s``.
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
        ``Axes.scatter`` keywords. A configured face color (``facecolors`` or an alias) removes the
        default face color, a configured edge color (``edgecolors`` or an alias) removes the default
        edge color, and ``c`` or ``color`` removes both, so a configured color applies alone. A blue
        ``edgecolors`` on the open infeasible ring therefore gives a blue ring. A configured line
        width key, such as ``lw``, removes the default line widths. A configured line marker, such
        as ``x``, turns an open default (no face color) into the marker color, because Matplotlib
        draws a line marker with its face color. The marker color is then the configured edge color,
        or else the default edge color.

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


def _wrap_title(title: str) -> str:
    """Return a one-line title on two lines.

    Parameters
    ----------
    title : str
        One-line title. Math text between ``$`` signs is never broken.

    Returns
    -------
    str
        The title with a line break after its prefix, such as ``Inside the solid box:``, or else
        at the space that best balances the two lines. A title without a space outside math text, or
        with a line break already, is returned unchanged.
    """
    if "\n" in title:
        return title
    spaces = [
        index
        for index, character in enumerate(title)
        if character == " " and title[:index].count("$") % 2 == 0
    ]
    if not spaces:
        return title
    after_prefix = [index for index in spaces if title[index - 1] == ":"]
    split = (
        after_prefix[0]
        if after_prefix
        else min(spaces, key=lambda index: max(index, len(title) - index - 1))
    )
    return title[:split] + "\n" + title[split + 1 :]


def _compact_title(title: str) -> str:
    """Return a projection title with the short prefix ``Solid:`` for a narrow tile.

    Parameters
    ----------
    title : str
        Full title, such as ``Inside the solid box: 57 of 256 good (22 %)``.

    Returns
    -------
    str
        The title with ``Solid:`` in place of ``Inside the solid box:`` and ``Box:`` in place of
        ``Inside the solution box:``, so it keeps its scope; another title unchanged.
    """
    if title.startswith(_TITLE_PREFIX):
        return "Solid: " + title.removeprefix(_TITLE_PREFIX)
    if title.startswith(_SINGLE_BOX_PREFIX):
        return "Box: " + title.removeprefix(_SINGLE_BOX_PREFIX)
    return title


def _draw_cell_crosses(axes: Axes, corners: np.ndarray, alpha: float) -> None:
    """Draw one small cross of a fixed size at the center of each given cell.

    Each cross is ``_CROSS_SIZE`` points wide, or half its cell when the cell is smaller, so a large
    cell does not get a large cross that reads as crossed out.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Projection axes.
    corners : numpy.ndarray of shape (cells, 4, 2)
        Corners of the cells in data coordinates.
    alpha : float
        Opacity of the crosses, in [0, 1].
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
        markeredgewidth=_CROSS_LINE_WIDTH,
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


def _class_share_texts(counts: Mapping[str, int], total: int) -> dict[str, str]:
    """Return the percent text of each class share inside a box, as the key and the table show it.

    Parameters
    ----------
    counts : Mapping[str, int]
        Samples per class, as :meth:`XRayController._inside_counts` gives. The counts of the
        performance classes (every key except ``"infeasible"``) add up to ``total``.
    total : int
        Samples inside the box, ``total > 0``.

    Returns
    -------
    dict[str, str]
        Text such as ``25 %`` per key of ``counts``. The performance shares add up to exactly
        100 %. The ``"infeasible"`` share is :func:`_share_text`.

    Notes
    -----
    Each share rounded on its own can add up to 101 %, as 336, 329, and 337 of 1,002 give 34, 33,
    and 34 %. The performance shares are therefore rounded together with the largest-remainder
    method: each class gets the whole units of its exact share, and the units left go to the
    largest remainders. All shares use one precision, the coarsest of 1 %, 0.1 %, 0.01 %, ...
    at which each class with samples gets at least one unit and each text is within one unit of
    its exact share. So, as in :func:`_share_text`, only an empty or a complete class reads 0 or
    100 %.
    """
    keys = [key for key in counts if key != "infeasible"]
    digits = 0
    while True:
        steps = 100 * 10**digits
        # Units of each class, and the remainder in units of 1 / total, in exact integers.
        units = [max(counts[key] * steps // total, 1 if counts[key] else 0) for key in keys]
        remainders = [
            counts[key] * steps - unit * total for key, unit in zip(keys, units, strict=True)
        ]
        left = steps - sum(units)
        if left >= 0:
            # A class raised to its minimum unit has a negative remainder: it gets no more.
            for i in sorted(range(len(keys)), key=lambda i: remainders[i], reverse=True)[:left]:
                units[i] += 1
            if all(
                abs(unit * total - counts[key] * steps) < total
                for key, unit in zip(keys, units, strict=True)
            ):
                break
        digits += 1

    def text(unit: int) -> str:
        # Integer digits, so that the texts add up exactly; a zero share keeps the row's decimals.
        whole, fraction = divmod(unit, 10**digits)
        return f"{whole}.{fraction:0{digits}d} %" if digits else f"{whole} %"

    texts = {key: text(unit) for key, unit in zip(keys, units, strict=True)}
    if "infeasible" in counts:
        texts["infeasible"] = _share_text(counts["infeasible"], total)
    return texts


def _share_classes(
    handles: Sequence[Any], labels: Sequence[str], classes: Iterable[str], physical: bool
) -> list[tuple[str, PathCollection | None, str]]:
    """Return the classes of a share list in display order, each with its legend mark and name.

    Parameters
    ----------
    handles, labels : Sequence
        Legend handles and their texts, as :meth:`XRayController._export_legend_entries` gives.
    classes : Iterable[str]
        Class keys of :meth:`XRayController._inside_counts`.
    physical : bool
        Whether the problem has physical feasibility requirements.

    Returns
    -------
    list of tuple[str, PathCollection | None, str]
        The class key, its legend mark, and its name on one line. ``"good"`` comes first, named
        "Good". It takes the valid mark only without physical feasibility requirements, where a
        good design is valid; else it has no mark. Then come the requirement classes in
        requirement order, model rejected, and physically infeasible. A class without a legend
        entry is left out.
    """
    marks: dict[str, tuple[PathCollection, str]] = {}
    for handle, label in zip(handles, labels, strict=True):
        if isinstance(handle, PathCollection):
            gid = str(handle.get_gid() or "")
            key = {_INFEASIBLE_GID: "infeasible", _REJECTED_GID: "rejected"}.get(gid, gid)
            marks.setdefault(key, (handle, label.replace("\n", " ")))
    wanted = set(classes)
    requirements = sorted(
        (key for key in wanted if key.startswith(_REQUIREMENT_GID)),
        key=lambda key: int(key[len(_REQUIREMENT_GID) :]),
    )
    result: list[tuple[str, PathCollection | None, str]] = []
    if "good" in wanted:
        valid = marks.get(_VALID_GID)
        result.append(("good", None if physical or valid is None else valid[0], "Good"))
    for key in [*requirements, "rejected", "infeasible"]:
        if key in wanted and key in marks:
            result.append((key, *marks[key]))
    return result


def _inside_box(projection: ProjectionPanel) -> np.ndarray:
    """Return which samples of one projection lie inside its solution box, bounds included.

    Parameters
    ----------
    projection : ProjectionEvaluation or StoredProjectionEvaluation
        Retained projection with its samples and the box that drew them.

    Returns
    -------
    numpy.ndarray of bool
        One entry per sample row: True when its two plotted coordinates lie inside the box. Its
        other coordinates lie inside the box already: they were sampled there, or, for stored
        data, the projection shows only such rows.
    """
    x, y = projection.dimensions
    # A stored panel holds full-dimensional rows; a sampled projection can hold its pair only.
    projected = (
        not isinstance(projection, StoredProjectionEvaluation) and projection.samples_are_projected
    )
    sample_x, sample_y = (0, 1) if projected else (x, y)
    box = projection.solution_box
    points = projection.samples
    return np.asarray(
        (points[:, sample_x] >= box.lower[x])
        & (points[:, sample_x] <= box.upper[x])
        & (points[:, sample_y] >= box.lower[y])
        & (points[:, sample_y] <= box.upper[y])
    )


def _box_counts(projection: ProjectionPanel) -> tuple[int, int, bool]:
    """Count the samples of one projection inside its solution box, and the accepted ones.

    Parameters
    ----------
    projection : ProjectionEvaluation or StoredProjectionEvaluation
        Retained projection with its samples, classes, and the box that drew them.

    Returns
    -------
    tuple[int, int, bool]
        The number of samples inside the box; the number of those that are good, physically
        feasible, and not model rejected; and whether the projection has physical feasibility
        requirements. The last value selects the class word: valid with such requirements, good
        without them.

    Notes
    -----
    A sample lies inside the box as :func:`_inside_box` states.
    """
    inside = _inside_box(projection)
    rejected = (
        np.zeros(len(inside), dtype=bool)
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

    The collection keeps the markers outside the box. The axes receive one new collection, with the
    same style, label, and identifier, that holds the markers inside the box at ``_LIFTED_ZORDER``.
    Nothing changes without such markers.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Projection axes that hold the collection.
    collection : matplotlib.collections.PathCollection
        Scatter collection of one class that is not valid (good), with its final style.
    x_bounds, y_bounds : tuple[float, float]
        Lower and upper bounds of the box of the shown samples on the two plotted axes.
    scale : float, default=1.0
        Marker factor that the collection uses now. The lifted markers take the normal area times
        ``_LIFTED_SIZE``, whatever this factor.

    Notes
    -----
    Interleaved layers show each class about in proportion to its count, so a single bad sample
    inside a box of good samples can lie under a later layer of good markers. The title would then
    count a bad sample that a reader cannot find. Inside the box, bad markers therefore lie above
    all good markers and above the box outlines, so a failure on a box edge stays visible. A bad
    class can then look more frequent than it is inside the box; this is the safe side, because a
    box that holds bad designs must not look good. A class with a property per sample, such as
    configured sizes or mapped colors, stays in one piece. The caller does not lift a class with a
    configured drawing order (``zorder``).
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


def _lift_at_outline(
    axes: Axes,
    collection: PathCollection,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    margins: tuple[float, float],
) -> None:
    """Move the markers of one class that touch the box outline from outside into a top collection.

    The collection keeps the other markers. The axes receive one new collection, with the same
    style, label, and identifier, that holds the markers outside the box but within ``margins`` of
    it, at ``_OUTLINE_ZORDER``. Nothing changes without such markers.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Projection axes that hold the collection.
    collection : matplotlib.collections.PathCollection
        Scatter collection of one class that is not valid (good), with its final style.
    x_bounds, y_bounds : tuple[float, float]
        Lower and upper bounds of a box that holds no failure, on the two plotted axes.
    margins : tuple[float, float]
        Distances from the outline on the two axes, in data units. Nonnegative.

    Notes
    -----
    The centerline of the box outline lies above the samples, so it stays visible in dense
    regions. A failure just outside it would then look cut by the outline, as if it lay on the
    box. Above the outline it keeps its shape, and its center shows that it lies outside. The
    caller lifts only the failures of a box without failures, so no lifted mark can hide a
    failure inside the box. A class with a property per sample stays in one piece, as in
    :func:`_lift_inside_box`.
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
    near = (
        (offsets[:, 0] >= x_bounds[0] - margins[0])
        & (offsets[:, 0] <= x_bounds[1] + margins[0])
        & (offsets[:, 1] >= y_bounds[0] - margins[1])
        & (offsets[:, 1] <= y_bounds[1] + margins[1])
        & ~inside
    )
    if not near.any():
        return
    collection.set_offsets(offsets[~near])
    lifted = PathCollection(
        collection.get_paths(),
        sizes=collection.get_sizes(),
        offsets=offsets[near],
        offset_transform=collection.get_offset_transform(),
    )
    lifted.update_from(collection)
    lifted.set_rasterized(collection.get_rasterized())
    lifted.set_zorder(_OUTLINE_ZORDER)
    lifted.set_gid(collection.get_gid())
    axes.add_collection(lifted, autolim=False)


def _scale_markers(collection: PathCollection, factor: float) -> None:
    """Scale the marker areas and the edge widths of one scatter collection in place.

    Parameters
    ----------
    collection : matplotlib.collections.PathCollection
        Scatter collection of one sample class.
    factor : float
        Positive factor on the marker areas.

    Notes
    -----
    The edge widths take the same factor. A smaller factor is a denser projection, where the markers
    touch; thinner dark edges then cover less of the fill colors, so a crowded region keeps about
    the colors of the legend.
    """
    collection.set_sizes(np.asarray(collection.get_sizes()) * factor)
    collection.set_linewidth((np.asarray(collection.get_linewidth()) * factor).tolist())


def _interleave_layers(axes: Axes, collection: PathCollection, layers: int) -> None:
    """Split a sample class into layers that interleave with the layers of the other classes.

    The collection keeps its first layer. The axes receive one new collection, with the same style,
    label, and identifier, for each further layer, so the legend, the selection, and the marker size
    choice treat it as part of the class.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Projection axes that hold the collection.
    collection : matplotlib.collections.PathCollection
        Scatter collection of one sample class, with its final style and drawing order (``zorder``)
        between 1 and 2.
    layers : int
        Positive number of layers of the projection, the same for every class. 1 keeps the class in
        one piece.

    Notes
    -----
    Markers drawn later cover markers drawn earlier. If each class were drawn in one piece, the
    class drawn last would cover a crowded region and look more frequent than it is. The function
    therefore deals row ``i`` of the class to layer ``i mod layers``. The caller chooses ``layers``
    from the samples of the whole projection, at most ``_DRAW_LAYERS`` and with at least
    ``_LAYER_SAMPLES`` samples per layer, so a rare class is spread over the layers like a frequent
    one. Layer ``j`` of every class lies above layer ``j - 1`` of every class, and the class order
    holds only inside one layer. Every layer lies below the box outlines and the selection ring, so
    the boxes stay visible on any number of samples. The rows are dealt by their index, so a redraw
    gives the same picture and draws no random numbers. A class with a property per sample, such as
    configured sizes or mapped colors, stays in one piece. The caller keeps a class with a
    configured drawing order (``zorder``) in one piece.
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


def _png_pixels(stream: io.BytesIO) -> np.ndarray:
    """Return the red, green, blue, and alpha (RGBA) bytes of a PNG image in a stream.

    Parameters
    ----------
    stream : io.BytesIO
        PNG image that Matplotlib wrote, at its start.

    Returns
    -------
    ndarray of shape (rows, columns, 4)
        Bytes of the image; an image without alpha gets an opaque alpha channel.
    """
    # Matplotlib writes 8-bit PNG data, so the scaled values are whole numbers.
    image = np.round(mpimg.imread(stream, format="png") * 255).astype(np.uint8)
    if image.shape[2] == 3:
        image = np.concatenate([image, np.full((*image.shape[:2], 1), 255, np.uint8)], axis=2)
    return image


def _class_key(collection: PathCollection) -> str:
    """Return the identity of the sample class of a collection.

    Parameters
    ----------
    collection : matplotlib.collections.PathCollection
        Scatter collection of one sample class.

    Returns
    -------
    str
        The identifier (gid) of a requirement class, because violation texts can repeat, or the
        label of another class.
    """
    gid = str(collection.get_gid() or "")
    return gid if gid.startswith(_REQUIREMENT_GID) else str(collection.get_label())


def _lifted_key(collection: PathCollection) -> tuple[Line2D, Line2D]:
    """Return the legend key of the enlarged marks: a normal mark beside an enlarged one.

    Parameters
    ----------
    collection : matplotlib.collections.PathCollection
        Lifted marks of one class; see :func:`_lift_inside_box`.

    Returns
    -------
    tuple of (matplotlib.lines.Line2D, matplotlib.lines.Line2D)
        Two marks of the class shape and colors: one of the normal legend size, and one
        ``sqrt(_LIFTED_SIZE)`` times as wide with the thick edge of the lifted marks. A legend
        draws a tuple handle side by side with ``HandlerTuple``.
    """
    path = collection.get_paths()[0]
    faces = [color for color in np.atleast_2d(collection.get_facecolor()) if color[3] > 0]
    edges = [color for color in np.atleast_2d(collection.get_edgecolor()) if color[3] > 0]
    face = to_hex(faces[0]) if faces else "none"
    edge = to_hex(edges[0]) if edges else face
    size = float(np.sqrt(_LEGEND_MARKER_AREA))
    marks = tuple(
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MarkerStyle(path),
            markersize=size * factor,
            markerfacecolor=face,
            markeredgecolor=edge,
            markeredgewidth=width,
        )
        for factor, width in (
            (0.8, _FILLED_EDGE_WIDTH),
            (np.sqrt(_LIFTED_SIZE), _LIFTED_EDGE_WIDTH),
        )
    )
    return marks[0], marks[1]


def _even_legend_markers(legend: Legend | None) -> None:
    """Give every sample-class marker of a legend one readable area, in place.

    Parameters
    ----------
    legend : matplotlib.legend.Legend or None
        Export legend, or None when the figure has no legend.

    Notes
    -----
    A legend copies the marker areas of its scatter collections. The marker size choice shrinks
    these areas for a dense projection, so a cross in the legend would shrink to a dot that no
    reader can match with a class. The legend therefore shows each class at ``_LEGEND_MARKER_AREA``
    times the square of its marker scale, so the markers grow with the legend font and have equal
    areas.
    """
    if legend is None:
        return
    area = _LEGEND_MARKER_AREA * float(legend.markerscale) ** 2
    for handle in legend.legend_handles:
        if isinstance(handle, PathCollection):
            handle.set_sizes([area])


@cache
def _warn_baseline_legend_columns() -> None:
    """Warn that the matrix legend columns keep the baseline alignment; the cache warns once."""
    warnings.warn(
        f"Matplotlib {mpl.__version__} Legend has no _legend_handle_box: the Box X-Ray matrix "
        "legend falls back to plain Matplotlib columns, aligned at the baseline, not the top.",
        RuntimeWarning,
        stacklevel=3,
    )


def _plot_style() -> AbstractContextManager[None]:
    """Return the Matplotlib settings context in which the window creates its plot artists.

    Returns
    -------
    contextlib.AbstractContextManager[None]
        ``matplotlib.rc_context`` with :func:`designoptpy.core.plotting.style.figure_style`.

    Notes
    -----
    An artist reads the font and the math font when it is created, so every text that the window
    creates inside this context uses the font of the other DesignOptPy figures. The context sets no
    layout engine, because the window places its axes itself. The explicit font sizes of the window
    stay.
    """
    return cast(AbstractContextManager[None], mpl.rc_context(cast(Any, figure_style())))


def _legend_icon(handle: object) -> QPixmap:
    """Draw the icon of one legend entry from its Matplotlib handle.

    The icons use the renderer of the Quantities and Inspect pages, so a class marker has one look
    everywhere in the window.

    Parameters
    ----------
    handle : object
        Scatter collection, line, or patch of the legend, or a tuple of them for a combined mark.

    Returns
    -------
    QPixmap
        A marker icon for a sample class or a ring, a line icon for a box outline, and a rectangle
        icon for an area. A tuple of a marker and an area shows the two icons side by side. Another
        tuple draws the icons of its parts on top of each other, with a later marker drawn smaller,
        so it shows inside the first. A heading without a mark, and any other handle, give an empty
        icon.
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


def _violation_label(quantity: QuantityOfInterest) -> str:
    """Return the legend text of a violation of one performance requirement.

    Parameters
    ----------
    quantity : QuantityOfInterest
        Quantity of the requirement.

    Returns
    -------
    str
        The ``violation_text`` of the quantity. When that text is blank or the default
        ``violated``, which names no requirement, the quantity and its limit, such as
        ``stress above 0 MPa`` or ``a_max outside 0 to 320 m/s^2``, with the name and the unit as
        math text (see :func:`_math_text`). The text uses words, not ``<`` or ``>``, because the
        Computer Modern text font draws other glyphs in their places.
    """
    text = quantity.violation_text.strip()
    if text and text.casefold() != _DEFAULT_VIOLATION_TEXT:
        return quantity.violation_text
    name = _math_text(quantity.display_name or quantity.name)
    unit = f" {_math_text(quantity.unit)}" if quantity.unit else ""
    lower, upper = float(quantity.lower), float(quantity.upper)
    if np.isfinite(lower) and np.isfinite(upper):
        return f"{name} outside {_bound_text(lower)} to {_bound_text(upper)}{unit}"
    if np.isfinite(upper):
        return f"{name} above {_bound_text(upper)}{unit}"
    if np.isfinite(lower):
        return f"{name} below {_bound_text(lower)}{unit}"
    return f"{name} violated"


def _bound_text(value: float) -> str:
    """Return a bound with four significant digits, written as the tick labels write it.

    Parameters
    ----------
    value : float
        Bound value.

    Returns
    -------
    str
        Text such as ``151.6k``, ``2446``, or ``0.06543``: a magnitude of at least 10,000 takes
        the International System of Units (SI) prefix of :func:`tick_formatter`. A negative value
        starts with a math-text minus sign, because the text font has none. A nonfinite value
        reads as Python writes it.
    """
    if not np.isfinite(value) or value == 0.0:
        return f"{value:g}"
    rounded = float(f"{abs(value):.4g}")
    formatter = tick_formatter(-rounded, rounded)
    text = f"{rounded:.4g}" if formatter is None else str(EngFormatter(sep="")(rounded))
    return f"$-${text}" if value < 0 else text


def _axis_label(name: str | None, unit: str) -> str:
    """Format an axis label from a display name and an optional unit.

    Subscripts and superscripts render as Matplotlib math text; see :func:`_math_text`.

    Parameters
    ----------
    name : str or None
        Display name. None gives an empty name part.
    unit : str
        Unit text. Empty text omits the unit.

    Returns
    -------
    str
        ``"name [unit]"``, or only the name when ``unit`` is empty.
    """

    label = _math_text("" if name is None else name)
    return f"{label} [{_math_text(unit)}]" if unit else label


def wrap_text_to_limit(text: str, character_limit: int) -> str:
    """Wrap text at spaces without splitting words.

    The function appends each space-delimited word to the current line while the line fits, and
    otherwise starts a new line.

    Parameters
    ----------
    text : str
        Text to wrap. Spaces delimit the words. Empty text is returned unchanged.
    character_limit : int
        Preferred maximum line width, at least 1. A word longer than the limit stays intact on its
        own line, because splitting it would change its readable form.

    Returns
    -------
    str
        Lines joined with newline characters.

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    ValueError
        If ``character_limit`` is Boolean, not an integer, or less than 1.

    Examples
    --------
    >>> wrap_text_to_limit("Physically infeasible and bad", 12)
    'Physically\\ninfeasible\\nand bad'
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
