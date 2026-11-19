# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Build the X-Ray window: configuration tabs, the projection panel, and the command row.

The window has three regions. Tabs on the left edit the design variables, the system parameters,
and the quantities of interest (QoIs). They also show the values of a selected sample and hold
the export settings. The right panel shows the Matplotlib canvas with the projections, below a
notice that states whether the plot shows the current inputs. The lower row shows the outcome of
the last operation, the progress of a running job, the commands, and the sample count. A splitter
between the tabs and the projections lets the user give the projections more width.

The window contains no model logic. A control reports an edit through a Qt signal, and the
controller in ``gui.py`` decides what the edit means. A signal is a named notification that calls
every connected function. The controller then writes the accepted values back through the methods
of this class.
"""

from __future__ import annotations

import html
import os
import re
import sys
from collections.abc import Callable, Sequence
from functools import partial
from math import ceil, floor
from typing import cast, override

from matplotlib.colors import to_hex
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from PySide6.QtCore import (
    QCoreApplication,
    QDir,
    QEvent,
    QPoint,
    QRect,
    QSize,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QFont,
    QFontMetrics,
    QHelpEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QResizeEvent,
    QShortcut,
    QStandardItemModel,
    QTextDocumentFragment,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QProgressBar,
    QProxyStyle,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyleOption,
    QStyleOptionFrame,
    QTabBar,
    QTabWidget,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

# isort: split
# Matplotlib selects the Qt library that is already imported, so this import follows PySide6.
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from designoptpy.sso.xray import XRayDomain

from ._widgets import (
    ColorSwatch,
    FocusRing,
    LegendStrip,
    RangeSlider,
    TabFocusMark,
    WrappingRow,
    marker_icon,
)

__all__ = [
    "ERROR_COLOR",
    "MARKER_SCALES",
    "SCRIPT_MARK",
    "WARNING_COLOR",
    "FigureCanvasQTAgg",
    "XRayWindow",
    "exact_text",
    "qt_application",
    "requirement_marker",
    "rich_text",
    "with_unit",
]

# All sizes are device-independent pixels unless a name states another unit.
_FIELD_HEIGHT = 28
_BUTTON_HEIGHT = 34
_RESIZE_DELAY_MILLISECONDS = 120
# A projection tile below this width scrolls instead of shrinking further, unless the user asks
# to fit all projections.
_MINIMUM_TILE_PIXELS = 220
# A scrolling grid shrinks its tiles to this fraction at most, so that complete rows fill the panel.
_ROW_FIT_SHRINK = 0.88
# Numeric fields fit this many digits, so a shortest exact double such as 0.44999999999999996
# shows completely.
_FIELD_DIGITS = 19
# The window text is this many points larger than the application text, because the window
# shows dense technical text next to 12-point plot labels.
_FONT_INCREASE_POINTS = 1.0
ERROR_COLOR = "#cc0000"
WARNING_COLOR = "#bf4000"
_MUTED_COLOR = "#4a4f55"
_MEETS_COLOR = "#1e7b34"
_NEUTRAL_BORDER = "#9aa0a6"

# Background, border, and text colors of the input-change notice in each state.
_NOTICE_COLORS = {
    "current": ("#eaf4ec", "#b9dcc1", "#1d5c2c"),
    "changed": ("#fff4e0", "#f0c36d", "#6b3d00"),
    "running": ("#e8f0fe", "#b3cbf5", "#174a96"),
    "neutral": ("#f1f3f4", "#d0d4d8", "#303438"),
}

# Field background and border of each tone. A secondary field holds a value that the user edits
# less often. A changed field differs from the inputs of the shown plot; its dashed border repeats
# the dashed line of the current box, so the cue does not depend on color alone. The last edit of
# an invalid field was rejected; the field shows the value in use again, so only its border, solid,
# red, and two pixels wide, marks it.
_FIELD_BACKGROUNDS = {"normal": None, "secondary": "#f1f3f4"}
_FIELD_STYLES = {
    "normal": "",
    "secondary": "",
    "changed": (
        "QLineEdit { background: #ffe9bf; border: 1px dashed #8a5a00; border-radius: 3px; "
        "padding: 0 3px; }"
    ),
    "invalid": "QLineEdit { border: 2px solid #cc0000; border-radius: 3px; padding: 0 2px; }",
}
# Text color of disabled labels, check boxes, and slider ticks. It is darker than the style
# default, so a running job leaves the names, units, and row labels readable while they cannot
# change. Disabled buttons keep the light style default, so they still look unavailable.
_DISABLED_TEXT = "#55595e"
# Digits of a locked number field stay darker than other disabled text, because the user still
# reads the values while a job runs.
_DISABLED_VALUE = "#4a4f55"
# Width and height of the revert button beside a changed row, in pixels. It is as tall as a
# number field, so the target is as large as the row allows.
_REVERT_SIZE = _FIELD_HEIGHT
# A window shorter than this many pixels starts with the explanations hidden.
_HINTS_MINIMUM_HEIGHT = 800
# A window whose projection panel would be narrower than this many pixels beside the tabs starts
# with the tabs hidden.
_TABS_MINIMUM_PLOT_WIDTH = 600
# Darker text shades of the error and warning colors. The accent colors mark borders and
# icons; the text uses these shades, so a status message keeps a high contrast.
_STATUS_TEXT = {ERROR_COLOR: "#a30000", WARNING_COLOR: "#8a3b00"}


def layout_choices(
    tiles: int, maximum_columns: int, matrix_columns: int | None = None
) -> tuple[tuple[str, str | int, str], ...]:
    """Return the layout choices of the projection grid: label, grid rule, and tooltip.

    Parameters
    ----------
    tiles : int
        Positive number of projections of the normal view.
    maximum_columns : int
        Positive largest column count, from the domain setting
        ``maximum_number_of_plots_per_row``.
    matrix_columns : int or None, default=None
        Projections per row of the matrix view: the number of design variables minus one,
        the variables other than the vertical one of the row. None offers no matrix view, for
        example with fewer than two variables.

    Returns
    -------
    tuple of (str, str or int, str)
        ``Auto (scrolls)`` (rule ``"auto"``), ``All at once`` (rule ``"all"``), one choice per
        fixed column count from 1 to the smaller of ``maximum_columns`` and ``tiles``, such as
        ``3 per row`` (rule ``3``), and then ``Matrix view`` (rule ``"matrix"``).

    Notes
    -----
    Auto keeps the projections readable and scrolls when needed; All at once shows every
    projection without scrolling. A fixed count places exactly that many projections per row;
    the grid scrolls when the rows do not fit. All these layouts use at most
    ``maximum_columns`` columns, so a session with many projections does not get a long list
    of narrow layouts. A count above ``tiles`` would only leave empty columns.

    The matrix view is the one exception. It is a scatterplot matrix of every ordered pair of
    variables: row ``i`` holds variable ``i`` on the vertical axis, column ``j`` holds variable
    ``j`` on the horizontal axis, and the diagonal tiles name the variables. Each row therefore
    holds ``matrix_columns`` projections and one name tile, whatever the configured maximum.
    """
    limit = f"at most {maximum_columns} per row, the configured maximum"
    choices: list[tuple[str, str | int, str]] = [
        (
            "Auto (scrolls)",
            "auto",
            f"Show the largest projections that fit the panel, {limit}. Projections never get "
            "smaller than a readable size; the grid scrolls instead.",
        ),
        (
            "All at once",
            "all",
            f"Show every projection at once, without scrolling, {limit}, even when they get small.",
        ),
    ]
    for columns in range(1, max(min(maximum_columns, tiles), 1) + 1):
        tooltip = (
            "Show one projection per row at the full panel width. The grid scrolls."
            if columns == 1
            else f"Show exactly {columns} projections per row. The grid scrolls when needed."
        )
        choices.append((f"{columns} per row", columns, tooltip))
    if matrix_columns is not None:
        choices.append(
            (
                "Matrix view",
                "matrix",
                "Show a scatterplot matrix of every ordered pair of variables: row i holds "
                "variable i on the vertical axis, column j holds variable j on the horizontal "
                "axis, and the diagonal names the variables, so each row compares one variable "
                f"with the other {matrix_columns}. Pairs that the shown projections lack are "
                "evaluated first. Another layout returns to the earlier projections.",
            )
        )
    return tuple(choices)


# Choices of the Update Options menu of a model source: the domain option, the menu text, and
# the tooltip. Each choice changes how Update Plot computes, not a declared input.
_UPDATE_OPTIONS = (
    (
        "reuse_unchanged_projections",
        "Reuse unchanged projections after a bound edit",
        "Update Plot copies each projection whose sampling box did not change after a bound "
        "edit, instead of drawing and evaluating its samples again. A projection samples its two "
        "variables over the design space, so a box edit of a shown variable leaves it unchanged. "
        "Turn this on only when the model responses do not depend on the bounds. Copied "
        "projections keep their earlier samples, so a seeded update differs from a full update.",
    ),
    (
        "batch_across_pairs",
        "Evaluate all projections in shared batches",
        "Update Plot draws the samples of all projections first and evaluates them in batches "
        "that span projections, so the model gets fewer calls. This helps a model with a notable "
        "cost per call. Turn this on only when the result of a sample does not depend on the "
        "other samples of its batch. With random marker colors, the markers change.",
    ),
)

# Marker size choices: the label and the factor on the configured marker areas.
# None selects Auto, which the controller resolves per projection from the marker coverage.
MARKER_SCALES: tuple[tuple[str, float | None], ...] = (
    ("Auto", None),
    ("Tiny", 0.3),
    ("Small", 0.6),
    ("Normal", 1.0),
    ("Large", 1.8),
)
# Marker shapes of the violated-requirement classes, in requirement order. Shapes separate the
# classes also for a reader who cannot separate their colors.
_REQUIREMENT_MARKERS = ("^", "s", "v", "D", "X", "P")
# Marker shape of the one common bad class (marker_colors_criterion None).
_COMMON_BAD_MARKER = "D"

# Buttons share one flat style. Keyboard focus shows as the ring of FocusRing on every control,
# so the style sheet draws no focus border. "outline: none" removes the faint Fusion focus box, so
# each control has one focus mark.
_WINDOW_STYLE = """
QFrame#recordPanel { background: #fbfbfc; border: 1px solid #d9dce0; border-radius: 5px; }
QFrame#plotPanel { background: white; border: 1px solid #d9dce0; border-radius: 5px; }
QLabel#pageTitle { font-size: 12pt; font-weight: 600; }
QLabel#recordTitle { font-size: 10.5pt; font-weight: 600; }
QLabel#muted { color: #4a4f55; }
QLabel#muted:disabled { color: #6f747a; }
QPushButton, QToolButton {
    background-color: #f7f8fa; border: 1px solid #a9afb7; border-radius: 4px;
}
QPushButton { padding: 3px 12px; }
QToolButton { padding: 1px 5px; }
QPushButton:hover, QToolButton:hover { background-color: #eaeef4; }
QPushButton:pressed, QToolButton:pressed { background-color: #d9e0e9; }
QPushButton:disabled, QToolButton:disabled {
    color: #9ba1a8; background-color: #f2f3f5; border-color: #d2d6db;
}
QTabBar:disabled { color: #55595e; }
QPushButton, QToolButton, QCheckBox, QTabBar { outline: none; }
QLineEdit:disabled { color: #4a4f55; }
QPushButton#primary {
    background-color: #1f5fbf; color: white; border: 1px solid #174a96;
    border-radius: 4px; padding: 4px 14px; font-weight: 600;
}
QPushButton#primary:hover { background-color: #2668cc; }
QPushButton#primary:pressed { background-color: #174a96; }
QPushButton#primary:disabled { background-color: #b9c6dc; border-color: #b9c6dc; color: #f4f6fa; }
"""
# Qt does not pass a palette down through widgets that have a style sheet, so the disabled
# text color goes into the style sheet. The muted rule above is more specific, so descriptions
# stay lighter than titles while a job runs.
_WINDOW_STYLE += (
    f"QLabel:disabled, QCheckBox:disabled, RangeSlider:disabled {{ color: {_DISABLED_TEXT}; }}\n"
)

# A subscript or superscript mark applies to a braced group or to one letter or digit that ends
# its word. The projection axis labels in ``gui.py`` use the same rule.
SCRIPT_MARK = re.compile(r"[_^](\{[^{}]*\}|[^\W_](?![^\W_]))")

# A closed window stays referenced here until Qt has deleted it. Python's garbage collector can
# run on a worker thread, and a Qt widget must not be deleted on a thread other than its own.
_RETIRED_WINDOWS: set[XRayWindow] = set()


class _FocusFrameFreeStyle(QProxyStyle):
    """Draw every control as the base style does, but without its faint focus frame.

    Notes
    -----
    The window marks keyboard focus itself: a blue border on buttons and the ring of
    :class:`FocusRing` on other controls. The Fusion style adds a pale focus box inside a focused
    check box or tab, which would give such a control two focus marks. This style skips only that
    primitive element (``PE_FrameFocusRect``).
    """

    @override
    def drawPrimitive(
        self,
        element: QStyle.PrimitiveElement,
        option: QStyleOption,
        painter: QPainter,
        widget: QWidget | None = None,
    ) -> None:
        """Draw one primitive element, except the focus frame.

        Parameters
        ----------
        element : QStyle.PrimitiveElement
            Element to draw.
        option : QStyleOption
            State and geometry of the element.
        painter : QPainter
            Painter of the widget.
        widget : QWidget or None, default=None
            Widget that draws the element.

        Returns
        -------
        None
            No return value.
        """
        if element == QStyle.PrimitiveElement.PE_FrameFocusRect:
            return
        super().drawPrimitive(element, option, painter, widget)


def qt_application() -> QApplication:
    """Return the running Qt application, or create one.

    No explicit inputs.

    Returns
    -------
    QApplication
        The application object that every Qt window needs.

    Notes
    -----
    An application that another program created keeps its style. A new application uses the
    Fusion style without its faint focus frame (see :class:`_FocusFrameFreeStyle`), which looks
    the same on every operating system, and the light color scheme,
    which matches the white projection canvas. On Linux without a display, Qt would fail to start.
    The function then selects Qt's ``offscreen`` platform, which draws into memory. A hidden
    window therefore works in batch rendering.
    """
    existing = QApplication.instance()
    if existing is not None:
        return cast(QApplication, existing)
    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    application = QApplication(sys.argv[:1] or ["designoptpy-xray"])
    application.setStyle(_FocusFrameFreeStyle("Fusion"))
    application.styleHints().setColorScheme(Qt.ColorScheme.Light)
    return application


def exact_text(value: float) -> str:
    """Return the shortest text that converts back to exactly the same number.

    Parameters
    ----------
    value : float
        Number to show. Infinite values are allowed.

    Returns
    -------
    str
        Text such as ``0.15``, ``250000``, ``1e+16``, or ``-Inf``.

    Notes
    -----
    Python's ``repr`` gives the shortest decimal text that round-trips to the same
    double-precision number. A field therefore never rounds a bound, and it does not show the
    noise digits of a fixed 17-digit format, such as 0.14999999999999999.
    """
    number = float(value)
    if number in (float("inf"), float("-inf")):
        return "Inf" if number > 0 else "-Inf"
    text = repr(number)
    return text[:-2] if text.endswith(".0") else text


def with_unit(name: str | None, unit: str) -> str:
    """Return ``name [unit]``, or only the name when the unit is empty.

    Parameters
    ----------
    name : str or None
        Display name. None gives an empty name part.
    unit : str
        Unit text.

    Returns
    -------
    str
        Label text.
    """
    label = "" if name is None else name
    return f"{label} [{unit}]" if unit else label


def rich_text(text: str) -> str:
    """Return Qt rich text with TeX-style subscripts and superscripts rendered.

    Parameters
    ----------
    text : str
        Name, unit, or description, such as ``d_{1c}``, ``m/s^2``, or ``max(F_1, F_2)/m``.

    Returns
    -------
    str
        Hypertext Markup Language (HTML) text, such as ``d<sub>...1c...</sub>``. Every other
        character is escaped, so a name such as ``a<b`` shows literally.

    Notes
    -----
    The projection axis labels render the same marks with Matplotlib, so a name reads the same
    in the tabs and on the axes. The rule is that of the axis labels: a mark applies to a braced
    group or to one letter or digit that ends its word. A name such as ``energy_balance`` or
    ``a_b_c`` has no single subscript meaning, so it stays literal. Qt draws a subscript much
    smaller than the text, so the mark holds a larger font size, which Qt then reduces.
    """
    remainder = SCRIPT_MARK.sub("", text)
    if (
        ("_" not in text and "^" not in text)
        or "$" in text
        or "_" in remainder
        or "^" in remainder
        or text.startswith(("_", "^"))
    ):
        return html.escape(text)
    parts: list[str] = []
    end = 0
    for match in SCRIPT_MARK.finditer(text):
        tag = "sub" if match.group(0).startswith("_") else "sup"
        body = match.group(1).removeprefix("{").removesuffix("}")
        parts.append(html.escape(text[end : match.start()]))
        size = 12 if tag == "sub" else 10
        parts.append(f'<{tag}><span style="font-size:{size}pt;">{html.escape(body)}</span></{tag}>')
        end = match.end()
    parts.append(html.escape(text[end:]))
    return "".join(parts)


def rich_label(name: str | None, unit: str) -> str:
    """Return ``name [unit]`` as Qt rich text.

    Parameters
    ----------
    name : str or None
        Display name. None gives an empty name part.
    unit : str
        Unit text. Empty text omits the bracketed unit.

    Returns
    -------
    str
        Rich text with rendered subscripts and superscripts.
    """
    label = rich_text("" if name is None else name)
    if not unit:
        return label
    return f"{label} [{rich_text(unit)}]"


_SUBSCRIPTS = str.maketrans("0123456789+-=()aehijklmnoprstuvx", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ")
_SUPERSCRIPTS = str.maketrans("0123456789+-=()in", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿ")


def unicode_text(text: str) -> str:
    """Return a name with TeX-style marks as Unicode subscripts and superscripts, where possible.

    Parameters
    ----------
    text : str
        Name such as ``F_1``, ``a_{max}``, or ``d_{1c}``.

    Returns
    -------
    str
        Text such as ``F₁`` or ``aₘₐₓ``. Unicode has no subscript for some letters, such as ``c``,
        so such a mark keeps its underscore without braces, as in ``d_1c``.

    Notes
    -----
    A list box shows plain text only, so it cannot render rich text. The rule for a mark is that
    of :func:`rich_text`.
    """
    remainder = SCRIPT_MARK.sub("", text)
    if (
        ("_" not in text and "^" not in text)
        or "$" in text
        or "_" in remainder
        or "^" in remainder
        or text.startswith(("_", "^"))
    ):
        return text
    parts: list[str] = []
    end = 0
    for match in SCRIPT_MARK.finditer(text):
        mark = match.group(0)[0]
        body = match.group(1).removeprefix("{").removesuffix("}")
        table = _SUBSCRIPTS if mark == "_" else _SUPERSCRIPTS
        parts.append(text[end : match.start()])
        if all(ord(character) in table for character in body):
            parts.append(body.translate(table))
        else:
            parts.append(mark + body)
        end = match.end()
    parts.append(text[end:])
    return "".join(parts)


def requirement_marker(index: int, domain: XRayDomain) -> str:
    """Return the marker shape of the violated-requirement class of one QoI.

    Parameters
    ----------
    index : int
        Zero-based QoI index.
    domain : XRayDomain
        Domain that holds the plot options, the color criterion, and the QoIs.

    Returns
    -------
    str
        Matplotlib marker code. A marker in ``plot_options_bad`` applies to every class. Without
        it, each requirement has its own filled shape (an upward triangle, a square, a downward
        triangle, a diamond, a cross, and a plus), so the plots and the Quantities tab show the
        same shape for one requirement. One requirement uses the upward triangle ``^``. The one
        common bad class of ``marker_colors_criterion=None`` uses the diamond ``D``.

    Notes
    -----
    Filled shapes keep their outline at the small marker sizes of a dense projection. The
    strokes of a thin cross or plus would merge into a dot there, and the shape would no longer
    separate the classes for a reader who cannot separate their colors. A triangle and a square
    come first, because their corners stay visible at a few pixels, where a filled plus or
    cross rasterizes to a disc. The first two shapes differ by more than their orientation, so
    two requirements with the same default color stay apart. The common bad class merges every
    requirement, so it takes a shape that no single requirement of a small domain takes; a
    reader who compares it with a figure of separate requirements then does not read it as
    the first requirement.
    """
    if "marker" in domain.plot_options_bad:
        return str(domain.plot_options_bad["marker"])
    if domain.marker_colors_criterion is None:
        return _COMMON_BAD_MARKER
    if len(domain.quantities_of_interest) <= 1:
        return _REQUIREMENT_MARKERS[0]
    return _REQUIREMENT_MARKERS[index % len(_REQUIREMENT_MARKERS)]


def _marker_path(marker: str) -> Path | None:
    """Return the outline of a Matplotlib marker code, or None for an unknown code.

    Parameters
    ----------
    marker : str
        Matplotlib marker code, such as ``x`` or ``o``.

    Returns
    -------
    matplotlib.path.Path or None
        Marker outline in marker units.
    """
    try:
        style = MarkerStyle(marker)
    except ValueError:
        return None
    return style.get_path().transformed(style.get_transform())


def _tooltip(description: str | None, role: str) -> str:
    """Join an optional record description and the role of a control.

    Parameters
    ----------
    description : str or None
        Description of the record. An empty value adds no line.
    role : str
        Explanation of what the control does.

    Returns
    -------
    str
        Tooltip text.
    """
    return f"{description}\n{role}" if description else role


def _label(text: str, *, name: str = "", rich: bool = False, wrap: bool = False) -> QLabel:
    """Create a label with an optional style name, text format, and word wrap.

    Parameters
    ----------
    text : str
        Label text.
    name : str, default=""
        Qt object name that selects a window style rule, such as ``muted`` or ``pageTitle``.
    rich : bool, default=False
        True shows the text as Qt rich text. False shows it literally.
    wrap : bool, default=False
        True wraps long text at word boundaries.

    Returns
    -------
    QLabel
        New label.

    Notes
    -----
    An explicit text format matters. Qt otherwise guesses the format from the text, so an
    escaped name such as ``a &lt; b`` could show its escape code.
    """
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.RichText if rich else Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    if name:
        label.setObjectName(name)
    return label


def _split_page(
    title: str, explanation: str
) -> tuple[QWidget, QVBoxLayout, QVBoxLayout, QScrollArea]:
    """Create a tab page: a fixed header over a scrolling list of panels.

    Parameters
    ----------
    title : str
        Full name of the page content, such as ``Design variables``.
    explanation : str
        One to three sentences that state what the page shows and how to use it.

    Returns
    -------
    tuple[QWidget, QVBoxLayout, QVBoxLayout, QScrollArea]
        The page, the layout of its header, which already holds the title and the explanation,
        the layout of the scrolling content, and the scroll area.

    Notes
    -----
    The header stays visible while the panels scroll, so the explanation and the column headings
    remain in view. Call :func:`_finish_page` after the content is complete.
    """
    page = QWidget()
    outer = QVBoxLayout(page)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)
    header = QWidget()
    header_layout = QVBoxLayout(header)
    header_layout.setContentsMargins(10, 10, 10, 4)
    header_layout.setSpacing(6)
    header_layout.addWidget(_label(title, name="pageTitle"))
    explanation_label = _label(explanation, name="muted", wrap=True)
    explanation_label.setProperty("explanation", True)
    header_layout.addWidget(explanation_label)
    content = QWidget()
    content_layout = QVBoxLayout(content)
    content_layout.setContentsMargins(10, 4, 10, 10)
    content_layout.setSpacing(6)
    area = QScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    # The area itself takes no keyboard focus, because it cannot show a focus mark. Tab moves to
    # the controls inside it, and the area scrolls each focused control into view.
    area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    outer.addWidget(header)
    outer.addWidget(area, 1)
    return page, header_layout, content_layout, area


def _finish_page(area: QScrollArea, content_layout: QVBoxLayout) -> None:
    """End the panel list of a page and keep the page wide enough for its fields.

    Parameters
    ----------
    area : QScrollArea
        Scroll area of the page.
    content_layout : QVBoxLayout
        Layout of the scrolling content.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A scroll area does not pass the minimum width of its content to the window. The area
    therefore takes that width as its own minimum, plus the width of a vertical scroll bar. The
    splitter then cannot make the page so narrow that a numeric field loses its leading digits.
    """
    content_layout.addStretch(1)
    content = cast(QWidget, area.widget())
    area.setMinimumWidth(
        content.minimumSizeHint().width() + area.verticalScrollBar().sizeHint().width()
    )


def _column_header(area: QScrollArea, label_column: int, left: str, right: str) -> QWidget:
    """Create the fixed Lower and Upper headings above the field columns of a page.

    Parameters
    ----------
    area : QScrollArea
        Scroll area of the panels. Its scroll bar takes width from the panels, so the headings
        follow it.
    label_column : int
        Width of the row-label column of the panels, in pixels.
    left, right : str
        Headings of the two field columns.

    Returns
    -------
    QWidget
        Heading row with the column geometry of the panels.

    Notes
    -----
    The headings stay visible while the panels scroll. The row repeats the margins, the spacing,
    and the column widths of the panels, so each heading stands over its field column.
    """
    row = QWidget()
    grid = QGridLayout(row)
    grid.setHorizontalSpacing(8)
    grid.setColumnMinimumWidth(0, label_column)
    grid.setColumnStretch(1, 1)
    grid.setColumnStretch(2, 1)
    grid.addWidget(_label(left, name="muted"), 0, 1, Qt.AlignmentFlag.AlignRight)
    grid.addWidget(_label(right, name="muted"), 0, 2, Qt.AlignmentFlag.AlignRight)
    margin = 20
    grid.setContentsMargins(margin, 0, margin, 0)
    scroll_bar = area.verticalScrollBar()

    def follow_scroll_bar(_minimum: int, maximum: int) -> None:
        """Add the scroll-bar width to the right margin while the scroll bar shows.

        Parameters
        ----------
        _minimum : int
            Unused lowest scroll position.
        maximum : int
            Highest scroll position. A positive value means that the scroll bar shows.

        Returns
        -------
        None
            No return value.
        """
        extra = scroll_bar.sizeHint().width() if maximum > 0 else 0
        grid.setContentsMargins(margin, 0, margin + extra, 0)

    scroll_bar.rangeChanged.connect(follow_scroll_bar)
    return row


def _record_panel(
    title: str,
    description: str | None = None,
    *,
    rich: bool = True,
    label_column: int = 104,
) -> tuple[QFrame, QGridLayout, int, QLabel | None]:
    """Create a framed panel with a bold title and an optional description.

    Parameters
    ----------
    title : str
        Title text, such as the name and unit of a design variable.
    description : str or None, default=None
        Description of the record. An empty value adds no line. Its TeX-style marks render.
    rich : bool, default=True
        True shows the title as Qt rich text, so subscripts render.
    label_column : int, default=104
        Width of the row-label column in pixels.

    Returns
    -------
    tuple[QFrame, QGridLayout, int, QLabel or None]
        The panel, its grid layout, the first free grid row, and the description label.

    Notes
    -----
    The first grid column holds row labels and has one fixed width in every panel, so the fields
    of all panels align with each other and with the fixed column headings.
    """
    panel = QFrame()
    panel.setObjectName("recordPanel")
    grid = QGridLayout(panel)
    grid.setContentsMargins(10, 6, 10, 6)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(4)
    grid.setColumnMinimumWidth(0, label_column)
    grid.addWidget(_label(title, name="recordTitle", rich=rich), 0, 0, 1, 3)
    row = 1
    description_label = None
    if description:
        description_label = _label(rich_text(description), name="muted", rich=True, wrap=True)
        grid.addWidget(description_label, row, 0, 1, 3)
        row += 1
    return panel, grid, row, description_label


class _ShortenedField(QLineEdit):
    """Edit one text, and show a shortened form while the text is longer than the field.

    Parameters
    ----------
    text : str
        Initial text.
    keep_end : bool, default=False
        False keeps the start of the text, as a number needs. True keeps the end, as a folder
        path needs, because its last folder names it.

    Notes
    -----
    While the field has no focus and its text does not fit, the field draws a shortened text
    with an ellipsis (…), and its tooltip adds the full text. A number keeps its sign and its
    leading digits, and it always keeps its exponent, such as ``e-05``: only digits of the
    mantissa give way to the ellipsis, so the shown text never reads as another magnitude. A
    path keeps its end after a leading ellipsis. With the focus, the field shows the whole text
    as usual, so the user can move through all of it.
    """

    def __init__(self, text: str, *, keep_end: bool = False) -> None:
        """Create the field.

        The inputs are documented by the class, and the method returns None.
        """
        super().__init__(text)
        self._keep_end = keep_end

    def _text_is_cut(self) -> bool:
        """Return whether the text is wider than the text area of the field.

        No explicit inputs.

        Returns
        -------
        bool
            True when the field cannot show the whole text.
        """
        return self.fontMetrics().horizontalAdvance(self.text()) > self._text_area().width()

    def _text_area(self) -> QRect:
        """Return the rectangle in which the field draws its text.

        No explicit inputs.

        Returns
        -------
        QRect
            Text area without the frame, the padding, the text margins, and the two pixels
            that a line edit keeps on each side of its text.
        """
        option = QStyleOptionFrame()
        self.initStyleOption(option)
        area = self.style().subElementRect(QStyle.SubElement.SE_LineEditContents, option, self)
        return area.marginsRemoved(self.textMargins()).adjusted(2, 0, -2, 0)

    def _shortened(self, width: int) -> str:
        """Return the longest shortened text that fits a width.

        Parameters
        ----------
        width : int
            Available width in pixels.

        Returns
        -------
        str
            Text with one ellipsis: the start and the exponent of a number, or the end of a path,
            cut at a folder separator when one fits.
            A width too small for any digit gives the ellipsis and the exponent alone.
        """
        metrics = self.fontMetrics()
        text = self.text()
        if self._keep_end:
            # A cut at a folder separator keeps whole folder names; a cut inside a name is the
            # fallback for a last folder that is too long alone.
            separators = [index for index, character in enumerate(text) if character in "\\/"]
            for index in separators:
                candidate = f"…{text[index:]}"
                if metrics.horizontalAdvance(candidate) <= width:
                    return candidate
            for count in range(len(text) - 1, 0, -1):
                candidate = f"…{text[-count:]}"
                if metrics.horizontalAdvance(candidate) <= width:
                    return candidate
            return "…"
        marker = max(text.rfind("e"), text.rfind("E"))
        body, exponent = (text[:marker], text[marker:]) if marker > 0 else (text, "")
        for count in range(len(body) - 1, 0, -1):
            candidate = f"{body[:count]}…{exponent}"
            if metrics.horizontalAdvance(candidate) <= width:
                return candidate
        return f"…{exponent}"

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the field, then replace a text that does not fit by its shortened form.

        Parameters
        ----------
        event : QPaintEvent
            Paint event, which holds no needed value.

        Returns
        -------
        None
            No return value.
        """
        super().paintEvent(event)
        if self.hasFocus() or not self._text_is_cut():
            return
        group = QPalette.ColorGroup.Active if self.isEnabled() else QPalette.ColorGroup.Disabled
        area = self._text_area()
        painter = QPainter(self)
        # The cover includes the two-pixel margins beside the text area, where the line edit can
        # also draw the start or the end of a glyph.
        painter.fillRect(
            area.adjusted(-2, 0, 2, 0), self.palette().color(group, QPalette.ColorRole.Base)
        )
        painter.setPen(self.palette().color(group, QPalette.ColorRole.Text))
        painter.drawText(area, int(self.alignment()), self._shortened(area.width()))

    @override
    def event(self, event: QEvent) -> bool:
        """Add the full text to the tooltip of a shortened text.

        Parameters
        ----------
        event : QEvent
            Qt event. A tooltip request of a shortened text shows the full text.

        Returns
        -------
        bool
            True when the method showed the tooltip, else the result of the base method.
        """
        if event.type() == QEvent.Type.ToolTip and self._text_is_cut():
            QToolTip.showText(
                cast(QHelpEvent, event).globalPos(),
                f"{self.toolTip()}\nFull value: {self.text()}",
                self,
            )
            return True
        return super().event(event)


def _number_field(text: str, *, tooltip: str, tone: str = "normal") -> QLineEdit:
    """Create one right-aligned numeric text field that fits an exact double.

    Parameters
    ----------
    text : str
        Initial text.
    tooltip : str
        Explanation shown when the pointer rests on the field.
    tone : str, default="normal"
        Base background tone: ``normal`` or ``secondary``. A secondary field holds a value that
        the user edits less often, such as a design-space bound.

    Returns
    -------
    QLineEdit
        New text field.

    Notes
    -----
    Right alignment puts the digits of equal place values under each other. The minimum width
    fits the shortest exact text of most doubles. A longer text shows its start, so a field
    never shows trailing digits without their leading digits.
    """
    field = _ShortenedField(text)
    field.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    field.setFixedHeight(_FIELD_HEIGHT)
    field.setMinimumWidth(field.fontMetrics().horizontalAdvance("0" * _FIELD_DIGITS) + 14)
    field.setToolTip(tooltip)
    field.setCursorPosition(0)
    field.setProperty("baseTone", tone)
    field.setProperty("baseToolTip", tooltip)
    _paint_field(field, tone)
    return field


def _paint_field(field: QLineEdit, tone: str) -> None:
    """Show one of the tones of ``_FIELD_STYLES`` on a field.

    Parameters
    ----------
    field : QLineEdit
        Field to paint.
    tone : str
        ``normal``, ``secondary``, ``changed``, or ``invalid``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The normal and secondary tones change only the background through the palette, so the field
    keeps the frame of the style. The changed and invalid tones also draw their own border,
    because a border style is a cue that does not depend on color.
    """
    palette = field.palette()
    color = _FIELD_BACKGROUNDS.get(tone)
    base = QApplication.palette().color(QPalette.ColorRole.Base) if color is None else QColor(color)
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        palette.setColor(group, QPalette.ColorRole.Base, base)
    # A locked field keeps readable digits, because the user still reads its value during a job.
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(_DISABLED_VALUE))
    field.setPalette(palette)
    field.setStyleSheet(_FIELD_STYLES[tone])


def _value_label(text: str) -> QLabel:
    """Create a read-only, selectable, right-aligned number label of the Inspect page.

    Parameters
    ----------
    text : str
        Initial text.

    Returns
    -------
    QLabel
        New label. The user can select and copy its text.

    Notes
    -----
    The exact values are long digit strings, so they use a text one point larger than the
    window text. The Inspect cards have room for the wider column.
    """
    label = _label(text)
    font = label.font()
    if font.pointSizeF() > 0:
        font.setPointSizeF(font.pointSizeF() + 1.0)
        label.setFont(font)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
    label.setMinimumHeight(24)
    return label


def _text_value(text: str, *, rich: bool = False) -> QLabel:
    """Create a read-only, selectable, left-aligned text value of the Inspect page.

    Parameters
    ----------
    text : str
        Initial text.
    rich : bool, default=False
        True shows the text as Qt rich text.

    Returns
    -------
    QLabel
        New label. Text values read from the left, as a sentence does.
    """
    label = _label(text, rich=rich, wrap=True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setMinimumHeight(24)
    return label


def _parameters_reach_model(domain: XRayDomain) -> bool:
    """Return whether a constant parameter reaches the model of the domain.

    Parameters
    ----------
    domain : XRayDomain
        Domain that holds the parameter records and the evaluator.

    Returns
    -------
    bool
        True when parameters exist and a plain function evaluator receives them.

    Notes
    -----
    Stored rows have no model, and a model object with an ``evaluate`` or ``response`` method
    receives no parameter vector.
    """
    return (
        bool(domain.parameters)
        and domain.sample_data is None
        and not hasattr(domain.evaluator, "evaluate")
        and not hasattr(domain.evaluator, "response")
    )


def _tab_signature(domain: XRayDomain) -> tuple[object, ...]:
    """Return the domain properties that define the controls and labels of the tabs.

    Parameters
    ----------
    domain : XRayDomain
        Domain that holds the records.

    Returns
    -------
    tuple
        Names, units, and descriptions of the variables, the QoIs, and the shown parameters, each
        group separately. It also holds the violation texts, the requirement markers, whether the
        evaluator owns its limits, and the color of the draggable lines, which the sliders show.
        Numeric values are not part of the signature, because the controls show them.
    """
    parameters = domain.parameters if _parameters_reach_model(domain) else ()
    quantities = domain.quantities_of_interest
    return (
        tuple((item.display_name, item.unit, item.description) for item in domain.variables),
        tuple(
            (item.display_name, item.unit, item.description, item.violation_text)
            for item in quantities
        ),
        tuple(requirement_marker(index, domain) for index in range(len(quantities))),
        tuple((item.display_name, item.unit, item.description) for item in parameters),
        hasattr(domain.evaluator, "evaluate"),
        to_hex(cast(str, domain.draggable_lines_color)),
    )


def projection_grid(
    tiles: int, maximum_columns: int, width: float, height: float, rule: str | int = "auto"
) -> tuple[int, int, float, bool]:
    """Choose the column count and the tile size of the projection grid for a panel size.

    Parameters
    ----------
    tiles : int
        Positive number of square tiles, one per projection.
    maximum_columns : int
        Positive largest number of columns, from the domain setting.
    width, height : float
        Positive panel size in pixels.
    rule : str or int, default="auto"
        ``auto`` keeps tiles readable, ``all`` shows every tile without scrolling, and a positive
        number fixes the columns.

    Returns
    -------
    tuple[int, int, float, bool]
        Rows, columns, the tile side in pixels, and whether the grid needs a vertical scroll bar.

    Notes
    -----
    The ``auto`` and ``all`` rules first look for the grid that shows every tile without
    scrolling. Among the column counts, they keep the one with the largest square tile that fits
    both the width and the height. With ``auto``, a tile narrower than ``_MINIMUM_TILE_PIXELS``
    would crowd its labels, so the grid then uses as many columns of at least that width as fit,
    takes the full width, and scrolls vertically. When a tile smaller by at most
    ``1 - _ROW_FIT_SHRINK`` lets one more complete row fit the panel, the grid uses that tile, so
    the panel does not end in a cut row. A fixed column count takes the full width, but a tile
    never gets taller than the panel, and the grid scrolls when needed. The caller
    subtracts the scroll-bar width before it calls the method for a scrolling grid.
    """
    if isinstance(rule, int):
        columns = min(max(rule, 1), tiles)
        # A tile is never taller than the panel, so one tile always shows completely.
        side = min(width / columns, height)
        rows = ceil(tiles / columns)
        return rows, columns, side, rows * side > height
    best = (1, 1, 0.0)
    for columns in range(1, max(maximum_columns, 1) + 1):
        rows = ceil(tiles / columns)
        side = min(width / columns, height / rows)
        if side > best[2]:
            best = (rows, columns, side)
    if rule == "all" or best[2] >= _MINIMUM_TILE_PIXELS:
        return best[0], best[1], best[2], False
    columns = min(max(floor(width / _MINIMUM_TILE_PIXELS), 1), max(maximum_columns, 1), tiles)
    side = width / columns
    # A slightly smaller tile can show one more complete row, so no row is cut at the bottom.
    complete = min(ceil(height / side), ceil(tiles / columns))
    fitted = height / complete
    if fitted >= _ROW_FIT_SHRINK * side:
        side = fitted
    return ceil(tiles / columns), columns, side, True


class _ProjectionArea(QScrollArea):
    """Show the canvas with square projection tiles, and choose the grid from the panel size.

    The method of :func:`projection_grid` decides the rows, the columns, and the tile size. This
    class waits until the panel stops changing size before it resizes the canvas. A canvas
    resize requires a complete redraw, so resizing the window stays fluid.

    Parameters
    ----------
    canvas : FigureCanvasQTAgg
        Canvas of the projection figure.
    tiles : int
        Positive number of tiles, one per projection. :meth:`set_view` changes it.
    maximum_columns : int
        Positive largest number of columns of the automatic rules, from the domain setting.
    report_grid : callable
        Function that receives the rows, the columns, and whether the canvas changes size,
        before the canvas changes size. The controller places the axes with them. A visible
        canvas that changes size sends its own resize event, which places the axes again at the
        new size, so the controller then needs no layout pass of its own.

    Notes
    -----
    In the single-projection view, the area shows one projection and no scroll bar. The canvas
    then has the size of one tile, and the grid has one row and one column; the controller
    shows only the chosen projection on it. The mouse wheel steps to the previous or the next
    projection and emits ``focus_step``, so the shown projection always matches the projection
    selector.
    """

    focus_step = Signal(int)

    def __init__(
        self,
        canvas: FigureCanvasQTAgg,
        tiles: int,
        maximum_columns: int,
        report_grid: Callable[[int, int, bool], None],
    ) -> None:
        """Store the grid limits, show the canvas, and create the resize timer.

        The inputs are documented by the class, and the method returns None.
        """
        super().__init__()
        self._canvas = canvas
        self._tiles, self._largest_columns = tiles, maximum_columns
        self._report_grid = report_grid
        self._rule: str | int = "auto"
        self._focus: int | None = None
        self._columns, self._side = 1, 1.0
        self._busy = QLabel(self)
        self._busy.setStyleSheet("QLabel { background: rgba(255, 255, 255, 150); }")
        self._busy.hide()
        self._sized = False
        self.setWidget(canvas)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea { background: white; border: none; }")
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(_RESIZE_DELAY_MILLISECONDS)
        self._resize_timer.timeout.connect(self._fit_canvas)

    def set_rule(self, rule: str | int) -> None:
        """Choose the grid rule and fit the canvas again.

        Parameters
        ----------
        rule : str or int
            Grid rule of :func:`projection_grid`.

        Returns
        -------
        None
            No return value.
        """
        self._rule = rule
        if self._sized:
            self._fit_canvas()

    def set_view(self, tiles: int, rule: str | int) -> None:
        """Change the number of tiles and the grid rule together, and fit the canvas once.

        Parameters
        ----------
        tiles : int
            Positive number of tiles of the new view.
        rule : str or int
            Grid rule of :func:`projection_grid`.

        Returns
        -------
        None
            No return value. The view starts at the top of the grid.
        """
        self._tiles, self._rule, self._focus = tiles, rule, None
        if self._sized:
            self._fit_canvas()
        self.verticalScrollBar().setValue(0)

    def set_focus(self, tile: int | None) -> None:
        """Show one projection large, or return to the grid of the chosen rule.

        Parameters
        ----------
        tile : int or None
            Zero-based projection index, or None for the grid.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The single-projection view sizes the canvas for one tile. The tile takes the full panel
        width and is never taller than the panel, so the chosen projection shows completely and
        is wider than tall. The canvas memory and each full draw therefore cover one projection,
        whatever the number of projections. A step to another projection changes which
        projection the controller shows and draws that projection; it does not scroll. The rule
        of the grid stays stored.
        """
        self._focus = tile
        if self._sized:
            self._fit_canvas()
        if tile is None:
            self.verticalScrollBar().setValue(0)

    def set_busy(self, busy: bool) -> None:
        """Cover the plots with a pale layer while a job runs, or remove it.

        Parameters
        ----------
        busy : bool
            True shows the layer.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The plots stay visible but pale, so the user sees that they show the previous result
        while the job computes a new one. The notice above the plots states this in words, so
        no text covers the plots.
        """
        if not busy:
            self._busy.hide()
            return
        self._busy.setGeometry(self.viewport().geometry())
        self._busy.raise_()
        self._busy.show()

    @override
    def wheelEvent(self, event: QWheelEvent) -> None:
        """Step to a neighboring projection in the single-projection view, and scroll otherwise.

        Parameters
        ----------
        event : QWheelEvent
            Qt wheel event.

        Returns
        -------
        None
            No return value.
        """
        if self._focus is None:
            super().wheelEvent(event)
            return
        steps = event.angleDelta().y()
        if steps:
            self.focus_step.emit(-1 if steps > 0 else 1)
        event.accept()

    @override
    def resizeEvent(self, event: QResizeEvent) -> None:
        """Fit the canvas at once on the first layout, and later after a short delay.

        Parameters
        ----------
        event : QResizeEvent
            Qt resize event.

        Returns
        -------
        None
            No return value.
        """
        super().resizeEvent(event)
        self._busy.setGeometry(self.viewport().geometry())
        if self._sized:
            self._resize_timer.start()
        else:
            self._sized = True
            self._fit_canvas()

    def _fit_canvas(self) -> None:
        """Choose the grid for the panel size, report it, and set the canvas size.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A scrollbar takes width from the canvas, and a narrower canvas needs a smaller height. A
        layout that reacts to the scrollbar can therefore alternate between two sizes. This method
        decides once from the full panel size, so it cannot alternate.

        The single-projection view lays out one tile in one column; see :meth:`set_focus`.
        """
        width, height = self.width(), self.height()
        focused = self._focus is not None
        tiles = 1 if focused else self._tiles
        rule: str | int = 1 if focused else self._rule
        maximum_columns = min(self._largest_columns, tiles)
        rows, columns, side, scrolls = projection_grid(tiles, maximum_columns, width, height, rule)
        if scrolls:
            usable = max(width - self.verticalScrollBar().sizeHint().width(), 1)
            rows, columns, side, _ = projection_grid(tiles, maximum_columns, usable, height, rule)
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn
            if scrolls and not focused
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._columns, self._side = columns, side
        canvas_width = side * columns
        if focused:
            # The single-projection view fills the panel width, so its tile is wider than tall.
            canvas_width = max(width, side)
        size = QSize(max(int(canvas_width), 1), max(int(side * rows), 1))
        # Qt delivers the resize event of a hidden canvas only when it is shown.
        resized = self._canvas.isVisible() and size != self._canvas.size()
        self._report_grid(rows, columns, resized)
        self._canvas.setFixedSize(size)


class XRayWindow(QMainWindow):
    """Hold the controls of one X-Ray session and report the edits of the user.

    Parameters
    ----------
    domain : XRayDomain
        Domain whose records define the tabs.
    canvas : FigureCanvasQTAgg
        Canvas of the projection figure.
    tiles : int
        Positive number of grid tiles of the normal view, one per selected pair.
    save_path : str
        Initial text of the save-folder field.

    Attributes
    ----------
    tabs : QTabWidget
        Configuration tabs.
    values_page : QWidget
        Inspect page, which shows the values of a selected sample.
    space_fields, box_fields : list of tuple of QLineEdit
        Lower and upper design-space fields and solution-box fields, one pair per variable.
    sliders : list of RangeSlider
        Solution-box slider of each variable.
    parameter_fields : list of QLineEdit
        Value field of each constant parameter.
    limit_fields : list of tuple of QLineEdit
        Lower and upper limit fields, one pair per QoI.
    active_checkboxes : list of QCheckBox
        Apply-limits checkbox of each QoI.
    color_swatches : list of ColorSwatch
        Violation color of each QoI.
    selected_fields : list of QLabel
        Read-only values of the selected sample: the design variables, then the QoIs.
    quantity_state_labels : list of QLabel
        Whether the selected sample meets the limits of each QoI.
    classification_label, projection_label : QLabel
        Class of the selected sample and the projection where the user selected it.
    response_field, feasibility_field : QLabel
        Read-only response and physical feasibility of the selected sample.
    response_label : str
        Label of the response field: ``Model response:`` or ``Stored response:``.
    save_path_field : QLineEdit
        Parent folder of exports.
    optimization_state_label : QLabel
        Whether an optimization result is stored and current.
    buttons : dict of str to QPushButton or QToolButton
        Command buttons ``update``, ``optimize``, ``cancel``, ``save``, ``browse``,
        ``discard_optimization``, ``revert``, ``clear_selection``, and the four ``step_*``
        buttons of the Inspect page.
    status_field : QLabel
        Read-only outcome of the last operation.
    progress_bar : QProgressBar
        Progress of a running job. It is hidden, but keeps its space, when no job runs.
    freshness_label : QLabel
        Persistent notice, above the projections, about input changes since the last plot update.
    notice_frame : QFrame
        Colored frame of the notice. It holds the notice text and, at its right end, the Revert
        Box and Show All Projections buttons.
    hint_label : QLabel
        Explanation of the projections and of what a click on them does on the current tab.
    legend_strip : LegendStrip
        Legend above the projections: the sample classes in one row group, and the box marks in
        the next.
    plot_size_box, marker_size_box, show_box : QComboBox
        Layout, marker size, and display choices (Samples or Class shares). The last layout,
        Matrix view, shows every ordered pair of variables as a scatterplot matrix. A change
        between it and another layout emits ``matrix_view_requested``; the controller then
        calls :meth:`show_view`. A display change emits ``share_view_changed``.
    hints_box : QCheckBox
        Show hints: shows or hides the explanations.
    samples_field : QLineEdit or None
        Samples per projection field, or None with stored samples.
    update_options : dict[str, QAction]
        Checkable actions of the Update Options menu, keyed by domain option name. Each toggle
        emits ``update_option_toggled``. Empty with stored samples, which call no model.
    data_points_label : QLabel or None
        Data points label with stored samples, or None otherwise.

    Notes
    -----
    Each signal carries the indices that identify the edited control, then the proposed value.
    The bound index is 0 for a lower bound and 1 for an upper bound. Text fields report through
    ``editingFinished``, which Qt emits on Enter and when the field loses the focus. A partly typed
    number is therefore never applied.
    """

    box_bound_edited = Signal(int, int, str)
    space_bound_edited = Signal(int, int, str)
    box_interval_edited = Signal(int, float, float)
    parameter_edited = Signal(int, str)
    limit_edited = Signal(int, int, str)
    active_toggled = Signal(int, bool)
    color_edited = Signal(int, object)
    samples_edited = Signal(str)
    update_option_toggled = Signal(str, bool)
    save_path_edited = Signal(str)
    grid_changed = Signal(int, int, bool)
    matrix_view_requested = Signal(bool)
    marker_scale_changed = Signal(object)
    share_view_changed = Signal(bool)
    revert_requested = Signal()
    bound_revert_requested = Signal(int, bool, int)
    row_revert_requested = Signal(int, bool)
    clear_selection_requested = Signal()
    selection_step_requested = Signal(int, int)
    closing = Signal()

    def __init__(
        self,
        domain: XRayDomain,
        canvas: FigureCanvasQTAgg,
        tiles: int,
        save_path: str,
    ) -> None:
        """Build the tabs, the projection panel, and the command row.

        The inputs are documented by the class, and the method returns None.
        """
        super().__init__()
        self.setWindowTitle("Solution Space Box X-Ray")
        font = self.font()
        if font.pointSizeF() > 0:
            font.setPointSizeF(font.pointSizeF() + _FONT_INCREASE_POINTS)
            self.setFont(font)
        self.setStyleSheet(_WINDOW_STYLE)
        self._retired = False
        self._domain = domain
        self._stored = domain.sample_data is not None
        self._noun = "point" if self._stored else "sample"
        # The word for an accepted design: "valid" with physical feasibility requirements, else
        # "good"; the controller sets it from the drawn classes (set_class_word).
        self._class_word = "good"
        metrics = QFontMetrics(self.font())
        # One row-label width for the Parameters and Quantities panels and their heading rows,
        # wide enough for the longest label and for a check box with its text. The Variables
        # panels also hold the row revert button in their label column, so their column is wider.
        # The Inspect page has longer labels and its own width, so the editing pages stay narrow.
        self._label_column = 28 + max(
            metrics.horizontalAdvance(text) for text in ("— — Solution box", "Apply limits")
        )
        self._variable_column = 10 + _REVERT_SIZE + metrics.horizontalAdvance("— — Solution box")
        self._inspect_column = 12 + max(
            metrics.horizontalAdvance(text) for text in ("Physical feasibility:", "Selected in:")
        )
        self._discard_available = False
        self._save_available = True
        self._controls_enabled = True
        # Control that had the focus when a job started, or None.
        self._focus_before_job: QWidget | None = None
        self._changed_fields: set[QLineEdit] = set()
        self._row_reverts: dict[tuple[int, bool], QToolButton] = {}
        self._error_actions: dict[QLineEdit, QAction] = {}
        self._notice_texts: list[str] = []
        # The last measured state of each reserved label, and one hidden measuring label each.
        self._reserved: dict[QLabel, tuple[object, ...]] = {}
        self._probes: dict[QLabel, QLabel] = {}
        self._invalid_field: QLineEdit | None = None
        # The view that the plots show, and the layout of the normal view. The Layout box can
        # name the matrix view before the plots show it, while its projections are evaluated.
        self._matrix_view = False
        self._grid_rule: str | int = "auto"
        self._hints_chosen = False
        self._automatic_hints = False
        # True after the user showed or hid the tabs; the window then stops choosing for them.
        self._tabs_chosen = False
        self.buttons: dict[str, QPushButton | QToolButton] = {}
        self.tabs = QTabWidget()
        self.samples_field: QLineEdit | None = None
        self.update_options: dict[str, QAction] = {}
        self.data_points_label: QLabel | None = None
        self._export_page = self._build_export_page(save_path)
        self.build_tabs()
        self.tabs.currentChanged.connect(self._show_hint)

        hide_tabs = QToolButton()
        hide_tabs.setText("« Hide Tabs (T)")
        hide_tabs.setFixedHeight(_FIELD_HEIGHT - 4)
        hide_tabs.setToolTip(
            "Hide the tabs and give the projections the full window width. The T key shows or "
            "hides the tabs."
        )
        hide_tabs.clicked.connect(partial(self.set_tabs_visible, False))
        self.tabs.setCornerWidget(hide_tabs, Qt.Corner.TopRightCorner)
        self.buttons["hide_tabs"] = hide_tabs
        QShortcut("T", self).activated.connect(self._toggle_tabs)
        QShortcut("I", self).activated.connect(self._open_inspect)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.tabs)
        splitter.addWidget(self._build_plot_panel(domain, canvas, tiles))
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setHandleWidth(8)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addWidget(splitter, 1)
        layout.addWidget(self._build_command_row(domain))
        self.setCentralWidget(central)
        self._show_hint()
        self._focus_ring = FocusRing(self)
        self._focus_ring.follow(None)
        self._tab_focus = TabFocusMark(self.tabs.tabBar())
        cast(QApplication, QApplication.instance()).focusChanged.connect(self._follow_focus)

    def build_tabs(self) -> None:
        """Create all tab pages from the current domain records, replacing earlier pages.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The Parameters tab appears only when constant parameters exist and a model receives them;
        see ``_parameters_reach_model``. The Export page holds no record, so it stays. New
        selected-value fields start without a value, because the old values belong to the old
        records. A retiring field reports nothing, because its index can name another record now.
        The tab texts are short, so all tabs fit a narrow panel. Each tooltip holds the full name.
        """
        domain = self._domain
        current = self.tabs.currentIndex()
        while self.tabs.count():
            page = cast(QWidget, self.tabs.widget(0))
            if page is not self._export_page:
                # Removing a page takes the focus from its field, which reports a finished edit.
                for field in page.findChildren(QLineEdit):
                    field.blockSignals(True)
                    field.setProperty("retired", True)
                page.deleteLater()
            self.tabs.removeTab(0)
        self._changed_fields.clear()
        self._invalid_field = None
        self._row_reverts.clear()
        self._error_actions.clear()
        self.parameter_fields: list[QLineEdit] = []
        pages = [(self._design_page(domain), "Variables", "Design variables")]
        if _parameters_reach_model(domain):
            pages.append((self._parameter_page(domain), "Parameters", "System parameters"))
        pages.append((self._quantity_page(domain), "Quantities", "Quantities of interest"))
        self.values_page = self._values_page(domain)
        pages.append((self.values_page, "Inspect (I)", f"Inspect a selected {self._noun}. Key: I."))
        pages.append((self._export_page, "Export", "Save figures and data"))
        for page, text, tooltip in pages:
            # New pages take the lock state of a running job; see set_controls_enabled.
            page.setEnabled(self._controls_enabled)
            index = self.tabs.addTab(page, text)
            self.tabs.setTabToolTip(index, tooltip)
        self.tabs.setCurrentIndex(max(current, 0))
        self._tab_signature = _tab_signature(domain)
        if hasattr(self, "hints_box"):
            self._apply_hints()

    def _design_page(self, domain: XRayDomain) -> QWidget:
        """Create one panel per design variable with labeled bound fields and a range slider.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the variable records.

        Returns
        -------
        QWidget
            Page with a fixed header and the scrolling variable panels.

        Notes
        -----
        Each panel has two labeled rows. The design-space row holds the explored interval, with a
        gray field background, because the user edits it less often. The solution-box row holds
        the candidate interval. Its label shows a dashed line in the color of the draggable box
        lines, so the row and the plot lines read as one thing. The slider spans the design space,
        and its handles are the solution-box bounds. The Lower and Upper headings stay above the
        field columns while the panels scroll. Show Descriptions and Show Sliders hide the
        descriptions or the sliders with the note about their keys, so more variables fit without
        scrolling. The descriptions stay in the field tooltips. The ↶ button beside a changed row
        reverts the bounds of that row to their values at the last plot update. The context menu of
        a changed field reverts that one bound.
        """
        if self._stored:
            explanation = (
                "The design space is the explored interval of a variable. The solution box is the "
                "candidate interval inside it. Each projection shows the stored data points whose "
                "other variables lie inside the solution box."
            )
            other = "Plots show the points whose other coordinates lie within this box."
        else:
            explanation = (
                "The design space is the explored interval of a variable. The solution box is the "
                "candidate interval inside it. Each projection varies two variables over their "
                "design space and samples the other variables inside the solution box."
            )
            other = "Other plot coordinates are sampled within this box."
        page, header, layout, area = _split_page("Design variables", explanation)
        slider_note = _label(
            "Tab moves to a slider handle; the arrow keys then move it.", name="muted", wrap=True
        )
        header.addWidget(slider_note)
        show_descriptions = QCheckBox("Show descriptions")
        show_descriptions.setChecked(True)
        show_descriptions.setToolTip(
            "Hide the variable descriptions to see more variables at once. The descriptions stay "
            "in the field tooltips."
        )
        show_sliders = QCheckBox("Show sliders")
        show_sliders.setChecked(True)
        show_sliders.setToolTip(
            "Hide the range sliders to see more variables at once. Without them, type the bounds "
            "or drag the box edges in the plots."
        )
        toggles = QHBoxLayout()
        toggles.setSpacing(16)
        toggles.addWidget(show_descriptions)
        toggles.addWidget(show_sliders)
        toggles.addStretch(1)
        header.addLayout(toggles)
        header.addWidget(_column_header(area, self._variable_column, "Lower", "Upper"))
        self.space_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.box_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.sliders: list[RangeSlider] = []
        # The note names the slider keys, so it hides with the sliders.
        descriptions: list[QWidget] = []
        slider_parts: list[QWidget] = [slider_note]
        accent = to_hex(cast(str, domain.draggable_lines_color))
        roles = {
            "space_lower": "Set the lowest explored value. Plot pairs span the design space.",
            "box_lower": f"Set the lowest solution-box value. {other}",
            "box_upper": f"Set the highest solution-box value. {other}",
            "space_upper": "Set the highest explored value. Plot pairs span the design space.",
        }
        for index, variable in enumerate(domain.variables):
            description = variable.description
            panel, grid, row, description_label = _record_panel(
                rich_label(variable.display_name, variable.unit),
                description,
                label_column=self._variable_column,
            )
            if description_label is not None:
                descriptions.append(description_label)
            space_lower = _number_field(
                exact_text(variable.lower),
                tooltip=_tooltip(description, roles["space_lower"]),
                tone="secondary",
            )
            space_upper = _number_field(
                exact_text(variable.upper),
                tooltip=_tooltip(description, roles["space_upper"]),
                tone="secondary",
            )
            box_lower = _number_field(
                exact_text(variable.box_lower), tooltip=_tooltip(description, roles["box_lower"])
            )
            box_upper = _number_field(
                exact_text(variable.box_upper), tooltip=_tooltip(description, roles["box_upper"])
            )
            grid.addWidget(space_lower, row, 1)
            grid.addWidget(space_upper, row, 2)
            box_label = _label(
                f'<span style="color:{accent}; font-weight:700;">&#8212; &#8212;</span>'
                "&nbsp;Solution box",
                rich=True,
            )
            grid.addWidget(box_lower, row + 1, 1)
            grid.addWidget(box_upper, row + 1, 2)
            self._report_text(space_lower, partial(self.space_bound_edited.emit, index, 0))
            self._report_text(box_lower, partial(self.box_bound_edited.emit, index, 0))
            self._report_text(box_upper, partial(self.box_bound_edited.emit, index, 1))
            self._report_text(space_upper, partial(self.space_bound_edited.emit, index, 1))
            for field, box, bound in (
                (space_lower, False, 0),
                (space_upper, False, 1),
                (box_lower, True, 0),
                (box_upper, True, 1),
            ):
                self._offer_revert(field, index, box, bound)
            # The revert button sits at the right end of the row label, next to the fields that it
            # reverts, so the fields keep the full width of their columns.
            for label, box, grid_row, part in (
                (_label("Design space"), False, row, "design-space"),
                (box_label, True, row + 1, "solution-box"),
            ):
                cell = QWidget()
                cell_layout = QHBoxLayout(cell)
                cell_layout.setContentsMargins(0, 0, 0, 0)
                cell_layout.setSpacing(4)
                cell_layout.addWidget(label)
                cell_layout.addStretch(1)
                cell_layout.addWidget(self._row_revert_button(index, box, part))
                grid.addWidget(cell, grid_row, 0)
            slider = RangeSlider(
                variable.lower, variable.upper, variable.box_lower, variable.box_upper, accent
            )
            slider.setToolTip(
                _tooltip(
                    description,
                    "Drag a handle, or focus it with Tab and use the arrow keys, Page Up, Page "
                    f"Down, Home, and End, to set a solution-box bound. {other}",
                )
            )
            slider.values_changed.connect(partial(self.box_interval_edited.emit, index))
            grid.addWidget(slider, row + 2, 0, 1, 3)
            slider_parts.append(slider)
            grid.setColumnStretch(1, 1)
            grid.setColumnStretch(2, 1)
            layout.addWidget(panel)
            self.space_fields.append((space_lower, space_upper))
            self.box_fields.append((box_lower, box_upper))
            self.sliders.append(slider)

        def show_parts(parts: list[QWidget], shown: bool) -> None:
            """Show or hide one kind of panel part.

            Parameters
            ----------
            parts : list of QWidget
                The descriptions, or the sliders with their note.
            shown : bool
                True shows them.

            Returns
            -------
            None
                No return value.
            """
            for item in parts:
                item.setVisible(shown)

        show_descriptions.toggled.connect(partial(show_parts, descriptions))
        show_sliders.toggled.connect(partial(show_parts, slider_parts))
        _finish_page(area, layout)
        return page

    def _parameter_page(self, domain: XRayDomain) -> QWidget:
        """Create one row per constant parameter: name, numeric value, and description.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the parameter records.

        Returns
        -------
        QWidget
            Page with a fixed header and the scrolling parameter panel.
        """
        page, _, layout, area = _split_page(
            "System parameters",
            "Constant model inputs. Every model evaluation receives these values. They are not "
            "sampled and do not appear in the projections.",
        )
        panel, grid, row, _ = _record_panel("Values", label_column=self._label_column)
        grid.setColumnStretch(2, 1)
        for index, parameter in enumerate(domain.parameters):
            grid.addWidget(
                _label(rich_label(parameter.display_name, parameter.unit), rich=True),
                row + index,
                0,
            )
            field = _number_field(
                exact_text(parameter.value),
                tooltip=_tooltip(
                    parameter.description,
                    "Set the constant value that every model call receives.",
                ),
            )
            self._report_text(field, partial(self.parameter_edited.emit, index))
            grid.addWidget(field, row + index, 1)
            grid.addWidget(
                _label(rich_text(parameter.description or ""), name="muted", rich=True, wrap=True),
                row + index,
                2,
            )
            self.parameter_fields.append(field)
        layout.addWidget(panel)
        _finish_page(area, layout)
        return page

    def _quantity_page(self, domain: XRayDomain) -> QWidget:
        """Create one panel per QoI: apply checkbox, two limits, and the violation color and shape.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the QoI records.

        Returns
        -------
        QWidget
            Page with a fixed header and the scrolling QoI panels.

        Notes
        -----
        An evaluator with an ``evaluate`` method computes its own deficits from its own limits,
        so the limit fields are then disabled, and the page explanation says so. Activation and
        color stay editable for every model. A color changes the display only, and it does not
        change which designs are good. The violation row shows the color button, which names its
        action, the marker shape of the class, and the violation text, which is the legend entry
        of the class.
        """
        owns_limits = hasattr(domain.evaluator, "evaluate")
        explanation = (
            "Model outputs with acceptance limits. A design is good when it meets the limits of "
            "every applied quantity. A sample that violates a limit is drawn in the violation "
            "color and shape of that quantity. -Inf or Inf means no limit on that side."
        )
        if owns_limits:
            explanation += (
                " This evaluator computes its own deficits, so the limit fields are read-only."
            )
        page, header, layout, area = _split_page("Quantities of interest", explanation)
        header.addWidget(_column_header(area, self._label_column, "Lower limit", "Upper limit"))
        self.limit_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.active_checkboxes: list[QCheckBox] = []
        self.color_swatches: list[ColorSwatch] = []
        self._shape_labels: list[QLabel] = []
        for index, quantity in enumerate(domain.quantities_of_interest):
            description = quantity.description
            panel, grid, row, _ = _record_panel(
                rich_label(quantity.display_name, quantity.unit),
                description,
                label_column=self._label_column,
            )
            checkbox = QCheckBox("Apply limits")
            checkbox.setChecked(quantity.active)
            checkbox.setToolTip(
                _tooltip(
                    description,
                    "Apply this declared requirement. Physical feasibility requirements and "
                    "model rejection (+Inf deficit) stay active.",
                )
            )
            checkbox.toggled.connect(partial(self.active_toggled.emit, index))
            grid.addWidget(checkbox, row, 0)
            fields = []
            for bound, (value, extreme) in enumerate(
                ((quantity.lower, "lowest"), (quantity.upper, "highest"))
            ):
                tooltip = (
                    "The configured evaluator owns deficit conversion and its limits. "
                    "These declared limits cannot redefine that evaluator."
                    if owns_limits
                    else f"Set the {extreme} accepted raw measure. "
                    "The mapping evaluator converts this limit to a signed deficit."
                )
                field = _number_field(exact_text(value), tooltip=_tooltip(description, tooltip))
                field.setEnabled(not owns_limits)
                self._report_text(field, partial(self.limit_edited.emit, index, bound))
                grid.addWidget(field, row, 1 + bound)
                fields.append(field)
            swatch = ColorSwatch(quantity.violation_color)
            swatch.setCursor(Qt.CursorShape.PointingHandCursor)
            swatch.setToolTip(
                _tooltip(
                    description,
                    "Click to choose the display color for violation of this requirement. "
                    "This color does not change which designs are good.",
                )
            )
            swatch.color_selected.connect(partial(self.color_edited.emit, index))
            shape = QLabel()
            shape.setToolTip("Marker shape of this violation class in the projections.")
            self._shape_labels.append(shape)
            # The marker and the violation text take their own line under the color button, with
            # the width of both field columns, so a typical violation text fits on one line.
            violation = QHBoxLayout()
            violation.setSpacing(8)
            violation.addWidget(shape)
            violation.addWidget(
                _label(rich_text(quantity.violation_text), name="muted", rich=True, wrap=True), 1
            )
            grid.addWidget(_label("Violation"), row + 1, 0)
            grid.addWidget(swatch, row + 1, 1, Qt.AlignmentFlag.AlignLeft)
            grid.addLayout(violation, row + 2, 1, 1, 2)
            grid.setColumnStretch(1, 1)
            grid.setColumnStretch(2, 1)
            layout.addWidget(panel)
            self.limit_fields.append((fields[0], fields[1]))
            self.active_checkboxes.append(checkbox)
            self.color_swatches.append(swatch)
        self._show_shapes(domain)
        _finish_page(area, layout)
        return page

    def _show_shapes(self, domain: XRayDomain) -> None:
        """Draw the marker shape of each violation class in its current color.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the QoI colors and the plot options.

        Returns
        -------
        None
            No return value.
        """
        for index, (label, quantity) in enumerate(
            zip(self._shape_labels, domain.quantities_of_interest, strict=False)
        ):
            code = requirement_marker(index, domain)
            path = _marker_path(code)
            if path is None:
                label.clear()
                continue
            filled = MarkerStyle(code).is_filled()
            label.setPixmap(marker_icon(path, to_hex(quantity.violation_color), filled))

    def _values_page(self, domain: XRayDomain) -> QWidget:
        """Create the read-only values of a selected sample, its class, and its QoI states.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the variable and QoI records.

        Returns
        -------
        QWidget
            Page with a fixed header and the scrolling value panels.

        Notes
        -----
        Clicking a projection selects a sample only while this page is active. The arrow buttons
        and Ctrl+arrow keys move the selection to the nearest sample in that direction, so a
        sample can also be selected without a mouse. The values are selectable labels, so the
        user can copy them, and they do not look editable. Text values read from the left;
        numbers are right-aligned in one column width, so the numbers of both panels align.
        Separate rows show model response and physical feasibility, so a model rejection is not
        read as a requirement violation, and a physically infeasible sample is not read as a bad
        one. The state column states, for each QoI, whether the sample meets its limits. With
        stored data, the page says point instead of sample.
        """
        noun = self._noun
        page, _, layout, area = _split_page(
            f"Inspect a {noun}",
            f"Click a point in any projection while this tab is open. The nearest {noun} is "
            f"circled in every projection, and its values appear below. The values come from the "
            f"shown {noun}s; nothing is evaluated again.",
        )
        response_label = "Stored response:" if domain.sample_data is not None else "Model response:"
        self.response_label = response_label

        summary, grid, row, _ = _record_panel(
            f"Selected {noun}", rich=False, label_column=self._inspect_column
        )
        self.projection_label = _text_value("none", rich=True)
        self._class_icon = QLabel()
        self.classification_label = _text_value(f"No {noun} is selected.", rich=True)
        class_row = QHBoxLayout()
        class_row.setSpacing(6)
        class_row.addWidget(self._class_icon)
        class_row.addWidget(self.classification_label, 1)
        self.response_field = _text_value("unavailable")
        self.feasibility_field = _text_value("unavailable")
        self._response_note = _label("", name="muted", wrap=True)
        self._feasibility_note = _label("", name="muted", wrap=True)
        response_row = QHBoxLayout()
        feasibility_row = QHBoxLayout()
        for state, note, state_row in (
            (self.response_field, self._response_note, response_row),
            (self.feasibility_field, self._feasibility_note, feasibility_row),
        ):
            # The state is one word or two; only the explanation beside it wraps.
            state.setWordWrap(False)
            state_row.setSpacing(8)
            state_row.addWidget(state)
            state_row.addWidget(note, 1)
        grid.addWidget(_label("Selected in:"), row, 0)
        grid.addWidget(self.projection_label, row, 1, 1, 2)
        grid.addWidget(_label("Class:"), row + 1, 0)
        grid.addLayout(class_row, row + 1, 1, 1, 2)
        grid.addWidget(_label(response_label), row + 2, 0)
        grid.addLayout(response_row, row + 2, 1, 1, 2)
        grid.addWidget(_label("Physical feasibility:"), row + 3, 0)
        grid.addLayout(feasibility_row, row + 3, 1, 1, 2)
        actions = QHBoxLayout()
        actions.setSpacing(6)
        clear = QPushButton("Clear Selection")
        clear.setMinimumHeight(30)
        clear.setToolTip("Remove the selection and its rings from the projections.")
        clear.clicked.connect(self.clear_selection_requested.emit)
        self.buttons["clear_selection"] = clear
        actions.addWidget(clear)
        actions.addStretch(1)
        actions.addWidget(_label(f"Nearest {noun}:", name="muted"))
        actions.addSpacing(4)
        for name, arrow, step, direction in (
            ("step_left", "←", (-1, 0), "left"),
            ("step_up", "↑", (0, 1), "up"),
            ("step_down", "↓", (0, -1), "down"),
            ("step_right", "→", (1, 0), "right"),
        ):
            button = QToolButton()
            button.setText(arrow)
            button.setMinimumSize(34, 30)
            button.setToolTip(
                f"Select the nearest {noun} {direction} of the selected one in its projection "
                f"(Ctrl+{direction.capitalize()} arrow)."
            )
            button.clicked.connect(partial(self.selection_step_requested.emit, *step))
            self.buttons[name] = button
            actions.addWidget(button)
        grid.addLayout(actions, row + 4, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        layout.addWidget(summary)

        self.selected_fields: list[QLabel] = []
        variables, grid, row, _ = _record_panel(
            "Design variables", rich=False, label_column=self._inspect_column
        )
        for index, variable in enumerate(domain.variables):
            grid.addWidget(
                _label(rich_label(variable.display_name, variable.unit), rich=True), row + index, 0
            )
            field = _value_label("N/A")
            grid.addWidget(field, row + index, 1)
            self.selected_fields.append(field)
        grid.setColumnStretch(2, 1)
        layout.addWidget(variables)

        self._quantity_name_labels: list[QLabel] = []
        self.quantity_state_labels: list[QLabel] = []
        quantities, grid, row, _ = _record_panel(
            "Quantities of interest", rich=False, label_column=self._inspect_column
        )
        for index, quantity in enumerate(domain.quantities_of_interest):
            name_label = _label(rich_label(quantity.display_name, quantity.unit), rich=True)
            field = _value_label("N/A")
            state = _label("", rich=True, wrap=True)
            grid.addWidget(name_label, row + index, 0)
            grid.addWidget(field, row + index, 1)
            grid.addWidget(state, row + index, 2)
            self._quantity_name_labels.append(name_label)
            self.selected_fields.append(field)
            self.quantity_state_labels.append(state)
        grid.setColumnStretch(2, 1)
        layout.addWidget(quantities)
        _finish_page(area, layout)
        return page

    def _build_export_page(self, save_path: str) -> QWidget:
        """Create the save-folder field, the browse button, and the optimization-result controls.

        Parameters
        ----------
        save_path : str
            Initial text of the save-folder field.

        Returns
        -------
        QWidget
            Page with a fixed header and the scrolling export panels.

        Notes
        -----
        The field tooltip holds the complete folder, because a field can show only part of a long
        path. A label under the field states what a save creates there. Discard Optimization
        Result removes the optimization result and its input record, so a later save holds no
        optimization result. It keeps the box, the
        samples, and their evaluation. Use it after "optimize, then refine", when the edited box
        is no longer the optimized box. The button is available only while a result is stored.
        """
        page, _, layout, area = _split_page(
            "Save and export",
            "Save (S) writes a new timestamped folder with the combined figure, one image per "
            "projection, a results table (CSV), and a numeric archive (NPZ). Saving requires a "
            "plot that shows the current inputs.",
        )
        folder, grid, row, _ = _record_panel("Save folder", rich=False)
        self.save_path_field = _ShortenedField(QDir.toNativeSeparators(save_path), keep_end=True)
        self.save_path_field.setFixedHeight(_FIELD_HEIGHT)
        self.save_path_field.setToolTip("Set the parent folder of saved results.")
        self._report_text(self.save_path_field, self.save_path_edited.emit)
        self._report_text(self.save_path_field, self.show_save_folder)
        browse = QPushButton("Browse…")
        browse.setFixedHeight(30)
        browse.setToolTip("Choose the parent folder of saved results.")
        browse.clicked.connect(self._choose_save_folder)
        self.buttons["browse"] = browse
        self._save_folder_label = _label("", name="muted", wrap=True)
        self._save_folder_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        # The path takes the full panel width, so most paths show completely; Browse… follows
        # on the next row.
        grid.addWidget(self.save_path_field, row, 0, 1, 3)
        grid.addWidget(browse, row + 1, 2, Qt.AlignmentFlag.AlignRight)
        grid.addWidget(self._save_folder_label, row + 1, 0, 1, 2)
        grid.setColumnStretch(1, 1)
        layout.addWidget(folder)
        self.show_save_folder(save_path)

        optimization, grid, row, _ = _record_panel("Optimization result", rich=False)
        self.optimization_state_label = _label(
            "No optimization result is stored.", name="muted", wrap=True
        )
        discard = QPushButton("Discard Optimization Result")
        discard.setFixedHeight(30)
        discard.setToolTip(
            "Remove the optimization result and its input record. A later save then holds no "
            "optimization result. The box, the samples, and their evaluation stay."
        )
        discard.setEnabled(False)
        self.buttons["discard_optimization"] = discard
        grid.addWidget(self.optimization_state_label, row, 0, 1, 3)
        grid.addWidget(discard, row + 1, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(optimization)
        _finish_page(area, layout)
        return page

    def _build_plot_panel(
        self,
        domain: XRayDomain,
        canvas: FigureCanvasQTAgg,
        tiles: int,
    ) -> QFrame:
        """Create the projection panel: title, view choices, hint, notice, legend, and the canvas.

        Parameters
        ----------
        domain : XRayDomain
            Domain that sets the largest number of plot columns and the projection pairs.
        canvas : FigureCanvasQTAgg
            Canvas of the projection figure.
        tiles : int
            Positive number of grid tiles, one per projection.

        Returns
        -------
        QFrame
            Panel content.

        Notes
        -----
        The header holds the view choices, which change no model input: the layout, the marker
        size, and Go To. Go To shows one projection large; the arrow buttons beside it step to
        the previous or next projection, and Show All Projections returns to the grid. The layout
        choice enlarges the plots without dropping a sample, and the marker size choice makes
        dense or sparse plots easier to read. The hint has a fixed height of two lines, so a tab
        change does not move the plots. The notice stands directly above the plots, because it
        states whether these plots show the current inputs. Revert Box beside it returns the
        bounds to those of the shown samples. The legend strip stays above the scrolling grid, so
        every mark stays explained while the grid scrolls.
        """
        panel = QFrame()
        panel.setObjectName("plotPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        # The header holds two groups. On a narrow panel, the controls move to a second line;
        # see WrappingRow.
        leading = QWidget()
        header = QHBoxLayout(leading)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        show_tabs = QToolButton()
        show_tabs.setText("» Show Tabs (T)")
        show_tabs.setFixedHeight(_FIELD_HEIGHT)
        show_tabs.setToolTip("Show the tabs again. The T key shows or hides the tabs.")
        show_tabs.clicked.connect(partial(self.set_tabs_visible, True))
        show_tabs.hide()
        self.buttons["show_tabs"] = show_tabs
        header.addWidget(show_tabs)
        header.addWidget(_label("Projections", name="pageTitle"))
        header.addSpacing(8)
        # The label names what the box shows; its tooltip names the scope, because the box also
        # hides the explanations at the top of every tab.
        self.hints_box = QCheckBox("Show explanations")
        self.hints_box.setChecked(True)
        self.hints_box.setToolTip(
            "Show or hide the explanations in the whole window: above the projections and at the "
            "top of every tab. Without explanations, one short line above the projections names "
            "the main actions. A short window starts without explanations."
        )
        self.hints_box.toggled.connect(self._on_hints_toggled)
        header.addWidget(self.hints_box)
        header.addStretch(1)
        trailing = QWidget()
        header = QHBoxLayout(trailing)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        header.addWidget(_label("Layout:"))
        self.plot_size_box = QComboBox()
        maximum = min(domain.maximum_number_of_plots_per_row, tiles)
        variables = len(domain.variables)
        matrix_columns = variables - 1 if variables >= 2 else None
        for index, (text, rule, tooltip) in enumerate(
            layout_choices(tiles, maximum, matrix_columns)
        ):
            self.plot_size_box.addItem(text, rule)
            self.plot_size_box.setItemData(index, tooltip, Qt.ItemDataRole.ToolTipRole)
        self._layout_tooltip = (
            "Auto: the largest readable projections; the grid scrolls when needed. All at once: "
            f"every projection without scrolling. 1 per row to {maximum} per row: exactly that "
            f"many projections per row. All use at most {maximum} per row, the configured "
            "maximum."
        )
        if matrix_columns is not None:
            self._layout_tooltip += (
                f" Matrix view: every ordered pair, {matrix_columns} per row; row i holds "
                "variable i on the vertical axis, column j variable j on the horizontal axis."
            )
        self.plot_size_box.setToolTip(self._layout_tooltip)
        header.addWidget(self.plot_size_box)
        header.addSpacing(6)
        header.addWidget(_label("Marker size:"))
        self.marker_size_box = QComboBox()
        for text, _ in MARKER_SCALES:
            self.marker_size_box.addItem(text)
        self.marker_size_box.setCurrentIndex(0)
        self.marker_size_box.setToolTip(
            "Draw the sample markers smaller or larger. Auto keeps the markers of the densest "
            "projection from covering more than 35 % of its plot area (tiny only for very "
            "dense data), "
            "uses large markers when they would cover less than 8 % of it, and normal markers "
            "otherwise; one size applies to every projection."
        )
        self.marker_size_box.currentIndexChanged.connect(
            lambda index: self.marker_scale_changed.emit(MARKER_SCALES[index][1])
        )
        header.addWidget(self.marker_size_box)
        header.addSpacing(6)
        header.addWidget(_label("Show:"))
        self.show_box = QComboBox()
        self.show_box.addItem("Samples")
        self.show_box.addItem("Class shares")
        self.show_box.setToolTip(
            "Samples: one marker per sample. Class shares: each projection divides its design "
            "space into cells, shades each cell by its share of good samples, and hatches the "
            "most frequent failure where not all are good. Shares stay readable where "
            "markers cover one another."
        )
        self.show_box.currentIndexChanged.connect(
            lambda index: self.share_view_changed.emit(index == 1)
        )
        # The explanation above the plots says how to read the shown display.
        self.show_box.currentIndexChanged.connect(lambda _: self._show_hint())
        header.addWidget(self.show_box)
        self.go_to_box = QComboBox()
        self.go_to_box.addItem("All projections")
        names = [unicode_text(variable.display_name or "") for variable in domain.variables]
        for first, second in domain.desired_pairs:
            self.go_to_box.addItem(f"{names[first]} vs. {names[second]}")
        self.go_to_box.setToolTip("Show one projection large, or all projections.")
        for box in (self.plot_size_box, self.marker_size_box, self.show_box, self.go_to_box):
            box.setFixedHeight(_FIELD_HEIGHT)
        # A thin divider separates the display settings from the projection navigation.
        header.addSpacing(4)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.VLine)
        divider.setStyleSheet("QFrame { color: #c9cdd2; }")
        divider.setFixedHeight(_FIELD_HEIGHT - 6)
        header.addWidget(divider)
        header.addSpacing(4)
        header.addWidget(_label("View:"))
        header.addWidget(self.go_to_box)
        for name, arrow, step, text in (
            ("previous_projection", "◀", -1, "previous"),
            ("next_projection", "▶", 1, "next"),
        ):
            button = QToolButton()
            button.setText(arrow)
            button.setFixedSize(_FIELD_HEIGHT, _FIELD_HEIGHT)
            button.setToolTip(f"Show the {text} projection large.")
            button.clicked.connect(partial(self._step_projection, step))
            self.buttons[name] = button
            header.addWidget(button)
        layout.addWidget(WrappingRow(leading, trailing))
        self.hint_label = _label("", name="muted", wrap=True)
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self.hint_label)
        # The colored notice spans the panel width in every state. Its buttons sit inside it at
        # the right end, so the notice edge does not move when a button shows or hides.
        self.notice_frame = QFrame()
        self.notice_frame.setObjectName("notice")
        notice = QHBoxLayout(self.notice_frame)
        notice.setContentsMargins(10, 5, 6, 5)
        notice.setSpacing(8)
        self.freshness_label = _label("No samples are shown.", wrap=True)
        notice.addWidget(self.freshness_label, 1)
        # The buttons sit at the right end of a slot of fixed width; see _fit_notice_buttons.
        self._notice_buttons = QWidget()
        buttons = QHBoxLayout(self._notice_buttons)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(6)
        buttons.addStretch(1)
        show_all = QPushButton("Show All Projections")
        show_all.setFixedHeight(_FIELD_HEIGHT - 4)
        show_all.setToolTip("Leave the single-projection view and show the grid again.")
        show_all.clicked.connect(partial(self._go_to_projection, 0))
        show_all.hide()
        self.buttons["show_all"] = show_all
        buttons.addWidget(show_all)
        revert = QPushButton("Revert Box")
        revert.setFixedHeight(_FIELD_HEIGHT - 4)
        revert.setToolTip(
            "Return the design space and the solution box to those of the shown samples."
        )
        revert.clicked.connect(self.revert_requested.emit)
        revert.hide()
        self.buttons["revert"] = revert
        buttons.addWidget(revert)
        notice.addWidget(self._notice_buttons)
        self._fit_notice_buttons()
        layout.addWidget(self.notice_frame)
        # Qt parses a style sheet and polishes the widgets again at each assignment, so the
        # notice assigns its color sheets only when its state changes.
        self._notice_state: str | None = None
        self.show_freshness("No samples are shown.", "neutral")
        self.legend_strip = LegendStrip()
        layout.addWidget(self.legend_strip)
        area = _ProjectionArea(
            canvas,
            tiles,
            min(domain.maximum_number_of_plots_per_row, tiles),
            self.grid_changed.emit,
        )
        self._projection_area = area
        self.plot_size_box.currentIndexChanged.connect(self._on_layout_chosen)
        self.go_to_box.activated.connect(self._go_to_projection)
        area.focus_step.connect(self._step_projection)
        layout.addWidget(area, 1)
        self._show_projection_controls()
        return panel

    def _on_layout_chosen(self, index: int) -> None:
        """Apply a layout of the current view, or request the change to the other view.

        Parameters
        ----------
        index : int
            Item index of the Layout box.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A grid layout of the normal view applies at once. A change between the matrix view and
        the normal view can need an evaluation, so the window only emits
        ``matrix_view_requested``. The controller answers with :meth:`show_view`, also when it
        refuses the change; :meth:`show_view` then selects the layout of the shown view again.
        """
        rule = self.plot_size_box.itemData(index)
        if (rule == "matrix") != self._matrix_view:
            if rule != "matrix":
                self._grid_rule = rule
            self.matrix_view_requested.emit(rule == "matrix")
            return
        if rule != "matrix":
            self._grid_rule = rule
            self._projection_area.set_rule(rule)

    def show_view(self, matrix: bool, pairs: Sequence[tuple[int, int]]) -> None:
        """Show the grid of the normal or the matrix view, and list its projections.

        Parameters
        ----------
        matrix : bool
            True for the matrix view, False for the normal view.
        pairs : Sequence[tuple[int, int]]
            Zero-based pairs that the plots show, in grid order.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The Layout box selects Matrix view, or the last layout of the normal view, without
        emitting a new request. The View box lists the shown pairs, and the grid returns from a
        single-projection view to all projections. The matrix grid is a scatterplot matrix with
        one row and one column per variable, so it has the square of the variable count as its
        tiles, the diagonal tiles included, and the variable count as its fixed column count.
        """
        self._matrix_view = matrix
        target = "matrix" if matrix else self._grid_rule
        index = max(self.plot_size_box.findData(target), 0)
        blocked = self.plot_size_box.blockSignals(True)
        try:
            self.plot_size_box.setCurrentIndex(index)
        finally:
            self.plot_size_box.blockSignals(blocked)
        names = [unicode_text(variable.display_name or "") for variable in self._domain.variables]
        self.go_to_box.clear()
        self.go_to_box.addItem("All projections")
        for first, second in pairs:
            self.go_to_box.addItem(f"{names[first]} vs. {names[second]}")
        columns = max(len(self._domain.variables), 1)
        self._projection_area.set_view(
            columns * columns if matrix else max(len(pairs), 1),
            columns if matrix else self._grid_rule,
        )
        self._show_projection_controls()
        self._show_hint()

    def set_tabs_visible(self, visible: bool, *, chosen: bool = True) -> None:
        """Show or hide the tabs, so the projections can use the full window width.

        Parameters
        ----------
        visible : bool
            True shows the tabs.
        chosen : bool, default=True
            True records a choice of the user, which the automatic rule then keeps; see
            :meth:`_choose_tabs_for_width`. False marks an automatic change.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A small window needs most of its width for the projections. The tabs keep their state
        while hidden, and the » Show Tabs button in the projection header shows them again. The T
        key toggles the tabs; a text field with the focus receives the letter first.
        """
        if chosen:
            self._tabs_chosen = True
        focus = QApplication.focusWidget()
        moves_focus = focus is not None and (
            self.tabs.isAncestorOf(focus) or focus is self.buttons["show_tabs"]
        )
        self.tabs.setVisible(visible)
        self.buttons["show_tabs"].setVisible(not visible)
        # The focus moves to the button that undoes the change, so a keyboard user never lands
        # on an unrelated control.
        if moves_focus:
            self.buttons["hide_tabs" if visible else "show_tabs"].setFocus(
                Qt.FocusReason.OtherFocusReason
            )

    def _follow_focus(self, _old: QWidget | None, new: QWidget | None) -> None:
        """Draw the focus ring around a newly focused control of this window.

        Parameters
        ----------
        _old : QWidget or None
            Unused control that lost the focus. Qt passes it with the focus change.
        new : QWidget or None
            Control that received the focus, possibly in another window.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The ring shows only after the focus moved by the keyboard, because a mouse user does
        not need it. The rule is the same for every control. A slider draws its own ring around
        the focused handle, and the tab bar gets a mark around its current tab; see
        :class:`TabFocusMark`. A control of another window hides the ring.
        """
        # Qt marks a window after a focus change by the keyboard. A mouse user then sees no ring.
        keyboard = self.testAttribute(Qt.WidgetAttribute.WA_KeyboardFocusChange)
        bar = self.tabs.tabBar()
        self._tab_focus.show_on(keyboard and new is bar)
        shown = (
            keyboard
            and new is not None
            and self.isAncestorOf(new)
            and not isinstance(new, (RangeSlider, QTabBar))
        )
        self._focus_ring.follow(new if shown else None)

    def _open_inspect(self) -> None:
        """Show the Inspect tab, and the tab panel when it is hidden.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The I key opens Inspect, where a click on a projection selects a sample. A text field
        with the focus receives the letter instead, and a running job, which locks the tabs,
        ignores the key.
        """
        if not self.tabs.tabBar().isEnabled():
            return
        if self.tabs.isHidden():
            self.set_tabs_visible(True)
        self.tabs.setCurrentWidget(self.values_page)

    def _toggle_tabs(self) -> None:
        """Show the tabs when they are hidden, and hide them when they are shown.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self.set_tabs_visible(self.tabs.isHidden())

    def _on_hints_toggled(self, shown: bool) -> None:
        """Show or hide the explanations, and record a choice of the user.

        Parameters
        ----------
        shown : bool
            True shows the explanations.

        Returns
        -------
        None
            No return value.
        """
        if not self._automatic_hints:
            self._hints_chosen = True
        self._apply_hints()

    def _apply_hints(self) -> None:
        """Show or hide the projection hint and every page explanation.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The explanations teach what the window shows, so they are visible by default. Hiding them
        gives the projections and the panels more height, which a small window needs. The line
        above the projections then keeps a one-line summary of the main actions.
        """
        shown = self.hints_box.isChecked()
        self._show_hint()
        for label in self.findChildren(QLabel):
            if label.property("explanation"):
                label.setVisible(shown)

    def _choose_hints_for_height(self) -> None:
        """Hide the explanations in a short window, until the user chooses otherwise.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Below ``_HINTS_MINIMUM_HEIGHT`` pixels, the explanations would take height from the
        projections. Show Hints then shows them on request, and the choice of the user stays for
        the life of the window.
        """
        if self._hints_chosen:
            return
        wanted = self.height() >= _HINTS_MINIMUM_HEIGHT
        if self.hints_box.isChecked() != wanted:
            self._automatic_hints = True
            try:
                self.hints_box.setChecked(wanted)
            finally:
                self._automatic_hints = False

    def _choose_tabs_for_width(self) -> None:
        """Hide the tabs in a narrow window, until the user chooses otherwise.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The tabs keep the width that shows full-precision values. In a window whose projection
        panel would then be narrower than ``_TABS_MINIMUM_PLOT_WIDTH`` pixels, the projections get
        the full width, and » Show Tabs (T) shows the tabs on request. A wider window shows them
        again. After the user shows or hides the tabs, the choice stays for the life of the
        window, as for the explanations.
        """
        if self._tabs_chosen:
            return
        # The window margins and the splitter handle take about 28 pixels.
        panel = self.width() - 28 - self.tabs.minimumSizeHint().width()
        wanted = panel >= _TABS_MINIMUM_PLOT_WIDTH
        if self.tabs.isHidden() == wanted:
            self.set_tabs_visible(wanted, chosen=False)

    def _go_to_projection(self, index: int) -> None:
        """Show one projection large, or return to the grid of all projections.

        Parameters
        ----------
        index : int
            Item index of Go To: 0 for all projections, ``k`` for projection ``k - 1``.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The single-projection view is a separate state: it leaves the Layout choice unchanged,
        disables it, and shows Show All Projections. Each tile is never taller than the panel,
        so the chosen projection shows completely.
        """
        self.go_to_box.setCurrentIndex(index)
        self._projection_area.set_focus(None if index == 0 else index - 1)
        self._show_projection_controls()
        self._show_hint()

    def _step_projection(self, step: int) -> None:
        """Show the previous or the next projection large.

        Parameters
        ----------
        step : int
            -1 for the previous projection, 1 for the next one. From the grid, the step starts
            at the first or the last projection.

        Returns
        -------
        None
            No return value.
        """
        count = self.go_to_box.count() - 1
        if count < 1:
            return
        current = self.go_to_box.currentIndex()
        if current == 0:
            self._go_to_projection(1 if step > 0 else count)
            return
        self._go_to_projection(min(max(current + step, 1), count))

    def _show_projection_controls(self) -> None:
        """Enable the view controls that fit the current view.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        focused = self.go_to_box.currentIndex() > 0
        count = self.go_to_box.count() - 1
        # The Layout box names the requested view while a job evaluates its projections; the box
        # then waits, so no other layout can contradict the request.
        pending = (self.plot_size_box.currentData() == "matrix") != self._matrix_view
        self.plot_size_box.setEnabled(not focused and not pending)
        if focused:
            tooltip = (
                "The single-projection view sets its own size. Show all projections to choose a "
                "layout."
            )
        elif pending:
            tooltip = "The view changes when the running job has evaluated its projections."
        else:
            tooltip = self._layout_tooltip
        self.plot_size_box.setToolTip(tooltip)
        # A change between the normal and the matrix view can start an evaluation, so it waits
        # until a running job ends. Layouts of the shown view stay available.
        model = cast(QStandardItemModel, self.plot_size_box.model())
        for row in range(self.plot_size_box.count()):
            switches = (self.plot_size_box.itemData(row) == "matrix") != self._matrix_view
            model.item(row).setEnabled(self._controls_enabled or not switches)
        self.buttons["show_all"].setVisible(focused)
        self._fit_notice_buttons()
        if hasattr(self, "hint_label"):
            self._reserve_text_heights()
        self.buttons["previous_projection"].setEnabled(
            count > 0 and self.go_to_box.currentIndex() != 1
        )
        self.buttons["next_projection"].setEnabled(
            count > 0 and self.go_to_box.currentIndex() != count
        )

    def _fit_notice_buttons(self) -> None:
        """Give the button slot of the notice the width of every button that the view can show.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Revert Box can appear in every view, and Show All Projections only in the
        single-projection view. The slot keeps the width of the buttons that can appear, so the
        notice text keeps its width and its line count when a button shows or hides. The visible
        buttons sit at the right end of the slot, so they align with the notice edge.
        """
        revert = self.buttons["revert"]
        width = revert.sizeHint().width()
        if self.go_to_box.currentIndex() > 0:
            width += 6 + self.buttons["show_all"].sizeHint().width()
        self._notice_buttons.setFixedWidth(width)

    def _build_command_row(self, domain: XRayDomain) -> QWidget:
        """Create the status field with its progress bar, the sample count, and the commands.

        Parameters
        ----------
        domain : XRayDomain
            Domain that selects a sample-count field or a stored row count.

        Returns
        -------
        QWidget
            Row content.

        Notes
        -----
        The status field is the only outcome signal, so the window opens no outcome dialog that
        waits for a click. It holds two lines. Its left border and its icon show the severity: a
        red border and an error icon for an error, an orange border and a warning icon for a
        warning, and a gray border otherwise. The progress bar of a running job sits inside the
        status frame, at its right end, so the text uses the full width while no job runs. The
        sample count stands next to Update Plot, because the next plot update uses it. With
        stored data, a read-only label states the number of stored points instead. Update Plot
        is the primary command, so it has the accent color. Each button names its keyboard
        shortcut. Buttons use title case and labels use sentence case.
        """
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self._status_frame = QFrame()
        self._status_frame.setObjectName("statusFrame")
        frame_layout = QHBoxLayout(self._status_frame)
        frame_layout.setContentsMargins(6, 2, 6, 2)
        frame_layout.setSpacing(6)
        self._status_icon = QLabel()
        self._status_icon.setFixedWidth(18)
        frame_layout.addWidget(self._status_icon)
        self.status_field = _label("Ready.", rich=True, wrap=True)
        self.status_field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status_field.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        status_font = QFont(self.font())
        if status_font.pointSizeF() > 0:
            status_font.setPointSizeF(status_font.pointSizeF() + 0.5)
        self.status_field.setFont(status_font)
        self._status_line = QFontMetrics(status_font).lineSpacing()
        self._status_frame.setFixedHeight(3 * self._status_line + 14)
        frame_layout.addWidget(self.status_field, 1)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(170)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.hide()
        frame_layout.addWidget(self.progress_bar)
        layout.addWidget(self._status_frame, 1)
        self.status_field.setStyleSheet(
            "QLabel { background: transparent; border: none; padding: 0 2px; }"
        )
        # The last shown status and border, so a repeated status changes no widget.
        self._shown_status: tuple[str, str, int] | None = None
        self._status_border: str | None = None
        self.show_status("Ready.", None)
        if domain.sample_data is not None:
            self.data_points_label = _label(f"Data points: {domain.sample_data.number_rows:,}")
            self.data_points_label.setToolTip(
                "Stored data points. Each plot shows the points whose other coordinates lie "
                "inside the solution box."
            )
            layout.addWidget(self.data_points_label)
        else:
            layout.addWidget(_label("Samples per projection:"))
            count = domain.number_samples_per_plot
            self.samples_field = QLineEdit("" if count is None else str(count))
            self.samples_field.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self.samples_field.setPlaceholderText("auto")
            self.samples_field.setFixedSize(76, _FIELD_HEIGHT)
            self.samples_field.setToolTip(
                "Set the samples of each projection. An empty field keeps the automatic count. "
                "The next plot update uses the new count."
            )
            self._report_text(self.samples_field, self.samples_edited.emit)
            layout.addWidget(self.samples_field)
            options = QToolButton()
            options.setText("Update Options")
            options.setFixedHeight(_FIELD_HEIGHT)
            options.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            options.setToolTip("Choose how Update Plot computes the projections.")
            menu = QMenu(options)
            menu.setToolTipsVisible(True)
            for name, text, tooltip in _UPDATE_OPTIONS:
                action = menu.addAction(text)
                action.setCheckable(True)
                action.setChecked(bool(getattr(domain, name)))
                action.setToolTip(tooltip)
                action.toggled.connect(partial(self.update_option_toggled.emit, name))
                self.update_options[name] = action
            options.setMenu(menu)
            layout.addWidget(options)
            self.buttons["update_options"] = options
        relabel = (
            ()
            if domain.sample_data is not None
            else (
                (
                    "relabel",
                    "Relabel",
                    "Label the shown samples again for the current limits and Apply limits "
                    "boxes, without a model run. The samples stay those of the last update. "
                    "A limit edit needs a model that returns raw measures. Any other edit needs "
                    "Update Plot.",
                ),
            )
        )
        for name, text, tooltip in (
            (
                "update",
                "Update Plot (U)",
                "Evaluate the current inputs and redraw the projections.",
            ),
            *relabel,
            ("optimize", "Optimize (O)", "Optimize the solution box, then update the plot."),
            ("cancel", "Cancel (Esc)", "Request that the running background job stops."),
            (
                "save",
                "Save (S)",
                "Write the figures, the results table, and the numeric archive to a new folder "
                "in the save folder of the Export tab.",
            ),
        ):
            button = QPushButton(text)
            button.setFixedHeight(_BUTTON_HEIGHT)
            button.setToolTip(tooltip)
            layout.addWidget(button)
            self.buttons[name] = button
        update = cast(QPushButton, self.buttons["update"])
        update.setObjectName("primary")
        update.setDefault(True)
        self.buttons["cancel"].setEnabled(False)
        return row

    def _offer_revert(self, field: QLineEdit, variable: int, box: bool, bound: int) -> None:
        """Add Revert to Plotted Value to the context menu of one bound field.

        Parameters
        ----------
        field : QLineEdit
            Bound field.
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
        The action is available only while the field differs from the value of the shown
        samples, which the amber mark of the field shows. The ↶ button beside a changed row
        reverts both bounds of the row. Revert Box reverts every bound at once.
        """
        field.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

        def show_menu(position: QPoint) -> None:
            """Show the standard edit menu with the revert action at its end.

            Parameters
            ----------
            position : QPoint
                Pointer position in field coordinates.

            Returns
            -------
            None
                No return value.
            """
            menu = field.createStandardContextMenu()
            menu.addSeparator()
            action = menu.addAction("Revert to Value at Last Plot Update")
            action.setEnabled(field in self._changed_fields and field.isEnabled())
            action.triggered.connect(
                partial(self.bound_revert_requested.emit, variable, box, bound)
            )
            menu.exec(field.mapToGlobal(position))
            menu.deleteLater()

        field.customContextMenuRequested.connect(show_menu)

    def _row_revert_button(self, variable: int, box: bool, part: str) -> QToolButton:
        """Create the hidden ↶ button that reverts one row of bounds.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        box : bool
            True for the solution-box row, False for the design-space row.
        part : str
            Plain name of the row, such as ``solution-box``, for the tooltip.

        Returns
        -------
        QToolButton
            Button that keeps its space at the end of the row label while it is hidden, so the
            label does not move when the button shows.

        Notes
        -----
        The button reverts both bounds of the row in one edit. Two separate edits could clip
        the first bound at the other bound, which has not been reverted yet.
        """
        button = QToolButton()
        button.setText("↶")
        button.setFixedSize(_REVERT_SIZE, _REVERT_SIZE)
        button.setStyleSheet("QToolButton { font-size: 13pt; font-weight: 700; }")
        button.setToolTip(
            f"Revert both {part} bounds of this row to their values at the last plot update. "
            "Right-click a changed field to revert only that bound."
        )
        policy = button.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        button.setSizePolicy(policy)
        button.hide()
        button.clicked.connect(partial(self.row_revert_requested.emit, variable, box))
        self._row_reverts[(variable, box)] = button
        return button

    @staticmethod
    def _report_text(field: QLineEdit, report: Callable[[str], None]) -> None:
        """Report the text of a field when the user finishes an edit.

        Parameters
        ----------
        field : QLineEdit
            Field to observe.
        report : callable
            Function that receives the finished text.

        Returns
        -------
        None
            No return value.
        """

        def finished() -> None:
            """Pass the finished field text to the observer.

            No explicit inputs. The function returns None.
            """
            report(field.text())

        field.editingFinished.connect(finished)

    def _choose_save_folder(self) -> None:
        """Let the user choose the save folder in the folder dialog of the operating system.

        No explicit inputs.

        Returns
        -------
        None
            No return value. A canceled dialog changes nothing.
        """
        folder = QFileDialog.getExistingDirectory(
            self, "Choose the save folder", self.save_path_field.text()
        )
        if folder:
            self.save_path_field.setText(folder)
            self.save_path_edited.emit(folder)
            self.show_save_folder(folder)

    def show_save_folder(self, path: str) -> None:
        """Show the save folder in the field tooltip, and what a save creates under the field.

        Parameters
        ----------
        path : str
            Parent folder of saved results.

        Returns
        -------
        None
            No return value.
        """
        self._save_folder_label.setText(
            "Each save creates a new folder named XRay-<date>-<time> in this folder."
        )
        # The field shows Windows separators on Windows, also for a path from the folder dialog.
        native = QDir.toNativeSeparators(path)
        if not self.save_path_field.hasFocus() and self.save_path_field.text() != native:
            self.save_path_field.setText(native)
        self.save_path_field.setToolTip(f"Set the parent folder of saved results.\n{path}")

    def set_class_word(self, word: str) -> None:
        """Set the word for an accepted design in the explanation, and show it again.

        Parameters
        ----------
        word : str
            ``"valid"`` when the problem has physical feasibility requirements, else
            ``"good"``, as the legend uses.

        Returns
        -------
        None
            No return value.
        """
        if word != self._class_word:
            self._class_word = word
            self._show_hint()

    def _show_hint(self) -> None:
        """Explain the projections and what a click on them does on the current tab.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Every tab states that samples are evidence and not proof, because a finite set of
        samples cannot show that every design inside the box is good. The other tabs also point
        to Inspect, where a click selects a sample. The hint keeps the height of its longest tab
        text, so a tab change does not move the projections.
        """
        self.hint_label.setText(self._hint_text(self.values_tab_active()))
        self._reserve_text_heights()

    def _violation_rule(self) -> str:
        """Return the sentence that names which violated requirement a bad mark shows.

        No explicit inputs.

        Returns
        -------
        str
            A sentence with a leading space, or an empty string with at most one quantity of
            interest or with one common bad class.

        Notes
        -----
        A sample can violate several requirements, but its mark shows one of them. The
        ``marker_colors_criterion`` of the domain chooses it: the worst violation, or one
        violation at random.
        """
        noun = self._noun
        criterion = self._domain.marker_colors_criterion
        if len(self._domain.quantities_of_interest) <= 1 or criterion is None:
            return ""
        if criterion == "random":
            return f" A bad {noun} shows one violated requirement, chosen at random."
        return f" A bad {noun} shows its worst violated requirement."

    def _hint_text(self, inspect: bool) -> str:
        """Return the hint above the projections for one kind of tab in the current view.

        Parameters
        ----------
        inspect : bool
            True for the Inspect tab, False for the other tabs.

        Returns
        -------
        str
            Hint text: the full guidance, or one short line while guidance is off.

        Notes
        -----
        The Variables tab explains how a projection samples the variables. The hint therefore
        explains how to read and use the plots.
        """
        noun = self._noun
        guidance = not hasattr(self, "hints_box") or self.hints_box.isChecked()
        evidence = (
            f"{noun.capitalize()}s are evidence, not proof that every design in the box is "
            f"{self._class_word}."
        )
        if not guidance and inspect:
            text = f"Click a point to select the nearest {noun}; Ctrl+arrow keys step."
        elif not guidance:
            text = (
                "Drag a dashed box edge to move a bound · Inspect (I): click a point · ◀ ▶: one "
                "projection at a time"
            )
        elif inspect:
            text = (
                f"Click a point to select the nearest {noun}; Ctrl+arrow keys move to a neighbor. "
                "The ring marks the same design in every projection. Box edges cannot be dragged "
                f"while Inspect is open. {evidence}"
            )
        else:
            shares = hasattr(self, "show_box") and self.show_box.currentIndex() == 1
            cells = (
                f"is shaded by the share of its {noun}s that are {self._class_word}; where not "
                "all are, the hatch shows the most frequent failure. A cell with fewer than five "
                f"{noun}s is gray."
            )
            marks = (
                f"one {noun} per mark; its color and shape give its class, as the legend explains."
            )
            if self._matrix_view and not shares:
                # The three regions of the matrix show different things.
                reading = (
                    f"Below the diagonal, each projection shows {marks} Above the diagonal, each "
                    f"projection shows cells: each cell {cells} On the diagonal, each tile shows "
                    f"the share of each class along its variable, from the {noun}s of its column "
                    "whose other plotted variable lies inside the box; an interval with fewer "
                    f"than five {noun}s stays empty."
                )
            elif shares:
                reading = f"Each cell of a projection {cells}"
            else:
                reading = f"Each projection shows {marks}"
            text = (
                f"{reading}{self._violation_rule()} {evidence} Drag a dashed box "
                f"edge to move a bound; open Inspect (I) to select a {noun}; ◀ ▶ show one "
                "projection at a time."
            )
        index = self.go_to_box.currentIndex() if hasattr(self, "go_to_box") else 0
        if index > 0:
            text = (
                text.replace("Each projection", "This projection")
                .replace("; ◀ ▶ show one projection at a time", "")
                .replace(" · ◀ ▶: one projection at a time", "")
            )
            view = f"{self.go_to_box.currentText()} ({index} of {self.go_to_box.count() - 1})"
            if guidance:
                text = (
                    f"Single-projection view: {view}; ◀, ▶, or the mouse wheel show the "
                    f"neighbors. {text}"
                )
            else:
                text = f"{view} · ◀ ▶ or the mouse wheel: neighbors · {text}"
        return text

    def connect_shortcuts(self, shortcuts: dict[str, Callable[[], object]]) -> None:
        """Connect keyboard shortcuts of the window to commands.

        Parameters
        ----------
        shortcuts : dict of str to callable
            Key text, such as ``"U"``, and the function that the key calls.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A text field that has the focus receives a letter key first. Typing a number or a path
        therefore never starts a command.
        """
        for key, command in shortcuts.items():
            QShortcut(key, self).activated.connect(command)

    def focused_projection(self) -> int | None:
        """Return the projection that the single-projection view shows, or None for the grid.

        No explicit inputs.

        Returns
        -------
        int or None
            Zero-based projection index in grid order in the single-projection view, or None
            while the window shows the grid of all projections.
        """
        index = self.go_to_box.currentIndex()
        return index - 1 if index > 0 else None

    def values_tab_active(self) -> bool:
        """Return whether the Inspect tab is the current tab.

        No explicit inputs.

        Returns
        -------
        bool
            True when a click on a projection selects a sample.
        """
        return self.tabs.currentWidget() is self.values_page

    def set_controls_enabled(self, enabled: bool) -> None:
        """Enable or disable every control that edits inputs or starts work.

        Parameters
        ----------
        enabled : bool
            True enables the tabs, the sample count, and the commands, and it disables Cancel.
            False applies the opposite state. Save stays disabled while it is not available, and
            Discard stays disabled without an optimization result.

        Returns
        -------
        None
            No return value.
        """
        focus = QApplication.focusWidget()
        if not enabled and self._controls_enabled:
            self._focus_before_job = (
                focus if focus is not None and self.isAncestorOf(focus) else None
            )
        self._controls_enabled = enabled
        # The pages and the tab bar lock, but « Hide Tabs in the tab-bar corner stays available,
        # because it changes only the view.
        self.tabs.tabBar().setEnabled(enabled)
        for index in range(self.tabs.count()):
            cast(QWidget, self.tabs.widget(index)).setEnabled(enabled)
        if self.samples_field is not None:
            self.samples_field.setEnabled(enabled)
        for name, button in self.buttons.items():
            if name == "cancel":
                button.setEnabled(not enabled)
            elif name == "discard_optimization":
                button.setEnabled(enabled and self._discard_available)
            elif name == "save":
                button.setEnabled(enabled and self._save_available)
            elif name in ("hide_tabs", "show_tabs"):
                button.setEnabled(True)
            else:
                button.setEnabled(enabled)
        self._show_projection_controls()
        # During a job the focus waits on Cancel, the one command that the job leaves available.
        # After the job it returns to the control that had it, such as Update Plot, so a key
        # press never reaches an unrelated control.
        if not enabled:
            self.buttons["cancel"].setFocus(Qt.FocusReason.OtherFocusReason)
        elif self._focus_before_job is not None:
            previous, self._focus_before_job = self._focus_before_job, None
            try:
                if previous.isEnabled() and previous.isVisible():
                    previous.setFocus(Qt.FocusReason.OtherFocusReason)
            except RuntimeError:
                # Qt deleted the control during the job, for example with rebuilt tabs.
                pass

    def show_status(
        self, text: str, color: str | None, *, rich: bool = False, detail: str = ""
    ) -> None:
        """Show the outcome of the last operation.

        Parameters
        ----------
        text : str
            Main status text. Line breaks start new lines.
        color : str or None
            Severity color: ``ERROR_COLOR``, ``WARNING_COLOR``, or None for the normal text color
            and a gray border. An error and a warning show the color on the border and an icon.
            The first sentence of their main text is bold, in a darker shade of the color; the
            following details use the normal text color.
        rich : bool, default=False
            True when ``text`` and ``detail`` are Qt rich text, for example with rendered
            subscripts. False escapes them, so a message from an exception shows literally.
        detail : str, default=""
            Optional second part in the normal text color, on its own line. A warning about one
            step can then come before a normal outcome of the next step.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A drag repeats the same status at each pointer move. A status equal to the shown one,
        at the same field width, changes no widget: the text, the style sheet, the icon, and the
        fitted height are already in place. A width change refits the height.
        """
        main = text if rich else html.escape(text)
        second = detail if rich else html.escape(detail)
        if color is not None:
            # The severity word and the first sentence lead in bold, in a dark shade of the color.
            if "\n" in main:
                lead, rest = main.split("\n", 1)
                dot, joint = "", "<br>"
            else:
                lead, dot, rest = main.partition(". ")
                joint = " " if dot else ""
            main = (
                f'<span style="color:{_STATUS_TEXT.get(color, color)};"><b>{lead}{dot}</b></span>'
                f"{joint}{rest}"
            )
        content = (main if not second else f"{main}<br>{second}").replace("\n", "<br>")
        border = _NEUTRAL_BORDER if color is None else color
        shown = (content, border, self.status_field.width())
        if shown == self._shown_status:
            return
        self._shown_status = shown
        self.status_field.setText(content)
        if border != self._status_border:
            self._status_border = border
            self._status_frame.setStyleSheet(
                "QFrame#statusFrame { background: #fafafa; border: 1px solid #d9dce0; "
                f"border-left: 4px solid {border}; border-radius: 3px; }}"
            )
        icon = {
            ERROR_COLOR: QStyle.StandardPixmap.SP_MessageBoxCritical,
            WARNING_COLOR: QStyle.StandardPixmap.SP_MessageBoxWarning,
        }.get(color or "")
        self._status_icon.setVisible(icon is not None)
        if icon is not None:
            self._status_icon.setPixmap(self.style().standardIcon(icon).pixmap(16, 16))
        self._fit_status_height()

    def _fit_status_height(self) -> None:
        """Give the status frame the height of its text, from three to four lines.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The status is the only outcome signal, so its text must never be cut off. Messages need
        three lines or fewer, also an optimization outcome with the plot outcome after it in a
        small window, so the frame keeps three lines and the plots do not move. A rare longer
        message makes the frame taller, up to four lines; the tooltip of a longer text holds the
        full text.
        """
        width = self.status_field.width()
        if width < 50:
            width = max(self._status_frame.width() - 40, 400)
        needed = self.status_field.heightForWidth(width)
        lines = 3 if needed <= 0 else min(max(ceil(needed / self._status_line), 3), 4)
        height = lines * self._status_line + 14
        if self._status_frame.height() != height:
            self._status_frame.setFixedHeight(height)
        self.status_field.setToolTip(
            QTextDocumentFragment.fromHtml(self.status_field.text()).toPlainText()
            if needed > 4 * self._status_line
            else ""
        )

    @override
    def resizeEvent(self, event: QResizeEvent) -> None:
        """Fit the status frame to its text after the window width changed.

        Parameters
        ----------
        event : QResizeEvent
            Qt resize event.

        Returns
        -------
        None
            No return value.
        """
        super().resizeEvent(event)
        self._fit_status_height()
        self._choose_hints_for_height()
        self._choose_tabs_for_width()
        # The labels get their new width when the layout runs, after this event.
        QTimer.singleShot(0, self._reserve_text_heights)

    def show_progress(
        self, completed: int | None, total: int | None, seconds: float | None = None
    ) -> None:
        """Show the progress of a running job, or hide the progress bar.

        Parameters
        ----------
        completed : int or None
            Completed work units. None hides the bar.
        total : int or None
            Total work units. Zero or None with a completed count shows a busy bar, because the
            job reports no fraction, as an optimization does.
        seconds : float or None, default=None
            Elapsed time of the job, shown in the bar text.

        Returns
        -------
        None
            No return value.
        """
        if completed is None:
            self.progress_bar.hide()
            self._projection_area.set_busy(False)
            return
        self._projection_area.set_busy(True)
        elapsed = "" if seconds is None else f" · {seconds:.0f} s"
        if not total:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(completed)
            self.progress_bar.setFormat(f"{completed} of {total}{elapsed}")
        self.progress_bar.show()

    def set_notice_texts(self, texts: list[str]) -> None:
        """Register every text that the notice above the projections can show.

        Parameters
        ----------
        texts : list of str
            All notice texts of this window.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The notice keeps the height of its longest text, so the legend and the projections do
        not move when the notice changes its state, for example at the first edit.
        """
        self._notice_texts = list(texts)
        self._reserve_text_heights()

    def _hint_texts(self) -> list[str]:
        """Return the hint texts of every tab in the current view.

        No explicit inputs.

        Returns
        -------
        list of str
            The hint of the Inspect tab and the hint of the other tabs.
        """
        return [self._hint_text(inspect) for inspect in (False, True)]

    def _reserve_text_heights(self) -> None:
        """Give the notice and the hint the height of their longest text at their width.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A label with word wrap takes the height of its current text, so a longer text would push
        the projections down. The method measures every text that the label can show, at the
        current width, and keeps the largest height. It measures a label again only after its
        width, its style sheet, or its texts changed, because each measurement lays out text. A
        step in the single-projection view changes only the hint texts, so only the hint is
        measured again. Each label has one hidden measuring label, which takes the font and the
        style sheet once per measurement.
        """
        targets = (
            (self.freshness_label, self._notice_texts or [self.freshness_label.text()]),
            (self.hint_label, self._hint_texts()),
        )
        for label, texts in targets:
            key = (label.width(), label.isVisible(), label.styleSheet(), tuple(texts))
            if key == self._reserved.get(label):
                continue
            self._reserved[label] = key
            if not label.isVisible() or label.width() < 50:
                continue
            probe = self._probes.setdefault(label, QLabel())
            height = _text_height(probe, label, texts, label.width())
            if label.minimumHeight() != height:
                label.setMinimumHeight(height)

    def show_freshness(
        self, text: str, state: str, *, revert: bool = False, tooltip: str = ""
    ) -> None:
        """Show the persistent notice about input changes above the projections.

        Parameters
        ----------
        text : str
            Notice text.
        state : str
            ``current`` (green), ``changed`` (amber), ``running`` (blue), or ``neutral`` (gray).
        revert : bool, default=False
            True shows Revert Box, because the design space or the solution box differs from
            that of the shown samples.
        tooltip : str, default=""
            Further explanation of the state.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The color style sheets depend only on ``state``, so they are assigned only when the
        state changes. A drag that keeps the state then repolishes no widget.
        """
        self.freshness_label.setText(text)
        self.freshness_label.setToolTip(tooltip)
        if state != self._notice_state:
            self._notice_state = state
            background, border, color = _NOTICE_COLORS[state]
            self.notice_frame.setStyleSheet(
                f"QFrame#notice {{ background: {background}; border: 1px solid {border}; "
                "border-radius: 4px; }"
            )
            self.freshness_label.setStyleSheet(
                f"QLabel {{ color: {color}; padding: 4px 0px; font-weight: 600; }}"
            )
        self.buttons["revert"].setVisible(revert)
        self._reserve_text_heights()

    def set_save_available(self, available: bool, reason: str) -> None:
        """Enable Save only when a save can succeed, and state why it cannot.

        Parameters
        ----------
        available : bool
            True when the plot shows the current inputs and any optimization result is current.
        reason : str
            Explanation that the tooltip shows while Save is disabled.

        Returns
        -------
        None
            No return value.
        """
        self._save_available = available
        save = self.buttons["save"]
        save.setEnabled(available and self._controls_enabled)
        base = (
            "Write the figures, the results table, and the numeric archive to a new folder "
            "in the save folder of the Export tab."
        )
        save.setToolTip(base if available else f"{base}\nUnavailable: {reason}")

    def show_optimization_state(self, text: str, available: bool) -> None:
        """Show whether an optimization result is stored, and enable Discard for a result.

        Parameters
        ----------
        text : str
            State text.
        available : bool
            True when a stored result can be discarded.

        Returns
        -------
        None
            No return value.
        """
        self._discard_available = available
        self.optimization_state_label.setText(text)
        self.buttons["discard_optimization"].setEnabled(available and self._controls_enabled)

    def show_changed_bounds(self, changed: list[tuple[bool, bool, bool, bool]]) -> None:
        """Mark the bound fields whose values differ from those of the shown samples.

        Parameters
        ----------
        changed : list of tuple of bool
            For each variable: whether the design-space lower bound, the design-space upper
            bound, the solution-box lower bound, and the solution-box upper bound changed.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A changed field has an amber background, the color of the notice about changed inputs,
        so the user sees which bounds the plot does not describe. A changed row also shows its ↶
        button.
        """
        for index, flags in enumerate(changed):
            for is_box, row_changed in (
                (False, bool(flags[0] or flags[1])),
                (True, bool(flags[2] or flags[3])),
            ):
                button = self._row_reverts.get((index, is_box))
                # isHidden reads the own state of the button, also on a tab that is not shown.
                if button is not None and button.isHidden() == row_changed:
                    button.setVisible(row_changed)
        fields: set[QLineEdit] = set()
        for flags, space, box in zip(changed, self.space_fields, self.box_fields, strict=False):
            for flag, field in zip(flags, (*space, *box), strict=True):
                if flag:
                    fields.add(field)
        if fields == self._changed_fields:
            return
        previous, self._changed_fields = self._changed_fields, fields
        for field in previous | fields:
            self._paint_tone(field)

    def show_class_marker(self, marker: tuple[Path, str, bool] | None) -> None:
        """Show the marker icon of the class of the selected sample on the Inspect tab.

        Parameters
        ----------
        marker : tuple of (Path, str, bool) or None
            Marker outline, color, and fill, or None for no icon.

        Returns
        -------
        None
            No return value.
        """
        if marker is None:
            self._class_icon.clear()
        else:
            self._class_icon.setPixmap(marker_icon(*marker))

    def mark_invalid(self, field: QLineEdit | None) -> bool:
        """Mark the field of a rejected edit, or remove the mark.

        Parameters
        ----------
        field : QLineEdit or None
            Field that held the rejected text, or None to remove the mark.

        Returns
        -------
        bool
            True when the field got the mark. A field that a tab rebuild retired, because its
            record changed, gets no mark, because Qt deletes it soon.

        Notes
        -----
        The red border stays until the next accepted edit or plot update, so the user can find
        the field that the error message names. The tooltip of the field explains the mark.
        """
        if field is not None and field.property("retired"):
            field = None
        previous, self._invalid_field = self._invalid_field, field
        for item in (previous, field):
            if item is not None:
                self._paint_tone(item)
        return field is not None

    def _show_error_symbol(self, field: QLineEdit, shown: bool) -> None:
        """Show an error symbol at the left end of a field whose last entry was rejected.

        Parameters
        ----------
        field : QLineEdit
            Field to mark.
        shown : bool
            True shows the symbol, False removes it.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The symbol sits at the left end, and the numbers are right-aligned, so the digits keep
        their column. Together with the red border, the symbol marks the field without relying on
        color.
        """
        action = self._error_actions.get(field)
        if shown and action is None:
            action = field.addAction(
                self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxCritical),
                QLineEdit.ActionPosition.LeadingPosition,
            )
            action.setToolTip(
                "Your last entry here was rejected. The field shows the value in use."
            )
            self._error_actions[field] = action
        elif not shown and action is not None:
            field.removeAction(action)
            del self._error_actions[field]

    def _paint_tone(self, field: QLineEdit) -> None:
        """Paint one field with the strongest tone that applies to it.

        Parameters
        ----------
        field : QLineEdit
            Field to paint. An invalid mark wins over a changed mark, which wins over the base
            tone of the field.

        Returns
        -------
        None
            No return value.
        """
        if field is self._invalid_field:
            tone = "invalid"
        elif field in self._changed_fields:
            tone = "changed"
        else:
            tone = str(field.property("baseTone") or "normal")
        _paint_field(field, tone)
        self._show_error_symbol(field, tone == "invalid")
        notes = {
            "invalid": "Your last entry here was rejected. The field shows the value in use.\n",
            "changed": "Changed since the last plot update. The ↶ button beside this row "
            "reverts the row; the context menu reverts only this bound.\n",
        }
        field.setToolTip(notes.get(tone, "") + str(field.property("baseToolTip") or ""))

    def show_variable(self, index: int, domain: XRayDomain) -> None:
        """Show the accepted bounds of one design variable in its fields and slider.

        Parameters
        ----------
        index : int
            Zero-based design-variable index.
        domain : XRayDomain
            Domain that holds the accepted record.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A field keeps its text when the text already reads the same. Writing equal text would move
        the cursor of a field that the user is editing.
        """
        variable = domain.variables[index]
        for field, value in zip(
            (*self.space_fields[index], *self.box_fields[index]),
            (variable.lower, variable.upper, variable.box_lower, variable.box_upper),
            strict=True,
        ):
            _show_text(field, exact_text(value))
        self.sliders[index].set_state(
            (variable.lower, variable.upper), (variable.box_lower, variable.box_upper)
        )

    def show_domain(self, domain: XRayDomain) -> None:
        """Show every accepted record of the domain in its controls.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the accepted records.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A direct domain edit can change the records or the evaluator. The method then builds the
        tab pages again, so a control always belongs to one current record and states its current
        meaning. A value edit keeps the pages, the focus, and the cursor.
        """
        if _tab_signature(domain) != self._tab_signature:
            self.build_tabs()
        for index in range(len(domain.variables)):
            self.show_variable(index, domain)
        for field, parameter in zip(self.parameter_fields, domain.parameters, strict=False):
            _show_text(field, exact_text(parameter.value))
        for index, quantity in enumerate(domain.quantities_of_interest):
            _show_text(self.limit_fields[index][0], exact_text(quantity.lower))
            _show_text(self.limit_fields[index][1], exact_text(quantity.upper))
            checkbox = self.active_checkboxes[index]
            if checkbox.isChecked() != quantity.active:
                checkbox.blockSignals(True)
                checkbox.setChecked(quantity.active)
                checkbox.blockSignals(False)
            if self.color_swatches[index].color() != tuple(quantity.violation_color):
                self.color_swatches[index].set_color(quantity.violation_color)
                self._show_shapes(domain)
        if self.samples_field is not None:
            count = domain.number_samples_per_plot
            _show_text(self.samples_field, "" if count is None else str(count))
        for name, action in self.update_options.items():
            if action.isChecked() != bool(getattr(domain, name)):
                action.blockSignals(True)
                action.setChecked(bool(getattr(domain, name)))
                action.blockSignals(False)
        if self.data_points_label is not None and domain.sample_data is not None:
            self.data_points_label.setText(f"Data points: {domain.sample_data.number_rows:,}")

    def show_selection(
        self,
        values: list[str],
        response: str,
        feasibility: str,
        dimensionless: bool = False,
        *,
        classification: str = "No sample is selected.",
        classification_marker: tuple[Path, str, bool] | None = None,
        quantity_states: list[tuple[str, bool | None]] | None = None,
        projection: str = "none",
    ) -> None:
        """Show the values, the class, and the QoI states of a selected sample.

        Parameters
        ----------
        values : list of str
            Text of each design variable, then of each QoI. A missing entry shows ``N/A``.
        response : str
            Model response or stored response state.
        feasibility : str
            Physical feasibility state.
        dimensionless : bool, default=False
            True when the QoI values are normalized deficits. Their conversion removes physical
            units, so their labels then omit the units.
        classification : str, default="No sample is selected."
            Class of the sample, as the legend names it.
        classification_marker : tuple of (Path, str, bool) or None, default=None
            Marker outline, color, and fill of the class, so the page shows the same marker as
            the plot. None shows no marker.
        quantity_states : list of tuple[str, bool or None] or None, default=None
            For each QoI, a state text and whether the sample meets the limits. False shows the
            text in red, True in green, and None in gray. None leaves every state empty.
        projection : str, default="none"
            Rich text that names the projection where the user selected the sample.

        Returns
        -------
        None
            No return value.
        """
        for label, quantity in zip(
            self._quantity_name_labels, self._domain.quantities_of_interest, strict=False
        ):
            unit = "" if dimensionless else quantity.unit
            label.setText(rich_label(quantity.display_name, unit))
        for index, field in enumerate(self.selected_fields):
            field.setText(values[index] if index < len(values) else "N/A")
        variables = len(self._domain.variables)
        _align_decimals(self.selected_fields[:variables])
        _align_decimals(self.selected_fields[variables:])
        self.response_field.setText(response)
        self.feasibility_field.setText(feasibility)
        selected = bool(values)
        stored = "the stored row" if self._stored else "the model"
        response_notes = {
            "available": f"({stored} returned values)",
            "rejected": f"({stored} rejected the design)",
            "unavailable": "(no rejection evidence)",
        }
        feasibility_notes = {
            "feasible": "(every physical requirement is met)",
            "infeasible": "(a physical requirement is violated)",
            "not required": "(no physical limits defined)",
            "unavailable": "(no physical evidence)",
        }
        self._response_note.setText(response_notes.get(response, "") if selected else "")
        self._feasibility_note.setText(feasibility_notes.get(feasibility, "") if selected else "")
        self.projection_label.setText(projection)
        self.show_class_marker(classification_marker)
        self.classification_label.setText(f"<b>{html.escape(classification)}</b>")
        states = quantity_states or []
        for index, label in enumerate(self.quantity_state_labels):
            if index >= len(states):
                label.setText("")
                continue
            text, meets = states[index]
            # The violation text uses the dark shade of the error color, which reads as clearly
            # as the nearby black text (about 8:1 against white).
            violates = _STATUS_TEXT[ERROR_COLOR]
            color = _MUTED_COLOR if meets is None else _MEETS_COLOR if meets else violates
            label.setText(f'<span style="color:{color};">{html.escape(text)}</span>')

    def clear_selection(self) -> None:
        """Return every selected-value field to its unavailable text.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        New samples replace the selected sample, so the fields cannot describe a sample that is no
        longer shown.
        """
        self.show_selection([], "unavailable", "unavailable")

    @override
    def closeEvent(self, event: QCloseEvent) -> None:
        """Report that the user closes the window, then accept the close.

        Parameters
        ----------
        event : QCloseEvent
            Qt close event.

        Returns
        -------
        None
            No return value.
        """
        if not self._retired:
            self.closing.emit()
        event.accept()

    def retire(self) -> None:
        """Close the window and let Qt delete it on its own thread.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A running event loop deletes the window after the current event finishes, because the
        current event can belong to this window. Without a running loop, for example in a script
        that uses a hidden window, the method deletes the window at once.
        """
        self._retired = True
        cast(QApplication, QApplication.instance()).focusChanged.disconnect(self._follow_focus)
        self.close()
        _RETIRED_WINDOWS.add(self)
        self.destroyed.connect(partial(_RETIRED_WINDOWS.discard, self))
        self.deleteLater()
        if QThread.currentThread().loopLevel() == 0:
            QCoreApplication.sendPostedEvents(self, QEvent.Type.DeferredDelete)


def _align_decimals(labels: list[QLabel]) -> None:
    """Align the decimal points of a column of number labels.

    Parameters
    ----------
    labels : list of QLabel
        Labels of one column. Each shows one number, optionally after a text prefix.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each label is left-aligned and gets a left margin, so the text before the decimal point
    ends at one position in every label. The text itself stays the exact number, so a copied
    value needs no cleanup. A number without a decimal point aligns at its end, and an exponent
    starts where the decimal point would be.
    """
    if not labels:
        return
    metrics = labels[0].fontMetrics()
    whole = []
    for label in labels:
        text = label.text()
        number = text.rsplit(" ", 1)[-1]
        cut = (
            len(text)
            - len(number)
            + min((number.find(mark) for mark in ".eE" if mark in number), default=len(number))
        )
        whole.append(metrics.horizontalAdvance(text[:cut]))
    reach = max(whole)
    column = max(
        reach - width + metrics.horizontalAdvance(label.text())
        for label, width in zip(labels, whole, strict=True)
    )
    for label, width in zip(labels, whole, strict=True):
        label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        label.setContentsMargins(reach - width, 0, 0, 0)
        # The column is exactly as wide as its widest aligned value, so it never pushes the
        # state column out of the page.
        label.setFixedWidth(column + 4)


def _text_height(probe: QLabel, template: QLabel, texts: Sequence[str], width: int) -> int:
    """Return the largest height that a word-wrapped label needs for its texts at a width.

    Parameters
    ----------
    probe : QLabel
        Hidden label that performs the measurement. It takes the settings of ``template``.
    template : QLabel
        Label whose font, style sheet, and text format the measurement uses.
    texts : Sequence[str]
        Nonempty texts to measure.
    width : int
        Label width in pixels.

    Returns
    -------
    int
        Largest height in pixels, including the padding and the border of the style sheet.

    Notes
    -----
    The probe takes the font and the style sheet once, so only the text layout repeats for
    each text. An unchanged style sheet is not assigned again, because each assignment
    polishes the label again.
    """
    probe.setTextFormat(template.textFormat())
    probe.setWordWrap(True)
    probe.setFont(template.font())
    if probe.styleSheet() != template.styleSheet():
        probe.setStyleSheet(template.styleSheet())
    probe.ensurePolished()
    heights = []
    for text in texts:
        probe.setText(text)
        heights.append(probe.heightForWidth(width))
    return max(heights)


def _show_text(field: QLineEdit, text: str) -> None:
    """Write text to a field only when it differs from the shown text.

    Parameters
    ----------
    field : QLineEdit
        Field to update.
    text : str
        Accepted text.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A field without the focus then shows the start of its text. A text longer than the field
    therefore keeps its leading digits visible.
    """
    if field.text() != text:
        field.setText(text)
        if not field.hasFocus():
            field.setCursorPosition(0)
