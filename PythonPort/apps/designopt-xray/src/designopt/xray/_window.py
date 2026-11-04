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
from collections.abc import Callable
from functools import partial
from math import ceil, floor
from typing import cast, override

from matplotlib.colors import to_hex
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path
from PySide6.QtCore import QCoreApplication, QEvent, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QColor, QPalette, QResizeEvent, QShortcut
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
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# isort: split
# Matplotlib selects the Qt library that is already imported, so this import follows PySide6.
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from designopt.sso.xray import XRayDomain

from ._widgets import ColorSwatch, RangeSlider, marker_icon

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
_MINIMUM_TILE_PIXELS = 240
# Numeric fields fit this many digits, so a shortest exact double such as 0.44999999999999996
# shows completely.
_FIELD_DIGITS = 19
# Width of the row-label column of a record panel. One width aligns the fields of every panel.
_LABEL_COLUMN = 104
# Width of the value column on the Inspect page, so the values of all panels align.
_VALUE_COLUMN = 180
# The window text is this many points larger than the application text, because the window
# shows dense technical text next to 12-point plot labels.
_FONT_INCREASE_POINTS = 1.0
ERROR_COLOR = "#cc0000"
WARNING_COLOR = "#bf4000"
_MUTED_COLOR = "#5f6368"
_MEETS_COLOR = "#1e7b34"
_NEUTRAL_BORDER = "#9aa0a6"

# Background, border, and text colors of the input-change notice in each state.
_NOTICE_COLORS = {
    "current": ("#eaf4ec", "#b9dcc1", "#1d5c2c"),
    "changed": ("#fff4e0", "#f0c36d", "#6b3d00"),
    "running": ("#e8f0fe", "#b3cbf5", "#174a96"),
    "neutral": ("#f1f3f4", "#d0d4d8", "#303438"),
}

# Field background of each tone. A secondary field holds a value that the user edits less often.
# A changed field differs from the inputs of the shown plot. An invalid field holds the value that
# the last rejected edit named.
_FIELD_TONES = {
    "normal": None,
    "secondary": "#f1f3f4",
    "changed": "#ffe9bf",
    "invalid": "#fcd7d7",
}

# Plot size choices: the label and the grid rule. "auto" keeps tiles readable and scrolls when
# needed, "all" shows every tile without scrolling, and a number fixes the columns.
PLOT_SIZES: tuple[tuple[str, str | int], ...] = (
    ("Fit panel", "auto"),
    ("Fit all", "all"),
    ("2 per row", 2),
    ("1 per row", 1),
)
# Marker size choices: the label and the factor on the configured marker areas.
MARKER_SCALES: tuple[tuple[str, float], ...] = (("Small", 0.6), ("Normal", 1.0), ("Large", 1.8))
# Marker shapes of the violated-requirement classes, in requirement order. Shapes separate the
# classes also for a reader who cannot separate their colors.
_REQUIREMENT_MARKERS = ("x", "+", "1", "2", "3", "4")

_WINDOW_STYLE = """
QFrame#recordPanel { background: #fbfbfc; border: 1px solid #d9dce0; border-radius: 5px; }
QFrame#plotPanel { background: white; border: 1px solid #d9dce0; border-radius: 5px; }
QLabel#pageTitle { font-size: 12pt; font-weight: 600; }
QLabel#recordTitle { font-size: 10.5pt; font-weight: 600; }
QLabel#muted { color: #5f6368; }
QLabel#muted:disabled { color: #a3a7ab; }
QPushButton#primary {
    background-color: #1f5fbf; color: white; border: 1px solid #174a96;
    border-radius: 4px; padding: 4px 14px; font-weight: 600;
}
QPushButton#primary:hover { background-color: #2668cc; }
QPushButton#primary:pressed { background-color: #174a96; }
QPushButton#primary:focus { border: 2px solid #0b2f66; }
QPushButton#primary:disabled { background-color: #b9c6dc; border-color: #b9c6dc; color: #f4f6fa; }
"""

# A subscript or superscript mark applies to a braced group or to one letter or digit that ends
# its word. The projection axis labels in ``gui.py`` use the same rule.
SCRIPT_MARK = re.compile(r"[_^](\{[^{}]*\}|[^\W_](?![^\W_]))")

# A closed window stays referenced here until Qt has deleted it. Python's garbage collector can
# run on a worker thread, and a Qt widget must not be deleted on a thread other than its own.
_RETIRED_WINDOWS: set[XRayWindow] = set()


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
    Fusion style, which looks the same on every operating system, and the light color scheme,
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
    application = QApplication(sys.argv[:1] or ["designopt-xray"])
    application.setStyle("Fusion")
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
        parts.append(f'<{tag}><span style="font-size:12pt;">{html.escape(body)}</span></{tag}>')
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
    return f"{label} [{rich_text(unit)}]" if unit else label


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
        it, each requirement has its own shape, so the plots and the Quantities tab show the
        same shape for one requirement. One requirement, or one common bad class, uses ``x``.
    """
    configured = {str(key).lower(): value for key, value in domain.plot_options_bad.items()}
    if "marker" in configured:
        return str(configured["marker"])
    if domain.marker_colors_criterion is None or len(domain.quantities_of_interest) <= 1:
        return "x"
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


def _scrolling_page(content: QWidget) -> QScrollArea:
    """Wrap a tab page in a frameless scroll area that never hides the right part of the page.

    Parameters
    ----------
    content : QWidget
        Page content. A long list of records scrolls instead of overflowing the window.

    Returns
    -------
    QScrollArea
        Scroll area that shows the content.

    Notes
    -----
    A scroll area does not pass the minimum width of its content to the window. The area
    therefore takes that width as its own minimum, plus the width of a vertical scroll bar. The
    splitter then cannot make the page so narrow that a numeric field loses its leading digits.
    """
    area = QScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setMinimumWidth(
        content.minimumSizeHint().width() + area.verticalScrollBar().sizeHint().width()
    )
    return area


def _page(title: str, explanation: str) -> tuple[QWidget, QVBoxLayout]:
    """Create a tab page with a title and an explanation of its content.

    Parameters
    ----------
    title : str
        Full name of the page content, such as ``Design variables``.
    explanation : str
        One or two sentences that state what the page shows and how to use it.

    Returns
    -------
    tuple[QWidget, QVBoxLayout]
        The page and its layout, which already holds the title and the explanation.
    """
    page = QWidget()
    layout = QVBoxLayout(page)
    layout.setContentsMargins(10, 10, 10, 10)
    layout.setSpacing(8)
    layout.addWidget(_label(title, name="pageTitle"))
    layout.addWidget(_label(explanation, name="muted", wrap=True))
    return page, layout


def _record_panel(
    title: str, description: str | None = None, *, rich: bool = True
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

    Returns
    -------
    tuple[QFrame, QGridLayout, int, QLabel or None]
        The panel, its grid layout, the first free grid row, and the description label.

    Notes
    -----
    The first grid column holds row labels and has one fixed width in every panel, so the fields
    of all panels align.
    """
    panel = QFrame()
    panel.setObjectName("recordPanel")
    grid = QGridLayout(panel)
    grid.setContentsMargins(10, 8, 10, 8)
    grid.setHorizontalSpacing(8)
    grid.setVerticalSpacing(4)
    grid.setColumnMinimumWidth(0, _LABEL_COLUMN)
    grid.addWidget(_label(title, name="recordTitle", rich=rich), 0, 0, 1, 3)
    row = 1
    description_label = None
    if description:
        description_label = _label(rich_text(description), name="muted", rich=True, wrap=True)
        grid.addWidget(description_label, row, 0, 1, 3)
        row += 1
    return panel, grid, row, description_label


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
    field = QLineEdit(text)
    field.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    field.setFixedHeight(_FIELD_HEIGHT)
    field.setMinimumWidth(field.fontMetrics().horizontalAdvance("0" * _FIELD_DIGITS) + 14)
    field.setToolTip(tooltip)
    field.setCursorPosition(0)
    field.setProperty("baseTone", tone)
    _paint_field(field, tone)
    return field


def _paint_field(field: QLineEdit, tone: str) -> None:
    """Set the background of a field to one of the tones of ``_FIELD_TONES``.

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
    The palette changes only the background. The frame and the disabled look stay those of the
    style, so a colored field still looks editable.
    """
    palette = field.palette()
    color = _FIELD_TONES[tone]
    base = QApplication.palette().color(QPalette.ColorRole.Base) if color is None else QColor(color)
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        palette.setColor(group, QPalette.ColorRole.Base, base)
    field.setPalette(palette)


def _value_label(text: str) -> QLabel:
    """Create a read-only, selectable, right-aligned value label of the Inspect page.

    Parameters
    ----------
    text : str
        Initial text.

    Returns
    -------
    QLabel
        New label. The user can select and copy its text.
    """
    label = _label(text)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    label.setMinimumWidth(_VALUE_COLUMN)
    label.setMinimumHeight(22)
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
        Positive number of square tiles: the projections and the legend.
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
    takes the full width, and scrolls vertically. A fixed column count also takes the full width
    and scrolls when needed. The caller subtracts the scroll-bar width before it calls the method
    for a scrolling grid.
    """
    if isinstance(rule, int):
        columns = min(max(rule, 1), tiles)
        side = width / columns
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
    return ceil(tiles / columns), columns, width / columns, True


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
        Positive number of tiles: the projections and the legend.
    maximum_columns : int
        Positive largest number of columns.
    report_grid : callable
        Function that receives the rows and the columns before the canvas changes size. The
        controller places the axes with them.
    """

    def __init__(
        self,
        canvas: FigureCanvasQTAgg,
        tiles: int,
        maximum_columns: int,
        report_grid: Callable[[int, int], None],
    ) -> None:
        """Store the grid limits, show the canvas, and create the resize timer.

        The inputs are documented by the class, and the method returns None.
        """
        super().__init__()
        self._canvas = canvas
        self._tiles, self._maximum_columns = tiles, maximum_columns
        self._report_grid = report_grid
        self._rule: str | int = "auto"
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
        """
        width, height = self.width(), self.height()
        rule = self._rule
        rows, columns, side, scrolls = projection_grid(
            self._tiles, self._maximum_columns, width, height, rule
        )
        if scrolls:
            usable = max(width - self.verticalScrollBar().sizeHint().width(), 1)
            rows, columns, side, _ = projection_grid(
                self._tiles, self._maximum_columns, usable, 1.0, rule if rule != "all" else "auto"
            )
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn
            if scrolls
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._report_grid(rows, columns)
        self._canvas.setFixedSize(max(int(side * columns), 1), max(int(side * rows), 1))


class XRayWindow(QMainWindow):
    """Hold the controls of one X-Ray session and report the edits of the user.

    Parameters
    ----------
    domain : XRayDomain
        Domain whose records define the tabs.
    canvas : FigureCanvasQTAgg
        Canvas of the projection figure.
    tiles : int
        Positive number of grid tiles: the projections and the legend.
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
    hint_label : QLabel
        Explanation of the projections and of what a click on them does on the current tab.
    plot_size_box, marker_size_box : QComboBox
        Plot size and marker size choices.
    samples_field : QLineEdit or None
        Samples per projection field, or None with stored samples.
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
    save_path_edited = Signal(str)
    grid_changed = Signal(int, int)
    marker_scale_changed = Signal(float)
    revert_requested = Signal()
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
        self._discard_available = False
        self._save_available = True
        self._controls_enabled = True
        self._changed_fields: set[QLineEdit] = set()
        self._invalid_field: QLineEdit | None = None
        self.buttons: dict[str, QPushButton | QToolButton] = {}
        self.tabs = QTabWidget()
        self.samples_field: QLineEdit | None = None
        self.data_points_label: QLabel | None = None
        self._export_page = _scrolling_page(self._build_export_page(save_path))
        self.build_tabs()
        self.tabs.currentChanged.connect(self._show_hint)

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
        layout.addWidget(self._build_command_row())
        self.setCentralWidget(central)
        self._show_hint()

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
                page.deleteLater()
            self.tabs.removeTab(0)
        self._changed_fields.clear()
        self._invalid_field = None
        self.parameter_fields: list[QLineEdit] = []
        pages = [(_scrolling_page(self._design_page(domain)), "Variables", "Design variables")]
        if _parameters_reach_model(domain):
            pages.append(
                (_scrolling_page(self._parameter_page(domain)), "Parameters", "System parameters")
            )
        pages.append(
            (_scrolling_page(self._quantity_page(domain)), "Quantities", "Quantities of interest")
        )
        self.values_page = _scrolling_page(self._values_page(domain))
        pages.append((self.values_page, "Inspect", "Inspect a selected sample"))
        pages.append((self._export_page, "Export", "Save figures and data"))
        for page, text, tooltip in pages:
            index = self.tabs.addTab(page, text)
            self.tabs.setTabToolTip(index, tooltip)
        self.tabs.setCurrentIndex(max(current, 0))
        self._tab_signature = _tab_signature(domain)

    def _design_page(self, domain: XRayDomain) -> QWidget:
        """Create one panel per design variable with labeled bound fields and a range slider.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the variable records.

        Returns
        -------
        QWidget
            Page content.

        Notes
        -----
        Each panel has two labeled rows. The design-space row holds the explored interval, with a
        gray field background, because the user edits it less often. The solution-box row holds
        the candidate interval. Its label shows a dashed line in the color of the draggable box
        lines, so the row and the plot lines read as one thing. The slider spans the design space,
        and its handles are the solution-box bounds. The Lower and Upper headings appear on the
        first panel only; the fields of all panels share their columns. The compact view hides
        the descriptions and the sliders, so more variables fit without scrolling. The
        descriptions stay in the field tooltips.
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
        page, layout = _page("Design variables", explanation)
        compact = QCheckBox("Compact view (hide descriptions and sliders)")
        compact.setToolTip("Show more variables at once. Descriptions stay in the field tooltips.")
        layout.addWidget(compact)
        self.space_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.box_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.sliders: list[RangeSlider] = []
        details: list[QWidget] = []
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
                rich_label(variable.display_name, variable.unit), description
            )
            if description_label is not None:
                details.append(description_label)
            if index == 0:
                grid.addWidget(_label("Lower", name="muted"), row, 1, Qt.AlignmentFlag.AlignRight)
                grid.addWidget(_label("Upper", name="muted"), row, 2, Qt.AlignmentFlag.AlignRight)
                row += 1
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
            grid.addWidget(_label("Design space"), row, 0)
            grid.addWidget(space_lower, row, 1)
            grid.addWidget(space_upper, row, 2)
            box_label = _label(
                f'<span style="color:{accent}; font-weight:700;">&#8212; &#8212;</span>'
                "&nbsp;Solution box",
                rich=True,
            )
            grid.addWidget(box_label, row + 1, 0)
            grid.addWidget(box_lower, row + 1, 1)
            grid.addWidget(box_upper, row + 1, 2)
            self._report_text(space_lower, partial(self.space_bound_edited.emit, index, 0))
            self._report_text(box_lower, partial(self.box_bound_edited.emit, index, 0))
            self._report_text(box_upper, partial(self.box_bound_edited.emit, index, 1))
            self._report_text(space_upper, partial(self.space_bound_edited.emit, index, 1))
            slider = RangeSlider(
                variable.lower, variable.upper, variable.box_lower, variable.box_upper, accent
            )
            slider.setToolTip(
                _tooltip(
                    description,
                    "Drag a handle, or focus it and use the arrow keys, to set a solution-box "
                    f"bound. {other}",
                )
            )
            slider.values_changed.connect(partial(self.box_interval_edited.emit, index))
            grid.addWidget(slider, row + 2, 0, 1, 3)
            details.append(slider)
            grid.setColumnStretch(1, 1)
            grid.setColumnStretch(2, 1)
            layout.addWidget(panel)
            self.space_fields.append((space_lower, space_upper))
            self.box_fields.append((box_lower, box_upper))
            self.sliders.append(slider)

        def show_details(compact_view: bool) -> None:
            """Hide the descriptions and the sliders in the compact view, and show them otherwise.

            Parameters
            ----------
            compact_view : bool
                True for the compact view.

            Returns
            -------
            None
                No return value.
            """
            for item in details:
                item.setVisible(not compact_view)

        compact.toggled.connect(show_details)
        layout.addStretch(1)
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
            Page content.
        """
        page, layout = _page(
            "System parameters",
            "Constant model inputs. Every model evaluation receives these values. They are not "
            "sampled and do not appear in the projections.",
        )
        panel, grid, row, _ = _record_panel("Values")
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
        layout.addStretch(1)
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
            Page content.

        Notes
        -----
        An evaluator with an ``evaluate`` method computes its own deficits from its own limits,
        so the limit fields are then disabled, and the page explanation says so. Activation and
        color stay editable for every model. A color changes the display only, and it does not
        change which designs are good. The violation row shows the color button, the marker shape
        of the class, and the violation text, which is the legend entry of the class.
        """
        owns_limits = hasattr(domain.evaluator, "evaluate")
        explanation = (
            "Model outputs with acceptance limits. A design is good when it meets the limits of "
            "every applied quantity. A sample that violates a limit is drawn in the violation "
            "color and shape of that quantity. Click a color to change it."
        )
        if owns_limits:
            explanation += (
                " This evaluator computes its own deficits, so the limit fields are read-only."
            )
        page, layout = _page("Quantities of interest", explanation)
        self.limit_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.active_checkboxes: list[QCheckBox] = []
        self.color_swatches: list[ColorSwatch] = []
        self._shape_labels: list[QLabel] = []
        for index, quantity in enumerate(domain.quantities_of_interest):
            description = quantity.description
            panel, grid, row, _ = _record_panel(
                rich_label(quantity.display_name, quantity.unit), description
            )
            if index == 0:
                grid.addWidget(
                    _label("Lower limit", name="muted"), row, 1, Qt.AlignmentFlag.AlignRight
                )
                grid.addWidget(
                    _label("Upper limit", name="muted"), row, 2, Qt.AlignmentFlag.AlignRight
                )
                row += 1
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
            violation = QHBoxLayout()
            violation.setSpacing(8)
            violation.addWidget(swatch)
            violation.addWidget(shape)
            violation.addWidget(
                _label(rich_text(quantity.violation_text), name="muted", rich=True, wrap=True), 1
            )
            grid.addWidget(_label("Violation"), row + 1, 0)
            grid.addLayout(violation, row + 1, 1, 1, 2)
            grid.setColumnStretch(1, 1)
            grid.setColumnStretch(2, 1)
            layout.addWidget(panel)
            self.limit_fields.append((fields[0], fields[1]))
            self.active_checkboxes.append(checkbox)
            self.color_swatches.append(swatch)
        self._show_shapes(domain)
        layout.addStretch(1)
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
            path = _marker_path(requirement_marker(index, domain))
            if path is None:
                label.clear()
                continue
            label.setPixmap(marker_icon(path, to_hex(quantity.violation_color), False))

    def _values_page(self, domain: XRayDomain) -> QWidget:
        """Create the read-only values of a selected sample, its class, and its QoI states.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the variable and QoI records.

        Returns
        -------
        QWidget
            Page content.

        Notes
        -----
        Clicking a projection selects a sample only while this page is active. The arrow buttons
        and Ctrl+arrow keys move the selection to the nearest sample in that direction, so a
        sample can also be selected without a mouse. The values are selectable labels, so the
        user can copy them, and they do not look editable. All value columns have one width, so
        the values of both panels align. Separate rows show model response and physical
        feasibility, so a model rejection is not read as a requirement violation, and a
        physically infeasible sample is not read as a bad one. The state column states, for each
        QoI, whether the sample meets its limits.
        """
        page, layout = _page(
            "Inspect a sample",
            "Click a point in any projection while this tab is open. The nearest sample is "
            "circled in every projection, and its values appear below. The values come from "
            "the shown samples; the model is not evaluated again.",
        )
        response_label = "Stored response:" if domain.sample_data is not None else "Model response:"
        self.response_label = response_label

        summary, grid, row, _ = _record_panel("Selected sample", rich=False)
        self.projection_label = _value_label("none")
        self.projection_label.setTextFormat(Qt.TextFormat.RichText)
        self._class_icon = QLabel()
        self.classification_label = _label("No sample is selected.", rich=True, wrap=True)
        self.classification_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        class_row = QHBoxLayout()
        class_row.addStretch(1)
        class_row.addWidget(self._class_icon)
        class_row.addWidget(self.classification_label)
        self.response_field = _value_label("unavailable")
        self.feasibility_field = _value_label("unavailable")
        grid.addWidget(_label("Selected in:"), row, 0)
        grid.addWidget(self.projection_label, row, 1, 1, 2)
        grid.addWidget(_label("Class:"), row + 1, 0)
        grid.addLayout(class_row, row + 1, 1, 1, 2)
        grid.addWidget(_label(response_label), row + 2, 0)
        grid.addWidget(self.response_field, row + 2, 1, 1, 2)
        grid.addWidget(_label("Physical feasibility:"), row + 3, 0)
        grid.addWidget(self.feasibility_field, row + 3, 1, 1, 2)
        actions = QHBoxLayout()
        clear = QPushButton("Clear selection")
        clear.setToolTip("Remove the selection and its rings from the projections.")
        clear.clicked.connect(self.clear_selection_requested.emit)
        self.buttons["clear_selection"] = clear
        actions.addWidget(clear)
        actions.addStretch(1)
        actions.addWidget(_label("Nearest sample:", name="muted"))
        for name, arrow, step, direction in (
            ("step_left", "←", (-1, 0), "left"),
            ("step_right", "→", (1, 0), "right"),
            ("step_down", "↓", (0, -1), "down"),
            ("step_up", "↑", (0, 1), "up"),
        ):
            button = QToolButton()
            button.setText(arrow)
            button.setToolTip(
                f"Select the nearest sample {direction} of the selected one in its projection "
                f"(Ctrl+{direction.capitalize()} arrow)."
            )
            button.clicked.connect(partial(self.selection_step_requested.emit, *step))
            self.buttons[name] = button
            actions.addWidget(button)
        grid.addLayout(actions, row + 4, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        layout.addWidget(summary)

        self.selected_fields: list[QLabel] = []
        variables, grid, row, _ = _record_panel("Design variables", rich=False)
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
        quantities, grid, row, _ = _record_panel("Quantities of interest", rich=False)
        for index, quantity in enumerate(domain.quantities_of_interest):
            name_label = _label(rich_label(quantity.display_name, quantity.unit), rich=True)
            field = _value_label("N/A")
            state = _label("", rich=True)
            grid.addWidget(name_label, row + index, 0)
            grid.addWidget(field, row + index, 1)
            grid.addWidget(state, row + index, 2)
            self._quantity_name_labels.append(name_label)
            self.selected_fields.append(field)
            self.quantity_state_labels.append(state)
        grid.setColumnStretch(2, 1)
        layout.addWidget(quantities)
        layout.addStretch(1)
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
            Page content.

        Notes
        -----
        A label under the field shows the complete folder, wrapped, because a field can show only
        part of a long path. Discard Optimization Result removes the optimization result and its
        input record, so a later save holds no optimization result. It keeps the box, the
        samples, and their evaluation. Use it after "optimize, then refine", when the edited box
        is no longer the optimized box. The button is available only while a result is stored.
        """
        page, layout = _page(
            "Save and export",
            "Save (S) writes a new timestamped folder with the combined figure, one image per "
            "projection, a results table (CSV), and a numeric archive (NPZ). Saving requires a "
            "plot that shows the current inputs.",
        )
        folder, grid, row, _ = _record_panel("Save folder", rich=False)
        self.save_path_field = QLineEdit(save_path)
        self.save_path_field.setFixedHeight(_FIELD_HEIGHT)
        self.save_path_field.setToolTip("Set the parent folder of saved results.")
        self._report_text(self.save_path_field, self.save_path_edited.emit)
        self._report_text(self.save_path_field, self.show_save_folder)
        browse = QPushButton("Browse…")
        browse.setFixedHeight(_FIELD_HEIGHT)
        browse.setToolTip("Choose the parent folder of saved results.")
        browse.clicked.connect(self._choose_save_folder)
        self.buttons["browse"] = browse
        self._save_folder_label = _label("", name="muted", wrap=True)
        self._save_folder_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        grid.addWidget(self.save_path_field, row, 0, 1, 2)
        grid.addWidget(browse, row, 2)
        grid.addWidget(self._save_folder_label, row + 1, 0, 1, 3)
        grid.setColumnStretch(1, 1)
        layout.addWidget(folder)
        self.show_save_folder(save_path)

        optimization, grid, row, _ = _record_panel("Optimization result", rich=False)
        self.optimization_state_label = _label(
            "No optimization result is stored.", name="muted", wrap=True
        )
        discard = QPushButton("Discard Optimization Result")
        discard.setFixedHeight(_FIELD_HEIGHT)
        discard.setToolTip(
            "Remove the optimization result and its input record. A later save then holds no "
            "optimization result. The box, the samples, and their evaluation stay."
        )
        discard.setEnabled(False)
        self.buttons["discard_optimization"] = discard
        grid.addWidget(self.optimization_state_label, row, 0, 1, 3)
        grid.addWidget(discard, row + 1, 0, 1, 2, Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(optimization)
        layout.addStretch(1)
        return page

    def _build_plot_panel(
        self, domain: XRayDomain, canvas: FigureCanvasQTAgg, tiles: int
    ) -> QFrame:
        """Create the projection panel: title, view choices, hint, notice, and the canvas.

        Parameters
        ----------
        domain : XRayDomain
            Domain that sets the largest number of plot columns and selects a sample-count field or
        a stored row count.
        canvas : FigureCanvasQTAgg
            Canvas of the projection figure.
        tiles : int
            Positive number of grid tiles: the projections and the legend.

        Returns
        -------
        QFrame
            Panel content.

        Notes
        -----
        The header holds the plot settings: the samples per projection (or the number of stored
        data points), the plot size, and the marker size. The plot size choice enlarges the plots
        without dropping a sample, and the marker size choice makes dense or sparse plots easier
        to read. The notice stands directly above the plots, because it states whether these
        plots show the current inputs. Revert Box beside it returns the bounds to those of the
        shown samples.
        """
        panel = QFrame()
        panel.setObjectName("plotPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        header = QHBoxLayout()
        header.addWidget(_label("Projections", name="pageTitle"))
        header.addStretch(1)
        if domain.sample_data is not None:
            self.data_points_label = _label(f"Data points: {domain.sample_data.number_rows:,}")
            self.data_points_label.setToolTip(
                "Stored data points. Each plot shows the points whose other coordinates lie "
                "inside the solution box."
            )
            header.addWidget(self.data_points_label)
        else:
            header.addWidget(_label("Samples per projection:"))
            count = domain.number_samples_per_plot
            self.samples_field = QLineEdit("" if count is None else str(count))
            self.samples_field.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            self.samples_field.setPlaceholderText("auto")
            self.samples_field.setFixedSize(76, _FIELD_HEIGHT)
            self.samples_field.setToolTip(
                "Set the samples of each projection. An empty field keeps the automatic count. "
                "A new count takes effect at the next plot update."
            )
            self._report_text(self.samples_field, self.samples_edited.emit)
            header.addWidget(self.samples_field)
        header.addSpacing(10)
        self.plot_size_box = QComboBox()
        for text, _ in PLOT_SIZES:
            self.plot_size_box.addItem(text)
        self.plot_size_box.setToolTip(
            "Fit panel keeps plots readable and scrolls when needed. Fit all shows every plot at "
            "once. 2 per row and 1 per row enlarge the plots."
        )
        self.marker_size_box = QComboBox()
        for text, _ in MARKER_SCALES:
            self.marker_size_box.addItem(text)
        self.marker_size_box.setCurrentIndex(1)
        self.marker_size_box.setToolTip("Draw the sample markers smaller or larger.")
        self.marker_size_box.currentIndexChanged.connect(
            lambda index: self.marker_scale_changed.emit(MARKER_SCALES[index][1])
        )
        header.addWidget(_label("Plot size:"))
        header.addWidget(self.plot_size_box)
        header.addSpacing(10)
        header.addWidget(_label("Markers:"))
        header.addWidget(self.marker_size_box)
        layout.addLayout(header)
        self.hint_label = _label("", name="muted", wrap=True)
        layout.addWidget(self.hint_label)
        notice = QHBoxLayout()
        notice.setSpacing(8)
        self.freshness_label = _label("No samples are shown.", wrap=True)
        notice.addWidget(self.freshness_label, 1)
        revert = QPushButton("Revert Box")
        revert.setToolTip(
            "Return the design space and the solution box to those of the shown samples."
        )
        revert.clicked.connect(self.revert_requested.emit)
        revert.hide()
        self.buttons["revert"] = revert
        notice.addWidget(revert)
        layout.addLayout(notice)
        self.show_freshness("No samples are shown.", "neutral")
        area = _ProjectionArea(
            canvas,
            tiles,
            min(domain.maximum_number_of_plots_per_row, tiles),
            self.grid_changed.emit,
        )
        self.plot_size_box.currentIndexChanged.connect(
            lambda index: area.set_rule(PLOT_SIZES[index][1])
        )
        layout.addWidget(area, 1)
        return panel

    def _build_command_row(self) -> QWidget:
        """Create the status field, the progress bar, and the commands.

        No explicit inputs.

        Returns
        -------
        QWidget
            Row content.

        Notes
        -----
        The status field is the only outcome signal, so the window opens no outcome dialog that
        waits for a click. It holds two lines, and its left border shows the severity: red for an
        error, orange for a warning, and gray otherwise. The progress bar keeps its space while it
        is hidden, so the row does not shift when a job starts. Update Plot is the primary
        command, so it has the accent color. Each button names its keyboard shortcut.
        """
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.status_field = _label("Ready.", rich=True, wrap=True)
        self.status_field.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status_field.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.status_field.setFixedHeight(2 * self.status_field.fontMetrics().lineSpacing() + 12)
        layout.addWidget(self.status_field, 1)
        self.show_status("Ready.", None)
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(170)
        self.progress_bar.setTextVisible(True)
        policy = self.progress_bar.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.progress_bar.setSizePolicy(policy)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        for name, text, tooltip in (
            (
                "update",
                "Update Plot (U)",
                "Evaluate the current inputs and redraw the projections.",
            ),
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
        """Show the complete save folder under the field.

        Parameters
        ----------
        path : str
            Parent folder of saved results.

        Returns
        -------
        None
            No return value.
        """
        self._save_folder_label.setText(f"New result folders are created in: {path}")
        self.save_path_field.setToolTip(f"Set the parent folder of saved results.\n{path}")

    def _show_hint(self) -> None:
        """Explain the projections and what a click on them does on the current tab.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The hint also states that samples are evidence and not a proof. A finite set of samples
        cannot show that every design inside the box is good.
        """
        noun = "point" if self._stored else "sample"
        if self.values_tab_active():
            text = (
                f"Click a point to inspect the nearest {noun}, or use Ctrl+arrow keys to move to "
                "a neighbor. The solution-box lines cannot be dragged while Inspect is open."
            )
        elif self._stored:
            text = (
                "Each plot shows the stored data points whose other variables lie inside the "
                "solution box. Points are evidence, not proof that every design in the box is "
                "good. Drag a dashed box edge to move that bound."
            )
        else:
            text = (
                "Each plot varies two variables over their design space; the other variables are "
                "sampled inside the solution box. Samples are evidence, not proof that every "
                "design in the box is good. Drag a dashed box edge to move that bound."
            )
        self.hint_label.setText(text)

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
        self._controls_enabled = enabled
        self.tabs.setEnabled(enabled)
        if self.samples_field is not None:
            self.samples_field.setEnabled(enabled)
        for name, button in self.buttons.items():
            if name == "cancel":
                button.setEnabled(not enabled)
            elif name == "discard_optimization":
                button.setEnabled(enabled and self._discard_available)
            elif name == "save":
                button.setEnabled(enabled and self._save_available)
            else:
                button.setEnabled(enabled)

    def show_status(self, text: str, color: str | None, *, rich: bool = False) -> None:
        """Show the outcome of the last operation.

        Parameters
        ----------
        text : str
            Full status text. Line breaks start new lines.
        color : str or None
            Text and border color, or None for the normal text color and a gray border.
        rich : bool, default=False
            True when ``text`` is Qt rich text, for example with rendered subscripts. False
            escapes it, so a message from an exception shows literally.

        Returns
        -------
        None
            No return value.
        """
        content = text if rich else html.escape(text)
        self.status_field.setText(content.replace("\n", "<br>"))
        border = _NEUTRAL_BORDER if color is None else color
        text_color = "" if color is None else f"color: {color};"
        self.status_field.setStyleSheet(
            "QLabel { background: #fafafa; border: 1px solid #d9dce0; "
            f"border-left: 4px solid {border}; border-radius: 3px; padding: 2px 8px; "
            f"{text_color} }}"
        )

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
            return
        elapsed = "" if seconds is None else f"  ({seconds:.0f} s)"
        if not total:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(completed)
            self.progress_bar.setFormat(f"{completed} of {total}{elapsed}")
        self.progress_bar.show()

    def show_freshness(self, text: str, state: str, *, revert: bool = False) -> None:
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

        Returns
        -------
        None
            No return value.
        """
        background, border, color = _NOTICE_COLORS[state]
        self.freshness_label.setText(text)
        self.freshness_label.setStyleSheet(
            f"QLabel {{ background: {background}; border: 1px solid {border}; "
            f"border-radius: 4px; color: {color}; padding: 5px 8px; font-weight: 600; }}"
        )
        self.buttons["revert"].setVisible(revert)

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
        so the user sees which bounds the plot does not describe.
        """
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

    def mark_invalid(self, field: QLineEdit | None) -> None:
        """Mark the field of a rejected edit, or remove the mark.

        Parameters
        ----------
        field : QLineEdit or None
            Field that held the rejected text, or None to remove the mark.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The red background stays until the next accepted edit, so the user can find the field
        that the error message names.
        """
        previous, self._invalid_field = self._invalid_field, field
        for item in (previous, field):
            if item is not None:
                self._paint_tone(item)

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
        self.response_field.setText(response)
        self.feasibility_field.setText(feasibility)
        self.projection_label.setText(projection)
        if classification_marker is None:
            self._class_icon.clear()
        else:
            self._class_icon.setPixmap(marker_icon(*classification_marker))
        self.classification_label.setText(f"<b>{html.escape(classification)}</b>")
        states = quantity_states or []
        for index, label in enumerate(self.quantity_state_labels):
            if index >= len(states):
                label.setText("")
                continue
            text, meets = states[index]
            color = _MUTED_COLOR if meets is None else _MEETS_COLOR if meets else ERROR_COLOR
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
        self.close()
        _RETIRED_WINDOWS.add(self)
        self.destroyed.connect(partial(_RETIRED_WINDOWS.discard, self))
        self.deleteLater()
        if QThread.currentThread().loopLevel() == 0:
            QCoreApplication.sendPostedEvents(self, QEvent.Type.DeferredDelete)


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
