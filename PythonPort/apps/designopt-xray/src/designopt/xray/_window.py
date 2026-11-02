# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Build the X-Ray window: configuration tabs, the projection panel, and the status row.

The window has three regions. Tabs on the left edit the design variables, the
system parameters, and the quantities of interest (QoIs). They also show the values of a selected
sample and hold the save controls. The right panel shows the Matplotlib canvas with the
projections. The lower row holds the status field, the command buttons, the notice about input
changes, and the sample count.

The window contains no model logic. A control reports an edit through a Qt signal, and the
controller in ``gui.py`` decides what the edit means. A signal is a named notification that calls
every connected function. The controller then writes the accepted values back through the methods
of this class.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from functools import partial
from typing import cast, override

from PySide6.QtCore import QCoreApplication, QEvent, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QResizeEvent, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

# isort: split
# Matplotlib selects the Qt library that is already imported, so this import follows PySide6.
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

from designopt.sso.xray import XRayDomain

from ._widgets import ColorSwatch, RangeSlider

__all__ = [
    "ERROR_COLOR",
    "WARNING_COLOR",
    "FigureCanvasQTAgg",
    "XRayWindow",
    "exact_text",
    "qt_application",
    "with_unit",
]

_FIELD_HEIGHT = 28
_STATUS_ROW_HEIGHT = 56
_RESIZE_DELAY_MILLISECONDS = 120
ERROR_COLOR = "#cc0000"
WARNING_COLOR = "#bf4000"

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


def _scrolling_page(content: QWidget) -> QScrollArea:
    """Wrap a tab page in a frameless scroll area.

    Parameters
    ----------
    content : QWidget
        Page content. A long list of records scrolls instead of overflowing the window.

    Returns
    -------
    QScrollArea
        Scroll area that shows the content.
    """
    area = QScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    return area


def _bound_field(text: str, *, tooltip: str, red: bool = False) -> QLineEdit:
    """Create one centered numeric text field.

    Parameters
    ----------
    text : str
        Initial text.
    tooltip : str
        Explanation shown when the pointer rests on the field.
    red : bool, default=False
        Whether the text is red. Red text marks a design-space bound.

    Returns
    -------
    QLineEdit
        New text field.
    """
    field = QLineEdit(text)
    field.setAlignment(Qt.AlignmentFlag.AlignCenter)
    field.setFixedHeight(_FIELD_HEIGHT)
    field.setToolTip(tooltip)
    if red:
        field.setStyleSheet("color: red;")
    return field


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
        group separately, and whether the evaluator owns its limits. Numeric values are not part
        of the signature, because the controls show them.
    """
    parameters = domain.parameters if _parameters_reach_model(domain) else ()
    return (
        tuple((item.display_name, item.unit, item.description) for item in domain.variables),
        tuple(
            (item.display_name, item.unit, item.description)
            for item in domain.quantities_of_interest
        ),
        tuple((item.display_name, item.unit, item.description) for item in parameters),
        hasattr(domain.evaluator, "evaluate"),
    )


class _ProjectionArea(QScrollArea):
    """Show the canvas at full width with square projection tiles, and scroll when it is too tall.

    The canvas width follows the panel width, and its height is the row count times the tile
    width. This class waits until the panel stops changing size before it resizes the canvas. A
    canvas resize requires a complete redraw, so resizing the window stays fluid.

    Parameters
    ----------
    canvas : FigureCanvasQTAgg
        Canvas of the projection figure.
    rows, columns : int
        Positive tile counts of the projection grid.
    """

    def __init__(self, canvas: FigureCanvasQTAgg, rows: int, columns: int) -> None:
        """Store the grid, show the canvas, and create the resize timer.

        The inputs are documented by the class, and the method returns None.
        """
        super().__init__()
        self._canvas = canvas
        self._rows, self._columns = rows, columns
        self._sized = False
        self.setWidget(canvas)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea { background: white; }")
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(_RESIZE_DELAY_MILLISECONDS)
        self._resize_timer.timeout.connect(self._fit_canvas)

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
        """Set the canvas size so that every tile is square.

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
        needs_scrollbar = width * self._rows / self._columns > height
        scrollbar_width = self.verticalScrollBar().sizeHint().width() if needs_scrollbar else 0
        canvas_width = max(width - scrollbar_width, 1)
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn
            if needs_scrollbar
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._canvas.setFixedSize(canvas_width, int(canvas_width * self._rows / self._columns))


class XRayWindow(QMainWindow):
    """Hold the controls of one X-Ray session and report the edits of the user.

    Parameters
    ----------
    domain : XRayDomain
        Domain whose records define the tabs.
    canvas : FigureCanvasQTAgg
        Canvas of the projection figure.
    rows, columns : int
        Positive tile counts of the projection grid.
    save_path : str
        Initial text of the save-path field.

    Attributes
    ----------
    tabs : QTabWidget
        Configuration tabs.
    values_page : QWidget
        Values from Plot page.
    space_fields, box_fields : list of tuple of QLineEdit
        Lower and upper design-space fields and solution-box fields, one pair per variable.
    sliders : list of RangeSlider
        Solution-box slider of each variable.
    parameter_fields : list of QLineEdit
        Value field of each constant parameter.
    limit_fields : list of tuple of QLineEdit
        Lower and upper limit fields, one pair per QoI.
    active_checkboxes : list of QCheckBox
        Activation checkbox of each QoI.
    color_swatches : list of ColorSwatch
        Violation color of each QoI.
    selected_fields : list of QLineEdit
        Read-only value fields: the design variables, then the QoIs.
    response_field, feasibility_field : QLineEdit
        Read-only response and physical feasibility fields of the selected sample.
    response_label : str
        Label of the response field: ``Model response:`` or ``Stored response:``.
    save_path_field : QLineEdit
        Parent folder of exports.
    buttons : dict of str to QPushButton
        Command buttons ``update``, ``optimize``, ``cancel``, ``save``, and
        ``discard_optimization``.
    status_field : QPlainTextEdit
        Read-only outcome of the last operation.
    freshness_label : QLabel
        Persistent notice about input changes since the last plot update.
    samples_field : QLineEdit or None
        Points per Figure field, or None with stored samples.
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
    closing = Signal()

    def __init__(
        self,
        domain: XRayDomain,
        canvas: FigureCanvasQTAgg,
        rows: int,
        columns: int,
        save_path: str,
    ) -> None:
        """Build the tabs, the projection panel, and the status row.

        The inputs are documented by the class, and the method returns None.
        """
        super().__init__()
        self.setWindowTitle("Solution Space Box X-Ray")
        self._retired = False
        self._domain = domain
        self.buttons: dict[str, QPushButton] = {}
        self.tabs = QTabWidget()
        self.samples_field: QLineEdit | None = None
        self.data_points_label: QLabel | None = None
        self._postprocessing = self._postprocessing_page(save_path)
        self.build_tabs()

        panel = QGroupBox("Solution Space")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(4, 4, 4, 4)
        panel_layout.addWidget(_ProjectionArea(canvas, rows, columns))

        central = QWidget()
        layout = QGridLayout(central)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(10)
        layout.setColumnStretch(0, 2)
        layout.setColumnStretch(1, 3)
        layout.setRowStretch(0, 1)
        layout.addWidget(self.tabs, 0, 0)
        layout.addWidget(panel, 0, 1)
        layout.addWidget(self._build_status_row(domain), 1, 0, 1, 2)
        self.setCentralWidget(central)

    def build_tabs(self) -> None:
        """Create all tab pages from the current domain records, replacing earlier pages.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        System Parameters appears only when constant parameters exist and a model receives them;
        see ``_parameters_reach_model``. The PostProcessing page holds no record, so it stays. New
        selected-value fields start without a value, because the old values belong to the old
        records. A retiring field reports nothing, because its index can name another record now.
        """
        domain = self._domain
        current = self.tabs.currentIndex()
        while self.tabs.count():
            page = cast(QWidget, self.tabs.widget(0))
            if page is not self._postprocessing:
                # Removing a page takes the focus from its field, which reports a finished edit.
                for field in page.findChildren(QLineEdit):
                    field.blockSignals(True)
                page.deleteLater()
            self.tabs.removeTab(0)
        self.tabs.addTab(_scrolling_page(self._design_page(domain)), "Design Variable")
        self.parameter_fields: list[QLineEdit] = []
        if _parameters_reach_model(domain):
            self.tabs.addTab(_scrolling_page(self._parameter_page(domain)), "System Parameters")
        self.tabs.addTab(_scrolling_page(self._quantity_page(domain)), "Quantities of Interest")
        self.values_page = _scrolling_page(self._values_page(domain))
        self.tabs.addTab(self.values_page, "Values from Plot")
        self.tabs.addTab(self._postprocessing, "PostProcessing")
        self.tabs.setCurrentIndex(max(current, 0))
        self._tab_signature = _tab_signature(domain)

    def _design_page(self, domain: XRayDomain) -> QWidget:
        """Create one panel per design variable with four bound fields and a range slider.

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
        The fields show, from left to right, space lower, box lower, box upper, and space upper.
        Red text marks the design-space bounds. The panel has no headings, because the order and
        the color identify the fields, and each tooltip states the role of its field.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self.space_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.box_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.sliders: list[RangeSlider] = []
        roles = {
            "space_lower": "Set the lowest explored value. Plot pairs span the design space.",
            "box_lower": "Set the lowest solution-box value. "
            "Other plot coordinates are sampled within this box.",
            "box_upper": "Set the highest solution-box value. "
            "Other plot coordinates are sampled within this box.",
            "space_upper": "Set the highest explored value. Plot pairs span the design space.",
        }
        for index, variable in enumerate(domain.variables):
            panel = QGroupBox(with_unit(variable.display_name, variable.unit))
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(6, 6, 6, 4)
            row = QHBoxLayout()
            description = variable.description
            space_lower = _bound_field(
                exact_text(variable.lower),
                tooltip=_tooltip(description, roles["space_lower"]),
                red=True,
            )
            box_lower = _bound_field(
                exact_text(variable.box_lower), tooltip=_tooltip(description, roles["box_lower"])
            )
            box_upper = _bound_field(
                exact_text(variable.box_upper), tooltip=_tooltip(description, roles["box_upper"])
            )
            space_upper = _bound_field(
                exact_text(variable.upper),
                tooltip=_tooltip(description, roles["space_upper"]),
                red=True,
            )
            for field in (space_lower, box_lower, box_upper, space_upper):
                row.addWidget(field)
            self._report_text(space_lower, partial(self.space_bound_edited.emit, index, 0))
            self._report_text(box_lower, partial(self.box_bound_edited.emit, index, 0))
            self._report_text(box_upper, partial(self.box_bound_edited.emit, index, 1))
            self._report_text(space_upper, partial(self.space_bound_edited.emit, index, 1))
            slider = RangeSlider(
                variable.lower, variable.upper, variable.box_lower, variable.box_upper
            )
            slider.setToolTip(
                _tooltip(
                    description,
                    "Set both solution-box bounds. "
                    "Other plot coordinates are sampled within this box.",
                )
            )
            slider.values_changed.connect(partial(self.box_interval_edited.emit, index))
            panel_layout.addLayout(row)
            panel_layout.addWidget(slider)
            layout.addWidget(panel)
            self.space_fields.append((space_lower, space_upper))
            self.box_fields.append((box_lower, box_upper))
            self.sliders.append(slider)
        layout.addStretch(1)
        return page

    def _parameter_page(self, domain: XRayDomain) -> QWidget:
        """Create one row per constant parameter: label, numeric value, and description.

        Parameters
        ----------
        domain : XRayDomain
            Domain that holds the parameter records.

        Returns
        -------
        QWidget
            Page content.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        panel = QGroupBox("Constant Design Parameters")
        grid = QGridLayout(panel)
        grid.setColumnStretch(2, 1)
        for index, parameter in enumerate(domain.parameters):
            grid.addWidget(
                QLabel(f"{with_unit(parameter.display_name, parameter.unit)} :"), index, 0
            )
            field = _bound_field(
                exact_text(parameter.value),
                tooltip="Set the constant value that every model call receives.",
            )
            field.setFixedWidth(110)
            self._report_text(field, partial(self.parameter_edited.emit, index))
            grid.addWidget(field, index, 1)
            comment = QLineEdit(parameter.description or "")
            comment.setReadOnly(True)
            comment.setFixedHeight(_FIELD_HEIGHT)
            grid.addWidget(comment, index, 2)
            self.parameter_fields.append(field)
        layout.addWidget(panel)
        layout.addStretch(1)
        return page

    def _quantity_page(self, domain: XRayDomain) -> QWidget:
        """Create one panel per QoI: active checkbox, two limits, and a violation color.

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
        so the limit fields are then disabled. Activation and color stay editable for every model.
        A color changes the display only, and it does not change which designs are good.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self.limit_fields: list[tuple[QLineEdit, QLineEdit]] = []
        self.active_checkboxes: list[QCheckBox] = []
        self.color_swatches: list[ColorSwatch] = []
        owns_limits = hasattr(domain.evaluator, "evaluate")
        for index, quantity in enumerate(domain.quantities_of_interest):
            description = quantity.description
            panel = QGroupBox(with_unit(quantity.display_name, quantity.unit))
            grid = QGridLayout(panel)
            grid.setColumnStretch(1, 1)
            grid.setColumnStretch(2, 1)
            for column, heading in enumerate(("Active", "Lower Bound", "Upper Bound", "Colour")):
                label = QLabel(heading)
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                grid.addWidget(label, 0, column)
            checkbox = QCheckBox()
            checkbox.setChecked(quantity.active)
            checkbox.setToolTip(
                _tooltip(
                    description,
                    "Apply this declared requirement. Physical feasibility requirements and "
                    "model rejection (+Inf deficit) stay active.",
                )
            )
            checkbox.toggled.connect(partial(self.active_toggled.emit, index))
            grid.addWidget(checkbox, 1, 0, alignment=Qt.AlignmentFlag.AlignCenter)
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
                field = _bound_field(exact_text(value), tooltip=_tooltip(description, tooltip))
                field.setEnabled(not owns_limits)
                self._report_text(field, partial(self.limit_edited.emit, index, bound))
                grid.addWidget(field, 1, 1 + bound)
                fields.append(field)
            swatch = ColorSwatch(quantity.violation_color)
            swatch.setToolTip(
                _tooltip(
                    description,
                    "Choose the display color for violation of this requirement. "
                    "This color does not change which designs are good.",
                )
            )
            swatch.color_selected.connect(partial(self.color_edited.emit, index))
            grid.addWidget(swatch, 1, 3)
            layout.addWidget(panel)
            self.limit_fields.append((fields[0], fields[1]))
            self.active_checkboxes.append(checkbox)
            self.color_swatches.append(swatch)
        layout.addStretch(1)
        return page

    def _values_page(self, domain: XRayDomain) -> QWidget:
        """Create read-only fields for the values of a selected sample.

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
        Clicking a projection selects a sample only while this page is active. Read-only fields
        still allow the user to copy their values. Separate fields show model response and physical
        feasibility, so a model rejection is not read as a requirement violation, and a physically
        infeasible sample is not read as a bad one.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        panel = QGroupBox("Selected Values from Plot")
        form = QFormLayout(panel)
        self._values_form = form
        self.selected_fields: list[QLineEdit] = []

        def read_only_row(label: str, text: str) -> QLineEdit:
            """Add one label and one read-only field to the form.

            Parameters
            ----------
            label : str
                Label text.
            text : str
                Initial field text.

            Returns
            -------
            QLineEdit
                New read-only field.
            """
            field = QLineEdit(text)
            field.setReadOnly(True)
            field.setFixedHeight(_FIELD_HEIGHT)
            form.addRow(label, field)
            return field

        labels = [with_unit(item.display_name, item.unit) for item in domain.variables]
        labels += [
            with_unit(item.display_name, item.unit) for item in domain.quantities_of_interest
        ]
        for label in labels:
            self.selected_fields.append(read_only_row(f"{label} :", "N/A"))
        response_label = "Stored response:" if domain.sample_data is not None else "Model response:"
        self.response_label = response_label
        self.response_field = read_only_row(response_label, "unavailable")
        self.feasibility_field = read_only_row("Physical feasibility:", "unavailable")
        layout.addWidget(panel)
        layout.addStretch(1)
        return page

    def _postprocessing_page(self, save_path: str) -> QWidget:
        """Create the save-path field and the save and discard buttons.

        Parameters
        ----------
        save_path : str
            Initial text of the save-path field.

        Returns
        -------
        QWidget
            Page content.

        Notes
        -----
        Discard Optimization Result removes the optimization result and its input record, so a
        later save holds no optimization result. It keeps the box, the samples, and their
        evaluation. Use it after "optimize, then refine", when the edited box is no longer the
        optimized box.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame_layout = QHBoxLayout(frame)
        frame_layout.addWidget(QLabel("Save Path:"))
        self.save_path_field = QLineEdit(save_path)
        self.save_path_field.setFixedHeight(_FIELD_HEIGHT)
        self.save_path_field.setToolTip("Set the parent folder of saved results.")
        self._report_text(self.save_path_field, self.save_path_edited.emit)
        frame_layout.addWidget(self.save_path_field)
        layout.addWidget(frame)
        row = QHBoxLayout()
        save = QPushButton("Save Figure and Data")
        save.setToolTip(
            "Write the figures, the results table, and the numeric archive to a new folder."
        )
        discard = QPushButton("Discard Optimization Result")
        discard.setToolTip(
            "Remove the optimization result and its input record. A later save then holds no "
            "optimization result. The box, the samples, and their evaluation stay."
        )
        self.buttons["save"] = save
        self.buttons["discard_optimization"] = discard
        row.addStretch(1)
        row.addWidget(save)
        row.addWidget(discard)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        return page

    def _build_status_row(self, domain: XRayDomain) -> QWidget:
        """Create the status field, the buttons, the notice, and the sample count.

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
        waits for a click. Stored rows set the points of each plot, so with them a read-only label
        states the number of rows instead of an editable count.
        """
        row = QWidget()
        row.setFixedHeight(_STATUS_ROW_HEIGHT)
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.status_field = QPlainTextEdit("Ready.")
        self.status_field.setReadOnly(True)
        self.status_field.setTabChangesFocus(True)
        layout.addWidget(self.status_field, 3)
        for name, text, width in (
            ("update", "Update Plot", 170),
            ("optimize", "Optimize", 170),
            ("cancel", "Cancel", 80),
        ):
            button = QPushButton(text)
            button.setFixedWidth(width)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
            layout.addWidget(button)
            self.buttons[name] = button
        self.buttons["cancel"].setEnabled(False)
        self.buttons["cancel"].setToolTip("Request that the running background job stops.")
        self.freshness_label = QLabel("No samples are shown.")
        self.freshness_label.setWordWrap(True)
        font = self.freshness_label.font()
        font.setBold(True)
        self.freshness_label.setFont(font)
        layout.addWidget(self.freshness_label, 3)
        if domain.sample_data is not None:
            self.data_points_label = QLabel(f"Data points: {domain.sample_data.number_rows}")
            self.data_points_label.setFont(font)
            layout.addWidget(self.data_points_label)
        else:
            label = QLabel("Points per Figure:")
            label.setFont(font)
            layout.addWidget(label)
            count = domain.number_samples_per_plot
            self.samples_field = QLineEdit("" if count is None else str(count))
            self.samples_field.setFixedSize(60, _FIELD_HEIGHT)
            self.samples_field.setToolTip(
                "Set the samples of each projection. An empty field keeps the automatic count."
            )
            self._report_text(self.samples_field, self.samples_edited.emit)
            layout.addWidget(self.samples_field)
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
        """Return whether the Values from Plot tab is the current tab.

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
            False applies the opposite state.

        Returns
        -------
        None
            No return value.
        """
        self.tabs.setEnabled(enabled)
        if self.samples_field is not None:
            self.samples_field.setEnabled(enabled)
        for name, button in self.buttons.items():
            button.setEnabled(not enabled if name == "cancel" else enabled)

    def show_status(self, text: str, color: str | None) -> None:
        """Show the outcome of the last operation.

        Parameters
        ----------
        text : str
            Full status text.
        color : str or None
            Text color, or None for the normal text color of the window.

        Returns
        -------
        None
            No return value.
        """
        self.status_field.setPlainText(text)
        self.status_field.setStyleSheet("" if color is None else f"color: {color};")

    def show_freshness(self, text: str, *, changed: bool) -> None:
        """Show the persistent notice about input changes.

        Parameters
        ----------
        text : str
            Notice text.
        changed : bool
            True shows the notice in dark orange.

        Returns
        -------
        None
            No return value.
        """
        self.freshness_label.setText(text)
        self.freshness_label.setStyleSheet(f"color: {WARNING_COLOR};" if changed else "")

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
            self.color_swatches[index].set_color(quantity.violation_color)
        if self.samples_field is not None:
            count = domain.number_samples_per_plot
            _show_text(self.samples_field, "" if count is None else str(count))
        if self.data_points_label is not None and domain.sample_data is not None:
            self.data_points_label.setText(f"Data points: {domain.sample_data.number_rows}")

    def show_selection(
        self, values: list[str], response: str, feasibility: str, dimensionless: bool = False
    ) -> None:
        """Show the values of a selected sample.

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

        Returns
        -------
        None
            No return value.
        """
        offset = len(self._domain.variables)
        for field, quantity in zip(
            self.selected_fields[offset:], self._domain.quantities_of_interest, strict=False
        ):
            label = cast(QLabel, self._values_form.labelForField(field))
            unit = "" if dimensionless else quantity.unit
            label.setText(f"{with_unit(quantity.display_name, unit)} :")
        for index, field in enumerate(self.selected_fields):
            field.setText(values[index] if index < len(values) else "N/A")
        self.response_field.setText(response)
        self.feasibility_field.setText(feasibility)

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
    """
    if field.text() != text:
        field.setText(text)
