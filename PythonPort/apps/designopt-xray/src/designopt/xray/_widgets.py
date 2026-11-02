# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Provide the Qt widgets that the Qt library does not offer: a range slider and a color swatch.

A range slider has two handles on one track, so it edits a lower and an upper value together.
The Qt library has only a single-value slider. The color swatch is a button that shows one color
and opens the color dialog of the operating system.
"""

from __future__ import annotations

from typing import override

from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPalette, QPen
from PySide6.QtWidgets import QColorDialog, QSizePolicy, QToolButton, QWidget

# All sizes are device-independent pixels.
_HORIZONTAL_MARGIN = 22.0
_TRACK_TOP = 10.0
_TRACK_HEIGHT = 5.0
_HANDLE_WIDTH = 11.0
_HANDLE_HEIGHT = 16.0
_TICK_LENGTH = 5.0
_MINIMUM_PIXELS_PER_TICK = 58.0


class RangeSlider(QWidget):
    """Edit one closed interval with two handles on a track that has numbered ticks.

    The track spans the limits. The band between the handles is the current interval. Pressing
    the mouse selects the nearer handle, and moving the mouse moves that handle. A handle stops
    at the limit on its side and at the other handle, so the lower value never exceeds the upper
    value. The values are floating-point numbers. The slider has no steps, because a step would
    round a bound.

    Parameters
    ----------
    lower_limit, upper_limit : float
        Finite track limits with ``lower_limit < upper_limit``.
    lower, upper : float
        Initial finite values inside the limits with ``lower <= upper``.
    parent : QWidget or None, default=None
        Qt parent widget.

    Notes
    -----
    A method call changes the values without a signal. Only a pointer gesture emits
    ``values_changed``. The owner can therefore show an accepted value without repeating the edit.
    """

    values_changed = Signal(float, float)

    def __init__(
        self,
        lower_limit: float,
        upper_limit: float,
        lower: float,
        upper: float,
        parent: QWidget | None = None,
    ) -> None:
        """Store the limits and values, and fix the slider height.

        The inputs are documented by the class, and the method returns None.
        """
        super().__init__(parent)
        self._limits = (float(lower_limit), float(upper_limit))
        self._values = (float(lower), float(upper))
        self._active_handle: int | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    @override
    def sizeHint(self) -> QSize:
        """Return the preferred slider size: track, ticks, and one line of tick labels.

        No explicit inputs.

        Returns
        -------
        QSize
            Preferred width and height in device-independent pixels.
        """
        return QSize(
            240, int(_TRACK_TOP + _TRACK_HEIGHT + _TICK_LENGTH) + self.fontMetrics().height() + 8
        )

    def values(self) -> tuple[float, float]:
        """Return the current lower and upper values.

        No explicit inputs.

        Returns
        -------
        tuple[float, float]
            Lower value and upper value, with lower not above upper.
        """
        return self._values

    def limits(self) -> tuple[float, float]:
        """Return the track limits.

        No explicit inputs.

        Returns
        -------
        tuple[float, float]
            Lower limit and upper limit.
        """
        return self._limits

    def set_state(self, limits: tuple[float, float], values: tuple[float, float]) -> None:
        """Show new limits and values without emitting ``values_changed``.

        Parameters
        ----------
        limits : tuple[float, float]
            Finite lower and upper track limits.
        values : tuple[float, float]
            Finite lower and upper values inside the limits.

        Returns
        -------
        None
            No return value.
        """
        new_limits = (float(limits[0]), float(limits[1]))
        new_values = (float(values[0]), float(values[1]))
        if new_limits != self._limits or new_values != self._values:
            self._limits, self._values = new_limits, new_values
            self.update()

    def _position_of(self, value: float) -> float:
        """Convert a value to a horizontal widget coordinate.

        Parameters
        ----------
        value : float
            Value inside the limits.

        Returns
        -------
        float
            Pixel coordinate on the track. Equal limits map to the track start.
        """
        lower, upper = self._limits
        span = upper - lower
        fraction = (value - lower) / span if span > 0 else 0.0
        return _HORIZONTAL_MARGIN + fraction * max(self.width() - 2 * _HORIZONTAL_MARGIN, 1.0)

    def _value_at(self, position: float) -> float:
        """Convert a horizontal widget coordinate to a value inside the limits.

        Parameters
        ----------
        position : float
            Pixel coordinate. A coordinate beyond the track gives the nearer limit.

        Returns
        -------
        float
            Value inside the limits.
        """
        lower, upper = self._limits
        length = max(self.width() - 2 * _HORIZONTAL_MARGIN, 1.0)
        fraction = min(max((position - _HORIZONTAL_MARGIN) / length, 0.0), 1.0)
        return lower + fraction * (upper - lower)

    @override
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Select the handle nearer to the pointer and move it to the pointer.

        Parameters
        ----------
        event : QMouseEvent
            Press event. Only the left button acts.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Two handles at one position have equal distances. The pointer side then selects the
        handle, because only the handle on that side can move toward the pointer.
        """
        if event.button() != Qt.MouseButton.LeftButton:
            return
        position = event.position().x()
        lower_distance = abs(position - self._position_of(self._values[0]))
        upper_distance = abs(position - self._position_of(self._values[1]))
        if lower_distance == upper_distance:
            self._active_handle = 0 if position < self._position_of(self._values[0]) else 1
        else:
            self._active_handle = 0 if lower_distance < upper_distance else 1
        self._move_active_handle(position)

    @override
    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Move the selected handle while the left button stays pressed.

        Parameters
        ----------
        event : QMouseEvent
            Move event that holds the pointer position.

        Returns
        -------
        None
            No return value.
        """
        if self._active_handle is not None:
            self._move_active_handle(event.position().x())

    @override
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Finish the handle movement.

        Parameters
        ----------
        event : QMouseEvent
            Release event, which holds no needed value.

        Returns
        -------
        None
            No return value.
        """
        self._active_handle = None

    def _move_active_handle(self, position: float) -> None:
        """Move the selected handle to a pointer coordinate and report changed values.

        Parameters
        ----------
        position : float
            Horizontal widget coordinate of the pointer.

        Returns
        -------
        None
            No return value.
        """
        lower, upper = self._values
        value = self._value_at(position)
        if self._active_handle == 0:
            lower = min(value, upper)
        else:
            upper = max(value, lower)
        if (lower, upper) != self._values:
            self._values = (lower, upper)
            self.update()
            self.values_changed.emit(lower, upper)

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the track, the band of the interval, the ticks, and the two handles.

        Parameters
        ----------
        event : QPaintEvent
            Paint event, which holds no needed value.

        Returns
        -------
        None
            No return value.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        text_color = palette.color(QPalette.ColorRole.WindowText)
        if not self.isEnabled():
            text_color = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText)
        left, right = self._position_of(self._limits[0]), self._position_of(self._limits[1])
        lower, upper = (self._position_of(value) for value in self._values)
        painter.setPen(QPen(QColor(150, 150, 150), 1.0))
        painter.setBrush(QColor(238, 238, 238))
        painter.drawRoundedRect(QRectF(left, _TRACK_TOP, right - left, _TRACK_HEIGHT), 2.0, 2.0)
        painter.setBrush(QColor(150, 150, 150) if self.isEnabled() else QColor(205, 205, 205))
        painter.drawRect(QRectF(lower, _TRACK_TOP, upper - lower, _TRACK_HEIGHT))

        tick_count = max(int((right - left) / _MINIMUM_PIXELS_PER_TICK), 1)
        locator = MaxNLocator(nbins=tick_count, steps=[1, 2, 2.5, 3, 5, 10])
        tick_top = _TRACK_TOP + _TRACK_HEIGHT + 1.0
        metrics = self.fontMetrics()
        for tick in locator.tick_values(*self._limits):
            # Rounding can place the tick at a limit just outside the track.
            margin = 1e-9 * (self._limits[1] - self._limits[0])
            if tick < self._limits[0] - margin or tick > self._limits[1] + margin:
                continue
            position = self._position_of(float(tick))
            painter.setPen(QPen(text_color, 1.0))
            painter.drawLine(
                QPointF(position, tick_top), QPointF(position, tick_top + _TICK_LENGTH)
            )
            label = f"{tick:.4g}"
            painter.drawText(
                QPointF(
                    position - metrics.horizontalAdvance(label) / 2.0,
                    tick_top + _TICK_LENGTH + metrics.ascent() + 1.0,
                ),
                label,
            )

        painter.setPen(QPen(QColor(90, 90, 90), 1.0))
        painter.setBrush(QColor(250, 250, 250))
        top = _TRACK_TOP + _TRACK_HEIGHT / 2.0 - _HANDLE_HEIGHT / 2.0
        for position in (lower, upper):
            painter.drawRoundedRect(
                QRectF(position - _HANDLE_WIDTH / 2.0, top, _HANDLE_WIDTH, _HANDLE_HEIGHT),
                2.0,
                2.0,
            )


class ColorSwatch(QToolButton):
    """Show one color on a button, and report a color that the user selects in a dialog.

    Parameters
    ----------
    color : tuple[float, float, float]
        Initial red, green, and blue components, each in the range 0 to 1.
    parent : QWidget or None, default=None
        Qt parent widget.

    Notes
    -----
    A method call changes the color without a signal. Only a dialog selection emits
    ``color_selected``, which carries the three components in the range 0 to 1.
    """

    color_selected = Signal(object)

    def __init__(self, color: tuple[float, float, float], parent: QWidget | None = None) -> None:
        """Show the initial color and open the dialog on a click.

        The inputs are documented by the class, and the method returns None.
        """
        super().__init__(parent)
        self.setFixedSize(38, 26)
        self._color = (0.0, 0.0, 0.0)
        self.set_color(color)
        self.clicked.connect(self._choose_color)

    def color(self) -> tuple[float, float, float]:
        """Return the shown color.

        No explicit inputs.

        Returns
        -------
        tuple[float, float, float]
            Red, green, and blue components in the range 0 to 1.
        """
        return self._color

    def set_color(self, color: tuple[float, float, float]) -> None:
        """Show a color without emitting ``color_selected``.

        Parameters
        ----------
        color : tuple[float, float, float]
            Red, green, and blue components in the range 0 to 1.

        Returns
        -------
        None
            No return value.
        """
        new_color = (float(color[0]), float(color[1]), float(color[2]))
        if new_color == self._color and self.styleSheet():
            return
        self._color = new_color
        name = QColor.fromRgbF(*self._color).name()
        self.setStyleSheet(
            f"QToolButton {{ background-color: {name}; "
            "border: 1px solid #777; border-radius: 3px; }"
        )

    def _choose_color(self) -> None:
        """Open the color dialog and report a valid selection.

        No explicit inputs.

        Returns
        -------
        None
            No return value. A canceled dialog changes nothing.
        """
        selected = QColorDialog.getColor(QColor.fromRgbF(*self._color), self, "Violation color")
        if selected.isValid():
            self.color_selected.emit((selected.redF(), selected.greenF(), selected.blueF()))
