# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Qt widgets and icons that the X-Ray window needs and the Qt library does not offer.

The module holds a range slider, a color swatch, a legend strip, focus marks, a row that wraps
its controls, and small icons of plot marks. It also holds the tick rules that the sliders and
the projection axes share, so one value has one tick text everywhere.

A range slider has two handles on one track, so it edits a lower and an upper value together.
Qt has only a single-value slider.

Keyboard focus marks. Every focusable control shows the same mark: a ring in one focus color.
The Fusion style marks the focus of a field, a combo box, a check box, or a tab bar only with a
thin light line, or not at all. A uniform ring shows a keyboard user where the next key press
goes.

Wrapping. A line of fixed controls sets a minimum width for the whole window. A wrapping row
moves its trailing group of controls to a second line when the panel is too narrow, so the row
needs only the width of its wider group.
"""

from __future__ import annotations

from functools import lru_cache
from math import ceil
from typing import cast, override

import numpy as np
from matplotlib.path import Path
from matplotlib.ticker import EngFormatter, Formatter, MaxNLocator
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFocusEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QColorDialog,
    QFocusFrame,
    QHBoxLayout,
    QLabel,
    QProxyStyle,
    QSizePolicy,
    QStyle,
    QStyleHintReturn,
    QStyleOption,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# All sizes are device-independent pixels.
_HORIZONTAL_MARGIN = 22.0
# The track starts low enough that the focus ring around a handle stays inside the widget.
_TRACK_TOP = 16.0
_TRACK_HEIGHT = 6.0
_HANDLE_WIDTH = 20.0
_HANDLE_HEIGHT = 28.0
_TICK_LENGTH = 5.0
# Gap in pixels between a tick mark and its label. It keeps the focus ring around a handle clear of
# the label below it.
_TICK_LABEL_GAP = 9.0
# Keyboard focus color of every control: the ring of FocusRing, the mark of TabFocusMark, and the
# ring around a slider handle. It has a contrast of about 6:1 against white.
FOCUS_COLOR = "#1f5fbf"
# Gap in pixels between a focused control and its focus ring, and the ring width.
_FOCUS_GAP = 2.0
_FOCUS_WIDTH = 2.0
_MINIMUM_PIXELS_PER_TICK = 58.0
_TICK_STEPS = (1.0, 2.0, 2.5, 5.0, 10.0)
# An arrow key moves a handle by this fraction of the track; Page Up and Page Down move ten times
# as far.
_KEY_STEP = 0.01
# Values at or above this magnitude use prefixes such as k and M instead of a power-of-ten factor.
_PREFIX_MAGNITUDE = 1e4
# Largest number of tick intervals on a slider or a projection axis. Four round intervals keep the
# labels of a small projection apart, and one count gives a slider and its axis the same ticks.
TICK_INTERVALS = 4


def tick_formatter(lower: float, upper: float) -> Formatter | None:
    """Return the tick formatter that the sliders and the projections share for one interval.

    Parameters
    ----------
    lower, upper : float
        Finite interval limits.

    Returns
    -------
    matplotlib.ticker.Formatter or None
        An engineering formatter when the larger magnitude is at least 10,000: it writes 250000
        as ``250k`` and 1000000 as ``1M``. None keeps the default formatter of the caller.

    Notes
    -----
    Without a prefix, Matplotlib writes large values with one shared power-of-ten factor, such as
    x10^6, beside the axis. On a small projection, that factor collides with the axis label. An
    International System of Units (SI) prefix keeps the scale inside every tick label. Small values
    keep the default format, because the prefix ``m`` (milli) could be read as the unit metre.
    """
    if max(abs(lower), abs(upper)) >= _PREFIX_MAGNITUDE:
        return EngFormatter(sep="")
    return None


# The ticks depend only on the three inputs, and each slider repaint and each projection axis
# asks for them again, so the results of the recent inputs are kept.
@lru_cache(maxsize=1024)
def tick_values(lower: float, upper: float, count: int) -> tuple[float, ...]:
    """Return round tick values, with both limits included when a round step allows it.

    The function tries the interval counts from ``count`` down to 1 and keeps the first set of
    round ticks that starts and ends at the limits, because a tick at each end shows the full range.
    Limits that no round step reaches keep the ticks of ``count`` intervals. The results of the
    1,024 most recent inputs are cached.

    Parameters
    ----------
    lower, upper : float
        Finite track limits with ``lower < upper``.
    count : int
        Largest number of tick intervals that fit the track, at least 1.

    Returns
    -------
    tuple of float
        Tick values inside the limits, in increasing order. The tuple is shared by later calls
        with equal inputs, so it is immutable.
    """
    tolerance = 1e-9 * (upper - lower)

    def inside(intervals: int) -> tuple[float, ...]:
        """Return the round ticks of one interval count inside the limits, up to rounding."""
        ticks = MaxNLocator(nbins=intervals, steps=list(_TICK_STEPS)).tick_values(lower, upper)
        return tuple(
            float(tick) for tick in ticks if lower - tolerance <= tick <= upper + tolerance
        )

    for intervals in range(count, 0, -1):
        ticks = inside(intervals)
        if ticks and abs(ticks[0] - lower) <= tolerance and abs(ticks[-1] - upper) <= tolerance:
            return ticks
    return inside(count)


def marker_icon(
    path: Path, color: str, filled: bool, size: int = 16, width: int | None = None
) -> QPixmap:
    """Draw one Matplotlib marker shape as a small icon, for labels outside the plots.

    The icon uses the path of the drawn marker, so a label shows the same shape as the plot. Shape,
    not only color, then separates the classes for a reader who cannot separate the colors.

    Parameters
    ----------
    path : matplotlib.path.Path
        Marker outline in marker units, centered on the origin, as a scatter collection holds it.
    color : str
        Qt color name of the marker.
    filled : bool
        True fills the outline, as for a dot. False strokes it, as for a cross.
    size : int, default=16
        Icon height in pixels, and the width when ``width`` is None.
    width : int or None, default=None
        Icon width in pixels. A wider icon centers the marker, so marker and line icons of one
        legend share one width.

    Returns
    -------
    QPixmap
        Transparent icon with the marker centered and scaled to fit.
    """
    pixmap = QPixmap(size if width is None else width, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    extent = max(float(np.abs(path.vertices).max(initial=0.0)), 1e-9)
    scale = (size / 2.0 - 2.0) / extent
    outline = QPainterPath()
    for vertices, code in path.iter_segments(simplify=False, curves=False):
        x, y = float(vertices[-2]) * scale, -float(vertices[-1]) * scale
        if code == Path.MOVETO:
            outline.moveTo(x, y)
        elif code == Path.CLOSEPOLY:
            outline.closeSubpath()
        else:
            outline.lineTo(x, y)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(pixmap.width() / 2.0, size / 2.0)
    painter.setPen(QPen(QColor(color), 2.4))
    painter.setBrush(QColor(color) if filled else Qt.BrushStyle.NoBrush)
    painter.drawPath(outline)
    painter.end()
    return pixmap


def line_icon(
    color: str, width: float, *, dashed: bool, gap: str | None = None, size: QSize | None = None
) -> QPixmap:
    """Draw a short line sample as an icon, for legend entries of lines.

    Parameters
    ----------
    color : str
        Qt color name of the line.
    width : float
        Line width in points.
    dashed : bool
        True draws dashes, as for the current solution box.
    gap : str or None, default=None
        Qt color name of the gaps between dashes. None gives transparent gaps.
    size : QSize or None, default=None
        Icon size in pixels. None gives 22 by 16 pixels.

    Returns
    -------
    QPixmap
        Transparent icon with a horizontal line through its middle.
    """
    size = QSize(22, 16) if size is None else size
    pixmap = QPixmap(size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pixels = max(width * 96.0 / 72.0, 1.0)
    middle = size.height() / 2.0
    if gap is not None:
        painter.setPen(QPen(QColor(gap), pixels))
        painter.drawLine(QPointF(1.0, middle), QPointF(size.width() - 1.0, middle))
    pen = QPen(QColor(color), pixels)
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
    painter.setPen(pen)
    painter.drawLine(QPointF(1.0, middle), QPointF(size.width() - 1.0, middle))
    painter.end()
    return pixmap


def patch_icon(face: str, edge: str, size: QSize | None = None, hatch: str = "") -> QPixmap:
    """Draw a filled rectangle as an icon, for legend entries of areas.

    Parameters
    ----------
    face, edge : str
        Qt color names of the fill, and of the border and the hatch.
    size : QSize or None, default=None
        Icon size in pixels. None gives 22 by 16 pixels.
    hatch : str, default=""
        Matplotlib hatch of the area, such as ``"////"`` or ``"...."``. Its first character
        selects the nearest Qt brush pattern. The empty text draws no hatch.

    Returns
    -------
    QPixmap
        Transparent icon with a rectangle in its middle, hatched like the area it explains.
    """
    size = QSize(22, 16) if size is None else size
    pixmap = QPixmap(size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setPen(QPen(QColor(edge), 1.0))
    painter.setBrush(QColor(face))
    rectangle = QRectF(2.5, 4.5, size.width() - 5.0, size.height() - 9.0)
    painter.drawRect(rectangle)
    pattern = _HATCH_PATTERNS.get(hatch[:1])
    if pattern is not None:
        painter.setBrush(QBrush(QColor(edge), pattern))
        painter.drawRect(rectangle)
    painter.end()
    return pixmap


# Qt brush pattern nearest to the first character of a Matplotlib hatch, for legend icons.
_HATCH_PATTERNS = {
    "/": Qt.BrushStyle.BDiagPattern,
    "\\": Qt.BrushStyle.FDiagPattern,
    ".": Qt.BrushStyle.Dense6Pattern,
    "|": Qt.BrushStyle.VerPattern,
    "-": Qt.BrushStyle.HorPattern,
    "+": Qt.BrushStyle.CrossPattern,
    "x": Qt.BrushStyle.DiagCrossPattern,
}


class LegendStrip(QWidget):
    """Legend entries, each an icon and a text, in rows of related entries.

    Each group of entries, such as the sample classes or the box marks, starts a new row. Its
    entries flow from left to right and wrap to a further row only when the strip is too narrow;
    a wrapped group spreads its entries evenly over its rows. The strip uses the window font and
    the icons of the other pages, so a class marker looks the same everywhere.

    Parameters
    ----------
    parent : QWidget or None, default=None
        Qt parent widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the empty, hidden strip."""
        super().__init__(parent)
        self._groups: list[list[QWidget]] = []
        self._lines: list[list[QWidget]] = []
        self._rows = QVBoxLayout(self)
        self._rows.setContentsMargins(4, 2, 4, 2)
        self._rows.setSpacing(1)
        self._spacing = 22
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.hide()

    def set_entries(self, entries: list[tuple[QPixmap, str, int]]) -> None:
        """Show new entries in place of the earlier ones.

        Parameters
        ----------
        entries : list of tuple[QPixmap, str, int]
            Icon, plain text, and group number of each entry, in legend order. Consecutive entries
            with one group number share rows. An empty list hides the strip.

        Notes
        -----
        Qt deletes a replaced entry only when control returns to its event loop. The entry is
        hidden at once, so it never shows on top of the new entries, also for a caller that
        processes events without returning to the event loop.
        """
        for old_group in self._groups:
            for old_item in old_group:
                old_item.hide()
                old_item.deleteLater()
        self._groups = []
        current: int | None = None
        for icon, text, group in entries:
            item = QWidget(self)
            row = QHBoxLayout(item)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            picture = QLabel(item)
            picture.setPixmap(icon)
            label = QLabel(text, item)
            label.setTextFormat(Qt.TextFormat.PlainText)
            row.addWidget(picture)
            row.addWidget(label)
            if group != current:
                self._groups.append([])
                current = group
            self._groups[-1].append(item)
        self._lines = []
        self.setVisible(bool(self._groups))
        self._reflow()

    def entry_texts(self) -> list[str]:
        """Return the texts of the shown entries, in legend order."""
        texts = []
        for group in self._groups:
            for item in group:
                labels = item.findChildren(QLabel)
                texts.append(labels[-1].text() if labels else "")
        return texts

    @override
    def resizeEvent(self, event: QResizeEvent) -> None:
        """Flow the entries again for the new width."""
        super().resizeEvent(event)
        self._reflow()

    def _reflow(self) -> None:
        """Break each group into rows that fit the width, and rebuild the rows when they change."""
        margins = self._rows.contentsMargins()
        room = max(self.width() - margins.left() - margins.right(), 1)
        lines: list[list[QWidget]] = []

        def width_of(line: list[QWidget]) -> int:
            """Return the width in pixels of one row of entries, with the spacing between them."""
            return sum(item.sizeHint().width() for item in line) + self._spacing * (len(line) - 1)

        for group in self._groups:
            group_lines: list[list[QWidget]] = []
            line: list[QWidget] = []
            for item in group:
                if line and width_of([*line, item]) > room:
                    group_lines.append(line)
                    line = []
                line.append(item)
            if line:
                group_lines.append(line)
            if len(group_lines) > 1:
                # Balance the rows of a wrapped group, so no entry stands alone on a row.
                count = ceil(len(group) / len(group_lines))
                balanced = [group[start : start + count] for start in range(0, len(group), count)]
                if len(balanced) == len(group_lines) and all(
                    width_of(row) <= room for row in balanced
                ):
                    group_lines = balanced
            lines.extend(group_lines)
        if lines == self._lines:
            return
        self._lines = lines
        while self._rows.count():
            layout_item = self._rows.takeAt(0)
            old = None if layout_item is None else layout_item.layout()
            if old is not None:
                while old.count():
                    old.takeAt(0)
                old.deleteLater()
        for line in lines:
            row = QHBoxLayout()
            row.setSpacing(self._spacing)
            for item in line:
                row.addWidget(item)
            row.addStretch(1)
            self._rows.addLayout(row)


class RangeSlider(QWidget):
    """Edit one closed interval with two handles on a track that has numbered ticks.

    The track spans the limits, and the band between the handles is the interval. A mouse press
    selects the nearer handle, and moving the mouse moves it. A handle stops at the limit on its
    side and at the other handle, so the lower value never exceeds the upper value. The values are
    continuous: a step would round a bound.

    The keyboard also moves the handles. Tab moves the focus from the lower handle to the upper
    handle before it leaves the slider, and Shift+Tab moves it back. The arrow keys move the
    focused handle by one hundredth of the track, Page Up and Page Down by one tenth, and Home and
    End move it to the limit on its side.

    Only a pointer gesture or a key press emits ``values_changed(lower, upper)``. A method call
    changes the values without a signal, so the owner can show an accepted value without repeating
    the edit.

    Parameters
    ----------
    lower_limit, upper_limit : float
        Finite track limits with ``lower_limit < upper_limit``.
    lower, upper : float
        Initial finite values inside the limits with ``lower <= upper``.
    accent : str, default="#1f5fbf"
        Qt color name of the band and of the handle borders. The window passes the color of the
        draggable box lines, so the slider and the projections show the solution box in one color.
        A disabled slider draws them in gray.
    parent : QWidget or None, default=None
        Qt parent widget.
    """

    values_changed = Signal(float, float)

    def __init__(
        self,
        lower_limit: float,
        upper_limit: float,
        lower: float,
        upper: float,
        accent: str = "#1f5fbf",
        parent: QWidget | None = None,
    ) -> None:
        """Store the limits, the values, and the accent color, and fix the slider height."""
        super().__init__(parent)
        self._limits = (float(lower_limit), float(upper_limit))
        self._values = (float(lower), float(upper))
        self._accent = QColor(accent)
        self._active_handle: int | None = None
        # The handle that the keyboard moves: 0 for the lower handle, 1 for the upper handle.
        self._focus_handle = 0
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    @override
    def sizeHint(self) -> QSize:
        """Return the preferred size: the track, the ticks, and one line of tick labels."""
        return QSize(
            240,
            int(_TRACK_TOP + _TRACK_HEIGHT + _TICK_LENGTH + _TICK_LABEL_GAP)
            + self.fontMetrics().height()
            + 6,
        )

    def values(self) -> tuple[float, float]:
        """Return the lower and the upper value."""
        return self._values

    def limits(self) -> tuple[float, float]:
        """Return the lower and the upper track limit."""
        return self._limits

    def set_state(self, limits: tuple[float, float], values: tuple[float, float]) -> None:
        """Show new limits and values without emitting ``values_changed``.

        Parameters
        ----------
        limits : tuple[float, float]
            Finite lower and upper track limits.
        values : tuple[float, float]
            Finite lower and upper values inside the limits.
        """
        new_limits = (float(limits[0]), float(limits[1]))
        new_values = (float(values[0]), float(values[1]))
        if new_limits != self._limits or new_values != self._values:
            self._limits, self._values = new_limits, new_values
            self.update()

    def _position_of(self, value: float) -> float:
        """Return the horizontal widget coordinate of a value; equal limits give the track start."""
        lower, upper = self._limits
        span = upper - lower
        fraction = (value - lower) / span if span > 0 else 0.0
        return _HORIZONTAL_MARGIN + fraction * max(self.width() - 2 * _HORIZONTAL_MARGIN, 1.0)

    def _value_at(self, position: float) -> float:
        """Return the value at a horizontal widget coordinate, clipped to the limits."""
        lower, upper = self._limits
        length = max(self.width() - 2 * _HORIZONTAL_MARGIN, 1.0)
        fraction = min(max((position - _HORIZONTAL_MARGIN) / length, 0.0), 1.0)
        return lower + fraction * (upper - lower)

    @override
    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Select the handle nearer to the pointer and move it there; only the left button acts.

        Two handles at one position have equal distances. The pointer side then selects the handle,
        because only the handle on that side can move toward the pointer.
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
        self._focus_handle = self._active_handle
        self._move_active_handle(position)

    @override
    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Move the selected handle while the left button stays pressed."""
        if self._active_handle is not None:
            self._move_active_handle(event.position().x())

    @override
    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Finish the handle movement."""
        self._active_handle = None

    def _move_active_handle(self, position: float) -> None:
        """Move the selected handle to a pointer coordinate."""
        if self._active_handle is not None:
            self._set_handle(self._active_handle, self._value_at(position))

    def _set_handle(self, handle: int, value: float) -> None:
        """Move one handle, stop it at its limit and at the other handle, and emit a change.

        Parameters
        ----------
        handle : int
            0 for the lower handle, 1 for the upper handle.
        value : float
            Proposed value.
        """
        lower, upper = self._values
        if handle == 0:
            lower = min(max(value, self._limits[0]), upper)
        else:
            upper = max(min(value, self._limits[1]), lower)
        if (lower, upper) != self._values:
            self._values = (lower, upper)
            self.update()
            self.values_changed.emit(lower, upper)

    @override
    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Move the focused handle with the arrow, page, Home, and End keys; pass other keys on."""
        key = event.keyCombination().key()
        span = self._limits[1] - self._limits[0]
        steps = {
            Qt.Key.Key_Left: -_KEY_STEP,
            Qt.Key.Key_Down: -_KEY_STEP,
            Qt.Key.Key_Right: _KEY_STEP,
            Qt.Key.Key_Up: _KEY_STEP,
            Qt.Key.Key_PageDown: -10 * _KEY_STEP,
            Qt.Key.Key_PageUp: 10 * _KEY_STEP,
        }
        if key in steps:
            value = self._values[self._focus_handle] + steps[key] * span
            self._set_handle(self._focus_handle, value)
        elif key == Qt.Key.Key_Home:
            self._set_handle(self._focus_handle, self._limits[0])
        elif key == Qt.Key.Key_End:
            self._set_handle(self._focus_handle, self._limits[1])
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    @override
    def focusNextPrevChild(self, next: bool) -> bool:
        """Give each handle its own Tab stop before the focus leaves the slider.

        Parameters
        ----------
        next : bool
            True for Tab, False for Shift+Tab.

        Returns
        -------
        bool
            True when the focus moved: to the other handle, or, through the base method, to another
            control.
        """
        if next and self._focus_handle == 0:
            self._focus_handle = 1
        elif not next and self._focus_handle == 1:
            self._focus_handle = 0
        else:
            return super().focusNextPrevChild(next)
        self.update()
        return True

    @override
    def focusInEvent(self, event: QFocusEvent) -> None:
        """Focus the lower handle after Tab and the upper handle after Shift+Tab."""
        if event.reason() == Qt.FocusReason.TabFocusReason:
            self._focus_handle = 0
        elif event.reason() == Qt.FocusReason.BacktabFocusReason:
            self._focus_handle = 1
        super().focusInEvent(event)
        self.update()

    @override
    def focusOutEvent(self, event: QFocusEvent) -> None:
        """Draw the handles again without the focus ring."""
        super().focusOutEvent(event)
        self.update()

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the track, the band of the interval, the ticks, and the two handles.

        The tick texts use the formatter of the projections, so a bound reads the same on the slider
        and on the axis.
        """
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        enabled = self.isEnabled()
        text_color = self.palette().color(
            QPalette.ColorGroup.Normal if enabled else QPalette.ColorGroup.Disabled,
            QPalette.ColorRole.WindowText,
        )
        accent = QColor(self._accent) if enabled else QColor(185, 185, 185)
        left, right = self._position_of(self._limits[0]), self._position_of(self._limits[1])
        lower, upper = (self._position_of(value) for value in self._values)
        painter.setPen(QPen(QColor(170, 170, 170), 1.0))
        painter.setBrush(QColor(236, 236, 236))
        painter.drawRoundedRect(QRectF(left, _TRACK_TOP, right - left, _TRACK_HEIGHT), 3.0, 3.0)
        band = QColor(accent)
        band.setAlphaF(0.6)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(band)
        painter.drawRect(QRectF(lower, _TRACK_TOP, upper - lower, _TRACK_HEIGHT))

        tick_count = min(max(int((right - left) / _MINIMUM_PIXELS_PER_TICK), 1), TICK_INTERVALS)
        formatter = tick_formatter(*self._limits)
        tick_top = _TRACK_TOP + _TRACK_HEIGHT + 2.0
        metrics = self.fontMetrics()
        painter.setPen(QPen(text_color, 1.0))
        for tick in tick_values(*self._limits, tick_count):
            position = self._position_of(tick)
            painter.drawLine(
                QPointF(position, tick_top), QPointF(position, tick_top + _TICK_LENGTH)
            )
            label = f"{tick:.4g}" if formatter is None else formatter(tick)
            painter.drawText(
                QPointF(
                    position - metrics.horizontalAdvance(label) / 2.0,
                    tick_top + _TICK_LENGTH + _TICK_LABEL_GAP + metrics.ascent(),
                ),
                label,
            )

        top = _TRACK_TOP + _TRACK_HEIGHT / 2.0 - _HANDLE_HEIGHT / 2.0
        for handle, position in enumerate((lower, upper)):
            focused = self.hasFocus() and handle == self._focus_handle
            outline = QRectF(position - _HANDLE_WIDTH / 2.0, top, _HANDLE_WIDTH, _HANDLE_HEIGHT)
            painter.setPen(QPen(accent.darker(130), 1.5))
            painter.setBrush(QColor(255, 255, 255))
            painter.drawRoundedRect(outline, 3.0, 3.0)
            if focused:
                # The keyboard-focused handle has a ring outside it in the focus color, as every
                # focused control has, so the user sees which handle the arrow keys move.
                offset = _FOCUS_GAP + _FOCUS_WIDTH / 2.0
                painter.setPen(QPen(QColor(FOCUS_COLOR), _FOCUS_WIDTH))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRoundedRect(
                    outline.adjusted(-offset, -offset, offset, offset), 4.0, 4.0
                )


class _RingAboveStyle(QProxyStyle):
    """Style that places a focus frame above its control, in the nearest window or scroll viewport.

    Without the style hint ``SH_FocusFrame_AboveWidget``, Qt places a focus frame in the direct
    parent of the control and below it. A control in a tight cell, such as the row revert button,
    then clips its own ring.
    """

    @override
    def styleHint(
        self,
        hint: QStyle.StyleHint,
        option: QStyleOption | None = None,
        widget: QWidget | None = None,
        returnData: QStyleHintReturn | None = None,
    ) -> int:
        """Return 1 for the focus-frame placement hint, else the answer of the base style."""
        if hint == QStyle.StyleHint.SH_FocusFrame_AboveWidget:
            return 1
        return super().styleHint(hint, option, widget, returnData)


class FocusRing(QFocusFrame):
    """Ring in the focus color around the control that has the keyboard focus.

    The ring is two pixels wide, at a small gap outside the control, in a color with a contrast of
    about 6:1 against white. :class:`QFocusFrame` places it above the control and follows the
    control when it moves or scrolls.

    Parameters
    ----------
    parent : QWidget
        Window whose controls the ring follows.
    """

    def __init__(self, parent: QWidget) -> None:
        """Create the hidden ring; :meth:`follow` shows it."""
        super().__init__(parent)
        self._ring_style = _RingAboveStyle()
        self.setStyle(self._ring_style)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def follow(self, widget: QWidget | None) -> None:
        """Draw the ring around a control, or hide it with None."""
        # Qt accepts no widget here: the ring then stops following the earlier control.
        self.setWidget(cast(QWidget, widget))
        self.setVisible(widget is not None)

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the rounded ring inside the frame rectangle."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(FOCUS_COLOR), _FOCUS_WIDTH))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        half = _FOCUS_WIDTH / 2.0
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(half, half, -half, -half), 4.0, 4.0)


class WrappingRow(QWidget):
    """Two control groups on one line, or the trailing group on a second line when narrow.

    The trailing group stays right-aligned on both lines. The row reports the height of one or two
    lines through ``heightForWidth``, so the layout above it gives the row that height. The module
    docstring explains why the row wraps.

    Parameters
    ----------
    leading, trailing : QWidget
        Groups at the left end and at the right end of the line. The row takes ownership.
    """

    _GAP = 12
    _LINE_GAP = 6

    def __init__(self, leading: QWidget, trailing: QWidget) -> None:
        """Take the two groups and allow a height that depends on the width."""
        super().__init__()
        self._leading, self._trailing = leading, trailing
        for group in (leading, trailing):
            group.setParent(self)
        policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def _line_height(self) -> int:
        """Return the height of one line: that of the taller group."""
        return max(self._leading.sizeHint().height(), self._trailing.sizeHint().height())

    def _one_line(self, width: int) -> bool:
        """Return whether both groups fit on one line of the given width in pixels."""
        needed = self._leading.sizeHint().width() + self._GAP + self._trailing.sizeHint().width()
        return needed <= width

    @override
    def hasHeightForWidth(self) -> bool:
        """Report that the row height depends on its width."""
        return True

    @override
    def heightForWidth(self, width: int) -> int:
        """Return the height of one line, or of two lines when the groups do not fit on one."""
        line = self._line_height()
        return line if self._one_line(width) else 2 * line + self._LINE_GAP

    @override
    def sizeHint(self) -> QSize:
        """Return the one-line size: both groups and the gap."""
        width = self._leading.sizeHint().width() + self._GAP + self._trailing.sizeHint().width()
        return QSize(width, self._line_height())

    @override
    def minimumSizeHint(self) -> QSize:
        """Return the smallest size: the wider group on a line of its own."""
        width = max(
            self._leading.minimumSizeHint().width(), self._trailing.minimumSizeHint().width()
        )
        return QSize(width, self._line_height())

    @override
    def event(self, event: QEvent) -> bool:
        """Place the groups again when a group requests a new layout."""
        if event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
            self._place()
        return super().event(event)

    @override
    def resizeEvent(self, event: QResizeEvent) -> None:
        """Place the groups for the new width."""
        super().resizeEvent(event)
        self._place()

    def _place(self) -> None:
        """Set the geometry of both groups for the current width."""
        width, line = self.width(), self._line_height()
        trailing = min(self._trailing.sizeHint().width(), width)
        if self._one_line(width):
            self._leading.setGeometry(0, 0, width - trailing - self._GAP, line)
            self._trailing.setGeometry(width - trailing, 0, trailing, line)
        else:
            self._leading.setGeometry(0, 0, width, line)
            self._trailing.setGeometry(width - trailing, line + self._LINE_GAP, trailing, line)


class TabFocusMark(QWidget):
    """Focus ring around the current tab of a tab bar.

    A tab bar takes the keyboard focus as one control, and the arrow keys then change the current
    tab. A ring around the whole bar would not show which tab the arrow keys move from, so the mark
    surrounds only the current tab. It uses the color and the width of :class:`FocusRing`.

    Parameters
    ----------
    bar : QTabBar
        Tab bar whose current tab gets the ring.
    """

    def __init__(self, bar: QTabBar) -> None:
        """Create the hidden mark on the tab bar."""
        super().__init__(bar)
        self._bar = bar
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        bar.currentChanged.connect(self._place)
        self.hide()

    def show_on(self, shown: bool) -> None:
        """Show the mark on the current tab when ``shown`` is True, else hide it."""
        if shown:
            self._place()
            self.raise_()
        self.setVisible(shown)

    def _place(self, _index: int = -1) -> None:
        """Move the mark over the current tab; the tab bar passes an unused index."""
        self.setGeometry(self._bar.tabRect(self._bar.currentIndex()))

    @override
    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the rounded ring just inside the tab."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(FOCUS_COLOR), _FOCUS_WIDTH))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        inset = _FOCUS_WIDTH / 2.0 + 1.0
        painter.drawRoundedRect(
            QRectF(self.rect()).adjusted(inset, inset, -inset, -inset), 3.0, 3.0
        )


def _relative_luminance(color: QColor) -> float:
    """Return the relative luminance of a color.

    The definition is that of the Web Content Accessibility Guidelines (WCAG).

    Parameters
    ----------
    color : QColor
        Color in the standard red, green, and blue (sRGB) space.

    Returns
    -------
    float
        Luminance from 0 (black) to 1 (white), computed from the linear-light components.
    """

    def linear(value: float) -> float:
        """Convert one gamma-encoded sRGB component in [0, 1] to linear light in [0, 1]."""
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    return (
        0.2126 * linear(color.redF())
        + 0.7152 * linear(color.greenF())
        + 0.0722 * linear(color.blueF())
    )


def _contrast_with_black(color: QColor) -> float:
    """Return the contrast ratio of black text on a color, from 1 to 21."""
    return (_relative_luminance(color) + 0.05) / 0.05


def _contrast_with_white(color: QColor) -> float:
    """Return the contrast ratio of white text on a color, from 1 to 21."""
    return 1.05 / (_relative_luminance(color) + 0.05)


class ColorSwatch(QToolButton):
    """Button labeled Color… that shows one color and opens a color dialog.

    Only a dialog selection emits ``color_selected``, with the red, green, and blue components in
    [0, 1]. A method call changes the color without a signal. The label is black or white,
    whichever has the higher contrast ratio on the color.

    Parameters
    ----------
    color : tuple[float, float, float]
        Initial red, green, and blue components, each in [0, 1].
    parent : QWidget or None, default=None
        Qt parent widget.
    """

    color_selected = Signal(object)

    def __init__(self, color: tuple[float, float, float], parent: QWidget | None = None) -> None:
        """Show the initial color and open the dialog on a click."""
        super().__init__(parent)
        self.setText("Color…")
        self.setFixedSize(76, 30)
        self._color = (0.0, 0.0, 0.0)
        self.set_color(color)
        self.clicked.connect(self._choose_color)

    def color(self) -> tuple[float, float, float]:
        """Return the shown red, green, and blue components, each in [0, 1]."""
        return self._color

    def set_color(self, color: tuple[float, float, float]) -> None:
        """Show red, green, and blue components in [0, 1] without emitting ``color_selected``."""
        new_color = (float(color[0]), float(color[1]), float(color[2]))
        if new_color == self._color and self.styleSheet():
            return
        self._color = new_color
        shown = QColor.fromRgbF(*self._color)
        text = "black" if _contrast_with_black(shown) >= _contrast_with_white(shown) else "white"
        self.setStyleSheet(
            f"QToolButton {{ background-color: {shown.name()}; color: {text}; "
            "border: 1px solid #555; border-radius: 4px; font-weight: 600; }"
        )

    def _choose_color(self) -> None:
        """Open the color dialog and emit a valid selection; a canceled dialog changes nothing."""
        selected = QColorDialog.getColor(QColor.fromRgbF(*self._color), self, "Violation color")
        if selected.isValid():
            self.color_selected.emit((selected.redF(), selected.greenF(), selected.blueF()))
