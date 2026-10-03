"""Store the windows and controls owned by one X-Ray controller.

Keep Matplotlib handles separate from numeric evidence in the engine session.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, CheckButtons, RangeSlider, TextBox


@dataclass(frozen=True, slots=True)
class _Boundary:
    """Identify a design variable, its lower or upper bound, and the line orientation.

    The controller uses this record to move the same bound across its projections.
    """

    variable: int
    is_lower: bool
    vertical: bool


@dataclass(slots=True)
class XRayViewState:
    """Store one controller's windows, widgets, plotted objects, and editor navigation.

    The engine session does not retain these Matplotlib handles. Closing the controller releases its
    windows and controls.
    The engine retains numeric evidence and selected model values.
    A handle is a Python reference to a figure, axes, control, or plotted object.

    The controller creates and closes these windows. This responsibility is resource ownership.
    """

    figure: Figure | None = None
    axes: dict[tuple[int, int], Axes] = field(default_factory=dict)
    sliders: tuple[RangeSlider, ...] = field(default=())
    buttons: dict[str, Button] = field(default_factory=dict)
    qoi_checkboxes: CheckButtons | None = field(default=None)
    last_error: Exception | None = field(default=None)
    _status_artist: object | None = None
    _boundary_lines: dict[Line2D, _Boundary] = field(default_factory=dict)
    _boundary_patches: dict[Rectangle, _Boundary] = field(default_factory=dict)
    _active_drag: _Boundary | None = field(default=None)
    _drag_axes: Axes | None = field(default=None)
    _qoi_widget_status: tuple[bool, ...] = field(default=())
    _variable_page: int = field(default=0)
    _qoi_page: int = field(default=0)
    editor_figure: Figure | None = field(default=None)
    editors: dict[str, TextBox] = field(default_factory=dict)
    _editor_buttons: list[Button] = field(default_factory=list)
    _editor_kind: str = field(default="Design")
    _editor_page: int = field(default=0)
    _editor_focus: int = field(default=0)
    _slider_callback_enabled: bool = field(default=True)
    controls: dict[str, object] = field(default_factory=dict)
    draggable_vertical_lines: dict[int, tuple[object, ...]] = field(default_factory=dict)
    draggable_horizontal_lines: dict[int, tuple[object, ...]] = field(default_factory=dict)
