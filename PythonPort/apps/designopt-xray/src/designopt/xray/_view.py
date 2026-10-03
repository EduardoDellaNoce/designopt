"""Controller-owned Matplotlib view state for Box X-Ray.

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
    """Identify a variable's lower/upper bound and line orientation."""

    variable: int
    is_lower: bool
    vertical: bool


@dataclass(slots=True)
class XRayViewState:
    """Own frontend windows, widgets, artists and exact-editor navigation.

    These handles belong to one controller and are never retained in an
    engine session. Closing the controller releases its windows and widgets.
    Numerical evidence and selected model values remain engine owned.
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
