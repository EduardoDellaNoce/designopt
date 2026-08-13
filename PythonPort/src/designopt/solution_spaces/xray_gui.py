"""Interactive Matplotlib controller for Box X-Ray.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from math import ceil
from pathlib import Path
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import Event, MouseEvent
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.widgets import Button, CheckButtons, RangeSlider

from .plotting import ProjectionEvaluation
from .xray import XRayDomain, XRaySession

type SelectionCallback = Callable[[np.ndarray], None]


@dataclass(frozen=True, slots=True)
class _Boundary:
    variable: int
    is_lower: bool
    vertical: bool


@dataclass(slots=True)
class XRayController:
    """Coordinate a Box X-Ray domain, runtime state, and Matplotlib widgets.

    The controller is backend-independent.  With an interactive backend it
    supports sliders, draggable bounds, design-point selection, QOI toggles,
    optimization, refresh, and export.  With ``Agg`` it can be created,
    updated, tested, and saved without a display server.
    """

    domain: XRayDomain
    runtime: XRaySession
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    selection_callbacks: list[SelectionCallback] = field(default_factory=list)
    figure: Figure = field(init=False)
    axes: dict[tuple[int, int], Axes] = field(init=False, default_factory=dict)
    sliders: tuple[RangeSlider, ...] = field(init=False, default=())
    buttons: dict[str, Button] = field(init=False, default_factory=dict)
    qoi_checkboxes: CheckButtons | None = field(init=False, default=None)
    last_error: Exception | None = field(init=False, default=None)
    _status_artist: object = field(init=False)
    _boundary_lines: dict[Line2D, _Boundary] = field(init=False, default_factory=dict)
    _active_drag: _Boundary | None = field(init=False, default=None)
    _slider_callback_enabled: bool = field(init=False, default=True)

    def __post_init__(self) -> None:
        if not self.domain.variables:
            raise ValueError("Box X-Ray GUI requires at least one design variable")
        self.runtime.domain = self.domain
        self._build_figure()
        self.refresh()

    def refresh(self, *, evaluate: bool = True) -> tuple[ProjectionEvaluation, ...]:
        """Re-evaluate projections and redraw every plot and boundary."""

        self.last_error = None
        if evaluate:
            try:
                projections = self.runtime.evaluate_projections(rng=self.rng)
            except Exception as error:  # keep an interactive window recoverable
                self.last_error = error
                projections = ()
        else:
            projections = self.runtime.projections
        projection_map = {item.dimensions: item for item in projections}
        self._boundary_lines.clear()
        vertical: dict[int, list[Line2D]] = {
            index: [] for index in range(len(self.domain.variables))
        }
        horizontal: dict[int, list[Line2D]] = {
            index: [] for index in range(len(self.domain.variables))
        }
        for pair, axes in self.axes.items():
            axes.clear()
            projection = projection_map.get(pair)
            if projection is not None:
                self._plot_projection(axes, projection)
            self._format_axes(axes, pair)
            lines = self._plot_boundaries(axes, pair)
            vertical[pair[0]].extend(lines[:2])
            horizontal[pair[1]].extend(lines[2:])
        self.runtime.draggable_vertical_lines = {
            index: tuple(lines) for index, lines in vertical.items()
        }
        self.runtime.draggable_horizontal_lines = {
            index: tuple(lines) for index, lines in horizontal.items()
        }
        if self.last_error is None:
            self._set_status(f"{len(projections)} projections ready")
        else:
            self._set_status(str(self.last_error), error=True)
        self.figure.canvas.draw_idle()
        return projections

    def optimize(self) -> None:
        """Run box SSO, synchronize controls, and redraw the result."""

        self._set_status("Optimizing…")
        self.figure.canvas.draw_idle()
        try:
            self.runtime.optimize(rng=self.rng)
            self._sync_sliders()
            self.refresh()
        except Exception as error:  # leave GUI usable after a failed model call
            self.last_error = error
            self._set_status(str(error), error=True)
            self.figure.canvas.draw_idle()

    def set_solution_box(self, variable: int, lower: float, upper: float) -> None:
        """Set one variable's solution bounds and refresh projections."""

        bounds = self.domain.get_design_box()
        bounds[:, variable] = (lower, upper)
        self.domain.set_solution_box(bounds)
        self._sync_sliders()
        self.refresh()

    def set_design_space(self, variable: int, lower: float, upper: float) -> None:
        """Set one variable's design-space bounds and rebuild its slider."""

        current = self.domain.variables[variable]
        if lower > current.box_lower or upper < current.box_upper:
            raise ValueError("new design space must continue to contain the solution box")
        self.domain.update_design_space_lower_bounds(lower, variable)
        self.domain.update_design_space_upper_bounds(upper, variable)
        self._rebuild_controls()
        self.refresh()

    def set_qoi_limits(self, quantity: int, lower: float, upper: float) -> None:
        """Set one QOI interval and redraw with the resulting labels."""

        current = self.domain.quantities_of_interest[quantity]
        if lower > upper:
            raise ValueError("QOI lower limit must not exceed its upper limit")
        if lower <= current.upper:
            self.domain.update_quantities_of_interest_lower_limits(lower, quantity)
            self.domain.update_quantities_of_interest_upper_limits(upper, quantity)
        else:
            self.domain.update_quantities_of_interest_upper_limits(upper, quantity)
            self.domain.update_quantities_of_interest_lower_limits(lower, quantity)
        self.refresh()

    def set_qoi_active(self, quantity: int, active: bool) -> None:
        """Enable or disable one quantity of interest."""

        self.domain.update_quantities_of_interest_active_status(active, quantity)
        self.refresh()

    def set_parameter(self, parameter: int, value: float) -> None:
        """Set one constant parameter and redraw function-based mappings."""

        self.domain.update_design_parameters(value, parameter)
        self.refresh()

    def select_nearest(self, pair: tuple[int, int], x: float, y: float) -> np.ndarray | None:
        """Select and return the projected sample nearest an axis coordinate."""

        projection = next(
            (item for item in self.runtime.projections if item.dimensions == pair),
            None,
        )
        if projection is None or projection.samples.shape[0] == 0:
            return None
        dimensions = np.asarray(pair)
        scale = self.domain.design_space.lengths[dimensions]
        target = np.asarray([x, y])
        distance = np.linalg.norm((projection.samples[:, dimensions] - target) / scale, axis=1)
        selected = cast(np.ndarray, projection.samples[int(np.argmin(distance))].copy())
        self.runtime.selected_values = selected
        text = ", ".join(
            f"{name}={value:.5g}"
            for name, value in zip(self.domain.get_design_variable_names(), selected, strict=True)
        )
        self._set_status(text)
        for callback in self.selection_callbacks:
            callback(selected.copy())
        return selected

    def save(self, directory: str | Path | None = None) -> Path:
        """Save a timestamped PNG and compressed data archive."""

        root = Path.cwd() / "RESULTS" / "XRay" if directory is None else Path(directory)
        folder = root / f"XRay-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        folder.mkdir(parents=True, exist_ok=False)
        self.figure.savefig(folder / "projections.png", dpi=300, bbox_inches="tight")
        self.runtime.export_npz(folder / "data.npz")
        self.runtime.save_directory = root
        self._set_status(f"Saved to {folder}")
        return folder

    def show(self, *, block: bool | None = None) -> None:
        """Display the controller figure with the active Matplotlib backend."""

        plt.show(block=block)

    def close(self) -> None:
        """Close the figure owned by this controller."""

        plt.close(self.figure)

    def _build_figure(self) -> None:
        pairs = self.domain.desired_pairs
        count = max(1, len(pairs))
        columns = min(self.domain.maximum_number_of_plots_per_row, count)
        rows = ceil(count / columns)
        control_height = min(0.38, 0.10 + 0.035 * len(self.domain.variables))
        self.figure, grid = plt.subplots(
            rows,
            columns,
            squeeze=False,
            figsize=(4.2 * columns, 3.6 * rows + 3.2),
        )
        manager = self.figure.canvas.manager
        if manager is not None:
            manager.set_window_title("Solution Space Box X-Ray")
            self._place_on_monitor(manager)
        self.figure.subplots_adjust(
            left=0.07,
            right=0.98,
            top=0.92,
            bottom=control_height,
            wspace=0.25,
            hspace=0.28,
        )
        flat = tuple(grid.flat)
        self.axes = {pair: flat[index] for index, pair in enumerate(pairs)}
        for axes in flat[len(pairs) :]:
            axes.set_axis_off()
        if not pairs:
            flat[0].text(0.5, 0.5, "At least two variables are needed for projections", ha="center")
        self.runtime.figure = self.figure
        self.runtime.plot_axes = tuple(self.axes.values())
        self._status_artist = self.figure.text(0.70, 0.025, "", fontsize=9, va="bottom")
        self._build_controls(control_height)
        self.figure.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.figure.canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        self.figure.canvas.mpl_connect("button_release_event", self._on_mouse_release)

    def _place_on_monitor(self, manager: object) -> None:
        """Best-effort monitor selection for GUI backends that expose screens."""

        window = getattr(manager, "window", None)
        if window is None or not hasattr(window, "windowHandle"):
            return
        try:
            handle = window.windowHandle()
            screens = tuple(handle.screen().virtualSiblings())
            target = screens[min(self.domain.monitor - 1, len(screens) - 1)]
            geometry = target.availableGeometry()
            window.setGeometry(geometry)
            if hasattr(window, "showMaximized"):
                window.showMaximized()
        except (AttributeError, IndexError, RuntimeError, TypeError):
            return

    def _build_controls(self, control_height: float) -> None:
        variable_count = len(self.domain.variables)
        usable_height = max(0.08, control_height - 0.08)
        spacing = usable_height / max(variable_count, 1)
        slider_height = min(0.025, spacing * 0.65)
        sliders: list[RangeSlider] = []
        for index, variable in enumerate(self.domain.variables):
            bottom = 0.055 + index * spacing
            slider_axes = self.figure.add_axes((0.12, bottom, 0.47, slider_height))
            label = (
                f"{variable.display_name} [{variable.unit}]"
                if variable.unit
                else cast(str, variable.display_name)
            )
            slider = RangeSlider(
                slider_axes,
                label,
                variable.lower,
                variable.upper,
                valinit=(variable.box_lower, variable.box_upper),
            )
            slider.on_changed(partial(self._on_slider, index))
            sliders.append(slider)
        self.sliders = tuple(sliders)

        button_y = min(control_height - 0.045, 0.30)
        for index, (name, label, callback) in enumerate(
            (
                ("update", "Update plot", self._on_update),
                ("optimize", "Optimize", self._on_optimize),
                ("save", "Save", self._on_save),
            )
        ):
            axes = self.figure.add_axes((0.63 + index * 0.115, button_y, 0.105, 0.04))
            button = Button(axes, label)
            button.on_clicked(callback)
            self.buttons[name] = button

        if self.domain.quantities_of_interest:
            height = min(0.18, 0.028 * len(self.domain.quantities_of_interest) + 0.035)
            axes = self.figure.add_axes((0.63, 0.06, 0.34, height), frame_on=True)
            labels = self.domain.get_quantities_of_interest_display_names()
            status = self.domain.get_quantities_of_interest_active_status().tolist()
            self.qoi_checkboxes = CheckButtons(axes, labels, status)
            self.qoi_checkboxes.on_clicked(self._on_qoi_toggle)
        self.runtime.controls = {
            "sliders": self.sliders,
            "buttons": self.buttons,
            "qoi_checkboxes": self.qoi_checkboxes,
        }

    def _rebuild_controls(self) -> None:
        for slider in self.sliders:
            slider.ax.remove()
        for button in self.buttons.values():
            button.ax.remove()
        if self.qoi_checkboxes is not None:
            self.qoi_checkboxes.ax.remove()
        self.buttons.clear()
        self.qoi_checkboxes = None
        bottom = self.figure.subplotpars.bottom
        self._build_controls(bottom)

    def _plot_projection(self, axes: Axes, projection: ProjectionEvaluation) -> None:
        x, y = projection.dimensions
        infeasible = ~projection.is_feasible
        bad = projection.is_feasible & ~projection.is_good
        good = projection.is_feasible & projection.is_good
        base_styles = (
            (
                infeasible,
                {"c": "0.55", "s": 9, "label": "physically infeasible"},
                self.domain.plot_options_physically_infeasible,
            ),
            (good, {"c": "C2", "s": 9, "label": "good"}, self.domain.plot_options_good),
        )
        for mask, defaults, configured in base_styles:
            style = cast(dict[str, Any], {**defaults, **dict(configured)})
            axes.scatter(projection.samples[mask, x], projection.samples[mask, y], **style)
        requirement = self._bad_requirement_indices(projection)
        represented = np.unique(requirement[bad])
        for index in represented:
            mask = bad & (requirement == index)
            if index < 0:
                color: object = "C3"
                label = "bad"
            else:
                quantity = self.domain.quantities_of_interest[int(index)]
                color = quantity.violation_color
                label = wrap_text_to_limit(quantity.violation_text, 36)
            defaults = {"c": [color], "s": 9, "label": label}
            style = cast(
                dict[str, Any],
                {**defaults, **dict(self.domain.plot_options_bad)},
            )
            axes.scatter(projection.samples[mask, x], projection.samples[mask, y], **style)
        axes.legend(**dict(self.domain.legend_options))

    def _bad_requirement_indices(self, projection: ProjectionEvaluation) -> np.ndarray:
        fallback = np.full(projection.samples.shape[0], -1, dtype=int)
        try:
            index = next(
                index
                for index, candidate in enumerate(self.runtime.projections)
                if candidate is projection
            )
        except StopIteration:
            return fallback
        evaluation = self.runtime.evaluation_data[index]
        deficit = np.asarray(getattr(evaluation, "performance_deficit", None), dtype=float)
        quantities = self.domain.quantities_of_interest
        if deficit.ndim != 2 or deficit.shape[1] != len(quantities) or not quantities:
            return fallback
        active = self.domain.get_quantities_of_interest_active_status()
        violations = (deficit > 0) & active
        bad_rows = np.flatnonzero(np.any(violations, axis=1))
        criterion = self.domain.marker_colors_criterion or "worst"
        if criterion == "worst":
            active_deficit = np.where(active, deficit, -np.inf)
            fallback[bad_rows] = np.argmax(active_deficit[bad_rows], axis=1)
            return fallback
        for row in bad_rows:
            candidates = np.flatnonzero(violations[row])
            fallback[row] = int(self.rng.choice(candidates))
        return fallback

    def _format_axes(self, axes: Axes, pair: tuple[int, int]) -> None:
        x, y = pair
        variables = self.domain.variables
        axes.set_xlim(variables[x].lower, variables[x].upper)
        axes.set_ylim(variables[y].lower, variables[y].upper)
        axes.set_xlabel(_variable_label(variables[x].display_name, variables[x].unit))
        axes.set_ylabel(_variable_label(variables[y].display_name, variables[y].unit))
        axes.set_box_aspect(1)

    def _plot_boundaries(self, axes: Axes, pair: tuple[int, int]) -> tuple[Line2D, ...]:
        x, y = pair
        box = self.domain.solution_box
        style = cast(
            dict[str, Any],
            {
                "color": self.domain.draggable_lines_color,
                "linestyle": "--",
                "linewidth": 1.2,
                **dict(self.domain.draggable_line_options),
            },
        )
        lines = (
            axes.axvline(box.lower[x], **style),
            axes.axvline(box.upper[x], **style),
            axes.axhline(box.lower[y], **style),
            axes.axhline(box.upper[y], **style),
        )
        boundaries = (
            _Boundary(x, True, True),
            _Boundary(x, False, True),
            _Boundary(y, True, False),
            _Boundary(y, False, False),
        )
        for line, boundary in zip(lines, boundaries, strict=True):
            line.set_picker(6)
            self._boundary_lines[line] = boundary
        return lines

    def _on_slider(self, variable: int, values: tuple[float, float]) -> None:
        if not self._slider_callback_enabled:
            return
        lower, upper = values
        current = self.domain.variables[variable]
        if lower <= current.box_upper:
            self.domain.update_design_box_lower_bounds(lower, variable)
            self.domain.update_design_box_upper_bounds(upper, variable)
        else:
            self.domain.update_design_box_upper_bounds(upper, variable)
            self.domain.update_design_box_lower_bounds(lower, variable)
        self._update_boundary_positions()

    def _on_qoi_toggle(self, label: str | None) -> None:
        if label is None:
            return
        labels = self.domain.get_quantities_of_interest_display_names()
        index = labels.index(label)
        active = bool(self.qoi_checkboxes.get_status()[index]) if self.qoi_checkboxes else True
        self.domain.update_quantities_of_interest_active_status(active, index)
        self.refresh()

    def _on_update(self, _event: Event) -> None:
        self.refresh()

    def _on_optimize(self, _event: Event) -> None:
        self.optimize()

    def _on_save(self, _event: Event) -> None:
        try:
            self.save(self.runtime.save_directory)
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)

    def _on_mouse_press(self, event: MouseEvent) -> None:
        if event.inaxes not in self.axes.values() or event.xdata is None or event.ydata is None:
            return
        pair = next(pair for pair, axes in self.axes.items() if axes is event.inaxes)
        variables = self.domain.variables
        tolerance_x = 0.015 * (variables[pair[0]].upper - variables[pair[0]].lower)
        tolerance_y = 0.015 * (variables[pair[1]].upper - variables[pair[1]].lower)
        candidates = (
            (
                abs(event.xdata - variables[pair[0]].box_lower) / tolerance_x,
                _Boundary(pair[0], True, True),
            ),
            (
                abs(event.xdata - variables[pair[0]].box_upper) / tolerance_x,
                _Boundary(pair[0], False, True),
            ),
            (
                abs(event.ydata - variables[pair[1]].box_lower) / tolerance_y,
                _Boundary(pair[1], True, False),
            ),
            (
                abs(event.ydata - variables[pair[1]].box_upper) / tolerance_y,
                _Boundary(pair[1], False, False),
            ),
        )
        distance, boundary = min(candidates, key=lambda item: item[0])
        if distance <= 1:
            self._active_drag = boundary
        else:
            self.select_nearest(pair, event.xdata, event.ydata)

    def _on_mouse_motion(self, event: MouseEvent) -> None:
        boundary = self._active_drag
        if boundary is None:
            return
        coordinate = event.xdata if boundary.vertical else event.ydata
        if coordinate is None:
            return
        variable = self.domain.variables[boundary.variable]
        if boundary.is_lower:
            value = float(np.clip(coordinate, variable.lower, variable.box_upper))
            self.domain.update_design_box_lower_bounds(value, boundary.variable)
        else:
            value = float(np.clip(coordinate, variable.box_lower, variable.upper))
            self.domain.update_design_box_upper_bounds(value, boundary.variable)
        self._sync_sliders()
        self._update_boundary_positions()

    def _on_mouse_release(self, _event: MouseEvent) -> None:
        if self._active_drag is not None:
            self._active_drag = None
            self.refresh()

    def _sync_sliders(self) -> None:
        self._slider_callback_enabled = False
        try:
            for slider, variable in zip(self.sliders, self.domain.variables, strict=True):
                slider.set_val((variable.box_lower, variable.box_upper))
        finally:
            self._slider_callback_enabled = True

    def _update_boundary_positions(self) -> None:
        for line, boundary in self._boundary_lines.items():
            variable = self.domain.variables[boundary.variable]
            value = variable.box_lower if boundary.is_lower else variable.box_upper
            if boundary.vertical:
                line.set_xdata([value, value])
            else:
                line.set_ydata([value, value])
        self.figure.canvas.draw_idle()

    def _set_status(self, message: str, *, error: bool = False) -> None:
        artist = cast(Any, self._status_artist)
        artist.set_text(message)
        artist.set_color("C3" if error else "black")


def solution_space_box_xray_create_gui(
    domain_configuration: XRayDomain,
    gui_runtime_state: XRaySession | None = None,
    *,
    show: bool = True,
    block: bool | None = None,
    rng: np.random.Generator | None = None,
) -> XRayController:
    """Create the Box X-Ray GUI and return its reusable controller.

    Set ``show=False`` to create the complete figure under a non-interactive
    backend or to embed it in another application.
    """

    if not isinstance(domain_configuration, XRayDomain):
        raise TypeError("domain_configuration must be XRayDomain")
    runtime = (
        XRaySession(domain_configuration)
        if gui_runtime_state is None
        else gui_runtime_state
    )
    if not isinstance(runtime, XRaySession):
        raise TypeError("gui_runtime_state must be XRaySession or None")
    runtime.domain = domain_configuration
    controller = XRayController(
        domain_configuration,
        runtime,
        np.random.default_rng() if rng is None else rng,
    )
    if show:
        controller.show(block=block)
    return controller


def create_xray_gui(
    domain: XRayDomain,
    runtime: XRaySession | None = None,
    *,
    show: bool = True,
    block: bool | None = None,
    rng: np.random.Generator | None = None,
) -> XRayController:
    """Idiomatic short name for :func:`solution_space_box_xray_create_gui`."""

    return solution_space_box_xray_create_gui(
        domain,
        runtime,
        show=show,
        block=block,
        rng=rng,
    )


def _variable_label(name: str | None, unit: str) -> str:
    label = "" if name is None else name
    return f"{label} [{unit}]" if unit else label


def wrap_text_to_limit(text: str, character_limit: int) -> str:
    """Wrap text at spaces without splitting words.

    ``character_limit`` is a preferred width: a word longer than the limit
    remains intact on its own line.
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
