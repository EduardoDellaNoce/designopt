"""Interactive Matplotlib controller for Box X-Ray.

The controller binds an :class:`~designopt.sso.xray.XRayDomain` to an
:class:`~designopt.sso.xray.XRaySession` and presents every requested pairwise
design projection. Users can evaluate or optimize the solution box, drag its
bounds, activate requirements, inspect the nearest full design, and export a
reproducible data snapshot. All model-facing state remains in the domain and
session, so the figure can also be created with a headless Matplotlib backend
for tests, batch rendering, or embedding.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from math import ceil
from pathlib import Path
from threading import get_ident
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import Event, MouseEvent, TimerBase
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, CheckButtons, RangeSlider, TextBox

from designopt.sso.plotting import ProjectionEvaluation
from designopt.sso.xray import XRayDomain, XRaySession, parse_xray_workbook
from designopt.xray._services import _filename_component, _import_evaluator

from ._jobs import (
    XRayJobCancelled,
    XRayJobCompleted,
    XRayJobFailed,
    XRayJobHandle,
    XRayJobKind,
    XRayJobProgress,
    XRayJobService,
    XRayJobTimedOut,
    XRayOptimizationJobResult,
    XRayProjectionJobResult,
)

type SelectionCallback = Callable[[np.ndarray], None]


@dataclass(frozen=True, slots=True)
class _Boundary:
    """Identify one draggable lower or upper bound in a projection.

    Attributes
    ----------
    variable : int
        Zero-based design-variable index controlled by the line.
    is_lower : bool
        Whether the line represents the variable's lower solution-box bound.
    vertical : bool
        Whether the boundary is drawn as a vertical rather than horizontal line.
    """

    variable: int
    is_lower: bool
    vertical: bool


@dataclass(slots=True)
class XRayController:
    """Coordinate a Box X-Ray domain, runtime state, and Matplotlib widgets.

    The controller is backend-independent. With an interactive backend it
    supports sliders, draggable bounds, design-point selection, QOI toggles,
    optimization, refresh, and export. With ``Agg`` it can be created,
    updated, tested, and saved without a display server.

    Parameters
    ----------
    domain : XRayDomain
        Mutable domain configuration containing variables, quantities of
        interest, solution/design boxes, and display options.
    runtime : XRaySession
        Evaluation and optimization state associated with ``domain``.
    rng : numpy.random.Generator, optional
        Random generator used for projection samples, requirement-color
        selection, and box optimization.
    selection_callbacks : list of callable, optional
        Observers called with a defensive copy of a selected full design.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
        Figure owned by this controller.
    axes : dict[tuple[int, int], matplotlib.axes.Axes]
        Projection axes keyed by zero-based design-variable pairs.
    sliders : tuple[matplotlib.widgets.RangeSlider, ...]
        One solution-bound slider per design variable.
    buttons : dict[str, matplotlib.widgets.Button]
        Update, optimize, and save controls.
    qoi_checkboxes : matplotlib.widgets.CheckButtons or None
        Requirement activation controls when quantities of interest exist.
    last_error : Exception or None
        Most recent recoverable evaluation, optimization, or save failure.

    Notes
    -----
    Construction builds the figure. ``synchronous_initial=True`` completes the
    initial projection before returning; false starts a background job. The
    public factory defaults to asynchronous initial work when ``show=True``
    and synchronous work when ``show=False``. Inspect ``ready``, ``active_job``
    and ``last_error``; an interactive canvas polls automatically, while a
    headless caller uses ``poll_jobs()``. The supplied RNG advances during
    synchronous work. Background submission advances it to draw a child seed
    and uses an independently seeded worker generator.
    """

    domain: XRayDomain
    runtime: XRaySession
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    selection_callbacks: list[SelectionCallback] = field(default_factory=list)
    job_service: XRayJobService = field(default_factory=XRayJobService, repr=False)
    figure: Figure = field(init=False)
    axes: dict[tuple[int, int], Axes] = field(init=False, default_factory=dict)
    sliders: tuple[RangeSlider, ...] = field(init=False, default=())
    buttons: dict[str, Button] = field(init=False, default_factory=dict)
    qoi_checkboxes: CheckButtons | None = field(init=False, default=None)
    last_error: Exception | None = field(init=False, default=None)
    _status_artist: object = field(init=False)
    _boundary_lines: dict[Line2D, _Boundary] = field(init=False, default_factory=dict)
    _boundary_patches: dict[Rectangle, _Boundary] = field(init=False, default_factory=dict)
    _active_drag: _Boundary | None = field(init=False, default=None)
    _drag_axes: Axes | None = field(init=False, default=None)
    _qoi_widget_status: tuple[bool, ...] = field(init=False, default=())
    _variable_page: int = field(init=False, default=0)
    _qoi_page: int = field(init=False, default=0)
    editor_figure: Figure | None = field(init=False, default=None)
    editors: dict[str, TextBox] = field(init=False, default_factory=dict)
    _editor_buttons: list[Button] = field(init=False, default_factory=list)
    _editor_kind: str = field(init=False, default="Design")
    _editor_page: int = field(init=False, default=0)
    _editor_focus: int = field(init=False, default=0)
    _slider_callback_enabled: bool = field(init=False, default=True)
    _job_timer: TimerBase = field(init=False)
    _active_job: XRayJobHandle | None = field(init=False, default=None)
    _active_job_signature: tuple[str, int] | None = field(init=False, default=None)
    _ui_thread_identifier: int = field(init=False)
    _closed: bool = field(init=False, default=False)

    synchronous_initial: bool = True

    def __post_init__(self) -> None:
        """Validate domain state, build controls, and evaluate projections."""

        if not self.domain.variables:
            raise ValueError("Box X-Ray GUI requires at least one design variable")
        self._ui_thread_identifier = get_ident()
        self.runtime.bind_domain(self.domain)
        try:
            self._build_figure()
            self._job_timer = self.figure.canvas.new_timer(interval=50)
            self._job_timer.add_callback(self.poll_jobs)
            self._job_timer.start()
            self.refresh(evaluate=self.synchronous_initial)
            if not self.synchronous_initial:
                self._start_projection_job()
        except Exception:
            self.close()
            raise

    @property
    def active_job(self) -> XRayJobHandle | None:
        """Return the currently owned background job, if any."""

        return self._active_job

    @property
    def ready(self) -> bool:
        """Return whether current-domain evidence is available with no active job."""
        return (
            not self._closed
            and self.active_job is None
            and self.last_error is None
            and bool(self.runtime.projections)
            and self.runtime.projection_domain_identity == self.domain.identity
            and self.runtime.projection_revision == self.domain.revision
        )

    def refresh(self, *, evaluate: bool = True) -> tuple[ProjectionEvaluation, ...]:
        """Re-evaluate projections and redraw plots and box boundaries.

        Parameters
        ----------
        evaluate : bool, default=True
            If true, request new projection samples from the runtime. If false,
            redraw the runtime's cached projections without model evaluation.

        Returns
        -------
        tuple[ProjectionEvaluation, ...]
            New or cached projection records in the runtime's configured order.

        Notes
        -----
        Model errors are captured in :attr:`last_error` and shown in the status
        area so an interactive window remains usable. They are not re-raised.
        """

        self.last_error = None
        self._sync_qoi_checkboxes()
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
        self._boundary_patches.clear()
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
                try:
                    self._plot_projection(axes, projection)
                except Exception as error:
                    self.last_error = error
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
            if projections and self.runtime.projection_revision != self.domain.revision:
                self._set_status("Cached projections are stale; refresh before saving")
            else:
                self._set_status(f"{len(projections)} projections ready")
        else:
            self._set_status(str(self.last_error), error=True)
        self.figure.canvas.draw_idle()
        return projections

    def optimize(self) -> None:
        """Run box SSO, synchronize controls, and redraw the result.

        Optimization updates the session's solution box in place. Failures are
        stored in :attr:`last_error` and rendered in the status area rather
        than escaping the GUI callback.
        """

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
        """Set one variable's solution bounds and refresh projections.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            New solution-box bounds. Domain validation enforces ordering and
            containment in the design space.

        Raises
        ------
        IndexError
            If ``variable`` is outside the configured design dimensions.
        ValueError
            If the interval violates the domain's box constraints.
        """

        bounds = self.domain.get_design_box()
        bounds[:, variable] = (lower, upper)
        self.domain.set_solution_box(bounds)
        self._sync_sliders()
        self.refresh()

    def set_design_space(self, variable: int, lower: float, upper: float) -> None:
        """Set one design-space interval and rebuild the GUI controls.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            New outer design-space bounds. They must continue to contain the
            current solution interval.

        Raises
        ------
        IndexError
            If ``variable`` is outside the configured design dimensions.
        ValueError
            If the new design space excludes part of the solution box or fails
            lower-level domain validation.
        """

        current = self.domain.variables[variable]
        if lower > current.box_lower or upper < current.box_upper:
            raise ValueError("new design space must continue to contain the solution box")
        variables = list(self.domain.variables)
        variables[variable] = replace(current, lower=lower, upper=upper)
        self.domain.set_design_variables(variables)
        self._rebuild_controls()
        self.refresh()

    def set_qoi_limits(self, quantity: int, lower: float, upper: float) -> None:
        """Set one quantity-of-interest acceptance interval and redraw.

        Parameters
        ----------
        quantity : int
            Zero-based quantity-of-interest index.
        lower, upper : float
            Inclusive acceptable limits. The lower limit must not exceed the
            upper limit.

        Raises
        ------
        IndexError
            If ``quantity`` does not identify a configured QOI.
        ValueError
            If ``lower`` exceeds ``upper`` or a limit is otherwise invalid.
        """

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
            Zero-based QOI index.
        active : bool
            Whether this requirement participates in goodness classification.
        """

        self.domain.update_quantities_of_interest_active_status(active, quantity)
        self.refresh()

    def set_parameter(self, parameter: int, value: float) -> None:
        """Set one shared model parameter and redraw function-based mappings.

        Parameters
        ----------
        parameter : int
            Zero-based design-parameter index.
        value : float
            Replacement parameter value passed to subsequent mapping calls.
        """

        self.domain.update_design_parameters(value, parameter)
        self.refresh()

    def select_nearest(self, pair: tuple[int, int], x: float, y: float) -> np.ndarray | None:
        """Select the projected sample nearest an axes coordinate.

        Parameters
        ----------
        pair : tuple[int, int]
            Design-variable dimensions shown on the projection axes.
        x, y : float
            Cursor coordinate in the pair's design units.

        Returns
        -------
        ndarray of shape (n_variables,) or None
            Defensive copy of the selected full design, or ``None`` when the
            projection is unavailable or contains no samples.

        Notes
        -----
        Distance is normalized by each plotted design-space length, preventing
        a large-unit variable from dominating selection. Registered callbacks
        each receive their own copy of the selected row.
        """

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
        row = int(np.argmin(distance))
        selected = cast(np.ndarray, projection.samples[row].copy())
        self.runtime.selected_values = selected
        evaluation = self.runtime.evaluation_data[self.runtime.projections.index(projection)]
        metadata = getattr(evaluation, "metadata", None)
        quantities: dict[str, object] = {}
        for name in (
            "performance_measure",
            "physical_feasibility_measure",
            "raw_performance_deficit",
            "raw_physical_feasibility_deficit",
        ):
            values = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            array = np.asarray(values) if values is not None else None
            quantities[name] = array[row].copy() if array is not None and array.ndim == 2 else None
        for name in ("performance_deficit", "physical_feasibility_deficit"):
            values = np.asarray(getattr(evaluation, name))
            quantities[name] = values[row].copy()
        self.runtime.selected_quantities = quantities
        text = ", ".join(
            f"{name}={value:.17g}"
            for name, value in list(
                zip(self.domain.get_design_variable_names(), selected, strict=True)
            )[:2]
        )
        if selected.size > 2:
            text += f" (+{selected.size - 2} design values)"
        raw = quantities["performance_measure"]
        values = quantities["performance_deficit"] if raw is None else raw
        prefix = "deficit" if raw is None else "measure"
        text += "; " + ", ".join(
            f"{prefix}_{index + 1}={value:.17g}"
            for index, value in enumerate(cast(np.ndarray, values)[:2])
        )
        self._set_status(text)
        for callback in self.selection_callbacks:
            callback(selected.copy())
        return selected

    def save(self, directory: str | Path | None = None) -> Path:
        """Save a timestamped figure, per-axis images, table, and archive.

        Write the combined ``projections.png`` overview, per-axis PNGs
        (``plot_axis_x-{name}_y-{name}.png``, 300 dpi), a CSV results table
        (``results.csv``), and a compressed NumPy archive (``data.npz``) below a
        timestamped folder. The table uses CSV because the application has no
        workbook writer.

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
        """

        root = Path.cwd() / "RESULTS" / "XRay" if directory is None else Path(directory)
        folder = root / f"XRay-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        self.domain.resource_limits.validate_output_destination(folder)
        if folder.exists():
            raise FileExistsError(f"X-Ray save destination already exists: {folder}")
        estimated_bytes = self._estimate_save_bytes()
        maximum_bytes = self.domain.resource_limits.maximum_output_bytes
        if estimated_bytes > maximum_bytes:
            raise ValueError(
                f"Box X-Ray save requires an estimated {estimated_bytes:,} bytes; the "
                f"configured maximum_output_bytes is {maximum_bytes:,}"
            )
        root.mkdir(parents=True, exist_ok=True)
        staging = root / f".{folder.name}.{uuid.uuid4().hex}.stage"
        staging.mkdir()
        try:
            self.figure.savefig(staging / "projections.png", dpi=300, bbox_inches="tight")
            self._save_axis_images(staging)
            if self.runtime.projections:
                self.runtime.export_results_table(staging / "results.csv")
            self.runtime.export_npz(staging / "data.npz")
            actual_bytes = sum(path.stat().st_size for path in staging.rglob("*") if path.is_file())
            if actual_bytes > maximum_bytes:
                raise ValueError(
                    f"Box X-Ray save produced {actual_bytes:,} bytes; the configured "
                    f"maximum_output_bytes is {maximum_bytes:,}"
                )
            staging.replace(folder)
        except BaseException:
            if staging.exists() and staging.resolve().parent == root.resolve():
                shutil.rmtree(staging)
            raise
        self.runtime.save_directory = root
        self._set_status(f"Saved to {folder}")
        return folder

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

    def _estimate_save_bytes(self) -> int:
        """Conservatively estimate combined images and numeric/text exports."""
        dpi = 300
        figure_size = self.figure.get_size_inches()
        width = float(figure_size[0])
        height = float(figure_size[1])
        image_bytes = ceil(width * dpi) * ceil(height * dpi) * 4 + 65_536
        if self.axes:
            self.figure.canvas.draw()
            renderer = cast(Any, self.figure.canvas).get_renderer()
            for axes in self.axes.values():
                bbox = axes.get_tightbbox(renderer)
                if bbox is None:
                    continue
                extent = bbox.transformed(self.figure.dpi_scale_trans.inverted())
                image_bytes += ceil(extent.width * dpi) * ceil(extent.height * dpi) * 4 + 65_536
        plan = self.runtime.last_work_plan
        export_bytes = 0 if plan is None else plan.export_byte_estimate
        return image_bytes + export_bytes

    def _save_axis_images(self, folder: Path) -> None:
        """Export one 300-dpi PNG per projection axes, cropped to its bounds.

        Name each file after its design-variable pair.
        """

        if not self.axes:
            return
        self.figure.canvas.draw()
        renderer = cast(Any, self.figure.canvas).get_renderer()
        names = self.domain.get_design_variable_names()
        used_filenames: set[str] = set()
        for pair, axes in self.axes.items():
            bbox = axes.get_tightbbox(renderer)
            if bbox is None:
                continue
            extent = bbox.transformed(self.figure.dpi_scale_trans.inverted())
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
            self.figure.savefig(folder / filename, dpi=300, bbox_inches=extent)

    def show(self, *, block: bool | None = None) -> None:
        """Display the controller figure with the active Matplotlib backend.

        Parameters
        ----------
        block : bool or None, optional
            Value forwarded to :func:`matplotlib.pyplot.show`. ``None`` lets
            Matplotlib choose from the current interactive mode and backend.
        """

        plt.show(block=block)

    def close(self, *, wait: bool | None = None) -> None:
        """Cancel work, join ordinary jobs, and close the owned figure.

        A worker already released by its supervising deadline is not joined;
        its isolated result remains discarded when third-party code returns.
        """
        if self._closed:
            return
        self._closed = True
        if hasattr(self, "_job_timer"):
            self._job_timer.stop()
        self.job_service.shutdown(wait=wait)
        if self.editor_figure is not None:
            for editor in self.editors.values():
                editor.stop_typing()
            plt.close(self.editor_figure)
            self.editor_figure = None
        self._active_job = None
        self._active_job_signature = None
        if hasattr(self, "figure"):
            plt.close(self.figure)

    def _on_close_event(self, _event: Event) -> None:
        """Release an already-closing window without waiting on user callbacks."""
        self.close(wait=False)

    def cancel_background_job(self) -> bool:
        """Request cancellation of the active projection or optimization job.

        Returns
        -------
        bool
            True when an unfinished controller job received the request.
        """
        if self._active_job is None:
            return False
        cancelled = self.job_service.cancel(self._active_job)
        if cancelled:
            self._set_status("Cancelling…")
            self.figure.canvas.draw_idle()
        return cancelled

    def _worker_rng(self) -> np.random.Generator:
        """Reserve a deterministic child generator for one worker job."""
        seed = int(self.rng.integers(0, np.iinfo(np.int64).max))
        return np.random.default_rng(seed)

    def _start_projection_job(self) -> None:
        """Submit isolated projection work without touching Matplotlib off-thread."""
        if self._active_job is not None or self._closed:
            return
        self.last_error = None
        try:
            handle = self.job_service.submit_projection_evaluation(
                self.runtime,
                rng=self._worker_rng(),
            )
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)
            return
        self._active_job = handle
        self._active_job_signature = (self.domain.identity, self.domain.revision)
        self._set_background_controls(False)
        self._set_status("Evaluating projections…")
        self.figure.canvas.draw_idle()

    def _start_optimization_job(self) -> None:
        """Submit isolated optimization work for controller-thread handoff."""
        if self._active_job is not None or self._closed:
            return
        self.last_error = None
        try:
            handle = self.job_service.submit_optimization(
                self.runtime,
                rng=self._worker_rng(),
            )
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)
            return
        self._active_job = handle
        self._active_job_signature = (self.domain.identity, self.domain.revision)
        self._set_background_controls(False)
        self._set_status("Optimizing…")
        self.figure.canvas.draw_idle()

    def poll_jobs(self) -> None:
        """Apply worker messages on the controller's owning event thread."""
        if get_ident() != self._ui_thread_identifier:
            raise RuntimeError("X-Ray job events must be applied on the controller thread")
        for event in self.job_service.poll_events():
            if self._active_job is None or event.handle != self._active_job:
                continue
            if isinstance(event, XRayJobProgress):
                action = (
                    "Optimizing" if event.handle.kind is XRayJobKind.OPTIMIZATION else "Evaluating"
                )
                self._set_status(f"{action}… {event.completed}/{event.total}")
                self.figure.canvas.draw_idle()
                continue
            signature = self._active_job_signature
            self._active_job = None
            self._active_job_signature = None
            self._set_background_controls(True)
            if isinstance(event, XRayJobCancelled):
                self._set_status("Background job cancelled")
            elif isinstance(event, XRayJobTimedOut):
                self.last_error = TimeoutError(
                    f"Background job exceeded {event.timeout_seconds:g} seconds; "
                    "any late isolated result will be discarded"
                )
                self._set_status(str(self.last_error), error=True)
            elif isinstance(event, XRayJobFailed):
                self.last_error = event.error
                self._set_status(str(event.error), error=True)
            elif isinstance(event, XRayJobCompleted):
                if signature != (self.domain.identity, self.domain.revision):
                    self._set_status("Discarded stale background result")
                else:
                    self._apply_background_result(event.result)
            self.figure.canvas.draw_idle()

    def _apply_background_result(
        self,
        result: XRayProjectionJobResult | XRayOptimizationJobResult,
    ) -> None:
        """Commit one isolated result and redraw exclusively on the UI thread."""
        self.runtime.commit_result(result)
        if isinstance(result, XRayProjectionJobResult):
            self.refresh(evaluate=False)
            return
        self._sync_sliders()
        self.refresh(evaluate=False)
        self._start_projection_job()

    def _set_background_controls(self, active: bool) -> None:
        """Enable or disable model-affecting widgets during isolated work."""
        for slider in self.sliders:
            slider.set_active(active)
        for name, button in self.buttons.items():
            button.set_active(not active if name == "cancel" else active)
        if self.qoi_checkboxes is not None:
            self.qoi_checkboxes.active = active

    def _build_figure(self) -> None:
        """Create projection axes, status text, controls, and mouse bindings.

        The axes grid follows ``domain.desired_pairs`` and is sized by the
        configured maximum plots per row. Unused cells are hidden. The method
        also exposes the figure and axes through the runtime for compatibility
        with session-level export and inspection.
        """

        pairs = self.domain.desired_pairs
        count = max(1, len(pairs))
        columns = min(self.domain.maximum_number_of_plots_per_row, count)
        rows = ceil(count / columns)
        control_height = 0.36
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
            bottom=control_height + 0.07,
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
        self._status_artist = self.figure.text(0.07, 0.96, "", fontsize=9, va="top")
        self._build_controls(control_height)
        self.figure.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.figure.canvas.mpl_connect("close_event", self._on_close_event)
        self.figure.canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        self.figure.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key_press)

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
        """Build variable sliders, command buttons, and optional QOI toggles.

        Parameters
        ----------
        control_height : float
            Fraction of figure height reserved beneath the projection grid.
        """

        start = self._variable_page * 6
        visible_variables = self.domain.variables[start : start + 6]
        variable_count = len(visible_variables)
        usable_height = max(0.08, control_height - 0.08)
        spacing = usable_height / max(variable_count, 1)
        slider_height = min(0.025, spacing * 0.65)
        sliders: list[RangeSlider] = []
        for offset, variable in enumerate(visible_variables):
            index = start + offset
            bottom = 0.055 + offset * spacing
            slider_axes = self.figure.add_axes((0.12, bottom, 0.40, slider_height))
            label = (
                f"{variable.display_name} [{variable.unit}]"
                if variable.unit
                else cast(str, variable.display_name)
            )
            slider = RangeSlider(
                slider_axes,
                wrap_text_to_limit(label, 14),
                variable.lower,
                variable.upper,
                valinit=(variable.box_lower, variable.box_upper),
                valfmt="%.12g",
            )
            slider.label.set_fontsize(8)
            slider.valtext.set_fontsize(8)
            slider.on_changed(partial(self._on_slider, index))
            sliders.append(slider)
        self.sliders = tuple(sliders)

        button_y = control_height - 0.045
        for index, (name, label, callback) in enumerate(
            (
                ("update", "Update plot", self._on_update),
                ("optimize", "Optimize", self._on_optimize),
                ("save", "Save", self._on_save),
                ("cancel", "Cancel", lambda event: self.cancel_background_job()),
            )
        ):
            axes = self.figure.add_axes((0.60 + index * 0.095, button_y, 0.085, 0.04))
            button = Button(axes, label)
            button.label.set_fontsize(8)
            button.on_clicked(callback)
            self.buttons[name] = button

        if self.domain.quantities_of_interest:
            height = 0.20
            axes = self.figure.add_axes((0.64, 0.06, 0.33, height), frame_on=True)
            qoi_start = self._qoi_page * 6
            labels = self.domain.get_quantities_of_interest_display_names()[
                qoi_start : qoi_start + 6
            ]
            status = self.domain.get_quantities_of_interest_active_status()[
                qoi_start : qoi_start + 6
            ].tolist()
            self._qoi_widget_status = tuple(status)
            self.qoi_checkboxes = CheckButtons(
                axes, [wrap_text_to_limit(label, 26) for label in labels], status
            )
            for label_artist in self.qoi_checkboxes.labels:
                label_artist.set_fontsize(9)
            self.qoi_checkboxes.on_clicked(self._on_qoi_toggle)
        for index, (name, label, editor_callback) in enumerate(
            (
                ("edit", "Edit [E]", lambda event: self.open_editor()),
                ("variables", "Variables >", lambda event: self._page_controls(True)),
                ("quantities", "QoIs >", lambda event: self._page_controls(False)),
            )
        ):
            axis = self.figure.add_axes((0.60 + index * 0.13, 0.005, 0.12, 0.035))
            button = Button(axis, label)
            button.label.set_fontsize(9)
            button.on_clicked(editor_callback)
            self.buttons[name] = button
        self.runtime.controls = {
            "sliders": self.sliders,
            "buttons": self.buttons,
            "qoi_checkboxes": self.qoi_checkboxes,
        }

    def _rebuild_controls(self) -> None:
        """Remove and recreate controls after a design-space limit change."""

        for slider in self.sliders:
            slider.disconnect_events()
        for button in self.buttons.values():
            button.disconnect_events()
        if self.qoi_checkboxes is not None:
            self.qoi_checkboxes.disconnect_events()
        for slider in self.sliders:
            slider.ax.remove()
        for button in self.buttons.values():
            button.ax.remove()
        if self.qoi_checkboxes is not None:
            self.qoi_checkboxes.ax.remove()
        self.sliders = ()
        self.buttons.clear()
        self.qoi_checkboxes = None
        self._build_controls(0.36)

    def _plot_projection(self, axes: Axes, projection: ProjectionEvaluation) -> None:
        """Scatter one projection using feasibility and requirement classes.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Destination axes for the selected dimension pair.
        projection : ProjectionEvaluation
            Sample coordinates and Boolean physical-feasibility/goodness labels.

        Notes
        -----
        Bad but feasible samples are colored by the worst or a randomly chosen
        active violated requirement, according to the domain configuration.
        """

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
            if "color" in style:
                style.pop("c", None)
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
            if "color" in style:
                style.pop("c", None)
            axes.scatter(projection.samples[mask, x], projection.samples[mask, y], **style)
        axes.legend(**{"fontsize": 8, **dict(self.domain.legend_options)})

    def _bad_requirement_indices(self, projection: ProjectionEvaluation) -> np.ndarray:
        """Choose the QOI used to color each feasible-but-bad sample.

        Parameters
        ----------
        projection : ProjectionEvaluation
            Projection whose corresponding full evaluation contains performance
            deficits by sample and quantity of interest.

        Returns
        -------
        ndarray of shape (n_samples,)
            Zero-based violated-QOI indices. ``-1`` marks rows without usable
            deficit metadata or without a selected active violation.
        """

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
        if deficit.ndim != 2 or deficit.shape[1] < len(quantities) or not quantities:
            return fallback
        deficit = deficit[:, : len(quantities)]
        active = self.domain.get_quantities_of_interest_active_status()
        violations = (deficit > 0) & active
        bad_rows = np.flatnonzero(np.any(violations, axis=1))
        criterion = self.domain.marker_colors_criterion
        if criterion is None:
            return fallback
        if criterion == "worst":
            active_deficit = np.where(active, deficit, -np.inf)
            fallback[bad_rows] = np.argmax(active_deficit[bad_rows], axis=1)
            return fallback
        for row in bad_rows:
            candidates = np.flatnonzero(violations[row])
            fallback[row] = int(self.rng.choice(candidates))
        return fallback

    def _format_axes(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Apply variable limits, labels, units, and a square axes aspect."""

        x, y = pair
        variables = self.domain.variables
        axes.set_xlim(variables[x].lower, variables[x].upper)
        axes.set_ylim(variables[y].lower, variables[y].upper)
        axes.set_xlabel(
            _variable_label(variables[x].display_name, variables[x].unit),
            **cast(dict[str, Any], dict(self.domain.axis_labels_options)),
        )
        axes.set_ylabel(
            _variable_label(variables[y].display_name, variables[y].unit),
            **cast(dict[str, Any], dict(self.domain.axis_labels_options)),
        )
        axes.set_box_aspect(1)

    def _plot_boundaries(self, axes: Axes, pair: tuple[int, int]) -> tuple[Line2D, ...]:
        """Draw and register four draggable solution-box boundary lines.

        Returns the lower/upper vertical lines followed by the lower/upper
        horizontal lines. This stable order is used when synchronizing all
        projections that contain the same design variable.

        A translucent patch is also drawn behind each line, spanning the full
        opposite axis extent and ``patch_relative_width`` of the line's own
        axis range:
        it makes a thin boundary line easier to click and drag.
        """

        x, y = pair
        box = self.domain.solution_box
        style = cast(
            dict[str, Any],
            {
                "color": self.domain.draggable_lines_color,
                "linestyle": "--",
                "linewidth": 1.2,
                **dict(self.domain.plot_options_box),
                **dict(self.domain.plot_options_intervals),
                **dict(self.domain.draggable_line_options),
            },
        )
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
            line.set_picker(6)
            self._boundary_lines[line] = boundary
        return lines

    def _plot_boundary_patch(self, axes: Axes, boundary: _Boundary, position: float) -> None:
        """Draw one draggable-boundary hit-target patch and register it."""

        x_lower, x_upper = axes.get_xlim()
        y_lower, y_upper = axes.get_ylim()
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
            half_width = self.domain.patch_relative_width * (x_upper - x_lower)
            rectangle = Rectangle(
                (position - half_width, y_lower),
                2.0 * half_width,
                y_upper - y_lower,
                **style,
            )
        else:
            half_width = self.domain.patch_relative_width * (y_upper - y_lower)
            rectangle = Rectangle(
                (x_lower, position - half_width),
                x_upper - x_lower,
                2.0 * half_width,
                **style,
            )
        rectangle.set_label("_nolegend_")
        axes.add_patch(rectangle)
        self._boundary_patches[rectangle] = boundary

    def _on_slider(self, variable: int, values: tuple[float, float]) -> None:
        """Update one solution interval after a range-slider movement."""

        if not self._slider_callback_enabled:
            return
        lower, upper = values
        bounds = self.domain.get_design_box()
        bounds[:, variable] = (lower, upper)
        try:
            self.domain.set_solution_box(bounds)
        except Exception as error:
            self.last_error = error
            self._sync_sliders()
            self._set_status(str(error), error=True)
            return
        self._update_boundary_positions()

    def _on_qoi_toggle(self, label: str | None) -> None:
        """Apply a checkbox's active state to its quantity of interest."""

        if label is None or self._active_job is not None:
            return
        if self.qoi_checkboxes is None:
            return
        status = tuple(bool(value) for value in self.qoi_checkboxes.get_status())
        changed = [
            index
            for index, (old, new) in enumerate(zip(self._qoi_widget_status, status, strict=True))
            if old != new
        ]
        for index in changed:
            self.domain.update_quantities_of_interest_active_status(
                status[index], self._qoi_page * 6 + index
            )
        self._sync_qoi_checkboxes()
        self._start_projection_job()

    def _on_update(self, _event: Event) -> None:
        """Handle the update button by evaluating and redrawing projections."""

        self._start_projection_job()

    def _on_optimize(self, _event: Event) -> None:
        """Handle the optimize button by running the controller optimization."""

        self._start_optimization_job()

    def _on_save(self, _event: Event) -> None:
        """Handle the save button while keeping write errors inside the GUI."""

        self.save_safely(self.runtime.save_directory)

    def _on_mouse_press(self, event: MouseEvent) -> None:
        """Start a boundary drag or select the nearest projected design.

        A press within ``patch_relative_width`` of an axes span from a
        solution boundary begins a drag, matching the hit-target width of the
        rendered patch (default 1%). Other
        presses inside a projection select the nearest normalized sample
        through :meth:`select_nearest`.
        """

        if (
            self._active_job is not None
            or event.inaxes not in self.axes.values()
            or event.xdata is None
            or event.ydata is None
        ):
            return
        pair = next(pair for pair, axes in self.axes.items() if axes is event.inaxes)
        variables = self.domain.variables
        relative_width = self.domain.patch_relative_width
        tolerance_x = relative_width * (variables[pair[0]].upper - variables[pair[0]].lower)
        tolerance_y = relative_width * (variables[pair[1]].upper - variables[pair[1]].lower)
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
            self._drag_axes = event.inaxes
        else:
            self.select_nearest(pair, event.xdata, event.ydata)

    def _on_mouse_motion(self, event: MouseEvent) -> None:
        """Move the active boundary while clamping it to valid box limits."""

        boundary = self._active_drag
        if boundary is None or event.inaxes is not self._drag_axes:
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
        """Finish an active drag and refresh classifications for the new box."""

        if self._active_drag is not None:
            self._active_drag = None
            self._drag_axes = None
            self._start_projection_job()

    def _sync_sliders(self) -> None:
        """Copy domain solution bounds into sliders without recursive callbacks."""

        self._slider_callback_enabled = False
        try:
            for slider, variable in zip(
                self.sliders,
                self.domain.variables[self._variable_page * 6 : self._variable_page * 6 + 6],
                strict=True,
            ):
                slider.set_val((variable.box_lower, variable.box_upper))
        finally:
            self._slider_callback_enabled = True

    def _update_boundary_positions(self) -> None:
        """Move every registered line and patch to the domain's current bounds."""

        for line, boundary in self._boundary_lines.items():
            variable = self.domain.variables[boundary.variable]
            value = variable.box_lower if boundary.is_lower else variable.box_upper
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
        self.figure.canvas.draw_idle()

    def _set_status(self, message: str, *, error: bool = False) -> None:
        """Render status text in the normal or error color."""

        artist = cast(Any, self._status_artist)
        artist.set_text(message)
        artist.set_color("C3" if error else "black")

    def _sync_qoi_checkboxes(self) -> None:
        """Synchronize visible checkbox values from authoritative domain state."""
        if self.qoi_checkboxes is None:
            return
        widget = self.qoi_checkboxes
        start = self._qoi_page * 6
        status = tuple(
            bool(value)
            for value in self.domain.get_quantities_of_interest_active_status()[start : start + 6]
        )
        events = widget.eventson
        widget.eventson = False
        try:
            for index, (shown, desired) in enumerate(zip(widget.get_status(), status, strict=True)):
                if shown != desired:
                    widget.set_active(index)
        finally:
            widget.eventson = events
        self._qoi_widget_status = status

    def _page_controls(self, variables: bool) -> None:
        """Cycle a six-row page of readable variables or requirements."""
        if self._active_job is not None:
            return
        if variables:
            self._variable_page = (self._variable_page + 1) % max(
                1, ceil(len(self.domain.variables) / 6)
            )
        else:
            self._qoi_page = (self._qoi_page + 1) % max(
                1, ceil(len(self.domain.quantities_of_interest) / 6)
            )
        self._rebuild_controls()
        self.figure.canvas.draw_idle()

    def _on_key_press(self, event: Event) -> None:
        """Offer keyboard commands; numeric fields support normal TextBox entry."""
        key = getattr(event, "key", None)
        if key == "escape":
            self.cancel_background_job()
        elif self._active_job is None:
            if key == "e":
                self.open_editor()
            elif key == "u":
                self._start_projection_job()
            elif key == "o":
                self._start_optimization_job()
            elif key == "s":
                self.save_safely(self.runtime.save_directory)
            elif key == "right":
                self._page_controls(True)
            elif key == "left":
                self._page_controls(False)

    def open_editor(self, kind: str = "Design", page: int = 0) -> Figure:
        """Open exact numeric editors for configuration and output.

        Parameters
        ----------
        kind : str
            ``Design``, ``QoI``, ``Parameters`` or ``Output`` editor page.
        page : int
            Zero-based page, containing at most six editable records.

        Returns
        -------
        matplotlib.figure.Figure
            Controller-owned editor window. Each Apply button validates the
            entire row atomically; rejected edits restore authoritative values.
        """
        if kind not in {"Design", "QoI", "Parameters", "Output"}:
            raise ValueError("unknown editor kind")
        if page < 0:
            raise ValueError("editor page must be nonnegative")
        if self.editor_figure is None or not plt.fignum_exists(self.editor_figure.number):
            self.editor_figure = plt.figure(figsize=(11, 5.5))
            self.editor_figure.canvas.mpl_connect("key_press_event", self._on_editor_key)
            manager = self.editor_figure.canvas.manager
            if manager is not None:
                manager.set_window_title("X-Ray exact configuration")
        for editor in self.editors.values():
            editor.stop_typing()
        for widget in (*self.editors.values(), *self._editor_buttons):
            widget.disconnect_events()
        figure = self.editor_figure
        figure.clear()
        self.editors.clear()
        self._editor_buttons.clear()
        self._editor_kind, self._editor_page = kind, page
        for index, name in enumerate(("Design", "QoI", "Parameters", "Output")):
            button = Button(figure.add_axes((0.03 + index * 0.17, 0.9, 0.15, 0.065)), name)
            button.on_clicked(partial(self._open_editor_event, name))
            self._editor_buttons.append(button)
        if kind == "Output":
            records: Sequence[Any] = (object(),)
            columns: tuple[str, ...] = ("samples", "directory")
            values = [
                [
                    str(self.domain.number_samples_per_plot or 3000),
                    str(self.runtime.save_directory or Path.cwd() / "RESULTS" / "XRay"),
                ]
            ]
        else:
            source = {
                "Design": self.domain.variables,
                "QoI": self.domain.quantities_of_interest,
                "Parameters": self.domain.parameters,
            }[kind]
            total_pages = max(1, ceil(len(source) / 6))
            page %= total_pages
            self._editor_page = page
            records = source[page * 6 : page * 6 + 6]
            columns = {
                "Design": ("space_lower", "space_upper", "box_lower", "box_upper"),
                "QoI": ("lower", "upper", "color"),
                "Parameters": ("value",),
            }[kind]
            values = []
            for item in records:
                record = cast(Any, item)
                if kind == "Design":
                    values.append(
                        [
                            f"{getattr(record, field):.17g}"
                            for field in ("lower", "upper", "box_lower", "box_upper")
                        ]
                    )
                elif kind == "QoI":
                    values.append(
                        [f"{getattr(record, field):.17g}" for field in ("lower", "upper")]
                        + [", ".join(f"{value:.17g}" for value in record.violation_color)]
                    )
                else:
                    values.append([f"{record.value:.17g}"])
            next_button = Button(
                figure.add_axes((0.78, 0.9, 0.19, 0.065)), f"Page {page + 1}/{total_pages} >"
            )
            next_button.on_clicked(lambda event: self.open_editor(kind, (page + 1) % total_pages))
            self._editor_buttons.append(next_button)
        for offset, (item, row_values) in enumerate(zip(records, values, strict=True)):
            row = page * 6 + offset
            bottom = 0.76 - offset * 0.105
            label = getattr(item, "display_name", "Output")
            figure.text(0.02, bottom + 0.025, f"{row + 1}: {label}", fontsize=9)
            width = 0.65 / len(columns)
            for index, (column, value) in enumerate(zip(columns, row_values, strict=True)):
                axis = figure.add_axes((0.25 + index * width, bottom, width - 0.025, 0.055))
                editor = TextBox(axis, "", initial=value)
                axis.set_title(column.replace("_", " "), fontsize=8)
                self.editors[f"{kind}:{row}:{column}"] = editor
            button = Button(figure.add_axes((0.91, bottom, 0.075, 0.055)), "Apply")
            button.on_clicked(partial(self._apply_editor_event, row))
            self._editor_buttons.append(button)
        self._editor_focus = 0
        figure.text(
            0.03,
            0.025,
            "Tab: next field; Ctrl+Enter: Apply row; Alt+D/Q/P/O: editor; Esc: close.",
            fontsize=10,
        )
        figure.canvas.draw_idle()
        return figure

    def _open_editor_event(self, kind: str, event: Event) -> None:
        """Open the configured editor in response to a button event."""
        self.open_editor(kind)

    def _apply_editor_event(self, row: int, event: Event) -> None:
        """Apply one complete row in response to its button event."""
        self._apply_editor_row(row)

    def _on_editor_key(self, event: Event) -> None:
        """Navigate exact editors by keyboard and apply the focused row."""
        key = getattr(event, "key", None)
        if key in {"alt+d", "alt+q", "alt+p", "alt+o"}:
            self.open_editor(
                {"alt+d": "Design", "alt+q": "QoI", "alt+p": "Parameters", "alt+o": "Output"}[key]
            )
            return
        entries = tuple(self.editors.items())
        if not entries:
            return
        focused = next(
            (index for index, (_, editor) in enumerate(entries) if editor.capturekeystrokes),
            self._editor_focus,
        )
        if key in {"tab", "shift+tab"}:
            for _, editor in entries:
                editor.stop_typing()
            self._editor_focus = (focused + (-1 if key == "shift+tab" else 1)) % len(entries)
            entries[self._editor_focus][1].begin_typing()
        elif key == "ctrl+enter":
            self._apply_editor_row(int(entries[focused][0].split(":")[1]))
        elif key == "escape":
            for _, editor in entries:
                editor.stop_typing()
            if self.editor_figure is not None:
                plt.close(self.editor_figure)
                self.editor_figure = None

    def _apply_editor_row(self, row: int) -> None:
        """Validate a whole editor row and restore rejected values visibly."""
        if self._active_job is not None:
            self._set_status("Wait for the active job before editing", error=True)
            return
        kind = self._editor_kind
        text = {
            key.split(":")[-1]: editor.text
            for key, editor in self.editors.items()
            if key.startswith(f"{kind}:{row}:")
        }
        try:
            if kind == "Design":
                variables = list(self.domain.variables)
                variables[row] = replace(
                    variables[row],
                    lower=float(text["space_lower"]),
                    upper=float(text["space_upper"]),
                    box_lower=float(text["box_lower"]),
                    box_upper=float(text["box_upper"]),
                )
                self.domain.set_design_variables(variables)
                self._rebuild_controls()
                self.refresh()
            elif kind == "QoI":
                color = tuple(float(value.strip()) for value in text["color"].split(","))
                quantities = list(self.domain.quantities_of_interest)
                quantities[row] = replace(
                    quantities[row],
                    lower=float(text["lower"]),
                    upper=float(text["upper"]),
                    violation_color=cast(tuple[float, float, float], color),
                )
                if hasattr(self.domain.evaluator, "evaluate") and (
                    quantities[row].lower != self.domain.quantities_of_interest[row].lower
                    or quantities[row].upper != self.domain.quantities_of_interest[row].upper
                ):
                    raise ValueError(
                        "measure limits are unavailable for normalized-deficit evaluators"
                    )
                self.domain.set_quantities_of_interest(quantities)
                self.refresh()
            elif kind == "Parameters":
                self.set_parameter(row, float(text["value"]))
            else:
                count = int(text["samples"])
                destination = Path(text["directory"]).expanduser()
                self.domain.resource_limits.validate_output_destination(destination / "data.npz")
                self.domain.update_points_per_figure(count)
                self.runtime.save_directory = destination
                self.refresh()
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)
        finally:
            self.open_editor(kind, self._editor_page)


def create_xray_gui(
    domain_configuration: XRayDomain,
    gui_runtime_state: XRaySession | None = None,
    *,
    show: bool = True,
    block: bool | None = None,
    rng: np.random.Generator | None = None,
    synchronous_initial: bool | None = None,
) -> XRayController:
    """Create a validated Box X-Ray GUI controller.

    Parameters
    ----------
    domain_configuration : XRayDomain
        Design variables, quantities of interest, mapping, solution box, and
        visualization options for the session.
    gui_runtime_state : XRaySession, optional
        Existing session to reuse. If omitted, a new session is constructed for
        ``domain_configuration``. An injected session is rebound to the supplied
        domain before controller construction.
    show : bool, default=True
        Display the figure while initial work runs. Set false for tests, headless rendering,
        or embedding in another application.
    block : bool or None, optional
        Blocking behavior forwarded to :meth:`XRayController.show` when
        ``show`` is true.
    rng : numpy.random.Generator, optional
        Generator for projection sampling and optimization. A fresh generator
        is created when omitted. Background submission advances it to draw a
        child seed; synchronous sampling also advances the supplied generator.
    synchronous_initial : bool or None, optional
        Complete initial evaluation before returning when true. False submits
        it in the background. None selects false for ``show=True`` and true
        for ``show=False``. Inspect ``ready``, ``active_job`` and ``last_error``;
        headless asynchronous callers apply queue messages with ``poll_jobs``.

    Returns
    -------
    XRayController
        Controller with its figure and controls initialized; initial evidence
        is ready after synchronous work or successful queue commitment.

    Raises
    ------
    TypeError
        If ``domain_configuration`` is not :class:`XRayDomain` or
        ``gui_runtime_state`` is neither :class:`XRaySession` nor ``None``.
    ValueError
        If the domain has no design variables or contains invalid state.
    """

    if not isinstance(domain_configuration, XRayDomain):
        raise TypeError("domain_configuration must be XRayDomain")
    runtime = XRaySession(domain_configuration) if gui_runtime_state is None else gui_runtime_state
    if not isinstance(runtime, XRaySession):
        raise TypeError("gui_runtime_state must be XRaySession or None")
    runtime.bind_domain(domain_configuration)
    controller = XRayController(
        domain_configuration,
        runtime,
        np.random.default_rng() if rng is None else rng,
        synchronous_initial=not show if synchronous_initial is None else synchronous_initial,
    )
    if show:
        controller.show(block=block)
    return controller


def main(argv: Sequence[str] | None = None) -> int:
    """Open the interactive Box X-Ray window for a workbook-configured problem.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments without the program name. ``sys.argv[1:]`` is
        parsed when omitted.

    Returns
    -------
    int
        Process exit status; zero once the interactive window is closed.

    The workbook is parsed with
    :func:`~designopt.sso.xray.parse_xray_workbook` and bound to the evaluator
    named by ``--evaluator``, which must be importable from the running
    environment. Following the library convention, the projection generator is
    unseeded unless ``--seed`` is given.
    """

    parser = argparse.ArgumentParser(
        prog="designopt-xray",
        description="Open the interactive Box X-Ray window for a workbook-configured problem.",
    )
    parser.add_argument(
        "workbook",
        help="Path to the five-sheet Box X-Ray .xlsx workbook describing the problem.",
    )
    parser.add_argument(
        "--evaluator",
        required=True,
        metavar="MODULE:ATTRIBUTE",
        help="Import reference of the system evaluator bound to the parsed domain.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the projection generator; omitted draws a fresh unseeded generator.",
    )
    arguments = parser.parse_args(argv)
    evaluator = _import_evaluator(arguments.evaluator)
    domain, session = parse_xray_workbook(arguments.workbook, evaluator=evaluator)
    controller = create_xray_gui(
        domain,
        session,
        show=False,
        rng=np.random.default_rng(arguments.seed),
        synchronous_initial=False,
    )
    try:
        controller.show(block=True)
    finally:
        controller.close(wait=False)
    return 0


def _variable_label(name: str | None, unit: str) -> str:
    """Format an axes label with an optional display name and bracketed unit."""

    label = "" if name is None else name
    return f"{label} [{unit}]" if unit else label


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
        X-Ray helper.

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    ValueError
        If ``character_limit`` is Boolean, non-integral, or less than one.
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
