"""Display solution-box projections and controls in a Matplotlib graphical user interface (GUI).

Bind an XRayDomain configuration to an XRaySession. Evaluate or optimize the box, move bounds,
activate requirements, and inspect samples.
Export current projection and optimization evidence with the figures.
The engine retains model configuration and numeric evidence. XRayViewState retains windows and
controls.
A rendering implementation without a display supports tests, batch rendering, and use inside another
application.
Recorded evidence cannot capture hidden state inside custom model functions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from math import ceil
from pathlib import Path
from threading import get_ident
from typing import Any, cast
from weakref import WeakValueDictionary

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import Event, MouseEvent, TimerBase
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, CheckButtons, RangeSlider, TextBox

from designopt.sso.models import ProjectionEvaluation
from designopt.sso.xray import (
    XRayDomain,
    XRayOptimizationResult,
    XRayProjectionResult,
    XRaySession,
    parse_xray_workbook,
)
from designopt.xray._services import _filename_component, _import_evaluator, _record_index

from ._editor import _design_editor_record, _qoi_editor_record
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
from ._rendering import XRayRenderPlan, XRayRenderPolicy
from ._view import XRayViewState, _Boundary

type SelectionCallback = Callable[[np.ndarray], None]

_SESSION_CONTROLLERS: WeakValueDictionary[int, XRayController] = WeakValueDictionary()


@dataclass(eq=False, slots=True, weakref_slot=True)
class XRayController:
    """Coordinate an X-Ray domain, session, and Matplotlib graphical user interface (GUI).

    An interactive rendering implementation supports sliders, draggable bounds, sample selection,
    requirement
    activation, optimization, and export.
    Matplotlib's Agg implementation renders pixels and exports images without a window system.
    Quantities of interest (QoIs) are model outputs with configured acceptance limits.
    The controller stores view handles separately from engine evidence.
    Synchronous work finishes before its method returns. Asynchronous work continues after return.
    A seed initializes a random generator. Its state records the position in its sequence of draws.

    Parameters
    ----------
    domain : XRayDomain
        Changeable domain configuration containing variables, quantities of
        interest, solution/design boxes, and display options.
    runtime : XRaySession
        Evaluation and optimization state associated with ``domain``.
    rng : numpy.random.Generator, optional
        Random generator used for projection samples, requirement-color
        selection, and box optimization.
    selection_callbacks : list of callable, optional
        Observers called with a defensive copy of a selected full design.
    job_service : XRayJobService, optional
        Worker service owned and shut down by this controller.
    render_policy : XRayRenderPolicy, optional
        Canvas and export admission policy, separate from numerical engine limits.
    synchronous_initial : bool, default=True
        Whether direct controller construction completes its first evaluation before returning.
        The public factory selects its default from show instead.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
        Figure owned by this controller.
    axes : dict[tuple[int, int], matplotlib.axes.Axes]
        Projection axes keyed by zero-based design-variable pairs.
    sliders : tuple[matplotlib.widgets.RangeSlider, ...]
        Solution-bound sliders for the current variable page, with at most six per page.
        Change the variable page to access the remaining design variables.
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
    caller without a display uses ``poll_jobs()``. The supplied random number generator (RNG)
    advances during
    synchronous work. Background submission advances it to draw a child seed
    and uses an independently seeded worker generator.
    Model work runs one computation at a time. Widgets submit background jobs. The public
    methods that edit model inputs or evaluate (the ``set_*`` methods, ``refresh`` with
    evaluation, and ``optimize``) work synchronously and raise ``RuntimeError`` while a
    background job runs. The job evaluates a copy of the earlier inputs with the same model
    object, so a second evaluation would call that model from two threads at once.
    A session owns one controller at a time. Reusing a session closes its previous
    controller before binding the new domain. Earlier windows and worker events
    therefore cannot change replacement session evidence.
    Controllers use identity equality and hashing. Callback registries can therefore retain
    weak references to these mutable owners without hashing their arrays or session fields.
    """

    domain: XRayDomain
    runtime: XRaySession
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    selection_callbacks: list[SelectionCallback] = field(default_factory=list)
    job_service: XRayJobService = field(default_factory=XRayJobService, repr=False)
    view: XRayViewState = field(init=False, default_factory=XRayViewState)
    render_policy: XRayRenderPolicy = field(default_factory=XRayRenderPolicy)
    last_render_plan: XRayRenderPlan | None = field(init=False, default=None)
    _job_timer: TimerBase = field(init=False)
    _active_job: XRayJobHandle | None = field(init=False, default=None)
    _ui_thread_identifier: int = field(init=False)
    _closed: bool = field(init=False, default=False)

    synchronous_initial: bool = True

    def __post_init__(self) -> None:
        """Validate domain state, build controls, and evaluate projections."""

        if not self.domain.variables:
            raise ValueError("Box X-Ray GUI requires at least one design variable")
        if not isinstance(self.render_policy, XRayRenderPolicy):
            raise TypeError("render_policy must be XRayRenderPolicy")
        self._ui_thread_identifier = get_ident()
        previous_controller = _SESSION_CONTROLLERS.get(id(self.runtime))
        if previous_controller is not None:
            previous_controller.close(wait=False)
        _SESSION_CONTROLLERS[id(self.runtime)] = self
        self.runtime.bind_domain(self.domain)
        try:
            self._build_figure()
            self._job_timer = self.figure.canvas.new_timer(interval=50)
            self._job_timer.add_callback(self.poll_jobs)
            self._job_timer.start()
            self.refresh(evaluate=self.synchronous_initial)
            if not self.synchronous_initial:
                self._start_job(XRayJobKind.PROJECTION_EVALUATION)
        except Exception:
            self.close()
            raise

    @property
    def figure(self) -> Figure:
        """Return the main figure owned by this controller.

        Raise RuntimeError if construction has not created the figure.

        Returns
        -------
        matplotlib.figure.Figure
            Main window handle retained by the view state.

        Raises
        ------
        RuntimeError
            If the main figure is unavailable before construction or after closure.
        """
        if self.view.figure is None:
            raise RuntimeError("X-Ray figure has not been constructed")
        return self.view.figure

    @property
    def axes(self) -> dict[tuple[int, int], Axes]:
        """Return projection axes indexed by zero-based variable pairs.

        The returned dictionary belongs to this controller's view state.

        Returns
        -------
        dict[tuple[int, int], matplotlib.axes.Axes]
            Current projection axes, keyed by their zero-based variable pairs.
        """
        return self.view.axes

    @property
    def sliders(self) -> tuple[RangeSlider, ...]:
        """Return the solution-bound sliders on the current variable page.

        The view state retains the widgets and their configured functions.

        Returns
        -------
        tuple[matplotlib.widgets.RangeSlider, ...]
            Current-page sliders in their configured variable order.
        """
        return self.view.sliders

    @property
    def buttons(self) -> dict[str, Button]:
        """Return this controller's command buttons by name.

        The view state owns these Matplotlib widgets.

        Returns
        -------
        dict[str, matplotlib.widgets.Button]
            Current command and navigation widgets, keyed by controller command names.
        """
        return self.view.buttons

    @property
    def qoi_checkboxes(self) -> CheckButtons | None:
        """Return the visible quantity-of-interest (QoI) activation checkboxes, or None.

        The view state owns this widget; the domain stores the active requirement flags.

        Returns
        -------
        matplotlib.widgets.CheckButtons or None
            Current-page activation widget, or None when no activation widget is retained.
        """
        return self.view.qoi_checkboxes

    @property
    def editor_figure(self) -> Figure | None:
        """Return the retained configuration-editor figure, or None.

        The controller owns the editor window separately from the main figure.

        Returns
        -------
        matplotlib.figure.Figure or None
            Retained editor handle, or None before opening or after controller-managed closure.

        Notes
        -----
        External window closure can leave its handle retained. open_editor checks whether that
        figure still exists before recreating the editor.
        """
        return self.view.editor_figure

    @property
    def editors(self) -> dict[str, TextBox]:
        """Return the current numeric and text editor fields by their keys.

        The view state stores these fields for complete-row validation.

        Returns
        -------
        dict[str, matplotlib.widgets.TextBox]
            Current-page fields keyed by editor kind, record index, and field name.
        """
        return self.view.editors

    @property
    def last_error(self) -> Exception | None:
        """Return the most recent recoverable controller error, or None.

        Evaluation, rendering, optimization, and safe-export operations store failures in view
        state.

        Returns
        -------
        Exception or None
            Retained recoverable failure, or None after successful recovery or error clearing.
        """
        return self.view.last_error

    @property
    def active_job(self) -> XRayJobHandle | None:
        """Return the active background-job handle, or None.

        The handle identifies the queue messages that this controller can apply.

        Returns
        -------
        XRayJobHandle or None
            Current background operation, or None when no controller job is active.
        """

        return self._active_job

    @property
    def ready(self) -> bool:
        """Return whether current projection evidence is ready for use.

        Require an open controller, no active job, no recorded error, and nonempty projections.
        Projection identity and revision must match the current domain.

        Returns
        -------
        bool
            Whether retained samples can support current selection and projection exports.

        Notes
        -----
        Identity and revision detect domain replacement and recorded edits. Declared producing
        inputs also detect model changes that bypass domain setters. Hidden model state remains
        unverifiable unless the model declares it.
        """
        return (
            not self._closed
            and self.active_job is None
            and self.view.last_error is None
            and bool(self.runtime.projections)
            and self.runtime.is_current("projection")
            and bool(self.runtime.result_configuration_status("projection")["inputs_match"])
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

        Raises
        ------
        ValueError
            If the current canvas exceeds rendering or domain memory limits.
        RuntimeError
            If ``evaluate`` is true while a background job runs.

        Notes
        -----
        Model errors are captured in :attr:`last_error` and shown in the status
        area so an interactive window remains usable. They are not re-raised.
        Redrawing cached evidence moves boundaries without resampling. Edited numerical inputs
        therefore leave those samples historical until evaluation replaces them.
        """

        if evaluate:
            self._require_no_active_job()
        self.view.last_error = None
        self._admit_canvas()
        self._sync_qoi_checkboxes()
        if evaluate:
            try:
                projections = self.runtime.evaluate_projections(rng=self.rng)
            except Exception as error:  # Retain the error so the window remains available for
                # correction.
                self.view.last_error = error
                projections = ()
        else:
            projections = self.runtime.projections
        projection_map = {item.dimensions: item for item in projections}
        self.view._boundary_lines.clear()
        self.view._boundary_patches.clear()
        vertical: dict[int, list[Line2D]] = {
            index: [] for index in range(len(self.domain.variables))
        }
        horizontal: dict[int, list[Line2D]] = {
            index: [] for index in range(len(self.domain.variables))
        }
        for pair, axes in self.view.axes.items():
            axes.clear()
            projection = projection_map.get(pair)
            if projection is not None:
                try:
                    self._plot_projection(axes, projection)
                except Exception as error:
                    self.view.last_error = error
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
        self.view.draggable_vertical_lines = {
            index: tuple(lines) for index, lines in vertical.items()
        }
        self.view.draggable_horizontal_lines = {
            index: tuple(lines) for index, lines in horizontal.items()
        }
        if self.view.last_error is None:
            if projections and not self.runtime.is_current("projection"):
                self._set_status("Cached projections are stale; refresh before saving")
            else:
                self._set_status(f"{len(projections)} projections ready")
        else:
            self._set_status(str(self.view.last_error), error=True)
        self.figure.canvas.draw_idle()
        return projections

    def optimize(self) -> None:
        """Run box Solution Space Optimization (SSO), update sliders, and evaluate the new
        projections.

        Optimization changes the session's solution box. Store failures in last_error and show them
        in the status area.
        Catching these failures keeps the graphical user interface (GUI) available for correction.
        Exploration grows the box before sampling; consolidation samples its current bounds.
        Trimming uses sampled requirement violations, so unsampled feasibility remains unproved.
        Raise ``RuntimeError`` while a background job runs.
        """

        self._require_no_active_job()
        self._set_status("Optimizing…")
        self.figure.canvas.draw_idle()
        try:
            self.runtime.optimize(rng=self.rng)
            self._sync_sliders()
            self.refresh()
        except Exception as error:  # Keep the graphical user interface usable after a model
            # failure.
            self.view.last_error = error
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
        TypeError
            If ``variable`` is not a non-Boolean integer.
        ValueError
            If ``variable`` is outside the configured design dimensions.
            Also raised if the interval violates the domain's box constraints.
        RuntimeError
            If a background job runs; see the class notes.
        """

        variable = _record_index(variable, len(self.domain.variables), name="variable")
        self._require_no_active_job()
        bounds = self.domain.solution_box.as_array()
        bounds[:, variable] = (lower, upper)
        self.domain.set_solution_box(bounds)
        self._sync_sliders()
        self.refresh()

    def set_design_space(self, variable: int, lower: float, upper: float) -> None:
        """Set one design-space interval and rebuild the graphical user interface (GUI) controls.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            New outer design-space bounds. They must continue to contain the
            current solution interval.

        Raises
        ------
        TypeError
            If ``variable`` is not a non-Boolean integer.
        ValueError
            If ``variable`` is outside the configured design dimensions.
            Also raised if the new design space excludes part of the solution box or fails
            lower-level domain validation.
        RuntimeError
            If a background job runs; see the class notes.
        """

        variable = _record_index(variable, len(self.domain.variables), name="variable")
        self._require_no_active_job()
        current = self.domain.variables[variable]
        if lower > current.box_lower or upper < current.box_upper:
            raise ValueError("new design space must continue to contain the solution box")
        variables = list(self.domain.variables)
        variables[variable] = replace(current, lower=lower, upper=upper)
        self.domain.set_design_variables(variables)
        self._rebuild_controls()
        self.refresh()

    def set_qoi_limits(self, quantity: int, lower: float, upper: float) -> None:
        """Set one raw-measure quantity-of-interest acceptance interval and redraw.

        Require an ordinary evaluator callable or a response method returning raw measures.
        Evaluators with an evaluate method control their own deficit conversion.
        They reject this edit.

        Parameters
        ----------
        quantity : int
            Zero-based quantity-of-interest index.
        lower, upper : float
            Inclusive acceptable limits. The lower limit must not exceed the
            upper limit.

        Raises
        ------
        TypeError
            If ``quantity`` is not a non-Boolean integer.
        ValueError
            If ``quantity`` does not identify a configured quantity of interest (QoI).
            Also raised if ``lower`` exceeds ``upper`` or a limit is otherwise invalid.
            Evaluators with an ``evaluate`` method also reject changes to measure limits.
        RuntimeError
            If a background job runs; see the class notes.

        Notes
        -----
        A raw measure is an original model output. The domain compares it with these limits
        to obtain a normalized deficit. A deficit at or below zero satisfies its requirement.
        An evaluator's ``evaluate`` method already supplies deficits. Its owner controls the
        underlying limits, so changing displayed measure limits cannot change that conversion.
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
        """Enable or disable one quantity of interest and refresh labels.

        Parameters
        ----------
        quantity : int
            Zero-based quantity-of-interest (QoI) index.
        active : bool
            Whether this requirement participates in goodness classification.

        Raises
        ------
        TypeError
            If quantity is not a non-Boolean integer or active is not Boolean.
        ValueError
            If quantity is outside the configured requirements.
        RuntimeError
            If a background job runs; see the class notes.

        Notes
        -----
        The domain records requirement activation as a model-input edit. Re-evaluation computes
        labels under the new active set instead of presenting previous labels as current.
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
        """Set one shared model parameter and redraw function-based mappings.

        Parameters
        ----------
        parameter : int
            Zero-based design-parameter index.
        value : float
            Replacement parameter value passed to subsequent mapping calls.

        Raises
        ------
        TypeError
            If parameter is not a non-Boolean integer.
        ValueError
            If parameter is outside the configured records or value is not finite.
        RuntimeError
            If a background job runs; see the class notes.

        Notes
        -----
        The parameter belongs to every sampled design. A change can affect all raw quantities,
        so refresh requests complete new projections rather than editing cached labels alone.
        """

        parameter = _record_index(parameter, len(self.domain.parameters), name="parameter")
        self._require_no_active_job()
        parameters = list(self.domain.parameters)
        parameters[parameter] = replace(parameters[parameter], value=float(value))
        self.domain.set_system_parameters(parameters)
        self.refresh()

    def select_nearest(self, pair: tuple[int, int], x: float, y: float) -> np.ndarray | None:
        """Select the projected sample nearest an axes coordinate.

        Show the clicked pair's named coordinates first, followed by up to two named quantities.
        Raw measures show their configured units. Normalized deficits are dimensionless.
        Report counts of omitted design coordinates and quantities. Retain all selected arrays.
        The independent row arrays are defensive copies: editing a returned row cannot change
        retained selection data. Functions called after selection are callbacks.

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
            projection is unavailable, stale, or contains no samples. An active job also
            prevents selection.

        Notes
        -----
        Distance is normalized by each plotted design-space length, preventing
        a large-unit variable from dominating selection. Registered configured functions
        each receive their own copy of the selected row.
        Replacing projection evidence clears the retained selection and its quantities.
        """

        if not self.ready:
            return None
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
        self.runtime.selected_values = selected.copy()
        metadata = projection.evaluator_output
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
            values = np.asarray(getattr(projection, name))
            quantities[name] = values[row].copy()
        self.runtime.selected_quantities = quantities
        shown_coordinates: list[str] = []
        for index in pair:
            variable = self.domain.variables[index]
            label = _variable_label(variable.display_name, variable.unit)
            shown_coordinates.append(f"{label}={selected[index]:.17g}")
        text = ", ".join(shown_coordinates)
        if selected.size > 2:
            text += f" (+{selected.size - 2} design values)"
        raw = quantities["performance_measure"]
        values = cast(np.ndarray, quantities["performance_deficit"] if raw is None else raw)
        prefix = "normalized deficits (dimensionless)" if raw is None else "measures"
        shown_quantities: list[str] = []
        for index, value in enumerate(values[:2]):
            if index < len(self.domain.quantities_of_interest):
                quantity = self.domain.quantities_of_interest[index]
                unit = "" if raw is None else quantity.unit
                label = _variable_label(quantity.display_name, unit)
            else:
                label = f"quantity_{index + 1}"
            shown_quantities.append(f"{label}={value:.17g}")
        if shown_quantities:
            text += "\n" + prefix + ": " + ", ".join(shown_quantities)
        if values.size > 2:
            text += f" (+{values.size - 2} quantities)"
        self._set_status(text)
        for callback in self.selection_callbacks:
            callback(selected.copy())
        return selected

    def save(self, directory: str | Path | None = None) -> Path:
        """Save a timestamped combined figure, per-axis images, results table, and numeric archive.

        Require current projection evidence and a current result for any retained optimization.
        Write ``projections.png`` and one Portable Network Graphics (PNG) image per projection.
        Per-axis filenames are ``plot_axis_x-{name}_y-{name}.png``; export resolution defaults to
        300 dots per inch.
        Write a comma-separated values (CSV) table to
        ``results.csv`` and a compressed NumPy archive to ``data.npz``.

        This application has no workbook writer, so its table uses CSV.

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
        ValueError
            If retained evidence is stale or rendering, destination, or output limits reject export.

        Notes
        -----
        Admission estimates rendering buffers and scientific output before writing. Image
        compression and metadata make the final file size uncertain. A staged folder therefore
        checks actual combined bytes before renaming complete output into the destination.
        Failed writers remove their staging folder and do not publish an incomplete export.
        """

        self.runtime.validate_export()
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
        with _staged_export(folder, maximum_bytes=maximum_bytes) as staging:
            self.figure.savefig(staging / "projections.png", dpi=self.render_policy.export_dpi)
            self._save_axis_images(staging)
            if self.runtime.projections:
                self.runtime.export_results_table(staging / "results.csv")
            self.runtime.export_npz(staging / "data.npz")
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
            self.view.last_error = error
            self._set_status(str(error), error=True)
            return None

    def discard_optimization(self) -> None:
        """Discard previous optimizer evidence without changing manual bounds or samples.

        If a job is active, retain all evidence and report that the caller must wait.
        Otherwise clear optimization and its producing metadata, then redraw cached projections.
        Projection freshness remains independent: removing a historical optimizer result permits
        a combined export only when the retained projections themselves are current.
        """
        if self.active_job is not None:
            self._set_status("Wait for the active job before discarding optimization", error=True)
            return
        self.runtime.discard_optimization()
        self.refresh(evaluate=False)
        self._set_status("Previous optimization discarded; current projections preserved")

    def _estimate_save_bytes(self) -> int:
        """Estimate combined image, numeric, and text output before allocating export buffers.

        Check the current canvas, full export canvas, and each cropped axes against raster limits.
        Add their uncompressed pixel bytes, a file-format allowance, and the engine export estimate.
        The pixel calculation bounds controlled rendering work; it cannot predict compression or
        arbitrary writer metadata exactly. The staged export also checks actual file bytes.
        """
        current_plan = self._admit_canvas()
        dpi = self.render_policy.export_dpi
        figure_size = self.figure.get_size_inches()
        width = float(figure_size[0])
        height = float(figure_size[1])
        export_plan = self.render_policy.plan(
            len(self.axes),
            width,
            height,
            dpi=dpi,
            memory_limit=self.domain.resource_limits.maximum_memory_estimate_bytes,
            current_raster_bytes=current_plan.raster_bytes,
        )
        image_bytes = export_plan.raster_bytes + 65_536
        if self.view.axes:
            self.figure.canvas.draw()
            renderer = cast(Any, self.figure.canvas).get_renderer()
            for axes in self.view.axes.values():
                bbox = axes.get_tightbbox(renderer)
                if bbox is None:
                    continue
                extent = bbox.transformed(self.figure.dpi_scale_trans.inverted())
                axis_plan = self.render_policy.plan(
                    1,
                    extent.width,
                    extent.height,
                    dpi=dpi,
                    memory_limit=self.domain.resource_limits.maximum_memory_estimate_bytes,
                    current_raster_bytes=current_plan.raster_bytes,
                )
                image_bytes += axis_plan.raster_bytes + 65_536
        result = self.runtime.projection_result
        export_bytes = 0 if result is None else result.work_plan.export_byte_estimate
        return image_bytes + export_bytes

    def _save_axis_images(self, folder: Path) -> None:
        """Save one cropped Portable Network Graphics (PNG) image for each projection.

        Use render_policy.export_dpi, which defaults to 300 dots per inch (DPI).
        Name files after their variable pairs.
        Filter invalid filename characters and add indices when names would collide.
        """

        if not self.view.axes:
            return
        self.figure.canvas.draw()
        renderer = cast(Any, self.figure.canvas).get_renderer()
        names = tuple(item.name for item in self.domain.variables)
        used_filenames: set[str] = set()
        for pair, axes in self.view.axes.items():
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
            self.render_policy.plan(
                1,
                extent.width,
                extent.height,
                dpi=self.render_policy.export_dpi,
                memory_limit=self.domain.resource_limits.maximum_memory_estimate_bytes,
                current_raster_bytes=self._admit_canvas().raster_bytes,
            )
            self.figure.savefig(
                folder / filename, dpi=self.render_policy.export_dpi, bbox_inches=extent
            )

    def show(self, *, block: bool | None = None) -> None:
        """Display the controller figure with the active Matplotlib rendering implementation.

        Parameters
        ----------
        block : bool or None, optional
            Value forwarded to :func:`matplotlib.pyplot.show`. ``None`` lets
            Matplotlib choose from the current interactive mode and rendering implementation.
        """

        plt.show(block=block)

    def close(self, *, wait: bool | None = None) -> None:
        """Request cancellation and close the controller's main and editor windows.

        By default, wait for the worker until it returns or the job deadline passes.
        A model function that runs past the deadline can continue, but its isolated result
        is discarded. Use ``wait`` to override the waiting rule.

        Closing the figures releases their graphical resources. This is resource cleanup.

        Parameters
        ----------
        wait : bool | None, optional
            True waits until the worker returns, False does not wait, and None waits at most
            until the job deadline.

        Notes
        -----
        Clear owned window and control references and unregister this session owner. Repeated
        closure returns immediately. A worker uses isolated evidence, so a late return cannot
        commit into the closed controller or its replacement.
        """
        if self._closed:
            return
        self._closed = True
        if _SESSION_CONTROLLERS.get(id(self.runtime)) is self:
            del _SESSION_CONTROLLERS[id(self.runtime)]
        if hasattr(self, "_job_timer"):
            self._job_timer.stop()
            self._job_timer.remove_callback(self.poll_jobs)
        self.job_service.shutdown(wait=wait)
        if self.view.editor_figure is not None:
            for editor in self.view.editors.values():
                editor.stop_typing()
            plt.close(self.view.editor_figure)
            self.view.editor_figure = None
        self._active_job = None
        if self.view.figure is not None:
            plt.close(self.view.figure)
            self.view.figure = None
        self.view.axes.clear()
        self.view.controls.clear()
        self.view.draggable_vertical_lines.clear()
        self.view.draggable_horizontal_lines.clear()
        self.view._boundary_lines.clear()
        self.view._boundary_patches.clear()
        self.view.buttons.clear()
        self.view.editors.clear()
        self.view._editor_buttons.clear()
        self.view.sliders = ()
        self.view.qoi_checkboxes = None
        self.view._status_artist = None
        self.view._active_drag = None
        self.view._drag_axes = None

    def _on_close_event(self, _event: Event) -> None:
        """Release an already-closing window without waiting on user functions."""
        self.close(wait=False)

    def cancel_background_job(self) -> bool:
        """Request cancellation of the active projection or optimization job.

        Returns
        -------
        bool
            True when an unfinished controller job received the request.

        Notes
        -----
        Cancellation is cooperative: projection work checks the request between variable pairs.
        Optimization can finish internally, but its proposal is discarded after cancellation.
        """
        if self._active_job is None:
            return False
        cancelled = self.job_service.cancel(self._active_job)
        if cancelled:
            self._set_status("Cancelling…")
            self.figure.canvas.draw_idle()
        return cancelled

    def _worker_rng(self) -> np.random.Generator:
        """Create a repeatable random generator for one worker job.

        Draw its seed from the controller generator, then let the worker advance only its own
        generator.
        """
        seed = int(self.rng.integers(0, np.iinfo(np.int64).max))
        return np.random.default_rng(seed)

    def _require_no_active_job(self) -> None:
        """Raise RuntimeError while a background job evaluates the model.

        The worker evaluates a copy of the inputs with the same model object. A synchronous
        evaluation at the same time would call that model from two threads, and an input
        edit would make the running job obsolete. Widgets are disabled during a job for the
        same reason.
        """
        if self._active_job is not None:
            raise RuntimeError(
                "an X-Ray background job is running; wait for it or cancel it before model work"
            )

    def _start_job(self, kind: XRayJobKind) -> None:
        """Submit projection evaluation or optimization to the background worker.

        Widgets, shortcuts, editor rows, and a committed optimization all request new model
        work through this one method. Ignore the request while a job runs or after closure.
        Reserve a worker generator, disable the controls that change model inputs, and report
        submission errors in the status. All Matplotlib updates stay on the controller thread.
        """
        if self._active_job is not None or self._closed:
            return
        self.view.last_error = None
        try:
            if kind is XRayJobKind.OPTIMIZATION:
                handle = self.job_service.submit_optimization(self.runtime, rng=self._worker_rng())
            else:
                handle = self.job_service.submit_projection_evaluation(
                    self.runtime, rng=self._worker_rng()
                )
        except Exception as error:
            self.view.last_error = error
            self._set_status(str(error), error=True)
            return
        self._active_job = handle
        self._set_background_controls(False)
        self._set_status(
            "Optimizing…" if kind is XRayJobKind.OPTIMIZATION else "Evaluating projections…"
        )
        self.figure.canvas.draw_idle()

    def poll_jobs(self) -> None:
        """Read worker events and apply them on the controller thread.

        Ignore events for other jobs. Discard a completed result quietly when the domain
        identity or revision differs from the result's producing domain; a direct domain
        edit during the job causes this. Store failures in last_error and restore the
        controls after a final event.
        A revision counts changes to model inputs. Comparing revisions prevents accepting outdated
        results.
        """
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
            self._active_job = None
            self._set_background_controls(True)
            if isinstance(event, XRayJobCancelled):
                self._set_status("Background job cancelled")
            elif isinstance(event, XRayJobTimedOut):
                self.view.last_error = TimeoutError(
                    f"Background job exceeded {event.timeout_seconds:g} seconds; "
                    "its result was discarded"
                )
                self._set_status(str(self.view.last_error), error=True)
            elif isinstance(event, XRayJobFailed):
                self.view.last_error = event.error
                self._set_status(str(event.error), error=True)
            elif isinstance(event, XRayJobCompleted):
                result = event.result
                if (result.domain_identity, result.domain_revision) != (
                    self.domain.identity,
                    self.domain.revision,
                ):
                    self._set_status("Discarded stale background result")
                else:
                    try:
                        self._apply_background_result(result)
                    except Exception as error:
                        self.view.last_error = error
                        self._set_status(str(error), error=True)
            self.figure.canvas.draw_idle()

    def _apply_background_result(
        self,
        result: XRayProjectionResult | XRayOptimizationResult,
    ) -> None:
        """Store a validated worker result and redraw on the graphical user interface (GUI) thread.

        Projection results redraw cached samples. Optimization results update sliders, then queue
        fresh projection evaluation.
        """
        self.runtime.commit_result(result)
        if isinstance(result, XRayProjectionResult):
            self.refresh(evaluate=False)
            return
        self._sync_sliders()
        self.refresh(evaluate=False)
        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _set_background_controls(self, active: bool) -> None:
        """Enable or disable model-affecting widgets during isolated work."""
        for slider in self.view.sliders:
            slider.set_active(active)
        for name, button in self.view.buttons.items():
            button.set_active(not active if name == "cancel" else active)
        if self.view.qoi_checkboxes is not None:
            self.view.qoi_checkboxes.active = active

    def _build_figure(self) -> None:
        """Create projection axes, status text, controls, and input-event configured functions.

        Use domain.desired_pairs and the maximum plots per row to size the grid. Hide unused cells.
        Check the render plan before figure creation. Store every figure and axes reference in
        XRayViewState.
        """

        pairs = self.domain.desired_pairs
        count = max(1, len(pairs))
        columns = min(self.domain.maximum_number_of_plots_per_row, count)
        rows = ceil(count / columns)
        control_height = 0.36
        width = self.render_policy.panel_width_inches * columns
        height = (
            self.render_policy.panel_height_inches * rows
            + self.render_policy.controls_height_inches
        )
        self.last_render_plan = self.render_policy.plan(
            count,
            width,
            height,
            dpi=self.render_policy.render_dpi,
            memory_limit=self.domain.resource_limits.maximum_memory_estimate_bytes,
        )
        self.view.figure, grid = plt.subplots(
            rows,
            columns,
            squeeze=False,
            figsize=(width, height),
            dpi=self.render_policy.render_dpi,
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
        self.view.axes = {pair: flat[index] for index, pair in enumerate(pairs)}
        for axes in flat[len(pairs) :]:
            axes.set_axis_off()
        if not pairs:
            flat[0].text(0.5, 0.5, "At least two variables are needed for projections", ha="center")
        self.view._status_artist = self.figure.text(0.07, 0.96, "", fontsize=9, va="top")
        self._build_controls(control_height)
        self.figure.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.figure.canvas.mpl_connect("close_event", self._on_close_event)
        self.figure.canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        self.figure.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key_press)

    def _admit_canvas(self) -> XRayRenderPlan:
        """Check the current canvas size and resolution before drawing.

        Build a render plan from inches and dots per inch (DPI), then apply both raster and domain
        memory limits.
        """
        width, height = self.figure.get_size_inches()
        self.last_render_plan = self.render_policy.plan(
            len(self.axes),
            float(width),
            float(height),
            dpi=self.figure.dpi,
            memory_limit=self.domain.resource_limits.maximum_memory_estimate_bytes,
        )
        return self.last_render_plan

    def _place_on_monitor(self, manager: object) -> None:
        """Move the window to the configured monitor when the rendering implementation exposes
        screen information.

        Use available screen geometry. If the rendering implementation lacks that interface or
        positioning fails,
        leave the window in place.
        """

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
        """Create variable sliders, command buttons, and quantity-of-interest (QoI) activation
        checkboxes.

        Show at most six variables and six requirements on their current pages.
        Bind each widget to the controller configured function that updates domain state.

        A widget calls its configured function when an input event occurs. Such an event-driven
        function is a callback.

        Parameters
        ----------
        control_height : float
            Fraction of figure height reserved beneath the projection grid.
        """

        start = self.view._variable_page * 6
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
        self.view.sliders = tuple(sliders)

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
            self.view.buttons[name] = button

        if self.domain.quantities_of_interest:
            height = 0.20
            axes = self.figure.add_axes((0.64, 0.06, 0.33, height), frame_on=True)
            qoi_start = self.view._qoi_page * 6
            page = self.domain.quantities_of_interest[qoi_start : qoi_start + 6]
            labels = [cast(str, item.display_name) for item in page]
            status = [item.active for item in page]
            self.view._qoi_widget_status = tuple(status)
            self.view.qoi_checkboxes = CheckButtons(
                axes, [wrap_text_to_limit(label, 26) for label in labels], status
            )
            for label_artist in self.view.qoi_checkboxes.labels:
                label_artist.set_fontsize(9)
            self.view.qoi_checkboxes.on_clicked(self._on_qoi_toggle)
        for index, (name, label, editor_callback) in enumerate(
            (
                ("edit", "Edit [E]", lambda event: self.open_editor()),
                ("variables", "Variables >", lambda event: self._page_controls(True)),
                ("quantities", "QoIs >", lambda event: self._page_controls(False)),
                ("discard_optimization", "Discard opt.", lambda event: self.discard_optimization()),
            )
        ):
            axis = self.figure.add_axes((0.55 + index * 0.11, 0.005, 0.105, 0.035))
            button = Button(axis, label)
            button.label.set_fontsize(9)
            button.on_clicked(editor_callback)
            self.view.buttons[name] = button
        self.view.controls = {
            "sliders": self.view.sliders,
            "buttons": self.view.buttons,
            "qoi_checkboxes": self.view.qoi_checkboxes,
        }

    def _rebuild_controls(self) -> None:
        """Retire current widget events and recreate controls from current domain records.

        Disconnect each widget before removing its axes. New sliders use the updated design-space
        interval, and checkboxes use the current requirement flags. Retirement prevents removed
        controls from retaining canvas events across design edits or page changes.
        """

        for slider in self.view.sliders:
            slider.disconnect_events()
        for button in self.view.buttons.values():
            button.disconnect_events()
        if self.view.qoi_checkboxes is not None:
            self.view.qoi_checkboxes.disconnect_events()
        for slider in self.view.sliders:
            slider.ax.remove()
        for button in self.view.buttons.values():
            button.ax.remove()
        if self.view.qoi_checkboxes is not None:
            self.view.qoi_checkboxes.ax.remove()
        self.view.sliders = ()
        self.view.buttons.clear()
        self.view.qoi_checkboxes = None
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
        rejected = (
            np.zeros(projection.samples.shape[0], dtype=bool)
            if projection.model_rejected is None
            else projection.model_rejected
        )
        infeasible = ~projection.is_feasible | rejected
        bad = projection.is_feasible & ~projection.is_good & ~rejected
        good = projection.is_feasible & projection.is_good & ~rejected
        base_styles = (
            (
                infeasible,
                {"c": "0.55", "s": 9, "label": "physically infeasible or model rejected"},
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
        """Choose the quantity of interest (QoI) used to color each violated sample.

        Consider positive deficits of active performance requirements.
        With the worst criterion, select the largest deficit. Otherwise, draw one violated
        requirement with the controller generator.

        Parameters
        ----------
        projection : ProjectionEvaluation
            Projection whose corresponding full evaluation contains performance
            deficits by sample and quantity of interest.

        Returns
        -------
        ndarray of shape (n_samples,)
            Zero-based violated quantity-of-interest (QoI) indices. ``-1`` marks rows without usable
            deficit metadata or without a selected active violation.
        """

        fallback = np.full(projection.samples.shape[0], -1, dtype=int)
        deficit = np.asarray(projection.performance_deficit, dtype=float)
        quantities = self.domain.quantities_of_interest
        if deficit.ndim != 2 or deficit.shape[1] < len(quantities) or not quantities:
            return fallback
        deficit = deficit[:, : len(quantities)]
        active = np.asarray([item.active for item in quantities], dtype=bool)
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
        """Draw four draggable solution-box lines and register their bound identities.

        Return lower and upper vertical lines, then lower and upper horizontal lines.
        This order synchronizes bounds across projections that share a design variable.
        Draw a translucent selection rectangle behind each line.
        The rectangle spans the full opposite-axis range.
        Its half-width is ``patch_relative_width`` times the line's own axis range.
        The rectangle makes thin lines easier to
        select and drag.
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
            self.view._boundary_lines[line] = boundary
        return lines

    def _plot_boundary_patch(self, axes: Axes, boundary: _Boundary, position: float) -> None:
        """Draw and register a rectangular selection area around one solution bound.

        Its width uses twice patch_relative_width times the coordinate range.
        It spans the other coordinate's full range so a thin line remains easy to select.
        """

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
        self.view._boundary_patches[rectangle] = boundary

    def _on_slider(self, variable: int, values: tuple[float, float]) -> None:
        """Update one solution interval and redraw its cached boundary geometry.

        If validation fails, restore the slider from retained domain bounds and report the error.
        Moving a slider does not evaluate the model. The domain revision makes previous numerical
        evidence historical; Update requests replacement projections when the user needs them.
        The synchronization guard prevents programmatic slider updates from re-entering this edit.
        """

        if self._closed or not self.view._slider_callback_enabled:
            return
        lower, upper = values
        bounds = self.domain.solution_box.as_array()
        bounds[:, variable] = (lower, upper)
        try:
            self.domain.set_solution_box(bounds)
        except Exception as error:
            self.view.last_error = error
            self._sync_sliders()
            self._set_status(str(error), error=True)
            return
        self._update_boundary_positions()

    def _on_qoi_toggle(self, label: str | None) -> None:
        """Copy changed quantity-of-interest (QoI) checkbox flags into the domain.

        Compare checkbox positions with their saved flags so duplicate labels remain unambiguous.
        Then queue evaluation for the revised active requirements.
        """

        if self._closed or label is None or self._active_job is not None:
            return
        if self.view.qoi_checkboxes is None:
            return
        status = tuple(bool(value) for value in self.view.qoi_checkboxes.get_status())
        quantities = list(self.domain.quantities_of_interest)
        start = self.view._qoi_page * 6
        for index, (old, new) in enumerate(zip(self.view._qoi_widget_status, status, strict=True)):
            if old != new:
                quantities[start + index] = replace(quantities[start + index], active=new)
        self.domain.set_quantities_of_interest(quantities)
        self._sync_qoi_checkboxes()
        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _on_update(self, _event: Event) -> None:
        """Handle the update button by evaluating and redrawing projections."""

        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _on_optimize(self, _event: Event) -> None:
        """Handle the optimize button by running the controller optimization."""

        self._start_job(XRayJobKind.OPTIMIZATION)

    def _on_save(self, _event: Event) -> None:
        """Handle the Save button and retain write errors in the graphical user interface (GUI)."""

        if self._closed:
            return
        self.save_safely(self.runtime.save_directory)

    def _on_mouse_press(self, event: MouseEvent) -> None:
        """Start a solution-bound drag or select the nearest sample in the clicked projection.

        A click within patch_relative_width times the coordinate range selects the nearest bound.
        The default relative half-width is one percent.
        Other clicks use normalized sample distance through select_nearest.
        """

        if (
            self._active_job is not None
            or event.inaxes not in self.view.axes.values()
            or event.xdata is None
            or event.ydata is None
        ):
            return
        pair = next(pair for pair, axes in self.view.axes.items() if axes is event.inaxes)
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
            self.view._active_drag = boundary
            self.view._drag_axes = event.inaxes
        else:
            self.select_nearest(pair, event.xdata, event.ydata)

    def _on_mouse_motion(self, event: MouseEvent) -> None:
        """Move the active boundary within its original projection axes.

        Clamp a lower bound between the design-space lower bound and the retained upper bound.
        Apply the symmetric rule to an upper bound. These limits preserve interval ordering and
        containment while the pointer moves. Motion redraws geometry; release requests model work.
        """

        boundary = self.view._active_drag
        if boundary is None or event.inaxes is not self.view._drag_axes:
            return
        coordinate = event.xdata if boundary.vertical else event.ydata
        if coordinate is None:
            return
        variable = self.domain.variables[boundary.variable]
        bounds = self.domain.solution_box.as_array()
        if boundary.is_lower:
            bounds[0, boundary.variable] = np.clip(coordinate, variable.lower, variable.box_upper)
        else:
            bounds[1, boundary.variable] = np.clip(coordinate, variable.box_lower, variable.upper)
        self.domain.set_solution_box(bounds)
        self._sync_sliders()
        self._update_boundary_positions()

    def _on_mouse_release(self, _event: MouseEvent) -> None:
        """Finish an active drag and refresh classifications for the new box."""

        if self.view._active_drag is not None:
            self.view._active_drag = None
            self.view._drag_axes = None
            self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _sync_sliders(self) -> None:
        """Copy current-page solution bounds into sliders without repeating domain edits.

        Disable the controller's slider-edit callback during synchronization and restore it in
        finally. Slider events can still occur, but the guard prevents recursive bound updates.
        """

        self.view._slider_callback_enabled = False
        try:
            for slider, variable in zip(
                self.view.sliders,
                self.domain.variables[
                    self.view._variable_page * 6 : self.view._variable_page * 6 + 6
                ],
                strict=True,
            ):
                slider.set_val((variable.box_lower, variable.box_upper))
        finally:
            self.view._slider_callback_enabled = True

    def _update_boundary_positions(self) -> None:
        """Move registered lines and selection patches to current domain bounds without sampling.

        Each boundary record identifies its variable, endpoint, and orientation. Shared-variable
        projections therefore move together. Recenter patches using their existing width or height
        so the visible selection area follows its line.
        """

        for line, boundary in self.view._boundary_lines.items():
            variable = self.domain.variables[boundary.variable]
            value = variable.box_lower if boundary.is_lower else variable.box_upper
            if boundary.vertical:
                line.set_xdata([value, value])
            else:
                line.set_ydata([value, value])
        for patch, boundary in self.view._boundary_patches.items():
            variable = self.domain.variables[boundary.variable]
            value = variable.box_lower if boundary.is_lower else variable.box_upper
            if boundary.vertical:
                patch.set_x(value - patch.get_width() / 2.0)
            else:
                patch.set_y(value - patch.get_height() / 2.0)
        self.figure.canvas.draw_idle()

    def _set_status(self, message: str, *, error: bool = False) -> None:
        """Render status text in the normal or error color."""

        artist = cast(Any, self.view._status_artist)
        artist.set_text(message)
        artist.set_color("C3" if error else "black")

    def _sync_qoi_checkboxes(self) -> None:
        """Copy domain requirement flags into the visible quantity-of-interest (QoI) checkboxes.

        Disable widget events during synchronization to prevent recursive edits.
        """
        if self.view.qoi_checkboxes is None:
            return
        widget = self.view.qoi_checkboxes
        start = self.view._qoi_page * 6
        status = tuple(
            item.active for item in self.domain.quantities_of_interest[start : start + 6]
        )
        events = widget.eventson
        widget.eventson = False
        try:
            for index, (shown, desired) in enumerate(zip(widget.get_status(), status, strict=True)):
                if shown != desired:
                    widget.set_active(index)
        finally:
            widget.eventson = events
        self.view._qoi_widget_status = status

    def _page_controls(self, variables: bool) -> None:
        """Cycle the visible six-row variable or requirement page when no model job is active.

        Wrap the page index within the configured record count, then retire and rebuild its
        widgets. Paging changes presentation only; domain records and numerical evidence remain.
        """
        if self._active_job is not None:
            return
        if variables:
            self.view._variable_page = (self.view._variable_page + 1) % max(
                1, ceil(len(self.domain.variables) / 6)
            )
        else:
            self.view._qoi_page = (self.view._qoi_page + 1) % max(
                1, ceil(len(self.domain.quantities_of_interest) / 6)
            )
        self._rebuild_controls()
        self.figure.canvas.draw_idle()

    def _on_key_press(self, event: Event) -> None:
        """Handle main-window edit, update, optimize, save, paging, and cancellation shortcuts.

        Escape requests cancellation even during an active job. Other commands wait for an idle
        controller so they cannot mix numerical input edits with isolated worker evidence.
        Numeric editor entry uses a separate TextBox keyboard handler.
        """
        key = getattr(event, "key", None)
        if key == "escape":
            self.cancel_background_job()
        elif self._active_job is None:
            if key == "e":
                self.open_editor()
            elif key == "u":
                self._start_job(XRayJobKind.PROJECTION_EVALUATION)
            elif key == "o":
                self._start_job(XRayJobKind.OPTIMIZATION)
            elif key == "s":
                self.save_safely(self.runtime.save_directory)
            elif key == "right":
                self._page_controls(True)
            elif key == "left":
                self._page_controls(False)

    def open_editor(self, kind: str = "Design", page: int = 0) -> Figure:
        """Open fields for exact numeric and text configuration edits.

        Show at most six records per page. Applying a row validates every field before updating
        domain state.
        If validation fails, rebuild the fields from retained valid values.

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
            complete row as one change. Rejected edits restore retained valid values.

        Raises
        ------
        ValueError
            If kind is unknown, page is negative, or the editor exceeds rendering limits.

        Notes
        -----
        Retire earlier editor widgets before replacing a page. Text fields propose complete
        records; applying a row validates it before installing domain state. This avoids invalid
        intermediate intervals when both outer bounds and solution bounds move together.
        """
        if kind not in {"Design", "QoI", "Parameters", "Output"}:
            raise ValueError("unknown editor kind")
        if page < 0:
            raise ValueError("editor page must be nonnegative")
        if self.view.editor_figure is None or not plt.fignum_exists(self.view.editor_figure.number):
            self.render_policy.plan(
                1,
                11,
                5.5,
                dpi=self.render_policy.render_dpi,
                memory_limit=self.domain.resource_limits.maximum_memory_estimate_bytes,
                current_raster_bytes=self._admit_canvas().raster_bytes,
            )
            self.view.editor_figure = plt.figure(
                figsize=(11, 5.5), dpi=self.render_policy.render_dpi
            )
            self.view.editor_figure.canvas.mpl_connect("key_press_event", self._on_editor_key)
            manager = self.view.editor_figure.canvas.manager
            if manager is not None:
                manager.set_window_title("X-Ray exact configuration")
        for editor in self.view.editors.values():
            editor.stop_typing()
        for widget in (*self.view.editors.values(), *self.view._editor_buttons):
            widget.disconnect_events()
        figure = self.view.editor_figure
        figure.clear()
        self.view.editors.clear()
        self.view._editor_buttons.clear()
        self.view._editor_kind, self.view._editor_page = kind, page
        for index, name in enumerate(("Design", "QoI", "Parameters", "Output")):
            button = Button(figure.add_axes((0.03 + index * 0.17, 0.9, 0.15, 0.065)), name)
            button.on_clicked(partial(self._open_editor_event, name))
            self.view._editor_buttons.append(button)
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
            self.view._editor_page = page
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
            self.view._editor_buttons.append(next_button)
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
                self.view.editors[f"{kind}:{row}:{column}"] = editor
            button = Button(figure.add_axes((0.91, bottom, 0.075, 0.055)), "Apply")
            button.on_clicked(partial(self._apply_editor_event, row))
            self.view._editor_buttons.append(button)
        self.view._editor_focus = 0
        figure.text(
            0.03,
            0.025,
            "Tab: next field; Ctrl+Enter: Apply row; Alt+D/Q/P/O: editor; Esc: close.",
            fontsize=10,
        )
        figure.canvas.draw_idle()
        # Window managers show editor windows even when pyplot's
        # interactive mode is off. Rendering implementations without a graphical interface have no
        # desktop window.
        manager = figure.canvas.manager
        if manager is not None and figure.canvas.required_interactive_framework is not None:
            manager.show()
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
        entries = tuple(self.view.editors.items())
        if not entries:
            return
        focused = next(
            (index for index, (_, editor) in enumerate(entries) if editor.capturekeystrokes),
            self.view._editor_focus,
        )
        if key in {"tab", "shift+tab"}:
            for _, editor in entries:
                editor.stop_typing()
            self.view._editor_focus = (focused + (-1 if key == "shift+tab" else 1)) % len(entries)
            entries[self.view._editor_focus][1].begin_typing()
        elif key == "ctrl+enter":
            self._apply_editor_row(int(entries[focused][0].split(":")[1]))
        elif key == "escape":
            for _, editor in entries:
                editor.stop_typing()
            if self.view.editor_figure is not None:
                plt.close(self.view.editor_figure)
                self.view.editor_figure = None

    def _apply_editor_row(self, row: int) -> None:
        """Validate a complete editor row, apply it, and restore rejected field values.

        If a job is active, reject the edit. Model-input changes queue evaluation after redrawing
        cached geometry.
        Color and destination changes reuse current numeric evidence.
        """
        if self._active_job is not None:
            self._set_status("Wait for the active job before editing", error=True)
            self.open_editor(self.view._editor_kind, self.view._editor_page)
            return
        kind = self.view._editor_kind
        text = {
            key.split(":")[-1]: editor.text
            for key, editor in self.view.editors.items()
            if key.startswith(f"{kind}:{row}:")
        }
        try:
            evaluate = False
            if kind == "Design":
                variables = list(self.domain.variables)
                variables[row] = _design_editor_record(variables[row], text)
                self.domain.set_design_variables(variables)
                self._rebuild_controls()
                evaluate = True
            elif kind == "QoI":
                quantities = list(self.domain.quantities_of_interest)
                quantities[row] = _qoi_editor_record(
                    quantities[row], text, normalized=hasattr(self.domain.evaluator, "evaluate")
                )
                previous = self.domain.quantities_of_interest[row]
                evaluate = (
                    quantities[row].lower != previous.lower
                    or quantities[row].upper != previous.upper
                )
                self.domain.set_quantities_of_interest(quantities)
            elif kind == "Parameters":
                parameters = list(self.domain.parameters)
                parameters[row] = replace(parameters[row], value=float(text["value"]))
                evaluate = parameters[row].value != self.domain.parameters[row].value
                if evaluate:
                    self.domain.set_system_parameters(parameters)
            else:
                count = int(text["samples"])
                destination = Path(text["directory"]).expanduser()
                self.domain.resource_limits.validate_output_destination(destination / "data.npz")
                evaluate = count != (self.domain.number_samples_per_plot or 3000)
                if evaluate:
                    self.domain.configure(number_samples_per_plot=count)
                self.runtime.save_directory = destination
            self.refresh(evaluate=False)
            if evaluate:
                self._start_job(XRayJobKind.PROJECTION_EVALUATION)
        except Exception as error:
            self.view.last_error = error
            self._set_status(str(error), error=True)
        finally:
            self.open_editor(kind, self.view._editor_page)


def create_xray_gui(
    domain_configuration: XRayDomain,
    gui_runtime_state: XRaySession | None = None,
    *,
    show: bool = True,
    block: bool | None = None,
    rng: np.random.Generator | None = None,
    synchronous_initial: bool | None = None,
    render_policy: XRayRenderPolicy | None = None,
) -> XRayController:
    """Create a validated Box X-Ray graphical user interface (GUI) controller.

    Build the figure and controls, then compute initial projections synchronously or submit a
    background job.
    The default follows show: visible windows start work asynchronously; undisplayed windows
    complete it before returning.
    Domain validation prevents the controller from using invalid model or box configuration.
    Synchronous work completes before return; asynchronous work completes later through worker
    messages.
    A rendering buffer stores image pixels. The controller creates and closes its figure windows.

    Parameters
    ----------
    domain_configuration : XRayDomain
        Design variables, quantities of interest, mapping, solution box, and
        visualization options for the session.
    gui_runtime_state : XRaySession, optional
        Existing session to reuse. If omitted, a new session is constructed for
        ``domain_configuration``. A caller-supplied session is rebound to the supplied
        domain before controller construction.
    show : bool, default=True
        Display the figure while initial work runs. Set false for tests, rendering without a
        display,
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
        asynchronous callers without a display apply queue messages with ``poll_jobs``.
    render_policy : XRayRenderPolicy or None, optional
        Application panel, physical-size, dots-per-inch (DPI), and raster-memory limits.
        ``None`` uses the bounded default policy. The raster allocation check also obeys
        the domain memory limit before creating or exporting a canvas.

    Returns
    -------
    XRayController
        Controller with its figure and controls initialized; initial evidence
        is ready after synchronous work or a successful queued result is committed.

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
    controller = XRayController(
        domain_configuration,
        runtime,
        np.random.default_rng() if rng is None else rng,
        synchronous_initial=not show if synchronous_initial is None else synchronous_initial,
        render_policy=XRayRenderPolicy() if render_policy is None else render_policy,
    )
    if show:
        controller.show(block=block)
    return controller


def main(argv: Sequence[str] | None = None) -> int:
    """Read a workbook, bind its evaluator, and open the interactive Box X-Ray window.

    Use :func:`~designopt.sso.xray.parse_xray_workbook` to configure variables and requirements.
    Import the evaluator selected by ``--evaluator`` from the running environment.
    Unless ``--seed`` is supplied, create an unseeded projection generator.
    A seed sets the initial random-generator state. Reusing it reproduces sampling for unchanged
    inputs.
    Sequence[str] means an ordered collection of command-line strings.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments without the program name. ``sys.argv[1:]`` is
        parsed when omitted.

    Returns
    -------
    int
        Process exit status; zero once the interactive window is closed.

    Raises
    ------
    SystemExit
        If argument parsing displays help or rejects invalid command-line arguments.
    ImportError
        If the selected evaluator module cannot be imported.
    ValueError
        If the evaluator reference, workbook configuration, or rendering plan is invalid.
    OSError
        If the workbook cannot be read.

    Notes
    -----
    Use a trusted evaluator module. Importing the selected target executes Python with the
    process's permissions. Close the controller in finally so ordinary closure or an error
    releases its window ownership. Worker threads cannot forcibly stop arbitrary model functions.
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

    Notes
    -----
    Append each space-delimited word while the proposed line fits. Otherwise start a new line.
    Treat the limit as a preference because splitting a long word would change its readable form.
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
