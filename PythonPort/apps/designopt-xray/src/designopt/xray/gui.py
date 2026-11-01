# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Display solution-box projections and controls in a Matplotlib graphical user interface (GUI).

The module binds an XRayDomain configuration to an XRaySession. The interface evaluates or optimizes
the box, moves bounds, activates requirements, and inspects samples. It exports current projection
and optimization evidence with the figures. The engine retains model configuration and numeric
evidence. The controller retains its windows and controls. A rendering implementation without a
display supports tests, batch rendering, and use inside another application. Recorded evidence
cannot capture hidden state inside custom model functions.
"""

from __future__ import annotations

import argparse
import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from functools import partial
from math import ceil
from pathlib import Path
from threading import get_ident
from typing import Any, cast
from weakref import ReferenceType, WeakKeyDictionary, WeakValueDictionary, ref

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import Event, FigureManagerBase, MouseEvent, TimerBase
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.widgets import Button, CheckButtons, RangeSlider, TextBox

from designopt.sso.models import ProjectionEvaluation
from designopt.sso.plotting import plot_projection
from designopt.sso.xray import (
    XRayDomain,
    XRayOptimizationResult,
    XRayProjectionResult,
    XRaySession,
    XRayStoredBoxResult,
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

type SelectionCallback = Callable[[np.ndarray], None]

_SESSION_CONTROLLERS: WeakValueDictionary[int, XRayController] = WeakValueDictionary()

# Each session maps to a weak reference to the job service of its newest controller. A weak
# reference does not keep its object alive. A dropped session releases its entry, and a job
# service lives only while its controller or its running worker thread uses it. A worker holds
# its service until its job returns, so the entry still finds a service whose worker runs the
# model after its window closed.
_SESSION_JOB_SERVICES: WeakKeyDictionary[XRaySession, ReferenceType[XRayJobService]] = (
    WeakKeyDictionary()
)


class _QuietRangeSlider(RangeSlider):
    """Range slider whose construction does not request a figure draw.

    ``RangeSlider.__init__`` shows its initial value through ``set_val``. When ``drawon`` is
    true, ``set_val`` requests a draw of the whole figure. A noninteractive canvas, such as the
    Agg canvas of tests and scripts, renders each request at once, so every new slider would
    render the complete window. This class attribute turns the request off during
    construction. :meth:`XRayController._build_controls` turns it on again for each instance
    and requests one draw for all new controls. An interactive canvas combines draw requests
    into one render anyway, so the shown window is the same.
    """

    drawon = False


@dataclass(frozen=True, slots=True)
class _Boundary:
    """Identify a design variable, its lower or upper bound, and the line orientation.

    The controller uses this record to move the same bound across its projections.

    Attributes
    ----------
    variable : int
        Zero-based design-variable index.
    is_lower : bool
        True for the lower solution bound, False for the upper one.
    vertical : bool
        True when the bound line is vertical, that is, when the variable is on the
        horizontal axis.
    """

    variable: int
    is_lower: bool
    vertical: bool


@dataclass(frozen=True, slots=True)
class _RenderStamp:
    """Record the projection result that a completely rendered controller figure shows.

    A render stamp lets the controller check that the figure and the retained numeric
    evidence describe the same samples before it reports readiness or exports both.

    Attributes
    ----------
    projection_result : XRayProjectionResult or None
        Session result whose samples the figure shows, or None when the figure shows no
        projection result.
    """

    projection_result: XRayProjectionResult | None


@dataclass(eq=False, slots=True, weakref_slot=True)
class XRayController:
    """Coordinate an X-Ray domain, session, and Matplotlib graphical user interface (GUI).

    An interactive rendering implementation supports sliders, draggable bounds, sample
    selection, requirement activation, optimization, and export. Matplotlib's Agg
    implementation renders pixels and exports images without a window system. Quantities of
    interest (QoIs) are model outputs with configured acceptance limits. A handle is a Python
    reference to a figure, axes, widget, or plotted object. The controller stores its window
    and widget handles; the engine session stores the numeric evidence. Synchronous work
    finishes before its method returns. Asynchronous work continues after return.

    Parameters
    ----------
    domain : XRayDomain
        Changeable domain configuration containing variables, quantities of interest,
        solution/design boxes, and display options.
    runtime : XRaySession
        Evaluation and optimization state associated with ``domain``.
    rng : numpy.random.Generator | int | None, default=None
        Source of the child seeds of projection sampling, random requirement-color
        selection, and box optimization. A seed is an integer that sets the initial state of
        a random generator. Each model computation draws one child seed. Construction converts
        ``rng`` once with ``numpy.random.default_rng``: a Generator is used directly, a
        nonnegative integer seed creates a new generator, and None draws fresh
        operating-system entropy. The field keeps the supplied value.
    selection_callbacks : list of callable, optional
        Observers called with a defensive copy of a selected full design.
    job_service : XRayJobService, optional
        Worker service owned and shut down by this controller. The default creates one.
    render_policy : XRayRenderPolicy, optional
        Canvas sizes and the window and export resolutions. The default is
        ``XRayRenderPolicy()``.
    synchronous_initial : bool, default=True
        Whether direct controller construction completes its first evaluation before
        returning. :func:`create_xray_gui` selects its default from its ``show`` argument
        instead.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
        Main figure owned by this controller. Reading it before construction finishes or
        after ``close`` raises ``RuntimeError``.
    axes : dict[tuple[int, int], matplotlib.axes.Axes]
        Projection axes keyed by zero-based design-variable pairs. Empty after ``close``.
    sliders : tuple[matplotlib.widgets.RangeSlider, ...]
        Solution-bound sliders for the current variable page, with at most six per page.
        Change the variable page to access the remaining design variables.
    buttons : dict[str, matplotlib.widgets.Button]
        Command and navigation buttons keyed by command name, such as ``"update"``.
    qoi_checkboxes : matplotlib.widgets.CheckButtons or None
        Requirement activation controls of the current page, or None when the domain has
        no quantities of interest.
    editor_figure : matplotlib.figure.Figure or None
        Exact-configuration editor window, or None before ``open_editor`` and after the
        controller closed it. A window that the user closed can keep its handle until
        ``open_editor`` checks it.
    editors : dict[str, matplotlib.widgets.TextBox]
        Text fields of the current editor page, keyed ``"kind:row:column"``.
    last_error : Exception or None
        Most recent recoverable evaluation, rendering, optimization, or save failure.
    last_render_plan : XRayRenderPlan or None
        Most recent accepted canvas plan of the main window, or None before the first plan.

    Notes
    -----
    Construction builds the figure. ``synchronous_initial=True`` completes the initial
    projection before returning; false starts a background job. The public factory defaults
    to asynchronous initial work when ``show=True`` and synchronous work when ``show=False``.
    Inspect ``ready``, ``active_job`` and ``last_error``; an interactive canvas polls
    automatically, while a caller without a display uses ``poll_jobs()``.

    Every model computation, synchronous or in the background, draws one child seed from
    the supplied random number generator (RNG) and computes with a new generator from that
    seed. One derivation for both paths means that the same seed gives the same samples with
    and without a display.

    Model work runs one computation at a time. Widgets submit background jobs. The public
    methods that edit model inputs or evaluate (the ``set_*`` methods, ``refresh`` with
    evaluation, and ``optimize``) work synchronously and raise ``RuntimeError`` while a
    background job runs. The job evaluates a copy of the earlier inputs with the same model
    object, so a second evaluation would call that model from two threads at once.

    A session owns one controller at a time. Reusing a session closes its previous
    controller before binding the new domain. Earlier windows and worker events
    therefore cannot change replacement session evidence. A worker can still run the model
    after its controller closed, for example after the user closed the window, because
    Python cannot stop a running thread. Construction therefore raises ``RuntimeError``,
    before it closes or rebinds anything, while the worker of an earlier controller of the
    same session still runs.

    The figure and the retained evidence must show the same samples. Every redraw first
    invalidates a render stamp, a record of the projection result that the figure shows. It
    commits the stamp only when every retained projection has its own axes and the canvas
    finished drawing. ``ready`` and ``save`` require a committed stamp that names the
    session's current projection result.

    Controllers use identity equality and hashing. Callback registries can therefore retain
    weak references to these mutable owners without hashing their arrays or session fields.
    """

    domain: XRayDomain
    runtime: XRaySession
    rng: np.random.Generator | int | None = None
    selection_callbacks: list[SelectionCallback] = field(default_factory=list)
    job_service: XRayJobService = field(default_factory=XRayJobService, repr=False)
    render_policy: XRayRenderPolicy = field(default_factory=XRayRenderPolicy)
    last_render_plan: XRayRenderPlan | None = field(init=False, default=None)
    axes: dict[tuple[int, int], Axes] = field(init=False, default_factory=dict, repr=False)
    sliders: tuple[RangeSlider, ...] = field(init=False, default=(), repr=False)
    buttons: dict[str, Button] = field(init=False, default_factory=dict, repr=False)
    qoi_checkboxes: CheckButtons | None = field(init=False, default=None, repr=False)
    editor_figure: Figure | None = field(init=False, default=None, repr=False)
    editors: dict[str, TextBox] = field(init=False, default_factory=dict, repr=False)
    last_error: Exception | None = field(init=False, default=None)
    # Window state that only the controller methods use.
    _figure: Figure | None = field(init=False, default=None, repr=False)
    _status_artist: Text | None = field(init=False, default=None, repr=False)
    _freshness_artist: Text | None = field(init=False, default=None, repr=False)
    _data_points_artist: Text | None = field(init=False, default=None, repr=False)
    _discard_hint_artist: Text | None = field(init=False, default=None, repr=False)
    _boundary_lines: dict[Line2D, _Boundary] = field(init=False, default_factory=dict, repr=False)
    _boundary_patches: dict[Rectangle, _Boundary] = field(
        init=False, default_factory=dict, repr=False
    )
    _active_drag: _Boundary | None = field(init=False, default=None, repr=False)
    _drag_axes: Axes | None = field(init=False, default=None, repr=False)
    _qoi_widget_status: tuple[bool, ...] = field(init=False, default=(), repr=False)
    _variable_page: int = field(init=False, default=0, repr=False)
    _qoi_page: int = field(init=False, default=0, repr=False)
    _editor_buttons: list[Button] = field(init=False, default_factory=list, repr=False)
    _editor_kind: str = field(init=False, default="Design", repr=False)
    _editor_page: int = field(init=False, default=0, repr=False)
    _editor_focus: int = field(init=False, default=0, repr=False)
    _slider_callback_enabled: bool = field(init=False, default=True, repr=False)
    _job_timer: TimerBase = field(init=False)
    _active_job: XRayJobHandle | None = field(init=False, default=None)
    _ui_thread_identifier: int = field(init=False)
    _closed: bool = field(init=False, default=False)
    _render_stamp: _RenderStamp | None = field(init=False, default=None)
    # The generator converted from rng; every model computation draws its child seed here.
    _generator: np.random.Generator = field(init=False, repr=False)
    _stored_source: bool = field(init=False, repr=False)

    synchronous_initial: bool = True

    def __post_init__(self) -> None:
        """Validate domain state, claim the session, build controls, and evaluate projections.

        No explicit inputs.

        The method reads the domain, runtime, rng, selection callbacks, job service, render
        policy, and synchronous_initial fields documented by XRayController.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the domain has no design variables or the canvas size is not a positive
            finite number.
        TypeError
            If ``render_policy`` is not an ``XRayRenderPolicy``.
        RuntimeError
            If the worker of an earlier controller of the same session still runs. The
            earlier controller and the session stay unchanged.

        Notes
        -----
        The session check uses ``_SESSION_JOB_SERVICES``, not the earlier controller. A
        closed controller leaves the controller registry at once, but its worker can still be
        inside a model call; the job service records that call until it returns.
        """

        if not self.domain.variables:
            raise ValueError("Box X-Ray GUI requires at least one design variable")
        if not isinstance(self.render_policy, XRayRenderPolicy):
            raise TypeError("render_policy must be XRayRenderPolicy")
        self._generator = np.random.default_rng(self.rng)
        self._stored_source = self.domain.sample_data is not None
        self._ui_thread_identifier = get_ident()
        previous_reference = _SESSION_JOB_SERVICES.get(self.runtime)
        previous_service = None if previous_reference is None else previous_reference()
        if previous_service is not None and previous_service.is_running():
            # Release only this controller's own worker. A service shared with the earlier
            # controller belongs to its running job, so this refusal must not cancel it.
            if self.job_service is not previous_service:
                self.job_service.shutdown(wait=False)
            self._closed = True
            raise RuntimeError(
                "a background job of an earlier X-Ray controller still runs the model of this "
                "session; cancel it and wait until it returns before creating a new controller"
            )
        previous_controller = _SESSION_CONTROLLERS.get(id(self.runtime))
        if previous_controller is not None:
            previous_controller.close(wait=False)
        _SESSION_CONTROLLERS[id(self.runtime)] = self
        _SESSION_JOB_SERVICES[self.runtime] = ref(self.job_service)
        source_mode = "stored" if self._stored_source else "model"
        if self.runtime.source_mode != source_mode:
            self.runtime.reset_for_new_domain(self.domain)
        else:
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

        No explicit inputs.

        Returns
        -------
        matplotlib.figure.Figure
            Main window handle.

        Raises
        ------
        RuntimeError
            If the figure does not exist yet (during construction) or no longer exists
            (after ``close``).

        Notes
        -----
        The controller creates the figure during construction and releases it in
        ``close``. Between these two events the figure always exists. For this reason the
        accessor returns a ``Figure`` instead of ``Figure | None``. A closed controller
        reports its state instead of returning a released window.
        """
        if self._figure is None:
            raise RuntimeError("the X-Ray figure does not exist before construction or after close")
        return self._figure

    @property
    def active_job(self) -> XRayJobHandle | None:
        """Return the active background-job handle, or None.

        No explicit inputs.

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

        No explicit inputs.

        The controller is ready when it is open, has no active job, and holds nonempty
        projections. The figure must show those projections, and the producing inputs must
        match the current inputs.

        Returns
        -------
        bool
            Whether retained samples can support current selection and projection exports.

        Notes
        -----
        ``last_error`` does not affect readiness. A failed evaluation keeps the earlier
        projections, and a failed save changes no evidence, so the retained projections stay
        usable while they are current.

        The producing inputs of the retained result are compared with the current inputs
        once. The domain declares its identity and revision among these inputs, so a match
        also excludes domain replacement and recorded edits. Declared model inputs detect
        changes that bypass domain setters. Hidden model state remains unverifiable unless
        the model declares it.
        """
        return (
            not self._closed
            and self.active_job is None
            and bool(self.runtime.projections)
            and self._figure_shows_retained_projections()
            and bool(self.runtime.result_configuration_status("projection")["inputs_match"])
        )

    def _figure_shows_retained_projections(self) -> bool:
        """Return whether the last complete redraw shows the session's projection result.

        No explicit inputs.

        Returns
        -------
        bool
            True when the render stamp names the current ``runtime.projection_result``.

        Notes
        -----
        A missing render stamp means that a redraw is in progress or failed. A stamp for
        another result means that the session changed its projections after the redraw.
        """
        stamp = self._render_stamp
        return stamp is not None and stamp.projection_result is self.runtime.projection_result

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
            The drawn projection records in the runtime's configured order: new records
            after a successful evaluation, otherwise the retained records.

        Raises
        ------
        ValueError
            If the current canvas size or resolution is not a positive finite number.
        RuntimeError
            If ``evaluate`` is true while a background job runs.

        Notes
        -----
        Model errors are captured in :attr:`last_error` and shown in the status area so an
        interactive window remains usable. They are not re-raised. The figure then keeps
        showing the retained projections, which the session also keeps, so the figure and an
        export describe the same samples. Redrawing cached evidence moves boundaries without
        resampling. Edited numerical inputs therefore leave those samples historical until
        evaluation replaces them.

        The redraw first invalidates the render stamp. It commits the stamp, with the drawn
        projection result, only when every retained projection has its own axes and the canvas
        finished drawing. The canvas draws at once, not at the next idle event, because
        Matplotlib parses texts such as legend labels only while it draws. A rendering failure,
        and axes for other pairs after a ``desired_pairs`` edit, are stored in
        :attr:`last_error` and leave the stamp invalid. ``ready`` is then False and ``save``
        refuses until a later redraw succeeds.
        """

        self._require_source_mode()
        if evaluate:
            self._require_no_active_job()
        self._render_stamp = None
        self.last_error = None
        self._admit_canvas()
        self._sync_qoi_checkboxes()
        if evaluate:
            try:
                self.runtime.evaluate_projections(rng=self._child_rng())
            except Exception as error:
                # Retain the error so the window remains available for correction; the
                # session keeps its earlier projections.
                self.last_error = error
        projections = self.runtime.projections
        if self._data_points_artist is not None and self.domain.sample_data is not None:
            self._data_points_artist.set_text(f"Data points: {self.domain.sample_data.number_rows}")
        self._update_freshness_notice()
        drawn_result = self.runtime.projection_result
        rendered = True
        projection_map = {item.dimensions: item for item in projections}
        self._boundary_lines.clear()
        self._boundary_patches.clear()
        for pair, axes in self.axes.items():
            axes.clear()
            projection = projection_map.get(pair)
            if projection is not None:
                try:
                    self._plot_projection(axes, projection)
                except Exception as error:
                    self.last_error = error
                    rendered = False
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
            self._plot_boundaries(axes, pair)
        if projection_map and set(projection_map) != set(self.axes):
            # The axes come from desired_pairs at construction. After a later pair edit, the
            # figure has no axes for some retained projections, so it cannot show them.
            rendered = False
            if self.last_error is None:
                self.last_error = ValueError(
                    "the figure axes show other design-variable pairs than the retained "
                    "projections; create a new controller to show the changed pairs"
                )
        if self.last_error is None:
            if projections and not self.runtime.is_current("projection"):
                self._set_status("Plot update required before saving", warning=True)
            else:
                self._set_status(f"Plot completed: {len(projections)} projections ready")
        else:
            self._set_status(str(self.last_error), error=True)
        try:
            # Render now, not at the next idle event: Matplotlib parses texts such as legend
            # labels only while it draws, so only a completed draw proves the figure.
            self.figure.canvas.draw()
        except Exception as error:  # Keep the window available for correction.
            self.last_error = error
            self._set_status(str(error), error=True)
            rendered = False
        if rendered:
            self._render_stamp = _RenderStamp(drawn_result)
        return projections

    def optimize(self) -> None:
        """Run box Solution Space Optimization (SSO), update sliders, and evaluate projections.

        No explicit inputs.

        Optimization changes the session's solution box. The method stores a failure in
        :attr:`last_error` and shows it in the status area instead of raising it, which keeps
        the graphical user interface (GUI) available for correction.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        RuntimeError
            If a background job runs; see the class notes.

        Notes
        -----
        With a model, exploration grows the box before sampling; consolidation samples its
        current bounds. With stored data, trimming starts from the valid rows and never grows
        the box. Regions without rows remain untested. Both paths draw one child seed from
        ``rng``, as their background jobs do.
        """

        self._require_no_active_job()
        self._set_status("Optimizing…")
        self.figure.canvas.draw_idle()
        try:
            self.runtime.optimize(rng=self._child_rng())
            self._sync_sliders()
            self.refresh()
            self._show_stored_optimization_outcome()
        except Exception as error:
            # Keep the graphical user interface usable after a model failure.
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
            New finite solution-box bounds with ``lower <= upper``, inside the variable's
            design-space interval. Domain validation enforces these conditions.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``variable`` is not a non-Boolean integer.
        ValueError
            If ``variable`` is outside the configured design dimensions, or the interval
            violates the domain's box constraints.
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
            New finite outer design-space bounds. They must continue to contain the current
            solution interval.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``variable`` is not a non-Boolean integer.
        ValueError
            If ``variable`` is outside the configured design dimensions, the new design space
            excludes part of the solution box, or the bounds fail domain validation.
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

        The method requires an ordinary evaluator callable or a ``response`` method that
        returns raw measures. An evaluator with an ``evaluate`` method controls its own
        deficit conversion, so it rejects this edit.

        Parameters
        ----------
        quantity : int
            Zero-based quantity-of-interest (QoI) index.
        lower, upper : float
            Inclusive acceptable limits, not NaN, with ``lower <= upper``. A lower limit of
            ``-inf`` or an upper limit of ``+inf`` leaves that side unbounded. This method
            accepts a restrictive infinite limit (``lower = +inf`` or ``upper = -inf``). For
            an active quantity, the deficit conversion then raises ValueError, and
            :meth:`refresh` stores that error in :attr:`last_error`. An inactive quantity
            uses unbounded effective limits, so its stored limits take effect only when it
            becomes active.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        TypeError
            If ``quantity`` is not a non-Boolean integer.
        ValueError
            If ``quantity`` does not identify a configured QoI, ``lower`` exceeds ``upper``, a
            limit is otherwise invalid, or the evaluator has an ``evaluate`` method.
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

        Returns
        -------
        None
            No return value.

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
            Finite replacement parameter value passed to subsequent mapping calls.

        Returns
        -------
        None
            No return value.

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

        The status text shows the clicked pair's named coordinates first, followed by up to two
        named quantities. Raw measures show their configured units. Normalized deficits are
        dimensionless. The text reports counts of omitted design coordinates and quantities.
        The method retains all selected arrays. Then it calls each function in
        ``selection_callbacks``. A function that the controller calls after an event is a
        callback. The row arrays are defensive copies: editing a returned row cannot change
        retained selection data.

        The status text shows model response and physical feasibility as separate states. A
        model rejection has no physical feasibility classification because the model gave no
        response. Zero physical deficit columns mean that physical feasibility is not
        required.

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
        Distance is normalized by each plotted design-space length, preventing a large-unit
        variable from dominating selection. Each callback receives its own copy of the
        selected row. Replacing projection evidence clears the retained selection and its
        quantities.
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
        metadata = projection.evaluation_metadata
        quantities: dict[str, object] = {}
        for name in ("performance_measure", "physical_feasibility_measure"):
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
        rejected = projection.model_rejected
        response_status = (
            "unavailable" if rejected is None else "rejected" if rejected[row] else "available"
        )
        physical_deficit = projection.physical_feasibility_deficit
        if response_status == "rejected" or physical_deficit is None:
            physical_status = "unavailable"
        elif physical_deficit.shape[1] == 0:
            physical_status = "not required"
        else:
            physical_status = "feasible" if np.all(physical_deficit[row] <= 0) else "infeasible"
        response_label = (
            "Stored response" if self.domain.sample_data is not None else "Model response"
        )
        text += f"\n{response_label}: {response_status}; Physical feasibility: {physical_status}"
        self._set_status(text)
        for callback in self.selection_callbacks:
            callback(selected.copy())
        return selected

    def save(self, directory: str | Path | None = None) -> Path:
        """Save a timestamped combined figure, per-axis images, results table, and numeric archive.

        The method requires current projection evidence and a current result for any retained
        optimization. It writes ``projections.png`` and one Portable Network Graphics (PNG)
        image per projection. Per-axis filenames are ``plot_axis_x-{name}_y-{name}.png``;
        export resolution defaults to 300 dots per inch. It also writes a comma-separated
        values (CSV) table to ``results.csv`` and a compressed NumPy archive to ``data.npz``.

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
            If retained evidence is stale, or the figure does not show the retained projection
            result. Also if an export image has a size that is not a positive finite number.

        Notes
        -----
        The images and the numeric files must describe the same samples. The render stamp
        records which projection result the figure shows; a missing or different stamp,
        for example after a rendering failure, rejects the save before anything is written.

        The save validates the size of every export image before writing. No pixel or byte
        limit applies to the images or the written files. An image that does not fit in memory
        raises the Matplotlib error or ``MemoryError``. The figure is rendered once at the
        export resolution, and the per-axis images are crops of that image. The writers fill a
        staged folder. The folder is renamed into the destination only when every writer
        finished. Failed writers remove their staging folder and do not publish an
        incomplete export.
        """

        self.runtime.validate_export()
        if not self._figure_shows_retained_projections():
            raise ValueError(
                "the X-Ray figure does not show the retained projection result; "
                "redraw it with refresh before saving"
            )
        root = Path.cwd() / "RESULTS" / "XRay" if directory is None else Path(directory)
        folder = root / f"XRay-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        if folder.exists():
            raise FileExistsError(f"X-Ray save destination already exists: {folder}")
        self._admit_save_canvases()
        with _staged_export(folder) as staging:
            self._save_images(staging)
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
            self.last_error = error
            self._set_status(str(error), error=True)
            return None

    def discard_optimization(self) -> None:
        """Discard previous optimizer evidence without changing manual bounds or samples.

        No explicit inputs.

        If a job is active, retain all evidence and report in the status area that the caller
        must wait. Otherwise clear the optimization result and its producing metadata, then
        redraw the cached projections. Projection freshness remains independent: removing a
        historical optimizer result permits a combined export only when the retained
        projections themselves are current.
        If no optimization result is stored, show a warning and keep the current display.

        Returns
        -------
        None
            No return value.
        """
        if self.active_job is not None:
            self._set_status("Wait for the active job before discarding optimization", warning=True)
            return
        if self.runtime.optimization_result is None:
            self._set_status("Nothing discarded: no optimization result is stored", warning=True)
            self.figure.canvas.draw_idle()
            return
        self.runtime.discard_optimization()
        self.refresh(evaluate=False)
        self._set_status("Optimization result discarded: current box and projections preserved")
        self.figure.canvas.draw_idle()

    def _admit_save_canvases(self) -> None:
        """Validate the size and resolution of every export image of a save before writing.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the current canvas, the full export canvas, or a cropped projection has a size
            or resolution that is not a positive finite number.

        Notes
        -----
        Validating every image first means that a save with an invalid image size fails
        before any file is written. No pixel or memory limit applies.
        """
        self._admit_canvas()
        dpi = self.render_policy.export_dpi
        figure_size = self.figure.get_size_inches()
        self.render_policy.plan(
            len(self.axes),
            float(figure_size[0]),
            float(figure_size[1]),
            dpi=dpi,
        )
        if self.axes:
            self.figure.canvas.draw()
            renderer = cast(Any, self.figure.canvas).get_renderer()
            for axes in self.axes.values():
                bbox = axes.get_tightbbox(renderer)
                if bbox is None:
                    continue
                extent = bbox.transformed(self.figure.dpi_scale_trans.inverted())
                self.render_policy.plan(1, extent.width, extent.height, dpi=dpi)

    def _save_images(self, folder: Path) -> None:
        """Save the combined figure and one cropped Portable Network Graphics (PNG) image per axes.

        The method renders the whole figure once at ``render_policy.export_dpi``, which
        defaults to 300 dots per inch (DPI), and writes it as ``projections.png``. Then it
        crops one image for each projection from that render and writes it. Files are named
        after their variable pairs. The method filters invalid filename characters. When names
        would collide without regard to letter case, it adds the pair indices, then a
        counter.

        Parameters
        ----------
        folder : pathlib.Path
            Existing staging folder that receives the images.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        OSError
            If an image cannot be written.
        RuntimeError
            If the render does not have the pixel size of the figure at the export resolution.

        Notes
        -----
        :meth:`save` validates every image size first, in ``_admit_save_canvases``.

        Each projection image holds the pixels of the render inside the tight bounding box of
        its axes. This box is the smallest rectangle around the axes, its labels, and its tick
        labels. The box comes from a draw at the current figure resolution and is converted to
        export pixels. Its corner is rounded to the nearest pixel, and its width and height
        are truncated, as Matplotlib sizes an image with ``bbox_inches``. A crop therefore
        matches a separate ``savefig(..., bbox_inches=extent)`` render to within half a pixel
        of position, and it costs no second render.

        Two cases keep a separate render. In the first case, a box extends outside the figure,
        for example with a long axis label at the figure edge. The figure render does not hold
        the pixels outside the figure, so that projection image is rendered with
        ``bbox_inches=extent``. In the second case, the Matplotlib setting
        ``savefig.bbox="tight"`` crops a saved figure. Then ``projections.png`` comes from its
        own ``savefig`` call, and the crops still come from the whole-figure render.
        """

        dpi = self.render_policy.export_dpi
        buffer = io.BytesIO()
        # The crops need the whole figure, whatever the savefig.bbox setting. The explicit
        # figure bounds override that setting for this call only.
        self.figure.savefig(buffer, format="rgba", dpi=dpi, bbox_inches=self.figure.bbox_inches)
        width_inches, height_inches = self.figure.get_size_inches()
        rows, columns = int(height_inches * dpi), int(width_inches * dpi)
        if buffer.getbuffer().nbytes != rows * columns * 4:
            raise RuntimeError("the export render does not have the expected pixel size")
        image = np.frombuffer(buffer.getbuffer(), dtype=np.uint8).reshape(rows, columns, 4)
        if plt.rcParams["savefig.bbox"] is None:
            mpimg.imsave(folder / "projections.png", image, format="png", origin="upper", dpi=dpi)
        else:
            self.figure.savefig(folder / "projections.png", dpi=dpi)
        if not self.axes:
            return
        self.figure.canvas.draw()
        renderer = cast(Any, self.figure.canvas).get_renderer()
        names = tuple(item.name for item in self.domain.variables)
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
            left = round(extent.x0 * dpi)
            width = int(extent.width * dpi)
            height = int(extent.height * dpi)
            top = rows - round(extent.y0 * dpi) - height
            if left < 0 or top < 0 or left + width > columns or top + height > rows:
                # Part of the box lies outside the figure, so only its own render draws it.
                self.figure.savefig(folder / filename, dpi=dpi, bbox_inches=extent)
                continue
            mpimg.imsave(
                folder / filename,
                np.ascontiguousarray(image[top : top + height, left : left + width]),
                format="png",
                origin="upper",
                dpi=dpi,
            )

    def show(self, *, block: bool | None = None) -> None:
        """Display the controller figure with the active Matplotlib rendering implementation.

        Parameters
        ----------
        block : bool or None, optional
            Value forwarded to :func:`matplotlib.pyplot.show`. ``None`` lets
            Matplotlib choose from the current interactive mode and rendering implementation.

        Returns
        -------
        None
            No return value.
        """

        plt.show(block=block)

    def close(self, *, wait: bool | None = None) -> None:
        """Request cancellation and close the controller's main and editor windows.

        By default, the method waits for the worker until it returns or the job deadline passes. A
        model function that runs past the deadline can continue, but its isolated result is
        discarded. The ``wait`` argument overrides the waiting rule. Closing the figures releases
        their graphical resources.

        Parameters
        ----------
        wait : bool | None, default=None
            True waits until the worker returns, False does not wait, and None waits at most
            until the job deadline.

        Returns
        -------
        None
            No return value.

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
        if self.editor_figure is not None:
            for editor in self.editors.values():
                editor.stop_typing()
            plt.close(self.editor_figure)
            self.editor_figure = None
        self._active_job = None
        if self._figure is not None:
            plt.close(self._figure)
            self._figure = None
        self.axes.clear()
        self._boundary_lines.clear()
        self._boundary_patches.clear()
        self.buttons.clear()
        self.editors.clear()
        self._editor_buttons.clear()
        self.sliders = ()
        self.qoi_checkboxes = None
        self._status_artist = None
        self._freshness_artist = None
        self._data_points_artist = None
        self._discard_hint_artist = None
        self._active_drag = None
        self._drag_axes = None

    def _on_close_event(self, _event: Event) -> None:
        """Release an already-closing window without waiting on user functions.

        Matplotlib calls this handler with the close event, which it does not use.

        Parameters
        ----------
        _event : Event
            Unused Matplotlib close event. The handler closes controller ownership without
            waiting.

        Returns
        -------
        None
            No return value.
        """
        self.close(wait=False)

    def cancel_background_job(self) -> bool:
        """Request cancellation of the active projection or optimization job.

        No explicit inputs.

        Returns
        -------
        bool
            True when an unfinished controller job received the request.

        Notes
        -----
        Cancellation is cooperative: projection work checks the request between evaluation
        batches and between variable pairs. Optimization can finish internally, but its
        proposal is discarded after cancellation.
        """
        if self._active_job is None:
            return False
        cancelled = self.job_service.cancel(self._active_job)
        if cancelled:
            self._set_status("Cancelling…")
            self.figure.canvas.draw_idle()
        return cancelled

    def _child_rng(self) -> np.random.Generator:
        """Create the random generator of one model computation from a child seed.

        No explicit inputs.

        A seed is an integer that fixes the start state of a random generator, so the same
        seed gives the same random draws.

        Returns
        -------
        numpy.random.Generator
            New generator seeded with one integer in ``[0, 2**63 - 1)`` drawn from the
            controller generator, which construction converted from ``rng``.

        Notes
        -----
        Synchronous calls and background jobs both use this derivation, so the same
        controller seed gives the same samples on both paths. The computation advances only
        its own generator; a worker thread therefore never shares a generator with the
        controller thread.
        """
        seed = int(self._generator.integers(0, np.iinfo(np.int64).max))
        return np.random.default_rng(seed)

    def _require_no_active_job(self) -> None:
        """Raise RuntimeError while a background job evaluates the model.

        No explicit inputs.

        The worker evaluates a copy of the inputs with the same model object. A synchronous
        evaluation at the same time would call that model from two threads, and an input
        edit would make the running job obsolete. Widgets are disabled during a job for the
        same reason.

        Returns
        -------
        None
            No return value.
        """
        self._require_source_mode()
        if self._active_job is not None:
            raise RuntimeError(
                "an X-Ray background job is running; wait for it or cancel it before model work"
            )

    def _require_source_mode(self) -> None:
        """Reject a source-mode change before the window edits or redraws its inputs.

        The method has no inputs and returns None. A model window and a stored-data window
        have different controls. A replacement mode therefore needs a new controller.
        """
        if (self.domain.sample_data is not None) != self._stored_source:
            raise ValueError("an X-Ray window keeps its source mode; create a new controller")

    def _start_job(self, kind: XRayJobKind) -> None:
        """Submit projection evaluation or optimization to the background worker.

        Update, Optimize, shortcuts, and a committed optimization request computation through
        this method. Ignore the request while a job runs or after closure.
        Reserve a worker generator, disable the controls that change model inputs, and report
        submission errors in the status. All Matplotlib updates stay on the controller thread.

        Parameters
        ----------
        kind : XRayJobKind
            ``PROJECTION_EVALUATION`` or ``OPTIMIZATION``.

        Returns
        -------
        None
            No return value.
        """
        if self._active_job is not None or self._closed:
            return
        self.last_error = None
        try:
            self._require_source_mode()
            if kind is XRayJobKind.OPTIMIZATION:
                handle = self.job_service.submit_optimization(self.runtime, rng=self._child_rng())
            else:
                handle = self.job_service.submit_projection_evaluation(
                    self.runtime, rng=self._child_rng()
                )
        except Exception as error:
            self.last_error = error
            self._set_status(str(error), error=True)
            return
        self._active_job = handle
        self._set_background_controls(False)
        self._set_status(
            "Optimizing…" if kind is XRayJobKind.OPTIMIZATION else "Updating projections…"
        )
        self.figure.canvas.draw_idle()

    def poll_jobs(self) -> None:
        """Read worker events and apply them on the controller thread.

        No explicit inputs.

        The method ignores events for other jobs and shows progress events in the status area.
        After a final event, it restores the controls and applies the outcome. A cancellation
        shows a status. A timeout or a failure is stored in :attr:`last_error`. A completed
        result is committed. An interactive canvas calls this method on a timer.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        RuntimeError
            If called from a thread other than the one that created the controller.

        Notes
        -----
        A revision counts changes to model inputs. The method discards a completed result, with
        a status message, when the domain identity or revision differs from the result's
        producing domain. A direct domain edit during the job causes this difference.
        Comparing revisions prevents the controller from accepting outdated results.
        """
        if get_ident() != self._ui_thread_identifier:
            raise RuntimeError("X-Ray job events must be applied on the controller thread")
        for event in self.job_service.poll_events():
            if self._active_job is None or event.handle != self._active_job:
                continue
            if isinstance(event, XRayJobProgress):
                action = (
                    "Optimizing" if event.handle.kind is XRayJobKind.OPTIMIZATION else "Updating"
                )
                self._set_status(f"{action}… {event.completed}/{event.total}")
                self.figure.canvas.draw_idle()
                continue
            self._active_job = None
            self._set_background_controls(True)
            if isinstance(event, XRayJobCancelled):
                self._set_status("Background job cancelled", warning=True)
            elif isinstance(event, XRayJobTimedOut):
                self.last_error = TimeoutError(
                    f"Background job exceeded {event.timeout_seconds:g} seconds; "
                    "its result was discarded"
                )
                self._set_status(str(self.last_error), error=True)
            elif isinstance(event, XRayJobFailed):
                self.last_error = event.error
                self._set_status(str(event.error), error=True)
            elif isinstance(event, XRayJobCompleted):
                result = event.result
                if (result.domain_identity, result.domain_revision) != (
                    self.domain.identity,
                    self.domain.revision,
                ):
                    self._set_status("Discarded stale background result", warning=True)
                else:
                    try:
                        self._apply_background_result(result)
                    except Exception as error:
                        self.last_error = error
                        self._set_status(str(error), error=True)
            self._update_freshness_notice()
            self.figure.canvas.draw_idle()

    def _apply_background_result(
        self,
        result: XRayProjectionResult | XRayOptimizationResult,
    ) -> None:
        """Commit a worker result into the session and redraw on the controller thread.

        Projection results redraw cached samples. Optimization results update sliders, then
        queue fresh projection evaluation.

        Parameters
        ----------
        result : XRayProjectionResult | XRayOptimizationResult
            Completed worker result whose producing domain matches the current domain.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the session rejects the result or the canvas size is not a positive finite
            number.
        """
        self.runtime.commit_result(result)
        if isinstance(result, XRayProjectionResult):
            self.refresh(evaluate=False)
            self._show_stored_optimization_outcome()
            return
        self._sync_sliders()
        self.refresh(evaluate=False)
        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _show_stored_optimization_outcome(self) -> None:
        """Show stored-row trimming counts and the limits of that evidence.

        The method has no inputs and returns None. A stored-data optimization evaluates no new
        design. Remaining nonvalid rows or an incomplete search produce a warning.
        """
        result = self.runtime.optimization
        if (
            self.last_error is not None
            or not isinstance(result, XRayStoredBoxResult)
            or not self.runtime.is_current("optimization")
        ):
            return
        message = (
            f"The box holds {result.number_valid_rows} of {result.total_valid_rows} valid stored "
            f"rows and {result.number_other_rows} other rows. No new design was evaluated, "
            "so a region without rows is untested."
        )
        if result.trimming_complete is None:
            message += " The custom trimmer did not report whether its pass search completed."
        elif not result.trimming_complete:
            message += " The trimming pass limit was reached."
        self._set_status(
            message,
            warning=result.number_other_rows > 0 or not result.trimming_complete,
        )
        self.figure.canvas.draw_idle()

    def _set_background_controls(self, active: bool) -> None:
        """Enable or disable model-affecting widgets during isolated work.

        ``active=True`` enables the sliders, the requirement checkboxes, and every button
        except Cancel; ``active=False`` disables them. The Cancel button always takes the
        opposite state, so it works only while a job runs.

        Parameters
        ----------
        active : bool
            True enables model-edit controls and disables Cancel. False applies the opposite
            state.

        Returns
        -------
        None
            No return value.
        """
        for slider in self.sliders:
            slider.set_active(active)
        for name, button in self.buttons.items():
            button.set_active(not active if name == "cancel" else active)
        if self.qoi_checkboxes is not None:
            self.qoi_checkboxes.active = active

    def _build_figure(self) -> None:
        """Create projection axes, status text, controls, and input-event callbacks.

        No explicit inputs.

        The method sizes the grid from ``domain.desired_pairs`` and the maximum plots per row. It
        hides unused cells and validates the render plan before figure creation. The controller
        keeps every figure and axes reference. A callback is a function that Matplotlib calls when
        an input event, such as a mouse press, occurs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the planned window size or resolution is not a positive finite number.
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
        )
        self._figure, grid = plt.subplots(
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
            top=0.86,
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
        self._freshness_artist = self.figure.text(0.07, 0.995, "", fontsize=8, va="top", wrap=True)
        self._status_artist = self.figure.text(0.07, 0.94, "", fontsize=9, va="top", wrap=True)
        if self.domain.sample_data is not None:
            self._data_points_artist = self.figure.text(
                0.97,
                0.275,
                f"Data points: {self.domain.sample_data.number_rows}",
                ha="right",
                fontsize=9,
            )
        self._build_controls(control_height)
        self.figure.canvas.mpl_connect("button_press_event", self._on_mouse_press)
        self.figure.canvas.mpl_connect("close_event", self._on_close_event)
        self.figure.canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        self.figure.canvas.mpl_connect("button_release_event", self._on_mouse_release)
        self.figure.canvas.mpl_connect("key_press_event", self._on_key_press)

    def _admit_canvas(self) -> XRayRenderPlan:
        """Validate the current canvas size and resolution before drawing.

        No explicit inputs.

        The method builds a render plan from inches and dots per inch (DPI) with
        ``render_policy``. It stores the validated plan in :attr:`last_render_plan`.

        Returns
        -------
        XRayRenderPlan
            Plan of the current main-window canvas.

        Raises
        ------
        ValueError
            If the canvas size or resolution is not a positive finite number.
        """
        width, height = self.figure.get_size_inches()
        self.last_render_plan = self.render_policy.plan(
            len(self.axes),
            float(width),
            float(height),
            dpi=self.figure.dpi,
        )
        return self.last_render_plan

    def _place_on_monitor(self, manager: FigureManagerBase) -> None:
        """Move the window to the configured monitor when the window exposes screen information.

        The method uses the available geometry of monitor ``domain.monitor`` (one-based), or of
        the last monitor when fewer exist, and maximizes the window. If the rendering
        implementation lacks that interface or positioning fails, the window stays in place.

        Parameters
        ----------
        manager : FigureManagerBase
            Matplotlib figure manager. Only a manager whose ``window`` has a Qt-style
            ``windowHandle`` method is moved.

        Returns
        -------
        None
            No return value.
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
        """Create variable sliders, command buttons, and requirement activation checkboxes.

        Show at most six variables and six quantities of interest (QoIs) on their current
        pages. A widget calls a configured function when an input event occurs; such an
        event-driven function is a callback. Bind each widget to the controller callback that
        updates domain state. Construct the sliders without a figure draw and request one draw
        after all controls exist, because a noninteractive canvas renders every draw request.

        Parameters
        ----------
        control_height : float
            Fraction of figure height reserved beneath the projection grid.

        Returns
        -------
        None
            No return value.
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
            slider = _QuietRangeSlider(
                slider_axes,
                wrap_text_to_limit(label, 14),
                variable.lower,
                variable.upper,
                valinit=(variable.box_lower, variable.box_upper),
                valfmt="%.12g",
            )
            # Later value changes draw the figure, as for any slider.
            slider.drawon = True
            slider.label.set_fontsize(8)
            slider.valtext.set_fontsize(8)
            slider.on_changed(partial(self._on_slider, index))
            sliders.append(slider)
        self.sliders = tuple(sliders)

        button_y = control_height - 0.045

        def cancel_event(event: Event) -> bool:
            """Request cancellation and return whether an unfinished job received the request.

            Parameters
            ----------
            event : Event
                Matplotlib button event accepted by the callback contract but otherwise unused.

            Returns
            -------
            bool
                Request cancellation and return whether an unfinished job received the request.
            """
            return self.cancel_background_job()

        for index, (name, label, callback) in enumerate(
            (
                ("update", "Update plot", self._on_update),
                ("optimize", "Optimize", self._on_optimize),
                ("save", "Save", self._on_save),
                ("cancel", "Cancel", cancel_event),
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
            page = self.domain.quantities_of_interest[qoi_start : qoi_start + 6]
            labels = [cast(str, item.display_name) for item in page]
            status = [item.active for item in page]
            self._qoi_widget_status = tuple(status)
            self.qoi_checkboxes = CheckButtons(
                axes, [wrap_text_to_limit(label, 26) for label in labels], status
            )
            for label_artist in self.qoi_checkboxes.labels:
                label_artist.set_fontsize(9)
            self.qoi_checkboxes.on_clicked(self._on_qoi_toggle)

        def open_design_editor_event(event: Event) -> Figure:
            """Open and return the controller-owned Design editor figure.

            Parameters
            ----------
            event : Event
                Matplotlib button event accepted by the callback contract but otherwise unused.

            Returns
            -------
            Figure
                Open and return the controller-owned Design editor figure.
            """
            return self.open_editor()

        def page_variables_event(event: Event) -> None:
            """Advance the variable-control page when the controller has no active job.

            Parameters
            ----------
            event : Event
                Matplotlib button event accepted by the callback contract but otherwise unused.

            Returns
            -------
            None
                No return value.
            """
            return self._page_controls(True)

        def page_quantities_event(event: Event) -> None:
            """Advance the quantity-of-interest page when the controller has no active job.

            Parameters
            ----------
            event : Event
                Matplotlib button event accepted by the callback contract but otherwise unused.

            Returns
            -------
            None
                No return value.
            """
            return self._page_controls(False)

        def discard_optimization_event(event: Event) -> None:
            """Discard retained optimization evidence while keeping the current solution box.

            Parameters
            ----------
            event : Event
                Matplotlib button event accepted by the callback contract but otherwise unused.

            Returns
            -------
            None
                No return value.
            """
            return self.discard_optimization()

        for index, (name, label, editor_callback) in enumerate(
            (
                ("edit", "Edit [E]", open_design_editor_event),
                ("variables", "Variables >", page_variables_event),
                ("quantities", "QoIs >", page_quantities_event),
                (
                    "discard_optimization",
                    "Discard\noptimization\nresult",
                    discard_optimization_event,
                ),
            )
        ):
            axis = self.figure.add_axes((0.12 + index * 0.22, 0.005, 0.20, 0.05))
            button = Button(axis, label)
            button.label.set_fontsize(7 if name == "discard_optimization" else 9)
            button.on_clicked(editor_callback)
            self.buttons[name] = button
            if name == "discard_optimization":
                button.label.set_linespacing(0.9)
                button.label.set_verticalalignment("center")
                self._discard_hint_artist = axis.annotate(
                    "Remove the optimization result and its input record.\n"
                    "Keep the current box, samples, and evaluations.",
                    xy=(1, 1),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="right",
                    va="bottom",
                    fontsize=8,
                    bbox={"boxstyle": "round", "facecolor": "lightyellow", "edgecolor": "0.5"},
                    visible=False,
                    annotation_clip=False,
                )
        # The sliders did not draw during construction (see _QuietRangeSlider). One request
        # shows all new controls.
        self.figure.canvas.draw_idle()

    def _rebuild_controls(self) -> None:
        """Retire current widget events and recreate controls from current domain records.

        No explicit inputs.

        Disconnect each widget before removing its axes. New sliders use the updated design-space
        interval, and checkboxes use the current requirement flags. Retirement prevents removed
        controls from retaining canvas events across design edits or page changes.

        Returns
        -------
        None
            No return value.
        """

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
        """Draw one projection with the sample categories of ``plot_projection``.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Destination axes for the selected dimension pair.
        projection : ProjectionEvaluation
            Retained projection: samples, labels, model rejections, and the one-based
            ``requirement_violated`` index of each bad row.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        :func:`designopt.sso.plotting.plot_projection` decides which rows are physically
        infeasible, violate a requirement, are model rejected, or are valid, so the window and
        the library plots apply one rule. The domain plot options style the categories.
        Model-rejected rows use the bad-sample options.

        The session computed ``requirement_violated`` with the domain's color criterion.
        Drawing reads these retained indices and draws no random numbers, so a redraw cannot
        recolor samples. Each requirement uses its quantity's violation color and text. With
        the criterion None, every violated row is drawn as one class in one common color.

        The controller's draggable bound lines show the solution box, so this call draws no
        static interval guides or box outline.
        """

        quantities = self.domain.quantities_of_interest
        colors: tuple[object, ...] = tuple(item.violation_color for item in quantities)
        labels = tuple(wrap_text_to_limit(item.violation_text, 36) for item in quantities)
        if self.domain.marker_colors_criterion is None:
            # One common color: merge every violated requirement into class 1.
            projection = replace(
                projection,
                requirement_violated=np.minimum(projection.requirement_violated, 1),
            )
            colors, labels = ("C3",), ("bad",)
        plot_projection(
            axes,
            projection,
            requirement_colors=colors or ("C3",),
            requirement_labels=labels,
            plot_intervals=False,
            plot_solution_box=False,
            valid_options=self.domain.plot_options_valid,
            bad_options=self.domain.plot_options_bad,
            infeasible_options=self.domain.plot_options_physically_infeasible,
            fix_navigation=False,
        )
        if self.domain.sample_data is not None:
            count = projection.samples.shape[0]
            axes.set_title(f"{count} {'point' if count == 1 else 'points'}")
            for artist in axes.collections:
                if artist.get_label() == "model rejected":
                    artist.set_label("rejected row")
        axes.legend(**{"fontsize": 8, **dict(self.domain.legend_options)})

    def _format_axes(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Apply variable limits, labels, units, and a square axes aspect.

        ``axes`` shows the design-variable ``pair`` (x index, y index). Its limits are the
        design-space intervals of these variables.

        Parameters
        ----------
        axes : Axes
            Projection axes whose limits, labels, and aspect are updated.
        pair : tuple[int, int]
            Zero-based horizontal and vertical design-variable indices.

        Returns
        -------
        None
            No return value.
        """

        x, y = pair
        variables = self.domain.variables
        axes.set_xlim(variables[x].lower, variables[x].upper)
        axes.set_ylim(variables[y].lower, variables[y].upper)
        label_options = dict(self.domain.axis_labels_options)
        if "size" not in label_options:
            label_options.setdefault("fontsize", 12)
        axes.set_xlabel(
            _variable_label(variables[x].display_name, variables[x].unit),
            **cast(dict[str, Any], label_options),
        )
        axes.set_ylabel(
            _variable_label(variables[y].display_name, variables[y].unit),
            **cast(dict[str, Any], label_options),
        )
        axes.set_box_aspect(1)

    def _plot_boundaries(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Draw four draggable solution-box lines and register their bound identities.

        Each line is registered with its variable, its lower or upper end, and its
        orientation, so a bound edit moves the same bound in every projection that shows the
        variable. The method draws a translucent selection rectangle behind each line. The
        rectangle spans the full opposite-axis range. Its half-width is
        ``patch_relative_width`` times the line's own axis range. The rectangle makes thin
        lines easier to select and drag.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that receive the lines and rectangles.
        pair : tuple[int, int]
            Zero-based design-variable indices on the horizontal and vertical axes.

        Returns
        -------
        None
            No return value.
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

    def _plot_boundary_patch(self, axes: Axes, boundary: _Boundary, position: float) -> None:
        """Draw and register a rectangular selection area around one solution bound.

        The rectangle is centered on the bound line. Its thickness across the line is
        ``2 * patch_relative_width`` times the current axis range of the bound's coordinate.
        Along the line, it spans the other coordinate's full range, so a thin line remains
        easy to select.

        Parameters
        ----------
        axes : matplotlib.axes.Axes
            Projection axes that receive the rectangle.
        boundary : _Boundary
            Variable, end, and orientation of the bound.
        position : float
            Bound value in the variable's design units.

        Returns
        -------
        None
            No return value.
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
        self._boundary_patches[rectangle] = boundary

    def _on_slider(self, variable: int, values: tuple[float, float]) -> None:
        """Update one solution interval and redraw its cached boundary geometry.

        If validation fails, restore the slider from retained domain bounds and report the
        error. Moving a slider does not evaluate the model. The domain revision makes previous
        numerical evidence historical; Update requests replacement projections when the user
        needs them. The synchronization guard prevents programmatic slider updates from
        re-entering this edit.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index bound to the slider.
        values : tuple[float, float]
            New lower and upper solution bounds from the slider.

        Returns
        -------
        None
            No return value.
        """

        if self._closed or not self._slider_callback_enabled:
            return
        lower, upper = values
        bounds = self.domain.solution_box.as_array()
        bounds[:, variable] = (lower, upper)
        try:
            self._require_source_mode()
            self.domain.set_solution_box(bounds)
        except Exception as error:
            self.last_error = error
            self._sync_sliders()
            self._set_status(str(error), error=True)
            return
        self._update_boundary_positions()

    def _on_qoi_toggle(self, label: str | None) -> None:
        """Copy changed quantity-of-interest (QoI) checkbox flags into the domain.

        The callback compares checkbox positions with their saved flags, so duplicate labels
        remain unambiguous. Then it keeps the projections historical until Update plot. ``label`` is
        the clicked label from Matplotlib; None, a closed controller, or an active job ignores
        the click.

        Parameters
        ----------
        label : str | None
            Clicked requirement label. None ignores the callback; checkbox positions identify
            duplicate labels.

        Returns
        -------
        None
            No return value.
        """

        if self._closed or label is None or self._active_job is not None:
            return
        if self.qoi_checkboxes is None:
            return
        status = tuple(bool(value) for value in self.qoi_checkboxes.get_status())
        quantities = list(self.domain.quantities_of_interest)
        start = self._qoi_page * 6
        for index, (old, new) in enumerate(zip(self._qoi_widget_status, status, strict=True)):
            if old != new:
                quantities[start + index] = replace(quantities[start + index], active=new)
        try:
            self._require_source_mode()
            self.domain.set_quantities_of_interest(quantities)
        except Exception as error:
            self.last_error = error
            self._sync_qoi_checkboxes()
            self._set_status(str(error), error=True)
            return
        self._sync_qoi_checkboxes()
        self.refresh(evaluate=False)

    def _on_update(self, _event: Event) -> None:
        """Handle the update button by evaluating and redrawing projections.

        Parameters
        ----------
        _event : Event
            Unused Matplotlib button event. The controller state determines the requested
            action.

        Returns
        -------
        None
            No return value.
        """

        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _on_optimize(self, _event: Event) -> None:
        """Handle the optimize button by running the controller optimization.

        Parameters
        ----------
        _event : Event
            Unused Matplotlib button event. The controller state determines the requested
            action.

        Returns
        -------
        None
            No return value.
        """

        self._start_job(XRayJobKind.OPTIMIZATION)

    def _on_save(self, _event: Event) -> None:
        """Handle the Save button and retain write errors in the graphical user interface (GUI).

        Parameters
        ----------
        _event : Event
            Unused Matplotlib button event. The controller state determines the requested
            action.

        Returns
        -------
        None
            No return value.
        """

        if self._closed:
            return
        self.save_safely(self.runtime.save_directory)

    def _on_mouse_press(self, event: MouseEvent) -> None:
        """Start a solution-bound drag or select the nearest sample in the clicked projection.

        The method measures the click distance to each of the four bounds in units of
        ``patch_relative_width`` times that coordinate's design-space range. When the nearest
        bound is at most one unit away, it starts dragging that bound. The default relative
        half-width is one percent. Other clicks use normalized sample distance through
        :meth:`select_nearest`. An active job or a click outside the projection axes is
        ignored.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            Mouse press with the clicked axes and data coordinates.

        Returns
        -------
        None
            No return value.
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

        def boundary_distance(item: tuple[float, _Boundary]) -> float:
            """Return the normalized distance used to select the nearest solution boundary.

            Parameters
            ----------
            item : tuple[float, _Boundary]
                Normalized nonnegative cursor distance and the associated solution-bound
                identity.

            Returns
            -------
            float
                the normalized distance used to select the nearest solution boundary.
            """
            return item[0]

        distance, boundary = min(candidates, key=boundary_distance)
        if distance <= 1:
            self._active_drag = boundary
            self._drag_axes = event.inaxes
        else:
            self.select_nearest(pair, event.xdata, event.ydata)

    def _on_mouse_motion(self, event: MouseEvent) -> None:
        """Move the active boundary within its original projection axes.

        The method clamps a lower bound between the design-space lower bound and the retained upper
        bound. The symmetric rule applies to an upper bound. These limits preserve interval ordering
        and containment while the pointer moves. Motion redraws geometry; release requests model
        work. ``event`` is the mouse motion; motion outside the drag axes is ignored. A pointer over
        Discard optimization result shows the action's explanation.

        Parameters
        ----------
        event : MouseEvent
            Mouse-motion event. Data coordinates are used only inside the original drag axes.

        Returns
        -------
        None
            No return value.
        """

        hint = self._discard_hint_artist
        discard = self.buttons.get("discard_optimization")
        if hint is not None and discard is not None:
            visible = event.inaxes is discard.ax and self._active_drag is None
            if visible != hint.get_visible():
                hint.set_visible(visible)
                self.figure.canvas.draw_idle()
        boundary = self._active_drag
        if boundary is None or event.inaxes is not self._drag_axes:
            return
        coordinate = event.xdata if boundary.vertical else event.ydata
        if coordinate is None:
            return
        try:
            self._require_source_mode()
        except ValueError as error:
            self.last_error = error
            self._set_status(str(error), error=True)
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
        """Finish an active drag and leave classifications historical until Update plot.

        Parameters
        ----------
        _event : MouseEvent
            Unused mouse-release event. The retained projection rows stay unchanged.

        Returns
        -------
        None
            No return value.
        """

        if self._active_drag is not None:
            self._active_drag = None
            self._drag_axes = None
            self._update_boundary_positions()

    def _sync_sliders(self) -> None:
        """Copy current-page solution bounds into sliders without repeating domain edits.

        No explicit inputs.

        Disable the controller's slider-edit callback during synchronization and restore it in
        finally. Slider events can still occur, but the guard prevents recursive bound updates.

        Returns
        -------
        None
            No return value.
        """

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
        """Move registered lines and selection patches to current domain bounds without sampling.

        No explicit inputs.

        Each boundary record identifies its variable, endpoint, and orientation. Shared-variable
        projections therefore move together. Recenter patches using their existing width or height
        so the visible selection area follows its line.

        Returns
        -------
        None
            No return value.
        """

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
        self._update_freshness_notice()
        self.figure.canvas.draw_idle()

    def _update_freshness_notice(self) -> None:
        """Show whether current inputs changed since the last retained plot update.

        The method has no explicit inputs and returns None. It reads the session's projection
        configuration evidence and updates the persistent text. An unchanged opaque model
        remains unverifiable because its hidden inputs cannot be inspected.
        """
        status = self.runtime.result_configuration_status("projection")
        if not status["producing_inputs_available"]:
            message = "No plot update is available. Press Update plot to evaluate the inputs."
        elif status["inputs_changed"]:
            message = (
                "Inputs changed since the last plot update. Press Update plot to evaluate them."
            )
        elif not status["inputs_match"]:
            message = "Inputs of the last plot update cannot be checked. Press Update plot."
        else:
            message = "Inputs unchanged since the last plot update."
            if not status["provenance_verifiable"]:
                message += " Changes inside the model cannot be checked."
        if self.domain.sample_data is not None:
            message = message.replace("evaluate the inputs", "select and label the stored rows")
            message = message.replace("evaluate them", "select and label the stored rows")
        artist = cast(Text, self._freshness_artist)
        artist.set_text(message)
        artist.set_color("darkorange" if status["inputs_changed"] else "black")

    def _set_status(self, message: str, *, error: bool = False, warning: bool = False) -> None:
        """Render the last outcome, using red for errors and dark orange for warnings.

        ``message`` replaces the status text. An error takes precedence over a warning.
        Neither outcome opens a dialog, so hidden and visible windows report the same way.

        Parameters
        ----------
        message : str
            Replacement status text.
        error : bool, optional
            True adds an Error prefix and uses red text.
        warning : bool, optional
            True adds a Warning prefix and uses dark orange text when error is False.

        Returns
        -------
        None
            No return value.
        """

        artist = cast(Text, self._status_artist)
        prefix = "Error: " if error else "Warning: " if warning else ""
        artist.set_text(prefix + message)
        artist.set_color("red" if error else "darkorange" if warning else "black")

    def _sync_qoi_checkboxes(self) -> None:
        """Copy domain requirement flags into the visible quantity-of-interest (QoI) checkboxes.

        No explicit inputs.

        Disable widget events during synchronization to prevent recursive edits.

        Returns
        -------
        None
            No return value.
        """
        if self.qoi_checkboxes is None:
            return
        widget = self.qoi_checkboxes
        start = self._qoi_page * 6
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
        self._qoi_widget_status = status

    def _page_controls(self, variables: bool) -> None:
        """Cycle the visible six-row variable or requirement page when no model job is active.

        Wrap the page index within the configured record count, then retire and rebuild its
        widgets. Paging changes presentation only; domain records and numerical evidence
        remain. ``variables=True`` pages the design variables; False pages the quantities of
        interest.

        Parameters
        ----------
        variables : bool
            True pages the design-variable controls. False pages the quantity-of-interest
            controls.

        Returns
        -------
        None
            No return value.
        """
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
        """Handle main-window edit, update, optimize, save, paging, and cancellation shortcuts.

        Keys: ``e`` opens the editor, ``u`` updates, ``o`` optimizes, ``s`` saves, ``right``
        and ``left`` page the variables and the quantities of interest, and ``escape``
        cancels. Escape requests cancellation even during an active job. Other commands wait
        for an idle controller so they cannot mix numerical input edits with isolated worker
        evidence. Numeric editor entry uses a separate TextBox keyboard handler.

        Parameters
        ----------
        event : Event
            Matplotlib key event. Missing or unrecognized key values leave the controller
            unchanged.

        Returns
        -------
        None
            No return value.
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

        Show at most six records per page. Applying a row validates every field before
        updating domain state. If validation fails, rebuild the fields from retained valid
        values.

        Parameters
        ----------
        kind : str, default="Design"
            ``Design``, ``QoI``, ``Parameters`` or ``Output`` editor page.
        page : int, default=0
            Nonnegative zero-based page, containing at most six editable records. For the
            record editors, a page beyond the last wraps around to the first pages.

        Returns
        -------
        matplotlib.figure.Figure
            Controller-owned editor window. Each Apply button validates the
            complete row as one change. Rejected edits restore retained valid values.

        Raises
        ------
        ValueError
            If kind is unknown or page is negative.

        Notes
        -----
        Retire earlier editor widgets before replacing a page. Text fields propose complete
        records; applying a row validates it before installing domain state. This avoids invalid
        intermediate intervals when both outer bounds and solution bounds move together.
        The editor window has the fixed size 11 x 5.5 inches at ``render_policy.render_dpi``.
        """
        if kind not in {"Design", "QoI", "Parameters", "Output"}:
            raise ValueError("unknown editor kind")
        if page < 0:
            raise ValueError("editor page must be nonnegative")
        if self.editor_figure is None or not plt.fignum_exists(self.editor_figure.number):
            self.editor_figure = plt.figure(figsize=(11, 5.5), dpi=self.render_policy.render_dpi)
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
            columns: tuple[str, ...] = ("directory",)
            row_values = [str(self.runtime.save_directory or Path.cwd() / "RESULTS" / "XRay")]
            if self.domain.sample_data is None:
                columns = ("samples", *columns)
                row_values.insert(0, str(self.domain.number_samples_per_plot or 3000))
            values = [row_values]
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

            def next_editor_page_event(event: Event) -> Figure:
                """Open and return the next editor page, wrapping within the captured page count.

                Parameters
                ----------
                event : Event
                    Matplotlib button event accepted by the callback contract but otherwise unused.

                Returns
                -------
                Figure
                    Open and return the next editor page, wrapping within the captured page count.
                """
                return self.open_editor(kind, (page + 1) % total_pages)

            next_button.on_clicked(next_editor_page_event)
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
        # Window managers show editor windows even when pyplot's interactive mode is off.
        # Rendering implementations without a graphical interface have no desktop window.
        manager = figure.canvas.manager
        if manager is not None and figure.canvas.required_interactive_framework is not None:
            manager.show()
        return figure

    def _open_editor_event(self, kind: str, event: Event) -> None:
        """Open the ``kind`` editor page in response to a button event; ``event`` is unused.

        Parameters
        ----------
        kind : str
            Editor group: Design, QoI, Parameters, or Output.
        event : Event
            Unused Matplotlib button event.

        Returns
        -------
        None
            No return value.
        """
        self.open_editor(kind)

    def _apply_editor_event(self, row: int, event: Event) -> None:
        """Apply editor row ``row`` in response to its button event; ``event`` is unused.

        Parameters
        ----------
        row : int
            Zero-based record index across editor pages.
        event : Event
            Unused Matplotlib Apply-button event.

        Returns
        -------
        None
            No return value.
        """
        self._apply_editor_row(row)

    def _on_editor_key(self, event: Event) -> None:
        """Navigate exact editors by keyboard and apply the focused row.

        Keys: ``alt+d``, ``alt+q``, ``alt+p``, and ``alt+o`` open an editor page, ``tab`` and
        ``shift+tab`` move the focus, ``ctrl+enter`` applies the focused row, and ``escape``
        closes the editor window.

        Parameters
        ----------
        event : Event
            Matplotlib key event. Missing or unrecognized key values leave the controller
            unchanged.

        Returns
        -------
        None
            No return value.
        """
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
        """Validate a complete editor row, apply it, and restore rejected field values.

        If a job is active, reject the edit with a status message. Input changes redraw cached
        geometry and leave the projections historical until Update plot. Color and destination
        changes reuse current numeric evidence. A validation failure is stored in
        :attr:`last_error` and shown in the status area.

        Parameters
        ----------
        row : int
            Zero-based record index of the row to apply, counted over all pages.

        Returns
        -------
        None
            No return value.
        """
        if self._active_job is not None:
            self._set_status("Wait for the active job before editing", error=True)
            self.open_editor(self._editor_kind, self._editor_page)
            return
        kind = self._editor_kind
        text = {
            key.split(":")[-1]: editor.text
            for key, editor in self.editors.items()
            if key.startswith(f"{kind}:{row}:")
        }
        try:
            self._require_source_mode()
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
                destination = Path(text["directory"]).expanduser()
                if self.domain.sample_data is None:
                    count = int(text["samples"])
                    evaluate = count != (self.domain.number_samples_per_plot or 3000)
                    if evaluate:
                        self.domain.configure(number_samples_per_plot=count)
                self.runtime.save_directory = destination
            self.refresh(evaluate=False)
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
    rng: np.random.Generator | int | None = None,
    synchronous_initial: bool | None = None,
    render_policy: XRayRenderPolicy | None = None,
) -> XRayController:
    """Create a validated Box X-Ray graphical user interface (GUI) controller.

    The function builds the figure and controls. It then computes initial projections synchronously
    or submits a background job. Synchronous work completes before return; asynchronous work
    completes later through worker messages. The default follows ``show``: visible windows start
    work asynchronously; undisplayed windows complete it before returning. Domain validation
    prevents the controller from using invalid model or box configuration. The controller creates
    and closes its figure windows.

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
        Display the figure while initial work runs. Pass false for tests, rendering without a
        display, or embedding in another application.
    block : bool or None, default=None
        Blocking behavior forwarded to :meth:`XRayController.show` when ``show`` is true.
    rng : numpy.random.Generator | int | None, default=None
        Source of the child seeds of projection sampling and optimization. It is a Generator,
        a nonnegative integer seed, or None for a fresh generator. A seed is an integer that
        sets the initial state of a random generator. The controller converts ``rng`` with
        ``numpy.random.default_rng``. Each model computation, synchronous or in the
        background, draws one child seed from it. One seed therefore gives the same samples
        on both paths.
    synchronous_initial : bool or None, default=None
        Complete initial evaluation before returning when true. False submits it in the
        background. None selects false for ``show=True`` and true for ``show=False``. Inspect
        ``ready``, ``active_job`` and ``last_error``; asynchronous callers without a display
        apply queue messages with ``poll_jobs``.
    render_policy : XRayRenderPolicy or None, default=None
        Panel sizes and the window and export resolutions in dots per inch (DPI). ``None``
        uses the default policy. The size and resolution check runs before a canvas is
        created or exported; no panel or raster-memory limit applies.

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
    RuntimeError
        If the worker of an earlier controller of ``gui_runtime_state`` still runs the
        model. Cancel that job and wait until it returns, then create the controller.
    """

    if not isinstance(domain_configuration, XRayDomain):
        raise TypeError("domain_configuration must be XRayDomain")
    runtime = XRaySession(domain_configuration) if gui_runtime_state is None else gui_runtime_state
    if not isinstance(runtime, XRaySession):
        raise TypeError("gui_runtime_state must be XRaySession or None")
    controller = XRayController(
        domain_configuration,
        runtime,
        rng,
        synchronous_initial=not show if synchronous_initial is None else synchronous_initial,
        render_policy=XRayRenderPolicy() if render_policy is None else render_policy,
    )
    if show:
        controller.show(block=block)
    return controller


def main(argv: Sequence[str] | None = None) -> int:
    """Read a workbook, bind an optional evaluator, and open the Box X-Ray window.

    The function configures variables and requirements with
    :func:`~designopt.sso.xray.parse_xray_workbook`. Stored-data workbooks need no evaluator.
    Otherwise it imports the evaluator selected by ``--evaluator`` from the running
    environment. A seed sets the initial random-generator state; reusing it reproduces
    sampling for unchanged inputs. Unless ``--seed`` is supplied, the function creates an
    unseeded projection generator.

    Parameters
    ----------
    argv : Sequence[str], optional
        Ordered command-line argument strings without the program name. ``sys.argv[1:]`` is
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
        help="Path to the Box X-Ray .xlsx workbook and optional stored rows.",
    )
    parser.add_argument(
        "--evaluator",
        metavar="MODULE:ATTRIBUTE",
        help="Evaluator import reference; omit when the workbook contains stored samples.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed for the projection generator; omitted draws a fresh unseeded generator.",
    )
    arguments = parser.parse_args(argv)
    evaluator = None if arguments.evaluator is None else _import_evaluator(arguments.evaluator)
    domain, session = parse_xray_workbook(arguments.workbook, evaluator=evaluator)
    if domain.evaluator is None and domain.sample_data is None:
        parser.error("--evaluator is required when the workbook has no Stored Samples sheet")
    controller = create_xray_gui(
        domain,
        session,
        show=False,
        rng=arguments.seed,
        synchronous_initial=False,
    )
    try:
        controller.show(block=True)
    finally:
        controller.close(wait=False)
    return 0


def _variable_label(name: str | None, unit: str) -> str:
    """Format an axes label with an optional display name and bracketed unit.

    The label is ``"name [unit]"``, or only the name when ``unit`` is empty. A None name
    gives an empty name part.

    Parameters
    ----------
    name : str | None
        Optional display name. None supplies an empty name part.
    unit : str
        Unit text. Empty text omits the unit suffix.

    Returns
    -------
    str
        Display name followed by a bracketed unit when unit is nonempty.
    """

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

    Raises
    ------
    TypeError
        If ``text`` is not a string.
    ValueError
        If ``character_limit`` is Boolean, non-integral, or less than one.

    Notes
    -----
    The function appends each space-delimited word while the proposed line fits. Otherwise it
    starts a new line. The limit is a preference because splitting a long word would change its
    readable form.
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
