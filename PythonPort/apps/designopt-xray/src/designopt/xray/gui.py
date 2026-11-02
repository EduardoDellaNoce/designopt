# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Display solution-box projections and controls in a Qt graphical user interface (GUI).

The module binds an XRayDomain configuration to an XRaySession. The interface evaluates or optimizes
the box, moves bounds, activates requirements, and inspects samples. It exports current projection
and optimization evidence with the figures. The engine retains model configuration and numeric
evidence. The controller retains the window. Matplotlib draws the projections on one canvas inside
that window. A hidden window supports tests, batch rendering, and use inside another application.
Recorded evidence cannot capture hidden state inside custom model functions.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from math import ceil
from pathlib import Path
from threading import get_ident
from typing import Any, cast
from weakref import ReferenceType, WeakKeyDictionary, WeakValueDictionary, ref

import matplotlib as mpl
import matplotlib.image as mpimg
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backend_bases import Event, MouseButton, MouseEvent
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import Rectangle
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtGui import QGuiApplication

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
from ._window import (
    ERROR_COLOR,
    WARNING_COLOR,
    FigureCanvasQTAgg,
    XRayWindow,
    exact_text,
    qt_application,
)

type SelectionCallback = Callable[[np.ndarray], None]

# Space around each square projection, in inches. The space holds the tick labels and axis labels.
_MARGIN_LEFT = 0.68
_MARGIN_RIGHT = 0.22
_MARGIN_BOTTOM = 0.56
_MARGIN_TOP = 0.24
# A bound line accepts a press at least this close, even when its patch is thinner.
_MINIMUM_GRAB_PIXELS = 5.0

_SESSION_CONTROLLERS: WeakValueDictionary[int, XRayController] = WeakValueDictionary()

# A shown window stays open while the user works with it, also when the caller keeps no
# reference to its controller.
_SHOWN_CONTROLLERS: set[XRayController] = set()

# Each session maps to a weak reference to the job service of its newest controller. A weak
# reference does not keep its object alive. A dropped session releases its entry, and a job
# service lives only while its controller or its running worker thread uses it. A worker holds
# its service until its job returns, so the entry still finds a service whose worker runs the
# model after its window closed.
_SESSION_JOB_SERVICES: WeakKeyDictionary[XRaySession, ReferenceType[XRayJobService]] = (
    WeakKeyDictionary()
)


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
    """Coordinate an X-Ray domain, session, and Qt graphical user interface (GUI).

    The window has three regions: configuration tabs on the left,
    a grid of square projections and one legend tile on the right, and a status row below.
    Quantities of interest (QoIs) are model outputs with configured acceptance limits. A handle
    is a Python reference to a window, widget, or plotted object. The controller stores its window
    handle; the engine session stores the numeric evidence. Synchronous work finishes before its
    method returns. Asynchronous work continues after return.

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
    window : XRayWindow
        Main window with the tabs, the buttons, and the status row. Reading it before
        construction finishes or after ``close`` raises ``RuntimeError``.
    figure : matplotlib.figure.Figure
        Figure of the projections, shown on the canvas of the window. Reading it before
        construction finishes or after ``close`` raises ``RuntimeError``.
    axes : dict[tuple[int, int], matplotlib.axes.Axes]
        Projection axes keyed by zero-based design-variable pairs. Empty after ``close``.
    legend_axes : matplotlib.axes.Axes or None
        Tile that holds the one legend of all projections, so the legend covers no sample.
        None without projection pairs and after ``close``.
    last_error : Exception or None
        Most recent recoverable evaluation, rendering, optimization, input, or save failure.
    last_render_plan : XRayRenderPlan or None
        Most recent accepted canvas plan of the main window, or None before the first plan.

    Notes
    -----
    Construction builds the window. ``synchronous_initial=True`` completes the initial
    projection before returning; false starts a background job. The public factory defaults
    to asynchronous initial work when ``show=True`` and synchronous work when ``show=False``.
    Inspect ``ready``, ``active_job`` and ``last_error``; a Qt event loop polls automatically,
    while a caller without an event loop uses ``poll_jobs()``.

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

    Moving a bound redraws only the bound lines, which makes dragging fast. The sample markers
    change only when a redraw draws them, so the canvas keeps one copy of the pixels without
    the bound lines. A bound change restores those pixels, draws the lines on them, and shows
    the result. This method is called blitting.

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
    legend_axes: Axes | None = field(init=False, default=None, repr=False)
    last_error: Exception | None = field(init=False, default=None)
    # Window state that only the controller methods use.
    _window: XRayWindow | None = field(init=False, default=None, repr=False)
    _figure: Figure | None = field(init=False, default=None, repr=False)
    _grid_shape: tuple[int, int] = field(init=False, default=(1, 1), repr=False)
    _boundary_lines: dict[Line2D, _Boundary] = field(init=False, default_factory=dict, repr=False)
    _boundary_patches: dict[Rectangle, _Boundary] = field(
        init=False, default_factory=dict, repr=False
    )
    # Canvas pixels without the bound lines, or None when a redraw must create them.
    _background: Any = field(init=False, default=None, repr=False)
    _active_drag: _Boundary | None = field(init=False, default=None, repr=False)
    _drag_axes: Axes | None = field(init=False, default=None, repr=False)
    _cursor_shape: Qt.CursorShape = field(
        init=False, default=Qt.CursorShape.ArrowCursor, repr=False
    )
    _job_timer: QTimer = field(init=False)
    _active_job: XRayJobHandle | None = field(init=False, default=None)
    _ui_thread_identifier: int = field(init=False)
    _closed: bool = field(init=False, default=False)
    _render_stamp: _RenderStamp | None = field(init=False, default=None)
    # The stamp of a figure whose canvas changed size, until the canvas finished drawing again.
    _resized_stamp: _RenderStamp | None = field(init=False, default=None)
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
            self._build_window()
            self.refresh(evaluate=self.synchronous_initial)
            if not self.synchronous_initial:
                self._start_job(XRayJobKind.PROJECTION_EVALUATION)
        except Exception:
            self.close()
            raise

    @property
    def window(self) -> XRayWindow:
        """Return the main window owned by this controller.

        No explicit inputs.

        Returns
        -------
        XRayWindow
            Main window handle.

        Raises
        ------
        RuntimeError
            If the window does not exist yet (during construction) or no longer exists
            (after ``close``).
        """
        if self._window is None:
            raise RuntimeError("the X-Ray window does not exist before construction or after close")
        return self._window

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
        self._resized_stamp = None
        self.last_error = None
        self._admit_canvas()
        if evaluate:
            try:
                self.runtime.evaluate_projections(rng=self._child_rng())
            except Exception as error:
                # Retain the error so the window remains available for correction; the
                # session keeps its earlier projections.
                self.last_error = error
        self.window.show_domain(self.domain)
        if self.runtime.selected_values is None:
            self.window.clear_selection()
        projections = self.runtime.projections
        self._update_freshness_notice()
        drawn_result = self.runtime.projection_result
        rendered = True
        projection_map = {item.dimensions: item for item in projections}
        self._boundary_lines.clear()
        self._boundary_patches.clear()
        self._background = None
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
        try:
            self._draw_legend()
        except Exception as error:  # Keep the window available for correction.
            self.last_error = error
            rendered = False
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
        try:
            self.runtime.optimize(rng=self._child_rng())
            self.refresh()
            self._show_stored_optimization_outcome()
        except Exception as error:
            # Keep the graphical user interface usable after a model failure.
            self.last_error = error
            self._set_status(str(error), error=True)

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
        raw = quantities["performance_measure"]
        values = cast(np.ndarray, quantities["performance_deficit"] if raw is None else raw)
        prefix = "Deficit (dimensionless): " if raw is None else ""
        self.window.show_selection(
            [
                *(exact_text(value) for value in selected),
                *(prefix + exact_text(value) for value in values),
            ],
            response_status,
            physical_status,
            raw is None,
        )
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
            return
        self.runtime.discard_optimization()
        self.refresh(evaluate=False)
        self._set_status("Optimization result discarded: current box and projections preserved")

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
        if mpl.rcParams["savefig.bbox"] is None:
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
        """Maximize the window on the configured monitor and optionally run the Qt event loop.

        Parameters
        ----------
        block : bool or None, optional
            True runs the event loop until the last window closes. False returns at once. None
            blocks except in an interactive Python session, which keeps the prompt available.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The window uses monitor ``domain.monitor`` (one-based), or the last monitor when fewer
        exist. An event loop that already runs, for example in a host application, already
        serves this window, so the method does not start another. Qt's ``offscreen`` platform
        has no user who could close the window, so the method never blocks there.
        """
        window = self.window
        screens = QGuiApplication.screens()
        if screens:
            target = screens[min(self.domain.monitor - 1, len(screens) - 1)]
            window.setGeometry(target.availableGeometry())
        window.showMaximized()
        window.raise_()
        _SHOWN_CONTROLLERS.add(self)
        if block is None:
            block = not (hasattr(sys, "ps1") or sys.flags.interactive or "IPython" in sys.modules)
        if (
            block
            and QThread.currentThread().loopLevel() == 0
            and QGuiApplication.platformName() != "offscreen"
        ):
            qt_application().exec()

    def close(self, *, wait: bool | None = None) -> None:
        """Request cancellation and close the controller's window.

        By default, the method waits for the worker until it returns or the job deadline passes. A
        model function that runs past the deadline can continue, but its isolated result is
        discarded. The ``wait`` argument overrides the waiting rule.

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
        Clear owned window references and unregister this session owner. Repeated closure returns
        immediately. A worker uses isolated evidence, so a late return cannot commit into the
        closed controller or its replacement.
        """
        if self._closed:
            return
        self._closed = True
        if _SESSION_CONTROLLERS.get(id(self.runtime)) is self:
            del _SESSION_CONTROLLERS[id(self.runtime)]
        _SHOWN_CONTROLLERS.discard(self)
        if hasattr(self, "_job_timer"):
            self._job_timer.stop()
        self.job_service.shutdown(wait=wait)
        self._active_job = None
        window, self._window = self._window, None
        self._figure = None
        self.axes.clear()
        self.legend_axes = None
        self._boundary_lines.clear()
        self._boundary_patches.clear()
        self._background = None
        self._active_drag = None
        self._drag_axes = None
        if window is not None:
            window.retire()

    def _on_window_closing(self) -> None:
        """Release an already-closing window without waiting on user functions.

        No explicit inputs.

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

    def _set_background_controls(self, active: bool) -> None:
        """Enable or disable model-affecting widgets during isolated work.

        Parameters
        ----------
        active : bool
            True enables model-edit controls and disables Cancel. False applies the opposite
            state, so Cancel works only while a job runs.

        Returns
        -------
        None
            No return value.
        """
        self.window.set_controls_enabled(active)

    def _build_window(self) -> None:
        """Create the projection figure, its canvas, the window, and the event connections.

        No explicit inputs.

        The method sizes the grid from ``domain.desired_pairs`` and the maximum plots per row, plus
        one tile for the legend. It validates the render plan before it creates the figure. The
        figure is not registered with ``matplotlib.pyplot``, so no global plotting state changes. A
        callback is a function that Matplotlib or Qt calls when an input event occurs.

        Returns
        -------
        None
            No return value.

        Raises
        ------
        ValueError
            If the planned canvas size or resolution is not a positive finite number.
        """
        pairs = self.domain.desired_pairs
        tiles = len(pairs) + 1 if pairs else 1
        columns = min(self.domain.maximum_number_of_plots_per_row, tiles)
        rows = ceil(tiles / columns)
        self._grid_shape = (rows, columns)
        size = self.render_policy.panel_inches
        self.last_render_plan = self.render_policy.plan(
            len(pairs), size * columns, size * rows, dpi=self.render_policy.render_dpi
        )
        qt_application()
        figure = Figure(figsize=(size * columns, size * rows), dpi=self.render_policy.render_dpi)
        canvas: Any = cast(Any, FigureCanvasQTAgg)(figure)
        self._figure = figure
        self.axes = {pair: figure.add_axes((0.1, 0.1, 0.8, 0.8)) for pair in pairs}
        if pairs:
            self.legend_axes = figure.add_axes((0.1, 0.1, 0.8, 0.8))
        else:
            figure.text(0.5, 0.5, "At least two variables are needed for projections", ha="center")
        self._place_axes()
        save_root = self.runtime.save_directory or Path.cwd() / "RESULTS" / "XRay"
        window = XRayWindow(self.domain, canvas, rows, columns, str(save_root))
        self._window = window
        self._job_timer = QTimer(window)
        self._job_timer.setInterval(50)
        self._job_timer.timeout.connect(self.poll_jobs)
        self._job_timer.start()
        window.box_bound_edited.connect(self._on_box_bound_edited)
        window.space_bound_edited.connect(self._on_space_bound_edited)
        window.box_interval_edited.connect(self._on_box_interval_edited)
        window.parameter_edited.connect(self._on_parameter_edited)
        window.limit_edited.connect(self._on_limit_edited)
        window.active_toggled.connect(self._on_active_toggled)
        window.color_edited.connect(self._on_color_edited)
        window.samples_edited.connect(self._on_samples_edited)
        window.save_path_edited.connect(self._on_save_path_edited)
        window.closing.connect(self._on_window_closing)
        window.buttons["update"].clicked.connect(self._on_update)
        window.buttons["optimize"].clicked.connect(self._on_optimize)
        window.buttons["cancel"].clicked.connect(self._on_cancel)
        window.buttons["save"].clicked.connect(self._on_save)
        window.buttons["discard_optimization"].clicked.connect(self._on_discard)
        window.connect_shortcuts(
            {
                "U": self._on_update,
                "O": self._on_optimize,
                "S": self._on_save,
                "Esc": self._on_cancel,
            }
        )
        canvas.mpl_connect("draw_event", self._on_draw)
        canvas.mpl_connect("resize_event", self._on_canvas_resized)
        canvas.mpl_connect("button_press_event", self._on_mouse_press)
        canvas.mpl_connect("motion_notify_event", self._on_mouse_motion)
        canvas.mpl_connect("button_release_event", self._on_mouse_release)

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

    def _place_axes(self) -> None:
        """Place each projection and the legend tile on the grid as squares with fixed margins.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The margins have fixed physical sizes, because tick labels and axis labels keep their font
        size when the canvas changes. A proportional margin would crop the labels on a small
        canvas. An automatic layout would measure every text at each resize, which costs time.
        """
        rows, columns = self._grid_shape
        width, height = self.figure.get_size_inches()
        tile_width, tile_height = width / columns, height / rows
        horizontal = tile_width - _MARGIN_LEFT - _MARGIN_RIGHT
        vertical = tile_height - _MARGIN_BOTTOM - _MARGIN_TOP
        side = max(min(horizontal, vertical), 0.1)
        tiles = list(self.axes.values())
        if self.legend_axes is not None:
            tiles.append(self.legend_axes)
        for index, axes in enumerate(tiles):
            row, column = divmod(index, columns)
            left = column * tile_width + _MARGIN_LEFT + (horizontal - side) / 2.0
            bottom = height - (row + 1) * tile_height + _MARGIN_BOTTOM + (vertical - side) / 2.0
            axes.set_position((left / width, bottom / height, side / width, side / height))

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

        The black dashed guides and the solid black box show the box of these samples. They stay
        when the user moves a draggable line. A difference between the two shows that the samples
        do not describe the current box.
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
            plot_intervals=True,
            plot_solution_box=False,
            valid_options=self.domain.plot_options_valid,
            bad_options=self.domain.plot_options_bad,
            infeasible_options=self.domain.plot_options_physically_infeasible,
            interval_options=self.domain.plot_options_intervals,
            fix_navigation=False,
        )
        x, y = projection.dimensions
        box = projection.solution_box
        cast(Any, axes).plot(
            [box.lower[x], box.upper[x], box.upper[x], box.lower[x], box.lower[x]],
            [box.lower[y], box.lower[y], box.upper[y], box.upper[y], box.lower[y]],
            **{"color": "black", "linewidth": 2.0, **dict(self.domain.plot_options_box)},
        )
        if self.domain.sample_data is not None:
            count = projection.samples.shape[0]
            axes.set_title(f"{count} {'point' if count == 1 else 'points'}", fontsize=10)
            for artist in axes.collections:
                if artist.get_label() == "model rejected":
                    artist.set_label("rejected row")

    def _draw_legend(self) -> None:
        """Draw one legend in its own tile with the first drawn entry of each sample class.

        No explicit inputs.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A projection can lack a class that another projection shows, so the legend collects the
        classes over all projections. A class without any sample has no legend entry. The order is
        the valid class, then the other classes in drawing order, then the draggable lines. One
        line represents all draggable lines.
        """
        legend_axes = self.legend_axes
        if legend_axes is None:
            return
        legend_axes.clear()
        legend_axes.set_axis_off()
        entries: dict[str, Any] = {}
        for axes in self.axes.values():
            for artist in axes.collections:
                label = str(artist.get_label())
                if np.shape(artist.get_offsets())[0] and not label.startswith("_"):
                    entries.setdefault(label, artist)
        if not entries:
            return
        valid_labels = ("Valid design", "Good design")
        labels = sorted(entries, key=lambda label: label not in valid_labels)
        handles = [entries[label] for label in labels]
        handles.append(
            Line2D(
                [],
                [],
                **cast(
                    dict[str, Any],
                    {
                        "color": self.domain.draggable_lines_color,
                        "linestyle": "--",
                        **dict(self.domain.draggable_line_options),
                    },
                ),
            )
        )
        labels.append("Draggable box lines")
        options = {
            "loc": "upper left",
            "borderaxespad": 0.0,
            "fontsize": 9,
            **dict(self.domain.legend_options),
        }
        cast(Any, legend_axes).legend(handles, labels, **options)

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
            _axis_label(variables[x].display_name, variables[x].unit),
            **cast(dict[str, Any], label_options),
        )
        axes.set_ylabel(
            _axis_label(variables[y].display_name, variables[y].unit),
            **cast(dict[str, Any], label_options),
        )
        axes.set_box_aspect(1)
        axes.spines["top"].set_visible(False)
        axes.spines["right"].set_visible(False)
        axes.tick_params(direction="in", labelsize=9, pad=6)
        axes.ticklabel_format(useMathText=True)

    def _plot_boundaries(self, axes: Axes, pair: tuple[int, int]) -> None:
        """Draw four draggable solution-box lines and register their bound identities.

        Each line is registered with its variable, its lower or upper end, and its
        orientation, so a bound edit moves the same bound in every projection that shows the
        variable. The method draws a translucent selection rectangle behind each line. The
        rectangle spans the full opposite-axis range. Its half-width is
        ``patch_relative_width`` times the line's own axis range.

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

        Notes
        -----
        The lines and rectangles are marked as animated. A normal draw then skips them, so the
        pixels that the canvas keeps do not contain them; see :meth:`_on_draw`. An export draws
        them, because Matplotlib draws animated artists into saved files.
        """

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
            line.set_animated(True)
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
        rectangle.set_animated(True)
        axes.add_patch(rectangle)
        self._boundary_patches[rectangle] = boundary

    def _on_draw(self, _event: Event) -> None:
        """Keep the canvas pixels of a finished draw, then draw the bound lines on them.

        Parameters
        ----------
        _event : Event
            Unused Matplotlib draw event.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A save draws at the export resolution. Its pixels do not fit the window, so the method
        keeps nothing during a save. A finished draw also restores the render stamp that a canvas
        resize suspended, because the canvas then shows the stamped result again.
        """
        canvas = self.figure.canvas
        if canvas.is_saving():
            return
        self._background = cast(Any, canvas).copy_from_bbox(self.figure.bbox)
        self._draw_boundaries()
        if self._resized_stamp is not None:
            self._render_stamp, self._resized_stamp = self._resized_stamp, None

    def _draw_boundaries(self) -> None:
        """Draw the bound rectangles and lines into the canvas pixels.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        for artist in (*self._boundary_patches, *self._boundary_lines):
            cast(Axes, artist.axes).draw_artist(artist)

    def _on_canvas_resized(self, _event: Event) -> None:
        """Place the axes for the new canvas size, drop the kept pixels, and suspend the stamp.

        Parameters
        ----------
        _event : Event
            Unused Matplotlib resize event. The figure already holds the new size.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Qt redraws after a resize at the next idle event, and Matplotlib only prints an error of
        that draw. ``ready`` therefore stays False until a draw finishes. After a failed draw, it
        stays False, and ``save`` refuses, until a later redraw succeeds.
        """
        if self._render_stamp is not None:
            self._resized_stamp, self._render_stamp = self._render_stamp, None
        self._background = None
        self._place_axes()

    def _move_boundaries(self) -> None:
        """Move registered lines and patches to the current domain bounds without sampling.

        No explicit inputs.

        Each boundary record identifies its variable, endpoint, and orientation. Shared-variable
        projections therefore move together. Patches keep their width or height so the visible
        selection area follows its line. The notice about input changes is also updated.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        With kept pixels, the method restores them and draws only the bound artists, which takes
        a small fraction of the time of a full draw. Without kept pixels, it requests a full draw.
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
        canvas = cast(Any, self.figure.canvas)
        if self._background is None:
            canvas.draw_idle()
            return
        canvas.restore_region(self._background)
        self._draw_boundaries()
        canvas.blit(self.figure.bbox)

    def _apply_user_edit(self, edit: Callable[[], None]) -> None:
        """Run one edit from a control, report a rejection, and show the accepted values.

        Parameters
        ----------
        edit : callable
            Function that validates the proposed value and installs it in the domain. It raises an
            exception to reject the value. It changes nothing for a value equal to the current
            one, because the changed domain revision would mark current samples as historical.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A closed controller ignores the edit. An edit during a job restores the accepted value,
        because a job evaluates a copy of the earlier inputs. Input edits do not evaluate the
        model. The samples stay historical until Update Plot, and the notice states this.
        """
        if self._closed:
            return
        if self._active_job is None:
            try:
                self._require_source_mode()
                edit()
            except Exception as error:
                self.last_error = error
                self._set_status(f"Invalid Input: {error}", error=True)
        self.window.show_domain(self.domain)
        self._move_boundaries()

    def _on_box_bound_edited(self, variable: int, bound: int, text: str) -> None:
        """Apply a solution-box bound typed into a field.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        bound : int
            0 for the lower bound, 1 for the upper bound.
        text : str
            Proposed numeric text.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A value outside the allowed interval moves to its nearest end: a lower bound lies in
        [space lower, box upper], and an upper bound lies in [box lower, space upper]. The status
        reports this as a warning, so the user sees that the box differs from the typed value.
        """

        def edit() -> None:
            """Clip the proposed bound and install it. The function has no inputs and no output."""
            value = float(text)
            if not np.isfinite(value):
                raise ValueError("a solution-box bound must be a finite number")
            record = self.domain.variables[variable]
            allowed = (
                (record.lower, record.box_upper) if bound == 0 else (record.box_lower, record.upper)
            )
            clipped = min(max(value, allowed[0]), allowed[1])
            if clipped != value:
                self._set_status(
                    f"Input adjusted: box bound {value:.17g} lies outside "
                    f"[{allowed[0]:.17g}, {allowed[1]:.17g}]. Using {clipped:.17g}.",
                    warning=True,
                )
            bounds = self.domain.solution_box.as_array()
            if clipped != bounds[bound, variable]:
                bounds[bound, variable] = clipped
                self.domain.set_solution_box(bounds)

        self._apply_user_edit(edit)

    def _on_space_bound_edited(self, variable: int, bound: int, text: str) -> None:
        """Apply a design-space bound typed into a field, and keep the box inside the new space.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        bound : int
            0 for the lower bound, 1 for the upper bound.
        text : str
            Proposed numeric text.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        The record holds the space and the box together, so one validated record replaces both.
        This avoids an intermediate state with a box outside its space.
        """

        def edit() -> None:
            """Validate the proposed bound and install it. The function has no inputs or output."""
            value = float(text)
            record = self.domain.variables[variable]
            lower = value if bound == 0 else record.lower
            upper = value if bound == 1 else record.upper
            if not np.isfinite(value) or lower >= upper:
                raise ValueError(f"design-space bound {text} would leave no finite interval")
            if (lower, upper) != (record.lower, record.upper):
                records = list(self.domain.variables)
                records[variable] = replace(
                    record,
                    lower=lower,
                    upper=upper,
                    box_lower=min(max(record.box_lower, lower), upper),
                    box_upper=min(max(record.box_upper, lower), upper),
                )
                self.domain.set_design_variables(records)

        self._apply_user_edit(edit)

    def _on_box_interval_edited(self, variable: int, lower: float, upper: float) -> None:
        """Apply both solution-box bounds of one variable from its range slider.

        Parameters
        ----------
        variable : int
            Zero-based design-variable index.
        lower, upper : float
            Proposed ordered bounds inside the design space.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install the proposed interval. The function has no inputs and no output."""
            bounds = self.domain.solution_box.as_array()
            if (bounds[0, variable], bounds[1, variable]) != (lower, upper):
                bounds[:, variable] = (lower, upper)
                self.domain.set_solution_box(bounds)

        self._apply_user_edit(edit)

    def _on_parameter_edited(self, parameter: int, text: str) -> None:
        """Apply a constant-parameter value typed into a field.

        Parameters
        ----------
        parameter : int
            Zero-based design-parameter index.
        text : str
            Proposed numeric text.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install a changed value. The function has no inputs and no output."""
            value = float(text)
            if value != self.domain.parameters[parameter].value:
                records = list(self.domain.parameters)
                records[parameter] = replace(records[parameter], value=value)
                self.domain.set_system_parameters(records)

        self._apply_user_edit(edit)

    def _on_limit_edited(self, quantity: int, bound: int, text: str) -> None:
        """Apply a quantity-of-interest (QoI) limit typed into a field.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index.
        bound : int
            0 for the lower limit, 1 for the upper limit.
        text : str
            Proposed numeric text. ``Inf`` and ``-Inf`` are valid unbounded limits.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install a changed limit. The function has no inputs and no output."""
            if hasattr(self.domain.evaluator, "evaluate"):
                raise ValueError("measure limits are unavailable for normalized-deficit evaluators")
            value = float(text)
            records = list(self.domain.quantities_of_interest)
            current = records[quantity]
            if value != (current.lower if bound == 0 else current.upper):
                records[quantity] = (
                    replace(current, lower=value) if bound == 0 else replace(current, upper=value)
                )
                self.domain.set_quantities_of_interest(records)

        self._apply_user_edit(edit)

    def _on_active_toggled(self, quantity: int, active: bool) -> None:
        """Apply the activation checkbox of one quantity of interest (QoI).

        Parameters
        ----------
        quantity : int
            Zero-based QoI index. The checkbox position identifies the record, so equal display
            names stay unambiguous.
        active : bool
            Requested activation.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install the changed flag. The function has no inputs and no output."""
            records = list(self.domain.quantities_of_interest)
            if records[quantity].active != active:
                records[quantity] = replace(records[quantity], active=active)
                self.domain.set_quantities_of_interest(records)

        self._apply_user_edit(edit)

    def _on_color_edited(self, quantity: int, color: tuple[float, float, float]) -> None:
        """Apply a violation color, and redraw the retained samples without model evaluation.

        Parameters
        ----------
        quantity : int
            Zero-based QoI index.
        color : tuple[float, float, float]
            Red, green, and blue components in the range 0 to 1.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A color changes the display only, so current samples stay current.
        """
        if self._closed:
            return
        if self._active_job is not None:
            self.window.show_domain(self.domain)
            return
        records = list(self.domain.quantities_of_interest)
        records[quantity] = replace(records[quantity], violation_color=color)
        try:
            self._require_source_mode()
            self.domain.set_quantities_of_interest(records)
            self.refresh(evaluate=False)
        except Exception as error:
            self.last_error = error
            self._set_status(f"Invalid Input: {error}", error=True)

    def _on_samples_edited(self, text: str) -> None:
        """Apply the Points per Figure field.

        Parameters
        ----------
        text : str
            Proposed positive integer text. Empty text selects the automatic count.

        Returns
        -------
        None
            No return value.
        """

        def edit() -> None:
            """Install a changed count. The function has no inputs and no output."""
            count = int(text) if text.strip() else None
            if count != self.domain.number_samples_per_plot:
                self.domain.configure(number_samples_per_plot=count)

        self._apply_user_edit(edit)

    def _on_save_path_edited(self, text: str) -> None:
        """Store the parent folder of exports. This edit does not change any model input.

        Parameters
        ----------
        text : str
            Folder path. Empty text selects the default folder.

        Returns
        -------
        None
            No return value.
        """
        if not self._closed:
            self.runtime.save_directory = Path(text).expanduser() if text.strip() else None

    def _on_update(self) -> None:
        """Handle Update Plot by starting a projection job.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self._start_job(XRayJobKind.PROJECTION_EVALUATION)

    def _on_optimize(self) -> None:
        """Handle Optimize by starting an optimization job.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        self._start_job(XRayJobKind.OPTIMIZATION)

    def _on_cancel(self) -> None:
        """Handle Cancel by requesting that the active job stops.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        if not self._closed:
            self.cancel_background_job()

    def _on_save(self) -> None:
        """Handle Save and retain write errors in the graphical user interface (GUI).

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        if self._closed or self._active_job is not None:
            return
        self.save_safely(self.runtime.save_directory)

    def _on_discard(self) -> None:
        """Handle Discard Optimization Result.

        No explicit inputs.

        Returns
        -------
        None
            No return value.
        """
        if not self._closed:
            self.discard_optimization()

    def _pair_at(self, axes: Axes | None) -> tuple[int, int] | None:
        """Return the design-variable pair of projection axes.

        Parameters
        ----------
        axes : Axes or None
            Axes under the pointer.

        Returns
        -------
        tuple[int, int] or None
            Zero-based pair, or None for the legend tile and outside every axes.
        """
        return next((pair for pair, item in self.axes.items() if item is axes), None)

    def _boundary_at(self, pair: tuple[int, int], x: float, y: float) -> _Boundary | None:
        """Return the solution bound nearest to the pointer when the pointer can grab it.

        Parameters
        ----------
        pair : tuple[int, int]
            Zero-based design-variable pair of the projection under the pointer.
        x, y : float
            Pointer position in the data coordinates of the projection.

        Returns
        -------
        _Boundary or None
            Nearest bound, or None when no bound lies within its grab distance.

        Notes
        -----
        The grab distance of a coordinate is ``patch_relative_width`` times its design-space range,
        and at least ``_MINIMUM_GRAB_PIXELS``. The minimum keeps a thin line usable on small axes.
        Distances are divided by the grab distance, so the two axes compare in one measure.
        """
        axes = self.axes[pair]
        x_record, y_record = (self.domain.variables[index] for index in pair)
        x_span, y_span = x_record.upper - x_record.lower, y_record.upper - y_record.lower
        relative = self.domain.patch_relative_width
        grab_x = max(relative * x_span, _MINIMUM_GRAB_PIXELS * x_span / axes.bbox.width)
        grab_y = max(relative * y_span, _MINIMUM_GRAB_PIXELS * y_span / axes.bbox.height)
        candidates = (
            (abs(x - x_record.box_lower) / grab_x, _Boundary(pair[0], True, True)),
            (abs(x - x_record.box_upper) / grab_x, _Boundary(pair[0], False, True)),
            (abs(y - y_record.box_lower) / grab_y, _Boundary(pair[1], True, False)),
            (abs(y - y_record.box_upper) / grab_y, _Boundary(pair[1], False, False)),
        )
        distance, boundary = min(candidates, key=lambda item: item[0])
        return boundary if distance <= 1.0 else None

    def _on_mouse_press(self, event: MouseEvent) -> None:
        """Select a sample on the Values from Plot tab, and otherwise start dragging a bound.

        A separate tab for selection means that a press near a bound always has one meaning. An
        active job, another mouse button, or a press outside the projection axes is ignored.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            Mouse press with the pressed axes and data coordinates.

        Returns
        -------
        None
            No return value.
        """
        pair = self._pair_at(event.inaxes)
        if (
            self._closed
            or self._active_job is not None
            or pair is None
            or event.button != MouseButton.LEFT
            or event.xdata is None
            or event.ydata is None
        ):
            return
        if self.window.values_tab_active():
            if self.select_nearest(pair, event.xdata, event.ydata) is None and not self.ready:
                self._set_status(
                    "Selection unavailable: the shown samples do not describe the current "
                    "inputs. Press Update Plot first.",
                    warning=True,
                )
            return
        boundary = self._boundary_at(pair, event.xdata, event.ydata)
        if boundary is not None:
            self._active_drag = boundary
            self._drag_axes = event.inaxes

    def _on_mouse_motion(self, event: MouseEvent) -> None:
        """Move the dragged bound, or show which action a press would start.

        The drag converts the pointer position with the axes where the drag started, so a position
        over another projection cannot supply a coordinate of another variable. A lower bound stays
        between the design-space lower bound and the current upper bound. The symmetric rule applies
        to an upper bound. A pointer that leaves the axes therefore moves the bound to its limit.
        Motion does not evaluate the model.

        Parameters
        ----------
        event : MouseEvent
            Mouse-motion event.

        Returns
        -------
        None
            No return value.
        """
        if self._closed:
            return
        boundary, axes = self._active_drag, self._drag_axes
        if boundary is None or axes is None or self._active_job is not None:
            self._active_drag = self._drag_axes = None
            self._update_cursor(event)
            return

        def edit() -> None:
            """Install the clamped pointer coordinate. The function has no inputs and no output."""
            x, y = axes.transData.inverted().transform((event.x, event.y))
            coordinate = x if boundary.vertical else y
            variable = self.domain.variables[boundary.variable]
            bounds = self.domain.solution_box.as_array()
            row = 0 if boundary.is_lower else 1
            allowed = (
                (variable.lower, variable.box_upper)
                if boundary.is_lower
                else (variable.box_lower, variable.upper)
            )
            value = float(np.clip(coordinate, *allowed))
            if value != bounds[row, boundary.variable]:
                bounds[row, boundary.variable] = value
                self.domain.set_solution_box(bounds)

        self._apply_user_edit(edit)

    def _update_cursor(self, event: MouseEvent) -> None:
        """Set the pointer shape from the action that a press at the pointer would start.

        Parameters
        ----------
        event : MouseEvent
            Mouse-motion event.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        A cross marks sample selection, and a resize arrow marks a bound that can move. This shape
        shows the action before the press, because a bound line is thin.
        """
        pair = self._pair_at(event.inaxes)
        shape = Qt.CursorShape.ArrowCursor
        if (
            pair is not None
            and self._active_job is None
            and event.xdata is not None
            and event.ydata is not None
        ):
            if self.window.values_tab_active():
                shape = Qt.CursorShape.CrossCursor
            else:
                boundary = self._boundary_at(pair, event.xdata, event.ydata)
                if boundary is not None:
                    shape = (
                        Qt.CursorShape.SizeHorCursor
                        if boundary.vertical
                        else Qt.CursorShape.SizeVerCursor
                    )
        if shape != self._cursor_shape:
            self._cursor_shape = shape
            cast(Any, self.figure.canvas).setCursor(shape)

    def _on_mouse_release(self, _event: MouseEvent) -> None:
        """Finish an active drag and leave classifications historical until Update Plot.

        Parameters
        ----------
        _event : MouseEvent
            Unused mouse-release event. The retained projection rows stay unchanged.

        Returns
        -------
        None
            No return value.
        """
        self._active_drag = None
        self._drag_axes = None

    def _update_freshness_notice(self) -> None:
        """Show whether current inputs changed since the last retained plot update.

        The method has no explicit inputs and returns None. It reads the session's projection
        configuration evidence and updates the persistent text. An unchanged opaque model
        remains unverifiable because its hidden inputs cannot be inspected.
        """
        status = self.runtime.result_configuration_status("projection")
        if not status["producing_inputs_available"]:
            message = "No samples are shown. Press Update Plot to evaluate the inputs."
        elif status["inputs_changed"]:
            message = (
                "Inputs changed since the last plot update. Press Update Plot to evaluate them."
            )
        elif not status["inputs_match"]:
            message = "Inputs of the last plot update cannot be checked. Press Update Plot."
        else:
            message = "Inputs unchanged since the last plot update."
            if not status["provenance_verifiable"]:
                message += " Changes inside the model cannot be checked."
        if self.domain.sample_data is not None:
            message = message.replace("evaluate the inputs", "select and label the stored rows")
            message = message.replace("evaluate them", "select and label the stored rows")
        self.window.show_freshness(message, changed=bool(status["inputs_changed"]))

    def _set_status(self, message: str, *, error: bool = False, warning: bool = False) -> None:
        """Show the last outcome, using red for errors and dark orange for warnings.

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

        prefix = "Error: " if error else "Warning: " if warning else ""
        color = ERROR_COLOR if error else WARNING_COLOR if warning else None
        self.window.show_status(prefix + message, color)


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

    The function builds the window and its figure. It then computes initial projections
    synchronously or submits a background job. Synchronous work completes before return;
    asynchronous work completes later through worker messages. The default follows ``show``: visible
    windows start work asynchronously; undisplayed windows complete it before returning. Domain
    validation prevents the controller from using invalid model or box configuration. The controller
    creates and closes its window.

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
        Controller with its window initialized; initial evidence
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


_MATH_TEXT_PARSER = MathTextParser("path")
# A mark applies to a braced group or to one letter or digit that ends its word.
_SCRIPT_MARK = re.compile(r"[_^](\{[^{}]*\}|[^\W_](?![^\W_]))")


def _math_text(text: str) -> str:
    """Return text with TeX-style subscripts and superscripts rendered, when it parses.

    Parameters
    ----------
    text : str
        Name or unit, such as ``d_{1c}`` or ``m/s^2``.

    Returns
    -------
    str
        Matplotlib math text in upright letters, such as ``$\\mathrm{d_{1c}}$``. Text without ``_``
        or ``^``, text that already holds ``$``, and text that does not parse stay unchanged.

    Notes
    -----
    The marks follow the TeX convention: ``_`` starts a subscript and ``^`` a superscript. An
    underscore inside a word, as in ``energy_balance``, is a separator and not a subscript, so such
    a name stays literal. Parsing first keeps a name such as ``a_b_c``, which has no single
    subscript meaning, as a readable literal label. A parse failure in the draw would otherwise stop
    the whole figure.
    """
    if ("_" not in text and "^" not in text) or "$" in text:
        return text
    remainder = _SCRIPT_MARK.sub("", text)
    if "_" in remainder or "^" in remainder or text.startswith(("_", "^")):
        return text
    escaped = text.replace(" ", r"\ ")
    candidate = rf"$\mathrm{{{escaped}}}$"
    try:
        _MATH_TEXT_PARSER.parse(candidate)
    except ValueError:
        return text
    return candidate


def _axis_label(name: str | None, unit: str) -> str:
    """Format an axes label with an optional display name and bracketed unit.

    The label is ``"name [unit]"``, or only the name when ``unit`` is empty. A None name
    gives an empty name part. Subscripts and superscripts render as Matplotlib math text.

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

    label = _math_text("" if name is None else name)
    return f"{label} [{_math_text(unit)}]" if unit else label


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
