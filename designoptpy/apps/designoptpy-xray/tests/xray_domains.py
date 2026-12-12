# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Build the small controlled X-Ray domains that several application test files share.

Each domain has literal bounds, two or three variables, and a few samples per projection, so a
controller starts quickly without a display. Raw-measure domains return physical quantities
that the domain converts with its requirement limits. RadialDeficits returns already-normalized
deficits instead. ``wait_for_entry`` waits for a blocking fixture model of a background job.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtGui import QTextDocumentFragment
from PySide6.QtWidgets import QLineEdit

from designoptpy.core import DesignEvaluation
from designoptpy.core.geometry import Box
from designoptpy.sso.xray import (
    DesignParameter,
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRaySession,
)
from designoptpy.xray import XRayController, create_xray_gui
from designoptpy.xray._jobs import XRayJobHandle, XRayJobService


class RadialDeficits:
    """Supply a controlled normalized radial deficit without physical constraints.

    The squared radius minus 0.5 is accepted at or below zero. Its boundary is radius sqrt(0.5).
    These are already-normalized deficits. The domain therefore omits raw-measure limit conversion.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return one radial deficit per design and zero physical feasibility deficit columns.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        DesignEvaluation
            A DesignEvaluation with sum(x**2)-0.5 as one performance column and zero
            physical columns.

        Notes
        -----
        Each sample row contributes the sum of its squared coordinates minus 0.5. The
        zero-column physical array declares no separate physical requirements.

        Finite real design rows are accepted at squared radius at most 0.5; no raw-measure
        conversion is required.
        """
        performance = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(performance, np.empty((samples.shape[0], 0)))


def metadata_variables() -> tuple[DesignVariable, ...]:
    """Return two nested intervals with different units and display metadata.

    No inputs.

    Returns
    -------
    tuple[DesignVariable, ...]
        The x variable on [0,10] with solution [2,8] and the y variable on [-1,1] with
        solution [-0.5,0.5].

    Notes
    -----
    The outer intervals define projection distance scaling. Inner intervals provide editable
    solution bounds. The first unit and second display-name override exercise record
    metadata.

    Different coordinate spans expose accidental mixing of raw coordinates and normalized
    distances.
    """
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def editing_controller(tmp_path: Path) -> XRayController:
    """Create a controller with editable bounds, requirements, and parameters.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.

    Returns
    -------
    XRayController
        A live XRayController owned by the caller, which must close it after use.

    Notes
    -----
    The domain uses RadialDeficits, twelve seeded samples per projection, and tmp_path as
    the save directory.

    Twelve seeded projection samples use normalized radial deficits; tmp_path is the
    configured save destination.
    """
    domain = XRayDomain(
        RadialDeficits(),
        metadata_variables(),
        (QuantityOfInterest("q", lower=-1.0, upper=0.5),),
        (DesignParameter("p", 1.0),),
        number_samples_per_plot=12,
    )
    runtime = XRaySession(domain, save_directory=tmp_path)
    return create_xray_gui(domain, runtime, show=False, rng=np.random.default_rng(4))


def zero_measure_domain() -> XRayDomain:
    """Create a unit-box domain whose raw measure 0 satisfies the upper limit 1 everywhere.

    No inputs.

    Returns
    -------
    XRayDomain
        A two-variable XRayDomain with solution intervals [0.25,0.75], upper limit one, and
        two samples.

    Notes
    -----
    The raw zero measure always satisfies its upper limit and normalizes to deficit -1.
    """

    def zero_measure(samples: np.ndarray) -> np.ndarray:
        """Return one raw zero measure for each design row.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            A floating response matrix with shape (len(samples),1), filled with zero.

        Notes
        -----
        All rows satisfy the enclosing domain's upper limit one; coordinate values are
        intentionally unused.
        """
        return np.zeros((len(samples), 1))

    return XRayDomain(
        zero_measure,
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=1.0),),
        number_samples_per_plot=2,
    )


def constant_measure_domain() -> XRayDomain:
    """Create a unit-box domain whose raw measure 0.25 satisfies the upper limit 0.5
    everywhere.

    No inputs.

    Returns
    -------
    XRayDomain
        A two-variable XRayDomain with solution intervals [0.2,0.8], upper limit 0.5, and
        two samples.

    Notes
    -----
    Constant measures isolate control and lifecycle behavior from physical-model variation.
    """

    def quarter_measure(samples: np.ndarray) -> np.ndarray:
        """Return one raw measure of 0.25 for each design row.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            A floating response matrix with shape (len(samples),1), filled with 0.25.

        Notes
        -----
        All rows satisfy the enclosing domain's upper limit 0.5 independently of sampled
        coordinates.
        """
        return np.full((len(samples), 1), 0.25)

    return XRayDomain(
        quarter_measure,
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )


def corner_samples(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return two literal unit-box rows for selection, independent of random draws.

    Parameters
    ----------
    box : Box
        Supplied sampling box, intentionally ignored because this callback returns fixed
        controlled rows.
    count : int
        Requested sample count, ignored because the controlled sampler always returns its
        two literal rows.
    rng : np.random.Generator
        Supplied random generator, intentionally unused by this fixed-row sampler.

    Returns
    -------
    np.ndarray
        The two-by-two matrix [[0.25,0.25],[0.75,0.75]].

    Notes
    -----
    The sampler intentionally ignores box, count, and rng; callers use these exact
    controlled two-row domains.
    """
    return np.array([[0.25, 0.25], [0.75, 0.75]])


def parameter_measure(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Return the shared parameter as one raw quantity per sample.

    Parameters
    ----------
    samples : np.ndarray
        Finite real design matrix with one sample per row and the enclosing controlled
        domain's coordinate width.
    parameters : np.ndarray
        Shared nonempty real parameter vector; the first entry supplies the controlled raw
        response.

    Returns
    -------
    np.ndarray
        One response column with len(samples) rows, each equal to parameters[0].

    Notes
    -----
    The parameter vector must be nonempty; coordinate values do not affect this controlled
    response.
    """
    return np.full((len(samples), 1), parameters[0])


def parameter_domain() -> XRayDomain:
    """Build a two-row projection whose raw quantity changes after a parameter edit.

    No inputs.

    Returns
    -------
    XRayDomain
        A unit-box domain with parameter p=0.25, raw measure p, and upper requirement 0.5.

    Notes
    -----
    The rows are corner_samples, and the raw quantity equals the parameter p = 0.25.

    Changing p changes cached quantities, so selection tests can distinguish current and
    historical evidence.
    """
    return XRayDomain(
        parameter_measure,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=0.5),),
        (DesignParameter("p", 0.25),),
        number_samples_per_plot=2,
        sampling_method=corner_samples,
    )


def mixed_unit_domain() -> XRayDomain:
    """Use different variable units and two independently controllable requirements.

    No inputs.

    Returns
    -------
    XRayDomain
        A three-variable domain with pairs (0,1) and (1,2), two zero measures, and two rows
        per projection.

    Notes
    -----
    The projections (0, 1) and (1, 2) share the variable y, whose range 100 to 200 differs
    from the unit-scale ranges of x and z.

    The shared y variable spans [100,200], while x and z have unit-scale spans.
    """

    def zero_measures(samples: np.ndarray) -> np.ndarray:
        """Return two raw zero measures for each design row.

        Parameters
        ----------
        samples : np.ndarray
            Finite real design matrix with one sample per row and the enclosing controlled
            domain's coordinate width.

        Returns
        -------
        np.ndarray
            A floating response matrix with shape (len(samples),2), filled with zero.

        Notes
        -----
        Two response columns keep requirement controls independent while coordinate values
        do not affect acceptance.
        """
        return np.zeros((len(samples), 2))

    return XRayDomain(
        zero_measures,
        (
            DesignVariable("x", -1, 1, -0.5, 0.5),
            DesignVariable("y", 100, 200, 120, 180),
            DesignVariable("z", 0, 1, 0.2, 0.8),
        ),
        (QuantityOfInterest("q0", upper=1), QuantityOfInterest("q1", upper=1)),
        desired_pairs=((0, 1), (1, 2)),
        number_samples_per_plot=2,
    )


def displayed_text(controller: XRayController) -> str:
    """Return the text of the status field, the input-change notice, and the data-points label.

    Parameters
    ----------
    controller : XRayController
        Open controller whose window shows the text.

    Returns
    -------
    str
        The shown texts joined with spaces.

    Notes
    -----
    The helper reads what the user reads, so the tests do not depend on the widget layout.
    """
    window = controller.window
    # The status holds rich text, for example with rendered subscripts. Read its plain text.
    status = QTextDocumentFragment.fromHtml(window.status_field.text()).toPlainText()
    texts = [status, window.freshness_label.text()]
    if window.data_points_label is not None:
        texts.append(window.data_points_label.text())
    return " ".join(texts)


def finish_field_edit(field: QLineEdit, text: str) -> None:
    """Type text into a field and finish the edit, as Enter or a focus change does.

    Parameters
    ----------
    field : QLineEdit
        Field that the test edits.
    text : str
        Text that the user types.

    Returns
    -------
    None
        No value is returned. The observers of the field run before the function returns.
    """
    field.setText(text)
    field.editingFinished.emit()


def press_mouse_sequence(
    controller: XRayController,
    pair: tuple[int, int],
    points: Sequence[tuple[float, float]],
) -> None:
    """Press at the first data point of one projection, move through the others, and release.

    Parameters
    ----------
    controller : XRayController
        Open controller whose canvas receives the events.
    pair : tuple[int, int]
        Design-variable pair of the projection whose data coordinates the points use.
    points : Sequence[tuple[float, float]]
        At least one data coordinate.

    Returns
    -------
    None
        No value is returned. The controller callbacks run before the function returns.

    Notes
    -----
    Data coordinates define the gesture, so the expected motion is independent of pixel resolution.
    """
    canvas = controller.figure.canvas
    axes = controller.axes[pair]
    pixels = [axes.transData.transform(point) for point in points]
    names = ["button_press_event", *["motion_notify_event"] * (len(points) - 1)]
    for name, (x, y) in zip(names, pixels, strict=True):
        canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=1))
    x, y = pixels[-1]
    canvas.callbacks.process(
        "button_release_event", MouseEvent("button_release_event", canvas, x, y, button=1)
    )


def wait_for_entry(entered: Event, service: XRayJobService, handle: XRayJobHandle | None) -> None:
    """Wait until a fixture model sets ``entered``; fail if the job ends before that.

    The wait has no time limit, but it ends with the job: a job that fails before it calls the
    model fails the test with its final events instead of hanging it.
    """
    assert handle is not None, "no background job is running"
    while not entered.wait(0.01):
        if service.wait(handle, 0) and not entered.is_set():
            pytest.fail(f"the job ended before its model was entered: {service.poll_events()}")
