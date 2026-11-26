# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate, record, and display the five-variable car-crash X-Ray example.

The example reads an ``.xlsx`` or ``.ods`` X-Ray workbook, by default
examples/application_examples/data/XRayInputCarCrash.xlsx, for variables, quantities of
interest, and constant impact speed.
It binds those settings to engineering_applications.car_crash_5d. The model is fixed, so the
workbook must declare five design variables, one impact-speed parameter, and three quantities
of interest; the run checks these counts before it creates a run folder.

A default run records a new ``RESULTS/xray_session/<timestamp>`` run folder below the
current folder. The folder holds the console output, a copy of the workbook, and one
X-Ray export folder. The export holds the combined figure, one Portable Network Graphics
(PNG) image per projection at 300 dots per inch, a results table, and a numeric archive.
Last, the run writes ``Results.json``, the settings and the projection count in one strict
JSON file that names the export folder, and prints its path. After the run folder closes, the
run opens the interactive X-Ray window and waits until the user closes it.

``run(results_folder=None, show_figures=False)`` writes no file and opens no window.
It evaluates the two-variable projections directly through XRaySession and does not
import the X-Ray application or its Qt toolkit. The session also provides export_npz and
export_results_table for numeric exports without the application window.
The script accepts ``--no-save`` (no file) and ``--no-show`` (no window).

A seed sets the initial random-generator state for reproducible samples.
NPZ is NumPy's archive format for several numeric arrays.
"""

from __future__ import annotations

import argparse
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.io import RunArchive, write_run_results
from designoptpy.core.validation import validate_integer
from designoptpy.sso.xray import XRayDomain, XRaySession, parse_xray_workbook

if TYPE_CHECKING or __package__:
    from .engineering_applications import car_crash_5d
else:
    from engineering_applications import car_crash_5d

if TYPE_CHECKING:
    # The type checker reads this import. At run time, only a run that builds a window
    # imports the X-Ray application.
    from designoptpy.xray import XRayController

WORKBOOK = Path(__file__).parent / "data" / "XRayInputCarCrash.xlsx"


def _car_crash_5d_evaluator(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Return car-crash outputs using the domain's shared parameter vector.

    The function reads the first parameter as scalar impact speed, then evaluates every
    five-variable design.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, 5)
        Rows contain forces, mass, and deformation distances in the crash model's unit convention.
    parameters : ndarray of shape (n_parameters,)
        Shared parameter vector. Its first entry is impact speed in metres per second.

    Returns
    -------
    ndarray of shape (n_samples, 3)
        Signed energy balance, peak acceleration, and first-minus-second force signal.

    Raises
    ------
    ValueError
        If crash inputs fail the shape, real-value, sign, or numerical-range rules.
    IndexError
        If the parameter vector has no impact-speed entry.

    Notes
    -----
    XRayDomain calls plain mappings with a parameter vector.
    The car_crash_5d model accepts scalar speed.
    This adapter converts that interface without changing the crash equations or output meanings.
    """

    return car_crash_5d(samples, float(np.asarray(parameters)[0]))


@dataclass(slots=True)
class XRaySessionResult:
    """Parsed domain, evaluated session, export folder, and kept window of one run.

    A dataclass generates initialization for these named fields.
    Slots reserve declared attribute storage, but the fields and session remain mutable.
    Mutable state can change after construction.

    Attributes
    ----------
    domain : XRayDomain
        Design variables, quantities of interest, and options parsed from the workbook
        (``XRayInputCarCrash.xlsx`` by default), bound to :func:`car_crash_5d`, with the
        overrides of the call.
    session : XRaySession
        Runtime state holding the evaluated two-variable projections.
    saved_directory : Path | None
        Timestamped X-Ray export folder inside the run folder, or ``None`` when the run
        saved nothing (``results_folder=None``).
    controller : XRayController | None
        Open controller of the X-Ray window when ``keep_figures`` is True, otherwise
        ``None``. The controller owns the window and its background jobs.
        ``controller.show()`` displays a hidden window. ``controller.close()`` releases
        the window. A user who closes the window also releases it.
    """

    domain: XRayDomain
    session: XRaySession
    saved_directory: Path | None = None
    controller: XRayController | None = None


def _child_generator(generator: np.random.Generator) -> np.random.Generator:
    """Return a new random generator seeded with one integer drawn from ``generator``.

    Parameters
    ----------
    generator : numpy.random.Generator
        Run generator. It advances by one draw.

    Returns
    -------
    numpy.random.Generator
        New generator seeded with one integer in ``[0, 2**63 - 1)``.

    Notes
    -----
    The X-Ray controller derives one such child generator for each computation
    (``XRayController._child_rng``). The direct session path uses the same rule, so a run
    draws the same samples whether it saves, shows, or keeps a window or does none of these.
    """
    return np.random.default_rng(int(generator.integers(0, np.iinfo(np.int64).max)))


def _check_crash_declarations(domain: XRayDomain) -> None:
    """Check that a workbook domain declares the inputs and outputs of the crash model.

    Parameters
    ----------
    domain : XRayDomain
        Domain parsed from the workbook.

    Raises
    ------
    ValueError
        If the domain does not declare exactly five design variables, one constant parameter,
        and three quantities of interest.

    Notes
    -----
    The model :func:`car_crash_5d` is fixed: it reads ``[F1, F2, m, d1, d2]``, the impact
    speed, and returns three responses. The check turns a late model error inside a run
    folder into an input error before the folder exists.
    """
    if (
        len(domain.variables) != 5
        or len(domain.parameters) != 1
        or len(domain.quantities_of_interest) != 3
    ):
        raise ValueError(
            "workbook must declare the five crash design variables, one impact-speed parameter, "
            "and three crash quantities of interest"
        )


def run(
    *,
    optimize: bool = False,
    rng: np.random.Generator | int | None = 7,
    workbook_file: str | Path = WORKBOOK,
    number_samples_per_plot: int | None = None,
    monitor: int | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> XRaySessionResult:
    """Evaluate car-crash projections, record them, and display them in the X-Ray window.

    The default generator seed is 7; an ``rng`` argument replaces it. The workbook sets
    variables, active requirements, and initial bounds. The function reads the workbook,
    checks its crash declarations, and applies ``number_samples_per_plot`` and ``monitor``
    before it creates a run folder, so invalid input creates no folder.

    A run that saves, shows, or keeps the window builds an X-Ray controller. The controller
    evaluates the projections, draws them, and exports them into the run folder. The window
    opens only after the run folder closes. A run with ``results_folder=None``,
    ``show_figures=False``, and ``keep_figures=False`` evaluates the projections directly
    through the session. It builds no window and does not import the X-Ray application.

    Parameters
    ----------
    optimize : bool, default=False
        Run box Solution Space Optimization (SSO) against
        the active quantities of interest before export.
        Remaining energy and deformation order have upper bounds of zero;
        their unavailable lower limits remove only those bounds. Peak acceleration
        ``max(F1, F2) / mass`` is constrained to ``[0, 320]``. Under the intended collapse
        order ``F1 <= F2``, which the separate order requirement enforces, it is
        ``F2 / mass``.
    rng : numpy.random.Generator | int | None, default=7
        Generator for sampling and optimization: a Generator, an integer seed, or None for
        fresh operating-system entropy. The fixed default seed keeps this example's
        documented output reproducible.
    workbook_file : str | pathlib.Path, default=WORKBOOK
        An ``.xlsx`` or ``.ods`` X-Ray workbook, by default the packaged
        ``XRayInputCarCrash.xlsx``. It must declare the five crash design variables
        ``[F1, F2, m, d1, d2]``, one impact-speed parameter, and the three crash quantities
        of interest, in the model's column order. The run copies it into the run folder
        under its own name.
    number_samples_per_plot : int | None, default=None
        Positive number of samples of each projection. None keeps the workbook value (1000
        in the car-crash workbook). More samples show smaller bad regions and cost more
        model evaluations.
    monitor : int | None, default=None
        One-based number of the monitor for the application window. None keeps the
        workbook value (2 in the car-crash workbook). A positive integer replaces it before
        the window or any projection is built, so ``result.domain.monitor`` records the
        requested number. When fewer monitors are connected, the window opens on the last
        connected monitor; the domain still records the requested number.
    results_folder : str | pathlib.Path | None, default="RESULTS"
        Parent of a new ``<results_folder>/xray_session/<timestamp>`` run folder. A relative
        path starts at the current folder. The run folder records the console output in
        ``Console Output.txt``, a copy of the workbook, one ``XRay-<timestamp>`` export
        folder, and last ``Results.json`` with the settings, the projection count, and the
        name of the export folder (the export keeps the samples). The window's Save command
        later writes into the same run folder. The console prints the run folder first. None
        writes no file.
    show_figures : bool, default=True
        Open the interactive X-Ray window after the run folder closes. The window is a Qt
        window that draws the projections on a Matplotlib canvas. Without ``keep_figures``,
        the call waits until the user closes the window. False opens no window.
    keep_figures : bool, default=False
        Keep the window open after the call returns and return its controller in
        ``result.controller``. With ``show_figures``, the window opens without waiting.
        Without ``show_figures``, the window stays hidden until the caller calls
        ``result.controller.show()``. False releases the window before the call returns.

    Returns
    -------
    XRaySessionResult
        The configured domain, the evaluated session, the export folder or None, and the
        kept controller or None.

    Raises
    ------
    ValueError
        If the workbook cannot be read or does not declare the five crash design variables,
        one impact-speed parameter, and three crash quantities of interest. Also if
        ``number_samples_per_plot`` is below one, or ``monitor`` is below one or not a whole
        number.
    TypeError
        If ``number_samples_per_plot`` is not an integer (a Boolean or a float such as
        ``40.0`` is not a count), or ``monitor`` is a Boolean or not a real number.
    Exception
        The model or optimizer error of a failed evaluation or optimization. The direct
        session raises it itself. The controller keeps such an error in ``last_error`` so
        that a window stays usable; this script raises it, so a failed request never
        returns as a result. A failed run releases its window and publishes no export.

    Notes
    -----
    A seed sets the initial random-generator state for reproducible samples.
    The window opens after the run folder closes, because an open run folder holds a
    process-wide lock on the console streams. A waiting window keeps the call active until
    the user closes it. A kept window responds to the user only while a Qt event loop runs,
    for example at an IPython prompt after ``%gui qt``. When a script ends, its process and
    its kept window end too.
    """
    # The results file records the time from here to its write.
    started = time.perf_counter()
    # Check the inputs before the run folder exists, so invalid input creates no folder.
    generator = np.random.default_rng(rng)
    workbook = Path(workbook_file)
    domain, session = parse_xray_workbook(workbook, evaluator=_car_crash_5d_evaluator)
    _check_crash_declarations(domain)
    workbook_samples = domain.number_samples_per_plot
    if number_samples_per_plot is not None:
        number_samples_per_plot = validate_integer(
            number_samples_per_plot, "number_samples_per_plot", minimum=1
        )
        # The session reads this same domain, so the override reaches every projection.
        domain.configure(number_samples_per_plot=number_samples_per_plot)
    if monitor is not None:
        # The domain validates the number; the session reads this same domain.
        domain.configure(monitor=monitor)

    saved_directory: Path | None = None
    controller: XRayController | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive(folder_name="xray_session", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}")
                assert archive.path is not None
                shutil.copy2(workbook, archive.path / workbook.name)
            if number_samples_per_plot is not None:
                print(
                    f"projection samples per plot: {number_samples_per_plot} "
                    f"(workbook value {workbook_samples})"
                )

            if archive is None and not show_figures and not keep_figures:
                # Nothing is saved, shown, or kept, so the session evaluates without a window.
                # The child generators follow the controller order: the initial projections,
                # then the optimization and its projections. Every output choice therefore
                # gives the same numbers.
                initial_generator = _child_generator(generator)
                if optimize:
                    session.optimize(rng=_child_generator(generator))
                    session.evaluate_projections(rng=_child_generator(generator))
                else:
                    session.evaluate_projections(rng=initial_generator)
            else:
                from designoptpy.xray import create_xray_gui

                # An optimization replaces the initial projections, so an optimized run skips
                # them. The controller still draws their child seed, so the seeded result
                # stays the same.
                controller = create_xray_gui(
                    domain, session, show=False, rng=generator, initial_evaluation=not optimize
                )
                # A controller keeps model errors for its window; a script must stop on them.
                if controller.last_error is not None:
                    raise controller.last_error
                if optimize:
                    controller.optimize()
                    if controller.last_error is not None:
                        raise controller.last_error
                if archive is not None:
                    assert archive.path is not None
                    saved_directory = controller.save(archive.path)

            print(f"design variables: {[item.name for item in domain.variables]}")
            print(
                f"quantities of interest: {[item.name for item in domain.quantities_of_interest]}"
            )
            print(f"projections evaluated: {len(session.projections)}")
            if saved_directory is not None:
                print(f"saved to: {saved_directory}")
            # The results file is the last result file of a saved run. The export folder keeps
            # the configuration and the samples; the file names the folder and repeats neither.
            if archive is not None and archive.path is not None:
                results_path = write_run_results(
                    archive.path,
                    run_name="xray_session",
                    elapsed_seconds=time.perf_counter() - started,
                    settings={
                        "workbook": workbook.name,
                        # A Generator or fresh entropy has no seed to record.
                        "seed": (
                            int(rng)
                            if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                            else None
                        ),
                        "monitor": None if monitor is None else domain.monitor,
                        "number_samples_per_plot": number_samples_per_plot,
                        "optimize": optimize,
                    },
                    results={
                        "projections": len(session.projections),
                        "xray_export": None if saved_directory is None else saved_directory.name,
                    },
                )
                print(f"Results: {results_path}", flush=True)
    except BaseException:
        # A failed run releases its window, so no hidden window outlives the error.
        if controller is not None:
            controller.close()
        raise

    # The run folder is closed, so the window can now wait for the user.
    if controller is not None:
        if show_figures:
            # A blocking show returns when the user closes the window.
            controller.show(block=not keep_figures)
        if not keep_figures:
            controller.close()
            controller = None
    return XRaySessionResult(domain, session, saved_directory, controller)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the car-crash X-Ray projections, record them below RESULTS in the "
            "current folder, and open the X-Ray window."
        )
    )
    parser.add_argument(
        "--no-save", action="store_true", help="write no run folder, console log, or export"
    )
    parser.add_argument("--no-show", action="store_true", help="open no X-Ray window")
    arguments = parser.parse_args()
    run(
        results_folder=None if arguments.no_save else "RESULTS",
        show_figures=not arguments.no_show,
    )
