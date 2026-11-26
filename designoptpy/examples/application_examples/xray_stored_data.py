# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Explore stored car-crash responses without evaluating a model in X-Ray.

The example draws five-variable crash designs and evaluates the crash model once. It binds
the resulting designs and direct quantities of interest to an X-Ray session. Each projection shows
the stored rows whose other coordinates lie inside the solution box. Changing a
requirement relabels those rows without running the model again.

A default run records a new ``RESULTS/xray_stored_data/<timestamp>`` run folder below the
current folder. The folder holds the console output, a copy of the workbook, all source rows
in ``stored_samples.npz``, and one X-Ray export folder. Last, the run writes ``Results.json``,
the settings and the projection count in one strict JSON file that names the export folder,
and prints its path. After the run folder closes, the run opens the interactive X-Ray window
and waits until the user closes it.
``run(results_folder=None, show_figures=False)`` writes no file, opens no window, and does
not import the X-Ray application or its Qt toolkit. The script accepts ``--no-save``
(no file) and ``--no-show`` (no window).

Use a smaller ``number_rows`` to see how a tight solution box can leave some projections
empty. The rows describe tested designs only. An empty part of a plot provides no evidence
that designs there meet the requirements.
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
from designoptpy.core.sampling import random_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso.xray import XRayDomain, XRaySampleData, XRaySession, parse_xray_workbook

if TYPE_CHECKING or __package__:
    from .engineering_applications import car_crash_5d
else:
    from engineering_applications import car_crash_5d

if TYPE_CHECKING:
    # The type checker reads this import. At run time, only a run that builds a window
    # imports the X-Ray application.
    from designoptpy.xray import XRayController

WORKBOOK = Path(__file__).parent / "data" / "XRayInputCarCrash.xlsx"


@dataclass(slots=True)
class XRayStoredDataResult:
    """Keep the complete source rows, their evaluated X-Ray session, and any kept window.

    Attributes
    ----------
    domain : XRayDomain
        Workbook variables, requirements, and display settings bound to stored rows.
    session : XRaySession
        Current projection evidence and optional box-trimming result.
    sample_data : XRaySampleData
        Every sampled design and its direct crash quantities, including rows outside
        the current solution box. The session has no model to evaluate more designs.
    saved_directory : Path | None
        Timestamped X-Ray export folder inside the run folder, or None when the run saved
        nothing (``results_folder=None``).
    controller : XRayController | None
        Open controller of the X-Ray window when ``keep_figures`` is True, otherwise None.
        The controller owns the window and its background jobs. ``controller.show()``
        displays a hidden window. ``controller.close()`` releases the window. A user who
        closes the window also releases it.
    """

    domain: XRayDomain
    session: XRaySession
    sample_data: XRaySampleData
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
    number_rows: int = 50_000,
    workbook_file: str | Path = WORKBOOK,
    optimize: bool = False,
    rng: np.random.Generator | int | None = 5,
    monitor: int | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> XRayStoredDataResult:
    """Evaluate the crash model once, record the stored rows, and display them in X-Ray.

    By default, the function reads the same workbook as ``xray_session.py``. It draws uniform
    designs over its design space, then calculates energy balance, peak acceleration, and force
    order.
    All later projection and optimization operations use only those stored rows. The function
    checks the row count, the workbook, and ``monitor`` before it creates a run folder, so
    invalid input creates no folder.

    A run that saves, shows, or keeps the window builds an X-Ray controller. The controller
    evaluates the projections, draws them, and exports them into the run folder. The window
    opens only after the run folder closes. A run with ``results_folder=None``,
    ``show_figures=False``, and ``keep_figures=False`` evaluates the projections directly
    through the session. It builds no window and does not import the X-Ray application.

    Parameters
    ----------
    number_rows : int, default=50000
        Positive count of five-variable designs. More rows fill the projections more
        densely. A projection retains only rows inside the box in its other variables.
    workbook_file : str | Path, default=WORKBOOK
        An ``.xlsx`` or ``.ods`` X-Ray workbook, by default the packaged
        ``XRayInputCarCrash.xlsx``. It must declare the five crash design variables
        ``[F1, F2, m, d1, d2]``, one impact-speed parameter, and the three crash quantities
        of interest, in the model's column order. The run checks these counts before it
        creates a run folder and copies the workbook into the run folder under its own name.
    optimize : bool, default=False
        Trim the solution box using stored evidence before drawing projections.
        The operation cannot evaluate new designs and does not grow the box.
    rng : numpy.random.Generator | int | None, default=5
        Generator or seed for the initial designs and any randomized classification.
        A supplied generator advances. An integer creates a private generator.
        None uses fresh operating-system entropy.
    monitor : int | None, default=None
        One-based number of the monitor for the application window. None keeps the
        workbook value (2 in the car-crash workbook). A positive integer replaces it before
        the window or any projection is built, so ``result.domain.monitor`` records the
        requested number. When fewer monitors are connected, the window opens on the last
        connected monitor; the domain still records the requested number.
    results_folder : str | Path | None, default="RESULTS"
        Parent of a new ``<results_folder>/xray_stored_data/<timestamp>`` run folder. A
        relative path starts at the current folder. The run folder records the console output
        in ``Console Output.txt``, a copy of the workbook, all source rows in
        ``stored_samples.npz``, one ``XRay-<timestamp>`` export folder, and last
        ``Results.json`` with the settings, the projection count, and the name of the export
        folder (the archive and the export keep the rows). The window's Save command later
        writes into the same run folder. The console prints the run folder first. None writes
        no file.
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
    XRayStoredDataResult
        Complete source rows, configured domain, current session, the export folder or None,
        and the kept controller or None.

    Raises
    ------
    ValueError
        If the row count, workbook records, or crash inputs are invalid, the workbook does
        not declare the five crash design variables, one impact-speed parameter, and three
        crash quantities of interest, or ``monitor`` is below one or not a whole number.
    TypeError
        If ``monitor`` is a Boolean or not a real number.
    Exception
        Workbook, model, projection, optimization, or export errors propagate. The GUI
        retains operation errors for interactive use; this example raises them. A failed run
        releases its window and publishes no export.

    Notes
    -----
    A design is good when every crash quantity meets its performance requirements.
    The crash model has no physical feasibility requirements, so a good design is valid.
    A plot shows a different subset for each variable pair. No interpolation or model
    fills the gaps. A trimmed box describes its stored evidence and does not establish
    that every unsampled design inside it meets the requirements.

    The window opens after the run folder closes, because an open run folder holds a
    process-wide lock on the console streams. A waiting window keeps the call active until
    the user closes it. A kept window responds to the user only while a Qt event loop runs,
    for example at an IPython prompt after ``%gui qt``. When a script ends, its process and
    its kept window end too.
    """
    # The results file records the time from here to its write.
    started = time.perf_counter()
    # Check the inputs before the run folder exists, so invalid input creates no folder.
    number_rows = validate_integer(number_rows, "number_rows", minimum=1)
    workbook = Path(workbook_file)
    # The workbook declares the model's inputs and requirements; it binds no model.
    domain, _ = parse_xray_workbook(workbook)
    _check_crash_declarations(domain)
    if monitor is not None:
        domain.configure(monitor=monitor)
    generator = np.random.default_rng(rng)

    saved_directory: Path | None = None
    controller: XRayController | None = None
    try:
        with (
            nullcontext()
            if results_folder is None
            else RunArchive(folder_name="xray_stored_data", results_folder=Path(results_folder))
        ) as archive:
            if archive is not None:
                print(f"Run folder: {archive.path}")
                assert archive.path is not None
                shutil.copy2(workbook, archive.path / workbook.name)

            designs = random_sample(domain.design_space, number_rows, rng=generator)
            measures = car_crash_5d(designs, float(domain.parameters[0].value))
            sample_data = XRaySampleData(
                designs,
                measures,
                variable_names=tuple(variable.name for variable in domain.variables),
                quantity_names=tuple(quantity.name for quantity in domain.quantities_of_interest),
            )
            domain.configure(sample_data=sample_data)
            session = XRaySession(domain)
            print(f"Stored {number_rows} rows from one model run.")
            if archive is not None:
                assert archive.path is not None
                np.savez_compressed(
                    archive.path / "stored_samples.npz",
                    design_samples=designs,
                    performance_measures=measures,
                    variable_names=np.asarray(sample_data.variable_names),
                    quantity_names=np.asarray(sample_data.quantity_names),
                )

            # The session now uses stored rows. It cannot call the crash model again.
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
                # A controller keeps operation errors for its window; a script must stop on them.
                if controller.last_error is not None:
                    raise controller.last_error
                if optimize:
                    controller.optimize()
                    if controller.last_error is not None:
                        raise controller.last_error
                if archive is not None:
                    assert archive.path is not None
                    saved_directory = controller.save(archive.path)

            print(f"projections evaluated: {len(session.projections)}")
            if saved_directory is not None:
                print(f"saved to: {saved_directory}")
            # The results file is the last result file of a saved run. The archive and the
            # export keep the rows and the samples; the file names the export folder.
            if archive is not None and archive.path is not None:
                results_path = write_run_results(
                    archive.path,
                    run_name="xray_stored_data",
                    elapsed_seconds=time.perf_counter() - started,
                    settings={
                        "workbook": workbook.name,
                        "optimize": optimize,
                        # A Generator or fresh entropy has no seed to record.
                        "seed": (
                            int(rng)
                            if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool)
                            else None
                        ),
                        "monitor": None if monitor is None else domain.monitor,
                        "number_rows": number_rows,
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
    return XRayStoredDataResult(domain, session, sample_data, saved_directory, controller)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the car-crash model once, record the stored rows below RESULTS in the "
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
