# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Evaluate and optionally export the five-variable car-crash X-Ray example.

The example reads examples/application_examples/data/XRayInputCarCrash.xlsx
for variables, quantities of interest, and constant impact speed.
It binds those settings to engineering_applications.car_crash_5d.
By default, run evaluates two-variable projections directly
through XRaySession without a display or Matplotlib figure.
If show or save_directory is requested, run creates the
interactive graphical user interface (GUI) controller.
Its export includes the combined figure and one Portable Network
Graphics (PNG) image per projection at 300 dots per inch by default.
The session also provides export_npz and export_results_table
for numeric exports without the application window.

A seed sets the initial random-generator state for reproducible samples.
NPZ is NumPy's archive format for several numeric arrays.
"""

from __future__ import annotations

import shutil
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.io import RunArchive
from designoptpy.sso.xray import XRayDomain, XRaySession, parse_xray_workbook

if TYPE_CHECKING or __package__:
    from .engineering_applications import car_crash_5d
else:
    from engineering_applications import car_crash_5d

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
    """Parsed domain, evaluated session, and export folder for one run.

    A dataclass generates initialization for these named fields.
    Slots reserve declared attribute storage, but the fields and session remain mutable.
    Mutable state can change after construction.

    Attributes
    ----------
    domain : XRayDomain
        Design variables, quantities of interest, and options parsed from
        ``XRayInputCarCrash.xlsx``, bound to :func:`car_crash_5d`.
    session : XRaySession
        Runtime state holding the evaluated two-variable projections.
    saved_directory : Path | None
        Timestamped export folder written by ``save_directory``, or ``None``
        when no export was requested.
    """

    domain: XRayDomain
    session: XRaySession
    saved_directory: Path | None = None


def run(
    *,
    optimize: bool = False,
    save_directory: str | Path | None = None,
    show: bool = False,
    rng: np.random.Generator | int | None = 7,
    monitor: int | None = None,
    results_folder: str | Path | None = None,
) -> XRaySessionResult:
    """Evaluate car-crash projections and optionally optimize, display, or export them.

    The default generator seed is 7; an ``rng`` argument replaces it. The workbook sets
    variables, active requirements, and initial bounds.
    Direct session evaluation avoids figure allocation when neither display nor export is requested.
    Otherwise, the function uses a controller and always closes its figures before returning.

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
    save_directory : str | Path | None
        When given, writes a timestamped export folder below this directory.
    show : bool, default=False
        Also build the interactive ``designoptpy.xray`` Matplotlib graphical user interface (GUI).
        With a display available and ``__main__`` execution this opens a blocking
        window; tests and runs without a display should leave this ``False``.
    rng : numpy.random.Generator | int | None, default=7
        Generator for sampling and optimization: a Generator, an integer seed, or None for
        fresh operating-system entropy. The fixed default seed keeps this example's
        documented output reproducible.
    monitor : int | None, default=None
        One-based number of the monitor for the application window. None keeps the
        workbook value (2 in the car-crash workbook). A positive integer replaces it before
        the window or any projection is built, so ``result.domain.monitor`` records the
        requested number. When fewer monitors are connected, the window opens on the last
        connected monitor; the domain still records the requested number.

    results_folder : str | pathlib.Path | None, default=None
        Optional run root. A timestamped ``xray_session`` folder records console output.
        It copies the input workbook and receives exports unless ``save_directory`` is set.
        None creates no run folder. The console prints the folder when one is created.

    Returns
    -------
    XRaySessionResult
        The configured domain, evaluated session, and export folder, if any.

    Raises
    ------
    ValueError
        If ``monitor`` is below one or not a whole number.
    TypeError
        If ``monitor`` is a Boolean or not a real number.
    Exception
        The model or optimizer error of a failed evaluation or optimization. The direct
        session raises it itself. The controller keeps such an error in ``last_error`` so
        that a window stays usable; this script raises it, so a failed request never
        returns as a result.

    Notes
    -----
    A seed sets the initial random-generator state for reproducible samples.
    A blocking application window keeps the call active until the window closes.
    """

    with (
        nullcontext()
        if results_folder is None
        else RunArchive(folder_name="xray_session", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}")
            assert archive.path is not None
            shutil.copy2(WORKBOOK, archive.path / WORKBOOK.name)
            if save_directory is None:
                save_directory = archive.path
        generator = np.random.default_rng(rng)
        domain, session = parse_xray_workbook(WORKBOOK, evaluator=_car_crash_5d_evaluator)
        if monitor is not None:
            # The domain validates the number; the session reads this same domain.
            domain.configure(monitor=monitor)

        if save_directory is None and not show:
            if optimize:
                session.optimize(rng=generator)
            session.evaluate_projections(rng=generator)
            return XRaySessionResult(domain, session)

        from designoptpy.xray import create_xray_gui

        # An optimization replaces the initial projections, so an optimized run skips them.
        # The controller still draws their child seed, so the seeded result stays the same.
        controller = create_xray_gui(
            domain, session, show=False, rng=generator, initial_evaluation=not optimize
        )
        try:
            # A controller keeps model errors for its window; a script must stop on them.
            if controller.last_error is not None:
                raise controller.last_error
            if optimize:
                controller.optimize()
                if controller.last_error is not None:
                    raise controller.last_error
            saved_directory = (
                controller.save(save_directory) if save_directory is not None else None
            )
            if show:
                controller.show()
        finally:
            controller.close()
        return XRaySessionResult(domain, session, saved_directory)


if __name__ == "__main__":
    result = run(save_directory=Path.cwd() / "RESULTS" / "XRay", show=True)
    print(f"design variables: {[item.name for item in result.domain.variables]}")
    print(f"quantities of interest: {[item.name for item in result.domain.quantities_of_interest]}")
    print(f"projections evaluated: {len(result.session.projections)}")
    print(f"saved to: {result.saved_directory}")
