"""Runnable Box X-Ray walkthrough for the five-dimensional car-crash problem.

The workbook ``examples/application_examples/data/XRayInputCarCrash.xlsx`` configures the
design variables, quantities of interest, and the constant initial speed. This module binds
those settings to the :func:`engineering_applications.car_crash_5d` model.

:func:`run` is headless by default -- it parses the
workbook and evaluates the configured 2D projections directly through
:class:`~designopt.sso.xray.XRaySession`, with no Matplotlib figure or
display required. Pass ``save_directory`` to also exercise the restored
session export surface (:meth:`~designopt.sso.xray.XRaySession.export_npz`
and :meth:`~designopt.sso.xray.XRaySession.export_results_table`), or
``show=True`` to additionally build the interactive ``designopt.xray``
Matplotlib GUI, matching ``solution_space_box_xray_create_gui``. When
``show`` or ``save_directory`` is requested, export goes through
:class:`~designopt.xray.gui.XRayController` instead, whose
:meth:`~designopt.xray.gui.XRayController.save` additionally writes one
300 dpi PNG per projection axes and the combined figure.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designopt.sso.xray import XRayDomain, XRaySession, parse_xray_workbook

if TYPE_CHECKING or __package__:
    from .engineering_applications import car_crash_5d
else:
    from engineering_applications import car_crash_5d

WORKBOOK = Path(__file__).parent / "data" / "XRayInputCarCrash.xlsx"


def _car_crash_5d_evaluator(samples: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Adapt :func:`car_crash_5d` to the domain's parameter-vector calling contract.

    :class:`~designopt.sso.xray.XRayDomain` calls plain functions as
    ``evaluator(samples, parameter_vector)``; :func:`car_crash_5d` instead
    takes the initial speed as a scalar keyword.
    """

    return car_crash_5d(samples, float(np.asarray(parameters)[0]))


@dataclass(slots=True)
class XRaySessionResult:
    """Parsed domain, evaluated session, and export folder for one run.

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
    rng: np.random.Generator | None = None,
) -> XRaySessionResult:
    """Evaluate the car-crash X-Ray projections and optionally export them.

    Parameters
    ----------
    optimize : bool, default=False
        Run box SSO against the active quantities of interest before export.
        Remaining energy and deformation order have upper bounds of zero;
        their unavailable lower limits remove only those bounds. Maximum
        acceleration is constrained to the interval ``[0, 320]``.
    save_directory : str | Path | None
        When given, writes a timestamped export folder below this directory.
    show : bool, default=False
        Also build the interactive ``designopt.xray`` Matplotlib GUI. With a
        display available and ``__main__`` execution this opens a blocking
        window; tests and headless runs should leave this ``False``.
    rng : numpy.random.Generator | None
        Generator for sampling and optimization. A fixed seed keeps this
        example's documented output reproducible by default.

    Returns
    -------
    XRaySessionResult
        The configured domain, evaluated session, and export folder, if any.
    """

    generator = np.random.default_rng(7) if rng is None else rng
    domain, session = parse_xray_workbook(WORKBOOK, evaluator=_car_crash_5d_evaluator)

    if save_directory is None and not show:
        if optimize:
            session.optimize(rng=generator)
        session.evaluate_projections(rng=generator)
        return XRaySessionResult(domain, session)

    from designopt.xray import create_xray_gui

    controller = create_xray_gui(domain, session, show=False, rng=generator)
    try:
        if optimize:
            controller.optimize()
        saved_directory = controller.save(save_directory) if save_directory is not None else None
        if show:
            controller.show()
    finally:
        controller.close()
    return XRaySessionResult(domain, session, saved_directory)


if __name__ == "__main__":
    result = run(save_directory=Path.cwd() / "RESULTS" / "XRay", show=True)
    print(f"design variables: {result.domain.get_design_variable_names()}")
    print(f"quantities of interest: {result.domain.get_quantities_of_interest_names()}")
    print(f"projections evaluated: {len(result.session.projections)}")
    print(f"saved to: {result.saved_directory}")
