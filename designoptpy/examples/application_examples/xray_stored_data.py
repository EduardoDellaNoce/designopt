# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Explore stored car-crash responses without evaluating a model in X-Ray.

The example draws five-variable crash designs and evaluates the crash model once. It binds
the resulting designs and direct quantities of interest to an X-Ray session. Each projection shows
the stored rows whose other coordinates lie inside the solution box. Changing a
requirement relabels those rows without running the model again.

Import ``run`` for a headless session. Direct execution opens the interactive window
and saves its projections. Use a smaller ``number_rows`` to see how a tight solution
box can leave some projections empty. The rows describe tested designs only. An empty
part of a plot provides no evidence that designs there meet the requirements.
"""

from __future__ import annotations

import shutil
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy.core.io import RunArchive
from designoptpy.core.sampling import random_sample
from designoptpy.core.validation import validate_integer
from designoptpy.sso.xray import XRayDomain, XRaySampleData, XRaySession, parse_xray_workbook

if TYPE_CHECKING or __package__:
    from .engineering_applications import car_crash_5d
else:
    from engineering_applications import car_crash_5d

WORKBOOK = Path(__file__).parent / "data" / "XRayInputCarCrash.xlsx"


@dataclass(slots=True)
class XRayStoredDataResult:
    """Keep the complete source rows and their evaluated X-Ray session.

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
        New export folder, or None when no export was requested.
    """

    domain: XRayDomain
    session: XRaySession
    sample_data: XRaySampleData
    saved_directory: Path | None = None


def run(
    *,
    number_rows: int = 50_000,
    workbook_file: str | Path = WORKBOOK,
    optimize: bool = False,
    save_directory: str | Path | None = None,
    show: bool = False,
    rng: np.random.Generator | int | None = 5,
    monitor: int | None = None,
    results_folder: str | Path | None = None,
) -> XRayStoredDataResult:
    """Evaluate the crash model once and explore its stored designs and responses.

    The function reads the same workbook as ``xray_session.py``. It draws uniform designs over
    its design space, then calculates energy balance, peak acceleration, and force order.
    All later projection and optimization operations use only those stored rows.

    Parameters
    ----------
    number_rows : int, default=50000
        Positive count of five-variable designs. More rows fill the projections more
        densely. A projection retains only rows inside the box in its other variables.
    workbook_file : str | Path
        Workbook declaring the five crash variables, the impact-speed parameter, and
        the three crash quantities in the model's column order.
    optimize : bool, default=False
        Trim the solution box using stored evidence before drawing projections.
        The operation cannot evaluate new designs and does not grow the box.
    save_directory : str | Path | None
        Optional parent of a new figure and numeric export folder.
    show : bool, default=False
        Open the interactive graphical user interface (GUI). Its window blocks until
        closed with an interactive plotting backend. False needs no display.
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
    results_folder : str | Path | None
        Optional run root. A new ``xray_stored_data`` run folder records console
        output, the workbook, and all source rows in ``stored_samples.npz``.
        It also receives exports unless ``save_directory`` selects another parent.

    Returns
    -------
    XRayStoredDataResult
        Complete source rows, configured domain, current session, and export folder.

    Raises
    ------
    ValueError
        If the row count, workbook records, or crash inputs are invalid, or ``monitor`` is
        below one or not a whole number.
    TypeError
        If ``monitor`` is a Boolean or not a real number.
    Exception
        Workbook, model, projection, optimization, or export errors propagate. The GUI
        retains operation errors for interactive use; this example raises them.

    Notes
    -----
    A design is good when every crash quantity meets its performance requirements.
    The crash model has no physical feasibility requirements, so a good design is valid.
    A plot shows a different subset for each variable pair. No interpolation or model
    fills the gaps. A trimmed box describes its stored evidence and does not establish
    that every unsampled design inside it meets the requirements.
    """

    number_rows = validate_integer(number_rows, "number_rows", minimum=1)
    workbook = Path(workbook_file)
    with (
        nullcontext()
        if results_folder is None
        else RunArchive(folder_name="xray_stored_data", results_folder=Path(results_folder))
    ) as archive:
        if archive is not None:
            print(f"Run folder: {archive.path}")
            assert archive.path is not None
            shutil.copy2(workbook, archive.path / workbook.name)
            if save_directory is None:
                save_directory = archive.path

        # The workbook declares the model's inputs and requirements; it binds no model.
        domain, _ = parse_xray_workbook(workbook)
        if monitor is not None:
            domain.configure(monitor=monitor)
        generator = np.random.default_rng(rng)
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
        if save_directory is None and not show:
            if optimize:
                session.optimize(rng=generator)
            session.evaluate_projections(rng=generator)
            return XRayStoredDataResult(domain, session, sample_data)

        from designoptpy.xray import create_xray_gui

        # An optimization replaces the initial projections, so an optimized run skips them.
        # The controller still draws their child seed, so the seeded result stays the same.
        controller = create_xray_gui(
            domain, session, show=False, rng=generator, initial_evaluation=not optimize
        )
        try:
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
        return XRayStoredDataResult(domain, session, sample_data, saved_directory)


if __name__ == "__main__":
    result = run(save_directory=Path.cwd() / "RESULTS" / "XRayStoredData", show=True)
    print(f"stored rows: {len(result.sample_data.design_samples)}")
    print(f"projections evaluated: {len(result.session.projections)}")
    print(f"saved to: {result.saved_directory}")
