# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can the better fitting model still require a smaller sampling step?

Concurrent subspace optimization (CSSO) fits the volume of a cube, y = x³.
The system minimizes (y - 1)² for x between zero and two. The exact minimum
cost is zero at x = 1. This one-discipline example isolates model selection.

The first sample uses x = 0.5 and displacements of ±0.25. An affine model
and a quadratic model compete on withheld rows at 0.5 ± 1/12. The quadratic
interpolates all three training points. Its error at x is the absolute
product |(x - 0.25)(x - 0.5)(x - 0.75)|. Predict its maximum validation
error before reading the first recorded decision.

The local optimizer supplies one more exact row for a second fit. Compare
the predicted and verified system costs. If the response prediction misses
tolerance, the next sampling step is one quarter as large. Try run(contraction=0.5)
and compare the number of exact evaluations before accepting a design.

Use --no-show for no windows or --no-save for no files. Use --static for
still figures or --no-gif to keep the slider and skip animation export.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def problem() -> mdo.Problem:
    """Build the volume response and squared target error."""
    x = mdo.Design("side", 0.5, bounds=(0, 2))
    y = mdo.Output("volume")
    return mdo.Problem(
        (x,),
        (mdo.Discipline("cube", lambda u: u**3, (x,), (y,)),),
        objectives=(mdo.Term(lambda u: (u - 1) ** 2, (y,)),),
    )


def run(
    *,
    contraction: float = 0.25,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare two models on withheld rows and verify each proposed volume.

    Parameters
    ----------
    contraction : float
        Factor in (0, 1) for the next step after an inaccurate prediction.
    results_folder : str, Path or None
        Parent of the run directory. None disables file output.
    show_figures, keep_figures : bool
        Show the plots and retain them after return, respectively.
    animate, save_gifs : bool
        Enable playback and export animations, respectively.

    Returns
    -------
    mdo.CoordinationResult
        Verified designs and the local and system validation decisions.
    """
    options = mdo.SurrogateOptions(alternatives=(mdo.fit_quadratic,), contraction=contraction)
    method = mdo.CSSO(fitter=mdo.fit_linear, surrogate=options)
    with _feedback.run_folder("refinement", results_folder) as folder:
        result = mdo.solve(problem(), method)
        print("Status", result.status, "Success", result.success, "Rows", dict(result.rows))
        for step in result.history:
            print("Sweep", step.number, "Sampling step", step.metrics["step"])
            for decision in step.decisions:
                if decision.label == "validation:cube":
                    print("Affine and quadratic errors", decision.metrics["validation_errors"])
                    print("Selected index", int(decision.metrics["selected_fitter"]))
            print(
                "Predicted cost", step.metrics["predicted_cost"], "Verified", step.objective_value
            )
        print("Design", result.design, "Cost", result.objective_value)
        if folder is not None:
            mdo.write_results(folder, result)

    if result.history and (folder is not None or show_figures or keep_figures):
        from designoptpy.mdo.plotting import plot_coordination_progress, plot_session

        with plot_session(
            folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
        ) as record:
            record("cost", plot_coordination_progress(result, animate=animate))
            record("spacing", plot_coordination_progress(result, metric="step"))

    return result


if __name__ == "__main__":
    args = _feedback.parser(__doc__).parse_args()
    run(
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
