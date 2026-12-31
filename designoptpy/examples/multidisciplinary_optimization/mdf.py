# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How much work can one objective value require?

The multidisciplinary feasible (MDF) architecture gives the optimizer only x.
Each evaluation solves a = x + b/5 and b = x + a/2 together. One trial can
therefore require many discipline calls. The coupled model in _feedback.py
has its minimum cost 13 at x = 3, subject to b >= 5.

Inspect run().history[0].analysis to see the sweeps for the first evaluation.
Try run(method="jacobi"). Both models then use the preceding sweep's values.
Compare discipline rows and the final design with the Gauss-Seidel run.
The number of solver evaluations includes probes between accepted steps.

Running this file saves the console, Results.json, the evaluation history plot
and the first analysis plot. Use --no-show for no windows, --no-save for no
files, --static for stills or --no-gif to keep sliders without replay files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def run(
    *,
    method: Literal["gauss-seidel", "jacobi"] = "gauss-seidel",
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.MdoResult:
    """Minimize the coupled cost and inspect one inner analysis.

    Parameters
    ----------
    method : {"gauss-seidel", "jacobi"}
        Coupling iteration used at each trial.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plots and keep them open after return, respectively.
    animate, save_gifs : bool
        Add sliders and save their replays, respectively.

    Returns
    -------
    MdoResult
        Optimization result with the analyses at evaluated designs.
    """
    model, a, b = _feedback.problem()
    architecture = mdo.MDF(analysis=mdo.AnalysisOptions(method=method))
    with _feedback.run_folder("mdf", results_folder) as folder:
        result = mdo.solve(model, architecture, initial_couplings={a: 4.0, b: 5.0})
        explain_steps(result)
        _feedback.check_solution(result)
        if folder is not None:
            mdo.write_results(folder, result)

    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_coupling_progress, plot_mdo_progress
        from designoptpy.point.plotting import plot_session

        with plot_session(
            folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
        ) as record:
            if result.history:
                record("progress", plot_mdo_progress(result, animate=animate))
                first = result.history[0].analysis
                if first is not None:
                    record("first_analysis", plot_coupling_progress(first, animate=animate))
    return result


def explain_steps(result: mdo.MdoResult) -> None:
    """Show one equilibrium calculation and the work done over all evaluations."""
    if result.history:
        trial = result.history[0]
        if trial.analysis is not None:
            x, a, b = trial.values[0]
            print(f"First design x = {x:g}    Analysis sweeps {trial.analysis.sweeps[0]}")
            print(f"Responses a = {a:.8g}, b = {b:.8g}")
            print(f"Cost from these responses {x**2 + (a / 2) ** 2:.8g}")
            print("Recorded cost", trial.objectives[0])
    print("Model evaluations", result.n_evaluations, "Discipline rows", dict(result.rows))


if __name__ == "__main__":
    cli = _feedback.parser(__doc__)
    cli.add_argument("--method", choices=("gauss-seidel", "jacobi"), default="gauss-seidel")
    args = cli.parse_args()
    run(
        method=args.method,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
