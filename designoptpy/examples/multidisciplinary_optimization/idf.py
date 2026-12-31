# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How can the optimizer see a cost below the exact minimum?

The individual discipline feasible (IDF) architecture lets the optimizer
choose x and two targets. At x = 3 and targets (2, 0), the first discipline
computes a = 3 + 0/5 = 3. The second uses the target 2 for a, so b = 4.
Each model solves its own equation. Their outputs disagree with the targets.

The cost uses the computed a and gives 11.25. It beats the exact minimum 13
in _feedback.py, but b violates b >= 5 and both consistency equations fail.
Check the signed differences in run().history[0].consistency. Then try
run(consistent_start=True) to start at the same x with targets (4, 5).

The solver can perturb one target to estimate a derivative. A probe can
break agreement even after a consistent trial. Compare the marked trials
in the cost plot with the scaled error in the consistency plot. Check
point_result.history for the solver's own iteration endpoints.

Running this file saves the console, Results.json and progress and consistency
plots. Use --no-show for no windows, --no-save for no files, --static for stills
or --no-gif to keep sliders without replay files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def run(
    *,
    consistent_start: bool = False,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.MdoResult:
    """Optimize from one of two target pairs at the same starting design.

    Parameters
    ----------
    consistent_start : bool
        True uses the equilibrium targets at x = 3.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plots and keep them open after return, respectively.
    animate, save_gifs : bool
        Add sliders and save their replays, respectively.

    Returns
    -------
    MdoResult
        Optimization result with computed responses and target discrepancies.
    """
    model, a, b = _feedback.problem(initial_x=3.0)
    targets = {a: 4.0, b: 5.0} if consistent_start else {a: 2.0, b: 0.0}
    with _feedback.run_folder("idf", results_folder) as folder:
        result = mdo.solve(model, mdo.IDF(), initial_couplings=targets)
        explain_steps(result)
        _feedback.check_solution(result)
        if folder is not None:
            mdo.write_results(folder, result)

    if result.history and (folder is not None or show_figures or keep_figures):
        from designoptpy.mdo.plotting import plot_consistency_progress, plot_mdo_progress
        from designoptpy.point.plotting import plot_session

        with plot_session(
            folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
        ) as record:
            record("progress", plot_mdo_progress(result, animate=animate))
            record("consistency", plot_consistency_progress(result, animate=animate))
    return result


def explain_steps(result: mdo.MdoResult) -> None:
    """Trace the targets and computed responses in the first recorded trial."""
    if not result.history:
        return
    first = result.history[0]
    x, target_a, target_b = first.packed[0]
    print(f"At x = {x:g}, targets a = {target_a:g}, b = {target_b:g}.")
    print(f"First expects x + target_b/5 = {x + target_b / 5:g}.")
    print(f"Second expects x + target_a/2 = {x + target_a / 2:g}.")
    print("Computed responses", first.values[0, 1:], "Cost", first.objectives[0])
    print("Target minus response", first.consistency[0], "5 - b", first.inequalities[0, 0])


if __name__ == "__main__":
    cli = _feedback.parser(__doc__)
    cli.add_argument("--consistent-start", action="store_true", help="use equilibrium targets")
    args = cli.parse_args()
    run(
        consistent_start=args.consistent_start,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
