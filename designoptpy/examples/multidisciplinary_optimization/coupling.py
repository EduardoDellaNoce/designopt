# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does solving each discipline once leave a mismatch?

Hold x at 3. A Gauss-Seidel sweep updates a = x + b/5 and then b = x + a/2.
The second equation holds. The first discipline read the old b. Does its output
still satisfy the first equation at the new b? Predict the first mismatch
from a starting b of zero. Compare it with the first record in run().history.

Substituting a into the second equation gives the update b_new = 1.5x + b/10.
The error in b thus shrinks by a factor of ten per sweep in exact arithmetic.
Try run(max_sweeps=2). Inspect the residual before trusting the last pair.

Run this file to save the console, Results.json and the coupling plot.
Use --no-show for no windows, --no-save for no files, --static for a still
or --no-gif to keep the slider and skip the replay file.

From the saved run folder, replay the sweeps without calling either model::

    from designoptpy.mdo import read_results
    from designoptpy.mdo.plotting import plot_coupling_progress
    from designoptpy.point.plotting import plot_session

    saved = read_results("Results.json")
    with plot_session() as record:
        record("replay", plot_coupling_progress(saved, component=1, animate=True))
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def run(
    *,
    max_sweeps: int = 100,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.AnalysisResult:
    """Analyze the fixed design and explain the first recorded sweep.

    Parameters
    ----------
    max_sweeps : int
        Positive sweep limit.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and keep it open after return, respectively.
    animate, save_gifs : bool
        Add the sweep slider and save its replay, respectively.

    Returns
    -------
    AnalysisResult
        The final response pair and sweep history, also on a budget stop.
    """
    model, a, b = _feedback.problem()
    options = mdo.AnalysisOptions(max_sweeps=max_sweeps, tolerance=1e-13)
    with _feedback.run_folder("coupling", results_folder) as folder:
        result = mdo.analyze(
            model, np.array([[3.0]]), initial_couplings={a: 0.0, b: 0.0}, options=options
        )
        explain_steps(result)
        check_solution(result)
        if folder is not None:
            mdo.write_results(folder, result)

    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_coupling_progress
        from designoptpy.point.plotting import plot_session

        with plot_session(
            folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
        ) as record:
            record("coupling", plot_coupling_progress(result, component=1, animate=animate))
    return result


def explain_steps(result: mdo.AnalysisResult) -> None:
    """Reconstruct the first sweep from its incoming value and compare both equations."""
    first = result.history[0]
    incoming_b = first.incoming[0, 1]
    a, b = first.outgoing[0]
    required_a = 3.0 + 0.2 * b
    print(f"Starting b = {incoming_b:g} gives a = {a:g}, then b = {b:g}.")
    print(f"New b requires a = {required_a:g}. Predicted mismatch {a - required_a:g}.")
    print("Recorded residuals for a and b", first.residuals[0])


def check_solution(result: mdo.AnalysisResult) -> None:
    """Compare the last candidate with the exact equilibrium, including on early stops."""
    print("Sweeps", result.sweeps[0], "Converged", result.converged[0])
    print("Last scaled error", result.scaled_error[0], "Tolerance", result.options.tolerance)
    print("Difference from the equilibrium [4, 5]", result.values[0, 1:] - [4.0, 5.0])


if __name__ == "__main__":
    cli = _feedback.parser(__doc__)
    cli.add_argument("--max-sweeps", type=int, default=100, help="positive sweep limit")
    args = cli.parse_args()
    run(
        max_sweeps=args.max_sweeps,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
