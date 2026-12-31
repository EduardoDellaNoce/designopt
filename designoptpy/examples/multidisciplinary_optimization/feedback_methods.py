# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can the feedback equations have a solution when the iteration diverges?

At x = 3 a discipline returns x - 2y. Its response must equal y, so y = 1.
The ordinary iteration doubles the error and reverses its sign each sweep.
From zero, it gives 3 and then -3. A weight of one third cancels the error.
Vector Aitken relaxation estimates this weight from the first two updates.

Anderson mixing and Broyden's method also learn from earlier evaluations.
Newton instead uses the derivative of y - (x - 2y), which is 3. Compare
the number of discipline rows for a declared derivative and a numerical one.
A Newton sweep can cost more than a sweep of fixed-point iteration.

Try run(gain=0.5) for weaker feedback. The solution becomes 3/(1 + gain).
Use --no-save for no files, --no-show for no windows, --static for stills
or --no-gif to keep the sliders and skip animation export.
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
    gain: float = 2.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> dict[str, mdo.AnalysisResult]:
    """Compare feedback methods from the same initial value.

    Parameters
    ----------
    gain : float
        Feedback magnitude from zero through three.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plots and retain them after return, respectively.
    animate, save_gifs : bool
        Enable the interactive slider and save the replay, respectively.

    Returns
    -------
    dict of str to AnalysisResult
        Checked results, including the last candidate for a failed iteration.

    Raises
    ------
    ValueError
        The gain is outside the lesson range.
    """
    if not 0 <= gain <= 3:
        raise ValueError("Choose a gain between zero and three.")
    x, y = mdo.Design("x", 3), mdo.Output("y")
    discipline = mdo.Discipline(
        "loop",
        lambda u: u[:, 0] - gain * u[:, 1],
        (x, y),
        (y,),
        jacobian=lambda u: np.array([[1.0, -gain]]),
    )
    problem = mdo.Problem((x,), (discipline,))
    cases = {
        "plain": mdo.AnalysisOptions(method="jacobi", max_sweeps=8),
        "adaptive": mdo.AnalysisOptions(method="jacobi", adaptive_relaxation=True, max_sweeps=8),
        "anderson": mdo.AnalysisOptions(method="anderson", max_sweeps=8),
        "broyden": mdo.AnalysisOptions(method="broyden", max_sweeps=8),
        "newton": mdo.AnalysisOptions(method="newton", max_sweeps=8),
        "analytical": mdo.AnalysisOptions(
            method="newton", differentiation="analytical", max_sweeps=8
        ),
    }
    runs = {}
    with _feedback.run_folder("feedback_methods", results_folder) as folder:
        print("Exact equilibrium", 3 / (1 + gain))
        for name, options in cases.items():
            run_result = mdo.analyze(problem, [3.0], initial_couplings={y: 0}, options=options)
            runs[name] = run_result
            print(name, "Converged", run_result.converged[0], "Value", run_result.outputs[y][0, 0])
            print("Sweeps", run_result.sweeps[0], "Discipline rows", run_result.rows["loop"])
            if folder is not None:
                (folder / name).mkdir()
                mdo.write_results(folder / name, run_result)

    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_coupling_progress, plot_session

        with plot_session(
            folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
        ) as record:
            for name in ("plain", "anderson"):
                record(name, plot_coupling_progress(runs[name], animate=animate))
    return runs


if __name__ == "__main__":
    cli = _feedback.parser(__doc__)
    cli.add_argument("--gain", type=float, default=2.0, help="feedback magnitude")
    args = cli.parse_args()
    run(
        gain=args.gain,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
