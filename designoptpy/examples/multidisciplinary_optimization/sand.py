# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can a trial meet its performance requirement while violating the equations?

Simultaneous analysis and design (SAND) lets the optimizer choose
[x, a, b, s]. The disciplines read the same a and b that they return.
The solver enforces the three governing equations from _states.py.
The first trial [4, 4, 5, 3] meets b >= 5. But the trial state gives
s² = 9 where 4(x + b/5) = 20. The signed difference is -11.

Compare run().history[0].governing with the largest scaled error in
the equation plot. The state residual uses a scale of 4, so the first
error is 11/4. Try run(initial_state=4). Which equation now holds?
The minimum is still x = 3, a = s = 4, b = 5, cost = 13.

This script saves the console, Results.json and equation and work plots.
Use --no-show for no windows, --no-save for no files, --static for stills
or --no-gif to keep the sliders and skip replay files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback, _states
else:
    import _feedback
    import _states


def run(
    *,
    initial_state: float = 3.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.MdoResult:
    """Optimize the design, responses and internal state together.

    Parameters
    ----------
    initial_state : float
        Initial s in [0, 10].
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plots and keep them open after return, respectively.
    animate, save_gifs : bool
        Add sliders and save their replays, respectively.

    Returns
    -------
    MdoResult
        Optimization result with the recorded equation checks.
    """
    model, start = _states.problem(initial_state)
    with _feedback.run_folder("sand", results_folder) as folder:
        result = mdo.solve(model, mdo.SAND(), initial_couplings=start)
        if result.history:
            first = result.history[0]
            print("Initial [x, a, b, s]", first.packed[0])
            print("Raw residuals", first.governing[0], "Scaled", first.scaled_governing[0])
        _states.check_solution(result)
        if folder is not None:
            mdo.write_results(folder, result)

    _states.plot(
        result, folder, show=show_figures, keep=keep_figures, animate=animate, save_gifs=save_gifs
    )
    return result


if __name__ == "__main__":
    cli = _feedback.parser(__doc__)
    cli.add_argument("--initial-state", type=float, default=3.0, help="initial state in [0, 10]")
    args = cli.parse_args()
    run(
        initial_state=args.initial_state,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
