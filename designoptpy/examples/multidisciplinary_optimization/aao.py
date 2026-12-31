# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can all the governing equations hold while the disciplines disagree?

All-at-once (AAO) adds two independent targets to the four variables
in sand.py. The first discipline reads target b. The second reads
target a. Two additional equalities impose agreement with the responses.

Consider [x, a, b, s, target a, target b] = [3, 4, 4, 4, 2, 5].
The state equation gives 4² = 4(3 + 5/5). The output equals the state.
The second discipline gives b = 3 + 2/2 = 4. All three equations hold.
Yet the targets differ from the responses by [-2, 1], and b falls below 5.

Inspect inconsistent_trial() before running the optimization. Its trial
is independent of the recorded solve, which starts with matching targets.
Compare the two error groups in the replay. The solution in _states.py
requires x = 3, a = s = 4, b = 5 and both target errors zero.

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


def inconsistent_trial() -> mdo.Observation:
    """Test the hand calculation without starting the solver."""
    model, start = _states.problem()
    form = mdo.formulate(model, mdo.AAO(), initial_couplings=start)
    return form.evaluate([3.0, 4.0, 4.0, 4.0, 2.0, 5.0])


def run(
    *,
    initial_state: float = 3.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.MdoResult:
    """Optimize the design, responses, state and independent targets.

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
    with _feedback.run_folder("aao", results_folder) as folder:
        trial = inconsistent_trial()
        print("Separate example with targets [2, 5]")
        print("Governing residuals", trial.governing[0], "Target errors", trial.consistency[0])
        print("Optimization with initial targets [4, 5]")
        result = mdo.solve(model, mdo.AAO(), initial_couplings=start)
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
