# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can changing one discipline's optimizer change the cost of coordination?

Use the analytical target cascading (ATC) model from atc.py. The producer
prefers x = 1. The consumer prefers x = 3. At agreement the shared cost
is (x - 2) squared plus one. The system updates a single target with
conjugate gradients. The consumer keeps its default optimizer.

The producer uses pattern search. The initial mesh is one eighth of
the bound width of eight. Thus the first poll can move one unit.
The first subproblem adds a unit penalty around the initial target zero.
Its exact solution is 0.5. How many polls does it take to get there?

Compare run() with run(pattern_search=False). Inspect rows["producer"]
and history[0].decisions. Even if both runs need the same number of
coordination sweeps, the number of discipline evaluations can differ.

Use --no-show for no windows, --no-save for no files, --static for stills
or --no-gif to keep the slider and skip animation files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo
from designoptpy.point.methods.pattern_search import PatternSearchOptions

if TYPE_CHECKING or __package__:
    from . import _coordination as lesson
    from .atc import problem
else:
    import _coordination as lesson
    from atc import problem


def run(
    *,
    pattern_search: bool = True,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Inspect work when the producer changes its optimizer.

    Parameters
    ----------
    pattern_search : bool
        Select pattern search for the producer. False keeps its default optimizer.
    results_folder : str, Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and retain it after return, respectively.
    animate, save_gifs : bool
        Enable the interactive slider and save the replay, respectively.

    Returns
    -------
    CoordinationResult
        System checks, local solver decisions and work counts.
    """
    producer = mdo.SubproblemSolver("pattern-search", PatternSearchOptions(initial_mesh_size=0.125))
    controls = mdo.CoordinationOptions(
        system_solver=mdo.SubproblemSolver("conjugate-gradient"),
        discipline_solvers={"producer": producer} if pattern_search else {},
    )
    return lesson.run(
        mdo.ATC(),
        *problem(),
        coordination_options=controls,
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
