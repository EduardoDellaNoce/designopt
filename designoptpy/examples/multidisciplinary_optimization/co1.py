# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which copies disagree with the proposed design?

Collaborative optimization (CO1) gives each discipline its own copy of x.
The first discipline must deliver a = x >= 1. The second must deliver
b = 2x <= 6. The system minimizes (x - 2)^2.

Start at x = -1. The first discipline minimizes (u + 1)^2 subject to
u >= 1. Its nearest feasible copy is u = 1. The second can keep u = -1.
Predict both signed differences before inspecting run().history[0].mismatch.
They are [2, 0]. The system checks each difference separately.

At any x in [1, 3], the two local copies can both equal x. The cost then
selects x = 2. Compare the same model with co2.py.

Run with --no-show for no windows or --no-save for no files.
Use --static for a still or --no-gif to keep the slider without exporting it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _coordination as lesson
else:
    import _coordination as lesson


def problem() -> tuple[mdo.Problem, dict[mdo.Output, float]]:
    """Return two disciplines that restrict a shared design to the interval [1, 3]."""
    x = mdo.Design("x", -1.0, bounds=(-2.0, 4.0))
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        designs=(x,),
        disciplines=(
            mdo.Discipline("first", lambda u: u, inputs=(x,), outputs=(a,)),
            mdo.Discipline("second", lambda u: 2 * u, inputs=(x,), outputs=(b,)),
        ),
        objectives=(mdo.Term(lambda u: (u - 2) ** 2, inputs=(x,)),),
        inequalities=(
            mdo.Term(lambda u: 1 - u, inputs=(a,), owner="first"),
            mdo.Term(lambda u: u - 6, inputs=(b,), owner="second"),
        ),
    )
    return model, {}


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare the proposed design with the two feasible copies.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and keep it open after return, respectively.
    animate, save_gifs : bool
        Enable a slider and export the replay, respectively.

    Returns
    -------
    mdo.CoordinationResult
        System trial history, local projections and verification.
    """
    return lesson.run(
        mdo.CO1(),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
