# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can a quadratic penalty enforce exact agreement at a finite weight?

Inexact penalty decomposition (IPD) gives the system a target t for the
first response a = x. The second discipline computes b = t. Its cost
is (b - 3)^2. When t = x, the total cost is (x - 1)^2 + (x - 3)^2.
Its minimum is 2 at x = 2, as in the exact penalty lesson.

At fixed t, the first discipline minimizes (x - 1)^2 + w(t - x)^2.
Its solution is x = (1 + wt)/(1 + w). Substitute this in the master
objective. Minimization over t gives t = 2 + 1/(1 + 2w). At w = 1,
expect x = 5/3 and t = 7/3. Check run().history[0].mismatch. The gap
2/(1 + 2w) stays positive at any finite weight. Only the tolerance
makes it possible to stop.

Use --no-show for no windows or --no-save for no files. Use --static for
a still figure or --no-gif to keep the slider and skip the replay file.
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
    """Return one local design and a target consumed by the second discipline."""
    x = mdo.Design("x", 2.5, (0.0, 4.0), owner="first")
    a, b = mdo.Output("a", bounds=(0.0, 4.0)), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("first", lambda u: u, (x,), (a,)),
            mdo.Discipline("second", lambda u: u, (a,), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: (u - 1) ** 2, (a,), owner="first"),
            mdo.Term(lambda u: (u - 3) ** 2, (b,), owner="second"),
        ),
    )
    return model, {a: 2.5}


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Track the target error as the quadratic weight increases.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the figure and keep it open after return, respectively.
    animate, save_gifs : bool
        Add the exchange slider and save its replay, respectively.

    Returns
    -------
    CoordinationResult
        Verified candidate and exchange history.
    """
    return lesson.run(
        mdo.IPD(growth=12.0),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
