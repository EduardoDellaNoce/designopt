# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does an exact penalty still leave different copies at the first sweep?

Exact penalty decomposition (EPD) gives each discipline a copy of x.
The costs are (x - 1)^2 and (x - 3)^2. Their sum is 2(x - 2)^2 + 2.
By symmetry, the system chooses 2. The two local costs pull in opposite
directions. The exact penalty weight 3 exceeds the opposing slopes of 2.

For a copy error d, the elastic variables obey t - s = d. The local
penalty is 3(s + t) - 0.16 log(st) at the first sweep. The first copy
is 1.9. Try s = 2/15 and t = 1/30. Their difference gives d = -0.1.
The force 3 - 0.16/s = 1.8 balances the first cost slope 2(1.9 - 1).
The barrier keeps both variables positive. Inspect shared_copies in
run().history[0].metrics and watch the gap shrink as the barrier falls.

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
    """Return two independent preferences for the same shared design."""
    x = mdo.Design("x", 2.5, (0.0, 4.0))
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        (x,),
        (
            mdo.Discipline("first", lambda u: u, (x,), (a,)),
            mdo.Discipline("second", lambda u: u, (x,), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: (u - 1) ** 2, (a,), owner="first"),
            mdo.Term(lambda u: (u - 3) ** 2, (b,), owner="second"),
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
    """Compare the elastic variables as the barrier decreases.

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
        mdo.EPD(weight=3.0, barrier=0.16),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
