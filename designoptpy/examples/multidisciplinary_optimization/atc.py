# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does a consumer tell a producer what it needs?

Analytical target cascading (ATC) uses a common target and a separate
copy at each discipline. The producer chooses x and supplies a = x.
The consumer takes a copy of a and returns b equal to that copy.
They minimize (a - 1)^2/2 and (b - 3)^2/2 respectively. With agreement,
the total cost equals (x - 2)^2 + 1. Its minimum is 1 at x = 2.

Predict the first coordination sweep. The target starts at zero.
With unit penalty and zero multipliers, each discipline minimizes its own
cost plus half its squared distance to zero. This gives copies 0.5 and 1.5.
The system sets the next target to their mean, 1. Their signed differences
from it are -0.5 and 0.5. These become the first two multipliers.

Inspect run().history[0].mismatch and run().history[0].metrics["multipliers"].
The multipliers let both disciplines agree without a large quadratic penalty.
Compare the original cost with the remaining error before accepting a design.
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
    """Return two conflicting local preferences and the initial exchange target."""
    x = mdo.Design("x", 0.0, bounds=(-4.0, 4.0), owner="producer")
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        designs=(x,),
        disciplines=(
            mdo.Discipline("producer", lambda u: u, (x,), (a,)),
            mdo.Discipline("consumer", lambda u: u, (a,), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: (u - 1) ** 2 / 2, (a,), owner="producer"),
            mdo.Term(lambda u: (u - 3) ** 2 / 2, (b,), owner="consumer"),
        ),
    )
    return model, {a: 0.0}


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Coordinate the preferred responses and inspect the target updates.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and retain it after return, respectively.
    animate, save_gifs : bool
        Enable interactive playback and save the replay, respectively.

    Returns
    -------
    CoordinationResult
        Verified design and target exchanges.
    """
    return lesson.run(
        mdo.ATC(),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
