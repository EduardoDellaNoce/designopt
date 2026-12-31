# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""What does a fitted discipline optimum mean?

Bi-level integrated system synthesis 2000 (BLISS-2000) samples solutions
of local problems. The first discipline minimizes a positive multiple of
a = x + u² subject to u >= 1. Its optimal response is x + 1. At x = 1,
the initial u = 1.75 gives 4.0625. Which value should the fitter receive?

The second discipline minimizes a positive multiple of b = target_a + v²
subject to v >= 1. The fitted system search enforces target_a = x + 1.
At agreement, the cost is (x - 2)² + x + 2 = (x - 1.5)² + 3.75.
The exact design is (1.5, 1, 1). Changing a single positive weight scales
a local objective without changing its minimizer in this example.

The first system search can move x from 1 to 1.25. Its cost should
therefore be 3.8125. Try run(radius=1.0) to reach x = 1.5 in one move.

Find "fit:first" in run().history[0].decisions. Its first response should
be 2. Compare predicted_outputs with verified_outputs after the system
search. The latter come from new local solves at the selected parameters.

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
    """Return two constrained local optima and an initial target for their connection."""
    x = mdo.Design("x", 1.0, bounds=(0.0, 3.0))
    u = mdo.Design("u", 1.75, bounds=(0.0, 2.0), owner="first")
    v = mdo.Design("v", 1.5, bounds=(0.0, 2.0), owner="second")
    a = mdo.Output("a", bounds=(0.0, 5.0))
    b = mdo.Output("b")
    model = mdo.Problem(
        designs=(x, u, v),
        disciplines=(
            mdo.Discipline("first", lambda p: p[:, 0] + p[:, 1] ** 2, inputs=(x, u), outputs=(a,)),
            mdo.Discipline("second", lambda p: p[:, 0] + p[:, 1] ** 2, inputs=(a, v), outputs=(b,)),
        ),
        objectives=(mdo.Term(lambda p: (p[:, 0] - 2) ** 2 + p[:, 1], inputs=(x, b)),),
        inequalities=(
            mdo.Term(lambda p: 1 - p, inputs=(u,), owner="first"),
            mdo.Term(lambda p: 1 - p, inputs=(v,), owner="second"),
        ),
    )
    return model, {a: 2.0}


def run(
    *,
    radius: float = 0.25,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare fitted responses with the exact local optima.

    Parameters
    ----------
    radius : float
        Positive initial move limit for the shared design and target.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and keep it open after return, respectively.
    animate, save_gifs : bool
        Enable a slider and export the replay, respectively.

    Returns
    -------
    mdo.CoordinationResult
        Sampled local optima, fitted responses and verification.
    """
    return lesson.run(
        mdo.BLISS2000(radius=radius),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
