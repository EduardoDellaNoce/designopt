# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How does a local feasibility solve affect another discipline?

Enhanced collaborative optimization (ECO) gives each discipline a copy of x.
The first discipline must supply a = x + u >= 1.5. The second must supply
b = x + v >= 2.5. Both local adjustments lie between 0 and 0.5.
At x = 0, even the largest adjustments leave shortfalls of 1 and 2.
The first feasibility solves therefore need elastic variables of 1 and 2.

As x increases, both shortfalls initially decrease with slope -1. The first
discipline uses the second discipline's slope to predict its requirement
x >= 2. Both disciplines then prefer x = 2, the closest admissible value to
the unconstrained minimum x = 1. The exact minimum cost is (2 - 1)**2 = 1.

Inspect run().history[0].decisions for the two linear models and proposals.
Try a small elastic_weight. The first discipline can then prefer to pay
for a predicted violation, so the two preferred values of x can differ.

Run this file to save the result and replay. Use --no-save for no files,
--no-show for no windows, --static for a still or --no-gif to skip the animation file.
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
    """Build two adjustable responses to one shared design variable."""
    x = mdo.Design("x", 0.0, bounds=(0, 4))
    u = mdo.Design("u", 0.0, bounds=(0, 0.5), owner="first")
    v = mdo.Design("v", 0.0, bounds=(0, 0.5), owner="second")
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        designs=(x, u, v),
        disciplines=(
            mdo.Discipline("first", lambda z: z.sum(axis=1), (x, u), (a,)),
            mdo.Discipline("second", lambda z: z.sum(axis=1), (x, v), (b,)),
        ),
        objectives=(mdo.Term(lambda z: (z[:, 0] - 1) ** 2, (x,)),),
        inequalities=(
            mdo.Term(lambda z: 1.5 - z[:, 0], (a,), owner="first"),
            mdo.Term(lambda z: 2.5 - z[:, 0], (b,), owner="second"),
        ),
    )
    return model, {a: 0.0, b: 0.0}


def run(
    *,
    elastic_weight: float = 10.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare initial local shortfalls with the final shared decision.

    Parameters
    ----------
    elastic_weight : float
        Positive finite cost per unit of predicted peer violation.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and keep it open after return, respectively.
    animate, save_gifs : bool
        Add the iteration slider and save its replay, respectively.

    Returns
    -------
    CoordinationResult
        Verified design and local decision records for each exchange.
    """
    return lesson.run(
        mdo.ECO(elastic_weight=elastic_weight),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
