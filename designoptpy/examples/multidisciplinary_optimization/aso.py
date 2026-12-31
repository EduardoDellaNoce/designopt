# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Why does the local optimum move when the outer design changes?

Asymmetric subspace optimization (ASO) embeds the second optimization in
the coupled analysis. The first model gives a = x + b/4. The second model
gives b = z. Its optimizer minimizes (a - 2)^2 + b^2 at fixed a under
b >= a/2. For positive a, it selects b = a/2.

Start at x = 7/8. The two equations give a = 8x/7 and z = b = 4x/7.
At this design, a = 1 and b = 1/2. If z stayed fixed, the cost slope
would be -2. Instead, the local optimum moves by 4/7 per unit x. The
full slope is 2(a - 2)(8/7) + 2b(4/7) = -12/7.

Inspect run().history[0].metrics["local_derivative"] and ["gradient"].
The gradient plot shows the full slope. The local derivative stays at 4/7.
Predict how many feedback sweeps the second trial will need. At the
minimum the slope vanishes, giving x = 1.4, z = 0.8 and cost = 0.8.

Run with --no-show for no windows or --no-save for no files.
Use --static for stills or --no-gif to keep the slider and skip animation files.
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
    """Construct two coupled models with a binding local constraint."""
    x = mdo.Design("x", 7 / 8, bounds=(0.25, 4.0))
    z = mdo.Design("z", 1.0, bounds=(-4.0, 4.0), owner="second")
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        (x, z),
        (
            mdo.Discipline("first", lambda u: u[:, 0] + u[:, 1] / 4, (x, b), (a,)),
            mdo.Discipline("second", lambda u: u[:, 0], (z,), (b,)),
        ),
        objectives=(mdo.Term(lambda u: (u[:, 0] - 2) ** 2 + u[:, 1] ** 2, (a, b)),),
        inequalities=(mdo.Term(lambda u: u[:, 0] / 2 - u[:, 1], (a, b), owner="second"),),
    )
    return model, {b: 0.0}


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare the computed first sensitivity and gradient with the hand calculation.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and retain it after return, respectively.
    animate, save_gifs : bool
        Enable playback and save the animation, respectively.

    Returns
    -------
    mdo.CoordinationResult
        System designs and sensitivities at each linearization.
    """
    result = lesson.run(
        mdo.ASO(embedded="second"),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )
    if result.history:
        metrics = result.history[0].metrics
        print("First local derivative", metrics["local_derivative"], "expected", 4 / 7)
        print("First cost slope", metrics["gradient"], "expected", -12 / 7)
    return result


if __name__ == "__main__":
    lesson.main(run, __doc__)
