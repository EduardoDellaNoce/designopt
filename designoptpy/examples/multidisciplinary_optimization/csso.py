# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How far can a fitted model move the design before it loses accuracy?

Concurrent subspace optimization (CSSO) fits each discipline to coupled
analyses. The first local search keeps a = x + b/5 exact. The second keeps
b = z + a/2 + 0.03 a³ exact. A quadratic model can represent the first
equation exactly. It can miss the cubic term in the second.

The cost is (a - 1)² + (b - 1.5)². To make both squares vanish, use
x = 1 - 1.5/5 = 0.7 and z = 1.5 - 1/2 - 0.03 = 0.97.
Inspect run().history[0].metrics. Compare the predicted cost with the
verified cost. How much does the response error decrease on the next fit?

Try run(step=0.1) to change the training region. Use --no-show for no
windows, --no-save for no files, --static for a still or --no-gif to
keep the slider and skip the replay file.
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
    """Return a nonlinear feedback model and its starting responses."""
    x = mdo.Design("x", 0.0, bounds=(-1.0, 2.0), owner="first")
    z = mdo.Design("z", 0.0, bounds=(-1.0, 2.0), owner="second")
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        (x, z),
        (
            mdo.Discipline("first", lambda u: u[:, 0] + u[:, 1] / 5, (x, b), (a,)),
            mdo.Discipline(
                "second", lambda u: u[:, 0] + u[:, 1] / 2 + 0.03 * u[:, 1] ** 3, (z, a), (b,)
            ),
        ),
        objectives=(mdo.Term(lambda u: (u[:, 0] - 1) ** 2 + (u[:, 1] - 1.5) ** 2, (a, b)),),
    )
    return model, {a: 0.0, b: 0.0}


def run(
    *,
    step: float = 0.25,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare fitted and verified costs as the local models improve.

    Parameters
    ----------
    step : float
        Positive finite initial sample spacing.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and keep it open after return, respectively.
    animate, save_gifs : bool
        Add the sweep slider and save its replay, respectively.

    Returns
    -------
    mdo.CoordinationResult
        Verified design and recorded training and prediction evidence.
    """
    return lesson.run(
        mdo.CSSO(step=step),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
