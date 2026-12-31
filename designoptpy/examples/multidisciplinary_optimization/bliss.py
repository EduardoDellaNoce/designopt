# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can the local optima reverse the preferred shared step?

Bilevel integrated system synthesis (BLISS) first optimizes local designs
u and v at fixed shared design t. The disciplines compute a = t + u
and b = a/2 + v. The cost a/2 + b - 2t simplifies to u + v - t.

Increasing t reduces cost if the local designs stay fixed. But the requirements
a >= 3t and b >= (a+t)/2 imply u >= 2t and v >= t/2. Their optimal values
give cost 1.5t. The best feasible design is therefore t = u = v = 0.

Compare shared_gradient with optimized_gradient in the first exchange.
With a move limit of one, u can decrease by at most one. Its sensitivity
du*/dt = 2 limits the initial decrease in t to one half. Predict the first
design before inspecting run().history[0].design. Try run(move_limit=0.5)
and compare the number of linearizations.

Use --no-show for no windows, --no-save for no files, --static for a still
or --no-gif to keep the slider and skip the replay file.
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
    """Build two local linear problems linked by a response and a shared design."""
    t = mdo.Design("t", 1.5, (0.0, 2.0))
    u = mdo.Design("u", 3.0, (-1.0, 5.0), owner="first")
    v = mdo.Design("v", 0.75, (-1.0, 2.0), owner="second")
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        (t, u, v),
        (
            mdo.Discipline("first", lambda z: z[:, 0] + z[:, 1], (t, u), (a,)),
            mdo.Discipline("second", lambda z: z[:, 0] / 2 + z[:, 1], (a, v), (b,)),
        ),
        objectives=(mdo.Term(lambda z: z[:, 0] / 2 + z[:, 1] - 2 * z[:, 2], (a, b, t)),),
        inequalities=(
            mdo.Term(lambda z: 3 * z[:, 0] - z[:, 1], (t, a), owner="first"),
            mdo.Term(lambda z: (z[:, 0] + z[:, 1]) / 2 - z[:, 2], (a, t, b), owner="second"),
        ),
    )
    return model, {a: 4.5}


def run(
    *,
    move_limit: float = 1.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare the shared slope before and after the local optimizations.

    Parameters
    ----------
    move_limit : float
        Positive finite maximum absolute step per variable.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and keep it open after return, respectively.
    animate, save_gifs : bool
        Add the iteration slider and save the replay, respectively.

    Returns
    -------
    CoordinationResult
        Checked design, work counts and linear predictions.
    """
    return lesson.run(
        mdo.BLISS(move_limit=move_limit),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
