# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can two successful local solves violate a requirement after coordination?

Multidisciplinary design optimization of independent subspaces (MDOIS)
minimizes x and z separately. The responses are a = x + b/4 and b = z + a/4.
Both must reach at least 4/3. At equilibrium x + z = 3(a + b)/4,
so the total cost is at least 2. Equality holds at x = z = 1.

Start at zero. Each optimizer sees zero incoming response and chooses 4/3.
Both updated responses reach 16/9. In the second round each optimizer
therefore chooses 4/3 - (16/9)/4 = 8/9. After the new analysis both
responses are only 32/27. The local requirements now fail by 4/27.

Compare the incoming values in run().history[1].metrics["incoming"] with
that step's outputs and violation. Try run(relaxation=0.75). Use the
symmetry of the two equations to explain the change.

Use --no-show to run without windows or --no-save to skip file output.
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
    """Build the symmetric coupled design and its zero starting responses."""
    x = mdo.Design("x", 0.0, bounds=(0.0, 2.0), owner="first")
    z = mdo.Design("z", 0.0, bounds=(0.0, 2.0), owner="second")
    a, b = mdo.Output("a"), mdo.Output("b")
    model = mdo.Problem(
        (x, z),
        (
            mdo.Discipline("first", lambda u: u[:, 0] + u[:, 1] / 4, (x, b), (a,)),
            mdo.Discipline("second", lambda u: u[:, 0] + u[:, 1] / 4, (z, a), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: u, (x,), owner="first"),
            mdo.Term(lambda u: u, (z,), owner="second"),
        ),
        inequalities=(
            mdo.Term(lambda u: 4 / 3 - u, (a,), owner="first"),
            mdo.Term(lambda u: 4 / 3 - u, (b,), owner="second"),
        ),
    )
    return model, {a: 0.0, b: 0.0}


def run(
    *,
    relaxation: float = 1.0,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Inspect how the coordinator reacts to changed incoming values.

    Parameters
    ----------
    relaxation : float
        Fraction of the proposed design step in (0, 1].
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and retain it after return, respectively.
    animate, save_gifs : bool
        Enable the interactive slider and save the replay, respectively.

    Returns
    -------
    CoordinationResult
        The checked design and the local decisions behind each update.
    """
    return lesson.run(
        mdo.MDOIS(relaxation=relaxation),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
