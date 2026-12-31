# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can a sufficient total budget still leave a negative margin?

Quasiseparable decomposition (QSD) assigns separate cost budgets. The system
chooses a target for a = x and pays (a - 1) squared plus the two budgets.
The first discipline must match x to the target. Its cost is (x - 2) squared.
The second discipline computes b = z - a and pays a squared plus b squared.
It also requires z >= 0.2. Each discipline maximizes its minimum slack.

At a = 0.5 the local minima cost 2.25 and 0.25. The initial budgets are
2 and 0.5. Both sums are 2.5. The first margin is still -0.25. The second
discipline chooses z = 0.5 and reaches a margin of 0.25. A surplus in
one discipline cannot cover a deficit in the other without reallocation.
The budget is a proposal. A design can satisfy the original constraints
even when its cost exceeds a proposed budget.

At any target the true cost is 2 + 3(a - 1) squared + (z - a) squared.
The minimum is 2 at x = z = a = 1. Check run().final.metrics["budgets"]
and compare the costs with the two optimized margins. Try distributing
the same total with run(initial_budgets=(2.25, 0.25)). The recorded
system evaluations include numerical probes of the local optima.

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
    """Build the two cost centers and their initial target."""
    x = mdo.Design("x", 0.5, (0.0, 2.0), owner="first")
    z = mdo.Design("z", 0.5, (0.0, 2.0), owner="second")
    a, b = mdo.Output("a", bounds=(0.0, 2.0)), mdo.Output("b")
    model = mdo.Problem(
        (x, z),
        (
            mdo.Discipline("first", lambda u: u, (x,), (a,)),
            mdo.Discipline("second", lambda u: u[:, 0] - u[:, 1], (z, a), (b,)),
        ),
        objectives=(
            mdo.Term(lambda u: (u - 1) ** 2, (a,)),
            mdo.Term(lambda u: (u - 2) ** 2, (x,), owner="first"),
            mdo.Term(lambda u: u[:, 0] ** 2 + u[:, 1] ** 2, (a, b), owner="second"),
        ),
        inequalities=(mdo.Term(lambda u: 0.2 - u, (z,), owner="second"),),
    )
    return model, {a: 0.5}


def run(
    *,
    initial_budgets: tuple[float, float] = (2.0, 0.5),
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Inspect how the coordinator reacts to a negative optimized margin.

    Parameters
    ----------
    initial_budgets : tuple of float
        Two finite starting cost allocations in discipline order.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and retain it after return, respectively.
    animate, save_gifs : bool
        Enable the interactive slider and save the replay, respectively.

    Returns
    -------
    CoordinationResult
        The checked design with the budgets, costs and corresponding margins.
    """
    return lesson.run(
        mdo.QSD(initial_budgets=initial_budgets),
        *problem(),
        coordination_options=mdo.CoordinationOptions(max_system_evaluations=100),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
