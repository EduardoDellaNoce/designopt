# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""A nonlinear state equation with a known constrained minimum.

The first discipline has a nonnegative internal state s. It satisfies
s² = 4(x + b/5) and supplies a = s. The second gives b = x + a/2.
At agreement, substitution gives a = 0.2 + sqrt(0.04 + 4.8x) for x >= 1.
Thus a and b both increase with x. The requirement b >= 5 first holds
at x = 3. The increasing cost x² + (a/2)² has minimum 13 there.
The associated responses are a = 4, b = 5, with state s = 4.

The solver can use the explicit positive root or test the equations.
The first residual uses squared units. The example divides it by four
to express its error in units of x + b/5.

Inspect the optimizer's unknowns for the same model in all four lessons::

    from designoptpy import mdo
    from examples.multidisciplinary_optimization import _states

    model, start = _states.problem()
    for method in (mdo.MDF(), mdo.IDF(), mdo.SAND(), mdo.AAO()):
        form = mdo.formulate(model, method, initial_couplings=start)
        print(type(method).__name__, form.variables, form.equalities)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def first(inputs: FloatArray) -> FloatArray:
    """Eliminate s and return one response a per row of [x, b]."""
    x, b = inputs[:, 0], inputs[:, 1]
    return 2.0 * np.sqrt(x + b / 5.0)


def equations(inputs: FloatArray) -> FloatArray:
    """Check the state equation and output relation for each row of [x, b, s, a]."""
    x, b, s, a = inputs[:, 0], inputs[:, 1], inputs[:, 2], inputs[:, 3]
    return np.column_stack((s**2 - 4.0 * (x + b / 5.0), a - s))


def problem(initial_state: float = 3.0) -> tuple[mdo.Problem, dict[mdo.Output, float]]:
    """Declare one state and two responses with a shared starting design."""
    x = mdo.Design("x", initial=4.0, bounds=(1.0, 6.0))
    a = mdo.Output("a", bounds=(0.0, 10.0))
    b = mdo.Output("b", bounds=(0.0, 12.0))
    s = mdo.State("s", initial=initial_state, bounds=(0.0, 10.0))
    model = mdo.Problem(
        designs=(x,),
        disciplines=(
            mdo.Discipline(
                "first",
                first,
                inputs=(x, b),
                outputs=(a,),
                states=(s,),
                residual=equations,
                residual_scale=[4.0, 1.0],
            ),
            mdo.Discipline("second", _feedback.second, inputs=(x, a), outputs=(b,), algebraic=True),
        ),
        objectives=(mdo.Term(_feedback.cost, inputs=(x, a)),),
        inequalities=(mdo.Term(_feedback.limit, inputs=(b,)),),
    )
    return model, {a: 4.0, b: 5.0}


def check_solution(result: mdo.MdoResult) -> None:
    """Compare the verified variables with the hand solution, when available."""
    print("Status", result.status, "Success", result.success)
    print("Consistent", result.consistent, "Feasible", result.feasible)
    if result.final is None:
        return
    packed = result.final.packed[0]
    print("[x, a, b, s]", packed[:4], "Cost", result.objective_value)
    print("Difference from the minimum", packed[:4] - [3.0, 4.0, 5.0, 4.0])
    print("Governing residuals", result.final.governing[0])
    print("Scaled residuals", result.final.scaled_governing[0], "Tolerance", result.tolerance)
    if result.final.consistency.shape[1]:
        print("Target minus response", result.final.consistency[0])


def plot(
    result: mdo.MdoResult,
    folder: Path | None,
    *,
    show: bool,
    keep: bool,
    animate: bool,
    save_gifs: bool,
) -> None:
    """Replay the recorded equation errors and the work of the search."""
    if not result.history or not (folder is not None or show or keep):
        return
    from designoptpy.mdo.plotting import plot_equation_progress, plot_mdo_progress
    from designoptpy.point.plotting import plot_session

    with plot_session(folder, show=show, keep=keep, save_gifs=save_gifs) as record:
        record("equations", plot_equation_progress(result, animate=animate))
        record("progress", plot_mdo_progress(result, animate=animate))
