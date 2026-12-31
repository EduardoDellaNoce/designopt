# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How much model work does a nonlinear feedback loop require?

The Sellar benchmark has two shared designs z1 in [-10, 10] and z2 in
[0, 10]. Only the first discipline uses x in [0, 10]. Its response is
y1 = z1² + z2 + x - 0.2 y2. The second gives y2 = sqrt(y1) + z1 + z2.
Minimize x² + z2 + y1 + exp(-y2) under y1 >= 3.16 and y2 <= 24.

The square root requires y1 >= 0. During the search a trial can leave
that domain. This example extends the second equation with sqrt(abs(y1))
for negative trial inputs. The first requirement excludes every such
equilibrium. The extension is nonsmooth at zero and can change the path.

Multidisciplinary feasible (MDF) solves the loop at each trial.
Individual discipline feasible (IDF) optimizes both targets. Both start
at z = (5, 2), x = 1, y = (1, 1). This positive start avoids the cusp
at zero. For IDF, y2 >= -10 implies y1 <= 122 at equilibrium. Thus
y2 <= 20 + sqrt(122) < 32. The target bounds retain every feasible
solution. Before comparing row counts, check each final design against
the solution in Gray et al., Table 4 and Appendix A.

At the reported minimum x and z2 vanish and y1 = 3.16. Substitution
gives z1² - 0.2 z1 = 3.16 + 0.2 sqrt(3.16). Take the positive root
and compare the resulting cost with the two recorded costs.

Run this file to save both results and the work comparison. Use --no-show
for no windows or --no-save for no files. Inspect run().mdf.analyses
to see how many sweeps each design required.

Reference
---------
Gray et al., A Standard Platform for Testing and Comparison of MDAO Architectures.
https://openmdao.org/pubs/Gray_Moore_Hearn_Naylor-_2012_-A_Standard_Platform_for_Testing_and_Comparison_of_MDAO_Architectures.pdf#page=15
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy import mdo
from designoptpy.core.arrays import FloatArray

if TYPE_CHECKING or __package__:
    from . import _feedback
    from .compare import Comparison
else:
    import _feedback
    from compare import Comparison


def first(inputs: FloatArray) -> FloatArray:
    """Calculate y1 for each row of [z1, z2, x, y2]."""
    z1, z2, x, y2 = inputs[:, 0], inputs[:, 1], inputs[:, 2], inputs[:, 3]
    return z1**2 + z2 + x - 0.2 * y2


def second(inputs: FloatArray) -> FloatArray:
    """Calculate y2 for each row of [z1, z2, y1], extending negative trial inputs."""
    z1, z2, y1 = inputs[:, 0], inputs[:, 1], inputs[:, 2]
    return np.sqrt(np.abs(y1)) + z1 + z2


def cost(inputs: FloatArray) -> FloatArray:
    """Return one objective per row of [x, z2, y1, y2]."""
    x, z2, y1, y2 = inputs[:, 0], inputs[:, 1], inputs[:, 2], inputs[:, 3]
    return x**2 + z2 + y1 + np.exp(-y2)


def _second_jacobian(inputs: FloatArray) -> FloatArray:
    """Differentiate the square-root extension on either side of its cusp."""
    y1 = inputs[0, 2]
    if y1 == 0:
        raise ValueError("The square-root extension has no derivative at y1 = 0.")
    return np.array([[1.0, 1.0, np.sign(y1) / (2 * np.sqrt(abs(y1)))]])


def problem(*, analytical: bool = False) -> tuple[mdo.Problem, dict[mdo.Output, float]]:
    """Build the Sellar problem with a separate requirement for each discipline.

    Parameters
    ----------
    analytical : bool
        Supply local Jacobians. The second model has no derivative at y1 = 0.

    Returns
    -------
    tuple
        Coupled problem and initial responses.
    """
    z = mdo.Design("z", initial=[5.0, 2.0], bounds=([-10.0, 0.0], [10.0, 10.0]))
    x = mdo.Design("x", initial=1.0, bounds=(0.0, 10.0), owner="first")
    y1 = mdo.Output("y1", bounds=(0.0, 122.0))
    y2 = mdo.Output("y2", bounds=(-10.0, 32.0))
    model = mdo.Problem(
        designs=(z, x),
        disciplines=(
            mdo.Discipline(
                "first",
                first,
                inputs=(z, x, y2),
                outputs=(y1,),
                algebraic=True,
                jacobian=(lambda u: np.array([[2 * u[0, 0], 1, 1, -0.2]])) if analytical else None,
            ),
            mdo.Discipline(
                "second",
                second,
                inputs=(z, y1),
                outputs=(y2,),
                algebraic=True,
                jacobian=_second_jacobian if analytical else None,
            ),
        ),
        objectives=(
            mdo.Term(
                cost,
                inputs=(x, z[1], y1, y2),
                jacobian=(lambda u: np.array([[2 * u[0, 0], 1, 1, -np.exp(-u[0, 3])]]))
                if analytical
                else None,
            ),
        ),
        inequalities=(
            mdo.Term(
                lambda u: 3.16 - u,
                (y1,),
                jacobian=(lambda u: -np.ones_like(u)) if analytical else None,
            ),
            mdo.Term(
                lambda u: u - 24.0,
                (y2,),
                jacobian=(lambda u: np.ones_like(u)) if analytical else None,
            ),
        ),
    )
    return model, {y1: 1.0, y2: 1.0}


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> Comparison:
    """Compare two architectures on the same nonlinear disciplines.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the work plot and keep it open after return, respectively.

    Returns
    -------
    Comparison
        Both results, including the individual model histories.
    """
    model, start = problem()
    with _feedback.run_folder("sellar", results_folder) as folder:
        mdf = mdo.solve(model, mdo.MDF(), initial_couplings=start)
        idf = mdo.solve(model, mdo.IDF(), initial_couplings=start)
        print("Published [z1, z2, x, y1, y2] = [1.978, 0, 0, 3.160, 3.756], cost = 3.183")
        for name, result in (("mdf", mdf), ("idf", idf)):
            print(name.upper(), result.status, "Success", result.success, "Rows", dict(result.rows))
            if result.final is not None:
                print("[z1, z2, x, y1, y2]", result.final.values[0], "Cost", result.objective_value)
            if folder is not None:
                destination = folder / name
                destination.mkdir()
                mdo.write_results(destination, result)
        if not (mdf.success and idf.success):
            print("At least one search failed. Check both outcomes before comparing counts.")

    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_work_comparison
        from designoptpy.point.plotting import plot_session

        with plot_session(folder, show=show_figures, keep=keep_figures) as record:
            record("work", plot_work_comparison(mdf, idf))
    return Comparison(mdf, idf)


if __name__ == "__main__":
    args = _feedback.parser(__doc__, replay=False).parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
