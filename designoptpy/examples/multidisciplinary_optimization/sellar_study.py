# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which architectures can use the same Sellar equations and initial point?

Read sellar.py for the equations and the reference solution. Start with the
original ownership. The design z must stay shared because both disciplines
use it. This excludes independent subspaces. Other methods can use a
different assignment of the same variables, cost and requirements.

Enhanced collaborative optimization and both penalty methods initially
give the first discipline both requirements. It sees the second response
through a coupling target. Repeat with --split to give each discipline
the requirement on its own response. The penalty methods keep the cost
at the first discipline. Enhanced collaborative optimization keeps it
at the system level. How does ownership affect the first feasible
check, the best verified cost and the work spent on local solves?
Two more methods give the system all designs. Inspect cases() for each
assignment. The original model and its callbacks stay unchanged.

Identify the skipped case before reading the work plot. Which methods
reach feasibility long before convergence? Each method
can use up to 100,000 discipline rows. The cap excludes optimizer overhead.
Coordination allows 500 sweeps or 1,200 uncached system evaluations.
These are independent limits. A solver can stop before it spends either.

The first response must reach 3.16 from a target of 1. BLISS-2000 uses
a radius of four to include that response and allow the first linearized
system to satisfy both coupling equations. Both designs are shared here,
so this case tests fitted responses without local design optimization.
BLISS checks first-order stationarity at the corner where a local bound and
the system requirement meet. A certificate does not prove global optimality.
The concurrent subspace search uses a wider move box. Enhanced collaborative
optimization includes peer response equations in the local approximations.

The signed collaborative constraints can have discontinuous derivatives.
Tighten their allowed mismatch in stages. The squared-distance constraint
can have zero gradient at agreement. Use a derivative-free system search
and accurate local projections. Both final checks use the original tolerance.
See Gray et al., A Standard Platform for Testing and Comparison of MDAO
Architectures, Table 7, and Alexandrov and Lewis, NASA/TM-2000-210104.
Use --max-discipline-rows to distinguish a work limit from other stops.
One start and one choice of settings cannot establish a ranking.

Run with --no-show for no windows or --no-save for no files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo
from designoptpy.point.adapters import ScipyMinimizeOptions

if TYPE_CHECKING or __package__:
    from . import _feedback, _study, sellar
else:
    import _feedback
    import _study
    import sellar


def cases(
    model: mdo.Problem, *, split: bool = False
) -> tuple[mdo.Monolithic | mdo.Distributed | mdo.Case, ...]:
    """Assign Sellar requirements to the first discipline or split them by producer."""
    first, second = model.disciplines
    y1_limit, y2_limit = model.inequalities
    requirements: dict[mdo.Discipline | str, tuple[mdo.Term, ...]] = (
        {first: (y1_limit,), second: (y2_limit,)} if split else {first: model.inequalities}
    )
    shared = mdo.Decomposition()
    projection = mdo.SubproblemSolver(
        "scipy-minimize",
        ScipyMinimizeOptions(method="SLSQP", scipy_options={"maxiter": 300, "ftol": 1e-14}),
    )

    def collaborative(options: ScipyMinimizeOptions) -> mdo.CoordinationOptions:
        return mdo.CoordinationOptions(
            max_system_evaluations=1200,
            system_solver=mdo.SubproblemSolver("scipy-minimize", options),
            discipline_solvers={d.name: projection for d in model.disciplines},
        )

    constraints = mdo.Decomposition(local_constraints=requirements)
    penalty = mdo.Decomposition(
        local_designs={first: (model.designs[1],)},
        local_objectives={first: model.objectives},
        local_constraints=requirements,
    )
    return (
        mdo.MDF(),
        mdo.IDF(),
        mdo.SAND(),
        mdo.AAO(),
        mdo.ASO(first.name),
        mdo.ATC(),
        mdo.BLISS(stationarity_tolerance=1e-7),
        mdo.Case("BLISS2000", mdo.BLISS2000(radius=4.0), decomposition=shared),
        mdo.Case(
            "CO1",
            mdo.CO1(relaxation=1e-7, relaxation_schedule=(0.1, 0.001, 1e-5)),
            coordination_options=collaborative(
                ScipyMinimizeOptions(
                    method="SLSQP",
                    scipy_options={"maxiter": 300, "ftol": 1e-9, "eps": 1e-6},
                )
            ),
        ),
        mdo.Case(
            "CO2",
            mdo.CO2(),
            coordination_options=collaborative(
                ScipyMinimizeOptions(
                    method="COBYLA",
                    scipy_options={"maxiter": 1200, "tol": 1e-8, "catol": 1e-15, "rhobeg": 1.0},
                )
            ),
        ),
        mdo.CSSO(limit_search=True, step=1.25),
        mdo.Case("ECO", mdo.ECO(model_couplings=True), decomposition=constraints),
        mdo.Case("EPD", mdo.EPD(), decomposition=penalty),
        mdo.Case("IPD", mdo.IPD(), decomposition=penalty),
        mdo.MDOIS(),
        mdo.Case("QSD", mdo.QSD(), decomposition=shared),
    )


def run(
    *,
    split: bool = False,
    max_discipline_rows: int = 100_000,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> mdo.Study[mdo.MdoResult | mdo.CoordinationResult]:
    """Compare the available architectures on the nonlinear Sellar model.

    Parameters
    ----------
    split : bool
        Give each discipline its own requirement in the three affected cases.
    max_discipline_rows : int
        Nonnegative work limit for each run.
    results_folder : str, Path or None
        Parent of a new run directory. None disables file output.
    show_figures, keep_figures : bool
        Show the comparison plots and retain them after return, respectively.

    Returns
    -------
    Study
        Attempted runs and structural objections to excluded cases.
    """
    model, start = sellar.problem()
    with _feedback.run_folder("sellar_study", results_folder) as folder:
        print("Requirement owners", "each producer" if split else "first discipline")
        study = mdo.compare(
            model,
            cases(model, split=split),
            initial_couplings=start,
            max_discipline_rows=max_discipline_rows,
            coordination_options=mdo.CoordinationOptions(
                max_iterations=500, max_system_evaluations=1200
            ),
            skip_incompatible=True,
        )
        _study.report(study)
        if folder is not None:
            study.write(folder)
    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_session, plot_study

        with plot_session(folder, show=show_figures, keep=keep_figures) as record:
            record("work", plot_study(study, case_name="Sellar"))
            record("checks", plot_study(study, metric="feasibility", case_name="Sellar"))
    return study


if __name__ == "__main__":
    parser = _feedback.parser(__doc__, replay=False)
    parser.add_argument("--split", action="store_true", help="assign requirements by producer")
    parser.add_argument("--max-discipline-rows", type=int, default=100_000, help="cap each run")
    args = parser.parse_args()
    run(
        split=args.split,
        max_discipline_rows=args.max_discipline_rows,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
    )
