# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can changing the strength of feedback change which architecture succeeds?

All problems have an exact minimum cost of one at design one.
Start with run(case="weak"). Compare run(case="strong") at the same initial
design. In the first pair of disciplines, each response blends the design
with k times the other response. One Gauss-Seidel sweep multiplies the error
of the second response by k squared. Try predicting each sweep count.

The default methods are multidisciplinary feasible (MDF), individual
discipline feasible (IDF), simultaneous analysis and design (SAND) and
all-at-once (AAO). With --case ill-conditioned, k = 0.9999. MDF should
exhaust its sweep limit. The equation matrix has condition number 19999.
Even a small residual can hide a large response error. Compare the returned
design with the exact reference before interpreting the work plot.

Try --case poor-start to start the weak loop at 1000 instead of zero.
Use --case scaled to multiply the first response and its scale by 1000.
Try --case loops for two feedback groups in reverse declaration order.
Compare --case positive and --case negative on a system with three equilibria.
The first analysis preserves the sign of the starting response. The negative
branch cannot satisfy the requirement. Can the other methods switch branches?

Compare --case wing and --case expensive to see why row counts alone can
miss a change in work. The aerodynamic integration uses 32 and 16384 strips,
respectively. Both integrate the same linear profile.

Run with --no-save for no files or --no-show for no windows. To compare
concurrent subspace optimization (CSSO) with IDF, try the following in Python::

    from designoptpy import mdo
    from examples.multidisciplinary_optimization import benchmarks

    study = benchmarks.run(case="wing", methods=(mdo.IDF(), mdo.CSSO(limit_search=True)))
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _benchmarks, _feedback
else:
    import _benchmarks
    import _feedback


type BenchmarkName = Literal[
    "weak",
    "strong",
    "ill-conditioned",
    "poor-start",
    "scaled",
    "loops",
    "positive",
    "negative",
    "wing",
    "expensive",
]


def problem(case: BenchmarkName = "weak") -> _benchmarks.Benchmark:
    """Select a coupled model and initial responses for a comparison.

    Parameters
    ----------
    case : BenchmarkName
        Feedback, scaling, loop order or wing example.

    Returns
    -------
    Benchmark
        Problem and common starting responses.

    Raises
    ------
    ValueError
        Unknown case.
    """
    match case:
        case "weak":
            return _benchmarks.feedback()
        case "strong":
            return _benchmarks.feedback(coupling=0.85)
        case "ill-conditioned":
            return _benchmarks.feedback(coupling=0.9999)
        case "poor-start":
            return _benchmarks.feedback(initial_response=1000.0)
        case "scaled":
            return _benchmarks.feedback(response_scale=1000.0)
        case "loops":
            return _benchmarks.loops()
        case "positive":
            return _benchmarks.branches()
        case "negative":
            return _benchmarks.branches(initial_response=-1.0)
        case "wing":
            return _benchmarks.wing()
        case "expensive":
            return _benchmarks.wing(strips=16384)
    raise ValueError(f"Unknown benchmark {case!r}.")


def run(
    *,
    case: BenchmarkName = "weak",
    methods: tuple[mdo.Monolithic | mdo.Distributed | mdo.Case, ...] | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> mdo.Study[mdo.MdoResult | mdo.CoordinationResult]:
    """Compare work and final checks against the same analytical optimum.

    Parameters
    ----------
    case : BenchmarkName
        Name accepted by problem().
    methods : tuple or None
        Compatible architectures or named cases. None uses the four monolithic methods.
    results_folder : str, Path or None
        Parent of a new run directory. None disables file output.
    show_figures, keep_figures : bool
        Show the comparison plots and retain them after return, respectively.

    Returns
    -------
    Study
        Run histories for the same problem and start, including failures.

    Raises
    ------
    ValueError
        The case is unknown or a method cannot use the selected model.
    """
    model, start = problem(case)
    if methods is None:
        methods = (mdo.MDF(), mdo.IDF(), mdo.SAND(), mdo.AAO())
    with _feedback.run_folder(f"benchmarks_{case}", results_folder) as folder:
        print("Case", case, "Exact design 1, cost 1")
        study = mdo.compare(model, methods, initial_couplings=start)
        for label, result in zip(study.labels, study.runs, strict=True):
            print(label, result.status, "Success", result.success)
            print("Design", result.design, "Cost", result.objective_value)
            print("Rows", dict(result.rows), "Seconds", result.elapsed_seconds)
            if result.design is not None:
                print("Absolute design error", abs(result.design[0] - 1))
        if not all(result.success for result in study.runs):
            print("A failed search can use fewer rows. Check each outcome before ranking work.")
        if folder is not None:
            study.write(folder)

    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_session, plot_study

        with plot_session(folder, show=show_figures, keep=keep_figures) as record:
            record("work", plot_study(study, case_name=case.capitalize(), metric="work"))
            record("solution", plot_study(study, case_name=case.capitalize(), metric="solution"))
            record(
                "feasibility", plot_study(study, case_name=case.capitalize(), metric="feasibility")
            )
    return study


if __name__ == "__main__":
    parser = _feedback.parser(__doc__, replay=False)
    parser.add_argument("--case", choices=get_args(BenchmarkName.__value__), default="weak")
    args = parser.parse_args()
    run(
        case=args.case,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
    )
