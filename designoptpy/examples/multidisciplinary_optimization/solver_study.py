# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which solver choices change the work needed to reach agreement?

Use the equations and reference solution in sellar.py. Each case starts
from the same design and responses. Count one discipline row per sample
evaluated by a discipline or its Jacobian. A row is a unit of work.
Two rows can take different amounts of time.

Multidisciplinary feasible (MDF) solves the feedback loop at each trial.
All three cases use direct differentiation. A cold start uses the supplied
responses. A warm start reuses the last solution. This can save sweeps
or select a different equilibrium. The retry case keeps warm starts but
limits each first attempt to seven sweeps. If feedback fails to converge,
a cold retry gets the usual sweep limit. In run().runs[2].attempts, find
two attempts with the same batch number. Compare their initial_feedback.

Individual discipline feasible (IDF) lets both disciplines read fixed
targets. Compare one worker with two. The calculations can overlap because
neither writes to the other's inputs. These small functions may take longer
with threads. Keep both workers and replace finite differences with the
analytical derivatives from sellar.problem(). Which rows disappear?
The replay includes finite difference probes. A probe can violate the
agreement tolerance after the first feasible trial.

The agreement replay compares warm MDF and both two-worker IDF runs.
The cost plot keeps all eight cases. Matching bracketed numbers identify
cases whose plotted points coincide at the displayed precision.
At the initial point the first discipline gives 5² + 2 + 1 - 0.2 = 27.8.
The proposed response is 1. Which methods expose the difference of 26.8
to the optimizer? In the last two runs, inspect history[0].governing.
Simultaneous analysis and design (SAND) and all-at-once (AAO) use the
same local derivatives. Agreement alone does not guarantee feasible designs.

Try --max-discipline-rows 20. Does the retry get a fresh work allowance?
Compare the first feasible observation with the final solver status.
Use --no-show for no windows, --no-save for no files, --static for stills
or --no-gif to keep the slider and skip animation export.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback, sellar
else:
    import _feedback
    import sellar


def cases() -> tuple[mdo.Case, ...]:
    """Select the feedback, concurrency and differentiation controls for each run."""
    retry = mdo.MDF(
        gradient="direct",
        warm_start=True,
        analysis=mdo.AnalysisOptions(max_sweeps=7),
        fallback=mdo.AnalysisOptions(),
    )
    return (
        mdo.Case("MDF cold", mdo.MDF(gradient="direct")),
        mdo.Case("MDF warm", mdo.MDF(gradient="direct", warm_start=True)),
        mdo.Case("MDF retry", retry),
        mdo.Case("IDF serial", mdo.IDF()),
        mdo.Case("IDF parallel", mdo.IDF(workers=2)),
        mdo.Case("IDF analytical", mdo.IDF(workers=2, gradient="analytical")),
        mdo.Case("SAND analytical", mdo.SAND(gradient="analytical")),
        mdo.Case("AAO analytical", mdo.AAO(gradient="analytical")),
    )


def run(
    *,
    max_discipline_rows: int = 250,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.Study[mdo.MdoResult | mdo.CoordinationResult]:
    """Compare solver settings under the same discipline work limit.

    Parameters
    ----------
    max_discipline_rows : int
        Nonnegative cap per run. Retries and derivative evaluations count.
    results_folder : str, Path or None
        Parent of a new run directory. None disables file output.
    show_figures, keep_figures : bool
        Show the plots and retain them after return, respectively.
    animate, save_gifs : bool
        Enable the interactive slider and save the replay, respectively.

    Returns
    -------
    Study
        All eight runs with their checks, work counts and retained trials.

    Raises
    ------
    ValueError
        The row limit is negative.
    """
    model, start = sellar.problem(analytical=True)
    with _feedback.run_folder("solver_study", results_folder) as folder:
        study = mdo.compare(
            model,
            cases(),
            initial_couplings=start,
            max_discipline_rows=max_discipline_rows,
        )
        print("Discipline row limit per run", max_discipline_rows)
        runs = dict(zip(study.labels, study.runs, strict=True))
        for label, result in runs.items():
            first = result.first_feasible
            print(
                label,
                result.status,
                "Feasible",
                result.feasible,
                "Cost",
                result.objective_value,
                "Rows",
                sum(result.rows.values()),
                "Rows to first feasible trial",
                None if first is None else first.discipline_rows,
            )
            if isinstance(result, mdo.MdoResult) and result.attempts:
                print(
                    "  Warm starts",
                    sum(a.stage == "warm" for a in result.attempts),
                    "Retries",
                    sum(a.stage == "fallback" for a in result.attempts),
                    "Rows in unsuccessful attempts",
                    sum(sum(a.rows.values()) for a in result.attempts if a.status != "converged"),
                )
        if folder is not None:
            study.write(folder)

    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_session, plot_study, plot_study_progress

        labels = ("MDF warm", "IDF parallel", "IDF analytical")
        with plot_session(
            folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
        ) as record:
            record("work", plot_study(study, case_name="Sellar"))
            record("cost", plot_study_progress(study, case_name="Sellar"))
            record(
                "agreement",
                plot_study_progress(
                    study, metric="agreement", labels=labels, case_name="Sellar", animate=animate
                ),
            )
    return study


if __name__ == "__main__":
    cli = _feedback.parser(__doc__)
    cli.add_argument("--max-discipline-rows", type=int, default=250, help="work limit per run")
    args = cli.parse_args()
    run(
        max_discipline_rows=args.max_discipline_rows,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
