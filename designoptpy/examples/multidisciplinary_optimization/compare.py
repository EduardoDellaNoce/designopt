# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which architecture spends more discipline evaluations on this model?

Both searches start at x = 4 with the same pair (4, 5). Multidisciplinary
feasible (MDF) uses the pair as an initial guess for a feedback loop.
Individual discipline feasible (IDF) makes the pair optimization variables.
It must match each target to the corresponding computed response.

Predict which search will evaluate more rows in the first discipline.
Compare run().mdf.rows and run().idf.rows. One call can process several
rows. A row count measures model work. Different models, solvers and
tolerances can change the ranking. Check both solutions before comparing work.

This script saves the console, the work plot and one Results.json per method
in the mdf and idf subfolders. Use --no-save for no files or --no-show for no
windows. Use run(keep_figures=True) for interactive inspection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


@dataclass(frozen=True, slots=True)
class Comparison:
    """Full search results for the same two disciplines under both architectures."""

    mdf: mdo.MdoResult
    idf: mdo.MdoResult


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> Comparison:
    """Solve the same model twice and compare the work of each discipline.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and keep it open after return, respectively.

    Returns
    -------
    Comparison
        Both results with their individual histories and counts.
    """
    model, a, b = _feedback.problem()
    start = {a: 4.0, b: 5.0}
    with _feedback.run_folder("compare_mdo", results_folder) as folder:
        mdf = mdo.solve(model, mdo.MDF(), initial_couplings=start)
        idf = mdo.solve(model, mdo.IDF(), initial_couplings=start)
        for name, result in (("mdf", mdf), ("idf", idf)):
            print(name.upper())
            _feedback.check_solution(result)
            print("Calls", dict(result.calls), "Rows", dict(result.rows))
            if folder is not None:
                destination = folder / name
                destination.mkdir()
                mdo.write_results(destination, result)
        if not (mdf.success and idf.success):
            print("At least one search failed. The counts describe unequal outcomes.")

    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_work_comparison
        from designoptpy.point.plotting import plot_session

        with plot_session(folder, show=show_figures, keep=keep_figures) as record:
            record("work", plot_work_comparison(mdf, idf))
    return Comparison(mdf, idf)


if __name__ == "__main__":
    args = _feedback.parser(__doc__, replay=False).parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
