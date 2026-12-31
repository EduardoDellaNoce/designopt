# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Can the recorded events explain why an analysis stopped?

Without a file, run the feedback lesson for only two sweeps. Follow the
first response along a row of the extended design structure matrix (XDSM).
Follow its column to the second discipline. Find the return path. Use the
event slider to check whether the second sweep removed the mismatch.

Pass --archive with a run's Results.json to inspect it without evaluating
any model. For a study, select a case directory. Try the hierarchy lesson
and compare the execution order with the direction of the data links.
One slider step advances one retained event. A discipline can appear many
times in a single optimizer iteration.

Use --no-gif for long histories or --static for just the last events.
Use --no-show for no windows or --no-save for no new files.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback, coupling
else:
    import _feedback
    import coupling


def run(
    *,
    archive: str | Path | None = None,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.RunRecord | mdo.CoordinationRecord:
    """Replay the recorded model connections and execution order.

    Parameters
    ----------
    archive : str, Path or None
        One run file. None generates a short failed analysis.
    results_folder : str, Path or None
        Parent of a new run directory. None disables file output.
    show_figures, keep_figures : bool
        Show the diagrams and retain them after return, respectively.
    animate, save_gifs : bool
        Enable the event slider and save its replay, respectively.

    Returns
    -------
    RunRecord or CoordinationRecord
        Source for both diagrams.

    Raises
    ------
    ValueError, OSError
        The source file is invalid or inaccessible.
    """
    with _feedback.run_folder("replay", results_folder) as folder:
        saved: mdo.RunRecord | mdo.CoordinationRecord
        if archive is None:
            analysis = coupling.run(max_sweeps=2, results_folder=None, show_figures=False)
            saved = mdo.record_run(analysis)
        else:
            saved = mdo.read_results(archive)
        print(saved.architecture, saved.status, "Discipline rows", dict(saved.rows))
        if folder is not None:
            saved = mdo.read_results(mdo.write_results(folder, saved))
    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_execution, plot_session, plot_xdsm

        with plot_session(
            folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
        ) as record:
            record("structure", plot_xdsm(saved))
            record("events", plot_execution(saved, animate=animate))
    return saved


if __name__ == "__main__":
    cli = _feedback.parser(__doc__)
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    run(
        archive=args.archive,
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
