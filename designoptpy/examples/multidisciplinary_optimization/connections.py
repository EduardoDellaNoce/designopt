# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which column does each discipline see?

Two design coordinates drive a source. The mixer takes the high component
first, then the low component and the shared design coordinate. The checker
reuses that high component. Each function reads its own local column order.

Predict the result for [2, 5]. The source produces [2, 10]. The mixer returns
10 - 2 + 5 = 13. The checker returns 13 - 10 = 3. The declaration order
below deliberately differs from the evaluation order.

Run the script to save the layout and both design rows. Use --no-show for no
windows or --no-save for no files. The layout also works before evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def problem() -> mdo.Problem:
    """Connect a vector, a shared input and a reused response."""
    x = mdo.Design("x", [2.0, 5.0])
    pair = mdo.Output("pair", width=2)
    total = mdo.Output("total")
    check = mdo.Output("check")
    return mdo.Problem(
        (x,),
        (
            mdo.Discipline("Checker", lambda u: u[:, 0] - u[:, 1], (total, pair[1]), (check,)),
            mdo.Discipline("Source", lambda u: u * [1, 2], (x,), (pair,)),
            mdo.Discipline(
                "Mixer", lambda u: u[:, 0] - u[:, 1] + u[:, 2], (pair[1], pair[0], x[1]), (total,)
            ),
        ),
    )


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
) -> mdo.AnalysisResult:
    """Evaluate two designs and show their common layout.

    Parameters
    ----------
    results_folder : str, Path or None
        Parent of the run directory. None disables saving.
    show_figures, keep_figures : bool
        Show the plot and retain it after return, respectively.

    Returns
    -------
    AnalysisResult
        Checked design rows and all intermediate columns.
    """
    model = problem()
    with _feedback.run_folder("connections", results_folder) as folder:
        for group in model.groups:
            for d in group.disciplines:
                print(d.name, "reads", model.input_columns(d), "writes", model.output_columns(d))
        run_data = mdo.analyze(model, np.array([[2.0, 5.0], [1.0, 4.0]]))
        print("Columns in design and declaration order", run_data.values)
        if folder is not None:
            mdo.write_results(folder, run_data)
    if folder is not None or show_figures or keep_figures:
        from designoptpy.mdo.plotting import plot_connections, plot_session

        with plot_session(folder, show=show_figures, keep=keep_figures) as record:
            record("connections", plot_connections(model))
    return run_data


if __name__ == "__main__":
    args = _feedback.parser(__doc__, replay=False).parse_args()
    run(results_folder=None if args.no_save else "RESULTS", show_figures=not args.no_show)
