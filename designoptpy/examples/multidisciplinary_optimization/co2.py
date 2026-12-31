# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""How much error can a small squared distance hide?

Collaborative optimization (CO2) uses the same local projections as co1.py.
At x = -1, the copies are 1 and -1. Their optimized squared distances
from x are 4 and 0. Check run().history[0].metrics["squared_distances"].
Compare these values with the signed differences in the same step.

In a scalar projection, a squared distance of 1e-6 permits a difference
of 1e-3. Squaring also removes the sign. Near agreement the derivative
of the squared distance approaches zero. This can impede a gradient method.
The final verification checks each original difference before declaring
success. Both disciplines agree at the cost minimum x = 2.

Run with --no-show for no windows or --no-save for no files.
Use --static for a still or --no-gif to keep the slider without exporting it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _coordination as lesson
    from .co1 import problem
else:
    import _coordination as lesson
    from co1 import problem


def run(
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare the proposed design with the two optimized squared distances.

    Parameters
    ----------
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plot and keep it open after return, respectively.
    animate, save_gifs : bool
        Enable a slider and export the replay, respectively.

    Returns
    -------
    mdo.CoordinationResult
        System trial history, local projections and verification.
    """
    return lesson.run(
        mdo.CO2(),
        *problem(),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
