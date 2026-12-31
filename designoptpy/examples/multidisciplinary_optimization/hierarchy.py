# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Which targets must a product coordinator see?

A cart has a drive subsystem and a body. The motor sets the shaft torque x.
The gear doubles it. The body uses half the wheel torque as a load index.
All values are dimensionless. The three preferred values of x are 1, 2 and 3.
At agreement the total cost is 1 + 1.5(x - 2)². Its minimum is 1 at x = 2.

Analytical target cascading (ATC) first asks all three disciplines to solve
at zero targets. A wheel torque scale of two puts errors in shaft units.
The motor proposes 1/2. The gear pays two penalties for the shaft and
wheel differences, so its shaft proposal is 2/3. The body requests wheel
torque 3. The drive sets its internal shaft target to (1/2 + 2/3)/2 = 7/12.

Only wheel torque crosses the drive boundary. The drive averages the gear
proposal 4/3 with the previous system target 0. Its proposal is 2/3.
The system averages this with 3 and sets the new wheel target to 11/6.
Find "edge:drive" in run().history[0].decisions. Try run(group_drive=False)
and predict how the first system update changes without the drive level.

Use --no-show for no windows or --no-save for no files.
Use --static for stills or --no-gif to keep the slider and skip animation files.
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
    """Build the cart drive and body with zero torque targets."""
    x = mdo.Design("x", 0.0, bounds=(0.0, 5.0), owner="motor")
    shaft = mdo.Output("shaft", bounds=(0.0, 5.0))
    wheel = mdo.Output("wheel", bounds=(0.0, 10.0), scale=2.0)
    load = mdo.Output("load")
    model = mdo.Problem(
        designs=(x,),
        disciplines=(
            mdo.Discipline("motor", lambda u: u, (x,), (shaft,)),
            mdo.Discipline("gear", lambda u: 2 * u, (shaft,), (wheel,)),
            mdo.Discipline("body", lambda u: u / 2, (wheel,), (load,)),
        ),
        objectives=(
            mdo.Term(lambda u: (u - 1) ** 2 / 2, (shaft,), owner="motor"),
            mdo.Term(lambda u: (u - 2) ** 2 / 2, (shaft,), owner="gear"),
            mdo.Term(lambda u: (u - 3) ** 2 / 2, (load,), owner="body"),
        ),
    )
    return model, {shaft: 0.0, wheel: 0.0}


def run(
    *,
    group_drive: bool = True,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
) -> mdo.CoordinationResult:
    """Compare the proposed and accepted wheel torque targets on a cart.

    Parameters
    ----------
    group_drive : bool
        Place the motor and gear under a drive coordinator.
    results_folder : str or Path or None
        Parent of the run folder. None disables file output.
    show_figures, keep_figures : bool
        Show the plots and retain them after return, respectively.
    animate, save_gifs : bool
        Enable the interactive slider and export the replay, respectively.

    Returns
    -------
    CoordinationResult
        Checked design, local proposals and updated targets.
    """
    parents = {"motor": "drive", "gear": "drive", "drive": "system", "body": "system"}
    return lesson.run(
        mdo.ATC(parents=parents if group_drive else None),
        *problem(),
        coordination_options=mdo.CoordinationOptions(max_iterations=60),
        results_folder=results_folder,
        show_figures=show_figures,
        keep_figures=keep_figures,
        animate=animate,
        save_gifs=save_gifs,
    )


if __name__ == "__main__":
    lesson.main(run, __doc__)
