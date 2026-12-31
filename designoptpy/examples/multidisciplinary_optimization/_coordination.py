# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run a distributed method and inspect its completed exchanges and local decisions."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from numpy.typing import ArrayLike

from designoptpy import mdo

if TYPE_CHECKING or __package__:
    from . import _feedback
else:
    import _feedback


def run(
    method: mdo.Distributed,
    problem: mdo.Problem,
    initial_couplings: Mapping[mdo.Output, ArrayLike],
    *,
    results_folder: str | Path | None = "RESULTS",
    show_figures: bool = True,
    keep_figures: bool = False,
    animate: bool = True,
    save_gifs: bool = True,
    coordination_options: mdo.CoordinationOptions | None = None,
    tolerance: float = 1e-6,
) -> mdo.CoordinationResult:
    """Save observations before plotting so a stopped solve remains inspectable."""
    name = type(method).__name__
    with _feedback.run_folder(name.lower(), results_folder) as folder:
        result = mdo.solve(
            problem,
            method,
            initial_couplings=initial_couplings,
            coordination_options=coordination_options,
            tolerance=tolerance,
        )
        print(name, result.status, "Success", result.success, "Feasible", result.feasible)
        print("Design", result.design, "Cost", result.objective_value)
        print("Discipline rows", dict(result.rows))
        for step in result.history:
            print(
                f"Exchange {step.number}   Cost {step.objective_value:.6g}"
                f"   Scaled error {step.scaled_error:.4g}   Violation {step.violation:.4g}"
            )
        if result.history:
            print("First exchange", dict(result.history[0].metrics))
        if result.pending:
            print("Last decision", result.pending[-1].label, result.pending[-1].status)
        if folder is not None:
            mdo.write_results(folder, result)

    if result.history and (folder is not None or show_figures or keep_figures):
        from designoptpy.mdo.plotting import (
            plot_coordination_progress,
            plot_hierarchy,
            plot_method_details,
            plot_session,
        )

        with plot_session(
            folder, show=show_figures, keep=keep_figures, save_gifs=save_gifs
        ) as record:
            record("coordination", plot_coordination_progress(result, animate=animate))
            record("decision", plot_method_details(result))
            if isinstance(method, mdo.ATC) and method.parents is not None:
                record("hierarchy", plot_hierarchy(result, animate=animate))
            # Each method retains the quantities that drove its own decisions.
            selection = {
                "ATC": ("penalty", None),
                "MDOIS": ("design_step", None),
                "QSD": ("minimum_margin", None),
                "EPD": ("barrier", None),
                "IPD": ("weight", None),
                "ECO": ("elastic", None),
                "ASO": ("gradient", 0),
                "BLISS": ("predicted_change", None),
                "CO1": ("agreement", 0),
                "CO2": ("squared_distances", 0),
            }
            if name in selection:
                key, index = selection[name]
                record(key, plot_coordination_progress(result, metric=key, component=index))
    return result


class _Lesson(Protocol):
    def __call__(
        self,
        *,
        results_folder: str | Path | None,
        show_figures: bool,
        animate: bool,
        save_gifs: bool,
    ) -> mdo.CoordinationResult: ...


def main(lesson: _Lesson, description: str | None) -> None:
    """Use the same interactive and headless flags for each coordination lesson."""
    args = _feedback.parser(description).parse_args()
    lesson(
        results_folder=None if args.no_save else "RESULTS",
        show_figures=not args.no_show,
        animate=not args.static,
        save_gifs=not args.no_gif,
    )
