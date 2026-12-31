# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare work, solution values and original checks across architectures.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
"""

from __future__ import annotations

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_style, item_color
from designoptpy.point.plotting import PlotResult

from .archive import CoordinationRecord, RunRecord
from .study import Live, Saved, Study


def plot_study[T: Live | Saved](
    study: Study[T],
    *,
    metric: Literal["work", "solution", "feasibility"] = "work",
    design: int | None = None,
    case_name: str | None = None,
) -> PlotResult:
    """Compare attempted runs, keeping numerical failures visible.

    Parameters
    ----------
    study : Study
        Live or archived study with at least one attempted solve.
    metric : {"work", "solution", "feasibility"}
        Discipline rows, returned cost or final feasibility checks.
    case_name : str or None
        Optional problem name to identify the study in saved figures.
    design : int or None
        For solution, show this zero-based design column instead of cost.
        A solver can return a design before the final cost check completes.

    Returns
    -------
    PlotResult
        One row per attempted optimization. Skipped cases stay in the study.

    Raises
    ------
    ValueError
        Empty study, unknown metric or invalid design column.
    """
    if not study.runs or metric not in ("work", "solution", "feasibility"):
        raise ValueError("Select work, solution or feasibility for a nonempty study.")
    if design is not None and (
        metric != "solution"
        or isinstance(design, bool)
        or not isinstance(design, int)
        or design < 0
    ):
        raise ValueError("Select a nonnegative design index for a solution plot.")
    prefix = f"{case_name}    /    " if case_name else ""
    n = len(study.runs)
    labels = list(study.labels)
    width = max(8.0, 4.8 + len(prefix) * 0.1, 6.6 + 0.1 * max(map(len, labels)))
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(figsize=(width, 1.9 + 0.49 * n), layout="constrained")
        try:
            ax.grid(False)
            ax.set_ylim(n - 0.45, -0.65)
            ax.set_yticks(range(n), labels)
            ax.tick_params(axis="y", length=0, pad=10)
            ax.spines["left"].set_visible(False)
            for i, run in enumerate(study.runs):
                if i % 2 == 0:
                    ax.axhspan(i - 0.47, i + 0.47, color=NEUTRAL_COLOR, alpha=0.045, lw=0)
                ax.text(
                    1.02,
                    i,
                    run.status.replace("_", " ").capitalize(),
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=10,
                    color=NEUTRAL_COLOR,
                )
            ax.annotate(
                "Stop reason",
                (1.02, 1),
                xycoords="axes fraction",
                xytext=(0, 6),
                textcoords="offset points",
                va="bottom",
                fontsize=10,
            )
            if metric == "feasibility":
                ax.set_title(prefix + "Checks at the last verified design", pad=32)
                ax.set_xlim(-0.5, 2.5)
                ax.set_xticks(range(3), ["Agreement", "Constraints", "Feasible"])
                ax.xaxis.tick_top()
                ax.tick_params(axis="x", length=0, pad=6)
                ax.spines["bottom"].set_visible(False)
                for i, run in enumerate(study.runs):
                    for j, flag in enumerate(
                        (run.consistent, run.constraints_satisfied, run.feasible)
                    ):
                        text = "Unknown" if flag is None else "Yes" if flag else "No"
                        ax.text(
                            j,
                            i,
                            text,
                            va="center",
                            ha="center",
                            color=NEUTRAL_COLOR if flag is None else item_color(0 if flag else 3),
                        )
                ax.set_xlabel(
                    "Feasibility also requires design bounds. Unknown means no complete check.",
                    labelpad=9,
                    fontsize=10,
                )
            else:
                work = metric == "work"
                title = "Discipline rows evaluated" if work else "Cost at the last verified design"
                for i, run in enumerate(study.runs):
                    value: float | None
                    if work:
                        value = sum(run.rows.values())
                    elif design is not None:
                        if isinstance(run, RunRecord):
                            names = run.design_names
                            x = (
                                None
                                if run.point is None
                                else np.asarray(run.point["point"], dtype=float)[: len(names)]
                            )
                        else:
                            names = (
                                run.design_names
                                if isinstance(run, CoordinationRecord)
                                else tuple(
                                    d[j].name for d in run.problem.designs for j in range(d.width)
                                )
                            )
                            x = run.design
                        if design >= len(names):
                            raise ValueError("Design column exceeds the model width.")
                        title = f"Returned design    /    {names[design]}"
                        value = None if x is None else float(x[design])
                    elif isinstance(run, RunRecord):
                        value = None if run.final is None else float(run.final.objectives[0])
                    else:
                        value = run.objective_value
                    if value is None or not np.isfinite(value):
                        ax.text(
                            0.02,
                            i,
                            "Unavailable",
                            transform=ax.get_yaxis_transform(),
                            va="center",
                            color=NEUTRAL_COLOR,
                        )
                        continue
                    ax.barh(
                        i,
                        value,
                        height=0.38,
                        color=item_color(0) if run.success else "white",
                        hatch=None if run.success else "///",
                        edgecolor=item_color(0),
                        linewidth=1,
                    )
                    ax.annotate(
                        f"{value:.6g}" if not work else f"{value:,}",
                        (value, i),
                        xytext=(6 if value >= 0 else -6, 0),
                        textcoords="offset points",
                        va="center",
                        ha="left" if value >= 0 else "right",
                        fontsize=10,
                    )
                ax.set_title(prefix + title, pad=19)
                ax.axvline(0, color=NEUTRAL_COLOR, lw=0.8)
                ax.margins(x=0.32)
                ax.set_axisbelow(True)
                if not all(r.success for r in study.runs):
                    ax.set_xlabel(
                        "Hatched bars show runs that stopped without success.",
                        labelpad=12,
                        fontsize=10,
                    )
            return PlotResult(fig, (ax,))
        except Exception:
            plt.close(fig)
            raise
