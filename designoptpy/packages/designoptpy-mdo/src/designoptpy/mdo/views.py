# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Inspect the wiring, trial equations and decisions of multidisciplinary design optimization.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The plots use stored data. An exchange is one submitted design and a check of
its equations. Some methods check every system trial, including derivative
probes. Others submit a design only after a complete coordination sweep.
A feasible exchange alone cannot certify optimality.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from designoptpy.core.arrays import FloatArray
from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_style, item_color
from designoptpy.point.plotting import (
    AnimationController,
    AnimationOptions,
    PlotResult,
    plot_create_gif_video_slider,
)

from .archive import RunRecord, record_run
from .coordination import CoordinationResult
from .formulation import MdoResult
from .problem import Problem

if TYPE_CHECKING:
    from .archive import CoordinationRecord


def plot_connections(model: Problem | RunRecord | CoordinationRecord) -> PlotResult:
    """Show each discipline's inputs and outputs in local column order.

    Parameters
    ----------
    model : Problem, RunRecord or CoordinationRecord
        Model or recorded model layout. Requires no evaluations.

    Returns
    -------
    PlotResult
        One row per discipline, in declaration order. Numbers are zero-based.

    Raises
    ------
    ValueError
        A recorded discipline has an invalid layout.
    """
    if isinstance(model, Problem):
        labels = tuple(q[j].name for q in model.designs + model.outputs for j in range(q.width))
        layout = [
            (d.name, model.input_columns(d), model.output_columns(d)) for d in model.disciplines
        ]
        width = model.design_width
    else:
        labels = model.design_names + model.output_names
        width = len(model.design_names)
        layout = []
        entries = model.settings.get("disciplines")
        if not isinstance(entries, (tuple, list)):
            raise ValueError("Missing discipline layout.")
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ValueError("Invalid discipline layout.")
            columns: list[tuple[int, ...]] = []
            for kind in ("inputs", "outputs"):
                indices = entry.get(kind)
                if not isinstance(indices, (list, tuple)):
                    raise ValueError("Missing discipline columns.")
                group = tuple(i for i in indices if isinstance(i, int) and 0 <= i < len(labels))
                if len(group) != len(indices):
                    raise ValueError("Unknown discipline column.")
                columns.append(group)
            layout.append((str(entry["name"]), columns[0], columns[1]))
    rows = len(layout)
    n_in = max(len(inputs) for _, inputs, _ in layout)
    n_out = max(len(outputs) for _, _, outputs in layout)
    cols = n_in + n_out
    left = max(1.5, max(len(name) for name, _, _ in layout) * 0.12)
    cell = max(0.9, max(map(len, labels)) * 0.11 + 0.35)
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(
            figsize=(max(6.6, left + cols * cell + 0.6), 2.1 + 0.54 * rows), layout="constrained"
        )
        ax.set_xlim(-left / cell, cols)
        ax.set_ylim(rows + 0.3, -1.45)
        ax.set_axis_off()
        ax.set_title("Discipline connections in declaration order", pad=10)
        ax.text(-left / cell, -0.42, "Discipline", va="center")
        for label, count, offset in (("Input", n_in, 0), ("Output", n_out, n_in)):
            for j in range(count):
                ax.text(offset + j + 0.16, -0.42, f"{label} {j}", ha="left", va="center")
        ax.axhline(0, color=NEUTRAL_COLOR, lw=0.85)
        if n_in:
            ax.plot([n_in, n_in], [-0.8, rows], color=NEUTRAL_COLOR, lw=0.85)
        for row, (name, inputs, outputs) in enumerate(layout):
            ax.text(-left / cell, row + 0.5, name, va="center")
            ax.axhline(row + 1, color=NEUTRAL_COLOR, lw=0.5, alpha=0.35)
            for offset, positions, count in ((0, inputs, n_in), (n_in, outputs, n_out)):
                for j in range(len(positions), count):
                    ax.text(
                        offset + j + 0.19,
                        row + 0.5,
                        "-",
                        ha="center",
                        va="center",
                        color=NEUTRAL_COLOR,
                    )
                for j, index in enumerate(positions):
                    ax.plot(
                        offset + j + 0.19,
                        row + 0.5,
                        marker="o" if index < width else "s",
                        color=item_color(0 if index < width else 3),
                        markersize=5,
                    )
                    ax.text(
                        offset + j + 0.31,
                        row + 0.5,
                        labels[index],
                        ha="left",
                        va="center",
                        color=item_color(0 if index < width else 3),
                        parse_math=False,
                    )
        for k, key in enumerate(("Design input", "Discipline response")):
            ax.plot(
                [], [], marker=("o", "s")[k], linestyle="none", color=item_color(3 * k), label=key
            )
        ax.legend(loc="upper center", ncols=2, frameon=False, borderaxespad=0)
        ax.text(
            0.5,
            -0.02,
            "Matching names show data reuse."
            + (
                " A dash marks an unused slot."
                if any(len(i) < n_in or len(o) < n_out for _, i, o in layout)
                else ""
            ),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=10,
            color=NEUTRAL_COLOR,
        )
        return PlotResult(fig, (ax,))


type _Series = tuple[str, FloatArray]


def _progress(
    name: str,
    unit: str,
    numbers: Sequence[int],
    primary: Sequence[_Series],
    errors: Sequence[_Series],
    tolerance: float,
    captions: Sequence[str],
    animate: bool,
    animation_options: AnimationOptions | None,
    *,
    show_margin: bool = False,
) -> PlotResult | AnimationController:
    """Keep the original numbers on both axes and all rows of one batch together."""
    x = np.asarray(numbers)
    ends = np.flatnonzero(np.r_[x[1:] != x[:-1], True]) + 1
    continuous = bool(np.all(np.diff(x) == 1))
    with plt.rc_context(figure_style()):
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(7.5, 5.6), layout="constrained")
        top, bottom = axes
        lines: list[tuple[Line2D, FloatArray]] = []
        for ax, series in zip((top, bottom), (primary, errors), strict=True):
            for i, (label, values) in enumerate(series):
                (line,) = ax.plot(
                    x,
                    values,
                    label=label,
                    color=NEUTRAL_COLOR if ax is top and len(series) == 1 else item_color(i * 3),
                    marker=("o", "s")[i],
                    markerfacecolor="none" if i else "auto",
                    markersize=(3.5 if i else 2.5) if len(x) > 50 else (7 if i else 4),
                    linestyle=("-", "--")[i] if continuous else "none",
                )
                lines.append((line, values))
            ax.grid(axis="y", alpha=0.24)
            ax.margins(y=0.15)
        if len(primary) > 1:
            top.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
        top.set_ylabel(primary[0][0] if len(primary) == 1 else "Cost")
        if show_margin:
            top.axhline(0, color=NEUTRAL_COLOR, linestyle=":", lw=1.5, zorder=1)
            margin_label = top.set_title("", loc="left", fontsize=10, pad=8)
        bottom.set_ylabel("Maximum error")
        bottom.axhline(
            tolerance,
            linestyle=":",
            color=NEUTRAL_COLOR,
            lw=1.6,
            label=f"Tolerance {tolerance:.2g}",
            zorder=1,
        )
        bottom.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            ncols=len(errors) + 1,
            frameon=False,
            columnspacing=1.2,
            handletextpad=0.5,
        )
        if tolerance > 0 and any(np.max(y) > 100 * tolerance for _, y in errors):
            bottom.set_yscale("symlog", linthresh=tolerance)
            bottom.set_ylabel("Maximum error\n(linear near zero)")
        if continuous:
            stride = 1 if len(x) <= 10 else int(np.ceil(len(x) / 8))
            ticks = x[::stride]
            if ticks[-1] != x[-1]:
                if x[-1] - ticks[-1] < stride / 2:
                    ticks = ticks[:-1]
                ticks = np.append(ticks, x[-1])
            bottom.set_xticks(ticks)
        else:
            bottom.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        for ax in (top, bottom):
            ax.autoscale_view()
            ax.set_autoscale_on(False)
        if bottom.get_yscale() == "symlog":
            bottom.set_ylim(bottom=-0.48 * tolerance)
            high = bottom.get_ylim()[1]
            stride = max(1, int(np.ceil((np.log10(high) - np.log10(tolerance)) / 5)))
            with np.errstate(over="ignore"):
                levels = 10.0 ** (np.log10(tolerance) + np.arange(6) * stride)
            bottom.set_yticks(np.r_[0, levels[levels <= high]])
        elif 0 < bottom.get_ylim()[1] < 0.001:
            if bottom.get_ylim()[1] <= 1.5 * tolerance:
                bottom.set_yticks([0, tolerance / 2, tolerance])
            else:
                bottom.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            bottom.yaxis.set_major_formatter(FormatStrFormatter("%.3g"))
        header = fig.suptitle("")
        footer = bottom.set_xlabel("", labelpad=7, linespacing=1.55, fontsize=10)

        def draw(frame: int) -> Sequence[Artist]:
            stop = ends[frame]
            for line, values in lines:
                line.set_data(x[:stop], values[:stop])
            header.set_text(f"{name}     /     {unit} {x[stop - 1]}")
            footer.set_text(captions[frame])
            artists: list[Artist] = [header, footer, *(line for line, _ in lines)]
            if show_margin:
                margin = primary[0][1][stop - 1]
                verdict = (
                    "Budgets and inequalities met within"
                    if margin >= -tolerance
                    else "Budget or inequality violated beyond"
                )
                margin_label.set_text(
                    f"Margin {margin:+.3g}    /    {verdict} tolerance {tolerance:.2g}"
                )
                artists.append(margin_label)
            return artists

        if animate:
            return plot_create_gif_video_slider(
                fig, len(ends), draw, animation_options=animation_options
            )
        draw(len(ends) - 1)
        return PlotResult(fig, (top, bottom))


def plot_equation_progress(
    result: MdoResult | RunRecord,
    *,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
) -> PlotResult | AnimationController:
    """Compare scaled physics and target errors at the optimizer's trial states.

    Parameters
    ----------
    result : MdoResult or RunRecord
        Simultaneous analysis and design (SAND) or all-at-once (AAO) run.
    animate : bool
        True enables one frame per retained batch, including solver probes.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Objective and largest absolute error per equation family.

    Raises
    ------
    ValueError
        No full-state trial history is available.
    """
    run = result if isinstance(result, RunRecord) else record_run(result)
    if run.architecture not in ("sand", "aao") or not run.history:
        raise ValueError("Supply a SAND or AAO run with recorded evaluations.")
    trials = run.history
    governing = np.abs(np.concatenate([t.scaled_governing for t in trials]))
    errors: list[_Series] = [("Governing equations", np.max(governing, axis=1))]
    labels = run.governing_names
    combined = governing
    if run.architecture == "aao" and run.coupling_names:
        agreement = np.abs(np.concatenate([t.scaled_consistency for t in trials]))
        errors.append(("Target gaps", np.max(agreement, axis=1)))
        combined = np.column_stack((governing, agreement))
        labels = labels + tuple(f"Target gap {name}" for name in run.coupling_names)
    captions = []
    pos = 0
    for trial in trials:
        batch = combined[pos : pos + len(trial.packed)]
        pos += len(batch)
        j = int(np.argmax(batch)) % len(labels)
        largest = float(np.max(batch))
        verdict = "within" if largest <= run.constraint_tolerance else "above"
        equation = labels[j]
        if j < len(run.governing_names):
            discipline, _, label = equation.partition(":")
            equation = f"Discipline {discipline}    /    Equation {label}"
        scope = f"Governing equations {largest:.3g}"
        if len(errors) > 1:
            scope = (
                f"Governing equations {np.max(batch[:, : governing.shape[1]]):.3g}    "
                f"Target gaps {np.max(batch[:, governing.shape[1] :]):.3g}"
            )
        captions.append(
            "Evaluation batch (includes solver probes)\n"
            f"Largest scaled error    /    {equation}\n"
            f"{scope}    /    Maximum error {verdict} tolerance"
        )
    return _progress(
        run.architecture.upper(),
        "Evaluation batch",
        [t.number for t in trials for _ in t.packed],
        [("Trial objective", np.concatenate([t.objectives for t in trials]))],
        errors,
        run.constraint_tolerance,
        captions,
        animate,
        animation_options,
    )


def plot_coordination_progress(
    result: CoordinationResult | CoordinationRecord,
    *,
    metric: str | None = None,
    component: int | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
) -> PlotResult | AnimationController:
    """Relate a system decision to the exact checks at each coordination exchange.

    Parameters
    ----------
    result : CoordinationResult or CoordinationRecord
        Live or saved distributed run with retained exchanges.
    metric : str or None
        Step metric for the upper panel. None shows verified cost and any cost prediction.
    component : int or None
        Zero-based index of a flattened vector or matrix metric. Required for multiple entries.
    animate : bool
        True enables a slider with one frame per retained exchange.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Selected quantity, scaled agreement error and original constraint violation.

    Raises
    ------
    ValueError
        The run has no history or the selected metric is unavailable.
    """
    steps = result.history
    if not steps:
        raise ValueError("Supply a coordination run with retained exchanges.")
    if metric is None and component is not None:
        raise ValueError("Select a metric for this component.")
    primary = [("Verified cost", np.array([s.objective_value for s in steps]))]
    if metric is not None:
        values = []
        for step in steps:
            if metric not in step.metrics:
                raise ValueError(f"No {metric} in exchange {step.number}.")
            row = np.asarray(step.metrics[metric]).ravel()
            if component is None and row.size != 1:
                raise ValueError("Select a component of this metric.")
            index = 0 if component is None else component
            if not 0 <= index < row.size:
                raise ValueError("Metric component outside the recorded range.")
            values.append(row[index])
        label = metric.replace("_", " ").capitalize()
        if metric == "minimum_margin":
            label = "Minimum local margin"
        if component is not None:
            label += f" [{component}]"
        primary = [(label, np.asarray(values))]
    elif all("predicted_cost" in s.metrics for s in steps):
        primary.append(("Predicted cost", np.array([s.metrics["predicted_cost"] for s in steps])))
    captions = []
    unit = "Coordination sweep"
    if result.architecture in ("co1", "co2", "qsd", "aso"):
        unit = "Coordination exchange (includes system trials)"
    for step in steps:
        if step.feasible:
            status = "Design feasible"
            if step.scaled_error == step.violation == 0:
                status += " (both errors zero)"
        elif step.scaled_error > result.tolerance and step.violation > result.tolerance:
            status = "Both errors above tolerance"
        elif step.scaled_error > result.tolerance:
            status = "Discrepancy above tolerance"
        elif step.violation > result.tolerance:
            status = "Original constraints violated"
        else:
            status = "Design outside bounds"
        captions.append(f"{unit}\n{status}    /    {step.discipline_rows} discipline rows so far")
    return _progress(
        result.architecture.upper(),
        "Sweep" if unit == "Coordination sweep" else "Exchange",
        [s.number for s in steps],
        primary,
        [
            ("Scaled discrepancy", np.array([s.scaled_error for s in steps])),
            ("Original constraint violation", np.array([s.violation for s in steps])),
        ],
        result.tolerance,
        captions,
        animate,
        animation_options,
        show_margin=result.architecture == "qsd" and metric == "minimum_margin",
    )
