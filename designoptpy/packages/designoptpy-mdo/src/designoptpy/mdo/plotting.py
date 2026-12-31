# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Replay multidisciplinary design optimization (MDO) from recorded values.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

The plots use the same numerical records for live and saved results. They never
call a discipline. Each frame selects one retained sweep or evaluation batch.
The horizontal positions keep the original numbers, including gaps in the history.
A solver may probe many designs without accepting a step. An evaluation therefore
says nothing about acceptance or the design that the solver ultimately returns.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from designoptpy.core.arrays import BoolArray, FloatArray
from designoptpy.core.plotting.style import (
    NEUTRAL_COLOR,
    figure_size,
    figure_style,
    item_color,
)
from designoptpy.mdo.analysis import AnalysisResult
from designoptpy.mdo.archive import RunRecord, TrialRecord, record_run
from designoptpy.mdo.formulation import MdoResult
from designoptpy.point.plotting import (
    AnimationController,
    AnimationOptions,
    PlotResult,
    plot_create_gif_video_slider,
    plot_session,
)

from .details import plot_method_details
from .diagrams import plot_execution, plot_hierarchy, plot_xdsm
from .progress import plot_study_progress
from .study_plot import plot_study
from .views import plot_connections, plot_coordination_progress, plot_equation_progress

__all__ = [
    "plot_connections",
    "plot_consistency_progress",
    "plot_coordination_progress",
    "plot_coupling_progress",
    "plot_equation_progress",
    "plot_execution",
    "plot_hierarchy",
    "plot_mdo_progress",
    "plot_method_details",
    "plot_session",
    "plot_study",
    "plot_study_progress",
    "plot_work_comparison",
    "plot_xdsm",
]

type _Run = MdoResult | AnalysisResult | RunRecord
type _Series = tuple[str, FloatArray]


def _record(result: _Run) -> RunRecord:
    return result if isinstance(result, RunRecord) else record_run(result)


def _trials(result: MdoResult | RunRecord) -> tuple[RunRecord, tuple[TrialRecord, ...]]:
    run = _record(result)
    if run.architecture == "analysis" or not run.history:
        raise ValueError("Supply a solve with retained evaluations.")
    return run, run.history


def _start_label(run: RunRecord) -> str:
    """Distinguish small teaching problems with different starting designs or targets."""
    names = run.design_names + run.coupling_names
    design = run.settings.get("initial_design")
    couplings = run.settings.get("initial_couplings")
    if not isinstance(design, (tuple, list)) or not isinstance(couplings, (tuple, list)):
        return ""
    values = (*design, *couplings)
    if len(values) != len(names):
        return ""
    pairs = [
        f"{name} = {value:g}"
        for name, value in zip(names, values, strict=True)
        if isinstance(value, (int, float))
    ]
    label = ",  ".join(pairs)
    return label if len(label) <= 32 else ""


def _number(value: float, *, log_tick: bool = False) -> str:
    """Use powers of ten to match the tick labels on logarithmic axes."""
    if not np.isfinite(value):
        return "unavailable"
    text = f"{value:.2e}" if value > 0 and (log_tick or value < 0.001) else f"{value:.3g}"
    if "e" not in text:
        return text
    factor, exponent = text.split("e")
    prefix = "" if float(factor) == 1 else rf"{float(factor):g} \times "
    return rf"${prefix}10^{{{int(exponent)}}}$"


def _timeline(
    *,
    title: str,
    unit: str,
    numbers: Sequence[int],
    top_label: str,
    series: Sequence[_Series],
    bottom_label: str,
    measure: FloatArray,
    tolerance: float | None,
    animate: bool,
    animation_options: AnimationOptions | None,
    sweep_limit: int | None = None,
    start_label: str = "",
    mismatch: BoolArray | None = None,
    mismatch_tolerance: float = 0.0,
) -> PlotResult | AnimationController:
    """Give all rows of one batch a single frame and common limits throughout playback."""
    x = np.asarray(numbers)
    ends = np.flatnonzero(np.r_[x[1:] != x[:-1], True]) + 1
    # Lines would connect unrelated batch members or bridge missing observations.
    continuous = bool(np.all(np.diff(x) == 1))
    with plt.rc_context(figure_style()):
        fig, (top, bottom) = plt.subplots(
            2, 1, sharex=True, figsize=figure_size("iso_landscape"), layout="constrained"
        )
        lines: list[tuple[Line2D, FloatArray]] = []
        for i, (label, values) in enumerate(series):
            (line,) = top.plot(
                x,
                values,
                label=label,
                color=item_color(3 * i),
                marker=("o", "s")[i],
                linestyle=("-", "--")[i] if continuous else "none",
                markersize=7 if i else 4,
                markerfacecolor="none" if i else item_color(0),
            )
            lines.append((line, values))
        if mismatch is not None and np.any(mismatch):
            mismatched = np.where(mismatch, series[0][1], np.nan)
            (marks,) = top.plot(
                x,
                mismatched,
                linestyle="none",
                marker="D",
                markersize=6,
                markerfacecolor="none",
                color=item_color(3),
                label=f"Scaled error above {_number(mismatch_tolerance)}",
            )
            lines.append((marks, mismatched))
        if len(lines) > 1:
            top.legend(
                loc="lower left" if start_label else "lower center",
                bbox_to_anchor=(0 if start_label else 0.5, 1),
                ncols=2,
                frameon=False,
            )
        if start_label:
            top.set_title(
                f"Start    {start_label}",
                color=NEUTRAL_COLOR,
                fontsize=10,
                loc="left",
                pad=31 if len(lines) > 1 else 10,
            )
        if len(top_label) == 1:
            top.set_ylabel(top_label, rotation=0, va="center", labelpad=12)
        else:
            top.set_ylabel(top_label)
        (trace,) = bottom.plot(
            x,
            measure,
            color="black" if tolerance is not None else item_color(0),
            marker="o",
            markersize=4,
            linestyle="-" if continuous else "none",
        )
        lines.append((trace, measure))
        if tolerance is not None:
            bottom.axhline(tolerance, color=NEUTRAL_COLOR, linestyle="--", linewidth=1.35, zorder=1)
            # A zero is a measured value. A logarithmic scale alone would hide it.
            if tolerance > 0 and np.max(measure) > 100 * tolerance:
                if np.all(measure > 0):
                    bottom.set_yscale("log")
                else:
                    bottom.set_yscale("symlog", linthresh=tolerance)
        bottom.set_ylabel(bottom_label)
        bottom.set_xlabel(
            unit if sweep_limit is not None else "Evaluation batch (includes solver probes)"
        )
        for ax in (top, bottom):
            ax.grid(axis="y", alpha=0.25)
            ax.margins(y=0.15)
        if len(ends) <= 10 and continuous:
            bottom.set_xticks(x)
        elif continuous:
            step = int(np.ceil((x[-1] - x[0]) / 7))
            ticks = np.arange(x[0], x[-1] + 1, step)
            if ticks[-1] != x[-1]:
                if x[-1] - ticks[-1] < step / 2:
                    ticks = ticks[:-1]
                ticks = np.append(ticks, x[-1])
            bottom.set_xticks(ticks)
        else:
            bottom.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        for ax in (top, bottom):
            ax.autoscale_view()
            ax.set_autoscale_on(False)
        if tolerance is not None and bottom.get_yscale() == "log":
            # Anchor one tick at the threshold. Leave room between adjacent labels.
            low, high = np.log10(bottom.get_ylim())
            threshold = np.log10(tolerance)
            top_power = min(high, np.log10(np.max(measure)))
            step = max(1, int(np.ceil((high - low) / 4)))
            count = int(np.ceil((top_power - threshold) / step))
            powers = threshold + np.arange(int(np.ceil((low - threshold) / step)), count + 1) * step
            with np.errstate(over="ignore", under="ignore"):
                levels = np.power(10.0, powers)
            levels = levels[np.isfinite(levels) & (levels > 0)]
            bottom.set_yticks(levels, labels=[_number(value, log_tick=True) for value in levels])
        header = fig.suptitle("")
        detail = bottom.set_title("", loc="left", pad=10)

        def draw(frame: int) -> Sequence[Artist]:
            """Reveal the selected prefix without refitting the axes to it."""
            stop = ends[frame]
            for line, values in lines:
                line.set_data(x[:stop], values[:stop])
            heading = f"{title}     /     {unit} {x[stop - 1]}"
            if tolerance is not None:
                start = ends[frame - 1] if frame else 0
                worst = np.max(measure[start:stop])
                if sweep_limit is not None:
                    if worst <= tolerance:
                        heading += "     /     Converged"
                    elif x[stop - 1] == sweep_limit:
                        heading += "     /     Sweep limit reached"
                    else:
                        heading += "     /     In progress"
                scope = "Max. over group" if sweep_limit is not None else "Max. over all couplings"
                state = "within" if worst <= tolerance else "above"
                if not np.isfinite(worst):
                    state = "unchecked against"
                detail.set_text(
                    f"{scope} = {_number(worst)}   /   "
                    f"{state} tolerance {_number(tolerance)} (dashed)"
                )
            else:
                detail.set_text(f"{int(measure[stop - 1])} discipline rows so far")
            header.set_text(heading)
            return [header, detail, *(line for line, _ in lines)]

        if animate:
            return plot_create_gif_video_slider(
                fig, len(ends), draw, animation_options=animation_options
            )
        draw(len(ends) - 1)
        return PlotResult(fig, (top, bottom))


def plot_coupling_progress(
    result: AnalysisResult | MdoResult | RunRecord,
    *,
    evaluation: int | None = None,
    group: int | None = None,
    row: int = 0,
    component: int = 0,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
) -> PlotResult | AnimationController:
    """Show one feedback component before and after each coupled analysis sweep.

    The lower panel shows the largest scaled equation error in the whole group.

    Parameters
    ----------
    result : AnalysisResult, MdoResult or RunRecord
        A coupled analysis or a multidisciplinary feasible (MDF) run with retained sweeps.
    evaluation : int or None
        Original evaluation batch number for MDF, including a failed analysis.
        Omit for a standalone analysis.
    group : int or None
        Zero-based group in evaluation order. None selects the first feedback group.
    row, component : int
        Original zero-based design row and feedback column in the selected group.
    animate : bool
        True enables replay with one frame per retained sweep.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Still figure or replay.

    Raises
    ------
    ValueError
        No matching sweeps or feedback component exist.
    """
    run = _record(result)
    trial: TrialRecord | None
    if run.architecture == "analysis" and evaluation is None and run.history:
        trial = run.history[0]
    elif run.architecture == "mdf" and evaluation is not None:
        trial = next((t for t in run.history if t.number == evaluation), None)
        if run.failed_analysis is not None and run.failed_analysis.number == evaluation:
            trial = run.failed_analysis
        if trial is None:
            raise ValueError("Select a retained MDF evaluation batch.")
    else:
        raise ValueError("Supply one coupled analysis or select an MDF evaluation batch.")
    if group is None:
        group = next((i for i, names in enumerate(run.groups) if names), -1)
    if not 0 <= group < len(run.groups) or not 0 <= component < len(run.groups[group]):
        raise ValueError("Select a feedback group and one of its components.")
    numbers: list[int] = []
    before: list[float] = []
    after: list[float] = []
    errors: list[float] = []
    for sweep in trial.sweeps:
        if sweep.group != group:
            continue
        indices = np.flatnonzero(sweep.rows == row)
        if indices.size:
            k = indices[0]
            numbers.append(sweep.number)
            before.append(sweep.incoming[k, component])
            after.append(sweep.outgoing[k, component])
            errors.append(sweep.scaled_error[k])
    if not numbers:
        raise ValueError("No sweeps for this row and group. Check retain_sweeps and history_limit.")
    settings = run.settings["analysis"]
    if trial.fallback:
        method_settings = run.settings["method"]
        if isinstance(method_settings, Mapping):
            settings = method_settings["fallback"]
    limit = settings.get("max_sweeps") if isinstance(settings, Mapping) else None
    if not isinstance(settings, Mapping) or not isinstance(limit, int):
        raise ValueError("Missing analysis settings.")
    method = str(settings["method"]).title()
    return _timeline(
        title=method if evaluation is None else f"MDF batch {evaluation} ({method})",
        sweep_limit=limit,
        unit="Sweep",
        numbers=numbers,
        top_label=run.groups[group][component],
        series=(("Incoming", np.array(before)), ("Updated", np.array(after))),
        bottom_label="Scaled error",
        measure=np.array(errors),
        tolerance=float(str(settings["tolerance"])),
        animate=animate,
        animation_options=animation_options,
    )


def plot_consistency_progress(
    result: MdoResult | RunRecord,
    *,
    component: int = 0,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
) -> PlotResult | AnimationController:
    """Compare a target with its computed response in individual discipline feasible (IDF) runs.

    Parameters
    ----------
    result : MdoResult or RunRecord
        IDF solve with retained evaluation batches.
    component : int
        Zero-based component in coupling order. The lower panel includes all components.
    animate : bool
        True enables replay.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Still figure or replay.

    Raises
    ------
    ValueError
        No matching IDF history or coupling exists.
    """
    run, trials = _trials(result)
    if run.architecture != "idf" or not 0 <= component < len(run.coupling_names):
        raise ValueError("Select a coupling component of an IDF run.")
    target = np.concatenate([t.packed[:, len(run.design_names) + component] for t in trials])
    name = run.coupling_names[component]
    column = len(run.design_names) + run.output_names.index(name)
    response = np.concatenate([t.values[:, column] for t in trials])
    return _timeline(
        title="IDF consistency",
        unit="Evaluation batch",
        numbers=[t.number for t in trials for _ in t.packed],
        top_label=name,
        series=(("Target", target), ("Response", response)),
        bottom_label="Scaled error",
        measure=np.concatenate([t.scaled_error for t in trials]),
        tolerance=run.constraint_tolerance,
        animate=animate,
        animation_options=animation_options,
    )


def plot_mdo_progress(
    result: MdoResult | RunRecord,
    *,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
) -> PlotResult | AnimationController:
    """Show trial costs and the cumulative number of discipline rows evaluated.

    Parameters
    ----------
    result : MdoResult or RunRecord
        Solve with retained evaluation batches. Costs can include infeasible trials.
    animate : bool
        True enables replay.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Still figure or replay.

    Raises
    ------
    ValueError
        No solve history is available.
    """
    run, trials = _trials(result)
    return _timeline(
        title=f"{run.architecture.upper()} trials",
        unit="Evaluation batch",
        numbers=[t.number for t in trials for _ in t.packed],
        top_label="Objective",
        series=(("Objective", np.concatenate([t.objectives for t in trials])),),
        bottom_label="Cumulative\ndiscipline rows",
        start_label=_start_label(run),
        mismatch=np.concatenate([~t.converged for t in trials])
        if run.architecture == "idf"
        else None,
        mismatch_tolerance=run.constraint_tolerance,
        measure=np.array([t.discipline_rows for t in trials for _ in t.packed], dtype=float),
        tolerance=None,
        animate=animate,
        animation_options=animation_options,
    )


def plot_work_comparison(mdf: MdoResult | RunRecord, idf: MdoResult | RunRecord) -> PlotResult:
    """Compare actual model rows for two architectures, including verification work.

    Parameters
    ----------
    mdf, idf : MdoResult or RunRecord
        A multidisciplinary feasible (MDF) and an IDF solve on the same disciplines.

    Returns
    -------
    PlotResult
        Grouped horizontal bars. Counts measure work, not solution quality.

    Raises
    ------
    ValueError
        The architectures or discipline names do not match.
    """
    left, right = _record(mdf), _record(idf)
    if (
        left.architecture != "mdf"
        or right.architecture != "idf"
        or left.rows.keys() != right.rows.keys()
    ):
        raise ValueError("Supply an MDF run and an IDF run with matching disciplines.")
    names = tuple(left.rows)
    positions = np.arange(len(names))
    width, height = figure_size("double_landscape")
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(
            figsize=(width, max(height, 0.65 * len(names) + 1.4)), layout="constrained"
        )
        start = _start_label(left)
        if (
            start
            and start == _start_label(right)
            and all(
                left.settings[key] == right.settings[key]
                for key in ("initial_design", "initial_couplings")
            )
        ):
            fig.suptitle(f"Discipline work   /   Shared start   {start}")
        else:
            fig.suptitle("Work by architecture")
        for i, run in enumerate((left, right)):
            bars = ax.barh(
                positions + (i - 0.5) * 0.34,
                [run.rows[name] for name in names],
                height=0.3,
                label=f"{run.architecture.upper()} ({sum(run.rows.values())} rows)",
                color=item_color(3 * i),
                hatch=("", "//")[i],
                edgecolor="white",
                linewidth=0.5,
            )
            ax.bar_label(bars, padding=4)
        ax.set_yticks(positions, names)
        ax.invert_yaxis()
        ax.margins(x=0.2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
        ax.set_ylabel("Discipline")
        ax.set_xlabel("Discipline rows evaluated")
        return PlotResult(fig, (ax,))
