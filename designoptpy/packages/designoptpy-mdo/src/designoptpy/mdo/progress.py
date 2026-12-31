# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare multidisciplinary design optimization runs at equal discipline work.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

A batch becomes visible when all its rows have been checked. Checks can include
solver probes. The best feasible design can differ from the returned design.
Omitted checks can hide intermediate improvements, so the trace breaks at gaps.
Multidisciplinary feasible (MDF) reports the error at the end of each analysis.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.plotting.style import ITEM_LINESTYLES, NEUTRAL_COLOR, figure_style, item_color
from designoptpy.point.plotting import (
    AnimationController,
    AnimationOptions,
    PlotResult,
    plot_create_gif_video_slider,
)

from .archive import CoordinationRecord, RunRecord, record_run
from .details import _limits
from .incumbent import eligible_rows
from .study import Live, Saved, Study


@dataclass(frozen=True)
class _Trace:
    """A missing value between nonconsecutive checks breaks the plotted line."""

    rows: IntArray
    plot_rows: FloatArray
    values: FloatArray
    first: int | None
    work: int
    status: str
    gaps: bool
    tolerance: float
    mdf: bool


def _trace(result: Live | Saved, cost: bool) -> _Trace:
    run = result if isinstance(result, (RunRecord, CoordinationRecord)) else record_run(result)
    samples: dict[int, tuple[int, float]] = {}
    if isinstance(run, RunRecord):
        count = run.n_evaluations
        trials = {t.number: t for t in run.history}
        if run.final is not None:
            trials[run.final.number] = run.final
        if not cost and run.failed_analysis is not None:
            trials[run.failed_analysis.number] = run.failed_analysis
            count += 1
        for number, trial in trials.items():
            value = (
                np.min(trial.objectives[eligible_rows(run, trial)], initial=np.inf)
                if cost
                else np.max(trial.agreement_error)
            )
            samples[number] = trial.discipline_rows, float(value)
    else:
        count = run.final.number if run.final is not None else 0
        steps = {s.number: s for s in run.history}
        if run.final is not None:
            steps[run.final.number] = run.final
        for number, step in steps.items():
            objective = step.objective_value if step.feasible else np.inf
            samples[number] = step.discipline_rows, objective if cost else step.scaled_error

    gaps = len(samples) < count
    if cost:
        # A saved design proves its own cost, but cannot supply a missing batch maximum.
        for design in (run.first_feasible, run.best_feasible):
            if design is not None:
                previous = samples.get(design.number, (0, np.inf))[1]
                samples[design.number] = (
                    design.discipline_rows,
                    min(previous, design.objective_value),
                )
    numbers = sorted(samples)
    rows = np.array([samples[n][0] for n in numbers], dtype=np.int64)
    values = np.array([samples[n][1] for n in numbers], dtype=float)
    if cost:
        values = np.minimum.accumulate(values)
    values[~np.isfinite(values)] = np.nan
    breaks = np.flatnonzero(np.diff(numbers) > 1) + 1
    # A missing y alone extends a post-step to the next retained x.
    # Keep ordered work counts for replay and break both plotted coordinates.
    return _Trace(
        np.insert(rows, breaks, rows[breaks]),
        np.insert(rows.astype(float), breaks, np.nan),
        np.insert(values, breaks, np.nan),
        run.first_feasible.discipline_rows if run.first_feasible is not None else None,
        sum(run.rows.values()),
        run.status.replace("_", " ").capitalize(),
        gaps,
        run.constraint_tolerance if isinstance(run, RunRecord) else run.tolerance,
        run.architecture == "mdf",
    )


def _overlaps(traces: list[_Trace], digits: int) -> list[str]:
    """Group traces that share the same visible rows and rounded values."""
    groups: dict[tuple[tuple[int, str], ...], list[int]] = {}
    for i, trace in enumerate(traces):
        points = tuple(
            (int(x), f"{y:.{digits}g}")
            for x, y in zip(trace.rows, trace.values, strict=True)
            if np.isfinite(y)
        )
        if points:
            groups.setdefault(points, []).append(i)
    tags = [""] * len(traces)
    for group, members in enumerate((v for v in groups.values() if len(v) > 1), 1):
        for i in members:
            tags[i] = f"  [{group}]"
    return tags


@dataclass
class _Series:
    """Show only the checks and stop reason available at the selected work."""

    trace: _Trace
    line: Line2D
    rows: Text
    first: Text
    value: Text
    status: Text
    digits: int

    def draw(self, work: int) -> Sequence[Artist]:
        data = self.trace
        end = int(data.rows.searchsorted(work, side="right"))
        self.line.set_data(data.plot_rows[:end], data.values[:end])
        self.rows.set_text(f"{min(work, data.work):,}")
        seen = data.first is not None and data.first <= work
        self.first.set_text(f"{data.first:,}" if seen else "-")
        last = data.values[end - 1] if end else np.nan
        self.value.set_text(f"{last:.{self.digits}g}" if np.isfinite(last) else "-")
        self.status.set_text(data.status if data.work <= work else "In progress")
        return [self.line, self.rows, self.first, self.value, self.status]


def _series(
    ax: Axes,
    key: Axes,
    labels: tuple[str, ...],
    indices: tuple[int, ...],
    traces: list[_Trace],
    cost: bool,
    extra: float,
) -> list[_Series]:
    """Use a table as the legend so that runs without plotted points stay visible."""
    key.set_axis_off()
    key.set_ylim(len(labels) + 0.55, -0.5)
    digits = 6 if cost else 3
    tags = _overlaps(traces, digits)
    if any(tags):
        key.set_title(
            "Matching bracket numbers identify traces that coincide at the precision shown.",
            fontsize=10,
            pad=6,
        )
    key.set_xlim(-0.02, 8.6 + extra)
    columns = (0.65, 2.45 + extra, 4.1 + extra, 5.85 + extra, 6.25 + extra)
    headings = (
        "Case",
        "Rows",
        "First feasible row",
        "Best cost" if cost else "Last error",
        "Status",
    )
    for j, (x, heading) in enumerate(zip(columns, headings, strict=True)):
        key.text(x, 0, heading, ha="left" if j in (0, 4) else "right", va="center")
    series = []
    for y, (name, i, data, tag) in enumerate(zip(labels, indices, traces, tags, strict=True), 1):
        if y % 2:
            key.axhspan(y - 0.48, y + 0.48, lw=0, color=NEUTRAL_COLOR, alpha=0.055)
        marker = "os^DvP<X>"[i % 9]
        style = ITEM_LINESTYLES[i % len(ITEM_LINESTYLES)]
        (line,) = ax.plot(
            data.plot_rows,
            data.values,
            label=name,
            color=item_color(i),
            linestyle=style,
            marker=marker,
            markersize=4,
            drawstyle="steps-post" if cost else "default",
        )
        key.plot(
            [0.06, 0.3, 0.54],
            [y] * 3,
            color=item_color(i),
            linestyle=style,
            marker=marker,
            markersize=5,
            markevery=[1],
        )
        key.text(columns[0], y, name + tag, va="center", parse_math=False)
        rows, first, value = [key.text(x, y, "", ha="right", va="center") for x in columns[1:4]]
        status = key.text(columns[4], y, "", va="center")
        series.append(_Series(data, line, rows, first, value, status, digits))
    return series


def plot_study_progress[T: Live | Saved](
    study: Study[T],
    *,
    metric: Literal["cost", "agreement"] = "cost",
    labels: Sequence[str] | None = None,
    case_name: str | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
) -> PlotResult | AnimationController:
    """Compare verified designs using cumulative discipline rows.

    The first feasible row counts work through the entire first feasible batch.
    It survives history thinning. Dashes mark missing evidence. Skipped cases
    stay in the study.

    Parameters
    ----------
    study : Study
        Live or archived study with at least one attempted solve.
    metric : {"cost", "agreement"}
        Best feasible cost among retained checks or largest scaled agreement
        error in each retained batch or exchange. The cost view includes the
        first and best feasible designs even when history retention was off.
    labels : sequence of str or None
        Unique attempted case names in display order. None shows all attempts.
        Each case keeps its color and marker from the full study.
    case_name : str or None
        Problem name for the figure title.
    animate : bool
        True enables Point playback at each recorded work count and run stop.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Fixed-scale traces and a table of results at the selected work count.

    Raises
    ------
    ValueError
        No attempted runs, unknown metric or invalid case selection.
    """
    if not study.runs or metric not in ("cost", "agreement"):
        raise ValueError("Select cost or agreement for a nonempty study.")
    cost = metric == "cost"
    names = study.labels if labels is None else tuple(labels)
    if (
        isinstance(labels, str)
        or not names
        or any(name not in study.labels for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Select one or more distinct attempted case labels.")
    indices = tuple(study.labels.index(name) for name in names)
    traces = [_trace(study.runs[i], cost) for i in indices]
    tolerances = {t.tolerance for t in traces}
    frames = sorted({work for t in traces for work in (*t.rows, t.work)})
    values = np.concatenate([t.values for t in traces])
    empty = not np.any(np.isfinite(values))
    tolerance = tolerances.pop() if not empty and not cost and len(tolerances) == 1 else None
    metric_title = "Best verified feasible cost" if cost else "Maximum scaled agreement error"
    heading = f"{case_name}    /    {metric_title}" if case_name else metric_title
    height = 0.30 * (len(traces) + 1)
    plot_height = 0.42 if empty else 3.4
    extra = max(0, max(map(len, names)) - 9) * 0.11
    width = max(9.0 + extra, 0.14 * len(heading))
    with plt.rc_context(figure_style()):
        fig, (ax, key) = plt.subplots(
            2,
            1,
            figsize=(width, plot_height + 1.25 + height),
            layout="constrained",
            height_ratios=(plot_height, height),
        )
        try:
            series = _series(ax, key, names, indices, traces, cost, extra)
            _limits(ax, values, tolerance)
            ax.set_xlabel(
                "Cumulative discipline rows (one row per sample evaluated by a discipline)"
            )
            ax.set_ylabel("Best cost" if cost else "Scaled error")
            if empty:
                ax.set_axis_off()
                ax.text(
                    0.5,
                    0.35,
                    "No verified feasible design" if cost else "No finite agreement checks",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                )
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
            ax.set_xlim(0, max(1, frames[-1]) * 1.025)
            ax.autoscale_view()
            ax.set_autoscale_on(False)
            note = (
                "Feasible designs meet bounds, constraints and agreement. "
                "Solver probes can also be feasible."
                if cost
                else "One maximum per batch or exchange. Solver probes can raise the error."
            )
            if not cost and any(t.mdf for t in traces):
                note += " MDF uses end-of-solve errors."
            guides = []
            if tolerance is not None:
                guides.append(f"Study tolerance {tolerance:.3g} (dotted)")
            if ax.get_yscale() == "symlog":
                guides.append("Log scale, linear near zero")
            if animate:
                guides.append("Vertical line at current work")
            if any(t.gaps for t in traces):
                guides.append("Partial history")
            if guides:
                note += ("    /    " if cost else "\n") + "    /    ".join(guides)
            if not empty:
                ax.set_title(note, fontsize=10, pad=10, linespacing=1.5)
            title = fig.suptitle(heading, parse_math=False)
            cursor = ax.axvline(
                0, color=NEUTRAL_COLOR, lw=1.2, alpha=0.42, visible=animate and not empty
            )

            def draw(frame: int) -> Sequence[Artist]:
                work = int(frames[frame])
                if animate:
                    title.set_text(f"{heading}    /    {work:,} rows")
                    cursor.set_xdata([work, work])
                return [title, cursor, *(a for s in series for a in s.draw(work))]

            if animate:
                return plot_create_gif_video_slider(
                    fig, len(frames), draw, animation_options=animation_options
                )
            draw(len(frames) - 1)
            return PlotResult(fig, (ax, key))
        except Exception:
            plt.close(fig)
            raise
