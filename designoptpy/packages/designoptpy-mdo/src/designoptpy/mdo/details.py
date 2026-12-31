# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Replay the numerical decisions of multidisciplinary design optimization (MDO).

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

One frame represents one retained evaluation batch or coordination exchange.
A batch can contain derivative probes. An exchange may be a system trial.
Neither is necessarily an accepted optimizer step. The lower panel can show
a nested history. In that case it starts again at each new frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

from designoptpy.core.arrays import FloatArray
from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_style, item_color
from designoptpy.core.validation import validate_integer
from designoptpy.point.plotting import (
    AnimationController,
    AnimationOptions,
    PlotResult,
    plot_create_gif_video_slider,
)

from .archive import CoordinationRecord, RunRecord, record_run
from .coordination import CoordinationResult
from .formulation import MdoResult


@dataclass(frozen=True)
class _Panel:
    """Traces over outer steps, or one sequence of nested observations per step."""

    label: str
    series: tuple[tuple[str, FloatArray], ...] = ()
    tolerance: float | None = None
    inner: tuple[tuple[FloatArray, FloatArray], ...] = ()
    inner_label: str = ""


def _one(label: str, values: FloatArray, tolerance: float | None = None) -> _Panel:
    return _Panel(label, (("", values),), tolerance)


def _column(labels: Sequence[str], component: int) -> str:
    if component >= len(labels):
        raise ValueError(f"Select a component below {len(labels)}.")
    return labels[component]


def _monolithic(
    run: RunRecord, component: int, row: int, group: int | None
) -> tuple[str, FloatArray, _Panel, _Panel]:
    trials = run.history
    if run.failed_analysis is not None:
        trials = (*trials, run.failed_analysis)
    trials = tuple(t for t in trials if row < len(t.packed))
    if not trials or run.architecture == "analysis":
        raise ValueError("Select a retained optimization batch row.")
    x = np.array([t.number for t in trials], dtype=float)
    if run.architecture == "mdf":
        if group is None:
            group = next((i for i, names in enumerate(run.groups) if names), -1)
        if not 0 <= group < len(run.groups) or not run.groups[group]:
            raise ValueError("Select a feedback group for the nested analysis.")
        nested = []
        for trial in trials:
            numbers, errors = [], []
            for sweep in trial.sweeps:
                positions = np.flatnonzero(sweep.rows == row)
                if sweep.group == group and positions.size:
                    numbers.append(sweep.number)
                    errors.append(sweep.scaled_error[positions[0]])
            nested.append((np.asarray(numbers, dtype=float), np.asarray(errors)))
        if not any(len(n) for n, _ in nested):
            raise ValueError("The selected feedback group needs retained sweeps.")
        top = _one("Total sweeps", np.array([t.sweep_counts[row] for t in trials]))
        bottom = _Panel(
            "Max. scaled error",
            tolerance=run.constraint_tolerance,
            inner=tuple(nested),
            inner_label=f"Inner sweep in group {group} of this batch",
        )
        return f"Feedback group {group}", x, top, bottom

    if run.architecture == "idf":
        output = _column(run.coupling_names, component)
        label = f"Coupling {output}"
        index = len(run.design_names) + run.output_names.index(output)
        top = _Panel(
            "Response",
            (
                (
                    "Target",
                    np.array([t.packed[row, component - len(run.coupling_names)] for t in trials]),
                ),
                ("Computed", np.array([t.values[row, index] for t in trials])),
            ),
        )
        scaled = np.array([t.scaled_consistency[row, component] for t in trials])
        lower_label = "Absolute scaled gap"
    else:
        labels = run.governing_names
        if run.architecture == "aao":
            labels += tuple(f"Target gap {name}" for name in run.coupling_names)
        label = _column(labels, component)
        if component < len(run.governing_names):
            raw = np.array([t.governing[row, component] for t in trials])
            scaled = np.array([t.scaled_governing[row, component] for t in trials])
            label = "Discipline [" + label.replace(":", "], equation ", 1)
        else:
            j = component - len(run.governing_names)
            raw = np.array([t.consistency[row, j] for t in trials])
            scaled = np.array([t.scaled_consistency[row, j] for t in trials])
        top = _one("Signed residual", raw)
        lower_label = "Absolute scaled error"
    return label, x, top, _one(lower_label, np.abs(scaled), run.constraint_tolerance)


def _linked(run: CoordinationRecord, component: int) -> tuple[str, _Panel, _Panel]:
    """Pair copies with the proposal used in the corresponding local solve."""
    from .diagnostics import ATCDecision, CODecision, decision

    names = run.design_names + run.output_names
    proposed, local, gaps = [], [], []
    selected = None
    for step in run.history:
        info = decision(step, run.architecture)
        if isinstance(info, ATCDecision):
            choices = [
                (link.child, int(c), link.targets[i], link.copies[i])
                for link in info.links
                for i, c in enumerate(link.columns)
            ]
        elif isinstance(info, CODecision):
            choices = [
                (p.discipline, int(c), p.system[i], p.projected[i])
                for p in info.projections
                for i, c in enumerate(p.columns)
            ]
        else:
            raise ValueError("Expected recorded copies or projections.")
        keys = tuple((name, column) for name, column, _, _ in choices)
        if component >= len(keys) or (selected is not None and keys != selected):
            raise ValueError("Select a retained link common to all exchanges.")
        selected = keys
        _, _, target, copy = choices[component]
        proposed.append(target)
        local.append(copy)
        with np.errstate(over="ignore"):
            gaps.append(copy - target)
    if selected is None:
        raise ValueError("No recorded links.")
    child, column = selected[component]
    copy_label = "Local copy" if run.architecture == "atc" else "Local projection"
    top = _Panel("Value", (("Incoming target", np.array(proposed)), (copy_label, np.array(local))))
    return (
        f"Node [{child}], variable {names[column]}",
        top,
        _one("Local minus target", np.asarray(gaps)),
    )


def _training(run: CoordinationRecord, component: int, names: list[str]) -> _Panel:
    """Show the actual training values used by the final fit of each exchange."""
    snapshots = []
    column = len(run.design_names) + component
    for step in run.history:
        values = np.empty(0)
        for note in reversed(step.decisions):
            if run.architecture == "csso" and note.label == "coupled samples":
                values = np.asarray(note.metrics["training"])[:, column]
                break
            if run.architecture == "bliss2000" and note.label.startswith("fit:"):
                local = names.index(note.label[4:])
                layout = run.settings["disciplines"]
                if isinstance(layout, (tuple, list)) and isinstance(item := layout[local], Mapping):
                    outputs = item["outputs"]
                    if isinstance(outputs, (tuple, list)) and column in outputs:
                        values = np.asarray(note.metrics["responses"])[:, outputs.index(column)]
                        break
        snapshots.append((np.arange(1, len(values) + 1, dtype=float), values))
    if not any(len(y) for _, y in snapshots):
        raise ValueError("Training plots need retained sample decisions.")
    return _Panel(
        "Training response",
        inner=tuple(snapshots),
        inner_label="Training row used to fit this sweep's prediction",
    )


def _distributed(run: CoordinationRecord, component: int) -> tuple[str, _Panel, _Panel]:
    steps = run.history
    if not steps:
        raise ValueError("Select a run with retained coordination exchanges.")
    method = run.architecture
    names = list(run.rows)
    layout = run.settings["disciplines"]
    if isinstance(layout, (list, tuple)):
        names = [str(d["name"]) for d in layout if isinstance(d, Mapping)]

    def metric(name: str, index: int = 0) -> FloatArray:
        result = []
        for step in steps:
            values = np.asarray(step.metrics[name]).ravel()
            if index >= values.size:
                raise ValueError(f"Select a component below {values.size} for {name}.")
            result.append(values[index])
        return np.asarray(result)

    if method in ("co1", "co2", "atc"):
        return _linked(run, component)
    if method == "qsd":
        title = f"Discipline [{_column(names, component)}]"
        top = _Panel(
            "Local cost",
            (
                ("Budget", metric("budgets", component)),
                ("Actual cost", metric("local_costs", component)),
            ),
        )
        bottom = _one("Minimum local margin", metric("margins", component))
    elif method in ("bliss2000", "csso"):
        title = "Output " + _column(run.output_names, component)
        verified = (
            metric("verified_outputs", component)
            if method == "bliss2000"
            else np.array([s.outputs[component] for s in steps])
        )
        top = _Panel(
            "Response",
            (("Predicted", metric("predicted_outputs", component)), ("Verified", verified)),
        )
        bottom = _training(run, component, names)
    elif method == "bliss":
        title = "Local linearization"
        top = _Panel(
            "Cost change",
            (("Predicted", metric("predicted_change")), ("Actual", metric("actual_change"))),
        )
        bottom = _Panel(
            "Design move",
            (("Largest step", metric("step_norm")), ("Move limit", metric("move_limit"))),
        )
    elif method in ("epd", "ipd"):
        title = "Master objective"
        top = _Panel(
            "Cost",
            (
                ("Sum of local costs", metric("local_cost")),
                ("With penalty", metric("master_value")),
            ),
        )
        bottom = _one("Penalty contribution", metric("penalty"))
    elif method == "mdois":
        title = "Output " + _column(run.output_names, component)
        top = _Panel(
            "Response",
            (
                ("Incoming", metric("incoming", component)),
                ("Updated", np.array([s.outputs[component] for s in steps])),
            ),
        )
        bottom = _one("Largest design step", metric("design_step"))
    elif method == "eco":
        title = "Elastic variables"
        top = _Panel(
            "Total relaxation", (("Local", metric("elastic")), ("Peer", metric("peer_elastic")))
        )
        bottom = _one("Largest copy step", metric("copy_step"))
    elif method == "aso":
        title = f"Outer coordinate {component}"
        top = _one("Objective derivative", metric("gradient", component))
        bottom = _one("Feedback sweeps", metric("sweeps"))
    else:
        raise ValueError(f"Unknown coordination method {method}.")
    return title, top, bottom


def _limits(ax: Axes, values: FloatArray, tolerance: float | None) -> None:
    """Hold the same scale throughout replay, even for an almost constant quantity."""
    finite = values[np.isfinite(values)]
    maximum = float(np.max(np.abs(finite), initial=0))
    if tolerance is not None:
        ax.axhline(tolerance, color=NEUTRAL_COLOR, linestyle=":", lw=1.5, zorder=1)
    if tolerance is not None and tolerance > 0 and maximum > 100 * tolerance:
        ax.set_yscale("symlog", linthresh=tolerance)
        ax.set_ylim(-0.4 * tolerance, min(maximum * 1.6, np.finfo(float).max))
        with np.errstate(over="ignore"):
            stride = int(np.ceil((np.log10(maximum) - np.log10(tolerance)) / 4))
            levels = tolerance * np.power(10.0, np.arange(5) * stride)
        ax.set_yticks(np.r_[0, levels[levels <= maximum]])
    else:
        if maximum and len(finite) and np.ptp(finite / maximum) < 1e-4 and tolerance is None:
            ax.set_ylim(float(finite[0]) - 0.03 * maximum, float(finite[0]) + 0.03 * maximum)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.margins(y=0.16)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.5g"))


def _panel(ax: Axes, numbers: FloatArray, data: _Panel, unit: str) -> tuple[Line2D, ...]:
    """Draw all values once to choose the scale before restricting the data to one frame."""
    ax.set_ylabel(data.label)
    ax.grid(axis="y", alpha=0.24)
    lines: tuple[Line2D, ...]
    if data.inner:
        indices, values = (np.concatenate(columns) for columns in zip(*data.inner, strict=True))
        (line,) = ax.plot(
            indices,
            values,
            marker="D" if data.tolerance is None else "o",
            markersize=4,
            color=NEUTRAL_COLOR if data.tolerance is None else item_color(0),
            linestyle="none",
        )
        ax.set_xlabel(data.inner_label)
        lines = (line,)
    else:
        traces = []
        indices = numbers
        for i, (name, ys) in enumerate(data.series):
            (line,) = ax.plot(
                numbers,
                ys,
                marker=("o", "s")[i],
                markersize=(3 if i == 0 else 5) if len(numbers) > 50 else (4 if i == 0 else 7),
                markerfacecolor="none" if i else "auto",
                linestyle=("-", "--")[i] if np.all(np.diff(numbers) == 1) else "none",
                color=item_color((0, 3)[i]),
                label=name,
            )
            traces.append(line)
        lines = tuple(traces)
        values = np.concatenate([v for _, v in data.series])
        ax.set_xlabel(unit)
        if len(lines) > 1:
            ax.legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1),
                ncols=2,
                frameon=False,
                handlelength=3.8,
            )
    ticks = np.unique(indices)
    if len(ticks) > 10:
        ticks = ticks[:: int(np.ceil(len(ticks) / 8))]
    ax.set_xticks(ticks)
    _limits(ax, values, data.tolerance)
    ax.autoscale_view()
    ax.set_autoscale_on(False)
    return lines


def plot_method_details(
    result: MdoResult | CoordinationResult | RunRecord | CoordinationRecord,
    *,
    component: int = 0,
    row: int = 0,
    group: int | None = None,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
) -> PlotResult | AnimationController:
    """Inspect one architecture's decision and the numerical evidence behind it.

    The initial static view ends at the last retained batch or exchange.
    Training data and feedback sweeps belong to the selected frame alone.

    Parameters
    ----------
    result : MdoResult, CoordinationResult, RunRecord or CoordinationRecord
        Optimization with retained trials or coordination decisions.
    component : int
        Zero-based index. Select a coupling for individual discipline feasible,
        an equation for full-state methods (governing first, then target gaps),
        a recorded link for target cascading or collaborative optimization,
        a discipline for quasiseparable decomposition, or an outer coordinate
        for asymmetric optimization. For fitted models and independent subspaces
        select an output. Methods with scalar traces require zero.
    row : int
        Zero-based row within each monolithic evaluation batch. Skip shorter batches.
        Coordination exchanges have only row zero.
    group : int or None
        Feedback group for multidisciplinary feasible analysis. None selects
        the first feedback group. Other methods require None.
    animate : bool
        True enables Point playback with one frame per retained batch or exchange.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Paired views of recorded values. Dotted lines indicate the labeled tolerance.

    Raises
    ------
    TypeError, ValueError
        An index is invalid or the selected method lacks the required history.
    """
    component = validate_integer(component, "component", minimum=0)
    row = validate_integer(row, "row", minimum=0)
    run = record_run(result) if isinstance(result, (MdoResult, CoordinationResult)) else result
    method = run.architecture
    if group is not None:
        group = validate_integer(group, "group", minimum=0)
        if method != "mdf":
            raise ValueError("Only multidisciplinary feasible runs accept a feedback group.")
    if component and method in ("mdf", "epd", "ipd", "eco", "bliss"):
        raise ValueError("This method has no component selection.")
    if isinstance(run, RunRecord):
        heading, numbers, upper, lower = _monolithic(run, component, row, group)
        axis = "Evaluation batch (includes solver probes, acceptance not recorded)"
        unit = "Batch"
    else:
        if row:
            raise ValueError("Coordination steps have only row zero.")
        heading, upper, lower = _distributed(run, component)
        numbers = np.array([step.number for step in run.history], dtype=float)
        unit = "Exchange" if method in ("aso", "co1", "co2", "qsd") else "Sweep"
        axis = (
            "Exchange (includes solver probes, acceptance not recorded)"
            if unit == "Exchange"
            else "Coordination sweep"
        )

    with plt.rc_context(figure_style()):
        fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.8, 5.9), layout="constrained")
        lines_top = _panel(top, numbers, upper, axis)
        lines_bottom = _panel(bottom, numbers, lower, axis)
        if not lower.inner:
            top.set_xlabel("")
            top.tick_params(labelbottom=False)
        if lower.tolerance is not None:
            scale = (
                "    /    Log scale, linear near zero" if bottom.get_yscale() == "symlog" else ""
            )
            bottom.set_title(
                f"Dotted line at run tolerance {lower.tolerance:.3g}{scale}",
                loc="left",
                fontsize=10,
                pad=8,
            )
        if method in ("qsd", "co1", "co2", "atc"):
            bottom.axhline(0, color=NEUTRAL_COLOR, linestyle="--", linewidth=1, zorder=1)
            bottom.set_title(
                "A nonnegative margin meets the local budget and inequalities"
                if method == "qsd"
                else "Zero means agreement with the incoming target",
                loc="left",
                fontsize=10,
                pad=8,
            )
        fig.set_layout_engine("constrained", h_pad=0.11)
        focus = [
            ax.axvline(numbers[0], color=NEUTRAL_COLOR, alpha=0.28, linewidth=1.3, zorder=1)
            for ax in ((top,) if lower.inner else (top, bottom))
        ]
        title = fig.suptitle("", parse_math=False)
        footer = bottom.xaxis.label
        xlabel = footer.get_text()
        footer.set_fontsize(10)
        footer.set_linespacing(1.85)

        def draw(frame: int) -> Sequence[Artist]:
            for cursor in focus:
                cursor.set_xdata([numbers[frame]] * 2)
            title.set_text(
                f"{method.upper()}    /    {heading}    /    {unit} {int(numbers[frame])}"
            )
            for lines, data in ((lines_top, upper), (lines_bottom, lower)):
                if data.inner:
                    x, y = data.inner[frame]
                    lines[0].set_data(x, y)
                    if data.tolerance is not None and np.all(np.diff(x) == 1):
                        lines[0].set_linestyle("-")
                    else:
                        lines[0].set_linestyle("none")
                else:
                    for artist, (_, values) in zip(lines, data.series, strict=True):
                        artist.set_data(numbers[: frame + 1], values[: frame + 1])
            if lower.inner and not len(lower.inner[frame][0]):
                note = "No observations retained for this frame"
            elif len(upper.series) > 1:
                note = "    /    ".join(
                    f"{name} {values[frame]:.5g}" for name, values in upper.series
                )
            else:
                note = f"{upper.label} {upper.series[0][1][frame]:.5g}"
            if lower.tolerance is not None:
                errors = lower.inner[frame][1] if lower.inner else lower.series[0][1][: frame + 1]
                if len(errors):
                    error = errors[-1]
                    if np.isfinite(error):
                        verdict = "within" if error <= lower.tolerance else "above"
                        note += f"    /    Scaled error {error:.3g} {verdict} tolerance"
                    else:
                        note += "    /    Scaled error unavailable"
            elif method == "qsd":
                note += f"    /    Margin {lower.series[0][1][frame]:+.3g}"
            footer.set_text(f"{xlabel}\n{note}")
            return [title, footer, *focus, *lines_top, *lines_bottom]

        if animate:
            return plot_create_gif_video_slider(
                fig, len(numbers), draw, animation_options=animation_options
            )
        draw(len(numbers) - 1)
        return PlotResult(fig, (top, bottom))
