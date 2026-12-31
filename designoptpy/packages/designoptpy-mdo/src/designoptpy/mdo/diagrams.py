# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Diagram the structure and execution of multidisciplinary design optimization.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

An extended design structure matrix (XDSM) follows a quantity from its source
along a row, then along a column to the consumer. Its diagonal gives the system
and the disciplines. It shows dependencies, without asserting an execution order.
The execution view uses only retained events. Multiple evaluations can belong
to one optimizer iteration. A trial alone gives no evidence of acceptance.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from textwrap import fill

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.patches import FancyBboxPatch
from matplotlib.text import Text

from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_style, item_color, text_size
from designoptpy.point.plotting import (
    AnimationController,
    AnimationOptions,
    PlotResult,
    plot_create_gif_video_slider,
)

from .analysis import AnalysisResult
from .archive import CoordinationRecord, RunRecord, TrialRecord, record_run
from .coordination import CoordinationResult, CoordinationStep, Decision
from .formulation import MdoResult
from .problem import Problem

type _Run = RunRecord | CoordinationRecord | AnalysisResult | MdoResult | CoordinationResult
type _Plot = PlotResult | AnimationController


def _saved(result: _Run) -> RunRecord | CoordinationRecord:
    return result if isinstance(result, (RunRecord, CoordinationRecord)) else record_run(result)


@dataclass(frozen=True)
class _Layout:
    names: tuple[str, ...]
    labels: tuple[str, ...]
    owners: tuple[str | None, ...]
    inputs: tuple[tuple[int, ...], ...]
    outputs: tuple[tuple[int, ...], ...]
    terms: tuple[tuple[str | None, tuple[int, ...]], ...]
    method: str


def _layout(model: Problem | _Run) -> _Layout:
    if isinstance(model, Problem):
        return _Layout(
            tuple(d.name for d in model.disciplines),
            tuple(q[j].name for q in model.designs + model.outputs for j in range(q.width)),
            tuple(q.owner for q in model.designs for _ in range(q.width)),
            tuple(model.input_columns(d) for d in model.disciplines),
            tuple(model.output_columns(d) for d in model.disciplines),
            tuple(
                (t.owner, model.input_columns(t))
                for t in model.objectives + model.inequalities + model.equalities
            ),
            "model",
        )
    run = _saved(model)
    settings = run.settings
    labels = run.design_names + run.output_names

    def entries(key: str) -> list[Mapping[str, object]]:
        rows = settings.get(key)
        if not isinstance(rows, (tuple, list)) or not all(isinstance(r, Mapping) for r in rows):
            raise ValueError(f"Missing or invalid recorded {key}.")
        return [r for r in rows if isinstance(r, Mapping)]

    def columns(row: Mapping[str, object], key: str) -> tuple[int, ...]:
        items = row.get(key)
        if not isinstance(items, (tuple, list)):
            raise ValueError(f"Missing recorded {key}.")
        result = tuple(i for i in items if isinstance(i, int) and 0 <= i < len(labels))
        if len(result) != len(items):
            raise ValueError(f"Invalid recorded {key}.")
        return result

    blocks = entries("disciplines")
    owners = settings.get("owner")
    if not isinstance(owners, (list, tuple)) or len(owners) != len(run.design_names) or not blocks:
        raise ValueError("Incomplete recorded model layout.")
    return _Layout(
        tuple(str(d.get("name")) for d in blocks),
        labels,
        tuple(None if o is None else str(o) for o in owners),
        tuple(columns(d, "inputs") for d in blocks),
        tuple(columns(d, "outputs") for d in blocks),
        tuple(
            (None if r.get("owner") is None else str(r.get("owner")), columns(r, "inputs"))
            for key in ("objectives", "inequalities", "equalities")
            for r in entries(key)
        ),
        run.architecture,
    )


def _matrix(layout: _Layout) -> tuple[list[str], dict[tuple[int, int], str]]:
    """Resolve the source of each input and the target exchanges before drawing."""
    method = layout.method
    names = layout.names
    n = len(layout.owners)
    single = method in ("mdf", "idf", "sand", "aao")
    shared = "Optimizer" if single else "System"
    if method == "analysis":
        shared = "Inputs"
    if method == "mdois":
        shared = "Shared data"
    titles = [shared, *names]
    owned: dict[int, list[str]] = defaultdict(list)
    links: dict[tuple[int, int], list[str]] = defaultdict(list)

    def index(owner: str | None) -> int:
        return 0 if owner is None or single else names.index(owner) + 1

    source = {i: index(owner) for i, owner in enumerate(layout.owners)}
    for i, owner_index in source.items():
        owned[owner_index].append(layout.labels[i])
    for j, outputs in enumerate(layout.outputs, 1):
        for i in outputs:
            source[i] = j

    def add(row: int, column: int, label: str) -> None:
        if label not in links[row, column]:
            links[row, column].append(label)

    def connect(i: int, consumer: int, *, term: bool = False) -> None:
        producer = source.get(i)
        if producer is None:
            raise ValueError("Missing producer in the recorded layout.")
        label = layout.labels[i]
        if i >= n and not term and method in ("idf", "aao"):
            add(0, consumer, "Target " + label)
            add(producer, 0, label)
        elif producer == consumer:
            if not term and i >= n:
                titles[consumer] += "\nLoop " + label
        elif i < n and producer == 0 and method in ("atc", "co1", "co2", "epd", "ipd", "eco"):
            add(0, consumer, "Copy " + label)
        else:
            add(producer, consumer, label)

    for j, inputs in enumerate(layout.inputs, 1):
        for i in inputs:
            connect(i, j)
    if method != "analysis":
        for owner, inputs in layout.terms:
            for i in inputs:
                connect(i, index(owner), term=True)
    for j, values in owned.items():
        titles[j] += "\n" + fill("Design " + ", ".join(values), 22, break_long_words=False)
    if 0 not in owned and not any(0 in edge for edge in links):
        titles.pop(0)
        links = defaultdict(list, {(i - 1, j - 1): labels for (i, j), labels in links.items()})
    return titles, {edge: "\n".join(labels) for edge, labels in links.items()}


def _box(ax: Axes, x: float, y: float, width: float, height: float, color: str) -> None:
    for face, edge, alpha in (("white", "none", 1.0), (color, "none", 0.075), ("none", color, 1.0)):
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle="round,pad=0,rounding_size=0.045",
                edgecolor=edge,
                facecolor=face,
                alpha=alpha,
                linewidth=1.35,
                zorder=2,
            )
        )


def plot_xdsm(model: Problem | _Run) -> PlotResult:
    """Trace design inputs and response dependencies on an extended design structure matrix.

    The diagonal locates design decisions. A single optimizer controls every design.
    Distributed runs show declared ownership and model dependencies. Explicit targets
    replace direct links in individual discipline feasible and all-at-once runs.

    Parameters
    ----------
    model : Problem, AnalysisResult, MdoResult, CoordinationResult, RunRecord or CoordinationRecord
        Model or live or archived run. No discipline is evaluated.

    Returns
    -------
    PlotResult
        One block per discipline and a system block when it exchanges data.

    Raises
    ------
    ValueError
        A recorded layout is incomplete.
    """
    layout = _layout(model)
    titles, links = _matrix(layout)
    count = len(titles)
    labels = [*titles, *links.values()]
    width = max(2.15, max(len(line) for s in labels for line in s.splitlines()) * 0.1 + 0.56)
    height = max(1.05, 0.57 + max(len(s.splitlines()) for s in labels) * 0.26)
    label = {"model": "Model", "analysis": "Analysis"}.get(layout.method, layout.method.upper())
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(
            figsize=(max(6.7, width * count), height * count + 1.05), layout="constrained"
        )
        ax.set_axis_off()
        ax.set_xlim(-0.5, count - 0.5)
        ax.set_ylim(count - 0.5, -0.5)
        ax.set_title(f"{label}     /     Design structure", pad=23)
        ax.text(
            0.5,
            1.015,
            "Follow the source row to a value, then its column to the receiver.",
            ha="center",
            va="bottom",
            transform=ax.transAxes,
            color=NEUTRAL_COLOR,
        )
        for (row, col), value in links.items():
            ax.plot([row, col, col], [row, row, col], lw=1.15, color=NEUTRAL_COLOR, zorder=1)
            ax.text(
                col,
                row,
                value,
                linespacing=1.5,
                ha="center",
                va="center",
                parse_math=False,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 3},
                zorder=3,
            )
        for i, title in enumerate(titles):
            color = item_color(0 if i == 0 and count > len(layout.names) else 3)
            _box(ax, i, i, 0.84, 0.68, color)
            ax.text(i, i, title, ha="center", va="center", linespacing=1.35, parse_math=False)
            for direction in (-1, 1):
                if any(col == i and (row - i) * direction > 0 for row, col in links):
                    ax.plot(
                        i,
                        i + direction * 0.39,
                        marker="v" if direction < 0 else "^",
                        color=NEUTRAL_COLOR,
                        markersize=7,
                        zorder=4,
                    )
        caption = {
            "model": "Design labels show declared ownership.",
            "analysis": "Only model inputs and their sources are shown.",
            "idf": "The optimizer matches each target to the returned response.",
            "aao": "The optimizer enforces governing equations and target agreement.",
            "sand": "The optimizer enforces the state and output equations.",
            "mdf": "A coupled analysis solves feedback at each optimizer trial.",
            "mdois": "Local optimizers use responses from the same coupled analysis.",
        }.get(layout.method, "The diagonal shows design ownership. Links show model dependencies.")
        ax.text(
            0.5,
            -0.01,
            caption,
            ha="center",
            va="top",
            transform=ax.transAxes,
            color=NEUTRAL_COLOR,
            fontsize=text_size("note"),
        )
        return PlotResult(fig, (ax,))


@dataclass(frozen=True)
class _Event:
    operation: str
    outcome: str
    evidence: str


def _number(value: float) -> str:
    return f"{value:.4g}" if np.isfinite(value) else "unavailable"


def _trial_events(trial: TrialRecord, tolerance: float) -> list[_Event]:
    consistent = trial.converged & (trial.agreement_error <= tolerance)
    events = []
    for sweep in trial.sweeps:
        error = float(np.max(sweep.scaled_error, initial=0))
        events.append(
            _Event(
                f"Group {sweep.group}, sweep {sweep.number}",
                f"Batch {trial.number}",
                f"Max. scaled error {_number(error)}",
            )
        )
    if not trial.converged.size:
        outcome = "Empty batch"
    elif consistent.all():
        outcome = "Consistent"
    else:
        failed = np.count_nonzero(~consistent)
        outcome = f"{failed} inconsistent " + ("design" if failed == 1 else "designs")
    if trial.objectives.size == 1:
        evidence = f"Trial cost {_number(trial.objectives[0])}"
    else:
        evidence = f"{trial.discipline_rows} discipline rows so far"
    events.append(_Event(f"Batch {trial.number} check", outcome, evidence))
    return events


def _decision_event(decision: Decision, exchange: str) -> _Event:
    metrics = decision.metrics
    if "evaluations" in metrics:
        evidence = f"{int(metrics['evaluations'])} evaluations"
    elif "sweeps" in metrics:
        evidence = f"{int(metrics['sweeps'])} sweeps"
    elif "copies" in metrics:
        size = np.size(metrics["copies"])
        evidence = f"{size} local " + ("copy" if size == 1 else "copies")
    elif metrics:
        evidence = next(iter(metrics)).replace("_", " ")
    else:
        evidence = "No metrics"
    return _Event(
        exchange + "    " + decision.label.replace(":", " / "),
        decision.status.replace("_", " ").capitalize(),
        evidence,
    )


def _events(run: RunRecord | CoordinationRecord) -> list[_Event]:
    events: list[_Event] = []
    if isinstance(run, RunRecord):
        for trial in run.history:
            events.extend(_trial_events(trial, run.constraint_tolerance))
        if run.failed_analysis is not None:
            events.extend(_trial_events(run.failed_analysis, run.constraint_tolerance))
        if run.local_failure is not None:
            failure = run.local_failure
            events.append(
                _Event(
                    str(failure["discipline"]),
                    str(failure["status"]).replace("_", " "),
                    f"Local equation row {failure['row']}",
                )
            )
    else:
        for step in run.history:
            events.extend(_decision_event(d, f"Exchange {step.number}") for d in step.decisions)
            events.append(
                _Event(
                    f"Exchange {step.number} check",
                    "Design feasible" if step.feasible else "Design infeasible",
                    f"Verified cost {_number(step.objective_value)}",
                )
            )
        events.extend(_decision_event(d, "Unfinished") for d in run.pending)
    outcome = run.status.replace("_", " ").capitalize()
    if run.architecture == "analysis" and not run.success:
        outcome = "Analysis failed at sweep limit"
    events.append(
        _Event(
            "Run stopped",
            outcome,
            f"{sum(run.rows.values())} discipline rows total",
        )
    )
    return events


def plot_execution(
    result: _Run, *, animate: bool = False, animation_options: AnimationOptions | None = None
) -> _Plot:
    """Follow retained evaluations, decisions and the final stop in recorded order.

    Each frame ends with a recorded event. Numbers on the left count retained
    events. Batch and exchange numbers keep their original values. An evaluation
    can be a solver probe. Consistency checks concern only model agreement.

    Parameters
    ----------
    result : AnalysisResult, MdoResult, CoordinationResult, RunRecord or CoordinationRecord
        Completed or interrupted numerical run.
    animate : bool
        True enables replay. False shows the last events and the stop.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        The most recent seven events through the selected frame.
    """
    run = _saved(result)
    events = _events(run)
    settings = run.settings.get("analysis")
    limit = settings.get("max_sweeps") if isinstance(settings, Mapping) else None
    count = min(7, len(events))
    columns = [(e.operation, e.outcome, e.evidence) for e in events]
    widths = [
        max(initial, 0.091 * max(len(row[k]) for row in columns) + 0.4)
        for k, initial in enumerate((2.3, 1.9, 2.7))
    ]
    positions = np.cumsum([0.85, *widths])
    total = float(positions[-1])
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(figsize=(total + 0.35, 2.05 + 0.43 * count), layout="constrained")
        ax.set_axis_off()
        ax.set_xlim(0, total)
        ax.set_ylim(count + 0.95, -0.75)
        method = "Analysis" if run.architecture == "analysis" else run.architecture.upper()
        ax.set_title(f"{method}     /     Execution order", pad=7)
        for x, title in zip(
            (0.23, *positions[:-1]), ("No.", "Operation", "Record", "Evidence"), strict=True
        ):
            ax.text(x, -0.33, title, va="center", color=NEUTRAL_COLOR)
        ax.axhline(0, color=NEUTRAL_COLOR, linewidth=0.9)
        for j in range(1, count + 1):
            ax.axhline(j, color=NEUTRAL_COLOR, linewidth=0.6, alpha=0.28)
        ax.text(
            total / 2,
            count + 0.55,
            f"Scaled error tolerance {_number(run.tolerance)}. "
            f"Sweep limit {limit} per group. Groups start at zero."
            if run.architecture == "analysis"
            else "Design checks exclude local budgets. Exchanges can include solver probes."
            if run.architecture == "qsd"
            else "Numbers count retained events. A trial can be a solver probe.",
            ha="center",
            va="center",
            color=NEUTRAL_COLOR,
            fontsize=text_size("note"),
        )
        labels = [
            [
                ax.text(x, j + 0.5, "", va="center", parse_math=False)
                for x in (0.23, *positions[:-1])
            ]
            for j in range(count)
        ]
        highlight = ax.axhspan(0, 1, color=item_color(0), alpha=0.085)
        (current,) = ax.plot([0.09], [0.5], marker=">", markersize=7, color=item_color(0))

        def draw(frame: int) -> Sequence[Artist]:
            start = max(0, frame + 1 - count)
            last = frame - start
            failed = frame == len(events) - 1 and not run.success
            color = item_color(3 if failed else 0)
            highlight.set_facecolor(color)
            current.set_color(color)
            current.set_marker("X" if failed else ">")
            highlight.set_y(last)
            current.set_ydata([last + 0.5])
            for j, texts in enumerate(labels):
                i = start + j
                values = (str(i + 1), *columns[i]) if j <= last else ("", "", "", "")
                for t, value in zip(texts, values, strict=True):
                    t.set_text(value)
            return [current, highlight, *(t for row in labels for t in row)]

        if animate:
            return plot_create_gif_video_slider(
                fig, len(events), draw, animation_options=animation_options
            )
        draw(len(events) - 1)
        return PlotResult(fig, (ax,))


def _parents(run: CoordinationRecord) -> dict[str, str]:
    """Resolve the configured hierarchy or the default two-level structure."""
    method = run.settings.get("method")
    entries = method.get("parents") if isinstance(method, Mapping) else None
    if entries is None:
        blocks = run.settings.get("disciplines")
        if not isinstance(blocks, (list, tuple)):
            raise ValueError("Missing ATC discipline layout.")
        parents = {str(d["name"]): "system" for d in blocks if isinstance(d, Mapping)}
    elif isinstance(entries, (tuple, list)):
        parents = {str(e["name"]): str(e["value"]) for e in entries if isinstance(e, Mapping)}
    else:
        raise ValueError("Invalid ATC hierarchy.")
    if not parents or "system" in parents:
        raise ValueError("Invalid ATC hierarchy.")
    return parents


def _tree(parents: Mapping[str, str]) -> dict[str, tuple[float, int]]:
    """Position each parent over its children. The root is at depth zero."""
    children: dict[str, list[str]] = defaultdict(list)
    for child, parent in parents.items():
        children[str(parent)].append(str(child))
    positions: dict[str, tuple[float, int]] = {}
    leaves = 0

    def place(node: str, depth: int) -> float:
        nonlocal leaves
        if not children[node]:
            x = float(leaves)
            leaves += 1
        else:
            sub = [place(c, depth + 1) for c in children[node]]
            x = (sub[0] + sub[-1]) / 2
        positions[node] = (x, depth)
        return x

    place("system", 0)
    if len(positions) != len(parents) + 1:
        raise ValueError("ATC hierarchy must connect every node to the system.")
    return positions


def _exchange_text(run: CoordinationRecord, step: CoordinationStep) -> dict[str, str]:
    """Report each child's largest scaled gap after the parent target update."""
    values = np.concatenate((step.design, step.outputs))
    labels = run.design_names + run.output_names
    scales = np.r_[run.settings["design_scales"], run.settings["output_scales"]]
    result = {
        "system": f"Cost {_number(step.objective_value)}\n"
        + ("Feasible" if step.feasible else "Infeasible")
    }
    for d in step.decisions:
        kind, _, node = d.label.partition(":")
        if kind not in ("links", "edge") or not node:
            continue
        columns = np.asarray(d.metrics["columns"], dtype=int).ravel()
        copies = np.asarray(d.metrics["copies"]).ravel()
        if not columns.size:
            result[node] = "No shared values"
            continue
        if kind == "links":
            targets = values[columns]
            residuals = (copies - targets) / scales[columns]
        else:
            targets = np.asarray(d.metrics["targets"]).ravel()
            residuals = np.asarray(d.metrics["residuals"]).ravel()
        j = int(np.argmax(np.abs(residuals)))
        label = labels[columns[j]]
        result[node] = (
            f"{label}    Gap {_number(residuals[j])}\n"
            f"Copy {_number(copies[j])}    Target {_number(targets[j])}\n"
            f"Scale {_number(scales[columns[j]])}"
        )
    return result


def plot_hierarchy(
    result: CoordinationRecord | CoordinationResult,
    *,
    animate: bool = False,
    animation_options: AnimationOptions | None = None,
) -> _Plot:
    """Compare local copies with updated parent targets in analytical target cascading (ATC).

    Each child shows the signed gap with the largest absolute scaled value on its edge.
    The gap is the local copy minus the updated parent target, divided by its scale.
    A missing decision gives no evidence about agreement.

    Parameters
    ----------
    result : CoordinationResult or CoordinationRecord
        Live or archived ATC run with retained coordination steps.
    animate : bool
        True enables one frame per retained exchange.
    animation_options : AnimationOptions or None
        Point playback and export settings.

    Returns
    -------
    PlotResult or AnimationController
        Parent and child nodes with their checked values.

    Raises
    ------
    ValueError
        The result lacks a valid ATC hierarchy or has no retained exchanges.
    """
    run = result if isinstance(result, CoordinationRecord) else record_run(result)
    if run.architecture != "atc" or not run.history:
        raise ValueError("Supply an ATC run with recorded exchanges.")
    parents = _parents(run)
    positions = _tree(parents)
    frames = [_exchange_text(run, step) for step in run.history]
    leaves = int(max(x for x, _ in positions.values())) + 1
    levels = 1 + max(y for _, y in positions.values())
    length = max(
        [len(name) for name in positions]
        + [len(line) for frame in frames for s in frame.values() for line in s.splitlines()]
    )
    width = max(2.42, length * 0.095 + 0.6)
    with plt.rc_context(figure_style()):
        fig, ax = plt.subplots(
            figsize=(max(7.5, leaves * width), 1.65 + levels * 1.65), layout="constrained"
        )
        ax.set_axis_off()
        ax.set_xlim(-0.5, leaves - 0.5)
        ax.set_ylim(levels - 0.5, -0.5)
        title = ax.set_title("", pad=9)
        texts: dict[str, Text] = {}
        for node, (x, y) in positions.items():
            if y:
                px, py = positions[parents[node]]
                ax.plot(
                    [px, px, x, x],
                    [py, y - 0.5, y - 0.5, y],
                    color=NEUTRAL_COLOR,
                    linewidth=1.15,
                    zorder=1,
                )
                for offset, marker in ((-0.034, "^"), (0.034, "v")):
                    if y == 1 and x == min(a for a, b in positions.values() if b == 1):
                        ax.annotate(
                            "Copy" if offset < 0 else "Target",
                            (x + offset, y - 0.444),
                            xytext=(-6 if offset < 0 else 6, 0),
                            textcoords="offset points",
                            ha="right" if offset < 0 else "left",
                            va="center",
                            fontsize=text_size("note"),
                            color=NEUTRAL_COLOR,
                        )
                    ax.plot(
                        x + offset,
                        y - 0.444,
                        marker=marker,
                        markersize=5,
                        color=NEUTRAL_COLOR,
                        zorder=3,
                    )
            color = item_color(0 if y == 0 else 3)
            _box(ax, x, y, 0.89, 0.78, color)
            ax.text(
                x,
                y - 0.265,
                node,
                ha="center",
                va="center",
                fontsize=text_size("panel_title"),
                parse_math=False,
            )
            texts[node] = ax.text(
                x, y + 0.10, "", ha="center", va="center", linespacing=1.4, parse_math=False
            )
        ax.text(
            0.5,
            -0.01,
            "Targets move down. Copies move up. Gap = (copy - target) / scale.\n"
            "Each child shows its largest gap by magnitude. "
            "The variable can change. Values are rounded.",
            transform=ax.transAxes,
            ha="center",
            va="top",
            linespacing=1.35,
            color=NEUTRAL_COLOR,
        )

        def draw(frame: int) -> Sequence[Artist]:
            title.set_text(f"ATC     /     Coordination sweep {run.history[frame].number}")
            for node, t in texts.items():
                t.set_text(frames[frame].get(node, "No retained data"))
            return [title, *texts.values()]

        if animate:
            return plot_create_gif_video_slider(
                fig, len(frames), draw, animation_options=animation_options
            )
        draw(len(frames) - 1)
        return PlotResult(fig, (ax,))
