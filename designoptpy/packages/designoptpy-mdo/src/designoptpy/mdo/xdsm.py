# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Build an extended design structure matrix (XDSM) for a solution method.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

A row supplies data. A column receives data. The diagonal identifies the
analysis or optimizer responsible for each step. The process shows one
schematic pass through the main loops. It groups repeated evaluations,
derivative probes, and checks. Separate paths identify independent evaluations.
Use plot_execution for the chronology of a particular run.
"""

from __future__ import annotations

import shutil
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import import_module, resources
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import wrap

import matplotlib.pyplot as plt
import numpy as np

from designoptpy.core.io import RunResultsValue
from designoptpy.core.plotting.style import NEUTRAL_COLOR, figure_style, item_color
from designoptpy.point.plotting import PlotResult
from designoptpy.point.workflow_dispatch import SolverOptions

from .compatibility import _check_controls, check_compatibility
from .coordination import CoordinationOptions, Session, _setting
from .decomposition import Decomposition
from .diagrams import _box, _Layout, _layout, _Run, _saved
from .dispatch import Distributed, Monolithic
from .formulation import AAO, IDF, MDF, SAND, _solver_options, formulate
from .problem import Problem


@dataclass(frozen=True)
class XDSMNode:
    """One diagonal block in a solution plan.

    Attributes
    ----------
    key : str
        Identifier used in links and process steps.
    role : str
        Operation, such as a local optimizer or an analysis.
    label, detail : str
        System or discipline name and optional method information.
    """

    key: str
    role: str
    label: str
    detail: str


@dataclass(frozen=True)
class XDSMLink:
    """Quantities sent from the source node's row to the target node's column.

    Attributes
    ----------
    source, target : str
        Keys of the sending and receiving blocks.
    quantities : tuple of str
        Exchanged design components, outputs or coordination data.
    """

    source: str
    target: str
    quantities: tuple[str, ...]


@dataclass(frozen=True)
class XDSM:
    """A portable diagram that needs no callbacks or numerical history.

    Attributes
    ----------
    architecture : str
        Lowercase method name, "analysis" or "model".
    nodes : tuple of XDSMNode
        Blocks in diagonal order. Each node has a unique key.
    links : tuple of XDSMLink
        One entry per occupied off-diagonal cell.
    process : tuple of str
        Node visits in a schematic pass. Independent branches use declaration
        order in this list. The paths in phases distinguish those branches.
        A model without an architecture has no process.
    """

    architecture: str
    nodes: tuple[XDSMNode, ...]
    links: tuple[XDSMLink, ...]
    process: tuple[str, ...]

    @property
    def phases(self) -> tuple[tuple[str, tuple[tuple[str, ...], ...]], ...]:
        """Return ordered phases with one path of node keys per independent branch."""
        if not self.process:
            return ()
        root = self.process[0]
        if self.architecture == "idf":
            paths = tuple((root, key, root) for key in self.process[1:-1])
            return (("Independent analyses", paths),)
        if self.architecture == "atc":
            roles = {n.key: n.role for n in self.nodes}
            order = {node.key: i for i, node in enumerate(self.nodes)}
            parents = {
                e.target: e.source
                for e in self.links
                if roles[e.source] in ("optimizer", "coordinator")
                and order[e.source] < order[e.target]
            }
            targets = []
            solves = []
            for edge in self.links:
                if roles[edge.target] != "analysis":
                    continue
                local = edge.source
                solves.append((local, edge.target, local))
                path = [local]
                while path[-1] in parents:
                    path.append(parents[path[-1]])
                if len(path) > 1:
                    targets.append(tuple(reversed(path)))
            return (
                ("1. Send fixed targets down", tuple(targets)),
                ("2. Solve local problems", tuple(solves)),
                ("3. Return copies and updated targets", tuple(path[::-1] for path in targets)),
            )
        return (("Schematic process", (self.process,)),)

    def plot(self) -> PlotResult:
        """Draw the matrix and its numbered process with Matplotlib.

        Returns
        -------
        PlotResult
            One figure with a single matrix.
        """
        return _plot(self)

    def write_tikz(self, path: str | Path) -> Path:
        """Write editable TikZ with embedded styles and commented preamble requirements.

        Parameters
        ----------
        path : str or Path
            Destination with an optional .tikz suffix. Non-ASCII characters in
            labels appear as Unicode code points for portable LaTeX input.

        Returns
        -------
        Path
            File to include in a LaTeX document.

        Raises
        ------
        ImportError
            The optional pyXDSM package is missing.
        OSError, ValueError
            The destination is unwritable or its suffix is invalid.
        """
        return _export(self, path, ".tikz")

    def write_pdf(self, path: str | Path) -> Path:
        """Compile a cropped vector figure using pyXDSM and pdflatex.

        A large matrix is easier to read on a landscape page at full width.

        Parameters
        ----------
        path : str or Path
            Destination with an optional .pdf suffix. Labels follow write_tikz.

        Returns
        -------
        Path
            Compiled figure.

        Raises
        ------
        ImportError, RuntimeError
            Missing pyXDSM, missing pdflatex or a LaTeX compilation failure.
        OSError, ValueError
            The destination is unwritable or its suffix is invalid.
        """
        return _export(self, path, ".pdf")


type _Settings = Mapping[str, RunResultsValue]


def _mapping(value: RunResultsValue) -> _Settings:
    return value if isinstance(value, Mapping) else {}


def _entries(value: RunResultsValue) -> dict[str, RunResultsValue]:
    if not isinstance(value, (tuple, list)):
        return {}
    return {str(row["name"]): row["value"] for row in value if isinstance(row, Mapping)}


def _solver(settings: _Settings, default: str = "SLSQP") -> str:
    solver = settings.get("solver")
    if solver == "scipy-minimize":
        controls = _mapping(settings.get("solver_options") or settings.get("options"))
        return str(controls.get("method") or "SLSQP")
    return str(solver or default).split(".")[-1]


def xdsm(
    model_or_result: Problem | _Run,
    architecture: Monolithic | Distributed | None = None,
    *,
    decomposition: Decomposition | None = None,
    coordination_options: CoordinationOptions | None = None,
    solver: str = "scipy-minimize",
    options: SolverOptions | None = None,
) -> XDSM:
    """Describe a model, a proposed solution method or a recorded architecture.

    Parameters
    ----------
    model_or_result : Problem, AnalysisResult, MdoResult, CoordinationResult or saved record
        Model or run to inspect. A run supplies its own architecture and settings.
    architecture : Monolithic, Distributed or None
        A method for a Problem. Omit it to show only model dependencies.
    decomposition : Decomposition or None
        Alternative owners for a Problem.
    coordination_options : CoordinationOptions or None
        Subproblem solvers and analysis method for a distributed architecture.
    solver, options : str, SolverOptions or None
        Point solver and options for a monolithic architecture.

    Returns
    -------
    XDSM
        A static plan. Construction calls no model functions or solvers.

    Raises
    ------
    TypeError, ValueError
        Unsupported architecture, incompatible declarations or incomplete record.
    """
    override = solver != "scipy-minimize" or options is not None
    if isinstance(model_or_result, Problem):
        problem = model_or_result if decomposition is None else decomposition.apply(model_or_result)
        layout = _layout(problem)
        method = "model"
        if architecture is not None:
            check = check_compatibility(problem, architecture)
            if not check.compatible:
                raise ValueError(check.summary)
            method = check.architecture.lower()
        if override or coordination_options is not None:
            # Validate overrides without requiring actual starting responses.
            starts = {y: np.clip(np.zeros(y.width), y.lower, y.upper) for y in problem.outputs}
            if architecture is None:
                raise ValueError("Solver settings need an architecture.")
            if isinstance(architecture, (MDF, IDF, SAND, AAO)):
                if coordination_options is not None:
                    raise ValueError("Only distributed architectures accept coordination_options.")
                form = formulate(problem, architecture, initial_couplings=starts)
                spec, _ = _solver_options(form, solver, options)
                solver = spec.name
            else:
                if override:
                    raise ValueError("Only monolithic architectures accept solver and options.")
                session = Session(problem, initial_couplings=starts, options=coordination_options)
                _check_controls(session, architecture)
        settings: _Settings = {
            "group_order": [[d.name for d in g.disciplines] for g in problem.groups],
            "disciplines": [
                {"states": [s.name for s in d.states], "local_solve": d.local_solve is not None}
                for d in problem.disciplines
            ],
            "solver": solver,
            "solver_options": _setting(options),
            "method": _setting(architecture),
            "analysis": _setting(architecture.analysis) if isinstance(architecture, MDF) else None,
            "coordination_options": _setting(coordination_options or CoordinationOptions()),
        }
    else:
        if (
            architecture is not None
            or decomposition is not None
            or coordination_options is not None
            or override
        ):
            raise ValueError("A run already specifies the architecture, decomposition and solvers.")
        run = _saved(model_or_result)
        settings = run.settings
        layout = _layout(run)
        method = layout.method

    plan = _Plan(layout, method, settings)
    if method in ("idf", "aao", "sand"):
        _simultaneous(plan)
    elif method in ("model", "mdf", "analysis", "aso"):
        _direct(plan)
    else:
        _distributed(plan)
    links = tuple(XDSMLink(a, b, tuple(values)) for (a, b), values in plan.links.items())
    return XDSM(method, tuple(plan.nodes), links, tuple(plan.process))


class _Plan:
    """Keep process order separate from data dependencies and diagonal placement."""

    def __init__(self, model: _Layout, method: str, settings: _Settings) -> None:
        self.model = model
        self.method = method
        self.nodes: list[XDSMNode] = []
        self.links: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.process: list[str] = []
        self.design = len(model.owners)
        self.producer = {i: j for j, cols in enumerate(model.outputs) for i in cols}
        self.coupled = {i for inputs in model.inputs for i in inputs if i >= self.design}
        groups = settings.get("group_order")
        self.order = (
            [
                model.names.index(str(name))
                for group in groups
                if isinstance(group, (list, tuple))
                for name in group
            ]
            if isinstance(groups, (list, tuple))
            else list(range(len(model.names)))
        )
        self.options = _mapping(settings.get("method"))
        blocks = settings.get("disciplines")
        self.blocks = [_mapping(b) for b in blocks] if isinstance(blocks, (list, tuple)) else []
        if len(self.blocks) != len(model.names) or sorted(self.order) != list(
            range(len(model.names))
        ):
            raise ValueError("Incomplete recorded disciplines or analysis order.")
        config = _mapping(settings.get("coordination_options"))
        analysis = _mapping(settings.get("analysis") or config.get("analysis"))
        self.analysis = str(analysis.get("method", "gauss-seidel")).title()
        fallback = _mapping(self.options.get("fallback"))
        if fallback:
            retry = str(fallback["method"]).title()
            start = "Warm if available" if self.options.get("warm_start") else "Cold start"
            primary = f"{start}\n{self.analysis}\nUp to {analysis['max_sweeps']} sweeps"
            self.analysis = (
                primary + f"\nCold retry if needed\n{retry}\nUp to {fallback['max_sweeps']} sweeps"
            )
        elif self.options.get("warm_start"):
            self.analysis += "\nWarm if available"
        self.solvers = _entries(config.get("discipline_solvers"))
        self.system = (
            _solver(settings)
            if method in ("mdf", "idf", "sand", "aao")
            else _solver(
                _mapping(config.get("system_solver")),
                str(self.options.get("system_solver", "SLSQP")),
            )
        )
        if self.options.get("gradient"):
            self.system += "\n" + str(self.options["gradient"]).capitalize() + " gradient"
        workers = self.options.get("workers")
        if isinstance(workers, int) and workers > 1:
            self.system += (
                "\nSerial local solves"
                if any(b.get("local_solve") for b in self.blocks)
                else f"\n{workers} workers"
            )

    def node(self, key: str, role: str, label: str, detail: str = "") -> str:
        self.nodes.append(XDSMNode(key, role, label, detail))
        return key

    def send(self, source: str, target: str, *values: str) -> None:
        for value in values:
            if value and value not in self.links[source, target]:
                self.links[source, target].append(value)

    def labels(self, indices: Iterable[int], prefix: str = "") -> str:
        names = ", ".join(self.model.labels[i] for i in indices)
        return prefix + names if names else ""

    def local(self, j: int, task: str) -> str:
        name = self.model.names[j]
        solver = "HiGHS" if self.method == "bliss" else _solver(_mapping(self.solvers.get(name)))
        detail = f"{task} / {solver}" if len(task) + len(solver) <= 18 else f"{task}\n{solver}"
        return self.node(f"opt{j}", "local optimizer", name, detail)

    def analysis_node(self, j: int) -> str:
        detail = "Powell hybrid" if self.blocks[j].get("local_solve") else ""
        return self.node(f"d{j}", "analysis", self.model.names[j], detail)

    def discipline(self, j: int, source: str) -> str:
        key = self.analysis_node(j)
        self.send(source, key, self.labels(self.model.inputs[j]))
        self.send(key, source, self.labels(self.model.outputs[j]))
        return key


def _simultaneous(p: _Plan) -> None:
    model = p.model
    if p.method in ("aao", "idf") and p.coupled:
        response = "trial response" if p.method == "aao" else "computed response"
        p.system += f"\nConsistency\nTarget equals\n{response}"
    system = p.node("system", "optimizer", "System", p.system)
    p.process.append(system)
    for j, name in enumerate(model.names):
        residuals = p.method in ("aao", "sand")
        key = p.node(f"d{j}", "equations", name) if residuals else p.analysis_node(j)
        p.process.append(key)
        inputs = model.inputs[j]
        p.send(system, key, p.labels(i for i in inputs if i < p.design))
        p.send(
            system,
            key,
            p.labels(
                (i for i in inputs if i >= p.design),
                "Target " if p.method != "sand" else "Trial response ",
            ),
        )
        outputs = p.labels(model.outputs[j])
        if residuals:
            states = p.blocks[j].get("states")
            if isinstance(states, (tuple, list)) and states:
                p.send(system, key, "State " + ", ".join(map(str, states)))
            p.send(system, key, "Trial response " + outputs)
            p.send(key, system, "Governing residuals")
        else:
            p.send(key, system, outputs)
    p.process.append(system)


def _direct(p: _Plan) -> None:
    model = p.model
    system = "system"
    if p.method == "model":
        p.node(system, "model", "Design and terms")
    elif p.method != "analysis":
        p.node(system, "optimizer", "System", p.system)
        p.process.append(system)
    driver = system if p.method == "analysis" else "mda"
    if p.method != "model":
        p.node(driver, "solver", "Coupled analysis", p.analysis)
        p.process.append(driver)
        if p.method != "analysis":
            p.send(system, driver, "Design")
            p.send(driver, system, "Responses", "Sensitivities" if p.method == "aso" else "")
    else:
        driver = system

    embedded = p.options.get("embedded")
    order = list(range(len(model.names))) if p.method in ("model", "aso") else p.order
    if embedded is not None:
        order.sort(key=lambda i: model.names[i] == embedded)
    for j in order:
        name = model.names[j]
        if name == embedded:
            local = p.local(j, "Embedded")
            p.send(driver, local, "Incoming values")
            p.send(local, driver, "Local optimum")
            key = p.discipline(j, local)
            p.process.extend((local, key, local))
            continue
        key = p.analysis_node(j)
        if p.method != "model":
            p.process.append(key)
        for i in model.inputs[j]:
            source = driver if i < p.design else f"d{p.producer[i]}"
            if source == key:
                p.send(key, driver, model.labels[i])
                source = driver
            p.send(source, key, model.labels[i])
        if p.method != "model":
            p.send(key, driver, p.labels(model.outputs[j]))
    if p.method == "model":
        for _, columns in model.terms:
            for i in columns:
                if i >= p.design:
                    p.send(f"d{p.producer[i]}", system, model.labels[i])
    else:
        p.process.append(driver)
        if p.method != "analysis":
            p.process.append(system)


def _distributed(p: _Plan) -> None:
    method = p.method
    if method in ("mdois", "bliss", "csso"):
        _equilibrium(p)
        return
    if method == "bliss2000":
        _weighted(p)
        return
    if method == "eco":
        _elastic(p)
        return

    # These methods set targets at the top level and ask for local solutions.
    exchanges = {
        "co1": ("Projection", "Signed gaps"),
        "co2": ("Projection", "Squared distance over"),
        "epd": ("Exact penalty", "Barrier cost"),
        "ipd": ("Quadratic penalty", "Penalized cost"),
        "qsd": ("Margin", "Optimal margin"),
        "atc": ("Augmented cost", "Copies"),
    }
    if method not in exchanges:
        raise ValueError(f"Unknown recorded method {method}.")
    task, response = exchanges[method]
    model = p.model
    system = p.node("system", "optimizer", "System", p.system)
    p.process.append(system)
    used = {i for owner, cols in model.terms if owner is None for i in cols}
    parents = _entries(p.options.get("parents"))
    groups = _target_tree(p, parents, used) if parents else {}
    p.process.extend(reversed(groups.values()))
    exchanged = p.coupled | used
    if method == "atc":
        for j, name in enumerate(model.names):
            exchanged.update(i for i in model.inputs[j] if i < p.design and model.owners[i] != name)
        for owner, cols in model.terms:
            exchanged.update(i for i in cols if i < p.design and model.owners[i] != owner)
    if method in ("co1", "co2", "atc"):
        for owner, cols in model.terms:
            exchanged.update(
                i for i in cols if i >= p.design and model.names[p.producer[i]] != owner
            )
    for j, name in enumerate(model.names):
        local = p.local(j, task)
        parent = groups.get(str(parents.get(name)), system)
        inputs = set(model.inputs[j])
        for owner, columns in model.terms:
            if owner == name:
                inputs.update(set(columns) - set(model.outputs[j]))
        shared = sorted(i for i in inputs if i < p.design and model.owners[i] != name)
        targets = {i for i in inputs if i >= p.design} | (set(model.outputs[j]) & exchanged)
        if method in ("co1", "co2", "atc"):
            targets.update(i for i in exchanged if i < p.design and model.owners[i] == name)
        extra = {"qsd": "Budget", "atc": "Multipliers", "epd": "Barrier", "ipd": "Penalty"}.get(
            method, ""
        )
        if method == "qsd":
            p.send(parent, local, p.labels(shared, "Shared "))
        else:
            targets.update(shared)
        p.send(parent, local, p.labels(sorted(targets), "Target "), extra)
        p.send(local, parent, response)
        if method in ("co1", "co2"):
            # Only the producer's response is projected. Incoming targets stay fixed.
            copies = sorted(i for i in targets if i < p.design)
            produced = sorted(set(model.outputs[j]) & targets)
            p.send(local, parent, p.labels([*copies, *produced]))
        key = p.discipline(j, local)
        p.process.extend((local, key, local))
    p.process.extend(groups.values())
    p.process.append(system)


def _target_tree(p: _Plan, parents: _Settings, system_terms: set[int]) -> dict[str, str]:
    """Keep links internal to a subsystem out of its parent's target vector."""
    model = p.model
    groups: dict[str, str] = {}
    leaves = set(model.names)
    remaining = set(parents) - leaves
    if {str(v) for v in parents.values()} != remaining | {"system"} or leaves - set(parents):
        raise ValueError("Incomplete recorded target hierarchy.")
    targets: dict[str, list[int]] = {}
    references = {
        name: set(model.inputs[j]) | set(model.outputs[j]) for j, name in enumerate(model.names)
    }
    references["system"] = system_terms.copy()
    for i, owner in enumerate(model.owners):
        references[owner or "system"].add(i)
    for owner, cols in model.terms:
        references[owner or "system"].update(cols)
    while remaining:
        ready = remaining - {str(parents[n]) for n in remaining}
        if not ready:
            raise ValueError("Invalid recorded target hierarchy.")
        for node in sorted(ready):
            groups[node] = f"group{len(groups)}"
            inside = set[int]()
            for child, parent in parents.items():
                if parent == node:
                    inside.update(references.pop(child))
            outside = set[int]().union(*references.values())
            crossing = sorted(inside.intersection(outside))
            references[node] = set(crossing)
            targets[node] = crossing
        remaining -= ready
    for node, key in reversed(groups.items()):
        p.node(key, "coordinator", node, "Reconcile targets")
        parent_key = groups.get(str(parents[node]), "system")
        if targets[node]:
            p.send(parent_key, key, p.labels(targets[node], "Target "), "Multipliers")
            p.send(key, parent_key, "Updated targets")
    return groups


def _equilibrium(p: _Plan) -> None:
    """Start independent local searches from a common coupled solution."""
    mda = p.node("mda", "solver", "Coupled analysis", p.analysis)
    p.process.append(mda)
    for j in p.order:
        p.process.append(p.discipline(j, mda))
    p.process.append(mda)
    if p.method == "csso":
        p.node("fit", "surrogate", "Response fits", "Train and refit")
        p.send(mda, "fit", "Samples")
        p.process.append("fit")
    for j, name in enumerate(p.model.names):
        if p.method == "bliss" and name not in p.model.owners:
            continue
        task = {"mdois": "Local cost", "bliss": "Linear step", "csso": "Hybrid search"}[p.method]
        local = p.local(j, task)
        if p.method == "bliss":
            p.send(mda, local, "Linearization")
            p.send(local, "system", "Step", "Sensitivity")
            p.process.append(local)
        else:
            p.send(
                "fit" if p.method == "csso" else mda,
                local,
                "Fitted peers" if p.method == "csso" else "Fixed inputs",
            )
            p.send(local, mda, "Proposal")
            p.send(local, f"d{j}", "Trial design")
            p.send(f"d{j}", local, "Response")
            p.process.extend((local, f"d{j}", local))
    if p.method == "bliss":
        p.node("system", "optimizer", "Shared step", "HiGHS")
        p.send(mda, "system", "Linearization")
        p.send("system", mda, "Updated design")
        p.process.append("system")
    elif p.method == "csso":
        p.node("system", "optimizer", "System", p.system)
        p.send("fit", "system", "Refitted models")
        p.send("system", mda, "Check design")
        p.process.extend((mda, "fit", "system"))
    p.process.append(mda)


def _weighted(p: _Plan) -> None:
    """Fit optimal responses, then repeat the exact solves at the selected point."""
    system = p.node("system", "optimizer", "System", p.system)
    fit = p.node("fit", "surrogate", "Response fits", "Local optima")
    p.send(fit, system, "Fitted optima")
    for j in range(len(p.model.names)):
        local = p.local(j, "Weighted cost")
        p.send(
            system,
            local,
            "Weights",
            "Design",
            p.labels((i for i in p.model.inputs[j] if i in p.coupled), "Target "),
        )
        p.send(local, fit, "Samples")
        p.send(local, system, "Check optimum")
        key = p.discipline(j, local)
        p.process.extend((local, key, local))
    p.process.extend((fit, system, *p.process, system))


def _elastic(p: _Plan) -> None:
    system = p.node("system", "coordinator", "System", "Projected mean")
    p.process.append(system)
    for j in range(len(p.model.names)):
        local = p.local(j, "Elastic and cost")
        p.send(system, local, "Reference values")
        p.send(local, system, "Proposals")
        key = p.discipline(j, local)
        p.process.extend((local, key, local))
    peer = p.node("models", "linearization", "Peer constraints", "Cost model")
    for j in range(len(p.model.names)):
        p.send(f"opt{j}", peer, "Elastic optimum")
        p.send(peer, f"opt{j}", "Models")
    p.process.extend((peer, *p.process[1:], system))


_TITLES = {
    "model": "Model dependencies",
    "analysis": "Coupled analysis",
    "mdf": "Multidisciplinary feasible (MDF)",
    "idf": "Individual discipline feasible (IDF)",
    "sand": "Simultaneous analysis and design (SAND)",
    "aao": "All-at-once (AAO)",
    "co1": "Collaborative optimization (CO1)",
    "co2": "Collaborative optimization with squared distances (CO2)",
    "atc": "Analytical target cascading (ATC)",
    "aso": "Asymmetric subspace optimization (ASO)",
    "eco": "Enhanced collaborative optimization (ECO)",
    "epd": "Exact penalty decomposition (EPD)",
    "ipd": "Inexact penalty decomposition (IPD)",
    "qsd": "Quasiseparable decomposition (QSD)",
    "mdois": "Multidisciplinary design optimization of independent subspaces (MDOIS)",
    "bliss": "Bilevel integrated system synthesis (BLISS)",
    "bliss2000": "Bilevel integrated system synthesis 2000 (BLISS-2000)",
    "csso": "Concurrent subspace optimization (CSSO)",
}


def _lines(*parts: str) -> list[str]:
    return [
        line
        for part in parts
        for text in part.splitlines()
        for line in wrap(text, 21, break_on_hyphens=False)
    ]


def _heading(i: int, node: XDSMNode) -> str:
    return f"{i + 1}   {node.role.capitalize()}"


def _captions(diagram: XDSM) -> list[str]:
    """Keep process keys, path breaks and branch order identical in both renderers."""
    numbers = {n.key: str(i + 1) for i, n in enumerate(diagram.nodes)}
    captions = []
    for label, paths in diagram.phases:
        routes = [r"\rightarrow ".join(numbers[k] for k in path) for path in paths]
        if routes:
            captions.append(label + "     $" + r"\qquad ".join(routes) + "$")
    return captions


def _plot(diagram: XDSM) -> PlotResult:
    indices = {n.key: i for i, n in enumerate(diagram.nodes)}
    count = len(indices)
    blocks = [[_heading(i, n), *_lines(n.label, n.detail)] for i, n in enumerate(diagram.nodes)]
    cells = {(indices[e.source], indices[e.target]): _lines(*e.quantities) for e in diagram.links}
    rows = [
        max([len(block), *(len(v) for (r, _), v in cells.items() if r == i)])
        for i, block in enumerate(blocks)
    ]
    heights = [0.61 + 0.21 * n for n in rows]
    centers = [sum(heights[:i]) + h / 2 for i, h in enumerate(heights)]
    height = sum(heights)
    captions = _captions(diagram)
    with plt.rc_context({**figure_style(), "text.usetex": False}):
        fig, ax = plt.subplots(
            figsize=(max(6.5, count * 2.15), height + 0.91 + 0.25 * len(captions)),
            layout="constrained",
        )
        ax.set_axis_off()
        ax.set_xlim(-0.5, count - 0.5)
        ax.set_ylim(height, 0)
        fig.suptitle(_TITLES[diagram.architecture])
        ax.set_title(
            "Follow a source row to a quantity, then its column to the receiver.",
        )
        for (i, j), lines in cells.items():
            ax.plot(
                [i, j, j],
                [centers[i], centers[i], centers[j]],
                color=NEUTRAL_COLOR,
                lw=1.1,
                zorder=1,
            )
            ax.text(
                j,
                centers[i],
                "\n".join(lines),
                linespacing=1.3,
                ha="center",
                va="center",
                parse_math=False,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 3},
                zorder=3,
            )
        for i, (node, lines) in enumerate(zip(diagram.nodes, blocks, strict=True)):
            y = centers[i]
            color = item_color(
                {"optimizer": 0, "local optimizer": 3, "analysis": 5, "equations": 5}.get(
                    node.role, 6
                )
            )
            box_height = 0.21 * len(lines) + 0.21
            _box(ax, i, y, 0.87, box_height, color)
            for k, line in enumerate(lines):
                ax.text(
                    i,
                    y + 0.21 * (k - (len(lines) - 1) / 2),
                    line,
                    ha="center",
                    va="center",
                    parse_math=False,
                    color=color if k == 0 else "black",
                )
            for sign in (-1, 1):
                if any(c == i and sign * (r - i) > 0 for r, c in cells):
                    ax.plot(
                        i,
                        y + sign * (box_height / 2 + 0.065),
                        marker="v" if sign < 0 else "^",
                        color=NEUTRAL_COLOR,
                        markersize=7,
                        zorder=4,
                    )
        if captions:
            ax.text(
                0.5,
                -0.01,
                "\n".join(captions),
                linespacing=1.5,
                ha="center",
                va="top",
                transform=ax.transAxes,
            )
        return PlotResult(fig, (ax,))


_TEX = {
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    "|": r"\textbar{}",
    **{c: "\\" + c for c in "{}$%&#_"},
}


def _tex(line: str) -> str:
    """Pass only text through pyXDSM's math-mode labels."""
    content = "".join(_TEX.get(c, c if " " <= c <= "~" else f"U+{ord(c):04X}") for c in line)
    return r"\text{" + content + "}"


def _export(diagram: XDSM, path: str | Path, suffix: str) -> Path:
    destination = Path(path)
    if destination.suffix and destination.suffix.lower() != suffix:
        raise ValueError(f"Expected a {suffix} destination.")
    if not destination.suffix:
        destination = destination.with_suffix(suffix)
    try:
        backend = import_module("pyxdsm.XDSM")
    except ModuleNotFoundError as e:
        raise ImportError("Install pyXDSM to export diagrams.") from e
    output = backend.XDSM(use_sfmath=False, optional_latex_packages=["textcomp"])
    styles = {
        "optimizer": backend.OPT,
        "local optimizer": backend.SUBOPT,
        "solver": backend.SOLVER,
        "coordinator": backend.SOLVER,
        "equations": backend.IFUNC,
        "surrogate": backend.METAMODEL,
    }
    keys = {n.key: f"n{i}" for i, n in enumerate(diagram.nodes)}
    for i, node in enumerate(diagram.nodes):
        labels = [_heading(i, node), *_lines(node.label, node.detail)]
        output.add_system(
            keys[node.key], styles.get(node.role, backend.FUNC), [_tex(line) for line in labels]
        )
    for edge in diagram.links:
        output.connect(
            keys[edge.source], keys[edge.target], [_tex(line) for line in _lines(*edge.quantities)]
        )
    for _, paths in diagram.phases:
        for path_nodes in paths:
            output.add_process([keys[k] for k in path_nodes])

    # Keep user paths out of TeX and compile the same portable source we export.
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        output.write("diagram", build=False, outdir=temp)
        tikz = Path(temp) / "diagram.tikz"
        source = tikz.read_text()
        caption = (
            r"\node[above=3mm] at (current bounding box.north) {\textbf{"
            + _TITLES[diagram.architecture]
            + "}};"
        )
        if diagram.process:
            lines = [*_captions(diagram), "Grey lines carry data. Black arrows show the process."]
            caption += (
                "\n"
                + r"\node[below=3mm] at (current bounding box.south) {"
                + r"\\[3pt]".join(lines)
                + "};"
            )
        source = source.replace(r"\end{tikzpicture}", caption + "\n" + r"\end{tikzpicture}")
        styles_file = resources.files("pyxdsm").joinpath("diagram_styles.tex")
        styles_text = styles_file.read_text(encoding="utf-8")
        include = next(line for line in source.splitlines() if line.startswith(r"\input"))
        portable = (
            source.replace(
                include, "% Styles from pyXDSM (Apache-2.0)\n" + r"\begingroup" + "\n" + styles_text
            )
            + "\n"
            + r"\endgroup"
            + "\n"
        )
        if suffix == ".tikz":
            destination.write_text(portable, encoding="utf-8")
        else:
            tikz.write_text(portable, encoding="utf-8")
            # Resolve the compiler before changing to the diagram directory.
            compiler = shutil.which("pdflatex")
            if compiler is None:
                raise RuntimeError("Install pdflatex to compile XDSM figures.")
            try:
                result = subprocess.run(
                    [
                        Path(compiler).absolute(),
                        "-no-shell-escape",
                        "-halt-on-error",
                        "-interaction=nonstopmode",
                        "diagram.tex",
                    ],
                    cwd=temp,
                    capture_output=True,
                    check=False,
                )
            except FileNotFoundError as e:
                raise RuntimeError("Install pdflatex to compile XDSM figures.") from e
            if result.returncode:
                raise RuntimeError(
                    "pdflatex failed.\n" + result.stdout.decode(errors="replace")[-1400:]
                )
            destination.write_bytes((Path(temp) / "diagram.pdf").read_bytes())
    return destination
