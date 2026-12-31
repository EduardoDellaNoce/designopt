# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Analytical target cascading (ATC) on a tree of subsystems.

The system sets a target for each quantity that crosses a branch boundary.
A branch represents one discipline. It controls its local designs and copies
the shared inputs it uses. Its model produces responses. The system reconciles
the copies and responses with the targets. An input copy lets the consumer's
requirements influence a target even when the producer cannot see those requirements.

The two-level case uses alternating-direction augmented Lagrangian coordination
as in Martins and Lambe, Section F, Algorithm 7. Each objective term belongs
to one subproblem. The local constraints stay explicit. System
constraints and target differences enter the augmented Lagrangian. For a scaled
difference r, multiplier v and penalty p, the added cost is v*r + p*r**2/2.
Inequalities use projected multipliers. All levels solve before multipliers change.

On a deeper tree, a quantity travels up to the lowest common ancestor of its
users and producer. The system participates in every shared design. Each
intermediate coordinator balances its children's new copies against its
parent's previous target. Its bounded quadratic subproblem has a closed form.
This bottom-up sweep is block Gauss-Seidel on the augmented Lagrangian.

Each step stores the penalty used, the next penalty and the updated multipliers.
The multiplier vector lists discipline links, then subsystem links from the
bottom up, then system equalities and inequalities. Within a discipline,
input copies precede response copies, each in packed column order.
The convergence test checks consensus, original feasibility and step size.
It does not certify optimality for nonlinear or nonconvex problems.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray

from .coordination import Session, Values
from .problem import Discipline, Problem


@dataclass(frozen=True, slots=True)
class ATC:
    """Coordinate discipline leaves through a hierarchy of target updates.

    Attributes
    ----------
    penalty : float
        Initial positive, finite quadratic penalty coefficient.
    growth : float
        Finite factor at least one. A primal error ten times larger than the
        dual error raises the penalty. The opposite imbalance reduces it
        towards the initial value. One keeps the penalty fixed.
    parents : mapping of str to str or None
        Child to parent for every node except the root "system". All leaves
        must be discipline names. Internal nodes coordinate copies and carry
        no separate cost or constraints. None connects every discipline to
        the root. With a tree, each retained "edge:child" decision records
        packed columns, copies, updated targets, scaled residuals and multipliers.
        For intermediate subsystems, step.mismatch includes two blocks in
        edge order. The first compares each copy with its parent target.
        The second compares each copy with the value submitted for verification.

    Raises
    ------
    TypeError, ValueError
        A penalty control or node name is invalid. The solve checks the tree.
    """

    penalty: float = 1.0
    growth: float = 1.5
    parents: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        for name, value in (("penalty", self.penalty), ("growth", self.growth)):
            if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"{name} must be a real scalar.")
            if not np.isfinite(float(value)) or value <= 0 or (name == "growth" and value < 1):
                raise ValueError(f"Invalid ATC {name}.")
            object.__setattr__(self, name, float(value))
        if self.parents is not None:
            if not isinstance(self.parents, Mapping):
                raise TypeError("ATC parents must map node names to parent names.")
            if any(
                not isinstance(node, str) or not node.strip()
                for pair in self.parents.items()
                for node in pair
            ):
                raise ValueError("ATC node names must be nonempty text.")
            object.__setattr__(self, "parents", MappingProxyType(dict(self.parents)))


@dataclass(frozen=True, slots=True)
class _Branch:
    """Global column numbers used to exchange one branch's targets and responses."""

    discipline: Discipline
    variables: IntArray
    copies: IntArray
    published: IntArray

    @property
    def links(self) -> IntArray:
        """A self-coupled output has both an input copy and a computed response."""
        return np.concatenate((self.copies, self.published))


def _layout(p: Problem) -> tuple[set[int], tuple[_Branch, ...]]:
    """Find system columns and every local copy or published response."""
    terms = p.objectives + p.inequalities + p.equalities
    root = {i for x in p.designs if x.owner is None for i in p.columns(x)}
    for term in terms:
        if term.owner is None:
            root.update(p.input_columns(term))
    exchanged = root.copy()
    variables: dict[Discipline, IntArray] = {}
    for d in p.disciplines:
        owned = {i for x in p.designs if x.owner == d.name for i in p.columns(x)}
        inputs = set(p.input_columns(d))
        for term in terms:
            if term.owner == d.name:
                inputs.update(set(p.input_columns(term)) - set(p.output_columns(d)))
        exchanged.update(inputs - owned)
        variables[d] = np.array(sorted(inputs | owned), dtype=np.int64)
    targets = np.array(sorted(exchanged), dtype=np.int64)
    branches = tuple(
        _Branch(
            d,
            variables[d],
            np.intersect1d(variables[d], targets),
            np.intersect1d(p.output_columns(d), targets),
        )
        for d in p.disciplines
    )
    if not any(branch.links.size for branch in branches):
        raise ValueError("ATC requires at least one target shared across subproblems.")
    return root, branches


def _order(problem: Problem, method: ATC) -> tuple[str, ...]:
    """List nonroot coordinators after their descendants, breaking ties by name."""
    parents = method.parents
    if parents is None:
        return ()
    leaves = {d.name for d in problem.disciplines}
    if "system" in parents or "system" in leaves:
        raise ValueError("ATC reserves 'system' for the root of the tree.")
    nodes = set(parents)
    groups = set(parents.values()) - {"system"}
    if not groups <= nodes:
        raise ValueError("Every ATC subsystem needs a parent.")
    if nodes - groups != leaves:
        raise ValueError("ATC leaves must be exactly the disciplines in the problem.")
    order = []
    while groups:
        ready = groups - {parents[name] for name in groups}
        if not ready:
            raise ValueError("ATC parents contain a cycle.")
        order.extend(sorted(ready))
        groups -= ready
    return tuple(order)


def check_hierarchy(problem: Problem, method: ATC) -> None:
    """Validate the target tree without calling any analysis.

    Parameters
    ----------
    problem : Problem
        Disciplines and owned terms.
    method : ATC
        Proposed hierarchy.

    Raises
    ------
    ValueError
        The parent map is invalid or the model needs no target exchange.
    """
    _order(problem, method)
    _layout(problem)


@dataclass(frozen=True, slots=True)
class _Tree:
    """Each edge has a contiguous slice in the vector of all copy differences."""

    columns: IntArray
    upward: dict[str, slice]
    incoming: dict[str, IntArray]
    targets: IntArray


def _tree(
    system: set[int], branches: tuple[_Branch, ...], order: tuple[str, ...], method: ATC
) -> _Tree:
    """Keep exchanges within a subtree when nobody else uses the quantity."""
    edges = {b.discipline.name: b.links for b in branches}
    users = Counter(system)
    for columns in edges.values():
        users.update(columns.tolist())
    children: dict[str, list[str]] = {node: [] for node in (*order, "system")}
    for name in (*edges, *order):
        parent = "system" if method.parents is None else method.parents[name]
        children[parent].append(name)

    for node in order:
        inside: Counter[int] = Counter()
        for child in children[node]:
            inside.update(edges[child].tolist())
        # Replace this subtree's links by one copy per external connection.
        crossing = sorted(i for i, count in inside.items() if count < users[i])
        edges[node] = np.asarray(crossing, dtype=np.int64)
        users.subtract(inside)
        users.update(crossing)

    upward = {}
    offset = 0
    for name, columns in edges.items():
        upward[name] = slice(offset, offset + len(columns))
        offset += len(columns)
    positions = np.arange(offset, dtype=np.int64)
    incoming = {
        parent: np.concatenate([positions[upward[c]] for c in names])
        for parent, names in children.items()
    }
    links = np.concatenate(list(edges.values()))
    targets = system.union(links[incoming["system"]].tolist())
    return _Tree(links, upward, incoming, np.array(sorted(targets), dtype=np.int64))


def _augmented(error: FloatArray, multipliers: FloatArray, penalty: float) -> float:
    return float(multipliers @ error + 0.5 * penalty * (error @ error))


def _inner_tolerance(s: Session) -> float:
    """Resolve quadratic changes smaller than the outer agreement tolerance squared."""
    tol = min(s.tolerance, s.options.step_tolerance, 1e-4)
    return max(1e-15, 0.01 * tol**2)


def _local(
    s: Session,
    branch: _Branch,
    target: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    scales: FloatArray,
    multipliers: FloatArray,
    penalty: float,
) -> tuple[FloatArray, FloatArray]:
    """Solve with frozen parent targets and return the copies before reconciliation."""
    n = s.problem.design_width
    d = branch.discipline
    links = branch.links
    output = s.outputs(d)

    def evaluate(point: FloatArray) -> tuple[Values, FloatArray, FloatArray]:
        packed = target.copy()
        packed[branch.variables] = point
        x, y = packed[:n], packed[n:]
        incoming = packed[branch.copies]
        y[output] = s.response(d, x, y)
        copies = np.concatenate((incoming, packed[branch.published]))
        residual = (copies - target[links]) / scales[links]
        local = s.terms(x, y, d.name)
        cost = local.cost + _augmented(residual, multipliers, penalty)
        return Values(cost, local.inequalities, local.equalities), copies, packed

    indices = branch.variables
    optimum = s.minimize(
        d.name,
        target[indices],
        lower[indices],
        upper[indices],
        lambda point: evaluate(point)[0],
        discipline=d,
        scales=scales[indices],
        ftol=_inner_tolerance(s),
    )
    _, copies, packed = evaluate(optimum)
    s.note(f"links:{d.name}", columns=links.astype(float), targets=target[links], copies=copies)
    return copies, packed


def _maximum(values: FloatArray) -> float:
    return float(np.max(np.abs(values), initial=0.0))


def _reconcile(
    node: str,
    tree: _Tree,
    copies: FloatArray,
    targets: FloatArray,
    proposed: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    shift: FloatArray,
) -> None:
    """Solve a subsystem's bounded consensus problem one target at a time."""
    incoming, outgoing = tree.incoming[node], tree.upward[node]
    below, above = tree.columns[incoming], tree.columns[outgoing]
    # This node is the parent below and the child above. The linear price
    # terms therefore shift its preferred values in opposite directions.
    observations = np.concatenate(
        (copies[incoming] + shift[incoming], targets[outgoing] - shift[outgoing])
    )
    columns, groups, counts = np.unique(
        np.concatenate((below, above)), return_inverse=True, return_counts=True
    )
    center = np.bincount(groups, weights=observations / counts[groups])
    proposed[columns] = np.clip(center, lower[columns], upper[columns])
    targets[incoming] = proposed[below]
    copies[outgoing] = proposed[above]


def run(session: Session, method: ATC) -> None:
    """Alternate branch optimization and target coordination until agreement.

    Parameters
    ----------
    session : Session
        One deterministic model with at least one branch connected to the system.
    method : ATC
        Hierarchy and penalty controls.

    Returns
    -------
    None
        Records the branch solutions, target updates and termination in the session.

    Raises
    ------
    ValueError
        The model has no branch links or a target starts outside its bounds.
    CoordinationStop
        A subproblem failed or the work budget was exhausted.
    """
    s = session
    n = s.problem.design_width
    order = _order(s.problem, method)
    root, branches = _layout(s.problem)
    tree = _tree(root, branches, order, method)
    targets, links = tree.targets, tree.columns
    direct = tree.incoming["system"]
    lower = np.concatenate((s.lower, s.y_lower))
    upper = np.concatenate((s.upper, s.y_upper))
    scales = np.concatenate((s.problem.design_scales, s.scales))
    current = np.concatenate((s.x, s.y))
    initial = np.union1d(targets, links)
    if np.any((current[initial] < lower[initial]) | (current[initial] > upper[initial])):
        raise ValueError("ATC targets must start inside their bounds.")

    prices = np.zeros(links.size)
    parent_targets = current[links]
    equality = np.zeros(sum(t.width for t in s.problem.equalities if t.owner is None))
    inequality = np.zeros(sum(t.width for t in s.problem.inequalities if t.owner is None))
    penalty = method.penalty

    def coordinate(point: FloatArray) -> Values:
        trial = current.copy()
        trial[targets] = point
        terms = s.terms(trial[:n], trial[n:], None)
        difference = (copies[direct] - trial[links[direct]]) / scales[links[direct]]
        cost = terms.cost + _augmented(difference, prices[direct], penalty)
        cost += _augmented(terms.equalities, equality, penalty)
        # Eliminate nonnegative inequality slacks at their minimizing values.
        clipped = np.maximum(terms.inequalities, -inequality / penalty)
        cost += _augmented(clipped, inequality, penalty)
        return Values(cost, np.empty(0), np.empty(0))

    for _ in range(s.options.max_iterations):
        # Freeze every parent's targets until all leaves have solved.
        proposed = current.copy()
        copies = np.empty(links.size)
        previous = parent_targets.copy()
        for branch in branches:
            edge = tree.upward[branch.discipline.name]
            local_target = current.copy()
            local_target[links[edge]] = previous[edge]
            local, packed = _local(
                s, branch, local_target, lower, upper, scales, prices[edge], penalty
            )
            copies[edge] = local
            owned = s.local(branch.discipline)
            proposed[owned] = packed[owned]
            outputs = s.outputs(branch.discipline) + n
            proposed[outputs] = packed[outputs]

        # The highest coordinator using a column submits its value for verification.
        if order:
            shift = (prices / penalty) * scales[links]
            for node in order:
                _reconcile(node, tree, copies, parent_targets, proposed, lower, upper, shift)
                edge = tree.upward[node]
                s.note(
                    f"links:{node}",
                    columns=links[edge].astype(float),
                    targets=previous[edge],
                    copies=copies[edge],
                )

        proposed[targets] = s.minimize(
            "system",
            current[targets],
            lower[targets],
            upper[targets],
            coordinate,
            scales=scales[targets],
            ftol=_inner_tolerance(s),
        )
        x, y = proposed[:n], proposed[n:]
        system = s.terms(x, y, None)
        parent_targets[direct] = proposed[links[direct]]
        difference = (copies - parent_targets) / scales[links]
        prices += penalty * difference
        if method.parents is not None:
            for name, edge in tree.upward.items():
                s.note(
                    f"edge:{name}",
                    columns=links[edge].astype(float),
                    copies=copies[edge],
                    targets=parent_targets[edge],
                    residuals=difference[edge],
                    multipliers=prices[edge],
                )
        equality += penalty * system.equalities
        projected = np.maximum(system.inequalities, -inequality / penalty)
        inequality = np.maximum(0.0, inequality + penalty * system.inequalities)

        error = max(_maximum(difference), _maximum(system.equalities), _maximum(projected))
        target_step = _maximum((parent_targets - previous) / scales[links])
        step = max(_maximum((proposed - current) / scales), target_step)
        dual = penalty * target_step
        next_penalty = penalty
        if error > max(s.tolerance, 10 * dual):
            next_penalty *= method.growth
        elif dual > max(s.options.step_tolerance, 10 * error):
            next_penalty = max(method.penalty, penalty / method.growth)
        mismatch = difference
        if order:
            # Small link errors can add up along a deep path. Also check each
            # copy against the submitted value of the same quantity.
            mismatch = np.concatenate((difference, (copies - proposed[links]) / scales[links]))
        feasible = s.record(
            x,
            y,
            mismatch=mismatch,
            penalty=penalty,
            next_penalty=next_penalty,
            multipliers=np.concatenate((prices, equality, inequality)),
            primal_error=error,
            dual_error=dual,
            step=step,
        )
        if feasible and error <= s.tolerance and max(step, dual) <= s.options.step_tolerance:
            s.finish("converged")
            return
        if not np.isfinite(next_penalty):
            s.stop("penalty_overflow")
        current = proposed
        penalty = next_penalty
    s.finish("max_iterations")
