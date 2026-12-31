# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Coordinate discipline optima by exact or inexact penalty decomposition.

The system chooses shared designs and coupling targets. Each discipline chooses
its own copy of the shared designs and its local designs. It minimizes its cost
plus a penalty on scaled copy and output differences under local constraints.
System terms must be absent. At each system trial, solve the local problems again.
Use the full optimized values in the master objective, as in DeMiguel and Murray,
equations (4) and (29). Dropping local costs can make different designs with
perfect agreement indistinguishable.

A fixed incoming target can make a local problem infeasible before the master
can improve it. Optional input copies let each consumer adjust that target
within its bounds. The consumer pays a penalty for the difference.
Each discipline records scaled differences in model column order for each
group. Shared copies minus designs come first, then targets minus computed
outputs, then incoming copies minus targets.

Inexact penalty decomposition (IPD) increases the weight of a quadratic
penalty. Exact penalty decomposition (EPD) uses an absolute-value penalty
and decreases a logarithmic barrier on positive elastic variables. Exactness
requires the weight to exceed the relevant multiplier magnitudes. Neither
agreement nor a small barrier proves that condition. Nonunique local optima
can make the master objective nonsmooth. The methods assume smooth functions
and sufficiently accurate local solves.

Near agreement the penalty curvature grows with the quadratic weight in IPD
and with the squared weight divided by the barrier in EPD. Both levels measure
steps from the current proposal in units proportional to the inverse square
root of this curvature. This keeps finite differences near the proposal as the
penalty stiffens. At large offsets, a lower bound on these units keeps the
default probes distinct in physical coordinates. Scaling can change which
local optimum the search reaches.

References
----------
Martins and Lambe, Multidisciplinary Design Optimization: A Survey of
Architectures, Algorithm 8. DeMiguel and Murray, A Local Convergence Analysis
of Bilevel Decomposition Algorithms, https://optimization-online.org/wp-content/uploads/2004/04/866.pdf
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, IntArray

from .analysis import _discrepancies
from .coordination import Session, Values
from .problem import Discipline
from .subspaces import check_subspaces, local_values


def _positive(value: float, name: str) -> float:
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    if not 0 < float(value) < np.inf:
        raise ValueError(f"{name} must be finite and positive.")
    return float(value)


@dataclass(frozen=True, slots=True)
class EPD:
    """Use a fixed exact penalty and reduce the barrier after each master solve.

    Attributes
    ----------
    weight : float
        Positive finite coefficient of the sum of absolute discrepancies.
    barrier : float
        Positive finite initial barrier parameter. Convergence also requires this
        parameter to reach the coordination step tolerance.
    decay : float
        Factor in (0, 1) applied to the barrier each round.
    copy_inputs : bool
        Add one bounded local variable per distinct incoming scalar target
        and penalize disagreement. False keeps incoming targets fixed.

    Raises
    ------
    TypeError, ValueError
        A control has the wrong type or lies outside its domain.
    """

    weight: float = 10.0
    barrier: float = 0.1
    decay: float = 0.1
    copy_inputs: bool = False

    def __post_init__(self) -> None:
        for name in ("weight", "barrier", "decay"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        if self.decay >= 1:
            raise ValueError("decay must be less than one.")
        if not isinstance(self.copy_inputs, bool):
            raise TypeError("copy_inputs must be a bool.")


@dataclass(frozen=True, slots=True)
class IPD:
    """Increase a quadratic penalty until the copies agree within tolerance.

    Attributes
    ----------
    weight : float
        Positive finite initial coefficient of the sum of squared discrepancies.
    growth : float
        Finite multiplier greater than one applied to the weight each round.
    copy_inputs : bool
        Optimize bounded copies of incoming targets as in EPD.

    Raises
    ------
    TypeError, ValueError
        A control has the wrong type or lies outside its domain.
    """

    weight: float = 1.0
    growth: float = 10.0
    copy_inputs: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "weight", _positive(self.weight, "weight"))
        object.__setattr__(self, "growth", _positive(self.growth, "growth"))
        if self.growth <= 1:
            raise ValueError("growth must be greater than one.")
        if not isinstance(self.copy_inputs, bool):
            raise TypeError("copy_inputs must be a bool.")


def _elastic(error: FloatArray, ratio: float) -> tuple[FloatArray, FloatArray]:
    """Minimize the barrier penalty over t - s = error with s, t positive.

    The stationary sum s + t is ratio + hypot(ratio, error), where ratio is
    barrier / weight. Compute the smaller elastic variable without subtraction.
    As the barrier vanishes, the sum approaches the absolute error.
    """
    size = np.abs(error)
    smaller = ratio / (1.0 + size / (ratio + np.hypot(ratio, size)))
    return smaller + np.maximum(-error, 0), smaller + np.maximum(error, 0)


def _step_scale(weight: float, barrier: float) -> float:
    """Limit the probe contraction so a small slope remains resolvable."""
    radius = np.sqrt(barrier) / weight if barrier else 1.0 / np.sqrt(weight)
    # Keep a square-root-epsilon probe at least epsilon**(3/4) in scaled units.
    return float(np.clip(radius, np.finfo(float).eps ** 0.25, 1.0))


def _units(
    session: Session,
    center: FloatArray,
    scales: FloatArray,
    factors: FloatArray,
    free: BoolArray,
) -> FloatArray:
    """Keep the default finite difference at least two physical spacings wide."""
    with np.errstate(over="ignore", under="ignore"):
        floor = 2 * np.spacing(np.abs(center)) / np.sqrt(np.finfo(float).eps)
        if np.any(free & (floor > scales)):
            session.stop("unresolved_derivative")
        return np.where(free, np.maximum(scales * factors, floor), scales)


def _check_resolution(
    session: Session, point: FloatArray, units: FloatArray, free: BoolArray
) -> None:
    """Reject collapsed probes if the endpoint moved far from the original center."""
    with np.errstate(over="ignore", under="ignore"):
        if np.any(free & (units * np.sqrt(np.finfo(float).eps) < np.spacing(np.abs(point)))):
            session.stop("unresolved_derivative")


def _incoming(session: Session, discipline: Discipline) -> IntArray:
    """A local term reads computed outputs and shares all other copies with the model."""
    p = session.problem
    columns = set(p.input_columns(discipline))
    owned = set(p.output_columns(discipline))
    for term in p.objectives + p.inequalities + p.equalities:
        if term.owner == discipline.name:
            columns.update(set(p.input_columns(term)) - owned)
    targets = sorted(columns.intersection(p.coupling_columns))
    return np.array(targets, dtype=np.int64) - p.design_width


@dataclass(frozen=True, slots=True)
class _Local:
    design: FloatArray
    input_copies: FloatArray
    discrepancy: FloatArray
    values: Values
    penalty: float


def _discipline(
    session: Session,
    discipline: Discipline,
    x: FloatArray,
    y: FloatArray,
    incoming: IntArray,
    weight: float,
    barrier: float,
) -> _Local:
    """Optimize one local design and its copies at fixed system targets."""
    shared = session.shared
    local = session.local(discipline)
    outputs = session.outputs(discipline)
    outgoing = np.intersect1d(outputs, session.coupled)
    # Normalize displacements to temper the curvature of large penalties.
    # A local variable can affect the penalty through an outgoing response.
    variables = np.concatenate((shared, local))
    factors = np.full(len(variables) + len(incoming), _step_scale(weight, barrier))
    if not outgoing.size:
        factors[len(shared) : len(variables)] = 1.0
    scale = session.problem.design_scales
    center = np.concatenate((x[variables], y[incoming]))
    lower = np.concatenate((session.lower[variables], session.y_lower[incoming]))
    upper = np.concatenate((session.upper[variables], session.y_upper[incoming]))
    scales = np.concatenate((scale[variables], session.scales[incoming]))
    units = _units(session, center, scales, factors, lower != upper)
    if incoming.size:
        # A binary unit makes multiplication by the scale exact. This limits
        # finite-difference noise at active constraints on incoming copies.
        _, exponent = np.frexp(units[len(variables) :])
        units[len(variables) :] = np.ldexp(0.5, exponent)
    error_scales = np.concatenate(
        (scale[shared], session.scales[outgoing], session.scales[incoming])
    )

    def observe(z: FloatArray) -> _Local:
        design = x.copy()
        design[variables] = z[: len(variables)]
        copies = z[len(variables) :]
        inputs = y.copy()
        inputs[incoming] = copies
        terms, response = local_values(session, discipline, design, inputs)
        _, difference = _discrepancies(
            np.concatenate((design[shared], y[outgoing], copies))[None, :],
            np.concatenate((x[shared], response[outgoing], y[incoming]))[None, :],
            error_scales,
        )
        error = difference[0]
        if barrier:
            slack, excess = _elastic(error, barrier / weight)
            penalty = weight * np.sum(slack + excess) - barrier * np.sum(
                np.log(slack) + np.log(excess)
            )
        else:
            penalty = weight * (error @ error)
        return _Local(design, copies, error, terms, float(penalty))

    def objective(z: FloatArray) -> Values:
        trial = observe(z)
        v = trial.values
        return Values(v.cost + trial.penalty, v.inequalities, v.equalities)

    optimum = session.minimize(
        discipline.name,
        center,
        lower,
        upper,
        objective,
        discipline=discipline,
        scales=units,
        origin=center,
        ftol=1e-12,
    )
    _check_resolution(session, optimum, units, lower != upper)
    chosen = observe(optimum)
    session.note(
        f"copy:{discipline.name}",
        center=center,
        units=units,
        targets=y[session.coupled],
        local_design=chosen.design[variables],
        input_copies=chosen.input_copies,
        discrepancy=chosen.discrepancy,
        local_cost=chosen.values.cost,
        penalty=chosen.penalty,
    )
    return chosen


def _master(
    session: Session, weight: float, barrier: float, incoming: tuple[IntArray, ...]
) -> tuple[FloatArray, FloatArray, list[_Local]]:
    """Minimize the sum of optimized penalized costs for one parameter pair."""
    shared, coupled = session.shared, session.coupled

    def solve_locals(z: FloatArray) -> tuple[FloatArray, FloatArray, list[_Local]]:
        x, y = session.x.copy(), session.y.copy()
        x[shared], y[coupled] = z[: len(shared)], z[len(shared) :]
        decisions = [
            _discipline(session, d, x, y, columns, weight, barrier)
            for d, columns in zip(session.problem.disciplines, incoming, strict=True)
        ]
        return x, y, decisions

    def objective(z: FloatArray) -> Values:
        _, _, decisions = solve_locals(z)
        cost = sum(item.values.cost + item.penalty for item in decisions)
        return Values(cost, np.empty(0), np.empty(0))

    center = np.concatenate((session.x[shared], session.y[coupled]))
    scales = np.concatenate((session.problem.design_scales[shared], session.scales[coupled]))
    lower = np.concatenate((session.lower[shared], session.y_lower[coupled]))
    upper = np.concatenate((session.upper[shared], session.y_upper[coupled]))
    factors = np.full(len(center), _step_scale(weight, barrier))
    units = _units(session, center, scales, factors, lower != upper)
    optimum = session.minimize(
        "system",
        center,
        lower,
        upper,
        objective,
        scales=units,
        origin=center,
        ftol=1e-12,
    )
    _check_resolution(session, optimum, units, lower != upper)
    return solve_locals(optimum)


def run(session: Session, method: EPD | IPD) -> None:
    """Solve successive master problems until copy and original requirements hold.

    Parameters
    ----------
    session : Session
        One model with local objectives and constraints only.
    method : EPD or IPD
        Penalty controls. Each sweep records the current parameter values,
        local copy errors, sum of local costs and penalized master objective.

    Raises
    ------
    ValueError
        A system term or a reference to another discipline's private data exists.
    """
    p = session.problem
    terms = p.objectives + p.inequalities + p.equalities
    if any(t.owner is None for t in terms):
        raise ValueError("Penalty decomposition requires local terms only.")
    check_subspaces(p, independent=False)
    incoming = tuple(
        _incoming(session, d) if method.copy_inputs else np.empty(0, dtype=np.int64)
        for d in p.disciplines
    )

    weight = method.weight
    barrier = method.barrier if isinstance(method, EPD) else 0.0
    for _ in range(session.options.max_iterations):
        if not np.isfinite(weight) or (
            isinstance(method, EPD) and not 0 < barrier / weight < np.inf
        ):
            session.stop("penalty_range")
        x, y, decisions = _master(session, weight, barrier, incoming)
        for d, decision in zip(p.disciplines, decisions, strict=True):
            x[session.local(d)] = decision.design[session.local(d)]
            outputs = session.outputs(d)
            private = ~np.isin(outputs, session.coupled)
            if private.any():
                # Private outputs have no system targets. Compute them at the shared design.
                y[outputs[private]] = session.response(d, x, y)[private]
            if barrier:
                slack, excess = _elastic(decision.discrepancy, barrier / weight)
                session.note(d.name, slack=slack, excess=excess)

        mismatch = np.concatenate([item.discrepancy for item in decisions])
        local_cost = sum(item.values.cost for item in decisions)
        penalty = sum(item.penalty for item in decisions)
        parameters = {"barrier": barrier} if isinstance(method, EPD) else {}
        feasible = session.record(
            x,
            y,
            mismatch=mismatch,
            weight=weight,
            **parameters,
            penalty=penalty,
            local_cost=local_cost,
            master_value=local_cost + penalty,
            shared_copies=np.concatenate([item.design[session.shared] for item in decisions]),
        )
        if feasible and barrier <= session.options.step_tolerance:
            session.finish()
            return
        if isinstance(method, EPD):
            barrier *= method.decay
        else:
            weight *= method.growth
    session.finish("max_iterations")
