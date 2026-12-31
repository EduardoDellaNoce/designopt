# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Collaborative optimization (CO) with independent discipline projections.

The system chooses shared designs, copies of local designs it reads, and response
targets. Each discipline finds the closest feasible copies under its own constraints.
The local objective sums squared design and response differences in units of
their declared scales. The system sees either each signed difference (CO1)
or the minimized squared distance of each discipline (CO2).

CO1 can have redundant equations. The gradient of a CO2 squared distance can vanish
at agreement. Sequential least squares programming (SLSQP) estimates derivatives by
reoptimizing the local projections. Constrained optimization by linear approximations
(COBYLA) offers a derivative-free alternative. Two opposite inequalities enforce a signed
equality. A squared distance needs only an upper bound because it is nonnegative.
A local minimum of a projection may overestimate the true minimum distance.

Continuation solves a sequence of less restrictive system problems before
the requested one. Each solution starts the next stage. A positive width
lets the optimizer move along a narrow feasible region before tightening
agreement. This costs extra projections and can change the local minimum.
All stages share the same work limits and original verification tolerance.

The system evaluation limit includes solver probes.
The final check of the returned targets can add one sweep. The system owns
the cost. A discipline can read shared and own designs, and other response targets.
See Martins and Lambe, Multidisciplinary Design Optimization: A Survey of
Architectures, Algorithm 3 and equations (9) and (10).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray

from .analysis import _discrepancies
from .coordination import Session, Values
from .problem import Discipline


def _validate(value: float, solver: str, schedule: tuple[float, ...]) -> None:
    if solver not in ("SLSQP", "COBYLA"):
        raise ValueError("system_solver must be SLSQP or COBYLA.")
    if not isinstance(schedule, tuple):
        raise TypeError("relaxation_schedule must be a tuple.")
    previous = np.inf
    for bound in (*schedule, value):
        if isinstance(bound, (bool, np.bool_, np.timedelta64)) or not isinstance(
            bound, (int, float, np.integer, np.floating)
        ):
            raise TypeError("Each relaxation must be a real number.")
        if not np.isfinite(bound) or bound < 0:
            raise ValueError("Each relaxation must be finite and nonnegative.")
        if bound >= previous:
            raise ValueError("relaxation_schedule must decrease strictly down to relaxation.")
        previous = bound


@dataclass(frozen=True, slots=True)
class CO1:
    """Pass each optimized copy difference to the system problem.

    Attributes
    ----------
    relaxation : float
        Finite nonnegative bound on each absolute difference. Zero requires equality.
        The final verification still applies the original tolerance.
    system_solver : {"SLSQP", "COBYLA"}
        Point solver for the system problem.
    relaxation_schedule : tuple of float
        Strictly decreasing finite bounds on absolute differences, all above
        relaxation. The empty tuple skips continuation.

    Raises
    ------
    TypeError, ValueError
        Unknown solver or invalid relaxation.
    """

    relaxation: float = 0.0
    system_solver: Literal["SLSQP", "COBYLA"] = "SLSQP"
    relaxation_schedule: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _validate(self.relaxation, self.system_solver, self.relaxation_schedule)


@dataclass(frozen=True, slots=True)
class CO2:
    """Pass each minimized squared distance to the system problem.

    Attributes
    ----------
    relaxation : float
        Finite nonnegative bound on each squared distance. Zero requires equality.
        The final verification still checks each original difference.
    system_solver : {"SLSQP", "COBYLA"}
        Point solver for the system problem.
    relaxation_schedule : tuple of float
        Strictly decreasing finite bounds on squared distances, all above
        relaxation. The empty tuple skips continuation.

    Raises
    ------
    TypeError, ValueError
        Unknown solver or invalid relaxation.
    """

    relaxation: float = 0.0
    system_solver: Literal["SLSQP", "COBYLA"] = "SLSQP"
    relaxation_schedule: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        _validate(self.relaxation, self.system_solver, self.relaxation_schedule)


@dataclass(frozen=True, slots=True)
class _Block:
    """One local problem and the coordinates included in its distance."""

    discipline: Discipline
    variables: IntArray
    copies: IntArray
    private: IntArray
    targets: IntArray


def _layout(s: Session) -> tuple[IntArray, IntArray, list[_Block]]:
    """Copy only referenced local designs and externally visible output components."""
    model = s.problem
    if not model.objectives or any(term.owner is not None for term in model.objectives):
        raise ValueError("Collaborative optimization requires system-owned objectives.")
    terms = model.objectives + model.inequalities + model.equalities
    system = {i for term in terms if term.owner is None for i in model.input_columns(term)}
    designs = np.union1d(s.shared, [i for i in system if i < model.design_width]).astype(np.int64)
    targets = set(s.coupled.tolist())
    blocks = []
    for d in model.disciplines:
        local = s.local(d)
        outputs = s.outputs(d)
        used = set(model.input_columns(d))
        for term in terms:
            columns = model.input_columns(term)
            if term.owner == d.name:
                used.update(columns)
            else:
                targets.update(
                    i - model.design_width for i in columns if i - model.design_width in outputs
                )
        used_designs = np.array([i for i in used if i < model.design_width], dtype=np.int64)
        shared = np.intersect1d(used_designs, s.shared)
        if np.setdiff1d(used_designs, np.concatenate((local, shared))).size:
            raise ValueError(f"{d.name} cannot read a design owned by another discipline.")
        blocks.append(
            _Block(
                d,
                np.concatenate((shared, local)),
                np.concatenate((shared, np.intersect1d(local, designs))),
                np.setdiff1d(local, designs),
                np.array([i for i in outputs if i in targets], dtype=np.int64),
            )
        )
    return designs, np.array(sorted(targets), dtype=np.int64), blocks


def _project(
    s: Session, block: _Block, x: FloatArray, y: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Minimize the distance to one proposal with incoming targets fixed."""
    d = block.discipline
    idx = block.variables

    def differences(point: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        trial = x.copy()
        trial[idx] = point
        values = y.copy()
        values[s.outputs(d)] = s.response(d, trial, y)
        t = block.targets
        _, scaled = _discrepancies(values[None, t], y[None, t], s.scales[t])
        copies = block.copies
        gap = np.concatenate(
            ((trial[copies] - x[copies]) / s.problem.design_scales[copies], scaled[0])
        )
        return trial, values, gap

    def local(point: FloatArray) -> Values:
        trial, values, gap = differences(point)
        terms = s.terms(trial, values, d.name)
        return Values(float(gap @ gap), terms.inequalities, terms.equalities)

    # COBYLA can probe outside a bound. Move only the local starting point.
    # Measure distance from the proposal that the system actually sent.
    start = np.clip(x[idx], s.lower[idx], s.upper[idx])
    optimum = s.minimize(
        d.name,
        start,
        s.lower[idx],
        s.upper[idx],
        local,
        discipline=d,
        scales=s.problem.design_scales[idx],
    )
    trial, values, gap = differences(optimum)
    s.note(
        f"projection:{d.name}",
        optimum=optimum,
        mismatch=gap,
        columns=np.concatenate((block.copies, len(x) + block.targets)).astype(float),
        system=np.concatenate((x[block.copies], y[block.targets])),
        projected=np.concatenate((trial[block.copies], values[block.targets])),
    )
    return trial[block.private], gap


def run(session: Session, method: CO1 | CO2) -> None:
    """Optimize system targets subject to agreement with every local projection.

    Parameters
    ----------
    session : Session
        Models, starting values and common solve controls.
    method : CO1 or CO2
        System inconsistency constraint and optional relaxation.

    Raises
    ------
    ValueError
        A cost is local or a discipline reads a different discipline's local design.
    CoordinationStop
        A subproblem failed or exhausted its budget.
    """
    s = session
    designs, targets, blocks = _layout(s)
    x0, y0 = s.x.copy(), s.y.copy()
    initial = np.concatenate((x0[designs], y0[targets]))
    lower = np.concatenate((s.lower[designs], s.y_lower[targets]))
    upper = np.concatenate((s.upper[designs], s.y_upper[targets]))
    if np.any((initial < lower) | (initial > upper)):
        raise ValueError("Supply initial response targets within their declared bounds.")
    last: FloatArray | None = None
    verified = False

    def system(point: FloatArray, *, relaxation: float, final: bool = False) -> Values:
        nonlocal last, verified
        if not final and s.final is not None and s.final.number >= s.options.max_system_evaluations:
            s.stop("max_system_evaluations")
        x, y = x0.copy(), y0.copy()
        x[designs], y[targets] = point[: len(designs)], point[len(designs) :]
        terms = s.terms(x, y, None)
        gaps = []
        for block in blocks:
            private, gap = _project(s, block, x, y)
            x[block.private] = private
            gaps.append(gap)
        differences = np.concatenate(gaps)
        distances = np.array([gap @ gap for gap in gaps])
        if isinstance(method, CO1):
            agreement = np.concatenate((differences, -differences))
        else:
            agreement = distances

        # Private responses must correspond to the submitted design, even if a
        # discipline chose a different shared copy for its local projection.
        for block in blocks:
            outputs = s.outputs(block.discipline)
            if len(block.targets) != len(outputs):
                local_values = s.response(block.discipline, x, y)
                private_outputs = ~np.isin(outputs, targets)
                y[outputs[private_outputs]] = local_values[private_outputs]
        verified = s.record(
            x,
            y,
            mismatch=differences,
            squared_distances=distances,
            system_cost=terms.cost,
            agreement=differences if isinstance(method, CO1) else distances,
            relaxation=float(relaxation),
        )
        last = point.copy()
        constraints = np.concatenate(
            (
                terms.inequalities,
                terms.equalities,
                -terms.equalities,
                agreement - relaxation,
            )
        )
        return Values(terms.cost, constraints, np.empty(0))

    scales = np.concatenate((s.problem.design_scales[designs], s.scales[targets]))
    for relaxation in (*method.relaxation_schedule, method.relaxation):
        initial = s.minimize(
            "system",
            initial,
            lower,
            upper,
            partial(system, relaxation=relaxation),
            method=method.system_solver,
            verify_failed=partial(system, relaxation=relaxation, final=True),
            scales=scales,
        )
    if last is None or not np.array_equal(last, initial):
        system(initial, relaxation=method.relaxation, final=True)
    s.finish("converged" if verified else "verification_failed")
