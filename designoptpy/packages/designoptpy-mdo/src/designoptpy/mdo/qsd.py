# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Quasiseparable decomposition (QSD) by optimized local margins.

Martins and Lambe, Algorithm 10 and equations (23) and (24). The system
minimizes its own cost plus a budget for each discipline. It chooses the
shared designs, response targets and budgets. System terms can read only
shared designs and targets. Each discipline varies its own design to maximize
a signed margin. At a nonnegative optimum the local inequalities hold and
the local cost fits its budget. Local equalities and target matching hold
independently of the margin. Unattainable targets can stop a local solve.

When a discipline has no free design, its best margin is the smallest
scaled slack. Its exact equations then depend only on system variables.
The system enforces them directly so a mismatched trial can be corrected.

The system differentiates optimized margins by finite differences. Each probe
solves the local problems again. The history includes these probes. A switch
of active constraints can make a margin nonsmooth. A local optimizer can miss
a better margin on a nonconvex subproblem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from designoptpy.core.arrays import FloatArray, as_vector

from .analysis import _discrepancies
from .coordination import Session, Values
from .problem import Discipline
from .subspaces import check_subspaces, local_values


@dataclass(frozen=True, slots=True)
class QSD:
    """Allocate local objective budgets and check optimized feasibility margins.

    The system evaluation limit includes derivative probes.
    The final check of the submitted budgets is separate.

    Attributes
    ----------
    initial_budgets : tuple of float or None
        One finite budget per discipline in declaration order. None uses the
        local costs at the initial design and supplied incoming targets.
    objective_scales : tuple of float or None
        Positive finite cost scale per discipline. None uses unit scales.
    inequality_scales : tuple of float or None
        Positive finite scale per local inequality column in term order.
        Exclude system inequalities. None uses unit scales.

    Raises
    ------
    ValueError
        A vector or scale is invalid. The solve checks vector lengths.
    """

    initial_budgets: tuple[float, ...] | None = None
    objective_scales: tuple[float, ...] | None = None
    inequality_scales: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Freeze each option and check the scale domains."""
        for name in ("initial_budgets", "objective_scales", "inequality_scales"):
            value = getattr(self, name)
            if value is not None:
                vector = as_vector(value, name=name)
                if name != "initial_budgets" and np.any(vector <= 0):
                    raise ValueError(f"{name} must contain positive scales.")
                object.__setattr__(self, name, tuple(float(v) for v in vector))


def _margin(
    s: Session,
    d: Discipline,
    x: FloatArray,
    y: FloatArray,
    budget: float,
    cost_scale: float,
    constraint_scales: FloatArray,
) -> tuple[FloatArray, FloatArray, float, float, FloatArray]:
    """Return local design, responses, cost, margin and equations for the system."""
    indices = s.local(d)
    outputs = s.outputs(d)
    outgoing = np.intersect1d(outputs, s.coupled)

    if not np.any(s.lower[indices] < s.upper[indices]):
        terms, actual = local_values(s, d, x, y)
        _, agreement = _discrepancies(y[None, outgoing], actual[None, outgoing], s.scales[outgoing])
        equations = np.append(terms.equalities, agreement[0])
        slack = np.append(
            -terms.inequalities / constraint_scales,
            (budget - terms.cost) / cost_scale,
        )
        margin = float(np.min(slack))
        s.note(f"fixed_margin:{d.name}", margin=margin, equalities=equations)
        return x[indices], actual[outputs], terms.cost, margin, equations

    def evaluate(point: FloatArray) -> Values:
        trial = x.copy()
        trial[indices] = point[:-1]
        terms, actual = local_values(s, d, trial, y)
        _, agreement = _discrepancies(y[None, outgoing], actual[None, outgoing], s.scales[outgoing])
        margin = point[-1]
        # With residuals <= 0, increasing the margin tightens every inequality.
        residuals = np.append(
            terms.inequalities + constraint_scales * margin,
            terms.cost - budget + cost_scale * margin,
        )
        return Values(-float(margin), residuals, np.append(terms.equalities, agreement[0]))

    point = s.minimize(
        d.name,
        np.append(x[indices], 0.0),
        np.append(s.lower[indices], -np.inf),
        np.append(s.upper[indices], np.inf),
        evaluate,
        discipline=d,
        scales=np.append(s.problem.design_scales[indices], 1.0),
    )
    trial = x.copy()
    trial[indices] = point[:-1]
    terms, actual = local_values(s, d, trial, y)
    return point[:-1], actual[outputs], terms.cost, float(point[-1]), np.empty(0)


def run(session: Session, method: QSD) -> None:
    """Optimize system budgets under nonnegative optimized margin requirements.

    Parameters
    ----------
    session : Session
        Model and common controls.
    method : QSD
        Starting budgets and reference scales.

    Raises
    ------
    ValueError
        A term or discipline reads an unavailable variable or an option has the wrong width.
    CoordinationStop
        An optimizer failed or the work limit stopped evaluation.
    """
    s = session
    check_subspaces(s.problem, independent=False)
    disciplines = s.problem.disciplines
    count = len(disciplines)
    owners = [
        t.owner for t in s.problem.inequalities if t.owner is not None for _ in range(t.width)
    ]
    costs = (
        np.ones(count)
        if method.objective_scales is None
        else as_vector(method.objective_scales, name="objective_scales", size=count)
    )
    constraints = (
        np.ones(len(owners))
        if method.inequality_scales is None
        else as_vector(method.inequality_scales, name="inequality_scales", size=len(owners))
    )
    scales = [constraints[[o == d.name for o in owners]] for d in disciplines]
    x0, y0 = s.x.copy(), s.y.copy()
    targets = s.coupled
    if np.any((y0[targets] < s.y_lower[targets]) | (y0[targets] > s.y_upper[targets])):
        raise ValueError("QSD starting targets must lie within their declared bounds.")
    if method.initial_budgets is None:
        start = np.array([local_values(s, d, x0, y0)[0].cost for d in disciplines])
    else:
        start = as_vector(method.initial_budgets, name="initial_budgets", size=count)
    initial = np.concatenate((x0[s.shared], y0[targets], start))
    lower = np.concatenate((s.lower[s.shared], s.y_lower[targets], np.full(count, -np.inf)))
    upper = np.concatenate((s.upper[s.shared], s.y_upper[targets], np.full(count, np.inf)))

    def system(point: FloatArray, *, final: bool = False) -> Values:
        if not final and s.final is not None and s.final.number >= s.options.max_system_evaluations:
            s.stop("max_system_evaluations")
        x, y = x0.copy(), y0.copy()
        x[s.shared] = point[: s.shared.size]
        y[targets] = point[s.shared.size : -count]
        budgets = point[-count:]
        terms = s.terms(x, y, None)
        equalities = [terms.equalities]
        local_costs, margins = np.empty(count), np.empty(count)
        for i, d in enumerate(disciplines):
            local, actual, local_costs[i], margins[i], equations = _margin(
                s, d, x, y, float(budgets[i]), float(costs[i]), scales[i]
            )
            equalities.append(equations)
            x[s.local(d)] = local
            outputs = s.outputs(d)
            private = ~np.isin(outputs, targets)
            y[outputs[private]] = actual[private]
        system_cost = float(terms.cost + np.sum(budgets))
        s.record(
            x,
            y,
            budgets=budgets,
            margins=margins,
            local_costs=local_costs,
            minimum_margin=float(np.min(margins)),
            system_cost=system_cost,
        )
        return Values(
            system_cost, np.concatenate((terms.inequalities, -margins)), np.concatenate(equalities)
        )

    units = np.concatenate((s.problem.design_scales[s.shared], s.scales[targets], np.ones(count)))
    optimum = s.minimize(
        "system",
        initial,
        lower,
        upper,
        system,
        scales=units,
        verify_failed=lambda point: system(point, final=True),
    )
    # The last evaluation can be a derivative probe. Verify the submitted budgets.
    final = system(optimum, final=True)
    s.finish("converged" if final.violation <= s.tolerance else "verification_failed")
