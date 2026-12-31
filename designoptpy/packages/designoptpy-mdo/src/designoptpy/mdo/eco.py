# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Enhanced collaborative optimization (ECO).

Each discipline first minimizes its constraint violations with the shared design
and incoming responses fixed. An elastic variable is a nonnegative amount by which
a constraint may be violated. The optimized local design determines how the
discipline's residuals change when the shared design moves.

Each discipline then minimizes a quadratic model of the system cost. It enforces
its own constraints exactly. It pays for changes to shared variables and responses,
and for violations of linear models of other disciplines' constraints. Finally,
the system minimizes squared disagreement with the proposals. With independent
bounds the solution is the mean shared design and the individual proposed outputs,
projected onto their target bounds.

The default follows Algorithm 4 and equations 11 to 13 in Martins and Lambe
(2013). With coupling models, each discipline also proposes incoming responses.
It enforces its own response equations exactly and pays for violating linearized
peer equations. The system averages all proposed copies of each response.
This variant follows the shared response approach of Roth and Kroo (2008),
https://doi.org/10.2514/6.2008-5841. A peer can then account for the effect
of a shared design change on a response it does not calculate.

The method needs at least two disciplines, shared design variables, system cost terms
and only local inequalities. Every output has a target within its declared bounds.
Pass local designs to the system cost through outputs. Choose scales so that
deviations in the scaled design and response coordinates are comparable.
Finite penalties can leave incompatible proposals. Agreement and a small step
are stopping tests, without a guarantee of optimality.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from designoptpy.core.arrays import FloatArray
from designoptpy.point import Bounds
from designoptpy.point.differentiation import (
    finite_difference_gradient_and_hessian,
    finite_difference_jacobian,
)

from .coordination import Session, Values
from .problem import Discipline, Term
from .sensitivities import optimal_sensitivity
from .subspaces import local_values


@dataclass(frozen=True, slots=True)
class ECO:
    """Set the local penalties and the calculation of optimized constraint slopes.

    The default estimates the change by solving the feasibility problem again.
    The alternative differentiates the Karush-Kuhn-Tucker (KKT) equations.
    It requires a regular optimum and two-sided shared parameter probes.

    Attributes
    ----------
    consistency_weight : float
        Positive finite weight on squared changes from the current shared values.
    elastic_weight : float
        Positive finite cost per unit of peer constraint violation. Choose it
        larger than the expected constraint multipliers.
    sensitivity : {"reoptimize", "kkt"}
        Method for differentiating a local feasibility optimum. At a nonunique
        solution, reoptimization follows the branch selected by the local solver.
        Bound multipliers for the KKT option refer to scaled bounds.
    difference_step : float
        Positive finite relative step for derivatives and the quadratic cost model.
    model_couplings : bool
        Include all responses in the shared variables and model peer response
        equations. False keeps incoming responses fixed in each proposal.
        True requires local optimizers that handle equality constraints.

    Raises
    ------
    TypeError
        The coupling model switch is not a Boolean.
    ValueError
        A control is outside its domain.
    """

    consistency_weight: float = 0.1
    elastic_weight: float = 10.0
    sensitivity: Literal["reoptimize", "kkt"] = "reoptimize"
    difference_step: float = 1e-4
    model_couplings: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model_couplings, bool):
            raise TypeError("model_couplings must be a bool.")
        for name in ("consistency_weight", "elastic_weight", "difference_step"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_, np.timedelta64))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive.")
            object.__setattr__(self, name, float(value))
        if self.sensitivity not in ("reoptimize", "kkt"):
            raise ValueError("sensitivity must be 'reoptimize' or 'kkt'.")


def _check(s: Session) -> None:
    problem = s.problem
    if len(problem.disciplines) < 2 or not s.shared.size:
        raise ValueError("ECO needs at least two disciplines and a shared design.")
    if not problem.objectives or any(term.owner is not None for term in problem.objectives):
        raise ValueError("ECO requires system objectives only.")
    if problem.equalities or any(term.owner is None for term in problem.inequalities):
        raise ValueError("ECO accepts only local inequalities.")
    owners = [x.owner for x in problem.designs for _ in range(x.width)]
    consumers: tuple[Discipline | Term, ...] = (
        *problem.disciplines,
        *problem.inequalities,
        *problem.objectives,
    )
    for item in consumers:
        owner = item.name if isinstance(item, Discipline) else item.owner
        for column in problem.input_columns(item):
            if column < len(owners) and owners[column] not in (owner, None):
                raise ValueError("ECO requires each local design to be read only by its owner.")
    if np.any((s.y < s.y_lower) | (s.y > s.y_upper)):
        raise ValueError("ECO needs initial targets within bounds for all outputs.")


@dataclass(frozen=True, slots=True)
class _Model:
    local: FloatArray
    elastic: FloatArray
    residual: FloatArray
    slope: FloatArray
    limits: int


def _relax(residual: FloatArray, elastic: FloatArray, limits: int) -> tuple[FloatArray, FloatArray]:
    """Relax each limit with one slack and each equation with a signed pair."""
    # Each pair costs the absolute error at the optimum. One equality avoids
    # redundant active inequalities when the gap vanishes.
    stop = limits + (len(residual) - limits) // 2
    gaps = residual[limits:stop] - elastic[limits:stop] + elastic[stop:]
    return residual[:limits] - elastic[:limits], gaps


def _feasibility(s: Session, d: Discipline, method: ECO) -> _Model:
    """Construct a linear peer model after minimizing the sum of local violations."""
    local, shared = s.local(d), s.shared
    p = s.x[shared]
    limits = sum(term.width for term in s.problem.inequalities if term.owner == d.name)
    outputs = s.outputs(d)
    equations = len(outputs) if method.model_couplings else 0
    count = limits + 2 * equations
    if method.model_couplings:
        p = np.concatenate((p, s.y))
    if not count:
        return _Model(s.x[local], np.empty(0), np.empty(0), np.empty((0, len(p))), limits)

    def constraints(u: FloatArray, parameters: FloatArray) -> FloatArray:
        x = s.x.copy()
        x[local], x[shared] = u, parameters[: len(shared)]
        if not method.model_couplings:
            return local_values(s, d, x, s.y)[0].inequalities
        y = parameters[len(shared) :]
        own, evaluated = local_values(s, d, x, y)
        gap = (evaluated[outputs] - y[outputs]) / s.scales[outputs]
        return np.concatenate((own.inequalities, gap, -gap))

    def elastic_problem(
        z: FloatArray, parameters: FloatArray
    ) -> tuple[float, FloatArray, FloatArray]:
        violation = z[len(local) :]
        residual = constraints(z[: len(local)], parameters)
        inequalities, gaps = _relax(residual, violation, limits)
        return float(violation.sum()), inequalities, gaps

    lower = np.concatenate((s.lower[local], np.zeros(count)))
    upper = np.concatenate((s.upper[local], np.full(count, np.inf)))
    units = np.concatenate((s.problem.design_scales[local], np.ones(count)))
    scales = s.problem.design_scales[shared]
    lo, hi = s.lower[shared], s.upper[shared]
    if method.model_couplings:
        scales = np.concatenate((scales, s.scales))
        lo, hi = np.concatenate((lo, s.y_lower)), np.concatenate((hi, s.y_upper))

    def solve(u: FloatArray, parameters: FloatArray) -> FloatArray:
        start = np.concatenate((u, np.maximum(0, constraints(u, parameters))))
        if not len(local):
            # With no local design, the smallest admissible slacks are known.
            return start
        return s.minimize(
            f"feasibility:{d.name}",
            start,
            lower,
            upper,
            lambda z: Values(*elastic_problem(z, parameters)),
            discipline=d,
            scales=units,
        )

    optimum = solve(s.x[local], p)
    u, elastic = optimum[: len(local)], optimum[len(local) :]
    residual = constraints(u, p)
    bounds = Bounds(lo / scales, hi / scales)

    if method.sensitivity == "kkt" and len(local):
        try:
            derivative = optimal_sensitivity(
                lambda z, q: elastic_problem(z * units, q * scales),
                optimum / units,
                p / scales,
                bounds=(lower / units, upper / units),
                step=method.difference_step,
            )
        except ValueError:
            s.note(f"kkt_failed:{d.name}", local=u, elastic=elastic, residual=residual)
            s.stop("sensitivity_unavailable")
        s.note(
            f"kkt:{d.name}",
            multipliers=derivative.multipliers,
            condition_number=derivative.condition_number,
        )
        local_slope = derivative.dx_dp[: len(local)] * units[: len(local), None] / scales

        def modeled(parameters: FloatArray) -> FloatArray:
            return constraints(u + local_slope @ (parameters - p), parameters)

        slope = (
            finite_difference_jacobian(
                lambda q: modeled(q * scales),
                p / scales,
                relative_step=method.difference_step,
                bounds=bounds,
                value_at_point=residual,
            )
            / scales
        )
    else:

        def reoptimized(parameters: FloatArray) -> FloatArray:
            best = solve(u, parameters)[: len(local)]
            return np.concatenate((best, constraints(best, parameters)))

        derivatives = (
            finite_difference_jacobian(
                lambda q: reoptimized(q * scales),
                p / scales,
                relative_step=method.difference_step,
                bounds=bounds,
                value_at_point=np.concatenate((u, residual)),
            )
            / scales
        )
        local_slope, slope = derivatives[: len(local)], derivatives[len(local) :]

    s.note(
        f"linear:{d.name}",
        local=u,
        elastic=elastic,
        residual=residual,
        local_slope=local_slope,
        slope=slope,
    )
    return _Model(u, elastic, residual, slope, limits)


@dataclass(frozen=True, slots=True)
class _Cost:
    value: float
    gradient: FloatArray
    hessian: FloatArray


def _cost(s: Session, method: ECO) -> _Cost:
    """Approximate the system cost in shared design and output coordinates."""
    reference = np.concatenate((s.x[s.shared], s.y))
    scales = np.concatenate((s.problem.design_scales[s.shared], s.scales))

    def cost(z: FloatArray) -> float:
        x = s.x.copy()
        x[s.shared] = z[: len(s.shared)]
        return s.terms(x, z[len(s.shared) :], None).cost

    value = cost(reference)
    bounds = Bounds(
        np.concatenate((s.lower[s.shared], s.y_lower)) / scales,
        np.concatenate((s.upper[s.shared], s.y_upper)) / scales,
    )
    gradient, hessian = finite_difference_gradient_and_hessian(
        lambda z: cost(z * scales),
        reference / scales,
        relative_step=method.difference_step,
        bounds=bounds,
        value_at_point=value,
    )
    gradient = gradient / scales
    hessian = hessian / scales[:, None] / scales
    s.note("quadratic", reference=reference, value=value, gradient=gradient, hessian=hessian)
    return _Cost(value, gradient, hessian)


def _propose(
    s: Session, d: Discipline, method: ECO, models: dict[Discipline, _Model], cost: _Cost
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Minimize the local model with exact own constraints and elastic peer constraints."""
    shared, local, outputs = s.shared, s.local(d), s.outputs(d)
    designs = np.concatenate((shared, local))
    peers = [model for other, model in models.items() if other is not d]
    initial = np.concatenate((s.x[shared], models[d].local))
    lower, upper = s.lower[designs], s.upper[designs]
    units = s.problem.design_scales[designs]
    if method.model_couplings:
        # Start on the local response equations when the target bounds allow it.
        x, y = s.x.copy(), s.y.copy()
        x[local] = models[d].local
        y[outputs] = s.response(d, x, s.y)
        y = np.clip(y, s.y_lower, s.y_upper)
        change = np.concatenate((np.zeros(len(shared)), y - s.y))
        slacks = np.concatenate(
            [np.maximum(0, peer.residual + peer.slope @ change) for peer in peers]
        )
        initial = np.concatenate((initial, y))
        lower, upper = np.concatenate((lower, s.y_lower)), np.concatenate((upper, s.y_upper))
        units = np.concatenate((units, s.scales))
    else:
        slacks = np.concatenate([peer.elastic for peer in peers])
    offset = len(initial)
    initial = np.concatenate((initial, slacks))

    def evaluate(z: FloatArray) -> Values:
        x = s.x.copy()
        x[designs] = z[: len(designs)]
        if method.model_couplings:
            y = z[len(designs) : offset]
            own, evaluated = local_values(s, d, x, y)
            equations = (evaluated[outputs] - y[outputs]) / s.scales[outputs]
            discrepancy = (y - s.y) / s.scales
        else:
            own, y = local_values(s, d, x, s.y)
            equations = np.empty(0)
            discrepancy = (y[outputs] - s.y[outputs]) / s.scales[outputs]
        delta = x[shared] - s.x[shared]
        step = np.concatenate((delta, y - s.y))
        predicted = cost.value + cost.gradient @ step + 0.5 * step @ cost.hessian @ step
        scaled_delta = delta / s.problem.design_scales[shared]
        penalty = method.consistency_weight * (
            scaled_delta @ scaled_delta + discrepancy @ discrepancy
        )
        elastic = z[offset:]
        inequalities = [own.inequalities]
        equalities = [equations]
        first = 0
        for peer in peers:
            stop = first + len(peer.residual)
            modeled = peer.residual + peer.slope @ (step if method.model_couplings else delta)
            limits, gaps = _relax(modeled, elastic[first:stop], peer.limits)
            inequalities.append(limits)
            equalities.append(gaps)
            first = stop
        return Values(
            float(predicted + penalty + method.elastic_weight * elastic.sum()),
            np.concatenate(inequalities),
            np.concatenate(equalities),
        )

    best = s.minimize(
        f"proposal:{d.name}",
        initial,
        np.concatenate((lower, np.zeros(len(slacks)))),
        np.concatenate((upper, np.full(len(slacks), np.inf))),
        evaluate,
        discipline=d,
        scales=np.concatenate((units, np.ones(len(slacks)))),
    )
    x = s.x.copy()
    x[designs] = best[: len(designs)]
    response = best[len(designs) : offset] if method.model_couplings else s.response(d, x, s.y)
    elastic = best[offset:]
    s.note(f"copy:{d.name}", shared=x[shared], local=x[local], elastic=elastic, response=response)
    return x, response, elastic


def run(session: Session, method: ECO) -> None:
    """Coordinate all local proposals from the same reference values."""
    s = session
    _check(s)
    for _ in range(s.options.max_iterations):
        models = {d: _feasibility(s, d, method) for d in s.problem.disciplines}
        cost = _cost(s, method)
        x, responses = s.x.copy(), s.y.copy()
        copies: list[FloatArray] = []
        proposals: list[FloatArray] = []
        peer_elastic = 0.0
        for d in s.problem.disciplines:
            proposal, response, elastic = _propose(s, d, method, models, cost)
            x[s.local(d)] = proposal[s.local(d)]
            if method.model_couplings:
                proposals.append(response)
            else:
                responses[s.outputs(d)] = response
            copies.append(proposal[s.shared])
            peer_elastic += float(elastic.sum())

        # Equation 11 separates by coordinate.
        x[s.shared] = np.mean(copies, axis=0)
        if method.model_couplings:
            responses = np.stack(proposals)
            targets = np.clip(responses.mean(axis=0), s.y_lower, s.y_upper)
        else:
            targets = np.clip(responses, s.y_lower, s.y_upper)
        difference = (np.stack(copies) - x[s.shared]) / s.problem.design_scales[s.shared]
        mismatch = np.concatenate((difference.ravel(), ((targets - responses) / s.scales).ravel()))
        consistency_cost = float(mismatch @ mismatch)
        step = np.concatenate(((x - s.x) / s.problem.design_scales, (targets - s.y) / s.scales))
        copy_step = float(np.max(np.abs(step)))
        feasible = s.record(
            x,
            targets,
            mismatch=mismatch,
            consistency_cost=consistency_cost,
            elastic=sum(float(model.elastic.sum()) for model in models.values()),
            peer_elastic=peer_elastic,
            copy_step=copy_step,
        )
        if (
            feasible
            and np.hypot.reduce(mismatch) <= s.tolerance
            and copy_step <= s.options.step_tolerance
            and peer_elastic <= s.tolerance
        ):
            s.finish()
            return
    s.finish("max_iterations")
