# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Differentiate a coupled equilibrium or a constrained local optimum.

For a response y = F(x, y), the direct method solves (I - F_y) y_x = F_x.
A term q has total derivative q_x + q_y y_x. The adjoint method solves
(I - F_y).T w = q_y.T and adds w.T F_x to q_x. It needs one right-hand
side per requested response instead of one per design coordinate.

Each local Jacobian uses the consumer's input order. Summing columns that
refer to the same quantity applies the chain rule for repeated inputs.
Without a callback, perturb only those quantities and keep the others fixed.
The sparse path factors the feedback matrix once. It computes the inverse
one-norm in blocks to avoid storing the complete inverse. This check can
cost more than solving for a few derivatives.

When the optimizer chooses target values, disciplines read those values.
Terms still read responses. For individual discipline feasibility, apply
the chain rule through each computed response. For simultaneous analysis
and design or all-at-once optimization, responses are independent variables.
Differentiate proposed minus computed responses for the governing equations
and target minus response for consistency. Divide each derivative row by
the scale of its equation.

At a smooth local optimum the Karush-Kuhn-Tucker (KKT) equations impose
stationarity of the Lagrangian and zero active residuals. Differentiating
both gives a bordered linear system for changes in designs and multipliers.
This predicts a local branch only. A change of active constraints or competing
optima can invalidate it. Weakly active inequalities have no reliable branch
selection. Numerical checks assume well-scaled quantities and smooth models.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_matrix, csc_matrix, eye
from scipy.sparse.linalg import splu

from designoptpy.core.arrays import (
    FloatArray,
    ImmutableArrayRecord,
    IntArray,
    as_output_group,
    as_vector,
    expand_row,
)
from designoptpy.core.validation import validate_integer
from designoptpy.mdo.analysis import AnalysisResult
from designoptpy.mdo.problem import Discipline, Problem, Term, _partial_matrix
from designoptpy.mdo.states import _LocalEquations

type LocalEvaluation = Callable[[FloatArray, FloatArray], tuple[float, ArrayLike, ArrayLike]]


@dataclass(frozen=True, slots=True, eq=False)
class TotalDerivatives(ImmutableArrayRecord):
    """Derivatives for one converged design row, with one column per design component.

    Attributes
    ----------
    objective : FloatArray
        Gradient vector of the summed objective. Zero if no cost terms exist.
    inequalities, equalities : FloatArray
        Constraint Jacobians in problem order. An absent group has zero rows.
    outputs : FloatArray or None
        Jacobian of all discipline outputs in declaration order, or None if omitted.
    condition_number : float
        Condition number of the feedback linearization. Dense solves use
        the two-norm. Sparse solves use the one-norm.
    probe_rows : int
        Total discipline evaluation rows spent on numerical differentiation.
    discipline_rows : tuple of int
        Probes per discipline in declaration order, counting internal residual
        evaluations for implicit models. Jacobian callbacks cost no probe rows.
    term_rows : tuple of int
        Probe rows per term, in objective, inequality and equality order.
    sparse : bool
        True when the feedback solve used sparse factorization.
    """

    objective: FloatArray
    inequalities: FloatArray
    equalities: FloatArray
    outputs: FloatArray | None
    condition_number: float
    probe_rows: int
    discipline_rows: tuple[int, ...]
    term_rows: tuple[int, ...]
    sparse: bool


@dataclass(frozen=True, slots=True, eq=False)
class OptimalSensitivity(ImmutableArrayRecord):
    """Local response to a parameter change under a fixed active set.

    Attributes
    ----------
    dx_dp : FloatArray
        Optimal design Jacobian, shape (variables, parameters).
    df_dp : FloatArray
        Gradient of the optimized cost, shape (parameters,).
    active : tuple of str
        Active constraint labels. Equalities come first, then inequalities and bounds.
    multipliers : FloatArray
        Lagrange multipliers in active order for residuals at or below zero.
    condition_number : float
        Two-norm condition number of the bordered system.
    evaluations : int
        Local calls including the original point and all finite difference probes.
    """

    dx_dp: FloatArray
    df_dp: FloatArray
    active: tuple[str, ...]
    multipliers: FloatArray
    condition_number: float
    evaluations: int


def _positive(value: float, name: str) -> None:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (float, int, np.floating, np.integer))
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive.")


def _condition(matrix: FloatArray) -> float:
    """Reject unresolved singular values, including near-total feedback cancellation."""
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Nonfinite linear system. Rescale the problem.")
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular[-1] <= np.sqrt(np.finfo(float).eps) * max(1.0, singular[0]):
        raise ValueError("Singular or ill-conditioned linear system. Check the scales.")
    return float(singular[0] / singular[-1])


@dataclass(frozen=True, slots=True)
class _Stencil:
    offsets: FloatArray
    first: FloatArray
    second: FloatArray


def _stencil(x: float, lo: float, hi: float, step: float) -> _Stencil:
    """Use centered differences inside bounds and one-sided formulas near either end."""
    if not lo <= x <= hi or lo == hi:
        raise ValueError("A free coordinate must lie in bounds of positive width.")
    h = step * max(abs(x), 1.0)
    if lo <= x - h and x + h <= hi:
        offsets = np.array([-h, 0.0, h])
        first = np.array([-0.5, 0.0, 0.5])
        second = np.array([1.0, -2.0, 1.0])
    else:
        h = min(h, (hi - x) / 4) if hi - x >= x - lo else -min(h, (x - lo) / 4)
        offsets = np.arange(4) * h
        first = np.array([-1.5, 2.0, -0.5, 0.0])
        second = np.array([2.0, -5.0, 4.0, -1.0])
    if not np.isfinite(x + offsets).all() or abs(h) <= np.finfo(float).eps * max(abs(x), 1.0):
        raise ValueError("The finite difference step cannot resolve the coordinate.")
    return _Stencil(offsets, first / h, second / h**2)


def _numerical_block(
    model: Problem, item: Discipline | Term, base: FloatArray, columns: tuple[int, ...], step: float
) -> tuple[FloatArray, tuple[int, ...], int]:
    """Perturb every occurrence of the same input together, within design bounds."""
    indices, inverse = np.unique(columns, return_inverse=True)
    inputs = base[list(columns)]
    probes = [inputs]
    weights = []
    for i, j in enumerate(indices):
        lo, hi = (model.lower[j], model.upper[j]) if j < model.design_width else (-np.inf, np.inf)
        stencil = _stencil(base[j], lo, hi, step)
        take = (stencil.offsets != 0) & (stencil.first != 0)
        weights.append(stencil.first[take])
        for offset in stencil.offsets[take]:
            trial = inputs.copy()
            trial[inverse == i] += offset
            probes.append(trial)
    batch = np.stack(probes)
    count = 0

    def charge(rows: int) -> None:
        nonlocal count
        count += rows

    raw: ArrayLike
    if isinstance(item.function, _LocalEquations):
        raw = item.function(batch, reserve=charge)
    else:
        count = len(batch)
        raw = item.function(batch)
    name = item.name if isinstance(item, Discipline) else "Term"
    width = len(model.output_columns(item)) if isinstance(item, Discipline) else item.width
    values = as_output_group(raw, len(batch), name=name, finite=True)
    if values.shape[1] != width:
        raise ValueError(f"{name} must return {width} columns.")
    partials = np.empty((width, len(indices)))
    start = 1
    for j, w in enumerate(weights):
        stop = start + len(w)
        partials[:, j] = w @ (values[start:stop] - values[0])
        start = stop
    return partials, tuple(int(j) for j in indices), count


def _assemble(
    model: Problem,
    base: FloatArray,
    constraints: tuple[Term, ...],
    differentiation: str,
    step: float,
    reserve: Callable[[Discipline, int], None] | None,
    *,
    discipline_inputs: FloatArray | None = None,
) -> tuple[csc_matrix, tuple[int, ...]]:
    """Scatter local partials into the global design and response columns."""
    rows: list[IntArray] = []
    cols: list[IntArray] = []
    data: list[FloatArray] = []
    counts = []
    offsets = [model.output_columns(d)[0] - model.design_width for d in model.disciplines]
    # All additive cost terms contribute to the same objective row.
    offsets.extend([model.output_width] * len(model.objectives))
    position = model.output_width + 1
    for term in constraints:
        offsets.append(position)
        position += term.width
    items = model.disciplines + model.objectives + constraints
    for item, offset in zip(items, offsets, strict=True):
        columns = model.input_columns(item)
        count = 0
        if columns:
            source = base
            if isinstance(item, Discipline) and discipline_inputs is not None:
                source = discipline_inputs
            if differentiation == "finite-difference" or (
                differentiation == "auto" and item.jacobian is None
            ):
                numerical, columns, count = _numerical_block(model, item, source, columns, step)
                block = coo_matrix(numerical)
            else:
                if reserve is not None and isinstance(item, Discipline):
                    reserve(item, 1)
                block = coo_matrix(_partial_matrix(item, source[None, columns]))
            rows.append(block.row + offset)
            cols.append(np.asarray(columns)[block.col])
            data.append(block.data)
        counts.append(count)
    shape = (position, len(base))
    if not data:
        return csc_matrix(shape), tuple(counts)
    matrix = csc_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=shape
    )
    if not np.isfinite(matrix.data).all():
        raise ValueError("Nonfinite partial derivatives. Rescale the problem.")
    return matrix, tuple(counts)


def _packed_derivatives(
    model: Problem,
    packed: FloatArray,
    values: FloatArray,
    target_scales: FloatArray,
    *,
    full: bool,
    reserve: Callable[[Discipline, int], None],
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Differentiate the cost and constraint rows when the optimizer enforces coupling."""
    n, m = model.design_width, model.output_width
    target_start = n + m if full else n
    coupled = np.asarray(model.coupling_columns, dtype=np.int64)
    inputs = values.copy()
    if target_scales.size:
        inputs[coupled] = packed[target_start:]
    partials, _ = _assemble(
        model,
        values,
        model.inequalities + model.equalities,
        "analytical",
        0.0,
        reserve,
        discipline_inputs=inputs,
    )
    computed = np.zeros((m, packed.size))
    computed[:, :n] = partials[:m, :n].toarray()
    if target_scales.size:
        computed[:, target_start:] = partials[:m, coupled].toarray()
    elif full:
        computed[:, n:] = partials[:m, n:].toarray()

    with np.errstate(over="ignore", invalid="ignore"):
        if full:
            # Only proposed responses enter the terms and the target discrepancies.
            response = np.zeros_like(computed)
            rows = np.arange(m)
            response[rows, n + rows] = 1.0
            governing = (response - computed) / model.governing_scales[:, None]
        else:
            response = computed
            governing = np.empty((0, packed.size))
        terms = partials[m:, n:] @ response
        terms[:, :n] += partials[m:, :n].toarray()

        agreement = np.empty((0, packed.size))
        if target_scales.size:
            agreement = -response[coupled - n]
            rows = np.arange(target_scales.size)
            agreement[rows, target_start + rows] += 1.0
            agreement /= target_scales[:, None]

    split = 1 + sum(t.width for t in model.inequalities)
    equalities = np.vstack((terms[split:], governing, agreement))
    if not np.isfinite(terms).all() or not np.isfinite(equalities).all():
        raise ValueError("Nonfinite packed derivatives. Rescale the problem.")
    return terms[0], terms[1:split], equalities


def _sparse_solver(
    matrix: csc_matrix,
) -> tuple[float, Callable[[FloatArray, bool], FloatArray]]:
    """Factor once and check sensitivity to singular or nearly singular feedback."""
    try:
        factor = splu(matrix)
    except RuntimeError as error:
        raise ValueError("Singular feedback linearization.") from error

    def solve(rhs: FloatArray, transpose: bool) -> FloatArray:
        return np.asarray(factor.solve(rhs, trans="T" if transpose else "N"))

    norm = float(np.max(abs(matrix).sum(axis=0)))
    m = matrix.shape[0]
    inverse_norm = 0.0
    for start in range(0, m, 32):
        stop = min(start + 32, m)
        rhs = np.zeros((m, stop - start))
        rhs[np.arange(start, stop), np.arange(stop - start)] = 1.0
        inverse = solve(rhs, False)
        if not np.isfinite(inverse).all():
            raise ValueError("Nonfinite inverse feedback matrix.")
        inverse_norm = max(inverse_norm, float(np.linalg.norm(inverse, 1)))
    if max(1.0, norm) * inverse_norm >= 1 / np.sqrt(np.finfo(float).eps):
        raise ValueError("Singular or ill-conditioned linear system. Check the scales.")
    return norm * inverse_norm, solve


def _totals(
    model: Problem,
    base: FloatArray,
    constraints: tuple[Term, ...],
    method: Literal["direct", "adjoint"],
    differentiation: str,
    step: float,
    include_outputs: bool,
    sparse: bool,
    reserve: Callable[[Discipline, int], None] | None = None,
) -> TotalDerivatives:
    """Differentiate the requested responses without recomputing equilibrium."""
    n, m = model.design_width, model.output_width
    partials, counts = _assemble(model, base, constraints, differentiation, step, reserve)
    feedback = eye(m, format="csc") - partials[:m, n:]
    forcing = partials[:m, :n]
    terms = partials[m:]
    if sparse:
        condition, solve = _sparse_solver(feedback)
    else:
        dense = feedback.toarray()
        condition = _condition(dense)

        def solve(rhs: FloatArray, transpose: bool) -> FloatArray:
            return np.linalg.solve(dense.T if transpose else dense, rhs)

    if method == "direct":
        response = solve(forcing.toarray(), False)
        totals = terms[:, :n].toarray() + terms[:, n:] @ response
    else:
        rhs = terms[:, n:].toarray()
        if include_outputs:
            rhs = np.vstack((rhs, np.eye(m)))
        weights = solve(rhs.T, True)
        indirect = (forcing.T @ weights).T
        totals = terms[:, :n].toarray() + indirect[: terms.shape[0]]
        response = indirect[terms.shape[0] :]
    if not np.isfinite(totals).all() or not np.isfinite(response).all():
        raise ValueError("Nonfinite total derivatives. Rescale the problem.")
    split = 1 + sum(t.width for t in model.inequalities)
    disciplines = counts[: len(model.disciplines)]
    return TotalDerivatives(
        totals[0],
        totals[1:split],
        totals[split:],
        response if include_outputs else None,
        condition,
        sum(disciplines),
        disciplines,
        counts[len(disciplines) :],
        sparse,
    )


def total_derivatives(
    analysis: AnalysisResult,
    *,
    row: int = 0,
    method: Literal["direct", "adjoint"] = "direct",
    step: float = 1e-5,
    include_outputs: bool = True,
    differentiation: Literal["auto", "analytical", "finite-difference"] = "auto",
    sparse: bool = False,
) -> TotalDerivatives:
    """Differentiate all design terms at one converged analysis row.

    Parameters
    ----------
    analysis : AnalysisResult
        Completed analysis of smooth, deterministic functions with independent rows.
    row : int
        Zero-based row to differentiate.
    method : {"direct", "adjoint"}
        Linear solve direction. See the module for both equations.
    step : float
        Positive probe size times the greater of one and the absolute coordinate.
        Design probes respect bounds. Response probes require a neighborhood.
    include_outputs : bool
        False saves one adjoint right-hand side per discipline output.
    differentiation : {"auto", "analytical", "finite-difference"}
        Auto uses a declared Jacobian where available and numerical probes
        elsewhere. Analytical requires a Jacobian for each nonconstant block.
        Finite differences bypass all Jacobian callbacks for comparison.
    sparse : bool
        True uses sparse factorization and a one-norm condition check.
        The result arrays remain dense.

    Returns
    -------
    TotalDerivatives
        Numerical derivatives with respect to the physical design.

    Raises
    ------
    TypeError
        The sparse flag is not Boolean.
    ValueError
        Invalid row, options, unresolved probe or singular feedback system.
        Numerical probes require positive width for each used design coordinate.
    """
    row = validate_integer(row, "row", minimum=0)
    if row >= len(analysis.values) or not analysis.converged[row]:
        raise ValueError("Select a converged analysis row.")
    if method not in ("direct", "adjoint") or not isinstance(include_outputs, bool):
        raise ValueError("Use direct or adjoint and a Boolean include_outputs option.")
    _positive(step, "step")
    if differentiation not in ("auto", "analytical", "finite-difference"):
        raise ValueError("Choose auto, analytical or finite-difference differentiation.")
    if not isinstance(sparse, bool):
        raise TypeError("sparse must be Boolean.")
    model = analysis.problem
    return _totals(
        model,
        analysis.values[row],
        model.inequalities + model.equalities,
        method,
        differentiation,
        step,
        include_outputs,
        sparse,
    )


def optimal_sensitivity(
    evaluate: LocalEvaluation,
    optimum: ArrayLike,
    parameters: ArrayLike,
    *,
    bounds: tuple[ArrayLike, ArrayLike] = (-np.inf, np.inf),
    tolerance: float = 1e-5,
    step: float = 1e-4,
) -> OptimalSensitivity:
    """Differentiate the KKT equations at a regular constrained local minimum.

    Parameters
    ----------
    evaluate : callable
        Takes a design vector and a parameter vector. Returns a finite scalar cost
        and finite inequality and equality vectors. Use empty vectors for absent
        groups. Inequalities use residuals at or below zero.
    optimum, parameters : array_like
        Nonempty finite vectors. The parameters must admit two-sided probes.
    bounds : pair of array_like
        Constant design limits, scalar or per coordinate. Each interval has positive width.
    tolerance : float
        Positive absolute tolerance for feasibility, activity and stationarity.
        Active inequality multipliers must exceed it.
    step : float
        Positive relative step for numerical first and second partial derivatives.
        The coordinate scale is the greater of one and its absolute value.

    Returns
    -------
    OptimalSensitivity
        Local design and cost changes for perturbations that preserve the active set.

    Raises
    ------
    ValueError
        Invalid input, violated optimality checks, weak activity, dependent active
        gradients, unresolved curvature or ill-conditioned bordered system.
    """
    _positive(tolerance, "tolerance")
    _positive(step, "step")
    x = as_vector(optimum, name="optimum")
    p = as_vector(parameters, name="parameters")
    n = len(x)
    if not n or not len(p):
        raise ValueError("Both optimum and parameters must be nonempty vectors.")
    lo = expand_row(bounds[0], n, name="lower")
    hi = expand_row(bounds[1], n, name="upper")
    z = np.concatenate((x, p))
    stencils = [
        _stencil(value, lo[j] if j < n else -np.inf, hi[j] if j < n else np.inf, step)
        for j, value in enumerate(z)
    ]

    f, g_raw, h_raw = evaluate(x.copy(), p.copy())
    g = as_vector(g_raw, name="inequalities")
    h = as_vector(h_raw, name="equalities")
    if np.any(g > tolerance) or np.any(np.abs(h) > tolerance):
        raise ValueError("The supplied optimum is infeasible.")
    active_g = np.flatnonzero(g >= -tolerance)
    lower = np.flatnonzero(x - lo <= tolerance)
    upper = np.flatnonzero(hi - x <= tolerance)
    labels = (
        *(f"equality[{i}]" for i in range(len(h))),
        *(f"inequality[{i}]" for i in active_g),
        *(f"lower[{i}]" for i in lower),
        *(f"upper[{i}]" for i in upper),
    )
    if len(labels) > n:
        raise ValueError("Too many active constraints for independent gradients.")

    def pack(a: FloatArray, cost: float, ine: ArrayLike, eq: ArrayLike) -> FloatArray:
        """Keep the original active set even when a probe crosses a boundary."""
        if np.ndim(cost) != 0 or not np.isrealobj(cost) or not np.isfinite(cost):
            raise ValueError("The local cost must be a finite real scalar.")
        return np.concatenate(
            (
                [cost],
                as_vector(eq, name="equalities", size=len(h)),
                as_vector(ine, name="inequalities", size=len(g))[active_g],
                lo[lower] - a[lower],
                a[upper] - hi[upper],
            )
        )

    base = pack(x, f, g, h)
    probes: dict[bytes, FloatArray] = {z.tobytes(): np.zeros_like(base)}

    def difference(i: int, di: float, j: int = 0, dj: float = 0.0) -> FloatArray:
        """Reuse identical probes across the Jacobian and Lagrangian Hessian."""
        trial = z.copy()
        trial[i] += di
        trial[j] += dj
        key = trial.tobytes()
        if key not in probes:
            local = trial[:n]
            probes[key] = pack(local, *evaluate(local, trial[n:])) - base
        return probes[key]

    jac = np.empty((len(base), len(z)))
    for i, stencil in enumerate(stencils):
        jac[:, i] = stencil.first @ np.stack([difference(i, d) for d in stencil.offsets])

    # The active gradients set the multipliers before we differentiate stationarity.
    constraints = jac[1:, :n]
    if labels:
        _condition(constraints)
        multipliers = np.linalg.lstsq(constraints.T, -jac[0, :n], rcond=None)[0]
        if np.any(multipliers[len(h) :] <= tolerance):
            raise ValueError("A weak or negative multiplier prevents a stable active set.")
    else:
        multipliers = np.empty(0)
    lagrangian = np.r_[1.0, multipliers]
    gradient = lagrangian @ jac
    if not np.all(np.isfinite(gradient)) or np.max(np.abs(gradient[:n])) > tolerance:
        raise ValueError("The local point does not satisfy stationarity.")

    # Only design-design and design-parameter blocks enter the KKT system.
    curvature = np.empty((n, len(z)))
    for i, left in enumerate(stencils[:n]):
        curvature[i, i] = (
            left.second @ np.stack([difference(i, d) for d in left.offsets]) @ lagrangian
        )
        for j in range(i + 1, len(z)):
            right = stencils[j]
            mixed = 0.0
            for di, wi in zip(left.offsets, left.first, strict=True):
                for dj, wj in zip(right.offsets, right.first, strict=True):
                    if wi and wj:
                        mixed += wi * wj * (difference(i, di, j, dj) @ lagrangian)
            curvature[i, j] = mixed
            if j < n:
                curvature[j, i] = mixed

    hessian = curvature[:, :n]
    if len(labels) < n:
        tangent = np.linalg.svd(constraints, full_matrices=True)[2][len(labels) :].T
        reduced = tangent.T @ hessian @ tangent
        if not np.isfinite(reduced).all() or np.linalg.eigvalsh(reduced)[0] <= np.sqrt(
            np.finfo(float).eps
        ):
            raise ValueError("No resolved positive curvature on the tangent space.")

    kkt = np.block(
        [
            [hessian, constraints.T],
            [constraints, np.zeros((len(labels), len(labels)))],
        ]
    )
    condition = _condition(kkt)
    rhs = -np.vstack((curvature[:, n:], jac[1:, n:]))
    dx_dp = np.linalg.solve(kkt, rhs)[:n]
    if not np.isfinite(dx_dp).all():
        raise ValueError("Nonfinite optimal sensitivity. Rescale the problem.")
    return OptimalSensitivity(dx_dp, gradient[n:], labels, multipliers, condition, len(probes))
