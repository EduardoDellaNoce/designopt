# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bi-level integrated system synthesis 2000 (BLISS-2000).

The system chooses shared designs, coupling targets and weights on discipline
responses. Each discipline minimizes its weighted responses under its own
constraints. The system uses fitted responses of these *local optima* to impose
target agreement and evaluate its own objective and constraints. The weights
let the system explore different local tradeoffs.

Each round samples a bounded region, fits one model per discipline, solves the
system problem and repeats the exact local solves at the selected point. A poor
fit reduces the sampling region. Convergence requires a small step, accurate
predictions, target agreement and feasibility in the original problem.

This follows Martins and Lambe, Algorithm 6 and equations (16) and (17).
The move limits and sampling rule are implementation choices. Local optima
can switch abruptly. Weighted sums need not expose every Pareto optimum.
Convergence does not certify stationarity of the original problem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from designoptpy.core.arrays import FloatArray, IntArray, as_float_array, expand_row

from .analysis import _discrepancies
from .coordination import Session, Values
from .fitting import Fitter, Predictor, SurrogateOptions, fit_quadratic
from .problem import Discipline


@dataclass(frozen=True, slots=True)
class BLISS2000:
    """Fit the outputs of optimized disciplines for a system search.

    System terms read shared designs and outputs. All objectives belong to the
    system. A discipline reads shared and own designs and incoming targets.
    Local constraints read shared and own designs and that discipline's outputs.

    Attributes
    ----------
    weights : float or tuple of float
        Initial finite preference per output column, or one for all. Negative
        weights favor larger responses. Each discipline needs a nonzero weight.
    weight_variation : float
        Fraction in [0, 1) by which each weight can vary about its initial value.
    radius : float
        Positive finite initial move limit. Each shared design step uses the
        larger of its scale and its initial magnitude. Weights use the larger
        of one and their initial magnitude. Targets use output scales.
    fitter : Fitter
        Map normalized sample rows and optimized responses to a predictor.
        The default uses a quadratic least-squares fit.
    surrogate : SurrogateOptions
        Sampling, competing fitters and prediction accuracy. The default uses
        axial and pairwise perturbations. A prediction miss halves the radius.
        Sample and validation counts sum local parameter rows across disciplines.

    Raises
    ------
    TypeError, ValueError
        A parameter has an invalid type or value.
    """

    weights: float | tuple[float, ...] = 1.0
    weight_variation: float = 0.5
    radius: float = 1.0
    fitter: Fitter = fit_quadratic
    surrogate: SurrogateOptions = field(default_factory=SurrogateOptions)

    def __post_init__(self) -> None:
        """Check numerical controls before the first discipline optimization."""
        for name in ("radius", "weight_variation"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number.")
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if self.radius <= 0 or not 0 <= self.weight_variation < 1:
            raise ValueError("Use radius > 0 and 0 <= weight_variation < 1.")
        if not callable(self.fitter):
            raise TypeError("fitter must be callable.")
        if not isinstance(self.surrogate, SurrogateOptions):
            raise TypeError("surrogate must be SurrogateOptions.")
        weights = as_float_array(self.weights, name="weights")
        if weights.ndim > 1 or not weights.size or not np.isfinite(weights).all():
            raise ValueError("Use one finite weight or a vector of finite weights.")
        if weights.ndim == 1:
            object.__setattr__(self, "weights", tuple(float(v) for v in weights))
        else:
            object.__setattr__(self, "weights", float(weights))


def _validate(s: Session, weights: FloatArray) -> None:
    """Check that the sampled coordinates determine every local solve."""
    p = s.problem
    if any(term.owner is not None for term in p.objectives):
        raise ValueError("BLISS-2000 requires system objectives.")
    shared = set(s.shared)
    for term in p.objectives + p.inequalities + p.equalities:
        if term.owner is None and any(
            i < p.design_width and i not in shared for i in p.input_columns(term)
        ):
            raise ValueError("BLISS-2000 system terms cannot read local designs.")
    for d in p.disciplines:
        if not np.any(weights[s.outputs(d)]):
            raise ValueError(f"{d.name} needs a nonzero response weight.")
        designs = shared.union(s.local(d))
        if any(i < p.design_width and i not in designs for i in p.input_columns(d)):
            raise ValueError(f"{d.name} cannot read another discipline's local designs.")
        allowed = designs.union(p.output_columns(d))
        for term in p.inequalities + p.equalities:
            if term.owner == d.name and not allowed.issuperset(p.input_columns(term)):
                raise ValueError(
                    f"{d.name} constraints require own outputs and own or shared designs."
                )


def _local_optimum(
    s: Session, d: Discipline, point: FloatArray, label: str
) -> tuple[FloatArray, FloatArray]:
    """Minimize the weighted responses while holding the system parameters fixed."""
    local, outputs = s.local(d), s.outputs(d)
    x, y = s.x.copy(), s.y.copy()
    x[s.shared] = point[: s.shared.size]
    y[s.coupled] = point[s.shared.size : s.shared.size + s.coupled.size]
    weights = point[s.shared.size + s.coupled.size :][outputs]
    incoming = y.copy()

    def evaluate(design: FloatArray) -> Values:
        x[local] = design
        y[outputs] = s.response(d, x, incoming)
        constraints = s.terms(x, y, d.name)
        return Values(float(weights @ y[outputs]), constraints.inequalities, constraints.equalities)

    optimum = s.minimize(
        label,
        x[local],
        s.lower[local],
        s.upper[local],
        evaluate,
        discipline=d,
        scales=s.problem.design_scales[local],
    )
    x[local] = optimum
    return optimum, s.response(d, x, incoming)


@dataclass(frozen=True, slots=True)
class _Model:
    """The subset of system parameters and fitted output columns for one discipline."""

    columns: IntArray
    outputs: IntArray
    predict: Predictor
    sample_count: int
    validation_count: int
    selected_fitter: int


def _fit(
    s: Session,
    method: BLISS2000,
    d: Discipline,
    center: FloatArray,
    delta: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
    version: int,
) -> _Model:
    """Train on successful local solves at shared designs, incoming targets and weights."""
    reads = set(s.problem.input_columns(d))
    targets = [i for i, j in enumerate(s.problem.coupling_columns) if j in reads]
    columns = np.concatenate(
        (
            np.arange(s.shared.size),
            s.shared.size + np.asarray(targets, dtype=np.int64),
            s.shared.size + s.coupled.size + s.outputs(d),
        )
    )
    columns = columns[upper[columns] > lower[columns]]
    normalized, count = method.surrogate._samples(
        np.zeros(columns.size),
        (lower[columns] - center[columns]) / delta[columns],
        (upper[columns] - center[columns]) / delta[columns],
        step=1.0,
    )
    inputs = np.clip(center[columns] + normalized * delta[columns], lower[columns], upper[columns])
    if np.unique(inputs, axis=0).shape[0] != len(inputs):
        raise ValueError("The prescribed BLISS-2000 samples coincide at this numerical scale.")
    designs = np.empty((len(inputs), s.local(d).size))
    responses = np.empty((len(inputs), s.outputs(d).size))
    for k, row in enumerate(inputs):
        point = center.copy()
        point[columns] = row
        designs[k], responses[k] = _local_optimum(s, d, point, f"sample:{d.name}")
    s.note(
        f"fit:{d.name}",
        version=float(version),
        columns=columns.astype(float),
        inputs=inputs[:count],
        normalized_inputs=normalized[:count],
        local_designs=designs[:count],
        responses=responses[:count],
    )
    predict, index = method.surrogate._select(
        s, d, version, method.fitter, normalized, responses, count
    )
    return _Model(columns, s.outputs(d), predict, count, len(inputs) - count, index)


def _system(
    s: Session,
    models: list[_Model],
    center: FloatArray,
    scales: FloatArray,
    delta: FloatArray,
    lower: FloatArray,
    upper: FloatArray,
) -> tuple[FloatArray, FloatArray, float]:
    """Optimize the system on fitted responses and impose scaled target agreement."""
    x = s.x.copy()
    prediction = np.empty_like(s.y)

    def evaluate(point: FloatArray) -> Values:
        x[s.shared] = point[: s.shared.size]
        targets = point[s.shared.size : s.shared.size + s.coupled.size]
        parameters = (point - center) / delta
        for model in models:
            outputs = as_float_array(
                model.predict(parameters[None, model.columns]), name="prediction"
            )
            if outputs.shape != (1, model.outputs.size) or not np.isfinite(outputs).all():
                raise ValueError("A BLISS-2000 predictor must return one finite row of responses.")
            prediction[model.outputs] = outputs[0]
        system = s.terms(x, prediction, None)
        _, agreement = _discrepancies(
            targets[None, :], prediction[None, s.coupled], s.scales[s.coupled]
        )
        return Values(
            system.cost, system.inequalities, np.concatenate((system.equalities, agreement[0]))
        )

    point = s.minimize("system", center, lower, upper, evaluate, scales=scales)
    predicted_cost = evaluate(point).cost
    return point, prediction, predicted_cost


def run(session: Session, method: BLISS2000) -> None:
    """Coordinate weighted local optima and check exact responses after each system solve."""
    s = session
    weights = expand_row(method.weights, s.y.size, name="weights")
    _validate(s, weights)
    # Pack shared designs, input targets and preference weights in this order.
    center = np.concatenate((s.x[s.shared], s.y[s.coupled], weights))
    span = method.weight_variation * np.abs(weights)
    lower = np.concatenate((s.lower[s.shared], s.y_lower[s.coupled], weights - span))
    upper = np.concatenate((s.upper[s.shared], s.y_upper[s.coupled], weights + span))
    if np.any((center < lower) | (center > upper)):
        raise ValueError("Initial coupling targets must lie in their bounds.")
    scales = np.maximum(1.0, np.abs(center))
    scales[: s.shared.size] = np.maximum(s.problem.design_scales[s.shared], np.abs(s.x[s.shared]))
    scales[s.shared.size : s.shared.size + s.coupled.size] = s.scales[s.coupled]
    radius = method.radius
    tolerance = method.surrogate.prediction_tolerance
    if tolerance is None:
        tolerance = s.tolerance
    for version in range(1, s.options.max_iterations + 1):
        with np.errstate(over="ignore", under="ignore"):
            delta = radius * scales
            lo, hi = np.maximum(lower, center - delta), np.minimum(upper, center + delta)
        if not (
            np.all(np.isfinite(delta) & (delta > 0))
            and np.isfinite(lo).all()
            and np.isfinite(hi).all()
        ) or np.any((lo == hi) & (lower != upper)):
            raise ValueError("The BLISS-2000 sampling region exceeds floating-point resolution.")
        models = [_fit(s, method, d, center, delta, lo, hi, version) for d in s.problem.disciplines]
        point, predicted, predicted_cost = _system(s, models, center, scales, delta, lo, hi)

        # Verify the local optima with the selected parameters.
        x, y = s.x.copy(), s.y.copy()
        x[s.shared] = point[: s.shared.size]
        for d in s.problem.disciplines:
            x[s.local(d)], y[s.outputs(d)] = _local_optimum(s, d, point, f"verify:{d.name}")
        targets = point[s.shared.size : s.shared.size + s.coupled.size]
        _, discrepancy = _discrepancies(predicted[None, :], y[None, :], s.scales)
        error = float(np.max(np.abs(discrepancy)))
        step = max(
            float(np.max(np.abs(point - center) / scales)),
            float(np.max(np.abs(x - s.x) / np.maximum(s.problem.design_scales, np.abs(s.x)))),
        )
        # Preserve the selected targets. The session checks them against the exact
        # outputs and evaluates the original terms at the checked responses.
        submitted = y.copy()
        submitted[s.coupled] = targets
        next_radius = radius * method.surrogate.contraction if error > tolerance else radius
        feasible = s.record(
            x,
            submitted,
            predicted_cost=predicted_cost,
            predicted_outputs=predicted,
            verified_outputs=y,
            weights=point[-s.y.size :],
            targets=targets,
            model_error=error,
            step=step,
            radius=radius,
            next_radius=next_radius,
            prediction_tolerance=tolerance,
            selected_fitters=np.array([model.selected_fitter for model in models], dtype=float),
            sample_count=float(sum(model.sample_count for model in models)),
            validation_count=float(sum(model.validation_count for model in models)),
        )
        if feasible and error <= tolerance and step <= s.options.step_tolerance:
            s.finish("converged")
            return
        radius = next_radius
        center = point
    s.finish("max_iterations")
