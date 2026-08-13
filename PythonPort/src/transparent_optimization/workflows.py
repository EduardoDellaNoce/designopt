"""High-level solver dispatch, evaluation logging, and mapped-design workflows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from transparent_optimization.adapters import scipy_differential_evolution, scipy_minimize
from transparent_optimization.bayesian import bayesian_optimization
from transparent_optimization.constrained import (
    method_of_moving_asymptotes,
    sequential_linear_programming,
    sequential_quadratic_programming,
)
from transparent_optimization.local import (
    conjugate_gradient,
    modified_newton,
    quasi_newton,
    steepest_descent,
)
from transparent_optimization.multiobjective import pareto_search
from transparent_optimization.options import (
    BayesianOptions,
    DifferentialEvolutionOptions,
    GeneticAlgorithmOptions,
    LocalOptions,
    MmaOptions,
    ModifiedNewtonOptions,
    ParetoSearchOptions,
    ParticleSwarmOptions,
    PatternSearchOptions,
    SamplingOptions,
    SlpOptions,
    SqpOptions,
)
from transparent_optimization.pattern import pattern_search
from transparent_optimization.population import (
    differential_evolution,
    genetic_algorithm,
    particle_swarm,
)
from transparent_optimization.problem import (
    Bounds,
    ConstraintValues,
    FloatArray,
    NonlinearConstraints,
    ObjectiveFunction,
    OptimizationProblem,
    as_points,
)
from transparent_optimization.results import MultiobjectiveOptimizationResult, OptimizationResult
from transparent_optimization.sampling import sampling_optimization

type SolverOptions = (
    LocalOptions
    | ModifiedNewtonOptions
    | GeneticAlgorithmOptions
    | DifferentialEvolutionOptions
    | ParticleSwarmOptions
    | SamplingOptions
    | BayesianOptions
    | SlpOptions
    | SqpOptions
    | MmaOptions
    | PatternSearchOptions
    | ParetoSearchOptions
    | Mapping[str, object]
)
type SolverResult = OptimizationResult | MultiobjectiveOptimizationResult
type SolverFunction = Callable[[OptimizationProblem], SolverResult]


class ResponseMapping(Protocol):
    """Bottom-up mapping interface used by the mapped-design workflow."""

    def response(self, samples: FloatArray) -> object:
        """Return performance, physical feasibility, and optional metadata."""


class DeficitEvaluator(Protocol):
    """Design-evaluator interface used by performance-score optimization."""

    def evaluate(self, samples: FloatArray) -> object:
        """Return an object or tuple containing performance and physical deficits."""


@runtime_checkable
class _DeficitResponse(Protocol):
    performance_deficit: object
    physical_feasibility_deficit: object
    metadata: object | None


@runtime_checkable
class _MeasureResponse(Protocol):
    performance_measure: object
    physical_feasibility_measure: object
    metadata: object | None


@dataclass(frozen=True, slots=True)
class ObjectiveLog:
    """Exact and flattened objective-call history."""

    inputs: tuple[FloatArray, ...]
    values: tuple[FloatArray, ...]

    @property
    def samples(self) -> FloatArray:
        """All logged inputs concatenated with samples in rows."""

        return _stack_history(self.inputs)

    @property
    def objectives(self) -> FloatArray:
        """All logged objective outputs concatenated with samples in rows."""

        normalized: list[FloatArray] = []
        for inputs, values in zip(self.inputs, self.values, strict=True):
            samples = np.asarray(inputs)
            sample_count = 1 if samples.ndim == 1 else samples.shape[0]
            output = np.asarray(values, dtype=np.float64)
            if output.ndim == 0:
                output = output.reshape(1, 1)
            elif output.ndim == 1:
                output = (
                    output.reshape(sample_count, 1)
                    if output.size == sample_count
                    else output.reshape(1, -1)
                )
            normalized.append(output)
        return _stack_history(tuple(normalized))


class ObjectiveLogger:
    """Callable objective logger that keeps its call history in the instance."""

    def __init__(self, objective: ObjectiveFunction) -> None:
        if not callable(objective):
            raise TypeError("objective must be callable.")
        self.objective = objective
        self._inputs: list[FloatArray] = []
        self._values: list[FloatArray] = []

    def __call__(self, points: FloatArray) -> FloatArray | float:
        """Evaluate and retain one exact call without changing its layout."""

        samples = np.asarray(points, dtype=np.float64)
        values = np.asarray(self.objective(points), dtype=np.float64)
        self._inputs.append(samples.copy())
        self._values.append(values.copy())
        return float(values) if values.ndim == 0 else values

    @property
    def history(self) -> ObjectiveLog:
        """Return immutable copies of the exact and flattened history."""

        return ObjectiveLog(tuple(self._inputs), tuple(self._values))

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped objective."""

        self._inputs.clear()
        self._values.clear()


@dataclass(frozen=True, slots=True)
class ConstraintLog:
    """Exact constraint-call history."""

    inputs: tuple[FloatArray, ...]
    values: tuple[ConstraintValues, ...]

    @property
    def samples(self) -> FloatArray:
        """All logged inputs concatenated with samples in rows."""

        return _stack_history(self.inputs)

    @property
    def inequality(self) -> FloatArray:
        """All logged inequality residuals concatenated by call."""

        return _stack_history(tuple(item.inequality for item in self.values))

    @property
    def equality(self) -> FloatArray:
        """All logged equality residuals concatenated by call."""

        return _stack_history(tuple(item.equality for item in self.values))


class ConstraintLogger:
    """Callable, instance-local constraint logger with exact call boundaries."""

    def __init__(self, constraints: NonlinearConstraints) -> None:
        if not isinstance(constraints, NonlinearConstraints):
            raise TypeError("constraints must be NonlinearConstraints.")
        self.constraints = constraints
        self._inputs: list[FloatArray] = []
        self._values: list[ConstraintValues] = []

    def __call__(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Evaluate and retain one constraint call."""

        samples = as_points(points)
        values = self.constraints.evaluate(samples)
        self._inputs.append(samples.copy())
        self._values.append(values)
        return values.inequality.copy(), values.equality.copy()

    @property
    def history(self) -> ConstraintLog:
        """Return immutable exact and flattened constraint history."""

        return ConstraintLog(tuple(self._inputs), tuple(self._values))

    def reset(self) -> None:
        """Clear all retained calls while keeping the wrapped constraints."""

        self._inputs.clear()
        self._values.clear()


@dataclass(frozen=True, slots=True)
class ResponseRecord:
    """One mapped design evaluation retained by a high-level workflow."""

    designs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray
    metadata: object | None = None


@dataclass(frozen=True, slots=True)
class MappedOptimizationResult:
    """Optimization result plus reconstructed design and mapping history."""

    design: FloatArray
    objective: float
    optimization: OptimizationResult
    evaluations: tuple[ResponseRecord, ...]


def solve(
    problem: OptimizationProblem,
    solver: str | SolverFunction = "scipy-minimize",
    *,
    options: SolverOptions | None = None,
) -> SolverResult:
    """Solve a problem through one normalized, explicitly dispatched contract.

    String names select bundled solvers. A custom callable receives the typed
    problem directly; close over custom options in that callable. Solvers without a
    native implementation run through SciPy adapters.
    """

    if callable(solver):
        if options is not None:
            raise ValueError("close over options when supplying a custom solver callable.")
        return solver(problem)
    name = solver.casefold().replace("_", "-")
    aliases = {
        "optimization-constrained-local-wrapper": "scipy-minimize",
        "optimization-genetic-algorithm-wrapper": "genetic-algorithm",
        "optimization-pareto-search-wrapper": "pareto-search",
        "optimization-pattern-search-wrapper": "pattern-search",
    }
    name = aliases.get(name, name)
    if problem.has_integer_variables and name not in {
        "genetic-algorithm",
        "differential-evolution",
        "particle-swarm",
        "sampling",
        "scipy-differential-evolution",
    }:
        problem.require_continuous(name)
    if name == "steepest-descent":
        return steepest_descent(problem, options=_expect(options, LocalOptions))
    if name == "conjugate-gradient":
        return conjugate_gradient(problem, options=_expect(options, LocalOptions))
    if name == "quasi-newton":
        return quasi_newton(problem, options=_expect(options, LocalOptions))
    if name == "modified-newton":
        return modified_newton(problem, options=_expect(options, ModifiedNewtonOptions))
    if name == "genetic-algorithm":
        return genetic_algorithm(problem, options=_expect(options, GeneticAlgorithmOptions))
    if name == "differential-evolution":
        return differential_evolution(
            problem, options=_expect(options, DifferentialEvolutionOptions)
        )
    if name == "particle-swarm":
        return particle_swarm(problem, options=_expect(options, ParticleSwarmOptions))
    if name == "sampling":
        return sampling_optimization(problem, options=_expect(options, SamplingOptions))
    if name == "bayesian":
        return bayesian_optimization(problem, options=_expect(options, BayesianOptions))
    if name == "slp":
        return sequential_linear_programming(problem, options=_expect(options, SlpOptions))
    if name == "sqp":
        return sequential_quadratic_programming(problem, options=_expect(options, SqpOptions))
    if name == "mma":
        return method_of_moving_asymptotes(problem, options=_expect(options, MmaOptions))
    if name == "pattern-search":
        return pattern_search(problem, options=_expect(options, PatternSearchOptions))
    if name == "pareto-search":
        return pareto_search(problem, options=_expect(options, ParetoSearchOptions))
    if name == "scipy-minimize":
        return scipy_minimize(problem, options=_mapping_options(options))
    if name == "scipy-differential-evolution":
        return scipy_differential_evolution(problem, options=_mapping_options(options))
    supported = (
        "steepest-descent, conjugate-gradient, quasi-newton, modified-newton, "
        "genetic-algorithm, differential-evolution, particle-swarm, sampling, "
        "bayesian, slp, sqp, mma, pattern-search, pareto-search, scipy-minimize, "
        "scipy-differential-evolution"
    )
    raise ValueError(f"unknown solver {solver!r}; supported names are {supported}.")


def optimization_constrained_local_wrapper(
    problem: OptimizationProblem, *, options: Mapping[str, object] | None = None
) -> OptimizationResult:
    """Run the SciPy constrained local minimizer on the problem."""

    return scipy_minimize(
        problem,
        method="SLSQP",
        options=None if options is None else dict(options),
    )


def optimization_genetic_algorithm_wrapper(
    problem: OptimizationProblem, *, options: GeneticAlgorithmOptions | None = None
) -> OptimizationResult:
    """Run the native genetic algorithm."""

    return genetic_algorithm(problem, options=options)


def optimization_pattern_search_wrapper(
    problem: OptimizationProblem, *, options: PatternSearchOptions | None = None
) -> OptimizationResult:
    """Run the native bounded pattern search."""

    return pattern_search(problem, options=options)


def optimization_pareto_search_wrapper(
    problem: OptimizationProblem, *, options: ParetoSearchOptions | None = None
) -> MultiobjectiveOptimizationResult:
    """Run the native bounded Pareto search."""

    return pareto_search(problem, options=options)


def nonlinear_constraint_violation(
    points: object,
    constraints: NonlinearConstraints,
    *,
    equality_penalty_factor: float = 10.0,
) -> FloatArray:
    """Return the linear-inequality plus squared-equality constraint violation."""

    if equality_penalty_factor < 0.0 or not np.isfinite(equality_penalty_factor):
        raise ValueError("equality_penalty_factor must be finite and nonnegative.")
    values = constraints.evaluate(points)
    inequality = np.sum(np.maximum(values.inequality, 0.0), axis=1)
    equality = equality_penalty_factor * np.sum(values.equality**2, axis=1)
    return np.asarray(inequality + equality, dtype=np.float64)


def optimize_quantities_of_interest(
    mapping: ResponseMapping,
    initial_design: object,
    lower: object,
    upper: object,
    objective: Callable[[FloatArray, FloatArray], FloatArray | float],
    *,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None = None,
    fixed_variables: object | None = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
) -> MappedOptimizationResult:
    """Optimize arbitrary quantities derived from one cached bottom-up response."""

    initial, bounds, fixed = _workflow_inputs(initial_design, lower, upper, fixed_variables)
    cache = _ResponseCache(mapping.response, initial, fixed)

    def mapped_objective(free_points: FloatArray) -> FloatArray | float:
        response = cache.evaluate(free_points)
        return objective(response.performance, response.physical_feasibility)

    constraints = _mapped_constraints(cache, inequality, equality)
    free_problem = OptimizationProblem(
        objective=mapped_objective,
        initial_design=initial[:, ~fixed],
        bounds=Bounds(bounds.lower[~fixed], bounds.upper[~fixed]),
        constraints=constraints,
    )
    optimization = solve(free_problem, solver, options=options)
    if isinstance(optimization, MultiobjectiveOptimizationResult):
        raise ValueError("mapped scalar optimization cannot use pareto-search.")
    design = cache.expand(optimization.x.reshape(1, -1))[0]
    return MappedOptimizationResult(
        design=design,
        objective=optimization.fun,
        optimization=optimization,
        evaluations=tuple(cache.history),
    )


def optimize_performance_score(
    evaluator: DeficitEvaluator,
    initial_design: object,
    lower: object,
    upper: object,
    *,
    performance_weight: object = 1.0,
    physical_feasibility_weight: object = 1.0,
    fixed_variables: object | None = None,
    solver: str | SolverFunction = "scipy-minimize",
    options: SolverOptions | None = None,
) -> MappedOptimizationResult:
    """Minimize performance-deficit score subject to physical feasibility."""

    class EvaluatorMapping:
        def response(self, samples: FloatArray) -> object:
            return evaluator.evaluate(samples)

    def objective(performance: FloatArray, _physical: FloatArray) -> FloatArray:
        return _deficit_score(performance, performance_weight)

    def inequality(_performance: FloatArray, physical: FloatArray) -> FloatArray:
        weights = _weights(physical_feasibility_weight, physical.shape[1])
        return physical * weights

    return optimize_quantities_of_interest(
        EvaluatorMapping(),
        initial_design,
        lower,
        upper,
        objective,
        inequality=inequality,
        fixed_variables=fixed_variables,
        solver=solver,
        options=options,
    )


class _ResponseCache:
    """Exact-last-call cache shared by mapped objectives and constraints."""

    def __init__(
        self,
        response: Callable[[FloatArray], object],
        initial: FloatArray,
        fixed: np.ndarray,
    ) -> None:
        self.response = response
        self.initial = initial[0].copy()
        self.fixed = fixed
        self.last_free: FloatArray | None = None
        self.last_record: ResponseRecord | None = None
        self.history: list[ResponseRecord] = []

    def expand(self, free_points: object) -> FloatArray:
        free = as_points(free_points, dimension=int(np.count_nonzero(~self.fixed)))
        full = np.repeat(self.initial.reshape(1, -1), free.shape[0], axis=0)
        full[:, ~self.fixed] = free
        return full

    def evaluate(self, free_points: object) -> ResponseRecord:
        free = as_points(free_points, dimension=int(np.count_nonzero(~self.fixed)))
        if self.last_free is not None and np.array_equal(free, self.last_free):
            assert self.last_record is not None
            return self.last_record
        designs = self.expand(free)
        performance, physical, metadata = _response_parts(self.response(designs), designs.shape[0])
        record = ResponseRecord(designs, performance, physical, metadata)
        self.last_free = free.copy()
        self.last_record = record
        self.history.append(record)
        return record


def _response_parts(
    value: object, sample_count: int
) -> tuple[FloatArray, FloatArray, object | None]:
    if isinstance(value, _DeficitResponse):
        performance_raw = value.performance_deficit
        physical_raw = value.physical_feasibility_deficit
        metadata = value.metadata
    elif isinstance(value, _MeasureResponse):
        performance_raw = value.performance_measure
        physical_raw = value.physical_feasibility_measure
        metadata = value.metadata
    elif isinstance(value, tuple) and len(value) in (2, 3):
        performance_raw, physical_raw = value[:2]
        metadata = None if len(value) == 2 else value[2]
    else:
        raise TypeError(
            "mapping response must be a two/three-item tuple or expose "
            "performance and physical fields."
        )
    performance = _response_array(performance_raw, sample_count, "performance")
    physical = _response_array(physical_raw, sample_count, "physical_feasibility")
    return performance, physical, metadata


def _response_array(value: object, sample_count: int, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(sample_count, -1)
    if array.ndim != 2 or array.shape[0] != sample_count:
        raise ValueError(f"{name} must return one row per design sample.")
    if np.any(np.isnan(array)) or np.any(array == np.inf):
        raise ValueError(f"{name} must not contain NaN or positive infinity.")
    return array.copy()


def _mapped_constraints(
    cache: _ResponseCache,
    inequality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
    equality: Callable[[FloatArray, FloatArray], FloatArray | float] | None,
) -> NonlinearConstraints | None:
    if inequality is None and equality is None:
        return None

    def combined(points: FloatArray) -> tuple[FloatArray | float, FloatArray | float]:
        response = cache.evaluate(points)
        inequality_values: FloatArray | float = (
            np.empty((points.shape[0], 0))
            if inequality is None
            else inequality(response.performance, response.physical_feasibility)
        )
        equality_values: FloatArray | float = (
            np.empty((points.shape[0], 0))
            if equality is None
            else equality(response.performance, response.physical_feasibility)
        )
        return inequality_values, equality_values

    return NonlinearConstraints(combined=combined)


def _workflow_inputs(
    initial_design: object,
    lower: object,
    upper: object,
    fixed_variables: object | None,
) -> tuple[FloatArray, Bounds, np.ndarray]:
    initial = as_points(initial_design, name="initial_design")
    if initial.shape[0] != 1:
        raise ValueError("mapped optimization requires exactly one initial design.")
    dimension = initial.shape[1]
    fixed = (
        np.zeros(dimension, dtype=bool)
        if fixed_variables is None
        else np.asarray(fixed_variables)
    )
    if fixed.shape != (dimension,) or fixed.dtype != np.bool_:
        raise TypeError("fixed_variables must be one boolean per design variable.")
    if np.all(fixed):
        raise ValueError("at least one design variable must remain free.")
    lower_values = np.asarray(lower, dtype=np.float64).reshape(-1)
    upper_values = np.asarray(upper, dtype=np.float64).reshape(-1)
    free_count = int(np.count_nonzero(~fixed))
    if lower_values.size == dimension and upper_values.size == dimension:
        bounds = Bounds(lower_values, upper_values)
    elif lower_values.size == free_count and upper_values.size == free_count:
        full_lower = initial[0].copy()
        full_upper = initial[0].copy()
        full_lower[~fixed] = lower_values
        full_upper[~fixed] = upper_values
        bounds = Bounds(full_lower, full_upper)
    else:
        raise ValueError(
            "bounds must contain either every variable or only the non-fixed variables."
        )
    if not bool(bounds.contains(initial)[0]):
        raise ValueError("initial_design must lie inside the supplied bounds.")
    return initial, bounds, fixed


def _deficit_score(deficits: FloatArray, weight: object) -> FloatArray:
    weights = _weights(weight, deficits.shape[1])
    labels = np.max(deficits, axis=1) <= 0.0
    scores = np.empty(deficits.shape[0], dtype=np.float64)
    violated = np.maximum(deficits[~labels], 0.0) * weights
    scores[~labels] = np.sqrt(np.sum(violated**2, axis=1))
    if np.any(labels):
        finite = np.where(np.isneginf(deficits[labels]), np.nan, np.abs(deficits[labels]))
        exponents = weights / np.sum(weights)
        scores[labels] = -np.nanprod(finite**exponents, axis=1)
    if not np.all(np.isfinite(scores)):
        raise ValueError("deficit score calculation produced a non-finite value.")
    return scores


def _weights(value: object, size: int) -> FloatArray:
    weights = np.asarray(value, dtype=np.float64).reshape(-1)
    if weights.size == 1:
        weights = np.full(size, weights[0])
    if weights.size != size or np.any(weights <= 0.0) or not np.all(np.isfinite(weights)):
        raise ValueError("deficit weights must be positive finite scalars or matching vectors.")
    return weights


def _stack_history(values: tuple[FloatArray, ...]) -> FloatArray:
    if not values:
        return np.empty((0, 0), dtype=np.float64)
    normalized = [np.asarray(value, dtype=np.float64) for value in values]
    normalized = [item.reshape(1, -1) if item.ndim < 2 else item for item in normalized]
    return np.vstack(normalized)


def _expect[OptionT](value: SolverOptions | None, expected: type[OptionT]) -> OptionT | None:
    if value is None:
        return None
    if not isinstance(value, expected):
        raise TypeError(f"solver options must be {expected.__name__}.")
    return value


def _mapping_options(value: SolverOptions | None) -> dict[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("SciPy solver options must be a mapping.")
    return dict(value)
