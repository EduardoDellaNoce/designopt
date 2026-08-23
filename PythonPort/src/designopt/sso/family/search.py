"""Typed optimization, diagnostics, and cache contracts for family searches.

This module isolates backend-neutral bounded optimization and discrete
assignment metaheuristic contracts from component/box family algorithms.  A
constraint value at or below zero is feasible in DesignOpt; the SciPy adapter
negates it for SciPy's nonnegative inequality convention.  Cached common-
design patterns use canonical sorted zero-based variant tuples, and retained
diagnostics distinguish cache hits, failed-superset pruning, continuous
evaluations, and complete family candidates.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.optimize import minimize

from designopt.core.arrays import FloatArray, IntArray, as_vector
from designopt.sso.family.common import AssignmentScheme

type ScalarObjective = Callable[[FloatArray], float]
type InequalityConstraint = Callable[[FloatArray], FloatArray]
type FamilyCostFunction = Callable[[FloatArray, AssignmentScheme], float]
type VariantConstraint = Callable[..., object]
type PatternKey = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CommonDesignResult:
    """Result of seeking one design shared by a product-variant subset.

    Attributes
    ----------
    feasible : bool
        ``True`` when ``design`` satisfies the shared-region, score, and
        configured constraint checks for all requested members.
    design : FloatArray | None
        Candidate or optimized design vector.
    score : float
        Scalar or row-aligned ranking score.
    evaluations : int
        Ordered evaluations retained for downstream processing.
    lower_bounds : FloatArray | None
        Lower limit, scalar or aligned by variable/requirement.
    upper_bounds : FloatArray | None
        Upper limit, scalar or aligned by variable/requirement.
    """

    feasible: bool
    design: FloatArray | None
    score: float
    evaluations: int
    lower_bounds: FloatArray | None = None
    upper_bounds: FloatArray | None = None

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        if self.evaluations < 0:
            raise ValueError("evaluations must be nonnegative")
        design = None if self.design is None else as_vector(self.design, name="design")
        lower = (
            None if self.lower_bounds is None else as_vector(self.lower_bounds, name="lower_bounds")
        )
        upper = (
            None if self.upper_bounds is None else as_vector(self.upper_bounds, name="upper_bounds")
        )
        if self.feasible and design is None:
            raise ValueError("a feasible common-design result must contain a design")
        if (lower is None) != (upper is None):
            raise ValueError("common-design bounds must both be present or both be absent")
        if lower is not None and upper is not None:
            if lower.size != upper.size or np.any(lower > upper):
                raise ValueError("common-design bounds must be ordered and equally sized")
            if design is not None and design.size != lower.size:
                raise ValueError("common design and bounds must have equal dimensions")
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "lower_bounds", lower)
        object.__setattr__(self, "upper_bounds", upper)


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """One continuous bounded-optimization result.

    Attributes
    ----------
    design : FloatArray | None
        Candidate or optimized design vector.
    cost : float
        Finite minimized objective value, or an optimizer-specific failure cost.
    output : object | None
        Optional raw output returned by the underlying optimizer or metaheuristic.
    """

    design: FloatArray | None
    cost: float
    output: object | None = None

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        design = None if self.design is None else as_vector(self.design, name="design")
        if np.isnan(self.cost):
            raise ValueError("optimization cost must not be NaN")
        object.__setattr__(self, "design", design)


class BoundedOptimizer(Protocol):
    """Injected continuous optimizer used by exhaustive and nested searches."""

    def __call__(
        self,
        objective: ScalarObjective,
        initial_design: FloatArray,
        lower_bounds: FloatArray,
        upper_bounds: FloatArray,
        constraint: InequalityConstraint | None,
    ) -> OptimizationResult:
        """Minimize an objective subject to bounds and ``constraint(x) <= 0``."""


@dataclass(frozen=True, slots=True)
class AssignmentMetaheuristicResult:
    """Integer assignment variables selected by an injected outer solver.

    Attributes
    ----------
    assignment_values : IntArray
        Best restricted-growth chromosome in product-variant order.
    output : object | None
        Optional raw output returned by the underlying optimizer or metaheuristic.
    """

    assignment_values: IntArray
    output: object | None = None

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        values = np.asarray(self.assignment_values, dtype=np.int64)
        if values.ndim != 1:
            raise ValueError("assignment_values must be one-dimensional")
        object.__setattr__(self, "assignment_values", values)


class AssignmentMetaheuristic(Protocol):
    """Dependency-free facade for a genetic algorithm or other integer search."""

    def __call__(
        self,
        objective: Callable[[IntArray], float],
        lower_bounds: IntArray,
        upper_bounds: IntArray,
    ) -> AssignmentMetaheuristicResult:
        """Search the bounded integer assignment representation."""


@dataclass(frozen=True, slots=True)
class AssignmentGeneticOptions:
    """Controls for the native integer assignment genetic search.

    The defaults use a population of 10 candidates and 100 generations.  The
    remaining controls expose the selection, crossover, mutation, elitism,
    and early-stopping choices needed by a production outer search.

    Attributes
    ----------
    population_size : int
        Nonnegative count controlling population size.
    generations : int
        Maximum number of genetic-search generations.
    crossover_fraction : float
        Fraction of nonelite offspring generated by crossover.
    mutation_probability : float | None
        Per-gene mutation probability; ``None`` uses the reciprocal chromosome length.
    elite_count : int
        Nonnegative count controlling elite count.
    tournament_size : int
        Stable programmatic or human-readable name.
    stall_generations : int | None
        Nonnegative count controlling stall generations.
    function_tolerance : float
        Callable used by ``AssignmentGeneticOptions`` for function tolerance operations.
    """

    population_size: int = 10
    generations: int = 100
    crossover_fraction: float = 0.8
    mutation_probability: float | None = None
    elite_count: int = 1
    tournament_size: int = 2
    stall_generations: int | None = None
    function_tolerance: float = 0.0

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        for name, value, minimum in (
            ("population_size", self.population_size, 2),
            ("generations", self.generations, 1),
            ("tournament_size", self.tournament_size, 2),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer greater than or equal to {minimum}")
        if not 0.0 <= self.crossover_fraction <= 1.0:
            raise ValueError("crossover_fraction must lie in [0, 1]")
        if self.mutation_probability is not None and not (0.0 <= self.mutation_probability <= 1.0):
            raise ValueError("mutation_probability must lie in [0, 1] or be None")
        if (
            isinstance(self.elite_count, bool)
            or not isinstance(self.elite_count, int)
            or self.elite_count < 0
            or self.elite_count >= self.population_size
        ):
            raise ValueError("elite_count must be a nonnegative integer below population_size")
        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size must not exceed population_size")
        if self.stall_generations is not None and (
            isinstance(self.stall_generations, bool)
            or not isinstance(self.stall_generations, int)
            or self.stall_generations <= 0
        ):
            raise ValueError("stall_generations must be a positive integer or None")
        if not np.isfinite(self.function_tolerance) or self.function_tolerance < 0.0:
            raise ValueError("function_tolerance must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class AssignmentGeneticOutput:
    """Trace and termination metadata from the native assignment GA.

    Attributes
    ----------
    generations : int
        Number of generations completed before termination.
    evaluations : int
        Ordered evaluations retained for downstream processing.
    best_cost : float
        Lowest objective cost found across all evaluated chromosomes.
    best_cost_history : FloatArray
        Best population cost recorded after each generation.
    final_population : IntArray
        Row-aligned collection of final population.
    final_costs : FloatArray
        Cost of every chromosome in ``final_population``.
    termination_reason : str
        Strategy identifier selecting the termination reason behavior.
    """

    generations: int
    evaluations: int
    best_cost: float
    best_cost_history: FloatArray
    final_population: IntArray
    final_costs: FloatArray
    termination_reason: str


def genetic_assignment_metaheuristic(
    objective: Callable[[IntArray], float],
    lower_bounds: IntArray,
    upper_bounds: IntArray,
    *,
    options: AssignmentGeneticOptions | None = None,
    rng: np.random.Generator | None = None,
) -> AssignmentMetaheuristicResult:
    """Minimize a bounded integer assignment objective with an elitist GA.

    This solver operates on the reduced assignment representation used by
    :func:`optimize_component_product_family_metaheuristic`: the first
    product variant is fixed, and every remaining integer has its own
    restricted-growth upper bound.  Canonicalization and subproblem caching
    remain the responsibility of the nested objective.

    Parameters
    ----------
    objective : Callable[[IntArray], float]
        Callable evaluating the scalar objective or its row-aligned values.
    lower_bounds : IntArray
        Lower limit, scalar or broadcast-compatible array.
    upper_bounds : IntArray
        Upper limit, scalar or broadcast-compatible array.
    options : AssignmentGeneticOptions | None
        Population, generation, variation, elitism, and stall controls for the
        native integer genetic search; ``None`` uses their defaults.
    rng : np.random.Generator | None
        Random generator whose state is advanced by stochastic operations. A
        fresh unseeded generator is created when omitted.

    Returns
    -------
    AssignmentMetaheuristicResult
        Best restricted-growth chromosome and complete genetic-search output.
    """

    settings = options or AssignmentGeneticOptions()
    lower = np.asarray(lower_bounds, dtype=np.int64)
    upper = np.asarray(upper_bounds, dtype=np.int64)
    if lower.ndim != 1 or upper.shape != lower.shape or np.any(lower > upper):
        raise ValueError("assignment bounds must be equally sized ordered vectors")
    generator = np.random.default_rng() if rng is None else rng
    evaluations = 0

    def evaluate(population: IntArray) -> FloatArray:
        """Evaluate candidate data using the enclosing workflow contract.

        Parameters
        ----------
        population : IntArray
            Row-aligned collection of population.

        Returns
        -------
        FloatArray
            One validated objective cost per population row.
        """
        nonlocal evaluations
        costs = np.empty(population.shape[0], dtype=np.float64)
        for row, candidate in enumerate(population):
            value = float(objective(candidate.copy()))
            if np.isnan(value):
                raise ValueError("assignment objective must not return NaN")
            costs[row] = value
        evaluations += population.shape[0]
        return costs

    if lower.size == 0:
        population = np.empty((1, 0), dtype=np.int64)
        costs = evaluate(population)
        output = AssignmentGeneticOutput(
            generations=0,
            evaluations=evaluations,
            best_cost=float(costs[0]),
            best_cost_history=costs.copy(),
            final_population=population.copy(),
            final_costs=costs.copy(),
            termination_reason="fixed-assignment",
        )
        return AssignmentMetaheuristicResult(population[0], output)

    population = generator.integers(
        lower,
        upper + 1,
        size=(settings.population_size, lower.size),
        dtype=np.int64,
    )
    population[0] = lower
    if settings.population_size > 1:
        population[1] = upper
    costs = evaluate(population)
    best_index = int(np.argmin(costs))
    best_values = population[best_index].copy()
    best_cost = float(costs[best_index])
    history = [best_cost]
    stall_count = 0
    completed_generations = 0
    termination_reason = "maximum-generations"
    mutation_probability = (
        1.0 / lower.size if settings.mutation_probability is None else settings.mutation_probability
    )

    def tournament() -> IntArray:
        """Select parent indices by tournament from the current population.

        Returns
        -------
        IntArray
            Chromosome selected from the tournament contestants.
        """
        competitors = generator.integers(
            0,
            settings.population_size,
            size=settings.tournament_size,
        )
        winner = int(competitors[int(np.argmin(costs[competitors]))])
        return np.asarray(population[winner], dtype=np.int64)

    for generation in range(1, settings.generations + 1):
        order = np.argsort(costs, kind="stable")
        next_population = np.empty_like(population)
        if settings.elite_count:
            next_population[: settings.elite_count] = population[order[: settings.elite_count]]
        row = settings.elite_count
        while row < settings.population_size:
            first = tournament()
            second = tournament()
            if generator.random() < settings.crossover_fraction:
                mask = generator.random(lower.size) < 0.5
                children = (np.where(mask, first, second), np.where(mask, second, first))
            else:
                children = (first.copy(), second.copy())
            for child in children:
                if row >= settings.population_size:
                    break
                candidate = np.asarray(child, dtype=np.int64).copy()
                mutation_mask = generator.random(lower.size) < mutation_probability
                if np.any(mutation_mask):
                    candidate[mutation_mask] = generator.integers(
                        lower[mutation_mask],
                        upper[mutation_mask] + 1,
                        dtype=np.int64,
                    )
                next_population[row] = candidate
                row += 1
        population = next_population
        costs = evaluate(population)
        generation_best_index = int(np.argmin(costs))
        generation_best_cost = float(costs[generation_best_index])
        improvement = best_cost - generation_best_cost
        if generation_best_cost < best_cost:
            best_cost = generation_best_cost
            best_values = population[generation_best_index].copy()
        if improvement > settings.function_tolerance:
            stall_count = 0
        else:
            stall_count += 1
        history.append(best_cost)
        completed_generations = generation
        if settings.stall_generations is not None and stall_count >= settings.stall_generations:
            termination_reason = "stall-generations"
            break

    output = AssignmentGeneticOutput(
        generations=completed_generations,
        evaluations=evaluations,
        best_cost=best_cost,
        best_cost_history=np.asarray(history, dtype=np.float64),
        final_population=population.copy(),
        final_costs=costs.copy(),
        termination_reason=termination_reason,
    )
    return AssignmentMetaheuristicResult(best_values, output)


@dataclass(slots=True)
class SearchDiagnostics:
    """Auditable counters accumulated by a product-family search cache.

    Attributes
    ----------
    assignment_evaluations : int
        Number of discrete assignment chromosomes evaluated.
    common_design_evaluations : int
        Number of common-design feasibility searches performed.
    design_point_evaluations : int
        Number of candidate design points evaluated by subproblem searches.
    cache_hits : int
        Mutable cache of cache hits reused across subproblems.
    failed_superset_prunes : int
        Number of branches pruned after an infeasible superset check.
    backtracking_steps : int
        Nonnegative count controlling backtracking steps.
    singleton_fallbacks : int
        Number of searches that fell back to singleton-region checks.
    cache_entries : int
        Mutable cache of cache entries reused across subproblems.
    requested_method : str | None
        Strategy identifier selecting the requested method behavior.
    selected_method : str | None
        Strategy identifier selecting the selected method behavior.
    number_product_variants : int | None
        Product-variant count used by the search, or ``None`` before it is known.
    number_component_variants : int | None
        Component-variant count used by the search, or ``None`` before it is known.
    elapsed_seconds : float | None
        Wall-clock elapsed time in seconds, or ``None`` before completion.
    """

    assignment_evaluations: int = 0
    common_design_evaluations: int = 0
    design_point_evaluations: int = 0
    cache_hits: int = 0
    failed_superset_prunes: int = 0
    backtracking_steps: int = 0
    singleton_fallbacks: int = 0
    cache_entries: int = 0
    requested_method: str | None = None
    selected_method: str | None = None
    number_product_variants: int | None = None
    number_component_variants: int | None = None
    elapsed_seconds: float | None = None

    def snapshot(self) -> SearchDiagnostics:
        """Return an independent diagnostics value for a completed result.

        Returns
        -------
        SearchDiagnostics
            Immutable snapshot of the current genetic-search state.
        """

        return SearchDiagnostics(
            assignment_evaluations=self.assignment_evaluations,
            common_design_evaluations=self.common_design_evaluations,
            design_point_evaluations=self.design_point_evaluations,
            cache_hits=self.cache_hits,
            failed_superset_prunes=self.failed_superset_prunes,
            backtracking_steps=self.backtracking_steps,
            singleton_fallbacks=self.singleton_fallbacks,
            cache_entries=self.cache_entries,
            requested_method=self.requested_method,
            selected_method=self.selected_method,
            number_product_variants=self.number_product_variants,
            number_component_variants=self.number_component_variants,
            elapsed_seconds=self.elapsed_seconds,
        )


@dataclass(slots=True)
class SearchCache:
    """Reusable common-pattern and assignment-subproblem cache.

    A cache belongs to one fixed ordered collection of product variants.
    Infeasible pattern keys are retained in minimal form, allowing any later
    superset to be rejected without another geometric search.

    Attributes
    ----------
    common_designs : MutableMapping[PatternKey, CommonDesignResult]
        Design-variable values in the package's sample-major convention for common designs.
    subproblem_optimizations : MutableMapping[PatternKey, OptimizationResult]
        Ordered subproblem optimizations retained for downstream processing.
    failed_patterns : set[PatternKey]
        Canonical commonality/group-membership data.
    diagnostics : SearchDiagnostics
        Per-cut or per-search diagnostics retained in execution order.
    """

    common_designs: MutableMapping[PatternKey, CommonDesignResult] = field(default_factory=dict)
    subproblem_optimizations: MutableMapping[PatternKey, OptimizationResult] = field(
        default_factory=dict
    )
    failed_patterns: set[PatternKey] = field(default_factory=set)
    diagnostics: SearchDiagnostics = field(default_factory=SearchDiagnostics)

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        for members, result in self.common_designs.items():
            key = _pattern_key(members)
            if not result.feasible:
                self.failed_patterns.add(key)
        self.diagnostics.cache_entries = len(self.common_designs) + len(
            self.subproblem_optimizations
        )

    def get_common_design(self, members: tuple[int, ...]) -> CommonDesignResult | None:
        """Return a cached common-design result and record a hit.

        Parameters
        ----------
        members : tuple[int, ...]
            Ordered members retained for downstream processing.

        Returns
        -------
        CommonDesignResult | None
            Cached result for the canonical member tuple, or ``None`` on a miss.
        """

        key = _pattern_key(members)
        if key not in self.common_designs:
            return None
        self.diagnostics.cache_hits += 1
        return self.common_designs[key]

    def store_common_design(
        self,
        members: tuple[int, ...],
        result: CommonDesignResult,
    ) -> None:
        """Store a common-design result and maintain minimal failed patterns.

        Parameters
        ----------
        members : tuple[int, ...]
            Ordered members retained for downstream processing.
        result : CommonDesignResult
            Shared design, feasibility, score, evaluation count, and optional
            intersection bounds to cache under the canonical member tuple.
        """

        key = _pattern_key(members)
        is_new = key not in self.common_designs
        self.common_designs[key] = result
        if is_new:
            self.diagnostics.cache_entries += 1
        if result.feasible:
            return
        key_set = set(key)
        if any(set(failed).issubset(key_set) for failed in self.failed_patterns):
            return
        self.failed_patterns = {
            failed for failed in self.failed_patterns if not key_set.issubset(set(failed))
        }
        self.failed_patterns.add(key)

    def is_failed_superset(self, members: tuple[int, ...]) -> bool:
        """Return whether *members* contains a known infeasible pattern.

        Parameters
        ----------
        members : tuple[int, ...]
            Ordered members retained for downstream processing.

        Returns
        -------
        bool
            ``True`` when ``members`` contains a cached infeasible subset.
        """

        key_set = set(_pattern_key(members))
        pruned = any(set(failed).issubset(key_set) for failed in self.failed_patterns)
        if pruned:
            self.diagnostics.failed_superset_prunes += 1
        return pruned

    def get_subproblem(self, assignment: AssignmentScheme) -> OptimizationResult | None:
        """Return a cached assignment optimization and record a hit.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical scheme identifying the continuous subproblem.

        Returns
        -------
        OptimizationResult | None
            Cached continuous result, or ``None`` when the scheme is absent.
        """

        if assignment.groups not in self.subproblem_optimizations:
            return None
        self.diagnostics.cache_hits += 1
        return self.subproblem_optimizations[assignment.groups]

    def store_subproblem(
        self,
        assignment: AssignmentScheme,
        result: OptimizationResult,
    ) -> None:
        """Store one assignment subproblem result.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical scheme used as the cache key.
        result : OptimizationResult
            Optimized continuous design, objective cost, and optional backend
            output to cache for the canonical assignment.
        """

        is_new = assignment.groups not in self.subproblem_optimizations
        self.subproblem_optimizations[assignment.groups] = result
        if is_new:
            self.diagnostics.cache_entries += 1


@dataclass(frozen=True, slots=True)
class FamilyOptimizationCandidate:
    """An assignment scheme and its continuous optimization result.

    Attributes
    ----------
    assignment : AssignmentScheme
        Canonical scheme associated with ``optimization``.
    optimization : OptimizationResult
        Continuous-design optimization result for this assignment candidate.
    """

    assignment: AssignmentScheme
    optimization: OptimizationResult


@dataclass(frozen=True, slots=True)
class ExhaustiveFamilyResult:
    """All exhaustive candidates plus the associated diagnostics snapshot.

    Attributes
    ----------
    candidates : tuple[FamilyOptimizationCandidate, ...]
        Row-aligned collection of candidates.
    diagnostics : SearchDiagnostics
        Per-cut or per-search diagnostics retained in execution order.
    """

    candidates: tuple[FamilyOptimizationCandidate, ...]
    diagnostics: SearchDiagnostics

    @property
    def best(self) -> FamilyOptimizationCandidate:
        """Lowest-cost candidate, with enumeration order breaking ties.

        Returns
        -------
        FamilyOptimizationCandidate
            Lowest-cost chromosome in the current population.
        """

        if not self.candidates:
            raise ValueError("an empty exhaustive result has no best candidate")
        return min(self.candidates, key=lambda candidate: candidate.optimization.cost)


@dataclass(frozen=True, slots=True)
class BoxExhaustiveResult:
    """Independent exhaustive assignment results for every box component.

    Attributes
    ----------
    components : tuple[ExhaustiveFamilyResult, ...]
        Exhaustive assignment candidates and diagnostics for each requested
        box component, in ``component_indices`` order.
    """

    components: tuple[ExhaustiveFamilyResult, ...]

    @property
    def best_by_component(self) -> tuple[FamilyOptimizationCandidate, ...]:
        """Return the best assignment for each component.

        Returns
        -------
        tuple[FamilyOptimizationCandidate, ...]
            Best chromosome associated with each component index.
        """

        return tuple(component.best for component in self.components)


@dataclass(frozen=True, slots=True)
class MetaheuristicFamilyResult:
    """Selected nested assignment optimization and outer-solver metadata.

    Attributes
    ----------
    candidate : FamilyOptimizationCandidate
        Candidate result being compared with the incumbent.
    metaheuristic_output : object | None
        Optional raw output returned by the assignment metaheuristic.
    cache : SearchCache
        Search cache shared across compatible subproblems.
    diagnostics : SearchDiagnostics
        Per-cut or per-search diagnostics retained in execution order.
    """

    candidate: FamilyOptimizationCandidate
    metaheuristic_output: object | None
    cache: SearchCache
    diagnostics: SearchDiagnostics

    @property
    def subproblem_optimization_cache(
        self,
    ) -> MutableMapping[PatternKey, OptimizationResult]:
        """Return the independently reusable continuous-subproblem cache.

        Returns
        -------
        MutableMapping[PatternKey, OptimizationResult]
            Mutable cache keyed by canonical region-index tuples.
        """

        return self.cache.subproblem_optimizations

    @property
    def partial_commonality_pattern_cache(
        self,
    ) -> MutableMapping[PatternKey, CommonDesignResult]:
        """Return the independently reusable common-design feasibility cache.

        Returns
        -------
        MutableMapping[PatternKey, CommonDesignResult]
            Mutable common-design cache keyed by sorted region-index tuples.
        """

        return self.cache.common_designs


def scipy_bounded_optimizer(
    objective: ScalarObjective,
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: InequalityConstraint | None,
) -> OptimizationResult:
    """Use SciPy SLSQP as the default bounded continuous optimizer.

    Parameters
    ----------
    objective : ScalarObjective
        Callable evaluating the scalar objective or its row-aligned values.
    initial_design : FloatArray
        Design-variable values in the package's sample-major convention for initial design.
    lower_bounds : FloatArray
        Lower limit, scalar or broadcast-compatible array.
    upper_bounds : FloatArray
        Upper limit, scalar or broadcast-compatible array.
    constraint : InequalityConstraint | None
        Callable evaluating the scalar constraint or its row-aligned values.

    Returns
    -------
    OptimizationResult
        Optimization result including the best design and retained diagnostics.
    """

    lower = as_vector(lower_bounds, name="lower_bounds")
    upper = as_vector(upper_bounds, name="upper_bounds", size=lower.size)
    initial = as_vector(initial_design, name="initial_design", size=lower.size)
    if np.any(lower > upper):
        raise ValueError("lower bounds must not exceed upper bounds")
    scipy_constraints: tuple[dict[str, object], ...] = ()
    if constraint is not None:

        def scipy_constraint(design: FloatArray) -> FloatArray:
            """Convert nonpositive toolbox constraints to SciPy's convention.

            Parameters
            ----------
            design : FloatArray
                One candidate design vector.

            Returns
            -------
            FloatArray
                Negated constraint vector for SciPy's nonnegative-feasibility convention.
            """
            return np.asarray(-constraint(design), dtype=np.float64)

        scipy_constraints = ({"type": "ineq", "fun": scipy_constraint},)
    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=list(zip(lower, upper, strict=True)),
        constraints=scipy_constraints,
    )
    design = np.asarray(result.x, dtype=np.float64)
    cost = float(objective(design))
    return OptimizationResult(design, cost, result)


def _pattern_key(members: tuple[int, ...]) -> PatternKey:
    """Normalize assignment key data."""
    key = tuple(sorted(members))
    if not key or key[0] < 0 or len(set(key)) != len(key):
        raise ValueError("pattern members must be unique nonnegative indices")
    return key
