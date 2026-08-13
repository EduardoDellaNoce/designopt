"""Typed optimization and cache contracts for product-family searches.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from scipy.optimize import minimize

from designopt.core._arrays import FloatArray, IntArray, as_vector
from designopt.product_family.common import AssignmentScheme

type ScalarObjective = Callable[[FloatArray], float]
type InequalityConstraint = Callable[[FloatArray], FloatArray]
type FamilyCostFunction = Callable[[FloatArray, AssignmentScheme], float]
type VariantConstraint = Callable[[FloatArray], object]
type PatternKey = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CommonDesignResult:
    """Result of seeking one design shared by a product-variant subset."""

    feasible: bool
    design: FloatArray | None
    score: float
    evaluations: int
    lower_bounds: FloatArray | None = None
    upper_bounds: FloatArray | None = None

    def __post_init__(self) -> None:
        if self.evaluations < 0:
            raise ValueError("evaluations must be nonnegative")
        design = None if self.design is None else as_vector(self.design, name="design")
        lower = (
            None
            if self.lower_bounds is None
            else as_vector(self.lower_bounds, name="lower_bounds")
        )
        upper = (
            None
            if self.upper_bounds is None
            else as_vector(self.upper_bounds, name="upper_bounds")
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
    """One continuous bounded-optimization result."""

    design: FloatArray | None
    cost: float
    output: object | None = None

    def __post_init__(self) -> None:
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
    """Integer assignment variables selected by an injected outer solver."""

    assignment_values: IntArray
    output: object | None = None

    def __post_init__(self) -> None:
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


@dataclass(slots=True)
class SearchDiagnostics:
    """Auditable counters accumulated by a product-family search cache."""

    assignment_evaluations: int = 0
    common_design_evaluations: int = 0
    design_point_evaluations: int = 0
    cache_hits: int = 0
    failed_superset_prunes: int = 0
    backtracking_steps: int = 0
    singleton_fallbacks: int = 0
    cache_entries: int = 0

    def snapshot(self) -> SearchDiagnostics:
        """Return an independent diagnostics value for a completed result."""

        return SearchDiagnostics(
            assignment_evaluations=self.assignment_evaluations,
            common_design_evaluations=self.common_design_evaluations,
            design_point_evaluations=self.design_point_evaluations,
            cache_hits=self.cache_hits,
            failed_superset_prunes=self.failed_superset_prunes,
            backtracking_steps=self.backtracking_steps,
            singleton_fallbacks=self.singleton_fallbacks,
            cache_entries=self.cache_entries,
        )


@dataclass(slots=True)
class SearchCache:
    """Reusable common-pattern and assignment-subproblem cache.

    A cache belongs to one fixed ordered collection of product variants.
    Infeasible pattern keys are retained in minimal form, allowing any later
    superset to be rejected without another geometric search.
    """

    common_designs: dict[PatternKey, CommonDesignResult] = field(default_factory=dict)
    subproblem_optimizations: dict[PatternKey, OptimizationResult] = field(
        default_factory=dict
    )
    failed_patterns: set[PatternKey] = field(default_factory=set)
    diagnostics: SearchDiagnostics = field(default_factory=SearchDiagnostics)

    def get_common_design(self, members: tuple[int, ...]) -> CommonDesignResult | None:
        """Return a cached common-design result and record a hit."""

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
        """Store a common-design result and maintain minimal failed patterns."""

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
        """Return whether *members* contains a known infeasible pattern."""

        key_set = set(_pattern_key(members))
        pruned = any(set(failed).issubset(key_set) for failed in self.failed_patterns)
        if pruned:
            self.diagnostics.failed_superset_prunes += 1
        return pruned

    def get_subproblem(self, assignment: AssignmentScheme) -> OptimizationResult | None:
        """Return a cached assignment optimization and record a hit."""

        if assignment.groups not in self.subproblem_optimizations:
            return None
        self.diagnostics.cache_hits += 1
        return self.subproblem_optimizations[assignment.groups]

    def store_subproblem(
        self,
        assignment: AssignmentScheme,
        result: OptimizationResult,
    ) -> None:
        """Store one assignment subproblem result."""

        is_new = assignment.groups not in self.subproblem_optimizations
        self.subproblem_optimizations[assignment.groups] = result
        if is_new:
            self.diagnostics.cache_entries += 1


@dataclass(frozen=True, slots=True)
class FamilyOptimizationCandidate:
    """An assignment scheme and its continuous optimization result."""

    assignment: AssignmentScheme
    optimization: OptimizationResult


@dataclass(frozen=True, slots=True)
class ExhaustiveFamilyResult:
    """All exhaustive candidates plus the associated diagnostics snapshot."""

    candidates: tuple[FamilyOptimizationCandidate, ...]
    diagnostics: SearchDiagnostics

    @property
    def best(self) -> FamilyOptimizationCandidate:
        """Lowest-cost candidate, with enumeration order breaking ties."""

        if not self.candidates:
            raise ValueError("an empty exhaustive result has no best candidate")
        return min(self.candidates, key=lambda candidate: candidate.optimization.cost)


@dataclass(frozen=True, slots=True)
class BoxExhaustiveResult:
    """Independent exhaustive assignment results for every box component."""

    components: tuple[ExhaustiveFamilyResult, ...]

    @property
    def best_by_component(self) -> tuple[FamilyOptimizationCandidate, ...]:
        """Return the best assignment for each component."""

        return tuple(component.best for component in self.components)


@dataclass(frozen=True, slots=True)
class MetaheuristicFamilyResult:
    """Selected nested assignment optimization and outer-solver metadata."""

    candidate: FamilyOptimizationCandidate
    metaheuristic_output: object | None
    cache: SearchCache
    diagnostics: SearchDiagnostics


def scipy_bounded_optimizer(
    objective: ScalarObjective,
    initial_design: FloatArray,
    lower_bounds: FloatArray,
    upper_bounds: FloatArray,
    constraint: InequalityConstraint | None,
) -> OptimizationResult:
    """Use SciPy SLSQP as the default bounded continuous optimizer."""

    lower = as_vector(lower_bounds, name="lower_bounds")
    upper = as_vector(upper_bounds, name="upper_bounds", size=lower.size)
    initial = as_vector(initial_design, name="initial_design", size=lower.size)
    if np.any(lower > upper):
        raise ValueError("lower bounds must not exceed upper bounds")
    scipy_constraints: tuple[dict[str, object], ...] = ()
    if constraint is not None:

        def scipy_constraint(design: FloatArray) -> FloatArray:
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
    key = tuple(sorted(members))
    if not key or key[0] < 0 or len(set(key)) != len(key):
        raise ValueError("pattern members must be unique nonnegative indices")
    return key
