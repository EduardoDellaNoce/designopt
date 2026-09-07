"""Proof-aware results, diagnostics, and caches for family searches.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_vector
from designopt.sso.family.assignment_models import AssignmentScheme

type FamilyCostFunction = Callable[[FloatArray, AssignmentScheme], float]
type VariantConstraint = Callable[..., object]
type PatternKey = tuple[int, ...]


def _configuration_key(value: object) -> object:
    """Snapshot configuration contents without abbreviated array rendering.

    Callback identity is retained by the cache owner; callback-internal state
    requires an explicit cache reset after mutation.
    """
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.tobytes()
    if isinstance(value, Mapping):
        return tuple((key, _configuration_key(item)) for key, item in value.items())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(_configuration_key(item) for item in value)
    return id(value) if callable(value) else value


class SearchOutcome(Enum):
    """Conclusive state, proof-backed failure, or bounded-search miss.

    ``SEARCH_MISS`` deliberately carries no mathematical infeasibility claim.
    Only ``CERTIFIED_INFEASIBLE`` results may participate in monotonic
    failed-subset pruning.
    """

    FEASIBLE = "feasible"
    CERTIFIED_INFEASIBLE = "certified-infeasible"
    SEARCH_MISS = "search-miss"


@dataclass(frozen=True, slots=True)
class CommonDesignResult(ImmutableArrayRecord):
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
    outcome : SearchOutcome | None
        Typed search outcome. ``None`` preserves construction compatibility:
        feasible legacy results become ``FEASIBLE`` and unsuccessful legacy
        results become non-pruning ``SEARCH_MISS`` values.
    reason : str | None
        Optional stable diagnostic reason for the outcome.
    budget : int | None
        Optional configured search-iteration budget.
    certificate : object | None
        Optional proof or diagnostic object for certified infeasibility.
    """

    feasible: bool
    design: FloatArray | None
    score: float
    evaluations: int
    lower_bounds: FloatArray | None = None
    upper_bounds: FloatArray | None = None
    outcome: SearchOutcome | None = None
    reason: str | None = None
    budget: int | None = None
    certificate: object | None = None

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        if self.evaluations < 0:
            raise ValueError("evaluations must be nonnegative")
        if self.budget is not None and (
            isinstance(self.budget, bool) or not isinstance(self.budget, int) or self.budget < 0
        ):
            raise ValueError("budget must be a nonnegative integer or None")
        outcome = self.outcome
        if outcome is None:
            outcome = SearchOutcome.FEASIBLE if self.feasible else SearchOutcome.SEARCH_MISS
        elif not isinstance(outcome, SearchOutcome):
            raise TypeError("outcome must be a SearchOutcome or None")
        feasible = bool(self.feasible)
        if feasible != (outcome is SearchOutcome.FEASIBLE):
            raise ValueError("feasible must agree with the typed search outcome")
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
        object.__setattr__(self, "feasible", feasible)
        object.__setattr__(self, "design", design)
        object.__setattr__(self, "lower_bounds", lower)
        object.__setattr__(self, "upper_bounds", upper)
        object.__setattr__(self, "outcome", outcome)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def certified_infeasible(self) -> bool:
        """Return whether this result carries an infeasibility proof.

        Returns
        -------
        bool
            ``True`` only for a proof-backed infeasibility outcome.
        """

        return self.outcome is SearchOutcome.CERTIFIED_INFEASIBLE

    @property
    def search_miss(self) -> bool:
        """Return whether bounded search ended without a conclusive result.

        Returns
        -------
        bool
            ``True`` when the search budget ended without proof or feasibility.
        """

        return self.outcome is SearchOutcome.SEARCH_MISS


@dataclass(frozen=True, slots=True)
class OptimizationResult(ImmutableArrayRecord):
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
    output: object | None = field(
        default=None,
        metadata={"immutable": "opaque"},
    )

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        design = None if self.design is None else as_vector(self.design, name="design")
        if np.isnan(self.cost):
            raise ValueError("optimization cost must not be NaN")
        object.__setattr__(self, "design", design)
        if design is None:
            object.__setattr__(self, "cost", np.inf)
        ImmutableArrayRecord.__post_init__(self)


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
    Certified-infeasible pattern keys are retained in minimal form, allowing
    any later superset to be rejected without another geometric search.
    Bounded search misses are not reusable proof and are never cached here.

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
    _problem: tuple[object, ...] | None = field(default=None, init=False, repr=False)
    _problem_owners: tuple[object, ...] = field(default=(), init=False, repr=False)

    def bind_problem(self, problem: tuple[object, ...]) -> None:
        """Invalidate retained answers when the solver problem or policy changes.

        Successful answers are final only for the same problem and solver
        budget. Call ``reset`` after changing state captured by a callback.
        Callback objects themselves remain caller-owned.
        """
        if self._problem is not None and self._problem != problem:
            self.reset()
        self._problem = problem

    def reset(self) -> None:
        """Discard cached solutions and proofs while preserving diagnostics."""
        self.common_designs.clear()
        self.subproblem_optimizations.clear()
        self.failed_patterns.clear()
        self.diagnostics.cache_entries = 0
        self._problem = None
        self._problem_owners = ()

    def __post_init__(self) -> None:
        """Validate, normalize, and defensively copy constructor fields."""
        for members, result in self.common_designs.items():
            key = _pattern_key(members)
            if result.certified_infeasible:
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
        if key not in self.common_designs or self.common_designs[key].search_miss:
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

        if result.search_miss:
            return
        key = _pattern_key(members)
        is_new = key not in self.common_designs
        self.common_designs[key] = result
        if is_new:
            self.diagnostics.cache_entries += 1
        if not result.certified_infeasible:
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
        valid = [
            candidate
            for candidate in self.candidates
            if candidate.optimization.design is not None
            and np.isfinite(candidate.optimization.cost)
        ]
        if not valid:
            raise ValueError("exhaustive result has no feasible best candidate")
        return min(valid, key=lambda candidate: candidate.optimization.cost)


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


def _pattern_key(members: tuple[int, ...]) -> PatternKey:
    """Normalize assignment key data."""
    key = tuple(sorted(members))
    if not key or key[0] < 0 or len(set(key)) != len(key):
        raise ValueError("pattern members must be unique nonnegative indices")
    return key
