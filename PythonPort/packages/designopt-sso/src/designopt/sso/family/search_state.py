"""Store family-search results, diagnostics, and reusable answers.

Results distinguish feasible designs, proven infeasibility, and unresolved search misses.
Caches retain only reusable conclusions for a fixed problem. Problem changes invalidate previous
answers.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence, Set
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_vector
from designopt.sso.family.assignment_models import AssignmentScheme

type FamilyCostFunction = Callable[[FloatArray, AssignmentScheme], float]
type VariantConstraint = Callable[..., object]
type PatternKey = tuple[int, ...]


def _configuration_key(value: object) -> object:
    """Snapshot configuration contents without abbreviated array rendering.

    Encode complete array values, data types, and shapes rather than shortened display text.
    Preserve scalar and container types, including nested mapping keys. A policy can distinguish
    equal numerical values such as True and 1 or different container types. Independent snapshots
    let the cache detect those configuration changes before reusing feasibility evidence.

    Configured function identity is retained by the cache owner; configured function-internal state
    requires an explicit cache reset after changes.

    Parameters
    ----------
    value : object
        Scalar, array, container, dataclass, or configured callable to identify.

    Returns
    -------
    object
        Type-preserving content snapshot for supported data, or the configured callable's identity.
    """
    if isinstance(value, np.ndarray):
        contents = (
            tuple(_configuration_key(item) for item in value.flat)
            if value.dtype.hasobject
            else value.tobytes()
        )
        return type(value), value.dtype.str, value.shape, contents
    if isinstance(value, Mapping):
        return type(value), tuple(
            (_configuration_key(key), _configuration_key(item)) for key, item in value.items()
        )
    if is_dataclass(value) and not isinstance(value, type):
        return type(value), tuple(
            (item.name, _configuration_key(getattr(value, item.name))) for item in fields(value)
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return type(value), tuple(_configuration_key(item) for item in value)
    if isinstance(value, Set):
        return type(value), frozenset(_configuration_key(item) for item in value)
    if isinstance(value, np.generic):
        return type(value), value.dtype.str, value.tobytes()
    if isinstance(value, float):
        return type(value), value.hex()
    return type(value), id(value) if callable(value) else value


class SearchOutcome(Enum):
    """Distinguish verified feasibility, certified infeasibility, and unresolved search.

    FEASIBLE identifies a verified shared design. CERTIFIED_INFEASIBLE supports rejecting groups
    that contain the proven-infeasible subset. SEARCH_MISS gives no mathematical infeasibility
    claim, so it cannot justify that pruning.
    """

    FEASIBLE = "feasible"
    CERTIFIED_INFEASIBLE = "certified-infeasible"
    SEARCH_MISS = "search-miss"


@dataclass(frozen=True, slots=True, eq=False)
class CommonDesignResult(ImmutableArrayRecord):
    """Result of seeking one design shared by a product-variant subset.

    The design, score, bounds, and outcome describe one common-design search. A bounding-box
    intersection supplies outer bounds, while explicit membership and constraints determine witness
    feasibility.

    Attributes
    ----------
    feasible : bool
        ``True`` when ``design`` satisfies the shared-region, score, and
        configured constraint checks for all requested members.
    design : FloatArray | None
        Candidate or optimized design vector.
    score : float
        Aggregate ranking score at the returned design.
    evaluations : int
        Number of scored design rows evaluated during this common-design search.
    lower_bounds : FloatArray | None
        Intersection lower bounds in design-variable order. ``None`` means unavailable.
    upper_bounds : FloatArray | None
        Intersection upper bounds in design-variable order. ``None`` means unavailable.
    outcome : SearchOutcome | None
        Search outcome. If ``None``, infer ``FEASIBLE`` for a feasible result and ``SEARCH_MISS``
        otherwise.
        An inferred search miss does not prune groups that contain these members.
    reason : str | None
        Optional stable diagnostic reason for the outcome.
    budget : int | None
        Optional reported search-iteration setting. ``find_common_design`` stores its
        ``maximum_iterations`` argument, even when ``score_optimizer_options['maxiter']`` overrides
        the default solver's generation limit. It is not necessarily the effective solver cap.
        Score-row limits and cancellation keep this meaning. ``reason`` identifies those stops.
    certificate : object | None
        Optional proof or diagnostic object for certified infeasibility.

    Raises
    ------
    TypeError
        outcome is neither a SearchOutcome nor None.
    ValueError
        The outcome, design, bounds, evaluations, or budget fields are inconsistent.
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
        """Validate outcome consistency and normalize the returned design and bounds.

        Require a design for a feasible outcome and require both bound vectors together. Copy array
        fields through the read-only record base so caller changes cannot change stored evidence.
        """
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
            ``True`` for the unresolved SEARCH_MISS outcome.
        """

        return self.outcome is SearchOutcome.SEARCH_MISS


@dataclass(frozen=True, slots=True, eq=False)
class OptimizationResult(ImmutableArrayRecord):
    """One continuous bounded-optimization result.

    An unavailable design carries infinite cost so it cannot outrank a finite feasible candidate.
    Solver output remains implementation-specific diagnostic data.

    Attributes
    ----------
    design : FloatArray | None
        Candidate or optimized design vector.
    cost : float
        Finite minimized objective value, or an optimizer-specific failure cost.
    output : object | None
        Optional raw output returned by the underlying optimizer or metaheuristic.

    Raises
    ------
    ValueError
        The design is not a finite vector or cost is NaN.
    """

    design: FloatArray | None
    cost: float
    output: object | None = field(
        default=None,
        metadata={"immutable": "opaque"},
    )

    def __post_init__(self) -> None:
        """Normalize the design and reject a cost containing NaN.

        If the design is unavailable, set cost to infinity. Read-only array storage keeps retained
        results independent of caller-owned design arrays.
        """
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

    Keep operation counts separate from retained answers. A diagnostics snapshot copies scalar state
    so later searches do not change a completed result's counters.

    Attributes
    ----------
    assignment_evaluations : int
        Number of assignment subproblems evaluated after excluding cache hits.
    common_design_evaluations : int
        Number of common-design feasibility searches performed.
    design_point_evaluations : int
        Scored design rows in common-design searches.
        Random grouping instead counts row-region classification cells.
    cache_hits : int
        Number of reusable cached answers found during the search.
    failed_superset_prunes : int
        Number of superset queries rejected by a cached infeasible-subset proof.
    backtracking_steps : int
        Number of search steps that returned to an earlier partial group.
    singleton_fallbacks : int
        Number of clique-selection passes that completed a singleton query while multiple variants
        remained. Count each pass once, including cached queries. A lone remaining variant does not
        count as a fallback.
    cache_entries : int
        Number of retained answers in the search cache.
    requested_method : str | None
        Search method requested by the caller.
    selected_method : str | None
        Search method selected for this problem size.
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
            Independent snapshot of the current search counters.
        """

        return replace(self)


@dataclass(slots=True)
class SearchCache:
    """Reusable common-pattern and assignment-subproblem cache.

    A cache belongs to one fixed ordered collection of product variants.
    Certified-infeasible pattern keys are retained in minimal form, allowing
    any later superset to be rejected without another geometric search.
    Bounded search misses are not reusable proof and are never cached here.
    A cache stores verified answers for later reuse. Keys identify variant groups or assignment
    subproblems.
    Changing the problem requires discarding old answers because their feasibility and cost may no
    longer apply.

    Looking up a completed solve by its canonical input key is memoization. Stored subset proofs
    also support pruning supersets. Results remain reusable only while their problem and policy
    remain unchanged.

    Attributes
    ----------
    common_designs : MutableMapping[PatternKey, CommonDesignResult]
        Cached common-design results keyed by their product-variant member tuples.
    subproblem_optimizations : MutableMapping[PatternKey, OptimizationResult]
        Cached continuous optimization results keyed by the assignment or subproblem.
    failed_patterns : set[PatternKey]
        Minimal member-index subsets with certified infeasibility.
    diagnostics : SearchDiagnostics
        Search operation counts and stopping details.
    """

    common_designs: MutableMapping[PatternKey, CommonDesignResult] = field(default_factory=dict)
    subproblem_optimizations: MutableMapping[PatternKey, OptimizationResult] = field(
        default_factory=dict
    )
    failed_patterns: set[PatternKey] = field(default_factory=set)
    diagnostics: SearchDiagnostics = field(default_factory=SearchDiagnostics)
    _problem: tuple[object, ...] | None = field(default=None, init=False, repr=False)
    _problem_owners: tuple[object, ...] = field(default=(), init=False, repr=False)
    _subproblem_configurations: dict[PatternKey, tuple[object, ...]] = field(
        default_factory=dict, init=False, repr=False
    )

    def bind_problem(self, problem: tuple[object, ...]) -> None:
        """Invalidate retained answers when the solver problem or policy changes.

        Successful answers are final only for the same problem and solver
        budget. Call ``reset`` after changing state captured by a configured function.
        Configured function objects themselves remain caller-owned.

        Parameters
        ----------
        problem : tuple
            Owned problem and policy snapshots supplied by the workflow.
            This method stores the key; the workflow creates its independent snapshots.
        """
        if self._problem is not None and self._problem != problem:
            self.reset()
        self._problem = problem

    def reset(self) -> None:
        """Discard cached solutions and proofs while preserving diagnostics."""
        self.common_designs.clear()
        self.subproblem_optimizations.clear()
        self._subproblem_configurations.clear()
        self.failed_patterns.clear()
        self.diagnostics.cache_entries = 0
        self._problem = None
        self._problem_owners = ()

    def __post_init__(self) -> None:
        """Initialize proof keys and the count of retained cache entries.

        Read certified-infeasible outcomes from supplied common-design results. Record their
        normalized member keys so later superset queries can reuse the proofs.
        """
        for members, result in self.common_designs.items():
            key = _pattern_key(members)
            if result.certified_infeasible:
                self.failed_patterns.add(key)
        self.diagnostics.cache_entries = len(self.common_designs) + len(
            self.subproblem_optimizations
        )

    def get_common_design(self, members: tuple[int, ...]) -> CommonDesignResult | None:
        """Return a cached common-design result and record a hit.

        Normalize subset order before lookup. Ignore search misses because they are unresolved
        rather than reusable conclusions. Count a hit only when a conclusive stored result exists.

        Finding a stored answer for this input key is a cache hit. An absent conclusive answer is a
        cache miss.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices identifying the queried common-design group.

        Returns
        -------
        CommonDesignResult | None
            Cached result for the canonical member tuple, or ``None`` on a miss.

        Raises
        ------
        ValueError
            Member indices are empty, negative, or duplicated.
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

        Do not store search misses. For certified infeasibility, keep only minimal failed subsets.
        Any group containing one of those subsets also has an empty intersection.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices identifying the queried common-design group.
        result : CommonDesignResult
            Shared design, feasibility, score, evaluation count, and optional
            intersection bounds to cache under the canonical member tuple.

        Raises
        ------
        ValueError
            A conclusive result uses empty, negative, or duplicated member indices.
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

        Test whether a stored infeasible subset is contained in the requested members. Intersection
        can only shrink when regions are added, so that subset proof applies to the superset.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices identifying the queried common-design group.

        Returns
        -------
        bool
            ``True`` when ``members`` contains a cached infeasible subset.

        Raises
        ------
        ValueError
            Member indices are empty, negative, or duplicated.
        """

        key_set = set(_pattern_key(members))
        pruned = any(set(failed).issubset(key_set) for failed in self.failed_patterns)
        if pruned:
            self.diagnostics.failed_superset_prunes += 1
        return pruned

    def bind_subproblem_configuration(
        self, assignment: AssignmentScheme, configuration: tuple[object, ...]
    ) -> None:
        """Invalidate one assignment answer when its prepared input snapshot changes.

        Bounds and starting designs can differ between assignments in one
        workflow. Keep these snapshots separate from the global geometry and
        solver policy. Other assignment answers remain reusable.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical assignment whose prepared inputs are being selected.
        configuration : tuple
            Owned value snapshot of its bounds and starting design.
        """
        key = assignment.groups
        if (
            key in self._subproblem_configurations
            and self._subproblem_configurations[key] != configuration
            and key in self.subproblem_optimizations
        ):
            del self.subproblem_optimizations[key]
            self.diagnostics.cache_entries -= 1
        self._subproblem_configurations[key] = configuration

    def get_subproblem(self, assignment: AssignmentScheme) -> OptimizationResult | None:
        """Return a cached assignment optimization and record a hit.

        Use canonical assignment labels as the key. Equivalent groupings therefore reuse the same
        continuous optimization answer. The workflow binds prepared inputs
        before this lookup. Direct lookup preserves the retained answer.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical scheme identifying the continuous subproblem.

        Returns
        -------
        OptimizationResult | None
            Cached continuous result, or ``None`` when the scheme is absent.
        """

        key = assignment.groups
        if key not in self.subproblem_optimizations:
            return None
        self.diagnostics.cache_hits += 1
        return self.subproblem_optimizations[key]

    def store_subproblem(
        self,
        assignment: AssignmentScheme,
        result: OptimizationResult,
    ) -> None:
        """Store one assignment subproblem result.

        Store the answer under canonical assignment labels and increment the entry count only for a
        new key. The surrounding workflow validates proposals before reuse.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical scheme used as the cache key.
        result : OptimizationResult
            Optimized continuous design, objective cost, and optional solver
            output to cache for the canonical assignment.
        """

        is_new = assignment.groups not in self.subproblem_optimizations
        self.subproblem_optimizations[assignment.groups] = result
        if is_new:
            self.diagnostics.cache_entries += 1


@dataclass(frozen=True, slots=True)
class FamilyOptimizationCandidate:
    """An assignment scheme and its continuous optimization result.

    Associate a discrete assignment with its continuous shared-component design. Comparing
    optimization.cost ranks the evaluated assignment candidates.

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
    """Evaluated exhaustive candidates and the associated diagnostics snapshot.

    Retain evaluated candidates in processing order and report whether all requested work completed.
    A budget or cancellation stop can leave a useful partial candidate set.

    Attributes
    ----------
    candidates : tuple[FamilyOptimizationCandidate, ...]
        Assignment optimization candidates in evaluation order.
    diagnostics : SearchDiagnostics
        Search operation counts and stopping details.
    complete : bool
        Whether every requested discrete assignment was processed. This does not certify global
        continuous optimality. Bounded common-design searches can still miss feasible assignments.
    stop_reason : str | None
        Stable cancellation/budget reason, or None after complete execution.
    """

    candidates: tuple[FamilyOptimizationCandidate, ...]
    diagnostics: SearchDiagnostics
    complete: bool = True
    stop_reason: str | None = None

    @property
    def best(self) -> FamilyOptimizationCandidate:
        """Lowest-cost candidate, with enumeration order breaking ties.

        Ignore candidates without a design or finite cost. Return the minimum-cost remaining
        candidate, preserving processing order for ties. Raise ValueError if no eligible candidate
        exists.

        Returns
        -------
        FamilyOptimizationCandidate
            Lowest-cost eligible assignment candidate.

        Raises
        ------
        ValueError
            No candidate has both an available design and finite cost.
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

    Keep one exhaustive candidate result per selected component. Independent component order matches
    the caller's coordinate selections.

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

        Read the best candidate from each component result in input order. If a component has no
        eligible candidate, its best-property error is propagated.

        Returns
        -------
        tuple[FamilyOptimizationCandidate, ...]
            Best eligible assignment candidate for each component.

        Raises
        ------
        ValueError
            A component has no candidate with an available design and finite cost.
        """

        return tuple(component.best for component in self.components)


@dataclass(frozen=True, slots=True)
class MetaheuristicFamilyResult:
    """Selected nested assignment optimization and outer-solver metadata.

    Store the selected assignment optimization with the outer solver output and shared cache. The
    two result layers distinguish discrete assignment search from continuous design optimization.

    Attributes
    ----------
    candidate : FamilyOptimizationCandidate
        Selected assignment and its continuous optimization result.
    metaheuristic_output : object | None
        Optional raw output returned by the assignment metaheuristic.
    cache : SearchCache
        Search cache shared across compatible subproblems.
    diagnostics : SearchDiagnostics
        Search operation counts and stopping details.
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
            Changeable continuous-result cache keyed by canonical assignment labels.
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
            Changeable common-design cache keyed by sorted region-index tuples.
        """

        return self.cache.common_designs


def _pattern_key(members: tuple[int, ...]) -> PatternKey:
    """Return a sorted tuple of unique nonnegative variant indices.

    Reject empty, duplicate, or negative member collections. Sorting gives the same subset one cache
    key regardless of query order.
    """
    key = tuple(sorted(members))
    if not key or key[0] < 0 or len(set(key)) != len(key):
        raise ValueError("pattern members must be unique nonnegative indices")
    return key
