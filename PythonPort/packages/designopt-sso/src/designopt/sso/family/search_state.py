"""Store product-family results, search diagnostics, and reusable answers.

Every family operation returns one of these records. A common-design result distinguishes three
outcomes: a verified feasible design, a proof of infeasibility, and an unresolved search miss.
The search cache keeps only conclusive answers for one fixed problem. It discards them when the
problem or the search policy changes.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping, Sequence, Set
from dataclasses import FrozenInstanceError, dataclass, field, fields, is_dataclass, replace
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, ImmutableArrayRecord, as_vector
from designopt.sso.family.assignments import AssignmentScheme

type FamilyCostFunction = Callable[[FloatArray, AssignmentScheme], float]
type VariantConstraint = Callable[..., object]
type PatternKey = tuple[int, ...]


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

    A witness is one design verified inside every requested region. The bounds are the
    intersection of the region membership boxes (see
    :class:`~designopt.sso.regions.base.RegionQuery`): an outer envelope that contains every
    shared design, not a proof of membership.

    Attributes
    ----------
    feasible : bool
        ``True`` when ``design`` passed the region membership, score, and constraint checks of
        every requested member.
    design : FloatArray | None
        Witness, or the best evaluated proposal for diagnosis, or ``None``.
    score : float
        Aggregate ranking score at the returned design.
    evaluations : int
        Number of scored design rows evaluated during this search.
    lower_bounds, upper_bounds : FloatArray | None
        Membership-box intersection in design-variable order. ``None`` means unavailable.
    outcome : SearchOutcome | None
        Search outcome. ``None`` infers ``FEASIBLE`` for a feasible result and ``SEARCH_MISS``
        otherwise. An inferred search miss does not prune groups that contain these members.
    reason : str | None
        Optional stable diagnostic reason for the outcome.
    budget : int | None
        Generation limit of the search. :func:`find_common_design` stores the limit of its
        default differential-evolution search: ``score_optimizer_options['maxiter']`` when given,
        else ``maximum_iterations``. It stores ``None`` when a supplied score optimizer owns the
        budget or score optimization is disabled. Score-row limits and cancellation keep this
        value; ``reason`` identifies those stops.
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
        """Check outcome consistency, then store read-only copies of the design and bounds."""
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
        """Return whether this result carries an infeasibility proof."""
        return self.outcome is SearchOutcome.CERTIFIED_INFEASIBLE

    @property
    def search_miss(self) -> bool:
        """Return whether the bounded search ended without a conclusive result."""
        return self.outcome is SearchOutcome.SEARCH_MISS


@dataclass(frozen=True, slots=True, eq=False)
class SubproblemResult(ImmutableArrayRecord):
    """Result of one continuous bounded subproblem of a product-family search.

    A family search solves one such subproblem per assignment, or per common-design refinement:
    a bounded optimizer proposes the shared designs, and the workflow qualifies the proposal.
    An unavailable design carries infinite cost, so it cannot outrank a finite feasible candidate.
    Solver output stays the caller's object and is not inspected. This record differs from the
    point-optimization ``OptimizationResult`` of ``designopt.point``.

    Attributes
    ----------
    design : FloatArray | None
        Candidate or optimized design vector, or ``None`` when unavailable.
    cost : float
        Objective value at ``design``; positive infinity when ``design`` is ``None``.
    output : object | None
        Optional raw output of the underlying optimizer or metaheuristic.

    Raises
    ------
    ValueError
        The design is not a finite vector or cost is NaN.
    """

    design: FloatArray | None
    cost: float
    output: object | None = field(default=None, metadata={"immutable": "opaque"})

    def __post_init__(self) -> None:
        """Store a read-only design copy and set the cost of a missing design to infinity."""
        design = None if self.design is None else as_vector(self.design, name="design")
        if np.isnan(self.cost):
            raise ValueError("optimization cost must not be NaN")
        object.__setattr__(self, "design", design)
        if design is None:
            object.__setattr__(self, "cost", np.inf)
        ImmutableArrayRecord.__post_init__(self)


@dataclass(slots=True)
class SearchDiagnostics:
    """Operation counters accumulated by a product-family search cache.

    The counters of a :class:`SearchCache` change while searches run. A completed result keeps a
    read-only snapshot instead (see :meth:`snapshot`), so later searches, and the caller, cannot
    change the values that the result reports.

    Attributes
    ----------
    assignment_evaluations : int
        Assignment subproblems evaluated, excluding cache hits.
    common_design_evaluations : int
        Common-design searches performed.
    design_point_evaluations : int
        Scored design rows in common-design searches. Random grouping instead counts row-region
        classification cells.
    cache_hits : int
        Conclusive cached answers found.
    failed_superset_prunes : int
        Superset queries rejected by a cached infeasibility proof.
    backtracking_steps : int
        Search steps that returned to an earlier partial group.
    singleton_fallbacks : int
        Clique-selection passes that completed a singleton query while several variants remained.
        Each pass counts once, including cached queries. A lone remaining variant does not count.
    cache_entries : int
        Answers retained in the search cache.
    requested_method, selected_method : str | None
        Search method requested by the caller and selected for this problem size.
    number_product_variants, number_component_variants : int | None
        Variant counts used by the search, or ``None`` before they are known.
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
    _read_only: bool = field(default=False, init=False, repr=False, compare=False)

    def __setattr__(self, name: str, value: object) -> None:
        """Set a field, unless this object is a read-only snapshot.

        Raises
        ------
        dataclasses.FrozenInstanceError
            This object came from :meth:`snapshot`. The error is an ``AttributeError``.
        """
        # During construction the slot is still empty, so getattr returns the default False.
        if getattr(self, "_read_only", False):
            raise FrozenInstanceError(f"cannot assign to field {name!r} of a diagnostics snapshot")
        object.__setattr__(self, name, value)

    def __delattr__(self, name: str) -> None:
        """Delete a field, unless this object is a read-only snapshot.

        The guard also protects the private read-only flag, so deletion cannot reopen a snapshot.

        Raises
        ------
        dataclasses.FrozenInstanceError
            This object came from :meth:`snapshot`. The error is an ``AttributeError``.
        """
        if getattr(self, "_read_only", False):
            raise FrozenInstanceError(f"cannot delete field {name!r} of a diagnostics snapshot")
        object.__delattr__(self, name)

    def snapshot(self) -> SearchDiagnostics:
        """Return an independent, read-only copy of the current counters.

        Returns
        -------
        SearchDiagnostics
            Copy with the same values. Assigning to or deleting one of its fields raises
            ``dataclasses.FrozenInstanceError``.
        """
        copy = replace(self)
        object.__setattr__(copy, "_read_only", True)
        return copy


@dataclass(slots=True)
class SearchCache:
    """Reusable common-design and assignment-subproblem answers for one fixed problem.

    Looking up a completed solve by its canonical input key is memoization. Keys are sorted
    variant-index tuples for common designs and canonical assignment labels for subproblems.
    A certified-infeasible group is also kept in minimal form: adding regions cannot enlarge an
    intersection, so every superset of a failed group is infeasible too. Bounded search misses are
    not proofs and are never stored. When the problem or its search policy changes, the old
    answers no longer apply, so binding a different problem discards them (cache invalidation).

    Attributes
    ----------
    common_designs : MutableMapping[PatternKey, CommonDesignResult]
        Conclusive common-design results keyed by sorted member tuples.
    subproblem_optimizations : MutableMapping[PatternKey, SubproblemResult]
        Continuous assignment results keyed by canonical assignment labels.
    failed_patterns : set[PatternKey]
        Minimal member subsets with certified infeasibility.
    diagnostics : SearchDiagnostics
        Accumulated operation counts.
    """

    common_designs: MutableMapping[PatternKey, CommonDesignResult] = field(default_factory=dict)
    subproblem_optimizations: MutableMapping[PatternKey, SubproblemResult] = field(
        default_factory=dict
    )
    failed_patterns: set[PatternKey] = field(default_factory=set)
    diagnostics: SearchDiagnostics = field(default_factory=SearchDiagnostics)
    _problem: tuple[object, ...] | None = field(default=None, init=False, repr=False)
    _problem_owners: tuple[object, ...] = field(default=(), init=False, repr=False)
    _subproblem_configurations: dict[PatternKey, tuple[object, ...]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        """Record proofs found in supplied common-design results and count supplied entries."""
        for members, result in self.common_designs.items():
            key = _pattern_key(members)
            if result.certified_infeasible:
                self.failed_patterns.add(key)
        self.diagnostics.cache_entries = len(self.common_designs) + len(
            self.subproblem_optimizations
        )

    def bind_problem(self, problem: tuple[object, ...], owners: tuple[object, ...] = ()) -> None:
        """Discard retained answers when the problem or search policy changes.

        Parameters
        ----------
        problem : tuple
            Value snapshot of the geometry and policy. Configured functions enter it by identity.
        owners : tuple
            Objects whose identities the snapshot uses. The cache keeps references to them, so
            their identities cannot be reused by new objects while the snapshot is bound.
            Call :meth:`reset` after changing state inside a configured function.
        """
        if self._problem is not None and self._problem != problem:
            self.reset()
        self._problem = problem
        self._problem_owners = owners

    def reset(self) -> None:
        """Discard cached solutions and proofs while preserving diagnostics."""
        self.common_designs.clear()
        self.subproblem_optimizations.clear()
        self._subproblem_configurations.clear()
        self.failed_patterns.clear()
        self.diagnostics.cache_entries = 0
        self._problem = None
        self._problem_owners = ()

    def get_common_design(self, members: tuple[int, ...]) -> CommonDesignResult | None:
        """Return a conclusive cached common-design result and count the hit.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices of the queried group, in any order.

        Returns
        -------
        CommonDesignResult | None
            Cached result, or ``None`` when no conclusive answer is stored.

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

    def store_common_design(self, members: tuple[int, ...], result: CommonDesignResult) -> None:
        """Store a conclusive common-design result and keep failed patterns minimal.

        Search misses are not stored. A certified-infeasible group is added to the failed patterns
        unless a stored subset already proves it; stored supersets of it are dropped.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices of the queried group.
        result : CommonDesignResult
            Result to cache under the sorted member tuple.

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
        """Return whether ``members`` contains a known infeasible pattern, and count the prune.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices of the queried group.

        Returns
        -------
        bool
            ``True`` when a cached infeasibility proof covers the group.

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
        """Discard one assignment answer when its prepared bounds or start design change.

        Prepared inputs can differ between assignments of one workflow. Other assignment answers
        stay reusable.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical assignment whose prepared inputs are selected.
        configuration : tuple
            Value snapshot of its bounds and starting design.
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

    def get_subproblem(self, assignment: AssignmentScheme) -> SubproblemResult | None:
        """Return a cached assignment optimization and count the hit, or ``None``.

        Canonical labels are the key, so equivalent groupings share one answer.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical scheme identifying the continuous subproblem.

        Returns
        -------
        SubproblemResult | None
            Cached continuous result, or ``None`` when the scheme is absent.
        """
        key = assignment.groups
        if key not in self.subproblem_optimizations:
            return None
        self.diagnostics.cache_hits += 1
        return self.subproblem_optimizations[key]

    def store_subproblem(self, assignment: AssignmentScheme, result: SubproblemResult) -> None:
        """Store one assignment subproblem result under its canonical labels.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical scheme used as the key.
        result : SubproblemResult
            Qualified continuous result to cache.
        """
        is_new = assignment.groups not in self.subproblem_optimizations
        self.subproblem_optimizations[assignment.groups] = result
        if is_new:
            self.diagnostics.cache_entries += 1


@dataclass(frozen=True, slots=True)
class FamilyOptimizationCandidate:
    """An assignment scheme and the continuous optimization of its shared designs.

    Attributes
    ----------
    assignment : AssignmentScheme
        Canonical scheme.
    optimization : SubproblemResult
        Qualified continuous result for this assignment.
    """

    assignment: AssignmentScheme
    optimization: SubproblemResult


@dataclass(frozen=True, slots=True)
class ExhaustiveFamilyResult:
    """Evaluated exhaustive candidates and a diagnostics snapshot.

    A budget or cancellation stop can leave a useful partial candidate set.

    Attributes
    ----------
    candidates : tuple[FamilyOptimizationCandidate, ...]
        Assignment candidates in evaluation order.
    diagnostics : SearchDiagnostics
        Operation counts.
    complete : bool
        Whether every requested assignment was processed. This does not certify a global
        continuous optimum: a bounded common-design search can miss a feasible assignment.
    stop_reason : str | None
        ``"cancelled"`` or ``"budget-exhausted"`` after a stop, ``None`` after complete execution.
    """

    candidates: tuple[FamilyOptimizationCandidate, ...]
    diagnostics: SearchDiagnostics
    complete: bool = True
    stop_reason: str | None = None

    @property
    def best(self) -> FamilyOptimizationCandidate:
        """Return the lowest-cost candidate with a design; enumeration order breaks ties.

        Raises
        ------
        ValueError
            No candidate has both an available design and a finite cost.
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
        One result per requested component, in ``component_indices`` order.
    """

    components: tuple[ExhaustiveFamilyResult, ...]

    @property
    def best_by_component(self) -> tuple[FamilyOptimizationCandidate, ...]:
        """Return the best candidate of each component.

        Raises
        ------
        ValueError
            A component has no candidate with an available design and finite cost.
        """
        return tuple(component.best for component in self.components)


@dataclass(frozen=True, slots=True)
class MetaheuristicFamilyResult:
    """Selected assignment optimization and the outer-solver output.

    Attributes
    ----------
    candidate : FamilyOptimizationCandidate
        Selected assignment and its continuous optimization result.
    metaheuristic_output : object | None
        Raw output of the assignment metaheuristic.
    cache : SearchCache
        Cache holding the common-design and subproblem answers of this run.
    diagnostics : SearchDiagnostics
        Operation counts.
    """

    candidate: FamilyOptimizationCandidate
    metaheuristic_output: object | None
    cache: SearchCache
    diagnostics: SearchDiagnostics


@dataclass(frozen=True, slots=True, eq=False)
class CliqueGroupingResult(ImmutableArrayRecord):
    """Cover of product variants by verified sharing groups, with its search evidence.

    Each design is a verified witness shared by all variants in its group. Bounds describe outer
    envelopes. Partial results map covered entries to original variants and list unresolved
    variants separately.

    Attributes
    ----------
    assignment : AssignmentScheme
        Restricted-growth group label for every covered variant.
    designs : tuple[FloatArray, ...]
        One witness per canonical group: ``designs[g]`` belongs to every variant ``v`` with
        ``assignment.groups[v] == g``.
    bounds : tuple[tuple[FloatArray, FloatArray], ...]
        One outer envelope per canonical group. Envelope membership alone does not certify
        membership in a nonconvex region.
    cache : SearchCache
        Cache used by the search.
    diagnostics : SearchDiagnostics
        Independent counter snapshot.
    variant_indices : tuple[int, ...] or None
        Original variant index of each assignment entry. ``None`` maps all entries in input order.
    unresolved_variants : tuple[int, ...]
        Supplied variants without a verified group witness.
    termination_reason : str
        ``"complete"``, ``"cancelled"``, or the name of the exhausted operation budget.
    pattern_checks, common_design_searches : int
        Subset queries (including cache hits) and actual finder calls of a clique search.

    Raises
    ------
    ValueError
        Variant indices overlap or do not align with assignments, designs, and bounds.
    """

    assignment: AssignmentScheme
    designs: tuple[FloatArray, ...]
    bounds: tuple[tuple[FloatArray, FloatArray], ...]
    cache: SearchCache = field(metadata={"immutable": "opaque"})
    diagnostics: SearchDiagnostics
    variant_indices: tuple[int, ...] | None = None
    unresolved_variants: tuple[int, ...] = ()
    termination_reason: str = "complete"
    pattern_checks: int = 0
    common_design_searches: int = 0

    def __post_init__(self) -> None:
        """Check group evidence and map a partial cover explicitly to its variants."""
        indices = (
            tuple(range(len(self.assignment.groups)))
            if self.variant_indices is None
            else tuple(self.variant_indices)
        )
        if len(indices) != len(self.assignment.groups) or len(set(indices)) != len(indices):
            raise ValueError("variant_indices must map every assigned variant once")
        if set(indices) & set(self.unresolved_variants):
            raise ValueError("assigned and unresolved variants must be disjoint")
        if len(self.designs) != self.assignment.number_of_groups or len(self.bounds) != len(
            self.designs
        ):
            raise ValueError("group witnesses and bounds must align with assignment labels")
        object.__setattr__(self, "variant_indices", indices)
        ImmutableArrayRecord.__post_init__(self)

    @property
    def complete(self) -> bool:
        """Return whether every supplied variant has a verified witness (true for no variants)."""
        return not self.unresolved_variants


@dataclass(frozen=True, slots=True, eq=False)
class CommonalityValidationResult(ImmutableArrayRecord):
    """Feasible and certified-infeasible partial commonality patterns.

    Each feasible pattern row has a witness and outer intersection bounds in the same row.
    Failed rows list only subsets with an infeasibility proof. A search miss appears in neither
    array.

    Attributes
    ----------
    patterns : NDArray[np.bool_]
        Feasible pattern rows with one column per variant.
    designs : FloatArray
        One witness per feasible row, shape ``(n_patterns, n_variables)``.
    lower_bounds, upper_bounds : FloatArray
        Outer intersection bounds of each feasible row.
    failed_patterns : NDArray[np.bool_]
        Certified-infeasible pattern rows. Rows skipped through an earlier subset proof need not
        appear.
    cache : SearchCache
        Cache used by the search.
    """

    patterns: NDArray[np.bool_]
    designs: FloatArray
    lower_bounds: FloatArray
    upper_bounds: FloatArray
    failed_patterns: NDArray[np.bool_]
    cache: SearchCache = field(metadata={"immutable": "opaque"})


def _configuration_key(value: object) -> object:
    """Return a type-preserving value snapshot of a configuration for cache keys.

    Encode complete array contents, data types, and shapes, and keep scalar and container types.
    The snapshot therefore distinguishes ``True`` from ``1`` and a list from a tuple, which a
    policy can treat differently. A configured function enters by identity; the cache owner keeps
    a reference to it. Other objects enter as themselves and use their own equality and hash.
    An object without custom equality, such as a random generator, therefore compares by
    identity.

    Parameters
    ----------
    value : object
        Configuration value: an array, mapping, data class, sequence, set, scalar, function,
        or other object.

    Returns
    -------
    object
        Nested tuple that starts with the value type. Floats enter as their exact hexadecimal
        text, so ``0.0`` and ``-0.0`` differ and equal floats match. The key is hashable only
        when every object that enters as itself is hashable.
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


def _pattern_key(members: tuple[int, ...]) -> PatternKey:
    """Return sorted unique nonnegative member indices; reject empty or duplicated members.

    Parameters
    ----------
    members : tuple[int, ...]
        Zero-based product-variant indices in any order.

    Returns
    -------
    PatternKey
        The indices in increasing order.

    Raises
    ------
    ValueError
        If ``members`` is empty, has a negative index, or repeats an index.
    """
    key = tuple(sorted(members))
    if not key or key[0] < 0 or len(set(key)) != len(key):
        raise ValueError("pattern members must be unique nonnegative indices")
    return key
