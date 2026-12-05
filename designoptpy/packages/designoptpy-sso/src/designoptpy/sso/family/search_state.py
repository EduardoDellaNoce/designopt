# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Result records, verification evidence, and the per-call search memo of product-family searches.

Every family operation returns one of these records. A common-design search has four outcomes
(:class:`SearchOutcome`): a verified shared design (a witness), a proof of infeasibility, an
unchecked infeasibility claim of a caller-supplied finder, or a search miss. A witness and a
proof are conclusive answers. A search miss is not: a bounded search can fail to find a design
that exists.

A bounded subproblem result carries its verification evidence (:class:`SubproblemEvidence`): the
point that the workflow returned, and the reason why it rejected each other point.
:mod:`.search_adapters` describes the verification.

Within one call, a search memo stores the conclusive answers under canonical keys, so a repeated
query does not repeat its numerical work. A finder claim is stored as the answer of its exact
subset, so the finder is not called again for that subset. Reuse of a completed solve by its input
key is memoization. Nothing is reused across calls, so a changed problem never meets an obsolete
answer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass, field, replace
from enum import Enum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array, as_vector
from designoptpy.core.choices import parse_choice
from designoptpy.sso.family.assignments import AssignmentScheme
from designoptpy.sso.family.polyhedral import PolyhedralIntersection

type FamilyCostFunction = Callable[[FloatArray, AssignmentScheme], float]
type VariantConstraint = Callable[..., object]
type FamilyConstraint = Callable[..., object]
type PatternKey = tuple[int, ...]
# One completion vocabulary for the family searches: the run finished, the evaluation budget
# stopped it, the caller's cancellation predicate stopped it, or random grouping found no
# accepted sample in a remaining region.
type FamilyStopReason = Literal["completed", "evaluation-budget", "cancelled", "sampling-exhausted"]
# Outcome of the assignment that a metaheuristic family search selected: the vocabulary of
# SearchOutcome, plus the family without product variants.
type FamilyFinalStatus = Literal[
    "feasible", "certified-infeasible", "finder-infeasible", "search-miss", "empty-family"
]
type CheckSource = Literal["candidate", "incumbent", "none"]
type RejectionReason = Literal[
    "invalid-design",
    "bounds",
    "nonfinite-linear-residual",
    "linear-inequality",
    "linear-equality",
    "membership",
    "invalid-nonlinear-residual",
    "nonlinear-inequality",
    "nonlinear-equality",
    "invalid-cost",
]

_REJECTION_REASONS = frozenset(
    {
        "invalid-design",
        "bounds",
        "nonfinite-linear-residual",
        "linear-inequality",
        "linear-equality",
        "membership",
        "invalid-nonlinear-residual",
        "nonlinear-inequality",
        "nonlinear-equality",
        "invalid-cost",
    }
)


class SearchOutcome(Enum):
    """Outcome of a common-design search.

    - FEASIBLE: a verified shared design exists.
    - CERTIFIED_INFEASIBLE: a proof of the library shows that no shared design exists: an empty
      bound intersection or a checked linear-program certificate. Every group that contains this
      subset is infeasible too, so the family workflows prune it.
    - FINDER_INFEASIBLE: a caller-supplied :class:`~designoptpy.sso.family.CommonDesignFinder`
      claimed infeasibility (a finder ``CERTIFIED_INFEASIBLE`` result is relabeled to this
      outcome), or a trusted claim pruned the group. The workflow does not check the claim. It
      is the conclusive answer of the exact subset, so an assignment with that group gets no
      cost. Other subsets use it only with ``trust_finder_infeasibility``; without it, the
      workflow treats the claim as a search miss for them.
    - SEARCH_MISS: the search found neither; this proves nothing, so it never prunes a group.

    The built-in search never returns FINDER_INFEASIBLE.
    """

    FEASIBLE = "feasible"
    CERTIFIED_INFEASIBLE = "certified-infeasible"
    FINDER_INFEASIBLE = "finder-infeasible"
    SEARCH_MISS = "search-miss"


@dataclass(frozen=True, slots=True, eq=False)
class SubproblemCheck(ImmutableArrayRecord):
    """Verification record of one point of a bounded subproblem: the start or the proposal.

    The checks run in a fixed order and stop at the first failure. The order is:

    1. A finite design.
    2. The exact bounds.
    3. The linear rows ``A @ x <= b`` and ``E @ x = e``, when the subproblem has them: every
       residual finite, and each inequality and absolute equality residual at most the
       feasibility tolerance.
    4. Region membership, when the subproblem has a membership check.
    5. The nonlinear residuals: every equality residual finite, then each inequality and
       absolute equality residual at most the feasibility tolerance.
    6. A finite recomputed cost.

    Attributes
    ----------
    design : FloatArray | None
        Checked design, or ``None`` when the point had no finite design.
    accepted : bool
        Whether the point passed every check and has a finite recomputed cost. An accepted
        proposal that does not lower the cost stays accepted, while the start is returned.
    rejection_reason : RejectionReason | None
        ``None`` for an accepted point. Otherwise the first failed check:
        ``"invalid-design"``, ``"bounds"``, ``"nonfinite-linear-residual"`` (a linear residual
        that is NaN or infinite, for example after an overflowing product),
        ``"linear-inequality"`` (a linear inequality residual above the tolerance),
        ``"linear-equality"`` (an absolute linear equality residual above the tolerance),
        ``"membership"``, ``"invalid-nonlinear-residual"`` (an infinite equality residual),
        ``"nonlinear-inequality"``, ``"nonlinear-equality"``, or ``"invalid-cost"``.
    cost : float | None
        Recomputed finite cost of an accepted point; ``None`` otherwise.
    inequality, equality : FloatArray | None
        Raw residuals that the checks computed, or ``None`` when the checks stopped before them.
    linear_inequality, linear_equality : FloatArray | None
        Linear residuals ``A @ x - b`` and ``E @ x - e`` that the checks computed, or ``None``
        when the subproblem has no such rows or the checks stopped before them.

    Raises
    ------
    ValueError
        The acceptance flag, rejection reason, and cost disagree.
    """

    design: FloatArray | None
    accepted: bool
    rejection_reason: RejectionReason | None = None
    cost: float | None = None
    inequality: FloatArray | None = None
    equality: FloatArray | None = None
    linear_inequality: FloatArray | None = None
    linear_equality: FloatArray | None = None

    def __post_init__(self) -> None:
        """Check that acceptance, reason, and cost agree; store flat read-only array copies.

        The check is about consistency only; it does not evaluate the constraints again.
        """
        accepted = bool(self.accepted)
        if accepted and (
            self.rejection_reason is not None or self.cost is None or not np.isfinite(self.cost)
        ):
            raise ValueError("an accepted check needs a finite cost and no rejection reason")
        if not accepted and self.rejection_reason not in _REJECTION_REASONS:
            raise ValueError("a rejected check needs a documented rejection reason")
        object.__setattr__(self, "accepted", accepted)
        for name in ("design", "inequality", "equality", "linear_inequality", "linear_equality"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self, name, as_float_array(value, name=name).reshape(-1).astype(np.float64)
                )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True)
class SubproblemEvidence:
    """Verification evidence of one bounded subproblem: which point was returned and why.

    The workflow checks the start (the incumbent) first and the solver proposal (the
    candidate) second. The proposal replaces the start only when it is accepted and its
    recomputed cost is strictly lower.

    Attributes
    ----------
    source : {"candidate", "incumbent", "none"}
        Returned point: the solver proposal, the start design, or neither.
    candidate, incumbent : SubproblemCheck | None
        Check records of the proposal and the start; ``None`` when no solve ran.
    reason : str | None
        Why no solve ran, for example ``"certified-infeasible-group"`` or
        ``"search-miss-group"``; ``None`` after a solve.

    Raises
    ------
    ValueError
        The source is unknown or names a point that was not accepted.
    """

    source: CheckSource
    candidate: SubproblemCheck | None = None
    incumbent: SubproblemCheck | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        """Require a known source that names an accepted check; the checks do not run again."""
        object.__setattr__(
            self,
            "source",
            parse_choice(self.source, ("candidate", "incumbent", "none"), name="source"),
        )
        if self.source == "candidate" and (self.candidate is None or not self.candidate.accepted):
            raise ValueError("source 'candidate' requires an accepted candidate check")
        if self.source == "incumbent" and (self.incumbent is None or not self.incumbent.accepted):
            raise ValueError("source 'incumbent' requires an accepted incumbent check")


@dataclass(frozen=True, slots=True, eq=False)
class CommonDesignResult(ImmutableArrayRecord):
    """Result of seeking one design shared by a product-variant subset.

    A witness is one design verified inside every requested region. The bounds are the
    intersection of the declared design bounds and the membership boxes of the regions (see
    :func:`~designoptpy.sso.family.common_design.common_bounds`). They form an outer envelope
    that contains every admissible shared design. They are not a proof of membership.

    Attributes
    ----------
    feasible : bool
        ``True`` when ``design`` passed the bound, region-membership, and constraint checks of
        every requested member.
    design : FloatArray | None
        Witness, or an unverified proposal for diagnosis, or ``None``.
    score : float
        Membership-signed optimization score at the returned design: at most zero for a
        verified witness. Positive infinity marks an explicitly rejected design.
    evaluations : int
        Number of scored design rows evaluated during this search, a diagnostic count.
    lower_bounds, upper_bounds : FloatArray | None
        Bound intersection in design-variable order. ``None`` means unavailable.
    outcome : SearchOutcome | None
        Search outcome. ``None`` infers ``FEASIBLE`` for a feasible result and ``SEARCH_MISS``
        otherwise. An inferred search miss does not prune groups that contain these members.
    reason : str | None
        Stable diagnostic name of the step that decided the outcome, or ``None``. The steps are
        those of the :mod:`~designoptpy.sso.family.common_design` module docstring. The built-in
        searches use these names:

        - ``"no-regions"``: no region was supplied.
        - ``"disjoint-bounds"``: the common bounds are empty (step 1).
        - ``"existing-design"``: a verified known design or retained sample (steps 2 and 4).
        - ``"score-search-proposal"``, ``"score-search-start"``: the verified solver proposal or
          start (step 3).
        - ``"score-search-disabled"``, ``"score-search-miss"``: a search miss without or after
          the score search.
        - ``"linear-program"``: the verified point of the linear-program test (step 5).
          ``linear_program.decision`` tells which point it is.
        - ``"linear-program-certificate"``: a checked Farkas certificate of emptiness.
        - ``"cancelled"``: ``CommonDesignOptions.cancellation`` stopped the search. The result
          keeps a verified retained witness, if one exists.
        - ``"certified-infeasible-subset"``: a family workflow ran no search, because the
          members contain a certified-infeasible subset.
        - ``"finder-infeasible-subset"``: a family workflow with ``trust_finder_infeasibility``
          ran no search, because the members contain a finder-infeasible subset and no
          certified-infeasible subset.

        A caller-supplied :class:`~designoptpy.sso.family.CommonDesignFinder` can use other
        names.
    certificate : object | None
        Optional proof or diagnostic object for certified infeasibility.
    evidence : SubproblemEvidence | None
        Verification evidence of the score search (its start and its solver proposal), or
        ``None`` when the score search did not run.
    linear_program : PolyhedralIntersection | None
        Evidence of the linear-program intersection test of
        :func:`~designoptpy.sso.family.find_common_design` (step 5), or ``None`` when it did not
        run.
    pooled_rows : int, default=0, keyword-only
        Rows that step 2 of :func:`~designoptpy.sso.family.find_common_design` scored: the
        known designs plus the retained inside samples. Zero when step 2 scored nothing (no
        regions, disjoint bounds, an empty pool, or cancellation before the scoring). A
        caller-supplied finder reports its own count.
    pooled_member_rows : int, default=0, keyword-only
        Pooled rows inside the exact common bounds whose signed score is at most zero and whose
        linear rows pass, when the options hold ``linear_inequalities`` or
        ``linear_equalities``, counted before the physical check. Without linear rows the count
        is unchanged. With the default score, every region accepts such a row; a custom
        ``score_function`` must also be at most zero. They are the candidates of the physical
        check, so without a physical constraint each of them is a verified witness. At most
        ``pooled_rows``.

    Raises
    ------
    TypeError
        outcome is neither a SearchOutcome nor None.
    ValueError
        ``evaluations`` is negative, ``pooled_member_rows`` lies outside ``[0, pooled_rows]``,
        ``feasible`` disagrees with ``outcome``, a feasible result has no design, or the bounds
        are not a pair of ordered finite vectors of the design width.
    """

    feasible: bool
    design: FloatArray | None
    score: float
    evaluations: int
    lower_bounds: FloatArray | None = None
    upper_bounds: FloatArray | None = None
    outcome: SearchOutcome | None = None
    reason: str | None = None
    certificate: object | None = None
    evidence: SubproblemEvidence | None = None
    linear_program: PolyhedralIntersection | None = None
    pooled_rows: int = field(default=0, kw_only=True)
    pooled_member_rows: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        """Infer or check the outcome, then store read-only copies of the design and bounds.

        The check covers representation only. It does not verify a caller-supplied
        infeasibility certificate.
        """
        if self.evaluations < 0:
            raise ValueError("evaluations must be nonnegative")
        if not 0 <= self.pooled_member_rows <= self.pooled_rows:
            raise ValueError("pooled_member_rows must lie in [0, pooled_rows]")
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
        """Whether ``outcome`` is ``CERTIFIED_INFEASIBLE``: the result carries a proof."""
        return self.outcome is SearchOutcome.CERTIFIED_INFEASIBLE

    @property
    def finder_infeasible(self) -> bool:
        """Whether ``outcome`` is ``FINDER_INFEASIBLE``: an unchecked claim of a finder."""
        return self.outcome is SearchOutcome.FINDER_INFEASIBLE

    @property
    def search_miss(self) -> bool:
        """Whether ``outcome`` is ``SEARCH_MISS``: the search was not conclusive."""
        return self.outcome is SearchOutcome.SEARCH_MISS


@dataclass(frozen=True, slots=True, eq=False)
class SubproblemResult(ImmutableArrayRecord):
    """Result of one continuous bounded subproblem of a product-family search.

    A solver returns this record as a proposal; its reported cost is not evidence. The workflow
    returns this record with the verified design, its recomputed cost, and the evidence (see
    :mod:`.search_adapters`). An unavailable design carries infinite cost, so it cannot outrank a
    finite feasible candidate. This record differs from the point-optimization
    ``OptimizationResult`` of ``designoptpy.point``.

    Attributes
    ----------
    design : FloatArray | None
        Proposed or verified design vector, or ``None`` when unavailable.
    cost : float
        Reported cost of a proposal, or recomputed cost of a verified design; positive infinity
        when ``design`` is ``None``.
    output : object | None
        Optional raw output of the underlying optimizer or metaheuristic, stored as given and
        not inspected. It describes the solver run, not necessarily the returned design.
    evidence : SubproblemEvidence | None
        Verification evidence set by the family workflow; ``None`` in a solver proposal.

    Raises
    ------
    ValueError
        The design is not a vector, or the cost of a retained design is NaN.

    Notes
    -----
    A non-finite design vector becomes ``None`` with infinite cost. A solver can fail with NaN
    coordinates. That failure stays the rejection reason ``"invalid-design"``, so the verified
    start survives.
    """

    design: FloatArray | None
    cost: float
    output: object | None = field(default=None, metadata={"immutable": "opaque"})
    evidence: SubproblemEvidence | None = None

    def __post_init__(self) -> None:
        """Store a read-only design copy and set the cost of a missing design to infinity.

        A retained design can keep an infinite cost; storage does not verify feasibility.
        """
        design = (
            None if self.design is None else as_vector(self.design, name="design", finite=False)
        )
        if design is not None and not np.all(np.isfinite(design)):
            design = None
        if design is not None and np.isnan(self.cost):
            raise ValueError("optimization cost must not be NaN")
        object.__setattr__(self, "design", design)
        if design is None:
            object.__setattr__(self, "cost", np.inf)
        ImmutableArrayRecord.__post_init__(self)


def _retained(
    result: SubproblemResult, *, keep_solver_output: bool, keep_evidence: bool
) -> SubproblemResult:
    """Return ``result``, or a copy with ``output`` or ``evidence`` set to ``None`` when dropped."""
    if keep_solver_output and keep_evidence:
        return result
    return SubproblemResult(
        result.design,
        result.cost,
        result.output if keep_solver_output else None,
        result.evidence if keep_evidence else None,
    )


CERTIFIED_INFEASIBLE_GROUP_RESULT = SubproblemResult(
    None, np.inf, evidence=SubproblemEvidence("none", reason="certified-infeasible-group")
)
"""Shared read-only result of an assignment with a certified-infeasible group."""

FINDER_INFEASIBLE_GROUP_RESULT = SubproblemResult(
    None, np.inf, evidence=SubproblemEvidence("none", reason="finder-infeasible-group")
)
"""Shared read-only result of an assignment with a finder-infeasible group."""


@dataclass(slots=True)
class SearchDiagnostics:
    """Operation counters accumulated during one product-family call.

    The counters change while the searches of one call run. A completed result keeps a read-only
    :meth:`snapshot`, so the caller cannot change the values that the result reports.

    Attributes
    ----------
    assignment_evaluations : int
        Assignment subproblems evaluated, excluding answers reused within the call and, in
        runs that share solved assignments
        (:func:`~designoptpy.sso.family.optimize_component_product_family_metaheuristic_runs`),
        answers of earlier runs.
    common_design_evaluations : int
        Common-design searches performed.
    search_misses : int
        Common-design searches of this call that ended as a search miss, also when a
        cancellation stopped them without a witness. They are part of
        ``common_design_evaluations``, so the difference is the number of conclusive searches.
        A reused miss (``reuse_search_misses``) counts as a cache hit instead.
    design_point_evaluations : int
        Scored design rows in common-design searches. Random grouping instead counts row-region
        classification cells.
    pooled_rows, pooled_member_rows : int
        Sums of ``CommonDesignResult.pooled_rows`` and ``CommonDesignResult.pooled_member_rows``
        over the common-design searches performed. A member row also passes the linear rows
        of the options, when they hold any. Reused stored answers add nothing.
    cache_hits : int
        Conclusive answers reused from the per-call memo, or from the solved assignments of
        earlier runs when runs share them.
    failed_superset_prunes : int
        Superset queries rejected by a stored infeasible subset of the call: a certified one,
        or, with ``trust_finder_infeasibility``, a finder-infeasible one.
    backtracking_steps : int
        Search steps that returned to an earlier partial group.
    singleton_fallbacks : int
        Clique-selection passes that completed a singleton query while several variants remained.
        Each pass counts once, including reused queries. A lone remaining variant does not count.
    cache_entries : int
        Answers retained in the per-call memo.
    requested_method, selected_method : str | None
        Search method requested by the caller and selected for this problem size.
    number_product_variants, number_component_variants : int | None
        Variant counts used by the search, or ``None`` before they are known.
    elapsed_seconds : float | None
        Wall-clock elapsed time in seconds, or ``None`` before completion.
    """

    assignment_evaluations: int = 0
    common_design_evaluations: int = 0
    search_misses: int = 0
    design_point_evaluations: int = 0
    pooled_rows: int = 0
    pooled_member_rows: int = 0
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


@dataclass(frozen=True, slots=True)
class SubsetResult:
    """Conclusive common-design answer for one variant subset of a family call.

    Attributes
    ----------
    members : tuple[int, ...]
        Sorted zero-based product-variant indices of the subset.
    result : CommonDesignResult
        Verified witness, certified infeasibility, or finder infeasibility of the subset.
    """

    members: tuple[int, ...]
    result: CommonDesignResult


@dataclass(frozen=True, slots=True)
class AssignmentResult:
    """Conclusive subproblem answer for one canonical assignment of a family call.

    Attributes
    ----------
    assignment : AssignmentScheme
        Canonical assignment.
    cost : float
        Recomputed verified cost, or positive infinity for an infeasible assignment.
    status : SearchOutcome
        ``FEASIBLE`` when a verified design exists; ``CERTIFIED_INFEASIBLE`` or
        ``FINDER_INFEASIBLE`` when that outcome of a group stopped the assignment.
    """

    assignment: AssignmentScheme
    cost: float
    status: SearchOutcome


@dataclass(slots=True)
class _SearchMemo:
    """Conclusive common-design and subproblem answers of one family call (the search memo).

    Keys are sorted variant-index tuples for common designs and canonical assignment labels for
    subproblems. A certified-infeasible group is also kept in minimal form: adding regions cannot
    enlarge an intersection, so every superset of a failed group is infeasible too. A
    finder-infeasible group is kept in a separate minimal set only with
    ``trust_finder_infeasibility``. Search misses are never stored here, so a later query
    searches again; the opt-in miss reuse of the subset search keeps them in a separate record.

    Attributes
    ----------
    common_designs : dict[PatternKey, CommonDesignResult]
        Conclusive common-design results keyed by sorted member tuples, in insertion order.
    subproblems : dict[PatternKey, SubproblemResult]
        Verified or infeasible assignment results keyed by canonical labels.
    subproblem_outcomes : dict[PatternKey, SearchOutcome]
        Outcome of each stored assignment result, under the same keys.
    failed_patterns : set[PatternKey]
        Minimal member subsets with certified infeasibility.
    finder_failed_patterns : set[PatternKey]
        Minimal finder-infeasible member subsets; filled only with
        ``trust_finder_infeasibility``.
    trust_finder_infeasibility : bool
        Whether a finder-infeasible subset prunes its supersets.
    diagnostics : SearchDiagnostics
        Accumulated operation counts of the call.
    """

    common_designs: dict[PatternKey, CommonDesignResult] = field(default_factory=dict)
    subproblems: dict[PatternKey, SubproblemResult] = field(default_factory=dict)
    subproblem_outcomes: dict[PatternKey, SearchOutcome] = field(default_factory=dict)
    failed_patterns: set[PatternKey] = field(default_factory=set)
    finder_failed_patterns: set[PatternKey] = field(default_factory=set)
    trust_finder_infeasibility: bool = False
    diagnostics: SearchDiagnostics = field(default_factory=SearchDiagnostics)

    def get_common_design(self, members: tuple[int, ...]) -> CommonDesignResult | None:
        """Return a stored conclusive common-design result and count the reuse.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices of the queried group, in any order.

        Returns
        -------
        CommonDesignResult | None
            Stored result, or ``None`` when no conclusive answer is stored.

        Raises
        ------
        ValueError
            Member indices are empty, negative, or duplicated.
        """
        key = _pattern_key(members)
        if key not in self.common_designs:
            return None
        self.diagnostics.cache_hits += 1
        return self.common_designs[key]

    def store_common_design(self, members: tuple[int, ...], result: CommonDesignResult) -> None:
        """Store a conclusive common-design result and keep failed patterns minimal.

        A search miss is ignored. A certified-infeasible group joins the failed patterns unless
        a stored subset already proves it; stored supersets of it are dropped. A
        finder-infeasible group joins the finder failed patterns by the same rule, only with
        ``trust_finder_infeasibility``.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices of the queried group, in any order.
        result : CommonDesignResult
            Result to store under the sorted member tuple.

        Raises
        ------
        ValueError
            A conclusive result uses empty, negative, or duplicated member indices.
        """
        if result.search_miss:
            return
        key = _pattern_key(members)
        if key not in self.common_designs:
            self.diagnostics.cache_entries += 1
        self.common_designs[key] = result
        if result.certified_infeasible:
            self.failed_patterns = _with_minimal_pattern(self.failed_patterns, key)
        elif result.finder_infeasible and self.trust_finder_infeasibility:
            self.finder_failed_patterns = _with_minimal_pattern(self.finder_failed_patterns, key)

    def failed_superset_outcome(self, members: tuple[int, ...]) -> SearchOutcome | None:
        """Return the outcome of a stored infeasible subset of ``members``, and count the prune.

        A certified-infeasible subset wins over a finder-infeasible one, so a library proof is
        never reported as an unchecked claim.

        Parameters
        ----------
        members : tuple[int, ...]
            Product-variant indices of the queried group.

        Returns
        -------
        SearchOutcome | None
            ``CERTIFIED_INFEASIBLE`` when a certified subset of this call covers the group,
            else ``FINDER_INFEASIBLE`` when a trusted finder-infeasible subset covers it, else
            ``None``.

        Raises
        ------
        ValueError
            Member indices are empty, negative, or duplicated.
        """
        key_set = set(_pattern_key(members))
        outcome = None
        if any(set(failed).issubset(key_set) for failed in self.failed_patterns):
            outcome = SearchOutcome.CERTIFIED_INFEASIBLE
        elif any(set(failed).issubset(key_set) for failed in self.finder_failed_patterns):
            outcome = SearchOutcome.FINDER_INFEASIBLE
        if outcome is not None:
            self.diagnostics.failed_superset_prunes += 1
        return outcome

    def get_subproblem(self, assignment: AssignmentScheme) -> SubproblemResult | None:
        """Return a stored assignment result and count the reuse, or ``None``.

        Canonical labels are the key, so equivalent groupings share one answer.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical scheme identifying the continuous subproblem.

        Returns
        -------
        SubproblemResult | None
            Stored continuous result, or ``None`` when the scheme is absent.
        """
        if assignment.groups not in self.subproblems:
            return None
        self.diagnostics.cache_hits += 1
        return self.subproblems[assignment.groups]

    def store_subproblem(
        self, assignment: AssignmentScheme, result: SubproblemResult, outcome: SearchOutcome
    ) -> None:
        """Store a verified or infeasible assignment result under its canonical labels.

        Parameters
        ----------
        assignment : AssignmentScheme
            Canonical scheme used as the key.
        result : SubproblemResult
            Verified result, or the unavailable result of an infeasible assignment.
        outcome : SearchOutcome
            ``FEASIBLE``, ``CERTIFIED_INFEASIBLE``, or ``FINDER_INFEASIBLE``.
        """
        if assignment.groups not in self.subproblems:
            self.diagnostics.cache_entries += 1
        self.subproblems[assignment.groups] = result
        self.subproblem_outcomes[assignment.groups] = outcome

    def subset_results(self) -> tuple[SubsetResult, ...]:
        """Return one :class:`SubsetResult` per stored subset, in insertion order."""
        return tuple(SubsetResult(key, result) for key, result in self.common_designs.items())

    def assignment_results(self) -> tuple[AssignmentResult, ...]:
        """Return one :class:`AssignmentResult` per stored assignment, in insertion order."""
        return tuple(
            AssignmentResult(AssignmentScheme(key), result.cost, self.subproblem_outcomes[key])
            for key, result in self.subproblems.items()
        )


@dataclass(frozen=True, slots=True)
class FamilyOptimizationCandidate:
    """An assignment scheme and the continuous optimization of its shared designs.

    Attributes
    ----------
    assignment : AssignmentScheme
        Canonical scheme.
    optimization : SubproblemResult
        Verified continuous result for this assignment, with its verification evidence.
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
        continuous optimum: the default local solver can miss a better design.
    stop_reason : {"completed", "evaluation-budget", "cancelled"}
        ``"completed"`` after complete execution, ``"evaluation-budget"`` or ``"cancelled"``
        after a stop. ``complete`` is true exactly for ``"completed"``.
    subset_results : tuple[SubsetResult, ...]
        Conclusive common-design answers that prepared the assignments of this call; empty for
        box families and for supplied bounds.
    """

    candidates: tuple[FamilyOptimizationCandidate, ...]
    diagnostics: SearchDiagnostics
    complete: bool = True
    stop_reason: FamilyStopReason = "completed"
    subset_results: tuple[SubsetResult, ...] = ()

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
        One result per requested component, in ``component_indices`` order. A budget or
        cancellation stop ends the traversal of every later component too: those results hold
        no candidates and the same ``stop_reason``.
    """

    components: tuple[ExhaustiveFamilyResult, ...]

    @property
    def best_by_component(self) -> tuple[FamilyOptimizationCandidate, ...]:
        """Return :attr:`ExhaustiveFamilyResult.best` of each component, in component order.

        Raises
        ------
        ValueError
            A component has no candidate with an available design and finite cost.
        """
        return tuple(component.best for component in self.components)


@dataclass(frozen=True, slots=True)
class MetaheuristicFamilyResult:
    """Selected assignment optimization, the outer-solver output, and the run evidence.

    Attributes
    ----------
    candidate : FamilyOptimizationCandidate
        Selected assignment and its continuous optimization result.
    metaheuristic_output : object | None
        Raw output of the assignment metaheuristic.
    diagnostics : SearchDiagnostics
        Operation counts.
    assignment_results : tuple[AssignmentResult, ...]
        Conclusive assignment answers of this run: verified costs and certified-infeasible or
        finder-infeasible assignments. Assignments whose group search missed are not listed.
    subset_results : tuple[SubsetResult, ...]
        Conclusive common-design answers of this run.
    final_status : FamilyFinalStatus
        Outcome of the selected assignment, keyword-only. ``"feasible"``: the selected
        candidate has a verified design. ``"certified-infeasible"`` or ``"finder-infeasible"``:
        the memo of the run stores the selected assignment without a design, because that
        outcome of one of its groups stopped it (its ``assignment_results`` entry).
        ``"search-miss"``: neither, for example a group whose witness search missed, or a cost
        solve whose points all failed verification; this proves nothing about the assignment.
        ``"empty-family"``: the family has no product variant, so the search ran no model
        callback. The status describes the selected assignment only, not the best assignment
        that the search evaluated.
    """

    candidate: FamilyOptimizationCandidate
    metaheuristic_output: object | None
    diagnostics: SearchDiagnostics
    assignment_results: tuple[AssignmentResult, ...] = ()
    subset_results: tuple[SubsetResult, ...] = ()
    final_status: FamilyFinalStatus = field(kw_only=True)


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
        One outer envelope per canonical group. The envelope is a box, so it can contain points
        outside a member region, also a convex one. Envelope membership alone does not certify
        membership in a region.
    diagnostics : SearchDiagnostics
        Independent counter snapshot.
    variant_indices : tuple[int, ...] or None
        Original variant index of each assignment entry. ``None`` maps all entries in input order.
    unresolved_variants : tuple[int, ...]
        Supplied variants without a verified group witness.
    stop_reason : {"completed", "evaluation-budget", "cancelled", "sampling-exhausted"}
        ``"completed"`` when the search covered every variant. ``"evaluation-budget"``,
        ``"cancelled"``, or ``"sampling-exhausted"`` after a stop: the cover is then partial, and
        ``unresolved_variants`` lists the other variants. ``"sampling-exhausted"`` means that
        random grouping found no accepted sample in a remaining region; it proves nothing about
        those variants. In :func:`~designoptpy.sso.family.clique_compatible_groups`,
        ``"cancelled"`` also covers a cancelled common-design search
        (``CommonDesignOptions.cancellation``, or a finder result with the reason
        ``"cancelled"``).
    pattern_checks, common_design_searches : int
        Subset queries (including reused answers) and actual finder calls of a clique search.
    subset_results : tuple[SubsetResult, ...]
        Conclusive common-design answers of this call: verified witnesses, certified
        infeasibility, and finder infeasibility. Search misses are not listed.

    Raises
    ------
    ValueError
        Variant indices overlap or do not align with assignments, designs, and bounds.
    """

    assignment: AssignmentScheme
    designs: tuple[FloatArray, ...]
    bounds: tuple[tuple[FloatArray, FloatArray], ...]
    diagnostics: SearchDiagnostics
    variant_indices: tuple[int, ...] | None = None
    unresolved_variants: tuple[int, ...] = ()
    stop_reason: FamilyStopReason = "completed"
    pattern_checks: int = 0
    common_design_searches: int = 0
    subset_results: tuple[SubsetResult, ...] = ()

    def __post_init__(self) -> None:
        """Check that the indices, witnesses, and bounds align; store read-only arrays."""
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
        """Whether ``unresolved_variants`` is empty; also True for a family without variants."""
        return not self.unresolved_variants


@dataclass(frozen=True, slots=True, eq=False)
class CommonalityValidationResult(ImmutableArrayRecord):
    """Witnessed, certified-infeasible, and unresolved partial commonality patterns.

    Each witnessed pattern row has a witness and outer intersection bounds in the same row.
    Failed rows list only explicitly checked subsets with an infeasibility proof, or, with
    ``trust_finder_infeasibility``, a finder infeasibility claim. Unresolved rows list explicitly
    checked subsets whose search found neither a witness nor such an answer; they stay eligible
    for larger groups. A finite pattern budget can stop the validation early.

    Attributes
    ----------
    patterns : NDArray[np.bool_]
        Witnessed pattern rows with one column per variant.
    designs : FloatArray
        One witness per witnessed row, shape ``(n_patterns, n_variables)``.
    lower_bounds, upper_bounds : FloatArray
        Outer intersection bounds of each witnessed row.
    failed_patterns : NDArray[np.bool_]
        Explicitly checked certified-infeasible pattern rows, and finder-infeasible rows with
        ``trust_finder_infeasibility``. Rows skipped because they contain a failed row do not
        appear.
    unresolved_patterns : NDArray[np.bool_]
        Explicitly checked rows without a witness or a failed answer, including untrusted
        finder-infeasible rows.
    complete : bool
        Whether every requested pattern check ran. It describes the requested work, not
        feasibility.
    stop_reason : {"completed", "evaluation-budget"}
        Whether the requested checks finished or the evaluation budget ended them.
    number_evaluations : int
        Explicit pattern checks, one common-design search each.
    number_pruned : int
        Patterns skipped because they contain a failed pattern.
    next_pattern : NDArray[np.bool_]
        The next pattern to check after a budget stop, shape ``(1, n_variants)``; shape
        ``(0, n_variants)`` when complete.
    subset_results : tuple[SubsetResult, ...]
        Conclusive common-design answers of this call.
    """

    patterns: NDArray[np.bool_]
    designs: FloatArray
    lower_bounds: FloatArray
    upper_bounds: FloatArray
    failed_patterns: NDArray[np.bool_]
    unresolved_patterns: NDArray[np.bool_]
    complete: bool
    stop_reason: Literal["completed", "evaluation-budget"]
    number_evaluations: int
    number_pruned: int
    next_pattern: NDArray[np.bool_]
    subset_results: tuple[SubsetResult, ...] = ()


def _with_minimal_pattern(patterns: set[PatternKey], key: PatternKey) -> set[PatternKey]:
    """Return ``patterns`` with ``key`` added, kept minimal under inclusion.

    A stored subset of ``key`` leaves the set unchanged; stored supersets of ``key`` are dropped.
    """
    key_set = set(key)
    if any(set(failed).issubset(key_set) for failed in patterns):
        return patterns
    return {failed for failed in patterns if not key_set.issubset(set(failed))} | {key}


def _pattern_key(members: tuple[int, ...]) -> PatternKey:
    """Return the member indices in increasing order.

    Raises
    ------
    ValueError
        If ``members`` is empty, has a negative index, or repeats an index.
    """
    key = tuple(sorted(members))
    if not key or key[0] < 0 or len(set(key)) != len(key):
        raise ValueError("pattern members must be unique nonnegative indices")
    return key
