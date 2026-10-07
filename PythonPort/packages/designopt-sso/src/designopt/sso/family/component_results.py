"""Store component-family grouping results and align their evidence.

Results associate each group with a verified design and an outer bounding box.
Group relabeling also reorders designs and bounds, preserving their association with the original
product variants.
An outer bounding box does not prove membership in a nonconvex intersection.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field

import numpy as np
from numpy.typing import NDArray

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.sso.family.assignment_enumeration import canonicalize_assignment
from designopt.sso.family.assignment_models import AssignmentScheme
from designopt.sso.family.search_state import SearchCache, SearchDiagnostics
from designopt.sso.family.work import GroupingWorkPlan


def _canonical_group_evidence(
    groups: NDArray[np.int64],
    designs: list[FloatArray],
    bounds: list[tuple[FloatArray, FloatArray]],
) -> tuple[AssignmentScheme, tuple[FloatArray, ...], tuple[tuple[FloatArray, FloatArray], ...]]:
    """Normalize labels together with their group-associated evidence.

    Group indices originally refer to discovery order. Canonical labels refer
    to first variant occurrence, so the same permutation must reorder witness
    designs and envelopes. Each ``designs[g]`` is a feasible witness shared by
    variants carrying label ``g``; ``bounds[g]`` is only an outer envelope.

    Parameters
    ----------
    groups : NDArray[np.int64]
        Assigned variant labels in original variant order, excluding unresolved variants.
    designs : list of FloatArray
        Witness vectors indexed by discovery label.
    bounds : list of tuple
        Lower and upper outer bounds in the same discovery order.

    Returns
    -------
    tuple
        Canonical assignment, reordered witnesses, and reordered outer bounds.

    Raises
    ------
    ValueError
        Labels are invalid or a label has no corresponding witness and bounds.
    """
    order = tuple(dict.fromkeys(groups.tolist()))
    if any(group < 0 or group >= len(designs) for group in order) or len(designs) != len(bounds):
        raise ValueError("group evidence must cover every assigned group")
    return (
        canonicalize_assignment(groups),
        tuple(designs[group] for group in order),
        tuple(bounds[group] for group in order),
    )


@dataclass(frozen=True, slots=True, eq=False)
class CliqueGroupingResult(ImmutableArrayRecord):
    """Repeatable feasible-clique cover and its search evidence.

    Each design is a verified witness shared by all variants in its group. Bounds describe outer
    envelopes. Partial results map covered entries to original variants and list unresolved variants
    separately.

    Attributes
    ----------
    assignment : AssignmentScheme
        Restricted-growth group label for every product variant.
    designs : tuple[FloatArray, ...]
        One feasible witness vector per canonical group: designs[g] belongs to
        every variant with assignment.groups[v] == g.
    bounds : tuple[tuple[FloatArray, FloatArray], ...]
        One outer envelope per canonical group; envelope membership alone
        does not certify membership in each possibly nonconvex region.
    cache : SearchCache
        Search cache shared across compatible subproblems.
    diagnostics : SearchDiagnostics
        Independent execution-counter snapshot.
    variant_indices : tuple[int, ...] or None
        Original variant index for each assignment entry; None maps all entries
        in input order. Partial covers explicitly retain this mapping.
    unresolved_variants : tuple[int, ...]
        Supplied variants without a proved feasible group witness.
    termination_reason : str
        Complete, cancelled, or an owned operation-budget reason.
    work_plan : GroupingWorkPlan or None
        Configured repeatable work estimates, excluding configured function allocations.
    pattern_checks, common_design_searches : int
        Actual clique cache queries and finder invocations in this execution.

    Raises
    ------
    ValueError
        Variant indices overlap or do not align with assignments, designs, and bounds.
    """

    assignment: AssignmentScheme
    designs: tuple[FloatArray, ...]
    bounds: tuple[tuple[FloatArray, FloatArray], ...]
    cache: SearchCache = dataclass_field(metadata={"immutable": "opaque"})
    diagnostics: SearchDiagnostics
    variant_indices: tuple[int, ...] | None = None
    unresolved_variants: tuple[int, ...] = ()
    termination_reason: str = "complete"
    work_plan: GroupingWorkPlan | None = None
    pattern_checks: int = 0
    common_design_searches: int = 0

    def __post_init__(self) -> None:
        """Preserve group evidence and explicitly map partial covers to variants."""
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
        """Return whether every supplied variant received a verified feasible witness.

        Returns
        -------
        bool
            True when no supplied variants remain unresolved, including an empty input.
        """
        return not self.unresolved_variants


@dataclass(frozen=True, slots=True, eq=False)
class CommonalityValidationResult(ImmutableArrayRecord):
    """Feasible and certified-infeasible partial commonality patterns.

    Each accepted sharing-pattern row has a corresponding witness and outer intersection bounds.
    Failed rows record only subsets with an infeasibility proof.
    A bounded search miss provides no proof and is omitted from both arrays.
    Adding regions cannot enlarge an intersection, so failed subsets can prune their supersets.
    Row alignment keeps geometry associated with the pattern that produced it.

    Attributes
    ----------
    patterns : NDArray[np.bool_]
        Sharing-pattern rows with one variant per column.
    designs : FloatArray
        One witness design per accepted pattern row, shape (n_patterns, n_variables).
    lower_bounds : FloatArray
        Outer intersection lower bounds aligned with accepted pattern rows.
    upper_bounds : FloatArray
        Outer intersection upper bounds aligned with accepted pattern rows.
    failed_patterns : NDArray[np.bool_]
        Certified-infeasible sharing rows with one variant per column.
        Rows skipped through an earlier subset proof need not appear here.
    cache : SearchCache
        Search cache shared across compatible subproblems.
    """

    patterns: NDArray[np.bool_]
    designs: FloatArray
    lower_bounds: FloatArray
    upper_bounds: FloatArray
    failed_patterns: NDArray[np.bool_]
    cache: SearchCache = dataclass_field(metadata={"immutable": "opaque"})
