"""Group product variants that can share one verified component design.

Accept built-in Python bounded regions through RegionQuery. Family adapters can instead expose
FamilyRegionQuery bounds and contains queries.
A witness is a design that belongs to every variant region in its assignment group.
For three variants::

    from designopt.core.geometry import Box
    from designopt.sso.regions import BoundingBoxRegion
    from designopt.sso.family import clique_compatible_groups

    regions = [BoundingBoxRegion(Box([0.0], [1.0]), Box([0.0], [0.2])),
               BoundingBoxRegion(Box([0.0], [1.0]), Box([0.6], [1.0])),
               BoundingBoxRegion(Box([0.0], [1.0]), Box([0.7], [1.0]))]
    result = clique_compatible_groups(regions)
    for variant, group in enumerate(result.assignment.groups):
        witness = result.designs[group]
        assert regions[variant].classify(witness[None, :]).is_inside[0]

Each result design belongs to every variant in its group. Its bounds are an outer envelope.
For nonconvex regions, arbitrary points inside that envelope can lie outside the shared
intersection.
Partial covers use variant_indices to map covered entries to the original variants and list
unresolved_variants separately.

A clique is a graph subset whose members are all pairwise connected.
Pairwise compatibility selects candidate groups; a common-design witness verifies the complete
group's geometric intersection.
With default thresholds, automatic selection uses repeat search for at most eight variants.
For nine through thirty variants, it uses depth-level search. For larger inputs, it uses pure
backtracking.
Repeat search tests remaining compatible subsets from largest to smallest.
Depth-level search retains the greedy clique's seed while testing its subsets.
Pure backtracking repeatedly removes the greedy clique's last member.
These repeatable strategies do not guarantee a globally minimum cover.
Pattern-query and finder-call budgets count separate operations. Cooperative cancellation stops work
at the next operation boundary.
A cover groups every product variant into a verified sharing group.
Backtracking returns to an earlier partial group to try another membership choice.
Pattern budgets limit subset queries; finder budgets limit actual common-design searches.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.sso.family.assignment_enumeration import (
    DEFAULT_MAXIMUM_PATTERNS,
    DEFAULT_MAXIMUM_SCHEMES,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    bell_number,
    canonicalize_assignment,
    canonicalize_assignment_with_arrays,
    compute_bell_number,
    increase_binary_cardinality,
    iter_assignment_schemes,
    iter_binary_vectors,
    iter_commonality_patterns,
    restricted_assignment_schemes,
    stirling_numbers,
)
from designopt.sso.family.assignment_filtering import assignment_schemes_from_commonality
from designopt.sso.family.assignment_genetic import (
    AssignmentGeneticOptions,
    AssignmentGeneticOutput,
    AssignmentMetaheuristic,
    AssignmentMetaheuristicResult,
    genetic_assignment_metaheuristic,
)
from designopt.sso.family.assignment_models import (
    AssignmentScheme,
    AssignmentVectorization,
    BellNumberResult,
    ComponentAssignmentSchemes,
    ComponentAssignmentVectorization,
)
from designopt.sso.family.assignment_vectorization import (
    vectors_for_assignment_scheme,
    vectors_for_assignment_schemes,
)
from designopt.sso.family.boxes import (
    BoxCommonality,
    BoxGrouping,
    IntervalGrouping,
    box_commonality,
    group_boxes,
    group_intervals,
    interval_commonality,
    optimize_box_product_family_exhaustive,
)
from designopt.sso.family.component_feasibility import (
    CommonDesignFinder,
    CommonDesignOptions,
    ConstraintPenaltyPolicy,
    component_cumulative_score,
    find_common_design,
)
from designopt.sso.family.component_grouping import (
    CliqueSearchOptions,
    CliqueSelectionMethod,
    GroupingSampler,
    RandomGroupingOptions,
    clique_compatible_groups,
    greedy_compatible_groups,
    random_compatible_groups,
    uniform_grouping_sampler,
)
from designopt.sso.family.component_optimization import (
    component_product_family_constraints,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
)
from designopt.sso.family.component_regions import (
    CandidateRegion,
    FamilyRegionQuery,
    ScoredFamilyRegionQuery,
    all_inclusive_bounds,
    common_bounds,
)
from designopt.sso.family.component_results import (
    CliqueGroupingResult,
    CommonalityValidationResult,
)
from designopt.sso.family.component_scoring import (
    ScoreGroupingMethod,
    exhaustive_score_compatible_groups,
    score_compatible_groups,
    validate_component_commonality,
    worst_incompatible_score_groups,
)
from designopt.sso.family.search_adapters import BoundedOptimizer, scipy_bounded_optimizer
from designopt.sso.family.search_state import (
    BoxExhaustiveResult,
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    OptimizationResult,
    SearchCache,
    SearchDiagnostics,
    SearchOutcome,
)

__all__: list[str] = [
    "DEFAULT_MAXIMUM_PATTERNS",
    "DEFAULT_MAXIMUM_SCHEMES",
    "AssignmentGeneticOptions",
    "AssignmentGeneticOutput",
    "AssignmentMetaheuristic",
    "AssignmentMetaheuristicResult",
    "AssignmentScheme",
    "AssignmentVectorization",
    "BellNumberResult",
    "BoundedOptimizer",
    "BoxCommonality",
    "BoxExhaustiveResult",
    "BoxGrouping",
    "CandidateRegion",
    "CliqueGroupingResult",
    "CliqueSearchOptions",
    "CliqueSelectionMethod",
    "CommonDesignFinder",
    "CommonDesignOptions",
    "CommonDesignResult",
    "CommonalityValidationResult",
    "ComponentAssignmentSchemes",
    "ComponentAssignmentVectorization",
    "ConstraintPenaltyPolicy",
    "ExhaustiveFamilyResult",
    "FamilyOptimizationCandidate",
    "FamilyRegionQuery",
    "GroupingSampler",
    "IntervalGrouping",
    "MetaheuristicFamilyResult",
    "OptimizationResult",
    "RandomGroupingOptions",
    "ScoreGroupingMethod",
    "ScoredFamilyRegionQuery",
    "SearchCache",
    "SearchDiagnostics",
    "SearchOutcome",
    "all_assignment_schemes",
    "all_binary_vectors",
    "all_commonality_patterns",
    "all_inclusive_bounds",
    "assignment_schemes_from_commonality",
    "bell_number",
    "box_commonality",
    "canonicalize_assignment",
    "canonicalize_assignment_with_arrays",
    "clique_compatible_groups",
    "common_bounds",
    "component_cumulative_score",
    "component_product_family_constraints",
    "compute_bell_number",
    "exhaustive_score_compatible_groups",
    "find_common_design",
    "genetic_assignment_metaheuristic",
    "greedy_compatible_groups",
    "group_boxes",
    "group_intervals",
    "increase_binary_cardinality",
    "interval_commonality",
    "iter_assignment_schemes",
    "iter_binary_vectors",
    "iter_commonality_patterns",
    "optimize_box_product_family_exhaustive",
    "optimize_component_product_family_exhaustive",
    "optimize_component_product_family_metaheuristic",
    "random_compatible_groups",
    "restricted_assignment_schemes",
    "scipy_bounded_optimizer",
    "score_compatible_groups",
    "stirling_numbers",
    "uniform_grouping_sampler",
    "validate_component_commonality",
    "vectors_for_assignment_scheme",
    "vectors_for_assignment_schemes",
    "worst_incompatible_score_groups",
]
