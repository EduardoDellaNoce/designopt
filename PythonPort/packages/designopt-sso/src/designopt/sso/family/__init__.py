"""Product-family design with explicit commonality and assignment models.

Concrete box, hull, planar, corner and analytical regions are accepted through
``RegionQuery``. A family-only adapter may instead implement the distinctly
named ``FamilyRegionQuery`` bounds/contains contract. For three variants::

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

A witness belongs to every variant in its group. Its ``bounds[group]`` are an
outer envelope; arbitrary points in that envelope need not lie in a nonconvex
intersection. A bounded clique result maps covered labels to original variants
using ``variant_indices`` and reports ``unresolved_variants`` explicitly.

Clique AUTO uses repeat search through eight variants, depth-level through
thirty, and pure backtracking above thirty. Repeat search explores larger
subsets exhaustively; depth-level restricts the greedy seed; pure backtracking
shrinks its greedy clique. Their witness checks are equally authoritative;
these strategies do not promise a globally minimum cover. Pattern-check and
common-design budgets count separate operations and cancellation is cooperative.


Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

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
from designopt.sso.family.common import (
    DEFAULT_MAXIMUM_PATTERNS,
    DEFAULT_MAXIMUM_SCHEMES,
    AssignmentScheme,
    AssignmentVectorization,
    BellNumberResult,
    ComponentAssignmentSchemes,
    ComponentAssignmentVectorization,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    assignment_schemes_from_commonality,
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
    vectors_for_assignment_scheme,
    vectors_for_assignment_schemes,
)
from designopt.sso.family.component_feasibility import ConstraintPenaltyPolicy
from designopt.sso.family.component_regions import FamilyRegionQuery, ScoredFamilyRegionQuery
from designopt.sso.family.components import (
    CandidateRegion,
    CliqueGroupingResult,
    CliqueSearchOptions,
    CliqueSelectionMethod,
    CommonalityValidationResult,
    CommonDesignFinder,
    CommonDesignOptions,
    GroupingSampler,
    RandomGroupingOptions,
    ScoreGroupingMethod,
    all_inclusive_bounds,
    clique_compatible_groups,
    common_bounds,
    component_cumulative_score,
    component_product_family_constraints,
    exhaustive_score_compatible_groups,
    find_common_design,
    greedy_compatible_groups,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    random_compatible_groups,
    score_compatible_groups,
    uniform_grouping_sampler,
    validate_component_commonality,
    worst_incompatible_score_groups,
)
from designopt.sso.family.search import (
    AssignmentGeneticOptions,
    AssignmentGeneticOutput,
    AssignmentMetaheuristic,
    AssignmentMetaheuristicResult,
    BoundedOptimizer,
    BoxExhaustiveResult,
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    OptimizationResult,
    SearchCache,
    SearchDiagnostics,
    SearchOutcome,
    genetic_assignment_metaheuristic,
    scipy_bounded_optimizer,
)
from designopt.sso.family.work import GroupingWorkPlan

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
    "GroupingWorkPlan",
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
