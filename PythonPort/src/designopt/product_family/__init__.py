"""Product-family design with explicit commonality and assignment models.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.product_family.boxes import (
    BoxCommonality,
    IntervalGrouping,
    box_commonality,
    group_intervals,
    interval_commonality,
    optimize_box_product_family_exhaustive,
)
from designopt.product_family.common import (
    AssignmentScheme,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    bell_number,
    restricted_assignment_schemes,
    stirling_numbers,
)
from designopt.product_family.components import (
    CandidateRegion,
    CliqueGroupingResult,
    CommonDesignFinder,
    clique_compatible_groups,
    common_bounds,
    find_common_design,
    greedy_compatible_groups,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
)
from designopt.product_family.search import (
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
    scipy_bounded_optimizer,
)

__all__: list[str] = [
    "AssignmentMetaheuristic",
    "AssignmentMetaheuristicResult",
    "AssignmentScheme",
    "BoundedOptimizer",
    "BoxCommonality",
    "BoxExhaustiveResult",
    "CandidateRegion",
    "CliqueGroupingResult",
    "CommonDesignFinder",
    "CommonDesignResult",
    "ExhaustiveFamilyResult",
    "FamilyOptimizationCandidate",
    "IntervalGrouping",
    "MetaheuristicFamilyResult",
    "OptimizationResult",
    "SearchCache",
    "SearchDiagnostics",
    "all_assignment_schemes",
    "all_binary_vectors",
    "all_commonality_patterns",
    "bell_number",
    "box_commonality",
    "clique_compatible_groups",
    "common_bounds",
    "find_common_design",
    "greedy_compatible_groups",
    "group_intervals",
    "interval_commonality",
    "optimize_box_product_family_exhaustive",
    "optimize_component_product_family_exhaustive",
    "optimize_component_product_family_metaheuristic",
    "restricted_assignment_schemes",
    "scipy_bounded_optimizer",
    "stirling_numbers",
]
