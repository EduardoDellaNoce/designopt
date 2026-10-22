"""Design product families whose variants share verified component designs.

A product family is a set of product variants. An assignment gives each variant a group label;
the variants of one group share one component design. A shared design must lie in the solution
space (region) of every member, so each accepted group needs a witness: one design verified
inside every member region. For three variants::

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

Modules, by concept:

- :mod:`.assignments`: count, enumerate, restrict, filter, and pack assignments.
- :mod:`.common_design`: find a witness for a variant subset; membership-box bounds.
- :mod:`.grouping`: cover all variants with witnessed groups.
- :mod:`.component_optimization`: optimize assignments and their shared continuous designs.
- :mod:`.assignment_genetic`: the integer genetic algorithm over assignments.
- :mod:`.boxes`: exact sharing and optimization when every solution space is a box.
- :mod:`.search_adapters`: continuous solvers and qualification of their proposals.
- :mod:`.search_state`: result records, search outcomes, and the reusable search cache.

Every workflow accepts regions that implement :class:`~designopt.sso.regions.base.RegionQuery`:
``bounds``, ``membership_box``, and ``classify``. A membership box contains every design that its
region accepts, so an empty intersection of membership boxes proves that a group is infeasible.

A common-design search ends with one of three outcomes: a verified witness, a proof of
infeasibility, or a search miss, which proves nothing. Only a proof prunes larger groups.
Group bounds are outer envelopes; for nonconvex regions, points inside an envelope can lie outside
the shared intersection. None of the grouping or optimization methods guarantees a minimum cover
or a global optimum.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.sso.family.assignment_genetic import (
    AssignmentGeneticOptions,
    AssignmentGeneticOutput,
    AssignmentMetaheuristic,
    AssignmentMetaheuristicResult,
    genetic_assignment_metaheuristic,
)
from designopt.sso.family.assignments import (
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
from designopt.sso.family.common_design import (
    CommonDesignFinder,
    CommonDesignOptions,
    ConstraintPenaltyPolicy,
    all_inclusive_bounds,
    common_bounds,
    component_cumulative_score,
    find_common_design,
)
from designopt.sso.family.component_optimization import (
    component_product_family_constraints,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
)
from designopt.sso.family.grouping import (
    CliqueSearchOptions,
    CliqueSelectionMethod,
    GroupingSampler,
    RandomGroupingOptions,
    ScoreGroupingMethod,
    clique_compatible_groups,
    exhaustive_score_compatible_groups,
    random_compatible_groups,
    score_compatible_groups,
    uniform_grouping_sampler,
    validate_component_commonality,
    worst_incompatible_score_groups,
)
from designopt.sso.family.search_adapters import BoundedOptimizer, scipy_bounded_optimizer
from designopt.sso.family.search_state import (
    BoxExhaustiveResult,
    CliqueGroupingResult,
    CommonalityValidationResult,
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    SearchCache,
    SearchDiagnostics,
    SearchOutcome,
    SubproblemResult,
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
    "GroupingSampler",
    "IntervalGrouping",
    "MetaheuristicFamilyResult",
    "RandomGroupingOptions",
    "ScoreGroupingMethod",
    "SearchCache",
    "SearchDiagnostics",
    "SearchOutcome",
    "SubproblemResult",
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
