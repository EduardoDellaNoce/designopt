# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Design product families whose variants share verified component designs.

A product family is a set of product variants. An assignment gives each variant a group label;
the variants of one group share one component design. A shared design must lie in the solution
space of every member. Each solution space is given as a region. Each accepted group therefore
needs a witness: one design verified inside every member region.

Every workflow accepts regions that implement :class:`~designoptpy.sso.regions.base.RegionQuery`:
``bounds``, ``membership_box``, and ``classify``. Built-in regions implement it, and a small
adapter can too. The :mod:`.common_design` module docstring explains why an empty intersection
of the declared bounds and the membership boxes proves that a group is infeasible.

A common-design search ends with one :class:`~designoptpy.sso.family.search_state.SearchOutcome`.
Only a certified infeasibility prunes larger groups. Group bounds are outer envelopes: a point
inside an envelope can lie outside the shared intersection. None of the grouping or
optimization methods guarantees a minimum cover or a global optimum.

Modules, by concept:

- :mod:`.assignments`: count, enumerate, restrict, and pack assignments.
- :mod:`.common_design`: find a witness for a variant subset; common bounds.
- :mod:`.polyhedral`: decide the intersection of planar and box regions with one linear program.
- :mod:`.grouping`: cover all variants with witnessed groups.
- :mod:`.component_optimization`: optimize assignments and their shared continuous designs.
- :mod:`.assignment_genetic`: the integer genetic algorithm over assignments.
- :mod:`.boxes`: exact sharing and optimization when every solution space is a box.
- :mod:`.search_adapters`: continuous solvers and verification of their proposals.
- :mod:`.search_state`: result records, verification evidence, and search outcomes.

Examples
--------
Three variants of one component. The second and third variants can share a design; the first
cannot share with either.

>>> from designoptpy.core.geometry import Box
>>> from designoptpy.sso.regions import BoundingBoxRegion
>>> from designoptpy.sso.family import clique_compatible_groups
>>> regions = [BoundingBoxRegion(Box([0.0], [1.0]), Box([0.0], [0.2])),
...            BoundingBoxRegion(Box([0.0], [1.0]), Box([0.6], [1.0])),
...            BoundingBoxRegion(Box([0.0], [1.0]), Box([0.7], [1.0]))]
>>> result = clique_compatible_groups(regions)
>>> result.assignment.groups
(0, 1, 1)
>>> all(bool(regions[variant].classify(result.designs[group][None, :]).is_inside[0])
...     for variant, group in enumerate(result.assignment.groups))
True
"""

from designoptpy.sso.family.assignment_genetic import (
    AssignmentGeneticOptions,
    AssignmentGeneticOutput,
    AssignmentMetaheuristic,
    AssignmentMetaheuristicResult,
    genetic_assignment_metaheuristic,
)
from designoptpy.sso.family.assignments import (
    AssignmentEnumeration,
    AssignmentScheme,
    AssignmentVectorization,
    BellNumberResult,
    ComponentAssignmentSchemes,
    ComponentAssignmentVectorization,
    RestrictedAssignmentEnumeration,
    all_assignment_schemes,
    all_binary_vectors,
    all_commonality_patterns,
    bell_number,
    canonicalize_assignment,
    canonicalize_assignment_with_arrays,
    compute_bell_number,
    enumerate_assignment_schemes,
    increase_binary_cardinality,
    iter_assignment_schemes,
    iter_binary_vectors,
    iter_commonality_patterns,
    restricted_assignment_schemes,
    stirling_numbers,
    vectors_for_assignment_scheme,
    vectors_for_assignment_schemes,
)
from designoptpy.sso.family.boxes import (
    BoxCommonality,
    BoxGrouping,
    IntervalGrouping,
    box_commonality,
    group_boxes,
    group_intervals,
    interval_commonality,
    optimize_box_product_family_exhaustive,
)
from designoptpy.sso.family.common_design import (
    CommonDesignFinder,
    CommonDesignOptions,
    all_inclusive_bounds,
    common_bounds,
    component_cumulative_score,
    find_common_design,
)
from designoptpy.sso.family.component_optimization import (
    component_product_family_constraints,
    optimize_component_product_family_exhaustive,
    optimize_component_product_family_metaheuristic,
    optimize_component_product_family_metaheuristic_runs,
)
from designoptpy.sso.family.grouping import (
    CliqueSearchOptions,
    CliqueSelectionMethod,
    GroupingSampler,
    RandomGroupingOptions,
    clique_compatible_groups,
    random_compatible_groups,
    uniform_grouping_sampler,
    validate_component_commonality,
)
from designoptpy.sso.family.polyhedral import PolyhedralIntersection, polyhedral_intersection
from designoptpy.sso.family.search_adapters import BoundedOptimizer, scipy_bounded_optimizer
from designoptpy.sso.family.search_state import (
    AssignmentResult,
    BoxExhaustiveResult,
    CliqueGroupingResult,
    CommonalityValidationResult,
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    SearchDiagnostics,
    SearchOutcome,
    SubproblemCheck,
    SubproblemEvidence,
    SubproblemResult,
    SubsetResult,
)

__all__: list[str] = [
    "AssignmentEnumeration",
    "AssignmentGeneticOptions",
    "AssignmentGeneticOutput",
    "AssignmentMetaheuristic",
    "AssignmentMetaheuristicResult",
    "AssignmentResult",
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
    "ExhaustiveFamilyResult",
    "FamilyOptimizationCandidate",
    "GroupingSampler",
    "IntervalGrouping",
    "MetaheuristicFamilyResult",
    "PolyhedralIntersection",
    "RandomGroupingOptions",
    "RestrictedAssignmentEnumeration",
    "SearchDiagnostics",
    "SearchOutcome",
    "SubproblemCheck",
    "SubproblemEvidence",
    "SubproblemResult",
    "SubsetResult",
    "all_assignment_schemes",
    "all_binary_vectors",
    "all_commonality_patterns",
    "all_inclusive_bounds",
    "bell_number",
    "box_commonality",
    "canonicalize_assignment",
    "canonicalize_assignment_with_arrays",
    "clique_compatible_groups",
    "common_bounds",
    "component_cumulative_score",
    "component_product_family_constraints",
    "compute_bell_number",
    "enumerate_assignment_schemes",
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
    "optimize_component_product_family_metaheuristic_runs",
    "polyhedral_intersection",
    "random_compatible_groups",
    "restricted_assignment_schemes",
    "scipy_bounded_optimizer",
    "stirling_numbers",
    "uniform_grouping_sampler",
    "validate_component_commonality",
    "vectors_for_assignment_scheme",
    "vectors_for_assignment_schemes",
]
