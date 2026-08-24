"""Compatibility facade for component product-family capabilities.

Implementations are separated into region contracts, feasibility evaluation,
cached search-state orchestration, grouping, and optimization modules. Existing
imports from :mod:`designopt.sso.family.components` remain stable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.sso.family.component_feasibility import (
    CommonDesignFinder,
    CommonDesignOptions,
    ScoreFunction,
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

__all__: list[str] = [
    "CandidateRegion",
    "CliqueGroupingResult",
    "CliqueSearchOptions",
    "CliqueSelectionMethod",
    "CommonDesignFinder",
    "CommonDesignOptions",
    "CommonalityValidationResult",
    "GroupingSampler",
    "RandomGroupingOptions",
    "ScoreFunction",
    "ScoreGroupingMethod",
    "all_inclusive_bounds",
    "clique_compatible_groups",
    "common_bounds",
    "component_cumulative_score",
    "component_product_family_constraints",
    "exhaustive_score_compatible_groups",
    "find_common_design",
    "greedy_compatible_groups",
    "optimize_component_product_family_exhaustive",
    "optimize_component_product_family_metaheuristic",
    "random_compatible_groups",
    "score_compatible_groups",
    "uniform_grouping_sampler",
    "validate_component_commonality",
    "worst_incompatible_score_groups",
]
