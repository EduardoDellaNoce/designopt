"""Import contracts for decomposed component-family capabilities.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from designopt.sso import family
from designopt.sso.family import component_feasibility as feasibility
from designopt.sso.family import component_grouping as grouping
from designopt.sso.family import component_optimization as optimization
from designopt.sso.family import component_regions as regions
from designopt.sso.family import component_results as results
from designopt.sso.family import component_scoring as scoring
from designopt.sso.family import components as facade


def test_component_facade_preserves_public_symbol_identity() -> None:
    """Legacy and package-level imports resolve to extracted implementations."""

    expected = {
        "CandidateRegion": regions.CandidateRegion,
        "CommonDesignFinder": feasibility.CommonDesignFinder,
        "CommonDesignOptions": feasibility.CommonDesignOptions,
        "CliqueGroupingResult": results.CliqueGroupingResult,
        "CliqueSearchOptions": grouping.CliqueSearchOptions,
        "CliqueSelectionMethod": grouping.CliqueSelectionMethod,
        "CommonalityValidationResult": results.CommonalityValidationResult,
        "GroupingSampler": grouping.GroupingSampler,
        "RandomGroupingOptions": grouping.RandomGroupingOptions,
        "ScoreGroupingMethod": scoring.ScoreGroupingMethod,
        "all_inclusive_bounds": regions.all_inclusive_bounds,
        "clique_compatible_groups": grouping.clique_compatible_groups,
        "common_bounds": regions.common_bounds,
        "component_cumulative_score": feasibility.component_cumulative_score,
        "component_product_family_constraints": optimization.component_product_family_constraints,
        "exhaustive_score_compatible_groups": scoring.exhaustive_score_compatible_groups,
        "find_common_design": feasibility.find_common_design,
        "greedy_compatible_groups": grouping.greedy_compatible_groups,
        "optimize_component_product_family_exhaustive": (
            optimization.optimize_component_product_family_exhaustive
        ),
        "optimize_component_product_family_metaheuristic": (
            optimization.optimize_component_product_family_metaheuristic
        ),
        "random_compatible_groups": grouping.random_compatible_groups,
        "score_compatible_groups": scoring.score_compatible_groups,
        "uniform_grouping_sampler": grouping.uniform_grouping_sampler,
        "validate_component_commonality": scoring.validate_component_commonality,
        "worst_incompatible_score_groups": scoring.worst_incompatible_score_groups,
    }
    assert set(expected) <= set(facade.__all__)
    for name, implementation in expected.items():
        assert getattr(facade, name) is implementation
        assert getattr(family, name) is implementation
