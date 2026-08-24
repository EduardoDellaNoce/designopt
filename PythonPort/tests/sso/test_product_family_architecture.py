"""Import contracts for decomposed component-family capabilities.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType

from designopt.sso import family
from designopt.sso.family import component_feasibility as feasibility
from designopt.sso.family import component_grouping as grouping
from designopt.sso.family import component_optimization as optimization
from designopt.sso.family import component_regions as regions
from designopt.sso.family import component_results as results
from designopt.sso.family import component_scoring as scoring
from designopt.sso.family import component_search as search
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


def test_component_capability_modules_follow_one_way_dependencies() -> None:
    """Extracted modules depend only on lower-level component capabilities."""

    allowed_dependencies = {
        regions: set(),
        results: set(),
        feasibility: {"component_regions"},
        search: {"component_feasibility", "component_regions"},
        grouping: {
            "component_feasibility",
            "component_regions",
            "component_results",
            "component_search",
        },
        scoring: {
            "component_feasibility",
            "component_regions",
            "component_results",
            "component_search",
        },
        optimization: {"component_feasibility", "component_regions", "component_search"},
    }
    prefix = "designopt.sso.family.component_"
    for module, allowed in allowed_dependencies.items():
        path = Path(module.__file__ or "")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        dependencies = {
            node.module.rsplit(".", maxsplit=1)[-1]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.startswith(prefix)
        }
        assert dependencies <= allowed
        assert "components" not in dependencies


def _module_name(module: ModuleType) -> str:
    """Return the final segment of a module name for assertion diagnostics."""

    return module.__name__.rsplit(".", maxsplit=1)[-1]


def test_component_capability_module_names_are_distinct() -> None:
    """Each extracted capability has an independently importable module."""

    modules = (regions, results, feasibility, search, grouping, scoring, optimization)
    assert [_module_name(module) for module in modules] == [
        "component_regions",
        "component_results",
        "component_feasibility",
        "component_search",
        "component_grouping",
        "component_scoring",
        "component_optimization",
    ]
