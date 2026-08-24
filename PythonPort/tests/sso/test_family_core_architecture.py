"""Import contracts for assignment and family-search capability modules.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import ModuleType

from designopt.sso import family
from designopt.sso.family import assignment_enumeration as enumeration
from designopt.sso.family import assignment_filtering as filtering
from designopt.sso.family import assignment_genetic as genetic
from designopt.sso.family import assignment_models as models
from designopt.sso.family import assignment_vectorization as vectorization
from designopt.sso.family import common as common_facade
from designopt.sso.family import search as search_facade
from designopt.sso.family import search_adapters as adapters
from designopt.sso.family import search_state as state


def test_common_facade_preserves_public_symbol_identity() -> None:
    """Legacy assignment imports resolve to extracted capabilities."""

    expected = {
        "AssignmentScheme": models.AssignmentScheme,
        "AssignmentVectorization": models.AssignmentVectorization,
        "BellNumberResult": models.BellNumberResult,
        "ComponentAssignmentSchemes": models.ComponentAssignmentSchemes,
        "ComponentAssignmentVectorization": models.ComponentAssignmentVectorization,
        "DEFAULT_MAXIMUM_PATTERNS": enumeration.DEFAULT_MAXIMUM_PATTERNS,
        "DEFAULT_MAXIMUM_SCHEMES": enumeration.DEFAULT_MAXIMUM_SCHEMES,
        "OrderMode": enumeration.OrderMode,
        "all_assignment_schemes": enumeration.all_assignment_schemes,
        "all_binary_vectors": enumeration.all_binary_vectors,
        "all_commonality_patterns": enumeration.all_commonality_patterns,
        "assignment_schemes_from_commonality": filtering.assignment_schemes_from_commonality,
        "bell_number": enumeration.bell_number,
        "canonicalize_assignment": enumeration.canonicalize_assignment,
        "canonicalize_assignment_with_arrays": enumeration.canonicalize_assignment_with_arrays,
        "compute_bell_number": enumeration.compute_bell_number,
        "increase_binary_cardinality": enumeration.increase_binary_cardinality,
        "restricted_assignment_schemes": enumeration.restricted_assignment_schemes,
        "stirling_numbers": enumeration.stirling_numbers,
        "vectors_for_assignment_scheme": vectorization.vectors_for_assignment_scheme,
        "vectors_for_assignment_schemes": vectorization.vectors_for_assignment_schemes,
    }
    assert set(expected) <= set(common_facade.__all__)
    for name, implementation in expected.items():
        assert getattr(common_facade, name) is implementation
        if hasattr(family, name):
            assert getattr(family, name) is implementation


def test_search_facade_preserves_public_symbol_identity() -> None:
    """Legacy search imports resolve to proof state, GA, and adapters."""

    expected = {
        "AssignmentGeneticOptions": genetic.AssignmentGeneticOptions,
        "AssignmentGeneticOutput": genetic.AssignmentGeneticOutput,
        "AssignmentMetaheuristic": genetic.AssignmentMetaheuristic,
        "AssignmentMetaheuristicResult": genetic.AssignmentMetaheuristicResult,
        "BoundedOptimizer": adapters.BoundedOptimizer,
        "BoxExhaustiveResult": state.BoxExhaustiveResult,
        "CommonDesignResult": state.CommonDesignResult,
        "ExhaustiveFamilyResult": state.ExhaustiveFamilyResult,
        "FamilyCostFunction": state.FamilyCostFunction,
        "FamilyOptimizationCandidate": state.FamilyOptimizationCandidate,
        "InequalityConstraint": adapters.InequalityConstraint,
        "MetaheuristicFamilyResult": state.MetaheuristicFamilyResult,
        "OptimizationResult": state.OptimizationResult,
        "PatternKey": state.PatternKey,
        "ScalarObjective": adapters.ScalarObjective,
        "SearchCache": state.SearchCache,
        "SearchDiagnostics": state.SearchDiagnostics,
        "SearchOutcome": state.SearchOutcome,
        "VariantConstraint": state.VariantConstraint,
        "genetic_assignment_metaheuristic": genetic.genetic_assignment_metaheuristic,
        "scipy_bounded_optimizer": adapters.scipy_bounded_optimizer,
    }
    assert set(expected) == set(search_facade.__all__)
    for name, implementation in expected.items():
        assert getattr(search_facade, name) is implementation
        if hasattr(family, name):
            assert getattr(family, name) is implementation


def test_family_core_modules_follow_one_way_dependencies() -> None:
    """Assignment and search implementations import only lower capabilities."""

    allowed_dependencies = {
        models: set(),
        enumeration: {"assignment_models"},
        filtering: {"assignment_enumeration", "assignment_models"},
        vectorization: {"assignment_enumeration", "assignment_models"},
        genetic: set(),
        state: {"assignment_models"},
        adapters: {"search_state"},
    }
    prefixes = ("designopt.sso.family.assignment_", "designopt.sso.family.search_")
    for module, allowed in allowed_dependencies.items():
        path = Path(module.__file__ or "")
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        dependencies = {
            node.module.rsplit(".", maxsplit=1)[-1]
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.startswith(prefixes)
        }
        assert dependencies <= allowed


def test_family_implementations_do_not_import_compatibility_facades() -> None:
    """Internal family modules bypass the common and search façades."""

    package = Path(common_facade.__file__ or "").parent
    excluded = {"__init__.py", "common.py", "search.py"}
    forbidden = {"designopt.sso.family.common", "designopt.sso.family.search"}
    for path in package.glob("*.py"):
        if path.name in excluded:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imports = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        }
        assert imports.isdisjoint(forbidden), path.name


def _module_name(module: ModuleType) -> str:
    """Return the final segment of a module name for assertion diagnostics."""

    return module.__name__.rsplit(".", maxsplit=1)[-1]


def test_family_core_capability_names_are_distinct() -> None:
    """Every extracted assignment/search capability imports independently."""

    modules = (models, enumeration, filtering, vectorization, genetic, state, adapters)
    assert [_module_name(module) for module in modules] == [
        "assignment_models",
        "assignment_enumeration",
        "assignment_filtering",
        "assignment_vectorization",
        "assignment_genetic",
        "search_state",
        "search_adapters",
    ]
