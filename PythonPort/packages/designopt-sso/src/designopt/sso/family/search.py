"""Expose product-family search operations through one public module.

Separate modules provide proof and cache records, integer genetic search, and continuous optimizer
adapters.
Their public names remain available from :mod:`designopt.sso.family.search`.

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
from designopt.sso.family.search_adapters import (
    BoundedOptimizer,
    InequalityConstraint,
    ScalarObjective,
    scipy_bounded_optimizer,
)
from designopt.sso.family.search_state import (
    BoxExhaustiveResult,
    CommonDesignResult,
    ExhaustiveFamilyResult,
    FamilyCostFunction,
    FamilyOptimizationCandidate,
    MetaheuristicFamilyResult,
    OptimizationResult,
    PatternKey,
    SearchCache,
    SearchDiagnostics,
    SearchOutcome,
    VariantConstraint,
)

__all__: list[str] = [
    "AssignmentGeneticOptions",
    "AssignmentGeneticOutput",
    "AssignmentMetaheuristic",
    "AssignmentMetaheuristicResult",
    "BoundedOptimizer",
    "BoxExhaustiveResult",
    "CommonDesignResult",
    "ExhaustiveFamilyResult",
    "FamilyCostFunction",
    "FamilyOptimizationCandidate",
    "InequalityConstraint",
    "MetaheuristicFamilyResult",
    "OptimizationResult",
    "PatternKey",
    "ScalarObjective",
    "SearchCache",
    "SearchDiagnostics",
    "SearchOutcome",
    "VariantConstraint",
    "genetic_assignment_metaheuristic",
    "scipy_bounded_optimizer",
]
