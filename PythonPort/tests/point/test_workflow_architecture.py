"""Import contracts for decomposed point-workflow capabilities.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import designopt.point as point
from designopt.point import workflow_contracts as contracts
from designopt.point import workflow_dispatch as dispatch
from designopt.point import workflow_logging as logging
from designopt.point import workflow_mapping as mapping
from designopt.point import workflow_wrappers as wrappers
from designopt.point import workflows as facade


def test_workflow_facade_preserves_public_symbol_identity() -> None:
    """Legacy workflow imports resolve to the extracted implementations."""

    expected = {
        "ConstraintLog": logging.ConstraintLog,
        "ConstraintLogger": logging.ConstraintLogger,
        "DeficitEvaluator": contracts.DeficitEvaluator,
        "MappedOptimizationResult": contracts.MappedOptimizationResult,
        "ObjectiveLog": logging.ObjectiveLog,
        "ObjectiveLogger": logging.ObjectiveLogger,
        "ResponseMapping": contracts.ResponseMapping,
        "ResponseRecord": contracts.ResponseRecord,
        "SolverCallStyle": contracts.SolverCallStyle,
        "SolverFunction": contracts.SolverFunction,
        "SolverOptions": contracts.SolverOptions,
        "SolverResult": contracts.SolverResult,
        "nonlinear_constraint_violation": wrappers.nonlinear_constraint_violation,
        "optimization_constrained_local_wrapper": wrappers.optimization_constrained_local_wrapper,
        "optimization_genetic_algorithm_wrapper": wrappers.optimization_genetic_algorithm_wrapper,
        "optimization_pareto_search_wrapper": wrappers.optimization_pareto_search_wrapper,
        "optimization_pattern_search_local_wrapper": (
            wrappers.optimization_pattern_search_local_wrapper
        ),
        "optimization_pattern_search_wrapper": wrappers.optimization_pattern_search_wrapper,
        "optimize_performance_score": mapping.optimize_performance_score,
        "optimize_quantities_of_interest": mapping.optimize_quantities_of_interest,
        "solve": dispatch.solve,
    }
    assert set(expected) == set(facade.__all__)
    for name, implementation in expected.items():
        assert getattr(facade, name) is implementation

    package_exports = {
        "ConstraintLogger",
        "MappedOptimizationResult",
        "ObjectiveLogger",
        "nonlinear_constraint_violation",
        "optimization_constrained_local_wrapper",
        "optimization_genetic_algorithm_wrapper",
        "optimization_pareto_search_wrapper",
        "optimization_pattern_search_local_wrapper",
        "optimization_pattern_search_wrapper",
        "optimize_performance_score",
        "optimize_quantities_of_interest",
        "solve",
    }
    for name in package_exports:
        assert getattr(point, name) is expected[name]
