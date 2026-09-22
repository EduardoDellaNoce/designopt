"""Compatibility facade for high-level point optimization workflows.

Implementations are separated into workflow contracts, evaluation logging,
solver dispatch, wrapper policies, and cached response mapping. Existing
imports from :mod:`designopt.point.workflows` remain stable.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from designopt.point.workflow_contracts import (
    DeficitEvaluator,
    MappedOptimizationResult,
    ResponseMapping,
    ResponseRecord,
    SolverCallStyle,
    SolverFunction,
    SolverOptions,
    SolverResult,
)
from designopt.point.workflow_dispatch import solve
from designopt.point.workflow_logging import (
    ConstraintLog,
    ConstraintLogger,
    ObjectiveLog,
    ObjectiveLogger,
)
from designopt.point.workflow_mapping import (
    optimize_performance_score,
    optimize_quantities_of_interest,
)
from designopt.point.workflow_wrappers import (
    nonlinear_constraint_violation,
    optimization_constrained_local_wrapper,
    optimization_genetic_algorithm_wrapper,
    optimization_pareto_search_wrapper,
    optimization_pattern_search_local_wrapper,
    optimization_pattern_search_wrapper,
)

__all__: list[str] = [
    "ConstraintLog",
    "ConstraintLogger",
    "DeficitEvaluator",
    "MappedOptimizationResult",
    "ObjectiveLog",
    "ObjectiveLogger",
    "ResponseMapping",
    "ResponseRecord",
    "SolverCallStyle",
    "SolverFunction",
    "SolverOptions",
    "SolverResult",
    "nonlinear_constraint_violation",
    "optimization_constrained_local_wrapper",
    "optimization_genetic_algorithm_wrapper",
    "optimization_pareto_search_wrapper",
    "optimization_pattern_search_local_wrapper",
    "optimization_pattern_search_wrapper",
    "optimize_performance_score",
    "optimize_quantities_of_interest",
    "solve",
]
