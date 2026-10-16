"""Define solver calling types and result records for mapped design optimization workflows.

Keep mapping responses, reconstructed designs, and solver results available through common fields.
Response output groups separate performance from physical-feasibility values.
The mapping and evaluator interfaces are the core protocols ``designopt.core.BottomUpMapping``
and ``designopt.core.DesignEvaluator``.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.problem import FloatArray
from designopt.point.results import MultiobjectiveOptimizationResult, OptimizationResult

# Each bundled solver validates its own options class.
# Custom solvers can accept caller-defined options without a complete list of solver implementation
# option types.
type SolverOptions = object
type SolverResult = OptimizationResult | MultiobjectiveOptimizationResult
type SolverFunction = Callable[..., SolverResult]
type SolverCallStyle = Literal["auto", "problem", "unconstrained", "constrained", "custom"]


@dataclass(frozen=True, slots=True, eq=False)
class ResponseRecord(ImmutableArrayRecord):
    """One mapped design evaluation retained by a high-level workflow.

    Retain full design rows, response output groups, and auxiliary metadata from one uncached
    mapping
    call.
    Pairing inputs and outputs preserves the explanation for a derived objective or residual.

    Attributes
    ----------
    designs : FloatArray
        Full design rows evaluated by the response mapping.
    performance : FloatArray
        Performance response columns aligned with the design rows.
    physical_feasibility : FloatArray
        Physical feasibility response columns aligned with the design rows.
    metadata : object | None
        Optional auxiliary mapping output retained with the response.
    """

    designs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray
    metadata: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MappedOptimizationResult(ImmutableArrayRecord):
    """Optimization result plus reconstructed design and mapping history.

    Return the reconstructed full candidate and underlying free-coordinate solver result.
    Retain mapping records according to response_retention and report actual uncached model rows
    separately.
    Caching and record limits affect retained evidence, not the full model work count.

    Attributes
    ----------
    design : FloatArray
        Full reconstructed selected design with fixed coordinates restored.
    objective : float
        Selected scalar value copied from optimization.objective_value.
        The solver scalarization and constraint terms determine its meaning.
    optimization : OptimizationResult
        Original solver result for the free coordinate problem.
    evaluations : tuple[ResponseRecord, ...]
        Mapping response records selected by the configured retention policy.
    number_of_evaluations : int
        Actual uncached model rows, independent of response retention.
    response_retention : {"none", "metrics", "all"}
        Effective retained-response policy; metrics keeps first and final records.
    responses_truncated : bool
        Whether an explicit response-record cap discarded earlier records.
    """

    design: FloatArray
    objective: float
    optimization: OptimizationResult
    evaluations: tuple[ResponseRecord, ...]
    number_of_evaluations: int = 0
    response_retention: Literal["none", "metrics", "all"] = "metrics"
    responses_truncated: bool = False
