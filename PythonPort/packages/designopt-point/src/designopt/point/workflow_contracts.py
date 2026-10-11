"""Define mapping calling interfaces and result records for design optimization workflows.

Keep mapping responses, reconstructed designs, and solver results available through common fields.
The calling interfaces specify response output groups without requiring a particular mapping
implementation.

A Protocol describes required methods and fields without requiring inheritance from one concrete
class.
Response output groups separate performance from physical-feasibility values. Matching required
methods and fields instead of a concrete class is structural typing.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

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


class ResponseMapping(Protocol):
    """Bottom-up mapping interface used by the mapped-design workflow.

    Accept full design rows and expose performance, physical feasibility, and optional metadata.
    Objective and constraint mappers select the response output groups they need.

    This Protocol requires a response method with the stated inputs and outputs.
    An implementation can use its own class when that method follows these rules. This
    compatibility by available methods is structural typing.
    """

    def response(self, samples: FloatArray) -> object:
        """Return performance, physical feasibility, and optional metadata.

        Return one response row per design sample, with samples in rows and measures in columns.
        Absent output groups become aligned zero-column matrices at the point workflow interface.

        Parameters
        ----------
        samples : FloatArray
            Design points with one sample per row or recorded evaluations.

        Returns
        -------
        object
            One-, two- or three-item ``(performance[, physical_feasibility,
            metadata])`` response, or an object exposing equivalent
            measure/deficit fields, including core ``MappingResult``. Absent
            output groups are ``None`` and become aligned zero-column matrices at
            the point consumer. Objectives or constraints decide whether they
            need a nonempty output group.
        """


class DeficitEvaluator(Protocol):
    """Design-evaluator interface used by performance-score optimization.

    Accept full design rows and return performance and physical feasibility deficits.
    The workflow uses deficit signs to distinguish satisfied requirements from violations.

    This Protocol requires an evaluate method with the stated inputs and outputs.
    An implementation can use its own class when that method follows these rules. This
    compatibility by available methods is structural typing.
    """

    def evaluate(self, samples: FloatArray) -> object:
        """Return an object or tuple containing performance and physical deficits.

        Return deficit output groups and optional metadata with one row per design sample.
        Aligned output groups let score and constraint callbacks reuse the same evaluator response.

        Parameters
        ----------
        samples : FloatArray
            Design points with one sample per row or recorded evaluations.

        Returns
        -------
        object
            Deficit response exposing performance and physical-feasibility
            arrays with one row per input sample, plus optional metadata.
        """


@runtime_checkable
class _DeficitResponse(Protocol):
    """Store normalized performance-deficit and physical-feasibility arrays.

    Expose deficit fields and optional metadata through required named fields.
    Field presence lets workflows read an evaluator response without requiring a specific concrete
    class. This compatibility by available fields is structural typing, described by a Protocol.
    """

    performance_deficit: object
    physical_feasibility_deficit: object
    metadata: object | None


@runtime_checkable
class _MeasureResponse(Protocol):
    """Store normalized performance-measure and physical-feasibility arrays.

    Expose performance and physical measure fields with optional metadata.
    Using required named fields allows mapping implementations to retain their own response
    classes. This compatibility by available fields is structural typing, described by a Protocol.
    """

    performance_measure: object
    physical_feasibility_measure: object
    metadata: object | None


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
