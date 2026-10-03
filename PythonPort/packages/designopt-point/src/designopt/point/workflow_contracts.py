"""Protocols, solver types, and result records for point workflows.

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

# Bundled registrations validate their own option dataclass. Custom callables
# may accept any caller-owned options without a closed union of every backend.
type SolverOptions = object
type SolverResult = OptimizationResult | MultiobjectiveOptimizationResult
type SolverFunction = Callable[..., SolverResult]
type SolverCallStyle = Literal["auto", "problem", "unconstrained", "constrained", "custom"]


class ResponseMapping(Protocol):
    """Bottom-up mapping interface used by the mapped-design workflow."""

    def response(self, samples: FloatArray) -> object:
        """Return performance, physical feasibility, and optional metadata.

        Parameters
        ----------
        samples : FloatArray
            Sample-major design points or recorded evaluations.

        Returns
        -------
        object
            One-, two- or three-item ``(performance[, physical_feasibility,
            metadata])`` response, or an object exposing equivalent
            measure/deficit fields, including core ``MappingResult``. Absent
            channels are ``None`` and become aligned zero-column matrices at
            the point consumer. Objectives or constraints decide whether they
            need a nonempty channel.

        """


class DeficitEvaluator(Protocol):
    """Design-evaluator interface used by performance-score optimization."""

    def evaluate(self, samples: FloatArray) -> object:
        """Return an object or tuple containing performance and physical deficits.

        Parameters
        ----------
        samples : FloatArray
            Sample-major design points or recorded evaluations.

        Returns
        -------
        object
            Deficit response exposing performance and physical-feasibility
            arrays with one row per input sample, plus optional metadata.

        """


@runtime_checkable
class _DeficitResponse(Protocol):
    """Store normalized performance-deficit and physical-feasibility arrays."""

    performance_deficit: object
    physical_feasibility_deficit: object
    metadata: object | None


@runtime_checkable
class _MeasureResponse(Protocol):
    """Store normalized performance-measure and physical-feasibility arrays."""

    performance_measure: object
    physical_feasibility_measure: object
    metadata: object | None


@dataclass(frozen=True, slots=True, eq=False)
class ResponseRecord(ImmutableArrayRecord):
    """One mapped design evaluation retained by a high-level workflow.

    Attributes
    ----------
    designs : FloatArray
        Stored designs.
    performance : FloatArray
        Stored performance.
    physical_feasibility : FloatArray
        Stored physical feasibility.
    metadata : object | None
        Stored metadata.
    """

    designs: FloatArray
    performance: FloatArray
    physical_feasibility: FloatArray
    metadata: object | None = None


@dataclass(frozen=True, slots=True, eq=False)
class MappedOptimizationResult(ImmutableArrayRecord):
    """Optimization result plus reconstructed design and mapping history.

    Attributes
    ----------
    design : FloatArray
        Stored design.
    objective : float
        Objective callback or evaluated objective data.
    optimization : OptimizationResult
        Stored optimization.
    evaluations : tuple[ResponseRecord, ...]
        Stored evaluations.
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
