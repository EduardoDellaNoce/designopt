"""Protocols, solver types, and result records for point workflows.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from designopt.core.arrays import ImmutableArrayRecord
from designopt.point.methods.augmented_lagrangian import AugmentedLagrangianOptions
from designopt.point.methods.bayesian_optimization import BayesianOptions
from designopt.point.methods.covariance_matrix_adaptation import CovarianceMatrixAdaptationOptions
from designopt.point.methods.differential_evolution import DifferentialEvolutionOptions
from designopt.point.methods.gauss_newton import GaussNewtonOptions
from designopt.point.methods.genetic_algorithm import GeneticAlgorithmOptions
from designopt.point.methods.levenberg_marquardt import LevenbergMarquardtOptions
from designopt.point.methods.limited_memory_bfgs import LimitedMemoryBFGSOptions
from designopt.point.methods.method_of_moving_asymptotes import MmaOptions
from designopt.point.methods.modified_newton import ModifiedNewtonOptions
from designopt.point.methods.nelder_mead import NelderMeadOptions
from designopt.point.methods.pareto_search import (
    MultiobjectiveOptimizationResult,
    ParetoSearchOptions,
)
from designopt.point.methods.particle_swarm import ParticleSwarmOptions
from designopt.point.methods.pattern_search import PatternSearchOptions
from designopt.point.methods.sampling_optimization import SamplingOptions
from designopt.point.methods.sequential_linear_programming import SlpOptions
from designopt.point.methods.sequential_quadratic_programming import SqpOptions
from designopt.point.methods.trust_region import TrustRegionOptions
from designopt.point.options import LocalOptions
from designopt.point.problem import FloatArray
from designopt.point.results import OptimizationResult

type SolverOptions = (
    LocalOptions
    | ModifiedNewtonOptions
    | GeneticAlgorithmOptions
    | DifferentialEvolutionOptions
    | ParticleSwarmOptions
    | SamplingOptions
    | BayesianOptions
    | SlpOptions
    | SqpOptions
    | MmaOptions
    | PatternSearchOptions
    | ParetoSearchOptions
    | AugmentedLagrangianOptions
    | TrustRegionOptions
    | LimitedMemoryBFGSOptions
    | NelderMeadOptions
    | CovarianceMatrixAdaptationOptions
    | GaussNewtonOptions
    | LevenbergMarquardtOptions
    | Mapping[str, object]
)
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


@dataclass(frozen=True, slots=True)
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


@dataclass(frozen=True, slots=True)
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
