//! Native point optimization with explicit numerical result evidence.
//!
//! Smooth methods accept finite intervals and outward infinite bounds through `PointBounds`.
//! Evaluated designs remain finite. Objectives can hold mutable state.
//! Projected limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) avoids a dense inverse Hessian.
//! Adaptive coordinate pattern search uses finite boxes for nonsmooth objectives.
//! The [`Objective`] trait states the callback contract. Each solver states its numerical limits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod accounting;
// Gaussian-process Bayesian optimization of expensive objectives with actual constraint evidence.
pub mod bayesian;
pub mod constrained;
pub use accounting::{
    EvaluationBudget, EvaluationBudgetExceeded, EvaluationLedger, EvaluationReservation,
};
mod bounds;
pub use bounds::PointBounds;
pub mod differentiation;
pub use differentiation::{
    BfgsUpdateRecord, CoordinateControl, DEFAULT_FORWARD_GRADIENT_STEP, DEFAULT_GRADIENT_STEP,
    DEFAULT_HESSIAN_STEP, FirstDerivativeStencil, HessianDifferences, damped_bfgs_hessian_update,
    finite_difference_gradient_and_hessian,
};
mod evaluation;
pub mod gradient_methods;
pub mod hypervolume;
mod limited_memory_bfgs;
pub mod line_search;
pub mod merit; // Merit policies and the objective evaluator.
pub mod nelder_mead;
mod pattern_search;
mod results;
// Plain trajectories and retained gradients for result figures.
pub mod trajectory;
pub mod trust_region;

pub mod benchmarks;
pub mod coefficients;
pub mod least_squares;
pub mod population;
pub mod programming;
pub mod scalarization;
pub mod workflow; // Solver selection, workflow policies, and mapped workflows.

pub use evaluation::{Objective, RowBatchObjective};
pub use limited_memory_bfgs::{
    Gradient, LimitedMemoryBfgsOptions, ObjectiveGradient, limited_memory_bfgs,
    limited_memory_bfgs_with_constraints,
};
pub use merit::{
    EvaluationOptions, ObjectiveEvaluation, ObjectiveEvaluationBatch, ObjectiveEvaluator,
};
pub use pattern_search::{
    ConstrainedPatternSearchIteration, ConstrainedPatternSearchOptions,
    ConstrainedPatternSearchProgressCallback, ConstrainedPatternSearchResult,
    ConstrainedPollEvaluation, PatternSearchIteration, PatternSearchOptions,
    PatternSearchProgressCallback, PatternSearchResult, PollEvaluation, pattern_search,
    pattern_search_with_constraints,
};
pub use results::{
    ConvergenceState, CurvaturePair, EvaluationCounts, LimitedMemoryBfgsIteration,
    LineSearchIteration, LineSearchResult, ObservationWitness, OptimizationResult,
    OptimizationStatus, ProgressCallback, QualificationEvidence, ResultQualification,
    observed_feasibility, qualify_result,
};
pub use scalarization::{
    Aggregation, ObjectiveBaseTerms, ScalarizationOptions, ScalarizationResult,
    objective_base_terms, scalarize, scalarize_linear, scalarize_quadratic, scalarize_worst_case,
    select_objective_terms,
};
