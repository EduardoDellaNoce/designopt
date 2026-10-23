//! Native point optimization with explicit numerical result evidence.
//!
//! Minimize a finite scalar over finite box bounds with projected limited-memory
//! Broyden-Fletcher-Goldfarb-Shanno (BFGS) steps. Objectives can hold mutable state.
//! The implementation needs neither Python nor a dense inverse Hessian.
//! Adaptive coordinate pattern search also supports finite nonsmooth objectives.
//! See the component README for the callback contract and numerical limits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod constrained;
pub mod differentiation;
mod evaluation;
pub mod gradient_methods;
mod limited_memory_bfgs;
pub mod line_search;
pub mod nelder_mead;
mod pattern_search;
mod results;
pub mod trust_region;

pub mod benchmarks;
pub mod coefficients;
pub mod least_squares;
pub mod population;
pub mod programming;
pub mod scalarization;

pub use evaluation::Objective;
pub use limited_memory_bfgs::{
    Gradient, LimitedMemoryBfgsOptions, ObjectiveGradient, limited_memory_bfgs,
};
pub use pattern_search::{
    ConstrainedPatternSearchIteration, ConstrainedPatternSearchOptions,
    ConstrainedPatternSearchProgressCallback, ConstrainedPatternSearchResult,
    ConstrainedPollEvaluation, PatternSearchIteration, PatternSearchOptions,
    PatternSearchProgressCallback, PatternSearchResult, PollEvaluation, pattern_search,
    pattern_search_with_constraints,
};
pub use results::{
    CurvaturePair, EvaluationCounts, LimitedMemoryBfgsIteration, LineSearchIteration,
    LineSearchResult, OptimizationResult, OptimizationStatus, ProgressCallback,
};
pub use scalarization::{
    Aggregation, ObjectiveBaseTerms, ScalarizationOptions, ScalarizationResult,
    objective_base_terms, scalarize, scalarize_linear, scalarize_quadratic, scalarize_worst_case,
    select_objective_terms,
};
