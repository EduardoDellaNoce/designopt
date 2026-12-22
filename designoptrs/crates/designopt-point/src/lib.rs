//! Point optimization: methods that search for one best design, with explicit numerical evidence.
//!
//! A point solver minimizes a scalar objective inside design bounds ([`PointBounds`]). The bounds
//! can be infinite on the outward side, but every design sent to the objective is finite. The
//! [`Objective`] trait states the callback contract; an objective can hold mutable state. Every
//! solver result reports its stop status, its callback counts, and the evidence of its stopping
//! decision. Most solvers use [`OptimizationStatus`]; the population methods of [`population`]
//! have their own stop enums. Each solver states its numerical limits.
//!
//! The methods, by topic:
//!
//! - Smooth objectives: [`limited_memory_bfgs`] (projected limited-memory
//!   Broyden-Fletcher-Goldfarb-Shanno, which avoids a dense inverse Hessian), [`gradient_methods`],
//!   [`trust_region`], [`least_squares`], and the step rules of [`line_search`].
//! - Nonsmooth or noisy objectives: [`pattern_search`] (adaptive coordinate polls on a finite
//!   box), [`nelder_mead`], and the population methods of [`population`].
//! - Constraints: [`constrained`] for nonlinear constraints, and [`programming`] for linear and
//!   convex quadratic programs.
//! - Expensive objectives: [`bayesian`].
//! - Several objectives: [`scalarization`], [`multiobjective`] and [`hypervolume`].
//! - Solver selection and mapped problems: [`workflow`].
//! - Support: [`accounting`] (one row budget for all callbacks), [`differentiation`], [`merit`],
//!   [`coefficients`], [`factorization`], [`benchmarks`], and [`trajectory`].
//!
//! The example `bounded_quadratic` shows a complete bounded solve with progress output. Run it
//! from the `designoptrs` folder with `cargo run -p designopt-point --example bounded_quadratic`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod accounting;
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
    DEFAULT_HESSIAN_STEP, FirstDerivativeStencil, HessianDifferences, HessianVectorDifference,
    HessianVectorFunction, damped_bfgs_hessian_update, finite_difference_gradient_and_hessian,
    hessian_vector_product,
};
mod evaluation;
pub mod factorization;
pub use factorization::{BunchKaufmanFactorization, bunch_kaufman, trust_region_secular_equation};
pub mod gradient_methods;
pub mod hypervolume;
mod limited_memory_bfgs;
pub mod line_search;
pub mod merit;
pub mod multiobjective;
pub mod nelder_mead;
mod pattern_search;
mod results;
pub mod trajectory;
pub mod trust_region;

pub mod benchmarks;
pub mod coefficients;
pub mod least_squares;
pub mod population;
pub mod programming;
pub mod scalarization;
pub mod workflow;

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
