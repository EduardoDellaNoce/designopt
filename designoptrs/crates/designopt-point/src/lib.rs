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
//!   [`trust_region`], [`truncated_newton`], [`spectral_projected_gradient`] and the step rules of [`line_search`].
//! - Residual fits and roots: [`least_squares`], [`trust_region_reflective`], [`dogbox`],
//!   [`linear_least_squares`], [`powell_hybrid`] and [`broyden`].
//! - Smooth terms with a proximal penalty: [`proximal_gradient`]. Sample averages: [`stochastic_gradient`].
//! - Nonsmooth or noisy objectives: [`pattern_search()`] (coordinate or mesh adaptive polls on a finite
//!   box), [`nelder_mead`], [`powell_conjugate_directions`], [`subplex`], [`implicit_filtering`]
//!   and the population methods of [`population`].
//! - Constraints: [`constrained`] for nonlinear constraints, and [`programming`] for linear and
//!   convex quadratic programs. See [`conic_program`] and [`conic_interior_point`] for cone constraints.
//! - Integer variables and global bounds include [`branch_and_bound`] for linear programs,
//!   [`nonlinear_branch_and_bound`] and [`outer_approximation`] for convex models,
//!   and [`spatial_branch_and_bound`] with curvature bounds from [`intervals`].
//! - Interpolation without derivatives: [`uobyqa`] and [`newuoa`] for unconstrained search,
//!   [`bobyqa`] for bounds, [`lincoa`] for affine rows, and [`cobyla`] for general constraints.
//!   See [`interpolation`] for the shared result.
//! - Grid refinement and local search with [`simplicial_homology_global_optimization`].
//! - Expensive objectives with [`bayesian`], [`radial_basis_optimization`],
//!   [`tree_parzen_estimator`], [`random_forest_optimization`] or [`multiobjective_bayesian_optimization`].
//! - Increasing resources with [`multi_fidelity`] and [`successive_halving`].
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
pub mod basin_hopping;
pub mod bayesian;
pub mod branch_and_bound;
pub mod conic_interior_point;
pub mod conic_program;
pub mod constrained;
pub use accounting::{
    EvaluationBudget, EvaluationBudgetExceeded, EvaluationLedger, EvaluationReservation,
};
pub use constrained::{
    cobyqa, feasible_directions, filter_sqp, generalized_reduced_gradient, gradient_projection,
    interior_point, reduced_hessian_sqp, trust_region_sqp,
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
mod exact_bounds;
pub mod factorization;
pub use factorization::{BunchKaufmanFactorization, bunch_kaufman, trust_region_secular_equation};
pub mod gradient_methods;
pub mod hypervolume;
pub mod intervals;
mod limited_memory_bfgs;
pub mod line_search;
pub mod merit;
pub mod multi_fidelity;
pub mod multiobjective;
pub mod multiobjective_bayesian_optimization;
pub mod multistart;
pub mod nelder_mead;
mod parzen;
pub mod pattern_search;
mod radial_basis;
pub mod radial_basis_optimization;
pub mod random_forest_optimization;
mod regression_forest;
mod results;
pub mod sequential_model;
pub mod simplicial_homology_global_optimization;
pub mod successive_halving;
pub mod trajectory;
pub mod tree_parzen_estimator;
pub mod trust_region;

pub mod benchmarks;
pub mod bobyqa;
pub mod broyden;
pub mod cobyla;
pub mod coefficients;
pub mod composite;
pub mod dividing_rectangles;
pub mod dogbox;
pub mod equations;
pub mod goal_attainment;
pub mod implicit_filtering;
pub mod interpolation;
mod interpolation_models;
pub mod least_squares;
pub mod lincoa;
pub mod linear_least_squares;
pub mod local_run;
pub mod newuoa;
pub mod nonlinear_branch_and_bound;
pub mod normal_boundary_intersection;
pub mod outer_approximation;
pub mod population;
pub mod powell_conjugate_directions;
pub mod powell_hybrid;
pub mod programming;
pub mod proximal_gradient;
mod quadratic_interpolation;
pub mod scalarization;
pub mod scalarized_pareto_front;
pub mod simulated_annealing;
pub mod spatial_branch_and_bound;
pub mod spectral_projected_gradient;
pub mod stochastic;
pub mod stochastic_gradient;
pub mod stogo;
pub mod subplex;
pub mod truncated_newton;
pub mod trust_region_reflective;
pub mod uobyqa;
pub mod workflow;

pub use composite::{
    CompositeProblem, ProximalError, ProximalOperator, ProximalResult, prox_box, prox_l1,
    prox_l2_ball, prox_nonnegative,
};
pub use equations::{EquationOptions, EquationProblem, EquationResult};
pub use evaluation::{Objective, RowBatchObjective};
pub use goal_attainment::{goal_attainment_problem, goal_outcomes, minimax_problem};
pub use limited_memory_bfgs::{
    Gradient, LimitedMemoryBfgsOptions, ObjectiveGradient, limited_memory_bfgs,
    limited_memory_bfgs_with_constraints,
};
pub use local_run::LocalRunRecord;
pub use merit::{
    EvaluationOptions, ObjectiveEvaluation, ObjectiveEvaluationBatch, ObjectiveEvaluator,
};
pub use multi_fidelity::{MultiFidelityCounts, MultiFidelityProblem};
pub use normal_boundary_intersection::normal_boundary_intersection_problem;
pub use pattern_search::{
    ConstrainedPatternSearchIteration, ConstrainedPatternSearchOptions,
    ConstrainedPatternSearchProgressCallback, ConstrainedPatternSearchResult,
    ConstrainedPollEvaluation, PatternSearchConstraintHandling, PatternSearchIteration,
    PatternSearchOptions, PatternSearchPoll, PatternSearchProgressCallback, PatternSearchResult,
    PollEvaluation, pattern_search, pattern_search_with_constraints,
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
pub use stochastic::StochasticProblem;
