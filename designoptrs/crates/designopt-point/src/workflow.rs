//! Select scalar solvers, add workflow policies, and optimize quantities of bottom-up mappings.
//!
//! Behavior: [`solve`] gives every native scalar solver of this crate one entry point and one
//! result envelope, [`SolveResult`]. A [`PointProblem`] holds the objective, optional constraints,
//! bounds, start rows, integer coordinates, and the total evaluation budget. [`SolverSelection`]
//! picks a [`PointSolver`] variant or a caller's [`CustomSolver`]. [`WorkflowOptions`] adds
//! optional policies around the solver: evaluation logs, best-feasible selection, a refinement
//! phase, feasible-start recovery, one returned-design tolerance, and a constraint back-off. The
//! mapped workflows ([`optimize_quantities_of_interest`] and its relatives) build such a problem
//! from a bottom-up mapping and solve it through the same entry point.
//!
//! Theory: one evaluation ledger covers every phase and every policy check, so the budget limits
//! the whole solve. A solver's stopping test certifies only the design where it stopped, so a
//! policy that returns another design re-qualifies it and never reports convergence for it. The
//! names of the solvers and options are those of DesignOptPy `solve`. Success does not certify a
//! global optimum.
//!
//! ```rust
//! use designopt_core::Result;
//! use designopt_point::PointBounds;
//! use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
//! use designopt_point::workflow::{PointProblem, PointSolver, SolverSelection, WorkflowOptions, solve};
//! use ndarray::{ArrayView1, array};
//!
//! fn main() -> Result<()> {
//!     // Minimize (x0 - 1)^2 + (x1 - 2)^2 subject to x0 + x1 - 2 <= 0.
//!     let mut objective =
//!         |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2)) };
//!     let mut residuals =
//!         |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 2.0], array![]);
//!     let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
//!     let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
//!     let mut problem = PointProblem::new(&mut objective, bounds, array![0.0, 0.0].view());
//!     problem.constraints = Some(&mut constraints);
//!     let solver = PointSolver::default();
//!     let result = solve(&mut problem, SolverSelection::Native(&solver), &WorkflowOptions::default())?;
//!     assert!(result.success && result.feasible == Some(true));
//!     assert!((result.point[0] - 0.5).abs() < 1e-5 && (result.point[1] - 1.5).abs() < 1e-5);
//!     Ok(())
//! }
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod dispatch;
mod logging;
mod mapping;
mod policies;

pub use dispatch::{
    BayesianSolver, CustomSolver, GradientSolver, ParetoSolver, PointProblem, PointSolver,
    PopulationSolver, ReturnedPhase, SamplingSolver, SolveResult, SolverDetails, SolverSelection,
    WorkflowOptions, solve,
};
pub use logging::{ConstraintLog, ConstraintLogger, ObjectiveLog, ObjectiveLogger};
pub use mapping::{
    CombinedQuantityMapper, MappedOptimizationResult, MappedOptions, MappedParetoResult,
    ParetoQuantityOptions, PerformanceScoreOptions, PerformanceScorers, QuantityMapper,
    QuantityMappers, QuantityOptions, ResponseRecord, ResponseRetention,
    optimize_performance_score, optimize_quantities_of_interest,
    optimize_quantities_of_interest_pareto,
};
pub use policies::backed_off_bounds;
