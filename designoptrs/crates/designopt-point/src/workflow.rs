//! Select scalar solvers, add workflow policies, and optimize quantities of bottom-up mappings.
//!
//! [`solve`] gives every native scalar solver of this crate one entry point and one result
//! envelope, [`SolveResult`]. A [`PointProblem`] holds the objective, optional constraints,
//! bounds, start rows, integer coordinates, and the total evaluation budget. [`SolverSelection`]
//! picks a [`PointSolver`] variant or a caller's [`CustomSolver`]. [`WorkflowOptions`] adds
//! optional policies around the solver: evaluation logs, best-feasible selection, a refinement
//! phase, feasible-start recovery, one returned-design tolerance, and a constraint back-off. The
//! mapped workflows ([`optimize_quantities_of_interest`] and its relatives) build such a problem
//! from a bottom-up mapping and solve it through the same entry point.
//!
//! # Budget
//!
//! One evaluation ledger covers every phase and every policy check, so the budget limits the
//! whole solve. Each native phase gets the smaller of its own row cap and the remaining rows, and
//! its rows are charged to the ledger. For explicit affine constraints, the workflow checks
//! starts, candidates and returned designs directly from the matrices. These checks use no
//! callback rows. Other constraint sources require a reservation before each policy query.
//! A denied reservation runs no callback. A denied final check leaves the
//! verdict unavailable; the denials that are errors are listed on [`solve`].
//!
//! # Qualification of returned designs
//!
//! A solver's stopping test certifies only the design where it stopped. A policy that returns
//! another design, a best-feasible candidate, therefore judges that design again and never
//! reports convergence for it. A verdict that the native solver did not give itself (the design
//! of a custom solver, of a two-phase solve, or of a tightened phase) is also judged again. The
//! native solvers keep their own result records and feasibility verdicts. The envelope copies the
//! shared fields of those records and keeps the native record in [`SolveResult::details`], so one
//! interface serves every solver without a loss of evidence.
//!
//! A *verified observation* is one design row and its residual record, kept when the latest
//! objective call and the latest constraint call had equal design rows. A result without its own
//! residual witness, such as a two-phase result, is judged under a finite budget by the verified
//! observations of its design when they all agree. Otherwise one constraint query
//! decides. The rule matches designs by their coordinates only. Equal coordinates with different
//! verdicts come only from a noisy or stateful model. Success does not certify a global optimum.
//!
//! # Mapped workflows
//!
//! A *bottom-up mapping* returns performance and physical-feasibility measures (or deficits) of
//! full design rows. Caller mappers turn these measures into objective columns and constraint
//! residuals. The mapped workflows build a free-coordinate problem from them, solve it, and
//! qualify the returned design against its raw response. A mapping can reject a design with a
//! `+inf` measure. The *rejection column*, one extra inequality, carries that signal to the solver
//! independently of the mapper choice, so a solver that ranks constraints sees every rejected
//! design as infeasible. [`QuantityMappers`] states the adapter rules. A response cache avoids
//! repeated mapping calls; it assumes a deterministic mapping.
//!
//! # Examples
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
pub(crate) use dispatch::{run_constrained, run_custom};
pub use logging::{ConstraintLog, ConstraintLogger, ObjectiveLog, ObjectiveLogger};
pub use mapping::{
    CombinedQuantityMapper, MappedOptimizationResult, MappedOptions, MappedParetoResult,
    ParetoQuantityOptions, PerformanceScoreOptions, PerformanceScorers, QuantityMapper,
    QuantityMappers, QuantityOptions, ResponseRecord, ResponseRetention,
    optimize_performance_score, optimize_quantities_of_interest,
    optimize_quantities_of_interest_pareto,
};
pub use policies::backed_off_bounds;
