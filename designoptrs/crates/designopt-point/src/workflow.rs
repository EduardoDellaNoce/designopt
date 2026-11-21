//! Select scalar solvers, add workflow policies, and optimize quantities of bottom-up mappings.

#![doc = include_str!("../WORKFLOWS.md")]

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
