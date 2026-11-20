//! Protect the solver dispatch and the workflow policies of `workflow::solve`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, SequentialOptions,
};
use designopt_point::population::{BruteForceOptions, ParticleSwarmOptions};
use designopt_point::workflow::{
    PointProblem, PointSolver, PopulationSolver, ReturnedPhase, SamplingSolver, SolveResult,
    SolverDetails, SolverSelection, WorkflowOptions, solve,
};
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, array};

/// Minimize `(x - 0.2)^2` on `[0, 1]` with a search solver and a refinement solver.
fn two_phase(search: &PointSolver, refinement: PointSolver) -> SolveResult {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 0.2).powi(2)) };
    let bounds = PointBounds::new(array![0.0], array![1.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
    let workflow = WorkflowOptions {
        refinement: Some(refinement),
        ..Default::default()
    };
    solve(&mut problem, SolverSelection::Native(search), &workflow).unwrap()
}

/// Return a sampling solver that evaluates only the given rows.
fn sampling(points: Array2<f64>) -> PointSolver {
    PointSolver::Sampling(SamplingSolver {
        points: Some(points),
        ..Default::default()
    })
}

/// A refinement that ends at a cheaper qualified design is returned, and both phases stay.
///
/// The search samples `x = 0.9` (cost `0.49`); SQP refines to `x = 0.2` (cost 0).
/// Regression: an improving refinement discarded, or counts that miss a phase.
#[test]
fn refinement_returns_a_qualified_cheaper_design() {
    let result = two_phase(&sampling(array![[0.9]]), PointSolver::default());
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Refinement));
    assert!(
        (result.point[0] - 0.2).abs() <= 1e-5,
        "point {}",
        result.point[0]
    );
    let search = result.search_result.as_ref().unwrap();
    let refinement = result.refinement_result.as_ref().unwrap();
    assert_eq!(
        result.counts.objective,
        search.counts.objective + refinement.counts.objective
    );
    assert_eq!(search.counts.objective, 1);
    assert_eq!(result.initial_point, search.initial_point);
    assert!(matches!(result.details, SolverDetails::Sequential));
    assert_eq!(result.feasible, Some(true));
}

/// A costlier refinement does not replace a qualified search design.
///
/// The search samples `x = 0.2` (cost 0); the refinement samples `x = 1.0` (cost `0.64`).
/// Regression: a costlier refinement wins.
#[test]
fn refinement_keeps_a_better_search_design() {
    let result = two_phase(&sampling(array![[0.2]]), sampling(array![[1.0]]));
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Search));
    assert_eq!(result.point[0], 0.2);
    assert_eq!(result.objective_value, Some(0.0));
}

/// Best-feasible selection replaces an infeasible final design by a feasible earlier design.
///
/// A custom solver returns `x = 1` (objective `-1`), which violates `x^2 - 0.25 <= 0`, and its
/// start `x = 0` (objective 0). Regression: an infeasible final design hides a feasible start, or a
/// replacement claims convergence.
#[test]
fn best_feasible_selection_replaces_an_infeasible_final_design() {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(-x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] * x[0] - 0.25], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let bounds = PointBounds::new(array![-2.0], array![2.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
    problem.constraints = Some(&mut constraints);
    let mut custom = |_: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        let mut result = SolveResult::new(array![1.0], SolverDetails::Custom);
        result.objective_value = Some(-1.0);
        result.status = OptimizationStatus::Converged;
        result.solver_status = OptimizationStatus::Converged;
        result.success = true;
        result.initial_point = array![0.0];
        result.initial_objective_value = Some(0.0);
        Ok(result)
    };
    let workflow = WorkflowOptions {
        return_best_feasible: true,
        ..Default::default()
    };
    let result = solve(
        &mut problem,
        SolverSelection::Custom(&mut custom),
        &workflow,
    )
    .unwrap();
    assert_eq!(result.point, array![0.0]);
    assert_eq!(result.objective_value, Some(0.0));
    assert_eq!(result.status, OptimizationStatus::BestFeasibleSelected);
    assert_eq!(result.solver_status, OptimizationStatus::Converged);
    assert!(!result.success);
    assert_eq!(result.feasible, Some(true));
}

/// Logging records every call and changes neither the design nor the counts.
///
/// SQP minimizes `(x0 - 1)^2 + (x2 - 2)^2` subject to `x0 + x2 - 2 <= 0` with and without
/// `log_evaluations`. Regression: logging changes the run, or the log misses objective rows.
#[test]
fn evaluation_logging_leaves_the_design_and_counts_unchanged() {
    let run = |log_evaluations: bool| -> SolveResult {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            Ok((x[0] - 1.0).powi(2) + (x[1] - 2.0).powi(2))
        };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 2.0], array![]);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None).unwrap();
        let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0]).unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.0, 0.0].view());
        problem.constraints = Some(&mut constraints);
        let workflow = WorkflowOptions {
            log_evaluations,
            ..Default::default()
        };
        let solver = PointSolver::Sqp(SequentialOptions::default());
        solve(&mut problem, SolverSelection::Native(&solver), &workflow).unwrap()
    };
    let plain = run(false);
    let logged = run(true);
    assert_eq!(plain.point, logged.point);
    assert_eq!(plain.objective_value, logged.objective_value);
    assert_eq!(plain.counts, logged.counts);
    assert!(plain.objective_log.is_none());
    let objective_log = logged.objective_log.as_ref().unwrap();
    assert_eq!(objective_log.number_of_evaluations, logged.counts.objective);
    let constraint_log = logged.constraint_log.as_ref().unwrap();
    assert_eq!(
        constraint_log.number_of_evaluations,
        logged.counts.constraints
    );
    assert!((plain.point[0] - 0.5).abs() <= 1e-5 && (plain.point[1] - 1.5).abs() <= 1e-5);
}

/// A two-phase solve qualifies its returned design once more after the phase selection.
///
/// Both phases sample one design that meets the objective threshold 1. The constraint returns
/// `-1` for its first two calls and `+1` afterwards, as a noisy or stateful model can. Both phase
/// checks pass, and the refinement design `x = 0.6` is returned; the final query (the third call)
/// then fails it. Regression: the phase verdict is reported as the final verdict, so a design that
/// the final check rejects keeps `success` and `feasible == Some(true)`.
#[test]
fn two_phase_result_is_qualified_again_after_the_phase_selection() {
    let calls = Cell::new(0_usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals = |_: ArrayView1<'_, f64>| {
        calls.set(calls.get() + 1);
        let value = if calls.get() <= 2 { -1.0 } else { 1.0 };
        ConstraintResiduals::new(array![value], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.0].view());
    problem.constraints = Some(&mut constraints);
    let threshold = |points: Array2<f64>| {
        PointSolver::Sampling(SamplingSolver {
            options: BruteForceOptions {
                objective_threshold: Some(1.0),
                ..Default::default()
            },
            points: Some(points),
            ..Default::default()
        })
    };
    let workflow = WorkflowOptions {
        refinement: Some(threshold(array![[0.6]])),
        ..Default::default()
    };
    let search = threshold(array![[1.0]]);
    let result = solve(&mut problem, SolverSelection::Native(&search), &workflow).unwrap();
    drop(problem);
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Refinement));
    let refinement = result.refinement_result.as_ref().unwrap();
    assert_eq!(refinement.feasible, Some(true));
    assert!(refinement.success);
    assert_eq!(result.point, array![0.6]);
    assert_eq!(result.feasible, Some(false));
    assert!(!result.success);
    assert_eq!(result.status, OptimizationStatus::ObjectiveThreshold);
    assert_eq!(calls.get(), 3);
    assert_eq!(result.counts.constraints, 3);
}

/// A budget denial of the best-feasible candidate batch is an error, not a budget-stop result.
///
/// A custom solver returns `x = 1` (objective `-1`) from the start `x = 0` without a callback.
/// The selection needs both candidates checked against `x - 0.5 <= 0`, but the budget admits one
/// row. Regression: the denied selection batch returns `Ok` with `MaxEvaluations`, which differs
/// from the DesignOptPy `EvaluationBudgetExceededError`.
#[test]
fn denied_best_feasible_batch_is_a_budget_error() {
    let calls = Cell::new(0_usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(-x[0]) };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        calls.set(calls.get() + 1);
        ConstraintResiduals::new(array![x[0] - 0.5], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
    problem.constraints = Some(&mut constraints);
    problem.evaluation_budget = EvaluationBudget { total: Some(1) };
    let mut custom = |_: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        let mut result = SolveResult::new(array![1.0], SolverDetails::Custom);
        result.objective_value = Some(-1.0);
        result.status = OptimizationStatus::Converged;
        result.solver_status = OptimizationStatus::Converged;
        result.success = true;
        result.initial_point = array![0.0];
        result.initial_objective_value = Some(0.0);
        Ok(result)
    };
    let workflow = WorkflowOptions {
        return_best_feasible: true,
        ..Default::default()
    };
    let error = solve(
        &mut problem,
        SolverSelection::Custom(&mut custom),
        &workflow,
    )
    .unwrap_err();
    drop(problem);
    assert!(
        matches!(&error, DesignOptError::Evaluation(message) if message.contains("evaluation budget denied")),
        "error {error}"
    );
    assert_eq!(calls.get(), 0);
}

/// Invalid refinement options fail before the search phase calls the model.
///
/// The search samples one design; the particle-swarm refinement has a negative inertia.
/// Regression: the search phase runs its callbacks before the refinement options are checked.
#[test]
fn invalid_refinement_options_fail_before_any_callback() {
    let calls = Cell::new(0_usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(x[0])
    };
    let bounds = PointBounds::new(array![0.0], array![1.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
    let workflow = WorkflowOptions {
        refinement: Some(PointSolver::ParticleSwarm(PopulationSolver {
            options: ParticleSwarmOptions {
                inertia: -1.0,
                ..Default::default()
            },
            ..Default::default()
        })),
        ..Default::default()
    };
    let error = solve(
        &mut problem,
        SolverSelection::Native(&sampling(array![[0.5]])),
        &workflow,
    )
    .unwrap_err();
    drop(problem);
    assert!(
        matches!(error, DesignOptError::InvalidInput(_)),
        "error {error}"
    );
    assert_eq!(calls.get(), 0);
}
