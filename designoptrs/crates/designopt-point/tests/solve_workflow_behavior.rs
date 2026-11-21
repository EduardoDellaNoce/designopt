//! Protect the solver dispatch and the workflow policies of `workflow::solve`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, FeasibleStartOptions, NonlinearConstraints,
    SequentialOptions,
};
use designopt_point::population::{
    BruteForceOptions, ConstraintSelection, GeneticAlgorithmOptions, InfeasibleObjectiveEvaluation,
    ParticleSwarmOptions, PopulationFeasibilityOptions,
};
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
/// The search samples one design. Each refinement holds one option value that its solver always
/// rejects: a negative particle-swarm inertia, the scalar genetic-algorithm reuse switch, an
/// objective skip at infeasible designs for the genetic algorithm and for CMA-ES (their domain
/// forms rank finite objectives), and a sampling refinement whose one start row exceeds
/// `max_evaluations == 0`. Regression: the search phase runs its callbacks before the refinement
/// options are checked, because `validate` accepts the values that only the domain form rejects.
#[test]
fn invalid_refinement_options_fail_before_any_callback() {
    let skip = PopulationFeasibilityOptions {
        infeasible_objective: InfeasibleObjectiveEvaluation::Skip,
        ..Default::default()
    };
    let refinements = [
        (
            "particle-swarm inertia",
            PointSolver::ParticleSwarm(PopulationSolver {
                options: ParticleSwarmOptions {
                    inertia: -1.0,
                    ..Default::default()
                },
                ..Default::default()
            }),
        ),
        (
            "genetic-algorithm reuse",
            PointSolver::GeneticAlgorithm(PopulationSolver {
                options: GeneticAlgorithmOptions {
                    reuse_equal_designs: true,
                    ..Default::default()
                },
                ..Default::default()
            }),
        ),
        (
            "genetic-algorithm skip",
            PointSolver::GeneticAlgorithm(PopulationSolver {
                feasibility: skip.clone(),
                ..Default::default()
            }),
        ),
        (
            "CMA-ES skip",
            PointSolver::CovarianceMatrixAdaptation(PopulationSolver {
                feasibility: skip.clone(),
                ..Default::default()
            }),
        ),
        (
            "sampling without evaluations",
            PointSolver::Sampling(SamplingSolver {
                options: BruteForceOptions {
                    max_evaluations: 0,
                    ..Default::default()
                },
                ..Default::default()
            }),
        ),
    ];
    let mut failures = Vec::new();
    for (case, refinement) in refinements {
        let calls = Cell::new(0_usize);
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            calls.set(calls.get() + 1);
            Ok(x[0])
        };
        let bounds = PointBounds::new(array![0.0], array![1.0]).unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
        let workflow = WorkflowOptions {
            refinement: Some(refinement),
            ..Default::default()
        };
        let outcome = solve(
            &mut problem,
            SolverSelection::Native(&sampling(array![[0.5]])),
            &workflow,
        );
        drop(problem);
        let rejected = matches!(outcome, Err(DesignOptError::InvalidInput(_)));
        if !rejected || calls.get() != 0 {
            failures.push(format!(
                "{case}: InvalidInput {rejected}, objective calls {}",
                calls.get()
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// A refinement constraint selection that the domain solver always rejects fails before any callback.
///
/// The search samples one design. Each refinement holds a constraint selection that its domain form
/// rejects before its own first callback: scalar-merit selection for direct sampling, which ranks
/// feasible first only, and scalar-merit selection together with an objective skip at infeasible
/// designs for differential evolution and particle swarm, because scalar-merit ranking reads every
/// objective. The error keeps the message of the domain form, which names `constraint_selection`.
/// Regression: the workflow check accepts these combinations, so the search phase calls the model
/// before the refinement phase rejects them.
#[test]
fn rejected_refinement_constraint_selection_fails_before_any_callback() {
    let scalar_merit = PopulationFeasibilityOptions {
        constraint_selection: ConstraintSelection::ScalarMerit,
        ..Default::default()
    };
    let scalar_merit_skip = PopulationFeasibilityOptions {
        infeasible_objective: InfeasibleObjectiveEvaluation::Skip,
        ..scalar_merit.clone()
    };
    let refinements = [
        (
            "sampling scalar-merit",
            PointSolver::Sampling(SamplingSolver {
                feasibility: scalar_merit,
                ..Default::default()
            }),
        ),
        (
            "differential-evolution scalar-merit skip",
            PointSolver::DifferentialEvolution(PopulationSolver {
                feasibility: scalar_merit_skip.clone(),
                ..Default::default()
            }),
        ),
        (
            "particle-swarm scalar-merit skip",
            PointSolver::ParticleSwarm(PopulationSolver {
                feasibility: scalar_merit_skip,
                ..Default::default()
            }),
        ),
    ];
    let mut failures = Vec::new();
    for (case, refinement) in refinements {
        let calls = Cell::new(0_usize);
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            calls.set(calls.get() + 1);
            Ok(x[0])
        };
        let bounds = PointBounds::new(array![0.0], array![1.0]).unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
        let workflow = WorkflowOptions {
            refinement: Some(refinement),
            ..Default::default()
        };
        let outcome = solve(
            &mut problem,
            SolverSelection::Native(&sampling(array![[0.5]])),
            &workflow,
        );
        drop(problem);
        let rejected = matches!(
            &outcome,
            Err(DesignOptError::InvalidInput(message)) if message.contains("constraint_selection")
        );
        if !rejected || calls.get() != 0 {
            failures.push(format!(
                "{case}: domain InvalidInput {rejected}, objective calls {}",
                calls.get()
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Run two sampling phases at `x = 1` with the objective threshold 1 and a budget of `total` rows.
///
/// The objective is `x` on `[0, 2]`. The constraint returns `-1` for its first `feasible_calls`
/// calls and `+1` afterwards, as a noisy or stateful model can. Output: the result and the number
/// of constraint calls. The test helper protects no regression of its own.
fn threshold_phases_at_one(total: usize, feasible_calls: usize) -> (SolveResult, usize) {
    let calls = Cell::new(0_usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals = |_: ArrayView1<'_, f64>| {
        calls.set(calls.get() + 1);
        let value = if calls.get() <= feasible_calls {
            -1.0
        } else {
            1.0
        };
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
    problem.evaluation_budget = EvaluationBudget { total: Some(total) };
    let phase = PointSolver::Sampling(SamplingSolver {
        options: BruteForceOptions {
            objective_threshold: Some(1.0),
            ..Default::default()
        },
        points: Some(array![[1.0]]),
        ..Default::default()
    });
    let workflow = WorkflowOptions {
        refinement: Some(phase.clone()),
        ..Default::default()
    };
    let result = solve(&mut problem, SolverSelection::Native(&phase), &workflow).unwrap();
    drop(problem);
    (result, calls.get())
}

/// Under a finite budget, disagreeing observations of the returned design require a counted check.
///
/// Both phases observe `x = 1`; the search sees the residual `-1` and the refinement `+1`. The
/// search design is returned. Its observations disagree, so one counted query (the third call)
/// decides, as DesignOptPy does. Regression: the witness of the returned phase decides alone, so
/// the result keeps `success` and `feasible == Some(true)` after two constraint calls.
#[test]
fn disagreeing_observations_of_the_returned_design_need_a_counted_check() {
    let (result, calls) = threshold_phases_at_one(6, 1);
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Search));
    assert_eq!(result.search_result.as_ref().unwrap().feasible, Some(true));
    assert_eq!(
        result.refinement_result.as_ref().unwrap().feasible,
        Some(false)
    );
    assert_eq!(result.feasible, Some(false));
    assert!(!result.success);
    assert_eq!(result.status, OptimizationStatus::ObjectiveThreshold);
    assert_eq!(calls, 3);
    assert_eq!((result.counts.objective, result.counts.constraints), (2, 3));
}

/// Under a finite budget, agreeing observations of the returned design decide without a query.
///
/// Both phases observe the residual `-1` at `x = 1`, and the budget admits exactly their four rows.
/// Regression: the final check queries the design again, so the denied query turns the result into
/// `MaxEvaluations` with `feasible == None`.
#[test]
fn agreeing_observations_qualify_the_returned_design_without_a_query() {
    let (result, calls) = threshold_phases_at_one(4, usize::MAX);
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Refinement));
    assert_eq!(result.feasible, Some(true));
    assert!(result.success);
    assert_eq!(result.status, OptimizationStatus::ObjectiveThreshold);
    assert_eq!(calls, 2);
    assert_eq!((result.counts.objective, result.counts.constraints), (2, 2));
}

/// Feasible-start recovery moves an infeasible start before the solver, and a feasible start stays.
///
/// SQP minimizes `x` subject to `0.5 - x <= 0` on `[0, 2]` with `random_restarts = 0`. From
/// `x = 0` the start check fails, recovery reaches feasibility, and SQP starts from the recovered
/// design and ends at `0.5` (tolerance `1e-5`); the constraint rows of the phase include the
/// recovery rows and more. From `x = 1.5` the start check passes, so no recovery runs.
/// Regression: the recovery is skipped, runs at a feasible start, or its rows are not counted.
#[test]
fn feasible_start_recovers_an_infeasible_start_before_the_solver() {
    for start in [0.0, 1.5] {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.5 - x[0]], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
        )
        .unwrap();
        let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![start].view());
        problem.constraints = Some(&mut constraints);
        let workflow = WorkflowOptions {
            feasible_start: Some(FeasibleStartOptions {
                random_restarts: 0,
                ..Default::default()
            }),
            ..Default::default()
        };
        let solver = PointSolver::default();
        let result = solve(&mut problem, SolverSelection::Native(&solver), &workflow).unwrap();
        assert!(
            (result.point[0] - 0.5).abs() <= 1e-5,
            "start {start}: point {}",
            result.point[0]
        );
        if start == 0.0 {
            let recovery = result.feasibility_result.as_ref().expect("recovery ran");
            assert_eq!(recovery.feasible, Some(true));
            assert_eq!(result.initial_point, recovery.point);
            assert!(result.counts.constraints > recovery.counts.constraints);
        } else {
            assert!(result.feasibility_result.is_none());
            assert_eq!(result.initial_point, array![1.5]);
        }
    }
}

/// The native limits of feasible-start recovery fail before any callback.
///
/// Integer coordinates (with differential evolution, which accepts them) and an infinite bound
/// (with SQP, which accepts it) each return the documented `InvalidInput` text with zero callback
/// calls. Regression: a native limit fails late or silently.
#[test]
fn feasible_start_rejects_integer_variables_and_infinite_bounds() {
    let cases = [
        (
            PointBounds::new(array![0.0], array![2.0]).unwrap(),
            vec![0],
            PointSolver::DifferentialEvolution(PopulationSolver::default()),
            "feasible_start requires a problem without integer_variables",
        ),
        (
            PointBounds::new(array![0.0], array![f64::INFINITY]).unwrap(),
            Vec::new(),
            PointSolver::default(),
            "feasible_start requires finite bounds",
        ),
    ];
    for (bounds, integers, solver, message) in cases {
        let calls = Cell::new(0_usize);
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            calls.set(calls.get() + 1);
            Ok(x[0])
        };
        let mut residuals = |x: ArrayView1<'_, f64>| {
            calls.set(calls.get() + 1);
            ConstraintResiduals::new(array![0.5 - x[0]], array![])
        };
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
        )
        .unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![1.0].view());
        problem.constraints = Some(&mut constraints);
        problem.integer_variables = integers;
        let workflow = WorkflowOptions {
            feasible_start: Some(FeasibleStartOptions::default()),
            ..Default::default()
        };
        let error = solve(&mut problem, SolverSelection::Native(&solver), &workflow).unwrap_err();
        drop(problem);
        assert_eq!(error, DesignOptError::InvalidInput(message.into()));
        assert_eq!(calls.get(), 0);
    }
}

/// Minimize `x` subject to `0.5 - x <= 0` (tolerance `1e-6`) on `[0, 1]` from `x = 1` with a
/// native search, an optional refinement, and an optional returned-design tolerance. The test
/// helper protects no regression of its own.
fn lower_limit_solve(
    search: &PointSolver,
    refinement: Option<PointSolver>,
    tolerance: Option<f64>,
) -> Result<SolveResult> {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.5 - x[0]], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let bounds = PointBounds::new(array![0.0], array![1.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.0].view());
    problem.constraints = Some(&mut constraints);
    let workflow = WorkflowOptions {
        refinement,
        return_constraint_tolerance: tolerance,
        ..Default::default()
    };
    solve(&mut problem, SolverSelection::Native(search), &workflow)
}

/// The returned-design tolerance judges the native verdict once more.
///
/// Sampling of `[0.4999995, 0.6]` returns `0.4999995`, which the source tolerance `1e-6` accepts.
/// With `return_constraint_tolerance = 0` the same design fails: `feasible == Some(false)`,
/// `success == false`, and the status stays (an exhausted sweep is not a converged status). A
/// value above the source tolerance and a negative value are input errors. Regression: the
/// returned check ignores the option, or the option can relax the source tolerance.
#[test]
fn return_constraint_tolerance_judges_the_returned_design() {
    let sampling = sampling(array![[0.4999995], [0.6]]);
    let plain = lower_limit_solve(&sampling, None, None).unwrap();
    assert_eq!(plain.point, array![0.4999995]);
    assert_eq!(plain.feasible, Some(true));
    let strict = lower_limit_solve(&sampling, None, Some(0.0)).unwrap();
    assert_eq!(strict.point, array![0.4999995]);
    assert_eq!(strict.feasible, Some(false));
    assert!(!strict.success);
    assert_eq!(strict.status, plain.status);
    for (value, message) in [
        (
            1e-3,
            "return_constraint_tolerance must not exceed the constraint tolerance of the problem",
        ),
        (
            -1.0,
            "return_constraint_tolerance must be finite and nonnegative",
        ),
    ] {
        let error = lower_limit_solve(&sampling, None, Some(value)).unwrap_err();
        assert_eq!(error, DesignOptError::InvalidInput(message.into()));
    }
}

/// One returned-design tolerance judges both phases, so the phase selection follows one rule.
///
/// The search samples `x = 0.5`, the refinement samples the cheaper `x = 0.4999995`. With the
/// source tolerance both phases pass and the refinement is returned; with
/// `return_constraint_tolerance = 0` the refinement fails and the feasible search design is
/// returned. Regression: each phase is judged with its own rule.
#[test]
fn return_constraint_tolerance_selects_the_phase_with_one_rule() {
    let search = sampling(array![[0.5]]);
    let refinement = sampling(array![[0.4999995]]);
    let plain = lower_limit_solve(&search, Some(refinement.clone()), None).unwrap();
    assert_eq!(plain.returned_phase, Some(ReturnedPhase::Refinement));
    let strict = lower_limit_solve(&search, Some(refinement), Some(0.0)).unwrap();
    assert_eq!(strict.returned_phase, Some(ReturnedPhase::Search));
    assert_eq!(strict.point, array![0.5]);
    assert_eq!(strict.feasible, Some(true));
}
