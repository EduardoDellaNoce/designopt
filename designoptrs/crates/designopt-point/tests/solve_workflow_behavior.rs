//! Protect the solver dispatch and the workflow policies of `workflow::solve`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, SequentialOptions,
};
use designopt_point::gradient_methods::{
    GradientCallbacks, GradientMethod, GradientMethodHooks, LocalOptions,
    gradient_method_with_constraints,
};
use designopt_point::population::{
    BruteForceOptions, ConstraintSelection, GeneticAlgorithmOptions, InfeasibleObjectiveEvaluation,
    ParticleSwarmOptions, PopulationFeasibilityOptions,
};
use designopt_point::workflow::{
    GradientSolver, PointProblem, PointSolver, PopulationSolver, ReturnedPhase, SamplingSolver,
    SolveResult, SolverDetails, SolverSelection, WorkflowOptions, solve,
};
use designopt_point::{EvaluationBudget, EvaluationOptions, OptimizationStatus, PointBounds};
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

/// A refinement option that the domain solver always rejects fails before any callback.
///
/// The search samples one design. Each refinement holds an option that its domain form rejects
/// before its own first callback: scalar-merit selection for direct sampling, which ranks feasible
/// first only; scalar-merit selection together with an objective skip at infeasible designs for
/// differential evolution and particle swarm, because scalar-merit ranking reads every objective;
/// a merit weight under feasible-first differential evolution, which its ranking would not read;
/// lazy sampling with explicit sampling points, which supply every row; and decomposition
/// records for direct sampling, which keeps none. The error keeps the message of the domain form.
/// Regression: the workflow check accepts an option that the domain form always rejects, so the
/// search phase calls the model before the refinement phase rejects it.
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
    let mut merit_weight = PopulationFeasibilityOptions::default();
    merit_weight.evaluation.inequality_merit_weight = array![10.0];
    let refinements = [
        (
            "sampling scalar-merit",
            "constraint_selection scalar-merit is supported by",
            PointSolver::Sampling(SamplingSolver {
                feasibility: scalar_merit,
                ..Default::default()
            }),
        ),
        (
            "differential-evolution scalar-merit skip",
            "infeasible_objective skip requires constraint_selection feasible-first",
            PointSolver::DifferentialEvolution(PopulationSolver {
                feasibility: scalar_merit_skip.clone(),
                ..Default::default()
            }),
        ),
        (
            "particle-swarm scalar-merit skip",
            "infeasible_objective skip requires constraint_selection feasible-first",
            PointSolver::ParticleSwarm(PopulationSolver {
                feasibility: scalar_merit_skip,
                ..Default::default()
            }),
        ),
        (
            "differential-evolution feasible-first merit weight",
            "constraint_selection feasible-first does not read inequality_merit_weight",
            PointSolver::DifferentialEvolution(PopulationSolver {
                feasibility: merit_weight,
                ..Default::default()
            }),
        ),
        (
            "sampling lazy with explicit points",
            "lazy_sampling applies to generated rows; explicit points supply every row",
            PointSolver::Sampling(SamplingSolver {
                options: BruteForceOptions {
                    lazy_sampling: true,
                    ..Default::default()
                },
                points: Some(array![[0.5]]),
                ..Default::default()
            }),
        ),
        (
            "sampling retain evaluations",
            "retain_evaluations is supported by differential evolution",
            PointSolver::Sampling(SamplingSolver {
                feasibility: PopulationFeasibilityOptions {
                    retain_evaluations: true,
                    ..Default::default()
                },
                ..Default::default()
            }),
        ),
    ];
    let mut failures = Vec::new();
    for (case, domain_message, refinement) in refinements {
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
            Err(DesignOptError::InvalidInput(message)) if message.contains(domain_message)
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

/// `solve` dispatches the six gradient-method names with their merit policy.
///
/// Every name gives a variant through `from_name`, and `as_str` returns the name. Steepest descent
/// with `penalty_constant = 0.5` on `(x - 2)^2` subject to `x - 1 <= 0`, bounds `[-5, 5]`, start `0`,
/// returns the infeasible merit minimum `4/3` (within `1e-5`), its native gradient record, and the
/// counts of the direct `gradient_method_with_constraints` call. Without constraints, steepest descent
/// with default options converges on `(x - 2)^2` over `[-inf, inf]`.
///
/// Regression: a gradient-method name that `solve` cannot dispatch, a merit policy that `solve` drops,
/// or a gradient-method name that `solve` rejects for an infinite bound.
#[test]
fn solve_runs_the_gradient_methods_with_their_merit_policy() {
    for name in [
        "steepest-descent",
        "conjugate-gradient",
        "quasi-newton",
        "modified-newton",
        "limited-memory-bfgs",
        "trust-region",
    ] {
        let solver = PointSolver::from_name(name).expect("gradient-method name");
        assert_eq!(solver.as_str(), name);
    }
    let evaluation = EvaluationOptions {
        penalty_constant: 0.5,
        ..Default::default()
    };
    let bounds = PointBounds::new(array![-5.0], array![5.0]).unwrap();
    let direct = {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 2.0).powi(2)) };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
        )
        .unwrap();
        gradient_method_with_constraints(
            GradientMethod::SteepestDescent,
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &LocalOptions::default(),
            &evaluation,
            GradientCallbacks::default(),
            GradientMethodHooks::default(),
        )
        .unwrap()
    };
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 2.0).powi(2)) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
    problem.constraints = Some(&mut constraints);
    let solver = PointSolver::SteepestDescent(GradientSolver {
        options: LocalOptions::default(),
        evaluation,
    });
    let result = solve(
        &mut problem,
        SolverSelection::Native(&solver),
        &WorkflowOptions::default(),
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert!((result.point[0] - 4.0 / 3.0).abs() <= 1e-5, "{result:?}");
    assert!(matches!(result.details, SolverDetails::Gradient(_)));
    assert_eq!(result.counts.objective, direct.counts.objective);
    assert_eq!(result.counts.constraints, direct.counts.constraints);

    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 2.0).powi(2)) };
    let unbounded = PointBounds::new(array![f64::NEG_INFINITY], array![f64::INFINITY]).unwrap();
    let mut problem = PointProblem::new(&mut objective, unbounded, array![0.0].view());
    let default = PointSolver::from_name("steepest-descent").unwrap();
    let result = solve(
        &mut problem,
        SolverSelection::Native(&default),
        &WorkflowOptions::default(),
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::Converged, "{result:?}");
}
