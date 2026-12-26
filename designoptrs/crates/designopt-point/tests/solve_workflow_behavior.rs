//! Protect the solver dispatch and the workflow policies of `workflow::solve`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;
use std::path::Path;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, FeasibleStartOptions, NonlinearConstraints,
    SqpOptions,
};
use designopt_point::gradient_methods::{
    GradientCallbacks, GradientMethodHooks, GradientMethodOptions, LocalOptions,
    gradient_method_with_constraints,
};
use designopt_point::population::{
    BruteForceOptions, ConstraintSelection, GeneticAlgorithmOptions, InfeasibleObjectiveEvaluation,
    ParticleSwarmOptions, PopulationFeasibilityOptions,
};
use designopt_point::programming::LinearConstraints;
use designopt_point::workflow::{
    GradientSolver, PointProblem, PointSolver, PopulationSolver, ReturnedPhase, SamplingSolver,
    SolveResult, SolverDetails, SolverSelection, WorkflowOptions, backed_off_bounds, solve,
};
use designopt_point::{EvaluationBudget, EvaluationOptions, OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

/// A rounded matrix product must not certify a design that violates the original row by one.
#[test]
fn integer_workflow_rechecks_cancelled_affine_residuals() -> Result<()> {
    for name in ["nonlinear-branch-and-bound", "outer-approximation"] {
        for (tolerance, select, refine) in
            [(2., false, false), (0., true, false), (0., false, true)]
        {
            let mut rows = LinearConstraints::new(
                array![[1e16, 1.]],
                array![1e16],
                Array2::zeros((0, 2)),
                Array1::zeros(0),
            )?;
            let mut source = NonlinearConstraints::from_linear(&mut rows, tolerance)?;
            let mut cost = |x: ArrayView1<'_, f64>| Ok(-x[1]);
            let lower = if tolerance == 0. { 0. } else { 1. };
            let bounds = PointBounds::new(array![1., lower], array![1., 1.])?;
            let mut problem = PointProblem::new(&mut cost, bounds, array![1., 1.].view());
            problem.constraints = Some(&mut source);
            problem.integer_variables = vec![0];
            let mut solver = PointSolver::from_name(name).unwrap();
            let iterations = usize::from(tolerance > 0.);
            match &mut solver {
                PointSolver::NonlinearBranchAndBound(opts) => opts.max_iterations = iterations,
                PointSolver::OuterApproximation(opts) => opts.max_iterations = iterations,
                _ => unreachable!(),
            }
            let workflow = WorkflowOptions {
                return_constraint_tolerance: Some(0.),
                return_best_feasible: select,
                refinement: refine.then(|| solver.clone()),
                ..Default::default()
            };
            let result = solve(&mut problem, SolverSelection::Native(&solver), &workflow)?;
            assert_eq!(
                result.feasible,
                Some(false),
                "{name}, select={select}, refine={refine}"
            );
            assert!(!result.success);
            assert_eq!(result.constraint_violation, Some(1.));
            assert_eq!(result.final_constraints.unwrap().inequality, array![1.]);
        }
    }
    Ok(())
}

/// Integer searches must respect the common row budget, including their nested solves.
#[test]
fn integer_searches_use_the_workflow_budget() -> Result<()> {
    for name in [
        "nonlinear-branch-and-bound",
        "outer-approximation",
        "spatial-branch-and-bound",
    ] {
        let solver = PointSolver::from_name(name).unwrap();
        assert_eq!(solver.as_str(), name);
        for budget in [0, 50] {
            let calls = Cell::new(0);
            let mut objective = |x: ArrayView1<'_, f64>| {
                calls.set(calls.get() + 1);
                Ok((x[0] - 1.25).powi(2))
            };
            let bounds = PointBounds::new(array![0.], array![3.])?;
            let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
            problem.integer_variables = vec![0];
            problem.evaluation_budget = EvaluationBudget {
                total: Some(budget),
            };
            let workflow = WorkflowOptions {
                log_evaluations: true,
                return_best_feasible: true,
                ..Default::default()
            };
            let result = solve(&mut problem, SolverSelection::Native(&solver), &workflow)?;
            assert_eq!(calls.get(), result.counts.objective, "{name}");
            assert!(calls.get() <= budget);
            assert!(!matches!(result.status, OptimizationStatus::Optimal));
            if budget == 0 {
                assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
                assert!(result.objective_value.is_none() && !result.success);
            } else {
                assert!(calls.get() > 0);
                assert_eq!(result.point, array![1.], "{name}");
                assert_eq!(result.objective_value, Some(0.0625));
            }
        }
    }
    Ok(())
}

/// A search bound inside a custom two-phase solve cannot certify the original box.
#[test]
fn nested_global_bounds_do_not_survive_backoff() -> Result<()> {
    use designopt_point::dividing_rectangles::DividingRectanglesOptions;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
    let mut nested = |inner: &mut PointProblem<'_, '_>| {
        let search = PointSolver::DividingRectangles(DividingRectanglesOptions {
            lipschitz_constant: Some(1.0),
            gap_tolerance: 1.0,
            ..Default::default()
        });
        let options = WorkflowOptions {
            refinement: Some(PointSolver::default()),
            ..Default::default()
        };
        solve(inner, SolverSelection::Native(&search), &options)
    };
    let options = WorkflowOptions {
        constraint_backoff: 0.1,
        ..Default::default()
    };
    let error = solve(&mut problem, SolverSelection::Custom(&mut nested), &options).unwrap_err();
    assert!(error.to_string().contains("global gap"), "{error}");
    Ok(())
}

/// A zero workflow budget denies the first observation without changing the solver options.
#[test]
fn interpolation_searches_preserve_an_empty_budget() -> Result<()> {
    for name in ["cobyla", "uobyqa", "newuoa", "bobyqa", "lincoa"] {
        let solver = PointSolver::from_name(name).unwrap();
        assert!(solver.is_local());
        assert_eq!(solver.as_str(), name);
        let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> {
            panic!("a denied evaluation called the objective")
        };
        let bounds = if name == "bobyqa" {
            PointBounds::new(array![-1.], array![1.])?
        } else {
            PointBounds::unbounded(1)?
        };
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
        problem.evaluation_budget = EvaluationBudget { total: Some(0) };
        let result = solve(
            &mut problem,
            SolverSelection::Native(&solver),
            &WorkflowOptions::default(),
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success && result.feasible.is_none());
        assert_eq!(result.objective_value, None);
        assert_eq!(result.counts.objective, 0);
    }
    Ok(())
}

/// Affine checks need no callback, even after the last objective row is spent.
#[test]
fn lincoa_qualifies_affine_rows_without_spending_callback_budget() -> Result<()> {
    for (budget, backoff, refinement, select) in [
        (1, 0.25, None, false),
        (2, 0., PointSolver::from_name("lincoa"), false),
        (1, 0., None, true),
    ] {
        let mut rows = LinearConstraints::new(
            array![[1.]],
            array![1.],
            Array2::zeros((0, 1)),
            Array1::zeros(0),
        )?;
        let mut source = NonlinearConstraints::from_linear(&mut rows, 0.)?;
        let mut cost = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
        let bounds = PointBounds::new(array![0.], array![0.])?;
        let mut problem = PointProblem::new(&mut cost, bounds, array![0.].view());
        problem.constraints = Some(&mut source);
        problem.evaluation_budget = EvaluationBudget {
            total: Some(budget),
        };
        let solver = PointSolver::from_name("lincoa").unwrap();
        let result = solve(
            &mut problem,
            SolverSelection::Native(&solver),
            &WorkflowOptions {
                refinement,
                constraint_backoff: backoff,
                backoff_tolerance: (backoff > 0.).then_some(0.),
                return_best_feasible: select,
                feasible_start: select.then(FeasibleStartOptions::default),
                reuse_history_residuals: false,
                ..Default::default()
            },
        )?;
        assert_eq!(result.status, OptimizationStatus::Converged);
        assert!(result.success);
        assert_eq!(result.feasible, Some(true));
        assert_eq!(result.counts.objective, budget);
        assert_eq!(result.counts.constraints, 0);
    }
    Ok(())
}

/// Logging preserves the affine coefficients. Back-off changes only the phase constraint.
#[test]
fn lincoa_solves_the_tightened_linear_problem() -> Result<()> {
    let mut rows = LinearConstraints::new(
        array![[1.]],
        array![1.],
        Array2::zeros((0, 1)),
        Array1::zeros(0),
    )?;
    let mut constraints = NonlinearConstraints::from_linear(&mut rows, 1e-6)?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2));
    let mut problem = PointProblem::new(
        &mut objective,
        PointBounds::unbounded(1)?,
        array![0.].view(),
    );
    problem.constraints = Some(&mut constraints);
    let solver = PointSolver::from_name("lincoa").unwrap();
    let result = solve(
        &mut problem,
        SolverSelection::Native(&solver),
        &WorkflowOptions {
            log_evaluations: true,
            constraint_backoff: 0.25,
            backoff_tolerance: Some(1e-8),
            ..Default::default()
        },
    )?;
    assert!(result.success, "{}", result.message);
    assert!((result.point[0] - 0.75).abs() < 1e-6);
    assert!(result.final_constraints.unwrap().inequality[0].abs() < 1e-6);
    assert_eq!(result.constraint_violation, Some(0.));
    assert_eq!(rows.inequality_rhs, array![1.]);
    Ok(())
}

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

/// A refinement starts from the selected sample, even when the search had no start row.
#[test]
fn cobyla_refines_the_selected_sample_without_an_initial_row() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.25).powi(2));
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    problem.initial_design = Array2::zeros((0, 1));
    let workflow = WorkflowOptions {
        refinement: PointSolver::from_name("cobyla"),
        ..Default::default()
    };
    let result = solve(
        &mut problem,
        SolverSelection::Native(&sampling(array![[0.9], [0.6]])),
        &workflow,
    )?;
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Refinement));
    assert_eq!(result.refinement_result.unwrap().initial_point, array![0.6]);
    assert!((result.point[0] - 0.25).abs() < 1e-5);
    Ok(())
}

/// A refinement that ends at a cheaper qualified design is returned, and the counts include both phases.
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
#[test]
fn refinement_keeps_a_better_search_design() {
    let result = two_phase(&sampling(array![[0.2]]), sampling(array![[1.0]]));
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Search));
    assert_eq!(result.point[0], 0.2);
    assert_eq!(result.objective_value, Some(0.0));
}

/// Best-feasible selection replaces an infeasible final design by a feasible earlier design without claiming convergence.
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

/// Evaluation logging records every call and changes neither the design nor the counts.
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
        let solver = PointSolver::Sqp(SqpOptions::default());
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
#[test]
fn two_phase_result_is_qualified_again_after_the_phase_selection() {
    let calls = Cell::new(0_usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals = |_: ArrayView1<'_, f64>| {
        calls.set(calls.get() + 1);
        // Both phase checks pass; the final query, the third call, fails the returned design.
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

/// A budget denial of the best-feasible candidate batch is an error, as in DesignOptPy, not a budget-stop result.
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

/// A refinement option that the domain solver always rejects fails before any callback, with the domain message.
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

/// Run two sampling phases at `x = 1` with a constraint that turns infeasible after `feasible_calls` calls.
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

/// Under a finite budget, disagreeing observations of the returned design require a counted check, as in DesignOptPy.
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

/// Under a finite budget, agreeing observations of the returned design decide without a new query.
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

/// A spent workflow ledger blocks even the first objective or constraint call.
#[test]
fn local_methods_respect_an_empty_ledger() {
    for name in [
        "truncated-newton",
        "spectral-projected-gradient",
        "powell-conjugate-directions",
        "subplex",
        "implicit-filtering",
        "feasible-directions",
        "gradient-projection",
        "interior-point",
        "trust-region-sqp",
        "filter-sqp",
        "reduced-hessian-sqp",
        "generalized-reduced-gradient",
        "cobyqa",
    ] {
        let solver = PointSolver::from_name(name).unwrap();
        assert_eq!(solver.as_str(), name);
        let mut objective =
            |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected call from {name}") };
        let bounds = PointBounds::new(array![-1.0], array![1.0]).unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
        problem.evaluation_budget = EvaluationBudget { total: Some(0) };
        let result = solve(
            &mut problem,
            SolverSelection::Native(&solver),
            &WorkflowOptions::default(),
        )
        .unwrap();
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations, "{name}");
        assert_eq!(result.counts.objective + result.counts.constraints, 0);
        assert!(result.objective_value.is_none());
        assert!(!result.success);
    }
}

/// `solve` dispatches the gradient methods with their merit policy.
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
            &GradientMethodOptions::SteepestDescent(LocalOptions::default()),
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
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

/// Feasible-start recovery moves an infeasible start before the solver, counts its rows, and leaves a feasible start.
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

/// Minimize `x` subject to `0.5 - x <= 0` on `[0, 1]` with a native search and an optional refinement.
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

/// A gap certificate requires the original domain and a feasible upper bound.
#[test]
fn direct_certificate_uses_the_returned_design_and_requested_domain() -> Result<()> {
    use designopt_point::dividing_rectangles::DividingRectanglesOptions;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.49], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.02)?)?;
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
    problem.constraints = Some(&mut constraints);
    let search = PointSolver::DividingRectangles(DividingRectanglesOptions {
        lipschitz_constant: Some(1.0),
        gap_tolerance: 0.5,
        ..Default::default()
    });
    let mut workflow = WorkflowOptions::default();
    let plain = solve(&mut problem, SolverSelection::Native(&search), &workflow)?;
    assert_eq!(plain.status, OptimizationStatus::Optimal);
    assert!(plain.success);
    assert!(matches!(plain.details, SolverDetails::DividingRectangles(r) if r.gap == Some(0.5)));

    workflow.return_constraint_tolerance = Some(0.0);
    let strict = solve(&mut problem, SolverSelection::Native(&search), &workflow)?;
    assert_eq!(strict.status, OptimizationStatus::Infeasible);
    assert!(!strict.success);
    assert!(
        matches!(strict.details, SolverDetails::DividingRectangles(r)
        if r.gap.is_none() && !r.success && r.status == strict.status)
    );

    workflow.constraint_backoff = 0.05;
    let error = solve(&mut problem, SolverSelection::Native(&search), &workflow).unwrap_err();
    assert!(error.to_string().contains("constraint_backoff"));
    workflow.refinement = Some(search);
    let local = PointSolver::from_name("sqp").unwrap();
    let error = solve(&mut problem, SolverSelection::Native(&local), &workflow).unwrap_err();
    assert!(error.to_string().contains("constraint_backoff"));
    Ok(())
}

/// A replacement leaves the original DIRECT certificate attached to the design it certifies.
#[test]
fn best_feasible_replacement_preserves_the_native_direct_certificate() -> Result<()> {
    use designopt_point::dividing_rectangles::DividingRectanglesOptions;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.3 - x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.5)?)?;
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.5].view());
    problem.constraints = Some(&mut constraints);
    let search = PointSolver::DividingRectangles(DividingRectanglesOptions {
        lipschitz_constant: Some(1.0),
        gap_tolerance: 0.2,
        ..Default::default()
    });
    let workflow = WorkflowOptions {
        return_constraint_tolerance: Some(0.0),
        return_best_feasible: true,
        ..Default::default()
    };
    let result = solve(&mut problem, SolverSelection::Native(&search), &workflow)?;
    assert_eq!(result.status, OptimizationStatus::BestFeasibleSelected);
    assert!(!result.success);
    assert_eq!(result.point, array![0.5]);
    let SolverDetails::DividingRectangles(record) = result.details else {
        panic!("missing DIRECT evidence");
    };
    assert_eq!(record.status, OptimizationStatus::Optimal);
    assert!(record.success && record.point[0] < 0.3);
    let gap = record.gap.expect("missing native certificate");
    assert!((0.0..=0.2).contains(&gap));
    assert!((record.point[0] - record.lower_bound.unwrap() - gap).abs() < 1e-14);
    Ok(())
}

/// The returned-design tolerance judges the native verdict once more and cannot relax the source tolerance.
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

/// Decode one JSON entry of a reference vector: a number or a tagged infinity.
fn reference_number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unexpected entry {value}");
    match value["value"].as_str().unwrap() {
        "negative_infinity" => f64::NEG_INFINITY,
        "positive_infinity" => f64::INFINITY,
        other => panic!("unexpected nonfinite value {other}"),
    }
}

/// Decode one JSON array of a reference vector.
fn reference_vector(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(reference_number)
        .collect()
}

/// The tightened bounds and the smallest back-off reproduce DesignOptPy bit for bit.
#[test]
fn backed_off_bounds_match_the_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G113-backed-off-bounds.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    for case in document["cases"].as_array().unwrap() {
        let lower = reference_vector(&case["lower"]);
        let upper = reference_vector(&case["upper"]);
        let backoff = case["backoff"].as_f64().unwrap();
        let (tightened_lower, tightened_upper, smallest) =
            backed_off_bounds(lower.view(), upper.view(), backoff).unwrap();
        assert_eq!(tightened_lower, reference_vector(&case["tightened_lower"]));
        assert_eq!(tightened_upper, reference_vector(&case["tightened_upper"]));
        assert_eq!(smallest, case["smallest_backoff"].as_f64().unwrap());
    }
    assert_eq!(
        backed_off_bounds(array![0.0].view(), array![1.0].view(), -0.1).unwrap_err(),
        DesignOptError::InvalidInput("constraint_backoff must be finite and nonnegative".into())
    );
}

/// A constraint back-off returns a design strictly inside the original constraint.
#[test]
fn constraint_backoff_returns_a_design_inside_the_original_constraints() {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.5 - x[0]], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.5].view());
    problem.constraints = Some(&mut constraints);
    let workflow = WorkflowOptions {
        constraint_backoff: 1e-3,
        return_constraint_tolerance: Some(0.0),
        ..Default::default()
    };
    let solver = PointSolver::default();
    let result = solve(&mut problem, SolverSelection::Native(&solver), &workflow).unwrap();
    assert!(
        (0.5009..=0.5011).contains(&result.point[0]),
        "point {}",
        result.point[0]
    );
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.constraint_violation, Some(0.0));
}

/// Invalid back-off requests fail before any callback.
#[test]
fn constraint_backoff_rejects_invalid_requests() {
    let cases = [
        (
            -1.0,
            None,
            Vec::new(),
            "constraint_backoff must be finite and nonnegative",
        ),
        (
            0.0,
            Some(1e-4),
            Vec::new(),
            "backoff_tolerance requires constraint_backoff > 0",
        ),
        (
            0.1,
            None,
            vec![0],
            "constraint_backoff requires a problem without integer_variables",
        ),
    ];
    for (backoff, tolerance, integers, message) in cases {
        let calls = Cell::new(0_usize);
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            calls.set(calls.get() + 1);
            Ok(x[0])
        };
        let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
        let mut problem = PointProblem::new(&mut objective, bounds, array![1.0].view());
        problem.integer_variables = integers;
        let workflow = WorkflowOptions {
            constraint_backoff: backoff,
            backoff_tolerance: tolerance,
            ..Default::default()
        };
        let solver = sampling(array![[1.0]]);
        let error = solve(&mut problem, SolverSelection::Native(&solver), &workflow).unwrap_err();
        drop(problem);
        assert_eq!(error, DesignOptError::InvalidInput(message.into()));
        assert_eq!(calls.get(), 0);
    }
}

/// The original-constraint check of a returned tightened refinement is the witness of the design.
#[test]
fn tightened_refinement_check_is_the_witness_of_the_returned_design() {
    let calls = Cell::new(0_usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals = |_: ArrayView1<'_, f64>| {
        calls.set(calls.get() + 1);
        // Call 1 is the search, call 2 the tightened phase at `0.6`, call 3 the original-constraint check.
        // Calls 2 and 3 disagree, so without the witness rule a fourth row would exceed the budget.
        let value = [-0.5, 1.0, -0.1]
            .get(calls.get() - 1)
            .copied()
            .unwrap_or(1.0);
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
    problem.evaluation_budget = EvaluationBudget { total: Some(5) };
    let workflow = WorkflowOptions {
        refinement: Some(sampling(array![[0.6]])),
        constraint_backoff: 1e-3,
        ..Default::default()
    };
    let search = sampling(array![[1.0]]);
    let result = solve(&mut problem, SolverSelection::Native(&search), &workflow).unwrap();
    drop(problem);
    assert_eq!(result.returned_phase, Some(ReturnedPhase::Refinement));
    assert_eq!(result.feasible, Some(true));
    assert_ne!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!((result.counts.objective, result.counts.constraints), (2, 3));
    assert_eq!(calls.get(), 3);
}

/// Nested back-offs add up, and each log keeps the residuals below its own shift.
#[test]
fn nested_back_offs_add_up() {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.5 - x[0]], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-2).unwrap(),
    )
    .unwrap();
    let bounds = PointBounds::new(array![0.0], array![2.0]).unwrap();
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.5].view());
    problem.constraints = Some(&mut constraints);
    let mut nested = |inner: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        let workflow = WorkflowOptions {
            constraint_backoff: 0.02,
            log_evaluations: true,
            ..Default::default()
        };
        solve(
            inner,
            SolverSelection::Native(&sampling(array![[0.8]])),
            &workflow,
        )
    };
    let workflow = WorkflowOptions {
        constraint_backoff: 0.1,
        ..Default::default()
    };
    let result = solve(
        &mut problem,
        SolverSelection::Custom(&mut nested),
        &workflow,
    )
    .unwrap();
    drop(problem);
    let tightened = result.final_constraints.as_ref().unwrap().inequality[0];
    assert!(
        // The nested residual at `x = 0.8` is `(c + 0.1) + 0.02 = -0.18`, and the log holds `c + 0.1 = -0.2`.
        (tightened + 0.18).abs() <= 1e-15,
        "tightened residual {tightened}"
    );
    let log = result.constraint_log.as_ref().unwrap();
    let logged = log.values[0][0].inequality[0];
    assert!((logged + 0.2).abs() <= 1e-15, "logged residual {logged}");
    assert_eq!(result.feasible, Some(true));
    assert!((result.constraint_violation.unwrap()).abs() <= 1e-15);
}
