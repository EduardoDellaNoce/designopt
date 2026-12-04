//! Protect the Bayesian solver in `workflow::solve` and its qualification in the mapped workflows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::{Cell, RefCell};

use designopt_core::{BottomUpMapping, DesignEvaluation, DesignOptError, MappingResponse, Result};
use designopt_point::bayesian::{BayesianOptimizationResult, BayesianOptions};
use designopt_point::workflow::{
    BayesianSolver, MappedOptimizationResult, MappedOptions, PerformanceScoreOptions,
    PerformanceScorers, PointProblem, PointSolver, QuantityMappers, QuantityOptions, SolverDetails,
    SolverSelection, WorkflowOptions, optimize_performance_score, optimize_quantities_of_interest,
    solve,
};
use designopt_point::{EvaluationBudget, Objective, OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis, array};

/// Full designs that a fixture mapping received, one matrix per call.
type Calls = RefCell<Vec<Array2<f64>>>;

/// Return a Bayesian solver with seed 7 and the given options.
fn bayesian(options: BayesianOptions) -> PointSolver {
    PointSolver::Bayesian(BayesianSolver { options, seed: 7 })
}

/// Return the Bayesian record of a mapped result.
fn bayesian_record(result: &MappedOptimizationResult) -> &BayesianOptimizationResult {
    match &result.optimization.details {
        SolverDetails::Bayesian(record) => record,
        other => panic!("expected a Bayesian record, got {other:?}"),
    }
}

/// Map the performance measure to the objective column.
fn performance_column(p: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    Ok(p.to_owned())
}

/// Map the physical measure to the inequality column.
fn physical_column(_: ArrayView2<'_, f64>, q: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    Ok(q.to_owned())
}

/// Return the three-variable fixture mapping, with an objective that grows by `step` on each call and an optional rejection.
fn three_variable_mapping<'a>(
    calls: &'a Calls,
    reject: bool,
    step: f64,
) -> impl FnMut(ArrayView2<'_, f64>) -> Result<MappingResponse> + 'a {
    move |designs: ArrayView2<'_, f64>| {
        calls.borrow_mut().push(designs.to_owned());
        let call = calls.borrow().len() as f64;
        let rows = designs.nrows();
        let mut performance = Array2::zeros((rows, 1));
        let mut physical = Array2::zeros((rows, 1));
        for (row, x) in designs.rows().into_iter().enumerate() {
            performance[[row, 0]] = if reject {
                f64::INFINITY
            } else {
                (x[0] - 1.0).powi(2) + (x[2] - 2.0).powi(2) + step * call
            };
            physical[[row, 0]] = x[0] + x[2] - 2.0;
        }
        MappingResponse::new(performance, physical)
    }
}

/// Run the three-variable fixture with a Bayesian solver that evaluates only its initial batch of three rows.
fn run_initial_batch(mapping: &mut dyn BottomUpMapping, noisy: bool) -> MappedOptimizationResult {
    let solver = bayesian(BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 0,
        retain_surrogates: false,
        ..Default::default()
    });
    let mut objective = performance_column;
    let mut inequality = physical_column;
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: Some(&mut inequality),
        equality: None,
        combined: None,
    };
    let options = QuantityOptions {
        mapped: MappedOptions {
            fixed_variables: Some(vec![false, true, false]),
            noisy_repeat_evaluations: noisy,
            ..Default::default()
        },
        ..Default::default()
    };
    optimize_quantities_of_interest(
        mapping,
        array![[0.0, 0.5, 0.0]].view(),
        array![-5.0, -5.0].view(),
        array![5.0, 5.0].view(),
        &mut mappers,
        SolverSelection::Native(&solver),
        &options,
    )
    .unwrap()
}

/// The solver name `bayesian` reaches the native Bayesian solver inside the solve budget.
#[test]
fn workflow_solve_dispatches_the_bayesian_solver_by_name() {
    let named = PointSolver::from_name("bayesian").unwrap();
    assert!(matches!(named, PointSolver::Bayesian(_)));
    assert_eq!(named.as_str(), "bayesian");

    let solver = bayesian(BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 1,
        trial_batch_size: 3,
        ..Default::default()
    });
    let calls = Cell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok((x[0] - 1.0).powi(2))
    };
    let run = |objective: &mut dyn Objective, upper: f64| {
        let bounds = PointBounds::new(array![-2.0], array![upper]).unwrap();
        let mut problem = PointProblem::new(objective, bounds, array![0.0].view());
        problem.initial_design = Array2::zeros((0, 1));
        problem.evaluation_budget = EvaluationBudget { total: Some(20) };
        solve(
            &mut problem,
            SolverSelection::Native(&solver),
            &WorkflowOptions::default(),
        )
    };
    let result = run(&mut objective, 2.0).unwrap();
    let SolverDetails::Bayesian(record) = &result.details else {
        panic!("expected a Bayesian record, got {:?}", result.details);
    };
    assert_eq!(record.initial_points.as_ref().unwrap().nrows(), 3);
    assert_eq!(result.counts, record.counts);
    assert!(result.counts.total() <= 20);
    assert_eq!(result.counts.objective, calls.get());
    assert_eq!(result.point, record.point);
    assert_eq!(result.status, record.status);
    assert_eq!(result.objective_value, record.objective_value);

    calls.set(0);
    let error = run(&mut objective, f64::INFINITY).unwrap_err();
    assert!(matches!(error, DesignOptError::InvalidInput(_)), "{error}");
    assert_eq!(calls.get(), 0);
}

/// A deterministic mapped run qualifies a Bayesian result by its selected observation, with no mapping call of its own.
#[test]
fn mapped_workflow_qualifies_a_bayesian_result_without_a_mapping_call() {
    let requests = Calls::default();
    let mut mapping = |designs: ArrayView2<'_, f64>| -> Result<MappingResponse> {
        requests.borrow_mut().push(designs.to_owned());
        let x = designs.column(0);
        MappingResponse::new(
            x.mapv(|x| (x - 0.3).powi(2)).insert_axis(Axis(1)),
            x.mapv(|x| 0.2 - x).insert_axis(Axis(1)),
        )
    };
    let solver = bayesian(BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 1,
        trial_batch_size: 3,
        use_surrogate_constraints: true,
        ..Default::default()
    });
    let mut objective = performance_column;
    let mut inequality = physical_column;
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: Some(&mut inequality),
        equality: None,
        combined: None,
    };
    let result = optimize_quantities_of_interest(
        &mut mapping,
        array![[0.3]].view(),
        array![0.0].view(),
        array![1.0].view(),
        &mut mappers,
        SolverSelection::Native(&solver),
        &QuantityOptions::default(),
    )
    .unwrap();
    let record = bayesian_record(&result);
    assert_eq!(result.design, array![0.3]);
    assert_eq!(result.objective, Some(0.0));
    assert_eq!(result.optimization.feasible, Some(true));
    assert!(result.final_evaluation.is_none());
    assert_eq!(result.number_of_evaluations, record.counts.objective);
    assert!(
        requests
            .borrow()
            .iter()
            .all(|request| *request != array![[0.3]]),
        "a request observed the returned design again"
    );
}

/// A Bayesian design that fails the mapped qualification loses its useful completion.
#[test]
fn mapped_workflow_withdraws_useful_completion_of_a_bayesian_design_that_fails_qualification() {
    let solver = bayesian(BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 1,
        trial_batch_size: 3,
        use_surrogate_constraints: true,
        ..Default::default()
    });
    let run = |deficit: f64| {
        let mut evaluator = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
            let x = samples.column(0);
            DesignEvaluation::new(
                x.mapv(|x| (x - 0.3).powi(2) - 1.0).insert_axis(Axis(1)),
                Array2::from_elem((samples.nrows(), 1), deficit),
            )
        };
        optimize_performance_score(
            &mut evaluator,
            array![[0.3]].view(),
            array![0.0].view(),
            array![1.0].view(),
            SolverSelection::Native(&solver),
            &PerformanceScoreOptions::default(),
            PerformanceScorers::default(),
        )
        .unwrap()
    };

    // The solver accepts the physical deficit `1e-9` within its tolerance, but the score requires a deficit `<= 0`.
    let result = run(1e-9);
    let record = bayesian_record(&result);
    assert_eq!(
        result.optimization.status,
        OptimizationStatus::FinalFeasibilityFailed
    );
    assert_eq!(result.optimization.feasible, Some(false));
    assert!(!result.optimization.success);
    assert_eq!(result.optimization.solver_status, record.status);
    assert!((result.objective.unwrap() + 1.0).abs() <= 1e-12);
    assert!(result.final_evaluation.is_none());
    assert!(!record.useful_completion);

    let result = run(0.0);
    let record = bayesian_record(&result);
    assert_eq!(result.optimization.status, record.status);
    assert!(record.useful_completion);
}

/// A rejected selected observation of a deterministic Bayesian run gives `RejectedDesign` without a mapping call of its own.
#[test]
fn bayesian_mapped_run_qualifies_its_selected_observation_without_a_mapping_call() {
    let calls = Calls::default();
    let mut mapping = three_variable_mapping(&calls, true, 0.0);
    let result = run_initial_batch(&mut mapping, false);
    let record = bayesian_record(&result);
    assert_eq!(result.number_of_evaluations, 3);
    assert!(result.final_evaluation.is_none());
    assert_eq!(
        result.optimization.status,
        OptimizationStatus::RejectedDesign
    );
    assert_eq!(result.objective, Some(f64::INFINITY));
    assert_eq!(result.optimization.objective_value, Some(f64::INFINITY));
    assert_eq!(result.optimization.feasible, Some(false));
    assert!(!result.optimization.success);
    assert_eq!(result.optimization.solver_status, record.solver_status);
}

/// A noisy Bayesian run keeps the selected observation objective in `optimization` and reports the fresh value in `objective`.
#[test]
fn noisy_bayesian_mapped_run_keeps_the_selected_observation_objective() {
    let calls = Calls::default();
    let mut mapping = three_variable_mapping(&calls, false, 0.01);
    // Calls 1 and 2 are the initial objective and constraint requests; call 3 is the fresh final observation.
    let result = run_initial_batch(&mut mapping, true);
    let record = bayesian_record(&result);
    assert_eq!(result.number_of_evaluations, 7);
    let fresh = result.final_evaluation.as_ref().unwrap();
    assert_eq!(fresh.designs, calls.borrow()[2]);
    assert_eq!(result.optimization.objective_value, record.objective_value);
    let design = &result.design;
    let expected = (design[0] - 1.0).powi(2) + (design[2] - 2.0).powi(2) + 0.03;
    let objective = result.objective.unwrap();
    assert!(
        (objective - expected).abs() <= 1e-12,
        "objective {objective} differs from {expected}"
    );
}
