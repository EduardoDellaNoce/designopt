//! Check local solver selection, retained evidence and shared callback costs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;
use crate::constrained::{ConstraintResiduals, NonlinearConstraints, RowBatchConstraints};
use crate::nelder_mead::NelderMeadOptions;
use crate::{OptimizationStatus, PointBounds, RowBatchObjective};
use ndarray::{ArrayView2, array};
use serde_json::Value;

/// A local start can seed covariance matrix adaptation. Invalid options fail before sampling.
#[test]
fn local_eligibility_and_option_checks() {
    let cma = PointSolver::from_name("covariance-matrix-adaptation").unwrap();
    assert!(cma.is_local());
    let invalid = PointSolver::NelderMead(NelderMeadOptions {
        initial_step: 0.0,
        ..Default::default()
    });
    assert!(validate_local_solver(&invalid).is_err());
}

/// Two starts share six rows with the outer method. The second keeps no invented observation.
#[test]
fn shared_rows_and_native_evidence() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "../data/reference-vectors/G097-local-run.json"
    ))
    .unwrap();
    let mut objective =
        RowBatchObjective::new(|x: ArrayView2<'_, f64>| Ok(x.column(0).mapv(|v| v * v)));
    let mut residuals = RowBatchConstraints::new(|x: ArrayView2<'_, f64>| {
        x.rows()
            .into_iter()
            .map(|row| ConstraintResiduals::new(array![row[0] - 0.75], array![]))
            .collect()
    });
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.0].view());
    problem.constraints = Some(&mut constraints);
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(6) });
    ledger.reserve(1, 0).unwrap().begin_objective(1)?;
    problem.objective.evaluate(problem.initial_design.row(0))?;
    for case in data["cases"].as_array().unwrap() {
        let mut solver = PointSolver::from_name(case["solver"].as_str().unwrap()).unwrap();
        if let Some(error) = case["error"].as_str() {
            let failure = validate_local_solver(&solver).unwrap_err();
            assert!(failure.to_string().contains(error));
            continue;
        }
        let PointSolver::NelderMead(options) = &mut solver else {
            panic!()
        };
        options.max_iterations = 0;
        options.retain_evaluations = true;
        let start = array![case["start"][0].as_f64().unwrap()];
        let run = run_local(&mut problem, start.view(), &solver, &ledger)?;
        assert_eq!(run.start, start);
        assert_eq!(run.result.initial_point, start);
        assert_eq!(run.result.status.as_str(), case["status"]);
        assert_eq!(run.result.success, case["success"]);
        assert_eq!(run.result.feasible, case["feasible"].as_bool());
        assert_eq!(run.counts, run.result.counts);
        let counts = serde_json::to_value(run.counts).unwrap();
        for (key, value) in case["counts"].as_object().unwrap() {
            assert_eq!(counts[key], *value, "{key}");
        }
        let SolverDetails::NelderMead(details) = run.result.details else {
            panic!()
        };
        let evaluations = details.initial_simplex_evaluations.unwrap();
        assert_eq!(evaluations.len(), run.counts.objective);
        if run.counts.objective > 0 {
            assert_eq!(
                run.result.final_constraints.unwrap().inequality,
                array![-0.5]
            );
            assert_eq!(run.result.objective_value, Some(0.0625));
        } else {
            assert!(run.result.final_constraints.is_none());
            assert_eq!(run.result.objective_value, None);
        }
    }
    assert_eq!(problem.initial_design, array![[0.0]]);
    ledger.reserve(1, 0).unwrap().begin_objective(1)?;
    problem.objective.evaluate(problem.initial_design.row(0))?;
    assert_eq!(ledger.counts().objective, 4);
    assert_eq!(ledger.counts().constraints, 2);
    assert_eq!(ledger.remaining(), Some(0));
    Ok(())
}

/// A zero local cap or a held outer row prevents a start without consuming that row.
#[test]
fn local_limit_and_outer_reservation() -> Result<()> {
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("no rows available") };
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let start = array![0.5];
    let mut problem = PointProblem::new(&mut objective, bounds, start.view());
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(1) });
    let solver = PointSolver::NelderMead(NelderMeadOptions {
        max_evaluations: Some(0),
        ..Default::default()
    });
    assert_eq!(local_row_cap(&solver)?, Some(0));
    let capped = run_local(&mut problem, start.view(), &solver, &ledger)?;
    let held = ledger.reserve(1, 0).unwrap();
    let solver = PointSolver::NelderMead(Default::default());
    let denied = run_local(&mut problem, start.view(), &solver, &ledger)?;
    for run in [capped, denied] {
        assert_eq!(run.result.status, OptimizationStatus::MaxEvaluations);
        assert!(!run.result.success);
        assert_eq!(run.result.feasible, None);
        assert_eq!(run.counts.total(), 0);
    }
    drop(held);
    assert_eq!(ledger.remaining(), Some(1));
    assert!(run_local(&mut problem, array![1.5].view(), &solver, &ledger).is_err());
    Ok(())
}

/// An outer model denial leaves the local merit unknown. Other callback failures propagate.
#[test]
fn interrupted_callbacks_keep_work_and_no_verdict() -> Result<()> {
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> {
        Err(DesignOptError::Evaluation("model failure".into()))
    };
    let start = array![0.5];
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = PointProblem::new(&mut objective, bounds, start.view());
    let ledger = EvaluationLedger::new(EvaluationBudget::default());
    let solver = PointSolver::NelderMead(Default::default());
    let failure = run_local(&mut problem, start.view(), &solver, &ledger).unwrap_err();
    assert!(matches!(failure, DesignOptError::Evaluation(message) if message == "model failure"));
    assert_eq!(ledger.counts().objective, 1);
    let run = denied_local_run(start.view(), ledger.counts(), 0.5);
    assert_eq!(run.result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(run.result.point, start);
    assert_eq!(run.result.objective_value, None);
    assert_eq!(run.result.feasible, None);
    assert_eq!(run.result.counts, run.counts);
    assert_eq!(run.result.elapsed_seconds, 0.5);
    Ok(())
}
