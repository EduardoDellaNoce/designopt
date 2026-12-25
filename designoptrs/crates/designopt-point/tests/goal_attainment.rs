//! Check minimax ties, signed goal weights and separate outcome observations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::goal_attainment::{goal_attainment_problem, goal_outcomes, minimax_problem};
use designopt_point::scalarized_pareto_front::VectorProblem;
use designopt_point::workflow::{
    PointProblem, PointSolver, SolveResult, SolverSelection, WorkflowOptions, solve,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, array};
use serde_json::Value;
use std::cell::Cell;

fn vector(values: &Value) -> Array1<f64> {
    Array1::from_iter(
        values
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap()),
    )
}

fn solve_scalar(problem: &mut PointProblem<'_, '_>) -> Result<SolveResult> {
    solve(
        problem,
        SolverSelection::Native(&PointSolver::default()),
        &WorkflowOptions::default(),
    )
}

/// Match the transformed residuals and the distinction between feasibility and goal attainment.
#[test]
fn goal_attainment_matches_designoptpy() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G113-goal-attainment.json"
    ))
    .unwrap();
    let mut objectives = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1.0 - x[0], 0.25, 0.125]);
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let mut problem = VectorProblem::new(&mut objectives, bounds, array![0.2].view());
    for case in vectors["cases"].as_array().unwrap() {
        let transformation = if case["goals"].is_null() {
            minimax_problem()
        } else {
            let goals = vector(&case["goals"]);
            let weights = vector(&case["weights"]);
            let transform = goal_attainment_problem(goals.view(), weights.view());
            if let Some(expected) = case["error"].as_str() {
                let Err(DesignOptError::InvalidInput(message)) = transform else {
                    panic!("invalid goal parameters must fail before evaluation")
                };
                assert_eq!(message, expected);
                continue;
            }
            transform?
        };
        let result = transformation.with_problem(&mut problem, |scalar| {
            for (i, row) in case["points"].as_array().unwrap().iter().enumerate() {
                let point = vector(row);
                let score = scalar.objective.evaluate(point.view())?;
                assert_eq!(case["objective"][i], score);
                let constraints = scalar
                    .constraints
                    .as_mut()
                    .unwrap()
                    .evaluate(point.view())?;
                assert_eq!(constraints.inequality, vector(&case["inequality"][i]));
            }
            solve_scalar(scalar)
        })?;
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["success"], result.success);
        assert_eq!(result.feasible, Some(true));
        assert_eq!(result.point.len(), 2);
        for (x, expected) in result.point.iter().zip(vector(&case["point"])) {
            assert!((x - expected).abs() <= 1e-7, "{x} differs from {expected}");
        }
        let outcomes = goal_outcomes(&transformation, &mut problem, &result);
        if case["goals"].is_null() {
            assert!(matches!(outcomes, Err(DesignOptError::InvalidInput(_))));
        } else {
            assert_eq!(serde_json::json!(outcomes?), case["goal_outcomes"]);
        }
    }
    Ok(())
}

/// A separate observation spends one fresh row only when the solve produced a candidate.
#[test]
fn goal_outcomes_leave_the_solve_budget_and_witness_unchanged() -> Result<()> {
    let goals = goal_attainment_problem(array![2.0, 2.0].view(), array![1.0, 0.0].view())?;
    for budget in 0..=2 {
        let rows = Cell::new(0);
        let mut objectives = |x: ArrayView1<'_, f64>| {
            rows.set(rows.get() + 1);
            Ok(array![x[0], 1.0 - x[0]] + rows.get() as f64)
        };
        let bounds = PointBounds::new(array![0.0], array![1.0])?;
        let mut problem = VectorProblem::new(&mut objectives, bounds, array![0.5].view());
        problem.evaluation_budget.total = Some(budget);
        let result = goals.with_problem(&mut problem, solve_scalar)?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success);
        assert_eq!(result.counts.total(), budget);
        assert_eq!(rows.get(), result.counts.constraints);
        let outcomes = goal_outcomes(&goals, &mut problem, &result)?;
        let expected = [None, Some(true), Some(false)][budget];
        assert_eq!(outcomes, [expected; 2]);
        assert_eq!(
            rows.get(),
            result.counts.constraints + usize::from(budget > 0)
        );
        if budget == 2 {
            assert_eq!(
                result.final_constraints.unwrap().inequality,
                array![-0.5, -0.5]
            );
        }
    }
    Ok(())
}

/// Neither a malformed objective row nor an infinite goal or weight can support a comparison.
#[test]
fn reject_nonfinite_inputs_and_invalid_objective_rows() -> Result<()> {
    let valid = array![1.0, 2.0];
    let invalid = array![1.0, f64::INFINITY];
    assert!(goal_attainment_problem(invalid.view(), valid.view()).is_err());
    assert!(goal_attainment_problem(valid.view(), invalid.view()).is_err());
    let goals = goal_attainment_problem(valid.view(), valid.view())?;
    for output in [invalid, array![0.0, 1.0, 2.0]] {
        let mut objectives = |_: ArrayView1<'_, f64>| Ok(output.clone());
        let bounds = PointBounds::new(array![0.0], array![1.0])?;
        let mut problem = VectorProblem::new(&mut objectives, bounds, array![0.5].view());
        assert!(goals.with_problem(&mut problem, solve_scalar).is_err());
    }
    Ok(())
}

/// Learning the minimax width must stay inside the solver budget with a custom tolerance.
#[test]
fn minimax_sizes_its_new_constraints_on_the_first_admitted_row() -> Result<()> {
    for budget in [0, 2] {
        let rows = Cell::new(0);
        let mut objectives = |x: ArrayView1<'_, f64>| {
            rows.set(rows.get() + 1);
            Ok(array![x[0], 1.0 - x[0]])
        };
        let mut source =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut source, Some(array![1e-4]), None)?;
        let bounds = PointBounds::new(array![0.0], array![1.0])?;
        let mut problem = VectorProblem::new(&mut objectives, bounds, array![0.5].view());
        problem.constraints = Some(&mut constraints);
        problem.evaluation_budget.total = Some(budget);
        let result = minimax_problem().with_problem(&mut problem, |scalar| {
            let result = solve_scalar(scalar)?;
            if budget == 2 {
                let source = scalar.constraints.as_ref().unwrap();
                assert_eq!(source.tolerances.inequality, array![1e-4, 1e-4, 1e-4]);
            }
            Ok(result)
        })?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(result.counts.total(), budget);
        assert_eq!(rows.get(), result.counts.constraints);
        if budget == 2 {
            assert_eq!(
                result.final_constraints.unwrap().inequality,
                array![-0.5, 0.5, 0.5]
            );
        }
    }
    Ok(())
}
