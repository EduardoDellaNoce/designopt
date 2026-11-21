//! Protect mirrored geometric simplex progress, initialization/shrink budgets, and rank-loss repair.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::OptimizationStatus;
use designopt_point::PointBounds;
use designopt_point::nelder_mead::{NelderMeadOperation, NelderMeadOptions, nelder_mead};
use ndarray::{ArrayView1, array};

/// Initialization evaluates the objective channel before constraints and keeps each accepted vertex's own residuals.
#[test]
fn accepted_simplex_vertex_retains_its_original_nonfinite_constraint_witness() -> Result<()> {
    use designopt_point::constrained::{
        ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    };
    use std::cell::{Cell, RefCell};
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    let order = RefCell::new(Vec::new());
    let residual_calls = Cell::new(0);
    let mut objective = |_x: ArrayView1<'_, f64>| {
        order.borrow_mut().push("objective");
        Ok(0.0)
    };
    let mut residuals = |_x: ArrayView1<'_, f64>| {
        order.borrow_mut().push("constraints");
        let index = residual_calls.get();
        residual_calls.set(index + 1);
        ConstraintResiduals::new(
            array![if index == 0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }],
            array![],
        )
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?
            .with_rejection();
    let result = nelder_mead(
        &mut objective,
        array![0.5].view(),
        &bounds,
        Some(&mut constraints),
        &NelderMeadOptions {
            max_iterations: 0,
            max_evaluations: Some(4),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(
        *order.borrow(),
        ["objective", "objective", "constraints", "constraints"]
    );
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.counts.constraints, 2);
    assert_eq!(result.point, array![0.5]);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(
        result.final_constraints.unwrap().inequality,
        array![f64::NEG_INFINITY]
    );
    Ok(())
}

/// A missing complete initial observation has unknown feasibility. A rejecting accepted witness defeats geometric success.
#[test]
fn complete_design_capacity_and_retained_constraint_evidence_control_qualification() -> Result<()> {
    use designopt_point::constrained::{
        ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    };
    for cap in [1, 2] {
        let bounds = PointBounds::new(array![1.0], array![1.0])?;
        let mut calls = 0;
        let mut objective = |_x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(0.0)
        };
        let mut residuals =
            |_x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![f64::INFINITY], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?
                .with_rejection();
        let result = nelder_mead(
            &mut objective,
            array![1.0].view(),
            &bounds,
            Some(&mut constraints),
            &NelderMeadOptions {
                max_evaluations: Some(cap),
                ..Default::default()
            },
            None,
        )?;
        assert!(!result.success);
        if cap == 1 {
            assert_eq!(calls, 0);
            assert_eq!(result.feasible, None);
            assert_eq!(result.final_constraints, None);
            assert_eq!(result.objective_value, None);
            assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        } else {
            assert_eq!(calls, 1);
            assert_eq!(result.counts.total(), 2);
            assert_eq!(result.feasible, Some(false));
            assert_eq!(result.solver_status, OptimizationStatus::Infeasible);
            assert_eq!(result.status, OptimizationStatus::Infeasible);
            assert_eq!(
                result.final_constraints.unwrap().inequality,
                array![f64::INFINITY]
            );
        }
    }
    Ok(())
}

/// Mirrored normalized vertices locate an interior quadratic minimum without moving a fixed coordinate.
#[test]
fn mirrored_simplex_converges_inside_a_box_with_a_fixed_coordinate() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0, -1.0, 2.0], array![1.0, 1.0, 2.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        assert!(x[0] >= -1.0 && x[0] <= 1.0 && x[1] >= -1.0 && x[1] <= 1.0 && x[2] == 2.0);
        Ok((x[0] - 0.3).powi(2) + 2.0 * (x[1] + 0.4).powi(2))
    };
    let result = nelder_mead(
        &mut objective,
        array![1.0, 0.8, 2.0].view(),
        &bounds,
        None,
        &Default::default(),
        None,
    )?;
    assert!(
        result.success && (result.feasible == Some(true)),
        "{:?}: {}",
        result.status,
        result.message
    );
    assert!((result.point[0] - 0.3).abs() < 2e-6);
    assert!((result.point[1] + 0.4).abs() < 2e-6);
    assert_eq!(result.point[2], 2.0);
    assert_eq!(result.counts.objective, calls);
    assert_eq!(result.free_coordinates, vec![0, 1]);
    assert!(
        result
            .simplex_diameter
            .is_some_and(|diameter| diameter <= 1e-7)
    );
    assert!(
        result
            .objective_spread
            .is_some_and(|spread| spread <= 1e-10)
    );
    Ok(())
}

/// Incomplete and zero-budget initialization preserve truthful best values and sample-major shapes.
#[test]
fn initialization_budget_returns_its_best_evaluated_vertex() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(-x[0] - x[1])
    };
    let options = NelderMeadOptions {
        max_evaluations: Some(2),
        ..Default::default()
    };
    let result = nelder_mead(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.point, array![0.05, 0.0]);
    assert_eq!(result.objective_value, Some(-0.05));
    assert_eq!(
        result.simplex.as_ref().expect("simplex retained").dim(),
        (2, 2)
    );
    let options = NelderMeadOptions {
        max_evaluations: Some(0),
        ..Default::default()
    };
    let empty = nelder_mead(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    assert_eq!(empty.objective_value, None);
    assert_eq!(empty.initial_objective_value, None);
    assert_eq!(
        empty
            .simplex
            .as_ref()
            .expect("empty simplex retained")
            .dim(),
        (0, 2)
    );
    assert_eq!(empty.counts.objective, 0);
    assert_eq!(calls, 2);
    Ok(())
}

/// A budget-limited shrink retains evaluated updates and never turns flat scalar spread into success.
#[test]
fn partial_shrink_budget_retains_complete_evaluation_evidence() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let mut calls = 0;
    let mut objective = |_x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok(0.0)
    };
    let options = NelderMeadOptions {
        max_evaluations: Some(6),
        ..Default::default()
    };
    let result = nelder_mead(
        &mut objective,
        array![0.5, 0.5].view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, 6);
    assert_eq!(calls, 6);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(
        result.history[0].operation,
        NelderMeadOperation::PartialShrink
    );
    assert_eq!(result.history[0].trial_evaluations.len(), 3);
    assert!(
        result
            .simplex_diameter
            .is_some_and(|diameter| diameter > 1e-7)
    );
    assert_eq!(result.objective_spread, Some(0.0));
    Ok(())
}

/// Rank-loss repair restores coordinate exploration on a flat optimum face before geometric convergence.
#[test]
fn degenerate_simplex_rebuilds_inward_coordinate_vertices() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let options = NelderMeadOptions {
        max_iterations: 120,
        point_tolerance: 1e-10,
        ..Default::default()
    };
    let result = nelder_mead(
        &mut objective,
        array![1.0, 0.5].view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    assert!((result.feasible == Some(true)));
    assert_eq!(result.point[0], 1.0);
    assert!(
        result
            .history
            .iter()
            .any(|record| record.operation == NelderMeadOperation::Rebuild)
    );
    assert!(
        result
            .history
            .iter()
            .flat_map(|record| &record.trial_evaluations)
            .all(|trial| trial.point.iter().all(|x| *x >= 0.0 && *x <= 1.0))
    );
    Ok(())
}

/// Protect against deferred constraints that still evaluate trial residuals or lose the final witness.
/// The search path must stay the same, because the search reads only objective values.
#[test]
fn deferred_constraints_evaluate_only_the_returned_vertex() -> Result<()> {
    use designopt_point::constrained::{
        ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    };
    let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let mut results = Vec::new();
    for defer in [false, true] {
        let mut objective =
            |x: ArrayView1<'_, f64>| Ok((x[0] - 0.5).powi(2) + 2.0 * (x[1] + 0.25).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 1.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
        results.push(nelder_mead(
            &mut objective,
            array![1.0, 1.0].view(),
            &bounds,
            Some(&mut constraints),
            &NelderMeadOptions {
                defer_constraints: defer,
                ..Default::default()
            },
            None,
        )?);
    }
    let (every, deferred) = (&results[0], &results[1]);
    assert_eq!(every.status, OptimizationStatus::Converged);
    assert_eq!(deferred.status, every.status);
    assert_eq!(deferred.point, every.point);
    assert_eq!(deferred.counts.objective, every.counts.objective);
    assert_eq!(every.counts.constraints, every.counts.objective);
    assert_eq!(deferred.counts.constraints, 1);
    assert_eq!(deferred.feasible, Some(true));
    let final_inequality = deferred
        .final_constraints
        .as_ref()
        .expect("final witness")
        .inequality[0];
    assert_eq!(
        final_inequality,
        deferred.point[0] + deferred.point[1] - 1.0
    );
    Ok(())
}

/// Protect against a rank-check interval that stops convergence or accepts a zero interval.
#[test]
fn sparse_rank_checks_still_converge_and_reject_a_zero_interval() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0, -2.0, -2.0], array![2.0, 2.0, 2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| {
        Ok((x[0] - 0.5).powi(2) + 2.0 * (x[1] + 0.25).powi(2) + 3.0 * x[2].powi(2))
    };
    let result = nelder_mead(
        &mut objective,
        array![1.0, 1.0, 1.0].view(),
        &bounds,
        None,
        &NelderMeadOptions {
            rank_check_interval: 10,
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert!((result.point[0] - 0.5).abs() < 1e-3 && result.point[2].abs() < 1e-3);
    let invalid = nelder_mead(
        &mut objective,
        array![1.0, 1.0, 1.0].view(),
        &bounds,
        None,
        &NelderMeadOptions {
            rank_check_interval: 0,
            ..Default::default()
        },
        None,
    );
    assert!(invalid.is_err());
    Ok(())
}

/// Read a reference-vector number, with `{"state": "nonfinite", "value": "nan"}` as NaN.
fn vector_number(value: &serde_json::Value) -> f64 {
    value.as_f64().unwrap_or_else(|| {
        assert_eq!(
            value["value"].as_str(),
            Some("nan"),
            "unexpected value {value}"
        );
        f64::NAN
    })
}

/// Assert relative agreement within `1e-15` of the larger magnitude.
fn assert_relative(actual: f64, expected: f64, name: &str) {
    let scale = actual.abs().max(expected.abs()).max(f64::MIN_POSITIVE);
    assert!(
        (actual - expected).abs() <= 1e-15 * scale,
        "{name}: {actual} differs from {expected}"
    );
}

/// The initial-simplex records hold the completely observed vertices in construction order.
///
/// Fixture: the DesignOptPy reference vector `G340-nelder-mead-initial-simplex.json`:
/// `(x0 - 0.3)^2 + 2 * (x1 - 1)^2` on `[0, 1] x [0, 4]` from `[0.25, 3.0]`, the inequality
/// `x0 + x1 - 3 <= 0` (tolerance `1e-6`), no update, and `retain_evaluations`, with row caps of
/// 10000 (three vertices), 4 (two designs of two rows), and 1 (no design). Tolerance: the rows
/// exactly; the values and the record sums with relative tolerance `1e-15`; the statuses exactly.
/// Without `retain_evaluations` the three fields are `None`, and the point, objective, and counts
/// are those of the retained run.
/// Regression: the records lose the construction order, include a vertex without a complete
/// observation, or change the run.
#[test]
fn initial_simplex_records_follow_the_evaluation_order() -> Result<()> {
    use designopt_point::constrained::{
        ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G340-nelder-mead-initial-simplex.json");
    let vector: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let bounds = PointBounds::new(array![0.0, 0.0], array![1.0, 4.0])?;
    let run = |cap: usize, retain_evaluations: bool| -> Result<_> {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            Ok((x[0] - 0.3).powi(2) + 2.0 * (x[1] - 1.0).powi(2))
        };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 3.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        nelder_mead(
            &mut objective,
            array![0.25, 3.0].view(),
            &bounds,
            Some(&mut constraints),
            &NelderMeadOptions {
                max_iterations: 0,
                max_evaluations: Some(cap),
                retain_evaluations,
                ..Default::default()
            },
            None,
        )
    };
    for name in ["complete", "truncated", "no-design"] {
        let cap = vector["inputs"]["cases"][name]["max_evaluations"]
            .as_u64()
            .unwrap() as usize;
        let expected = &vector["expected"][name];
        let result = run(cap, true)?;
        let rows: Vec<Vec<f64>> = expected["initial_simplex"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row.as_array().unwrap().iter().map(vector_number).collect())
            .collect();
        let simplex = result.initial_simplex.as_ref().unwrap();
        assert_eq!(simplex.dim(), (rows.len(), 2), "case {name}");
        for (actual, expected) in simplex.rows().into_iter().zip(&rows) {
            assert_eq!(actual.to_vec(), *expected, "case {name}");
        }
        let values = result.initial_simplex_objectives.as_ref().unwrap();
        let expected_values = expected["initial_simplex_objectives"].as_array().unwrap();
        assert_eq!(values.len(), expected_values.len());
        for (actual, expected) in values.iter().zip(expected_values) {
            assert_relative(*actual, vector_number(expected), "value");
        }
        let records = result.initial_simplex_evaluations.as_ref().unwrap();
        let expected_records = expected["records"].as_array().unwrap();
        assert_eq!(records.len(), expected_records.len());
        for ((record, expected), row) in records.iter().zip(expected_records).zip(simplex.rows()) {
            assert_eq!(record.point, row);
            for (actual, key) in [
                (record.unconstrained_objective, "unconstrained_objective"),
                (record.objective, "objective"),
                (record.inequality_penalty, "inequality_penalty"),
                (record.equality_penalty, "equality_penalty"),
                (record.barrier, "barrier"),
            ] {
                assert_relative(actual, vector_number(&expected[key]), key);
            }
            let inequality = &record.constraints.as_ref().unwrap().inequality;
            assert_eq!(inequality.len(), 1);
            assert_relative(
                inequality[0],
                vector_number(&expected["inequality"][0]),
                "inequality",
            );
        }
        let initial = vector_number(&expected["initial_objective_value"]);
        assert_eq!(result.initial_objective_value.is_none(), initial.is_nan());
        if let Some(value) = result.initial_objective_value {
            assert_relative(value, initial, "initial objective");
            assert_eq!(values[0], value);
        }
        assert_eq!(result.status.as_str(), expected["status"].as_str().unwrap());
        assert_eq!(
            result.n_iterations as u64,
            expected["n_iterations"].as_u64().unwrap()
        );
        let plain = run(cap, false)?;
        assert!(plain.initial_simplex.is_none());
        assert!(plain.initial_simplex_objectives.is_none());
        assert!(plain.initial_simplex_evaluations.is_none());
        assert_eq!(plain.point, result.point);
        assert_eq!(plain.objective_value, result.objective_value);
        assert_eq!(plain.counts, result.counts);
    }
    Ok(())
}
