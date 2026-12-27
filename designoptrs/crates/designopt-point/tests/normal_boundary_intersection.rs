//! Check signed steps on payoff lines and dominance among observed intersections.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::normal_boundary_intersection::normal_boundary_intersection_problem;
use designopt_point::scalarized_pareto_front::{
    ScalarizationMethod, ScalarizedParetoFrontOptions, VectorProblem, scalarized_pareto_front,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

fn vector(values: &Value) -> Array1<f64> {
    Array1::from_iter(
        values
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap()),
    )
}

fn matrix(values: &Value) -> Array2<f64> {
    let rows = values.as_array().unwrap();
    Array2::from_shape_fn((rows.len(), rows[0].as_array().unwrap().len()), |(i, j)| {
        rows[i][j].as_f64().unwrap()
    })
}

/// Keep the same signed step and shifted equalities as DesignOptPy for every design.
#[test]
fn payoff_line_matches_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G112-normal-boundary-intersection.json"
    ))
    .unwrap();
    for case in data["cases"].as_array().unwrap() {
        let table = matrix(&case["payoff_table"]);
        let m = table.nrows();
        let scalar =
            normal_boundary_intersection_problem(table.view(), vector(&case["beta"]).view());
        if case.get("error").is_some() {
            assert!(scalar.is_err(), "{case}");
            continue;
        }
        let mut identity = |point: ArrayView1<'_, f64>| Ok(point.to_owned());
        let mut problem = VectorProblem::new(
            &mut identity,
            PointBounds::unbounded(m)?,
            Array1::zeros(m).view(),
        );
        scalar?.with_problem(&mut problem, |local| {
            assert_eq!(local.initial_design[[0, m]], 0.0);
            assert_eq!(local.bounds.lower()[m], f64::NEG_INFINITY);
            assert_eq!(local.bounds.upper()[m], f64::INFINITY);
            let points = matrix(&case["points"]);
            let scores = local.objective.evaluate_rows(points.view())?;
            assert_eq!(scores, vector(&case["objective"]));
            let constraints = local.constraints.as_mut().unwrap();
            let rows = constraints.evaluate_rows(points.view())?;
            assert_eq!(rows.len(), points.nrows());
            for (i, residuals) in rows.iter().enumerate() {
                assert!(residuals.inequality.is_empty());
                assert_eq!(residuals.equality, vector(&case["equality"][i]));
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Refuse nonfinite geometry before it can enter the local solver.
#[test]
fn nonfinite_inputs_are_invalid() {
    let table = array![[0., 1.], [1., 0.]];
    for (payoff, beta) in [
        (table, array![f64::NAN, 1.]),
        (array![[0., f64::INFINITY], [1., 0.]], array![1., 0.]),
    ] {
        assert!(matches!(
            normal_boundary_intersection_problem(payoff.view(), beta.view()),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
}

/// Both endpoints dominate the only feasible intersection on the midpoint line.
#[test]
fn dominated_intersection_keeps_its_local_result() -> Result<()> {
    let mut objectives = |x: ArrayView1<'_, f64>| {
        let penalty = 3. * x[0] * (1. - x[0]);
        Ok(array![x[0] + penalty, 1. - x[0] + penalty])
    };
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = VectorProblem::new(&mut objectives, bounds, array![0.5].view());
    let mut options = ScalarizedParetoFrontOptions {
        method: ScalarizationMethod::NormalBoundaryIntersection,
        partitions: 2,
        ..Default::default()
    };
    let front = scalarized_pareto_front(&mut problem, &options, None)?;
    assert_eq!(front.status, OptimizationStatus::EvaluationsCompleted);
    assert!(!front.success && !front.budget_exhausted());
    let (index, middle) = front
        .subproblems
        .iter()
        .enumerate()
        .find(|(_, row)| row.parameters == array![0.5, 0.5])
        .unwrap();
    let values = middle.objectives.as_ref().unwrap();
    assert!(values.iter().all(|v| (v - 1.25).abs() < 1e-6));
    assert!((middle.result.point[1] + 0.75).abs() < 1e-6);
    assert!(middle.dominated_by_archive);
    assert!(!front.archive_indices.contains(&index));
    assert_eq!(front.pareto_objectives.nrows(), 2);

    for cap in [0, front.counts.objective] {
        options.max_evaluations = Some(cap);
        let limited = scalarized_pareto_front(&mut problem, &options, None)?;
        assert_eq!(limited.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(limited.counts.objective, cap);
        assert!(!limited.success && limited.budget_exhausted());
    }
    Ok(())
}

/// A zero direction leaves the auxiliary coordinate unbounded and prevents a completed grid.
#[test]
fn coincident_payoffs_stop_before_intersections() -> Result<()> {
    let mut constant = |_: ArrayView1<'_, f64>| Ok(array![0., 0.]);
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = VectorProblem::new(&mut constant, bounds, array![0.5].view());
    let options = ScalarizedParetoFrontOptions {
        method: ScalarizationMethod::NormalBoundaryIntersection,
        ..Default::default()
    };
    let front = scalarized_pareto_front(&mut problem, &options, None)?;
    assert_eq!(front.status, OptimizationStatus::NumericalError);
    assert_eq!(front.subproblems.len(), 2);
    assert!(front.subproblems.iter().all(|row| row.method.is_none()));
    assert!(!front.success);
    Ok(())
}
