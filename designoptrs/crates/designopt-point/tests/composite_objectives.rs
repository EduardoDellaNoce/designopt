//! Check domain exclusions, proximal minimizers and validation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::{
    CompositeProblem, EvaluationBudget, EvaluationOptions, ObjectiveEvaluator, PointBounds,
    ProximalError, RowBatchObjective, prox_box, prox_l1, prox_l2_ball, prox_nonnegative,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde_json::Value;

fn vector(values: &Value) -> Array1<f64> {
    values
        .as_array()
        .unwrap()
        .iter()
        .map(|x| {
            x.as_f64().unwrap_or_else(|| {
                assert_eq!(x["state"], "nonfinite");
                assert_eq!(x["value"], "positive_infinity");
                f64::INFINITY
            })
        })
        .collect()
}

fn matrix(values: &Value) -> Array2<f64> {
    let rows = values.as_array().unwrap();
    Array2::from_shape_fn((rows.len(), rows[0].as_array().unwrap().len()), |(i, j)| {
        rows[i][j].as_f64().unwrap()
    })
}

/// Check the composite objective and all four operators against DesignOptPy.
#[test]
fn composite_values_match_reference_vectors() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G077-composite-objectives.json"
    ))
    .unwrap();
    for case in vectors["cases"].as_array().unwrap() {
        let bounds = case
            .get("lower")
            .map(|lo| PointBounds::new(vector(lo), vector(&case["upper"])))
            .transpose()?;
        let name = case["function"].as_str().unwrap();
        if name == "CompositeProblem.objective" {
            let bounds = bounds.unwrap();
            let slope = vector(&case["slope"]);
            let mut smooth = |x: ArrayView1<'_, f64>| {
                assert!(bounds.contains(x));
                Ok(x.dot(&slope))
            };
            let mut gradient = |_: ArrayView1<'_, f64>| Ok(slope.clone());
            let mut prox = |v: ArrayView2<'_, f64>, step| prox_box(v, step, &bounds);
            let mut term = |x: ArrayView1<'_, f64>| {
                assert!(bounds.contains(x));
                Ok(if x[0] > 0.75 { f64::INFINITY } else { 0.0 })
            };
            let initial = vector(&case["initial_design"]);
            let mut problem = CompositeProblem::new(
                &mut smooth,
                &mut gradient,
                &mut prox,
                &mut term,
                initial.clone(),
                Some(bounds.clone()),
                EvaluationBudget { total: Some(0) },
            )?;
            let points = matrix(&case["points"]);
            let expected = vector(&case["values"]);
            assert_eq!(problem.objective(points.view())?, expected);
            let scalar = problem.to_optimization_problem();
            assert_eq!(scalar.evaluation_budget.total, Some(0));
            assert_eq!(scalar.initial_design.row(0), initial);
            let mut evaluator =
                ObjectiveEvaluator::new(scalar.objective, None, EvaluationOptions::default())?;
            let (values, records) = evaluator.evaluate(points.view())?;
            assert_eq!(values, expected);
            for (record, &value) in records.iter().zip(&expected) {
                assert_eq!(record.objective, value);
                assert_eq!(record.unconstrained_objective, value);
            }
            continue;
        }

        let v = matrix(&case["v"]);
        let step = case["step"].as_f64().unwrap();
        let result = match name {
            "prox_l1" => prox_l1(
                v.view(),
                step,
                case["weight"].as_f64().unwrap(),
                bounds.as_ref(),
            ),
            "prox_box" => prox_box(v.view(), step, bounds.as_ref().unwrap()),
            "prox_nonnegative" => prox_nonnegative(v.view(), step),
            "prox_l2_ball" => prox_l2_ball(v.view(), step, case["radius"].as_f64().unwrap()),
            _ => panic!("Unknown operator {name}"),
        };
        if let Some(message) = case.get("error") {
            let error = result.unwrap_err();
            assert!(matches!(error, ProximalError::LostShrinkage));
            assert_eq!(error.to_string(), message.as_str().unwrap());
            continue;
        }
        let expected = matrix(&case["result"]);
        let actual = result?;
        assert_eq!(actual.dim(), expected.dim());
        if name == "prox_l2_ball" {
            for (x, y) in actual.iter().zip(&expected) {
                assert!((x - y).abs() <= 5e-16 * y.abs());
            }
        } else {
            assert_eq!(actual, expected);
        }
    }
    Ok(())
}

/// Rounding the projection must keep the ball indicator finite.
#[test]
fn projected_rows_stay_inside_unit_ball() -> Result<()> {
    let rows = array![[13., 14., 15.], [16., 17., 18.]];
    for row in prox_l2_ball(rows.view(), 1.0, 1.0)?.rows() {
        for norm in [
            row.dot(&row).sqrt(),
            row.iter().copied().fold(0., f64::hypot),
        ] {
            assert!((1.0 - 4.0 * f64::EPSILON..=1.0).contains(&norm));
        }
    }
    Ok(())
}

/// An empty batch must not bypass scalar or box validation.
#[test]
fn invalid_operator_parameters_fail_on_empty_batches() -> Result<()> {
    let empty = Array2::zeros((0, 2));
    assert_eq!(prox_l2_ball(empty.view(), 1., 1.)?.dim(), empty.dim());
    assert!(prox_nonnegative(empty.view(), 0.).is_err());
    assert!(prox_l1(empty.view(), 1., -1., None).is_err());
    assert!(prox_l2_ball(empty.view(), 1., f64::INFINITY).is_err());
    assert!(prox_box(empty.view(), 1., &PointBounds::unbounded(1)?).is_err());
    Ok(())
}

/// A second evaluator must preserve the domain of a composite objective for single rows and batches.
#[test]
fn nested_evaluators_keep_exclusions() -> Result<()> {
    let mut smooth = RowBatchObjective::new(|rows| Ok(Array1::zeros(rows.nrows())));
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0.]);
    let mut prox = |v: ArrayView2<'_, f64>, step| prox_nonnegative(v, step);
    let mut indicator = RowBatchObjective::new(|rows| {
        Ok(rows
            .column(0)
            .mapv(|x| if x < 0. { f64::INFINITY } else { 0. }))
    });
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut indicator,
        array![0.],
        None,
        EvaluationBudget::default(),
    )?;
    let mut inner = ObjectiveEvaluator::new(&mut problem, None, EvaluationOptions::default())?;
    let mut outer = ObjectiveEvaluator::new(&mut inner, None, EvaluationOptions::default())?;
    assert_eq!(outer.scalar(array![-1.].view())?, f64::INFINITY);
    assert_eq!(
        outer.values(array![[-1.], [1.]].view())?,
        array![f64::INFINITY, 0.]
    );
    Ok(())
}

/// Only positive infinity from the nonsmooth callback can exclude a design inside the box.
#[test]
fn invalid_objectives_fail_instead_of_excluding_designs() -> Result<()> {
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut raw = |_: ArrayView1<'_, f64>| Ok(f64::INFINITY);
    let mut evaluator = ObjectiveEvaluator::new(&mut raw, None, EvaluationOptions::default())?;
    assert!(evaluator.scalar(array![1.].view()).is_err());
    for (f, g) in [
        (f64::INFINITY, 0.),
        (0., f64::NEG_INFINITY),
        (0., f64::NAN),
        (f64::MAX, f64::MAX),
    ] {
        let mut smooth = |_: ArrayView1<'_, f64>| Ok(f);
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0.]);
        let mut prox = |v: ArrayView2<'_, f64>, step| prox_box(v, step, &bounds);
        let mut term = |_: ArrayView1<'_, f64>| Ok(g);
        assert!(
            CompositeProblem::new(
                &mut smooth,
                &mut gradient,
                &mut prox,
                &mut term,
                array![2.],
                Some(bounds.clone()),
                EvaluationBudget::default(),
            )
            .is_err()
        );
        let mut problem = CompositeProblem::new(
            &mut smooth,
            &mut gradient,
            &mut prox,
            &mut term,
            array![1.],
            Some(bounds.clone()),
            EvaluationBudget::default(),
        )?;
        assert!(problem.objective(array![[1.]].view()).is_err());
    }
    Ok(())
}
