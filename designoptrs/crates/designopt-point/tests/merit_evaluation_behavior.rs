//! Protect the merit formula, its composition as an objective, and the policy-call rule of the evaluator.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
};
use designopt_point::merit::logarithmic_barrier;
use designopt_point::{
    EvaluationOptions, LimitedMemoryBfgsOptions, ObjectiveEvaluator, PointBounds,
    limited_memory_bfgs,
};
use ndarray::{Array1, ArrayView1, array};
use serde_json::Value;

/// Read a JSON array of numbers as an owned vector.
fn numbers(value: &Value) -> Array1<f64> {
    Array1::from_iter(
        value
            .as_array()
            .expect("a JSON array")
            .iter()
            .map(|entry| entry.as_f64().expect("a finite JSON number")),
    )
}

/// Compare with a relative tolerance and an absolute floor near zero.
fn close(actual: f64, expected: f64, name: &str, case: &str) {
    let tolerance = 1e-14 * expected.abs().max(0.0) + 1e-15;
    assert!(
        (actual - expected).abs() <= tolerance,
        "{case}: {name} is {actual}, expected {expected}"
    );
}

/// The evaluator reproduces the DesignOptPy merit, scalarized objective, and policy totals.
///
/// Regression: a merit formula that differs from DesignOptPy, for example a penalty multiplied
/// instead of divided by `penalty_constant`, a lost Lagrange or merit-weight term, or a record
/// that skips the policy at `penalty_constant == 0`. Tolerance: relative `1e-14`, absolute `1e-15`.
#[test]
fn merit_values_match_the_reference_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G115-objective-merit.json");
    let text = std::fs::read_to_string(path).unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    for case in document["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let point = numbers(&case["point"]);
        let base = numbers(&case["base_objectives"]);
        let inequality = numbers(&case["inequality"]);
        let equality = numbers(&case["equality"]);
        let settings = &case["options"];
        let options = EvaluationOptions {
            penalty_constant: settings["penalty_constant"].as_f64().unwrap(),
            inequality_lagrange: numbers(&settings["inequality_lagrange"]),
            equality_lagrange: numbers(&settings["equality_lagrange"]),
            inequality_merit_weight: numbers(&settings["inequality_merit_weight"]),
            equality_merit_weight: numbers(&settings["equality_merit_weight"]),
            inequality_barrier: settings["inequality_barrier"].as_str().map(|barrier| {
                assert_eq!(barrier, "logarithmic_barrier");
                PenaltyFunction::new(logarithmic_barrier)
            }),
            ..Default::default()
        };
        let mut objective = |_: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(base.clone()) };
        let (c, h) = (inequality.clone(), equality.clone());
        let mut residuals =
            move |_: ArrayView1<'_, f64>| ConstraintResiduals::new(c.clone(), h.clone());
        let mut constraints = (!inequality.is_empty() || !equality.is_empty()).then(|| {
            NonlinearConstraints::new(
                &mut residuals,
                ConstraintTolerances::uniform(inequality.len(), equality.len(), 1e-6).unwrap(),
            )
            .unwrap()
        });
        let mut evaluator = ObjectiveEvaluator::with_vector_objective(
            &mut objective,
            constraints.as_mut(),
            options,
        )
        .unwrap();
        let points = point.clone().insert_axis(ndarray::Axis(0));
        let (merits, records) = evaluator.evaluate(points.view()).unwrap();
        let values = evaluator.values(points.view()).unwrap();
        let expected = &case["expected"];
        let record = &records[0];
        close(
            merits[0],
            expected["objective"].as_f64().unwrap(),
            "merit",
            name,
        );
        close(
            record.objective,
            expected["objective"].as_f64().unwrap(),
            "objective",
            name,
        );
        close(
            record.unconstrained_objective,
            expected["unconstrained_objective"].as_f64().unwrap(),
            "unconstrained_objective",
            name,
        );
        for field in ["inequality_penalty", "equality_penalty", "barrier"] {
            let actual = match field {
                "inequality_penalty" => record.inequality_penalty,
                "equality_penalty" => record.equality_penalty,
                _ => record.barrier,
            };
            close(actual, expected[field].as_f64().unwrap(), field, name);
        }
        close(
            values[0],
            expected["values_merit"].as_f64().unwrap(),
            "values merit",
            name,
        );
        assert_eq!(record.point, point, "{name}: record point");
        assert_eq!(
            record.base_objectives, base,
            "{name}: record base objectives"
        );
    }
}

/// A merit policy composes with scalarization and a penalty, and a solver can minimize it.
///
/// Objective `(x - 2)^2`, inequality `x - 1 <= 0`, penalty constant `0.5`: the merit is
/// `(x - 2)^2 + max(x - 1, 0)^2 / 0.5`, which is `0.75` at `x = 1.5` and has its minimum at
/// `x = 4/3`. Regression: the policy is not composable as an `Objective`, or the penalty scaling
/// changes the merit minimum. Tolerances: `1e-14` for the merit value, `1e-5` for the minimizer.
#[test]
fn evaluator_composes_scalarization_and_penalty_as_an_objective() {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 2.0).powi(2)) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let options = EvaluationOptions {
        penalty_constant: 0.5,
        ..Default::default()
    };
    let mut evaluator =
        ObjectiveEvaluator::new(&mut objective, Some(&mut constraints), options).unwrap();
    assert!((evaluator.scalar(array![1.5].view()).unwrap() - 0.75).abs() <= 1e-14);

    let bounds = PointBounds::new(array![-10.0], array![10.0]).unwrap();
    let result = limited_memory_bfgs(
        &mut evaluator,
        array![0.0].view(),
        &bounds,
        &LimitedMemoryBfgsOptions::default(),
        None,
        None,
    )
    .unwrap();
    assert!(
        (result.point[0] - 4.0 / 3.0).abs() <= 1e-5,
        "merit minimizer {}",
        result.point[0]
    );
    assert!(evaluator.counts().objective > 0);
    assert_eq!(evaluator.counts().objective, evaluator.counts().constraints);
}

/// At `penalty_constant == 0`, `values` runs no penalty policy, and `evaluate` runs it once per row.
///
/// Regression: a disabled penalty costs policy calls (and can stop a solve with a policy error), or
/// records lose the decomposition that explains the merit.
#[test]
fn zero_penalty_constant_skips_policy_callbacks_for_values() {
    let calls = Rc::new(Cell::new(0_usize));
    let counter = Rc::clone(&calls);
    let penalty = PenaltyFunction::new(move |residuals: &Array1<f64>| {
        counter.set(counter.get() + 1);
        Ok(residuals.mapv(|c| c.max(0.0)))
    });
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let options = EvaluationOptions {
        inequality_penalty: Some(penalty),
        ..Default::default()
    };
    let mut evaluator =
        ObjectiveEvaluator::new(&mut objective, Some(&mut constraints), options).unwrap();
    let points = array![[0.0], [1.0]];
    let merits = evaluator.values(points.view()).unwrap();
    assert_eq!(calls.get(), 0);
    assert_eq!(merits, array![0.0, 1.0]);

    let (merits, records) = evaluator.evaluate(points.view()).unwrap();
    assert_eq!(calls.get(), 2);
    assert_eq!(merits, array![0.0, 1.0]);
    assert_eq!(records[1].inequality_penalty, 0.5);
    assert_eq!(records[0].inequality_penalty, 0.0);
}

/// The default row sum of finite objective columns must stay finite.
///
/// Two columns of `1e308` overflow to an infinite sum. No column is infinite, and no rejection
/// policy applies, so the sum is an invalid scalarization, as DesignOptPy reports it.
/// Regression: an overflowing sum becomes a positive-infinite merit, which a solver would treat
/// as a rejected design.
#[test]
fn overflowing_default_row_sum_is_an_evaluation_error() {
    let mut objective =
        |_: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(array![1e308, 1e308]) };
    let mut evaluator = ObjectiveEvaluator::with_vector_objective(
        &mut objective,
        None,
        EvaluationOptions::default(),
    )
    .unwrap();
    let error = evaluator.values(array![[0.0]].view()).unwrap_err();
    assert_eq!(
        error,
        DesignOptError::Evaluation(
            "scalarizer must return one finite scalar per design row".into()
        )
    );
}
