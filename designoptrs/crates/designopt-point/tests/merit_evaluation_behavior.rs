//! Protect the merit formula, its per-constraint decomposition and batch layout, its composition
//! as an objective, and the policy-call rule of the evaluator.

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
use ndarray::{Array1, Array2, ArrayView1, array};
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

/// Read a JSON matrix (an array of number arrays) as one owned vector per row.
fn rows(value: &Value) -> Vec<Array1<f64>> {
    value
        .as_array()
        .expect("a JSON array")
        .iter()
        .map(numbers)
        .collect()
}

/// Compare two vectors entry by entry with the tolerance of `close`.
fn close_vector(actual: ArrayView1<'_, f64>, expected: &Array1<f64>, name: &str, case: &str) {
    assert_eq!(actual.len(), expected.len(), "{case}: {name} length");
    for (&value, &reference) in actual.iter().zip(expected) {
        close(value, reference, name, case);
    }
}

/// Records and batch rows keep one penalty or barrier term per residual, as DesignOptPy does.
///
/// Each case of `G116-objective-decomposition.json` gives one or two design rows with their
/// objective columns and residuals, the policy, and the expected totals and term arrays. Design
/// row `i` is the point `[i]`, so the callbacks return the rows of the case in order. Both
/// `evaluate` (per-design records) and `evaluate_batch` (sample-row arrays) must give the
/// expected values. Regression: only the totals are kept, the terms are scaled by
/// `penalty_constant`, or a barrier fills the penalty terms. Tolerance: relative `1e-14`,
/// absolute `1e-15`.
#[test]
fn evaluation_records_keep_per_constraint_terms() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G116-objective-decomposition.json");
    let text = std::fs::read_to_string(path).unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    for case in document["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let objectives = rows(&case["objectives"]);
        let inequality = rows(&case["inequality"]);
        let equality = rows(&case["equality"]);
        let settings = &case["options"];
        let options = EvaluationOptions {
            penalty_constant: settings["penalty_constant"].as_f64().unwrap(),
            inequality_lagrange: numbers(&settings["inequality_lagrange"]),
            equality_lagrange: numbers(&settings["equality_lagrange"]),
            inequality_merit_weight: numbers(&settings["inequality_merit_weight"]),
            equality_merit_weight: numbers(&settings["equality_merit_weight"]),
            // An absent barrier is `{"state": "unavailable"}`, which is not a string.
            inequality_barrier: settings["inequality_barrier"].as_str().map(|barrier| {
                assert_eq!(barrier, "logarithmic_barrier");
                PenaltyFunction::new(logarithmic_barrier)
            }),
            ..Default::default()
        };
        let table = objectives.clone();
        let mut objective = move |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
            Ok(table[x[0] as usize].clone())
        };
        let (c, h) = (inequality.clone(), equality.clone());
        let mut residuals = move |x: ArrayView1<'_, f64>| {
            let row = x[0] as usize;
            ConstraintResiduals::new(c[row].clone(), h[row].clone())
        };
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(inequality[0].len(), equality[0].len(), 1e-6).unwrap(),
        )
        .unwrap();
        let mut evaluator = ObjectiveEvaluator::with_vector_objective(
            &mut objective,
            Some(&mut constraints),
            options,
        )
        .unwrap();
        let points = Array1::from_iter((0..objectives.len()).map(|row| row as f64))
            .insert_axis(ndarray::Axis(1));
        let (_, records) = evaluator.evaluate(points.view()).unwrap();
        let batch = evaluator.evaluate_batch(points.view()).unwrap();
        let expected = &case["expected"];
        for (row, record) in records.iter().enumerate() {
            let label = format!("{name}, row {row}");
            for (field, value, batch_value) in [
                (
                    "unconstrained_objective",
                    record.unconstrained_objective,
                    batch.unconstrained_objective[row],
                ),
                ("objective", record.objective, batch.objective[row]),
                (
                    "inequality_penalty",
                    record.inequality_penalty,
                    batch.inequality_penalty[row],
                ),
                (
                    "equality_penalty",
                    record.equality_penalty,
                    batch.equality_penalty[row],
                ),
                ("barrier", record.barrier, batch.barrier[row]),
            ] {
                let reference = expected[field][row].as_f64().unwrap();
                close(value, reference, field, &label);
                close(batch_value, reference, field, &label);
            }
            for (field, terms, batch_terms) in [
                (
                    "inequality_penalty_terms",
                    &record.inequality_penalty_terms,
                    &batch.inequality_penalty_terms,
                ),
                (
                    "equality_penalty_terms",
                    &record.equality_penalty_terms,
                    &batch.equality_penalty_terms,
                ),
                ("barrier_terms", &record.barrier_terms, &batch.barrier_terms),
            ] {
                let reference = numbers(&expected[field][row]);
                close_vector(terms.view(), &reference, field, &label);
                close_vector(batch_terms.row(row), &reference, field, &label);
            }
        }
    }
}

/// A batch record holds one sample row per design, and a zero-row batch keeps the known widths.
///
/// Two designs of a two-column objective with two inequalities and one equality: `record(i)`
/// equals the `evaluate` record of row `i` field by field. A zero-row batch calls no callback; its
/// arrays have zero rows, the point width, the residual widths of the source (known from its
/// tolerances), and the objective width of the latest call (0 before any call). Regression: the
/// batch layout mixes rows, a zero-row batch calls the model, or it loses the widths.
#[test]
fn evaluation_batch_holds_sample_rows() {
    let calls = Rc::new(Cell::new(0_usize));
    let counter = Rc::clone(&calls);
    let mut objective = move |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        counter.set(counter.get() + 1);
        Ok(array![x[0] * x[0], x[1]])
    };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0] - 1.0, -x[1]], array![x[0] + x[1] - 1.0])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(2, 1, 1e-6).unwrap(),
    )
    .unwrap();
    let options = EvaluationOptions {
        penalty_constant: 0.5,
        inequality_lagrange: array![0.1, 0.2],
        ..Default::default()
    };
    let mut evaluator =
        ObjectiveEvaluator::with_vector_objective(&mut objective, Some(&mut constraints), options)
            .unwrap();

    let empty = Array2::<f64>::zeros((0, 2));
    let before = evaluator.evaluate_batch(empty.view()).unwrap();
    assert_eq!(calls.get(), 0);
    assert_eq!(before.points.dim(), (0, 2));
    assert_eq!(before.base_objectives.dim(), (0, 0));
    assert_eq!(before.inequality_penalty_terms.dim(), (0, 2));
    assert_eq!(before.equality_penalty_terms.dim(), (0, 1));
    assert_eq!(before.barrier_terms.dim(), (0, 2));
    assert!(before.constraints.is_empty());

    let points = array![[2.0, 0.5], [0.5, -1.0]];
    let (_, records) = evaluator.evaluate(points.view()).unwrap();
    let batch = evaluator.evaluate_batch(points.view()).unwrap();
    assert_eq!(batch.base_objectives.dim(), (2, 2));
    for (row, record) in records.iter().enumerate() {
        let copy = batch.record(row).unwrap();
        assert_eq!(copy.point, record.point);
        assert_eq!(copy.base_objectives, record.base_objectives);
        assert_eq!(copy.unconstrained_objective, record.unconstrained_objective);
        assert_eq!(copy.objective, record.objective);
        assert_eq!(copy.constraints, record.constraints);
        assert_eq!(copy.inequality_penalty, record.inequality_penalty);
        assert_eq!(copy.equality_penalty, record.equality_penalty);
        assert_eq!(copy.barrier, record.barrier);
        assert_eq!(
            copy.inequality_penalty_terms,
            record.inequality_penalty_terms
        );
        assert_eq!(copy.equality_penalty_terms, record.equality_penalty_terms);
        assert_eq!(copy.barrier_terms, record.barrier_terms);
    }
    assert!(matches!(
        batch.record(2),
        Err(DesignOptError::InvalidInput(_))
    ));

    let calls_before = calls.get();
    let after = evaluator.evaluate_batch(empty.view()).unwrap();
    assert_eq!(calls.get(), calls_before);
    assert_eq!(after.base_objectives.dim(), (0, 2));
    assert_eq!(after.inequality_penalty_terms.dim(), (0, 2));
}

/// A batch record keeps the presence of a constraint source that returns no residual.
///
/// A bound-only source (two empty residual groups) gives `constraints: Some(empty)` in the
/// `evaluate` record and in `record(0)` of the batch; an evaluator without a source gives `None`
/// in both. Regression: the batch record turns an empty source into an absent one, so it no
/// longer equals the `evaluate` record field by field.
#[test]
fn batch_record_keeps_an_empty_constraint_source() {
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut residuals = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut residuals);
    let points = array![[0.5]];
    let mut evaluator = ObjectiveEvaluator::new(
        &mut objective,
        Some(&mut constraints),
        EvaluationOptions::default(),
    )
    .unwrap();
    let (_, records) = evaluator.evaluate(points.view()).unwrap();
    let batch = evaluator.evaluate_batch(points.view()).unwrap();
    let empty = ConstraintResiduals::new(array![], array![]).unwrap();
    assert_eq!(records[0].constraints, Some(empty.clone()));
    assert_eq!(batch.record(0).unwrap().constraints, Some(empty));

    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut evaluator =
        ObjectiveEvaluator::new(&mut objective, None, EvaluationOptions::default()).unwrap();
    let (_, records) = evaluator.evaluate(points.view()).unwrap();
    let batch = evaluator.evaluate_batch(points.view()).unwrap();
    assert_eq!(records[0].constraints, None);
    assert_eq!(batch.record(0).unwrap().constraints, None);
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
