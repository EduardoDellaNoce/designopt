//! Check DIRECT selection, callback accounting and evidence for a global gap.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::{branin, hartman3, hartman6, shekel};
use designopt_point::constrained::{
    ConstraintResiduals, NonlinearConstraints, RowBatchConstraints,
};
use designopt_point::dividing_rectangles::{
    DirectConstraintHandling, DividingRectanglesOptions, dividing_rectangles,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationBudget, OptimizationStatus, PointBounds, RowBatchObjective};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde_json::Value;

fn vector(value: &Value) -> Array1<f64> {
    Array1::from_iter(
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap()),
    )
}

fn check_points(actual: &Array2<f64>, expected: &Value) {
    let rows = expected.as_array().unwrap();
    assert_eq!(actual.nrows(), rows.len());
    for (row, target) in actual.rows().into_iter().zip(rows) {
        assert_eq!(row, vector(target));
    }
}

/// Reject invalid options and unsupported boxes before the first callback.
#[test]
fn invalid_configuration_never_evaluates_the_center() -> Result<()> {
    let mut unexpected =
        |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("no center should be sampled") };
    let mut problem = PointProblem::new(
        &mut unexpected,
        PointBounds::new(array![0.], array![1.])?,
        array![0.].view(),
    );
    for options in [
        DividingRectanglesOptions {
            epsilon: -1.,
            ..Default::default()
        },
        DividingRectanglesOptions {
            history_stride: 0,
            ..Default::default()
        },
        DividingRectanglesOptions {
            gap_tolerance: f64::INFINITY,
            ..Default::default()
        },
        DividingRectanglesOptions {
            evaluation: designopt_point::EvaluationOptions {
                penalty_constant: 1.,
                ..Default::default()
            },
            ..Default::default()
        },
    ] {
        assert!(matches!(
            dividing_rectangles(&mut problem, &options, None),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    problem.integer_variables.push(0);
    assert!(matches!(
        dividing_rectangles(&mut problem, &Default::default(), None),
        Err(DesignOptError::InvalidInput(_))
    ));
    problem.integer_variables.clear();
    problem.bounds = PointBounds::unbounded(1)?;
    assert!(matches!(
        dividing_rectangles(&mut problem, &Default::default(), None),
        Err(DesignOptError::InvalidInput(_))
    ));
    Ok(())
}

/// A rounded center and a budget-limited physical box give the same bounds as DesignOptPy.
#[test]
fn partition_evidence_matches_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G098-dividing-rectangles.json"
    ))
    .unwrap();
    for case in data["cases"].as_array().unwrap() {
        let options = &case["options"];
        let controls = DividingRectanglesOptions {
            locally_biased: options["locally_biased"].as_bool().unwrap(),
            lipschitz_constant: options["lipschitz_constant"].as_f64(),
            gap_tolerance: options["gap_tolerance"].as_f64().unwrap(),
            max_evaluations: options["max_evaluations"].as_u64().unwrap() as usize,
            retain_trials: options["retain_trials"].as_bool().unwrap(),
            ..Default::default()
        };
        if let Some(expected) = case["error"].as_str() {
            let Err(DesignOptError::InvalidInput(message)) = controls.validate() else {
                panic!("negative Lipschitz constant accepted")
            };
            assert_eq!(message, expected);
            continue;
        }
        let lower = vector(&case["lower"]);
        let bounds = PointBounds::new(lower.clone(), vector(&case["upper"]))?;
        let mut last =
            RowBatchObjective::new(|x: ArrayView2<'_, f64>| Ok(x.column(x.ncols() - 1).to_owned()));
        let mut problem = PointProblem::new(&mut last, bounds, lower.view());
        let result = dividing_rectangles(&mut problem, &controls, None)?;
        assert_eq!(result.point, vector(&case["point"]));
        assert_eq!(result.objective_value, case["objective_value"].as_f64());
        assert_eq!(result.lower_bound, case["lower_bound"].as_f64());
        assert_eq!(result.gap, case["gap"].as_f64());
        assert_eq!(case["feasible"].as_bool(), result.feasible);
        assert_eq!(case["success"], result.success);
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["rectangle_count"], result.rectangle_count);
        assert_eq!(case["counts"]["objective"], result.counts.objective);
        assert_eq!(
            case["counts"]["objective_batches"],
            result.counts.objective_batches
        );
        let history = case["history"].as_array().unwrap();
        assert_eq!(result.n_iterations, history.len());
        assert_eq!(result.history.len(), history.len());
        for (record, expected) in result.history.iter().zip(history) {
            assert_eq!(record.gap, expected["gap"].as_f64());
            assert_eq!(record.lower_bound, expected["lower_bound"].as_f64());
            assert_eq!(
                record.potentially_optimal_sizes,
                vector(&expected["potentially_optimal_sizes"])
            );
            check_points(
                &record.potentially_optimal_centers,
                &expected["potentially_optimal_centers"],
            );
            check_points(
                record.trial_points.as_ref().unwrap(),
                &expected["trial_points"],
            );
            assert_eq!(
                *record.trial_objectives.as_ref().unwrap(),
                vector(&expected["trial_objectives"])
            );
        }
    }
    Ok(())
}

/// Check both accuracy targets of Jones, Perttunen and Stuckman (1993), Table 2.
#[test]
fn published_targets_fit_the_reference_budgets() -> Result<()> {
    type Benchmark = fn(ArrayView2<'_, f64>) -> Result<Array1<f64>>;
    for (objective, lo, hi, minimum, first, second) in [
        (
            shekel as Benchmark,
            vec![0.; 4],
            vec![10.; 4],
            -10.1532,
            103,
            155,
        ),
        (hartman3, vec![0.; 3], vec![1.; 3], -3.86278, 83, 199),
        (hartman6, vec![0.; 6], vec![1.; 6], -3.32237, 213, 571),
        (
            branin,
            vec![-5., 0.],
            vec![10., 15.],
            0.39788735772973816,
            63,
            195,
        ),
    ] {
        let lower = Array1::from(lo);
        let bounds = PointBounds::new(lower.clone(), hi.into())?;
        let mut values = Vec::new();
        let mut observed = RowBatchObjective::new(|x: ArrayView2<'_, f64>| {
            assert!(x.rows().into_iter().all(|point| bounds.contains(point)));
            let measured = objective(x)?;
            values.extend(measured.iter().copied());
            Ok(measured)
        });
        let mut problem = PointProblem::new(&mut observed, bounds.clone(), lower.view());
        let options = DividingRectanglesOptions {
            max_evaluations: second,
            ..Default::default()
        };
        let result = dividing_rectangles(&mut problem, &options, None)?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success && result.gap.is_none() && result.lower_bound.is_none());
        assert_eq!(result.counts.objective, values.len());
        for (count, tolerance) in [(first, 0.01), (second, 0.0001)] {
            let best = values
                .iter()
                .take(count)
                .copied()
                .fold(f64::INFINITY, f64::min);
            assert!((best - minimum).abs() < tolerance * minimum.abs());
        }
    }
    Ok(())
}

/// DIRECT-L splits only one tied interval. A fixed coordinate creates no extra probes.
#[test]
fn local_bias_limits_tied_splits() -> Result<()> {
    let bounds = PointBounds::new(array![0., 3.], array![6., 3.])?;
    let mut flat = |x: ArrayView1<'_, f64>| {
        assert_eq!(x[1], 3.0);
        Ok(0.0)
    };
    let mut problem = PointProblem::new(&mut flat, bounds, array![0., 3.].view());
    for (locally_biased, count) in [(false, 3), (true, 1)] {
        let options = DividingRectanglesOptions {
            max_iterations: 2,
            locally_biased,
            ..Default::default()
        };
        let result = dividing_rectangles(&mut problem, &options, None)?;
        assert_eq!(result.history[1].potentially_optimal_centers.nrows(), count);
        assert_eq!(result.rectangle_count, 3 + 2 * count);
        assert_eq!(result.status, OptimizationStatus::MaxIterations);
    }
    Ok(())
}

/// Only a real center value in every rectangle and a feasible upper bound support a gap.
#[test]
fn missing_objectives_or_infeasible_incumbents_cannot_certify() -> Result<()> {
    let bounds = PointBounds::new(array![0.], array![6.])?;
    let mut linear = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut constraint =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![4.0 - x[0]], array![]);
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut constraint, None, None)?;
    let mut problem = PointProblem::new(&mut linear, bounds, array![0.].view());
    problem.constraints = Some(&mut source);
    let mut options = DividingRectanglesOptions {
        max_iterations: 1,
        lipschitz_constant: Some(1.0),
        gap_tolerance: 5.0,
        ..Default::default()
    };
    let barrier = dividing_rectangles(&mut problem, &options, None)?;
    assert_eq!(barrier.objective_value, Some(5.0));
    assert_eq!(
        (barrier.counts.constraints, barrier.counts.objective),
        (3, 1)
    );
    assert!(barrier.lower_bound.is_none() && barrier.gap.is_none() && !barrier.success);
    assert_eq!(barrier.final_constraints.unwrap().inequality, array![-1.]);
    options.constraint_handling = DirectConstraintHandling::AuxiliaryFunction;
    options.max_iterations = 0;
    let missing = dividing_rectangles(&mut problem, &options, None)?;
    assert_eq!(missing.lower_bound, Some(0.0));
    assert!(missing.gap.is_none() && !missing.success);
    options.max_iterations = 1;
    let closed = dividing_rectangles(&mut problem, &options, None)?;
    assert_eq!(closed.status, OptimizationStatus::Optimal);
    assert!(closed.success);
    assert_eq!((closed.lower_bound, closed.gap), (Some(0.0), Some(5.0)));
    Ok(())
}

/// The auxiliary envelope selects both a feasible and an infeasible center at the same scale.
#[test]
fn auxiliary_function_distinguishes_targets() -> Result<()> {
    let bounds = PointBounds::new(array![-3.], array![3.])?;
    let mut linear = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut constraint =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1. - x[0]], array![]);
    let mut source =
        NonlinearConstraints::with_optional_tolerances(&mut constraint, Some(array![0.]), None)?;
    let mut problem = PointProblem::new(&mut linear, bounds, array![0.].view());
    problem.constraints = Some(&mut source);
    let options = DividingRectanglesOptions {
        max_iterations: 2,
        constraint_handling: DirectConstraintHandling::AuxiliaryFunction,
        ..Default::default()
    };
    let result = dividing_rectangles(&mut problem, &options, None)?;
    assert_eq!(
        result.history[1].potentially_optimal_centers,
        array![[0.], [-2.]]
    );
    assert_eq!(result.objective_value, Some(-2. / 3.));
    Ok(())
}

/// A denied center costs no rows. The callback can veto a certificate without losing its witness.
#[test]
fn callback_and_budget_preserve_observations() -> Result<()> {
    let mut batches = 0;
    let mut callback = RowBatchConstraints::new(|points: ArrayView2<'_, f64>| {
        batches += 1;
        points
            .rows()
            .into_iter()
            .map(|_| ConstraintResiduals::new(array![-f64::from(batches)], array![]))
            .collect()
    });
    let mut source = NonlinearConstraints::with_optional_tolerances(&mut callback, None, None)?;
    let mut distance = |x: ArrayView1<'_, f64>| Ok(x[0].abs());
    let bounds = PointBounds::new(array![-9.], array![9.])?;
    let mut problem = PointProblem::new(&mut distance, bounds, array![1.].view());
    problem.constraints = Some(&mut source);
    let options = DividingRectanglesOptions {
        lipschitz_constant: Some(1.),
        gap_tolerance: 1.,
        history_limit: Some(1),
        ..Default::default()
    };
    for cap in [0, 1] {
        problem.evaluation_budget = EvaluationBudget { total: Some(cap) };
        let denied = dividing_rectangles(&mut problem, &options, None)?;
        assert_eq!(denied.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(denied.counts.total(), 0);
        assert!(denied.objective_value.is_none() && denied.feasible.is_none());
    }
    problem.evaluation_budget = EvaluationBudget { total: Some(10) };
    let result = dividing_rectangles(
        &mut problem,
        &options,
        Some(&mut |record| record.iteration == 2),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.gap, Some(1.0));
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.counts.total(), 10);
    assert_eq!(result.final_constraints.unwrap().inequality, array![-1.]);
    assert!(!result.success);
    Ok(())
}

/// Neither a displaced sample nor cancellation can hide a nonzero gap.
#[test]
fn rounding_does_not_close_the_gap() -> Result<()> {
    let bounds = PointBounds::new(array![1.], array![1.0_f64.next_up()])?;
    let mut linear = |x: ArrayView1<'_, f64>| Ok(-x[0]);
    let mut problem = PointProblem::new(&mut linear, bounds, array![1.].view());
    let options = DividingRectanglesOptions {
        max_iterations: 0,
        lipschitz_constant: Some(1.),
        gap_tolerance: f64::EPSILON / 2.,
        ..Default::default()
    };
    let result = dividing_rectangles(&mut problem, &options, None)?;
    assert_eq!(result.gap, Some(f64::EPSILON));
    assert!(!result.success);
    let mut large = |x: ArrayView1<'_, f64>| Ok(1e30 + x[0]);
    let mut problem = PointProblem::new(
        &mut large,
        PointBounds::new(array![0.], array![1.])?,
        array![0.].view(),
    );
    let result = dividing_rectangles(&mut problem, &options, None)?;
    assert!(result.lower_bound.unwrap() < 1e30 && result.gap.unwrap() >= 0.5 && !result.success);
    Ok(())
}
