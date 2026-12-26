//! Batch admission and exact resource charges for multi-fidelity objectives.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{MultiFidelityEvaluator, MultiFidelityProblem};
use crate::{EvaluationBudget, PointBounds};
use ndarray::{Array2, ArrayView2, array};

/// A denied promotion leaves enough resource for a smaller batch at the full new cost.
#[test]
fn promotions_charge_full_resource_per_row() {
    let mut calls = Vec::new();
    let mut objective = |x: ArrayView2<'_, f64>, resource: f64| {
        calls.push((x.nrows(), resource));
        Ok(&x.column(0) * resource)
    };
    let bounds = PointBounds::new(array![0.], array![1.]).unwrap();
    let mut problem = MultiFidelityProblem::new(
        &mut objective,
        bounds,
        2.,
        4.,
        EvaluationBudget::default(),
        Some(10.),
    )
    .unwrap();
    let mut evaluator = MultiFidelityEvaluator::new(&mut problem, None);
    let points = array![[0.5], [1.], [0.]];
    assert_eq!(
        evaluator.objective(points.view(), 2.).unwrap(),
        array![1., 2., 0.]
    );
    assert_eq!(evaluator.affordable_rows(3, 4.).unwrap(), 1);
    assert!(evaluator.objective(array![[0.5], [1.]].view(), 4.).is_err());
    assert_eq!(
        evaluator.objective(array![[0.5]].view(), 4.).unwrap(),
        array![2.]
    );
    assert!(evaluator.resource_limit_reached());
    assert!(
        evaluator
            .objective(Array2::zeros((0, 1)).view(), 4.)
            .unwrap()
            .is_empty()
    );
    let counts = evaluator.counts();
    assert_eq!(
        (counts.objective, counts.objective_batches, counts.resource),
        (4, 2, 10.)
    );
    assert_eq!(calls, [(3, 2.), (1, 4.)]);
}

/// The tighter row limit applies across all resources, including repeated designs.
#[test]
fn row_limits_apply_across_resources() {
    for (total, cap) in [(2, 3), (3, 2)] {
        let mut objective = |x: ArrayView2<'_, f64>, _: f64| Ok(x.column(0).to_owned());
        let bounds = PointBounds::new(array![0.], array![0.]).unwrap();
        let mut problem = MultiFidelityProblem::new(
            &mut objective,
            bounds,
            0.5,
            1.,
            EvaluationBudget { total: Some(total) },
            None,
        )
        .unwrap();
        let mut evaluator = MultiFidelityEvaluator::new(&mut problem, Some(cap));
        let point = array![[0.]];
        evaluator.objective(point.view(), 0.5).unwrap();
        assert_eq!(evaluator.affordable_rows(3, 1.).unwrap(), 1);
        assert!(evaluator.objective(array![[0.], [0.]].view(), 1.).is_err());
        evaluator.objective(point.view(), 1.).unwrap();
        assert!(evaluator.row_limit_reached());
        assert_eq!(evaluator.counts().resource, 1.5);
    }
}

/// A rounded snapshot can hide a charge or appear to exhaust the budget too soon.
#[test]
fn decisions_use_the_exact_resource_total() {
    let large = 2_f64.powi(64);
    let mut objective = |x: ArrayView2<'_, f64>, _: f64| Ok(x.column(0).to_owned());
    let bounds = PointBounds::new(array![0.], array![1.]).unwrap();
    let mut problem = MultiFidelityProblem::new(
        &mut objective,
        bounds,
        1.,
        large,
        EvaluationBudget::default(),
        Some(large + 4096.),
    )
    .unwrap();
    let mut evaluator = MultiFidelityEvaluator::new(&mut problem, None);
    let point = array![[0.]];
    evaluator.objective(point.view(), large).unwrap();
    evaluator.objective(point.view(), 1.).unwrap();
    assert_eq!(evaluator.counts().resource, large);
    assert_eq!(evaluator.affordable_rows(4096, 1.).unwrap(), 4095);
    evaluator.objective(point.view(), 4094.).unwrap();
    assert_eq!(evaluator.counts().resource, large + 4096.);
    assert!(!evaluator.resource_limit_reached());
    evaluator.objective(point.view(), 1.).unwrap();
    assert!(evaluator.resource_limit_reached());
}

/// An overflowing total reports positive infinity and preserves the row count.
#[test]
fn resource_overflow_keeps_the_row_count() {
    let mut objective = |x: ArrayView2<'_, f64>, _: f64| Ok(x.column(0).to_owned());
    let bounds = PointBounds::new(array![0.], array![1.]).unwrap();
    let mut problem = MultiFidelityProblem::new(
        &mut objective,
        bounds,
        1.,
        f64::MAX,
        EvaluationBudget::default(),
        None,
    )
    .unwrap();
    let mut evaluator = MultiFidelityEvaluator::new(&mut problem, None);
    evaluator
        .objective(array![[0.], [1.]].view(), f64::MAX)
        .unwrap();
    assert_eq!(evaluator.counts().resource, f64::INFINITY);
    assert_eq!(evaluator.counts().objective, 2);
    assert!(!evaluator.resource_limit_reached());
}

/// Invalid bounds and resource domains fail before sampling.
#[test]
fn problem_checks_finite_bounds_and_resource_domains() {
    for (upper, minimum, maximum, budget, field) in [
        (f64::INFINITY, 1., 1., None, "bounds"),
        (1., 0., 1., None, "min_resource"),
        (1., f64::NAN, 1., None, "min_resource"),
        (1., 1., 0.5, None, "max_resource"),
        (1., 1., f64::INFINITY, None, "max_resource"),
        (1., 1., 1., Some(-1.), "resource_budget"),
        (1., 1., 1., Some(f64::NAN), "resource_budget"),
    ] {
        let bounds = PointBounds::new(array![0.], array![upper]).unwrap();
        let error = MultiFidelityProblem::new(
            &mut |_, _| unreachable!(),
            bounds,
            minimum,
            maximum,
            EvaluationBudget::default(),
            budget,
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains(field));
    }
}

/// Invalid requests cost nothing. Invalid responses cost all rows that reached the callback.
#[test]
fn only_invoked_rows_cost_resource() {
    for values in [array![0.], array![0., f64::INFINITY]] {
        let mut objective = |_: ArrayView2<'_, f64>, _: f64| Ok(values.clone());
        let bounds = PointBounds::new(array![0.], array![1.]).unwrap();
        let mut problem = MultiFidelityProblem::new(
            &mut objective,
            bounds,
            1.,
            1.,
            EvaluationBudget::default(),
            None,
        )
        .unwrap();
        let mut evaluator = MultiFidelityEvaluator::new(&mut problem, None);
        assert!(evaluator.objective(array![[0.]].view(), 2.).is_err());
        assert!(evaluator.objective(array![[2.]].view(), 1.).is_err());
        assert!(evaluator.objective(array![[0.], [1.]].view(), 1.).is_err());
        let counts = evaluator.counts();
        assert_eq!(
            (counts.objective, counts.objective_batches, counts.resource),
            (2, 1, 2.)
        );
    }
}
