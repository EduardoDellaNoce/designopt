//! Check row admission and stationarity evidence at the composite callback boundary.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{CompositeEvaluator, CompositeProblem, prox_box, prox_l1};
use crate::{EvaluationBudget, PointBounds};
use designopt_core::Result;
use ndarray::{ArrayView1, ArrayView2, array};

/// One paired row spends the tighter cap while mapping checks spend only proximal calls.
#[test]
fn mapping_checks_respect_the_box_and_paired_budget() -> Result<()> {
    let bounds = PointBounds::new(array![0., 0.], array![1., 1.])?;
    let slope = array![3., -4.];
    for (total, cap) in [(1, 2), (2, 1)] {
        let mut calls = 0;
        let mut terms = 0;
        let mut smooth = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(x.dot(&slope))
        };
        let mut term = |_: ArrayView1<'_, f64>| {
            terms += 1;
            Ok(0.)
        };
        let mut gradient = |_: ArrayView1<'_, f64>| Ok(slope.clone());
        let mut prox = |v: ArrayView2<'_, f64>, step| prox_box(v, step, &bounds);
        let mut problem = CompositeProblem::new(
            &mut smooth,
            &mut gradient,
            &mut prox,
            &mut term,
            array![0.5, 0.5],
            Some(bounds.clone()),
            EvaluationBudget { total: Some(total) },
        )?;
        let mut evaluator = CompositeEvaluator::new(&mut problem, Some(cap));
        let point = evaluator.initial_design().clone();
        assert_eq!(evaluator.values(point.view())?, Some((-0.5, 0.)));
        assert_eq!(evaluator.values(point.view())?, None);
        let gradient = evaluator.gradient(point.view())?;
        let mapping = |step| evaluator.mapping_norm(point.view(), gradient.view(), step);
        let [short, long, tiny, huge] = [0.1, 1., 1e-300, 1e308].map(mapping);
        assert!((short? - 5.).abs() < 1e-14);
        assert!((long? - 0.5_f64.sqrt()).abs() < 1e-15);
        assert_eq!(tiny?, f64::INFINITY);
        assert_eq!(huge?, f64::INFINITY);
        assert_eq!(
            evaluator.mapping_norm(array![0., 1.].view(), gradient.view(), 1.)?,
            0.
        );
        assert!(evaluator.witness(point.view(), None)?.is_none());
        assert!(
            !evaluator
                .witness(point.view(), Some(f64::INFINITY))?
                .unwrap()
                .feasible
        );
        assert!(
            evaluator
                .witness(point.view(), Some(-0.5))?
                .unwrap()
                .feasible
        );
        let counts = evaluator.counts();
        assert_eq!((calls, terms), (1, 1));
        assert_eq!((counts.objective, counts.objective_batches), (1, 1));
        assert_eq!((counts.gradient, counts.subproblems), (1, 3));
    }
    Ok(())
}

/// An unrepresentable L1 step and a missing box indicator must not certify stationarity.
#[test]
fn lost_shrinkage_and_invalid_projections_have_distinct_outcomes() -> Result<()> {
    let mut smooth = |_: ArrayView1<'_, f64>| Ok(0.);
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![0.]);
    let mut term = |x: ArrayView1<'_, f64>| Ok(x[0].abs());
    let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1., None);
    let point = array![1.];
    let bounds = PointBounds::new(array![0.5], array![2.])?;
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        point.clone(),
        Some(bounds),
        EvaluationBudget::default(),
    )?;
    let mut evaluator = CompositeEvaluator::new(&mut problem, None);
    let gradient = evaluator.gradient(point.view())?;
    assert_eq!(
        evaluator.mapping_norm(point.view(), gradient.view(), 1e-20)?,
        f64::INFINITY
    );
    let error = evaluator
        .mapping_norm(point.view(), gradient.view(), 1.)
        .unwrap_err();
    assert!(error.to_string().contains("box indicator"));
    Ok(())
}
