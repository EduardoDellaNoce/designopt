//! Verify fitted local optima, boundary stencils and exact system checks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(dead_code)]
mod common;

use designopt_core::Result;
use designopt_mdo::{
    Bliss2000, CoordinationOptions, Decomposition, Design, Discipline, Distributed, Fitter, Output,
    Predictor, Problem, SurrogateOptions, Term, coordinate,
};
use ndarray::{Axis, array};
use std::sync::Arc;

/// The quadratic stencil at a corner must resolve the mixed derivative.
#[test]
fn one_sided_stencil_resolves_interaction() -> Result<()> {
    let options = SurrogateOptions {
        alternatives: vec![Fitter::Linear],
        ..Default::default()
    };
    let (samples, n) = options.samples(&array![0., 1.], &array![0., 0.], &array![1., 1.], 1.)?;
    assert_eq!(n, 6);
    assert!(samples.nrows() > n);
    let x = samples
        .slice_axis(Axis(0), ndarray::Slice::from(..n))
        .to_owned();
    let y = x
        .map_axis(Axis(1), |r| r[0] * r[1] + r[0].powi(2))
        .insert_axis(Axis(1));
    let model = Fitter::Quadratic.fit(&x, &y)?;
    assert!((model.predict(&array![0.3, 0.5])?[0] - 0.24).abs() < 1e-12);
    Ok(())
}

/// The system must use each discipline's optimized response, including local constraints.
#[test]
fn weighted_local_optima_determine_the_cost() -> Result<()> {
    let x = Design::new("x", array![1.]).bounds(array![0.], array![3.]);
    let u = Design::new("u", array![1.75]).bounds(array![0.], array![2.]);
    let v = Design::new("v", array![1.5]).bounds(array![0.], array![2.]);
    let first = Discipline::new(
        "first",
        vec!["x".into(), "u".into()],
        vec![Output::new("a", 1).bounds(array![0.], array![5.])],
        |rows| {
            Ok(rows
                .map_axis(Axis(1), |r| r[0] + r[1].powi(2))
                .insert_axis(Axis(1)))
        },
    );
    let second = Discipline::new(
        "second",
        vec!["a".into(), "v".into()],
        vec![Output::new("b", 1)],
        |rows| {
            Ok(rows
                .map_axis(Axis(1), |r| r[0] + r[1].powi(2))
                .insert_axis(Axis(1)))
        },
    );
    let cost = Term::new(vec!["x".into(), "b".into()], 1, |rows| {
        Ok(rows
            .map_axis(Axis(1), |r| (r[0] - 2.).powi(2) + r[1])
            .insert_axis(Axis(1)))
    });
    let limits = vec![
        Term::new(vec!["u".into()], 1, |rows| Ok(1. - &rows)),
        Term::new(vec!["v".into()], 1, |rows| Ok(1. - &rows)),
    ];
    let p = Problem::new(
        vec![x, u, v],
        vec![first, second],
        vec![cost],
        limits,
        vec![],
    )?;
    let mut owners = Decomposition::shared(&p);
    owners.designs = vec![None, Some(0), Some(1)];
    owners.inequalities = vec![Some(0), Some(1)];
    let method = Bliss2000 {
        radius: 0.25,
        ..Default::default()
    };
    let r = coordinate(
        &p,
        Distributed::Bliss2000(method),
        &owners,
        array![2., 3.].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(r.success, "{} {:?}", r.status, r.objective_value());
    assert!((r.history[0].objective_value - 3.8125).abs() < 1e-5);
    assert!((r.objective_value().unwrap() - 3.75).abs() < 1e-5);
    Ok(())
}

/// The first linearized agreement equations need more room than the exact optimum.
#[test]
fn predicted_sellar_solution_passes_original_constraints() -> Result<()> {
    let p = common::sellar()?;
    let method = Bliss2000 {
        radius: 4.,
        ..Default::default()
    };
    let r = coordinate(
        &p,
        Distributed::Bliss2000(method),
        &Decomposition::shared(&p),
        array![1., 1.].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(r.success, "{} {:?}", r.status, r.objective_value());
    assert!((r.objective_value().unwrap() - 3.183394).abs() < 1e-5);
    Ok(())
}

/// A wrong response must block convergence even when the design is feasible and unchanged.
/// A separate validation sample can detect the error before the system solve.
#[test]
fn accurate_predictions_are_required_for_convergence() -> Result<()> {
    let p = Problem::new(
        vec![Design::new("x", array![0.]).bounds(array![-2.], array![2.])],
        vec![Discipline::new(
            "shift",
            vec!["x".into()],
            vec![Output::new("y", 1)],
            |x| Ok(&x + 1.),
        )],
        vec![Term::new(vec!["y".into()], 1, |y| {
            Ok(y.mapv(|v| (v - 1.).powi(2)))
        })],
        vec![],
        vec![],
    )?;
    let run = |alternatives| {
        let method = Bliss2000 {
            fitter: Fitter::Custom {
                name: "constant".into(),
                fit: Some(Arc::new(|x, y| {
                    Ok(Predictor::new(x.ncols(), y.ncols(), |_| Ok(array![2.])))
                })),
            },
            surrogate: SurrogateOptions {
                alternatives,
                ..Default::default()
            },
            ..Default::default()
        };
        coordinate(
            &p,
            Distributed::Bliss2000(method),
            &Decomposition::shared(&p),
            array![1.].view(),
            &CoordinationOptions {
                max_iterations: 2,
                ..Default::default()
            },
        )
    };
    let bad = run(vec![])?;
    assert!(!bad.success);
    assert_eq!(bad.status, "max_iterations");
    assert_eq!(bad.feasible, Some(true));
    assert_eq!(bad.objective_value(), Some(0.));
    let checked = run(vec![Fitter::Linear])?;
    assert!(checked.success, "{}", checked.status);
    Ok(())
}
