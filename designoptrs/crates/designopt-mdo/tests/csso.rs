//! Check fitted coordination against a known feedback optimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    CoordinationOptions, Csso, Decomposition, Design, Discipline, Distributed, Fitter, Output,
    Predictor, Problem, Term, coordinate,
};
use ndarray::{Axis, array};
use std::sync::Arc;

/// Local moves change one variable each. The system must combine both moves
/// and verify the equilibrium a = b = 1 at x = z = 0.75.
#[test]
fn independent_searches_use_the_same_training_center() -> Result<()> {
    let model = Problem::new(
        vec![
            Design::new("x", array![0.]).bounds(array![-2.], array![2.]),
            Design::new("z", array![0.]).bounds(array![-2.], array![2.]),
        ],
        vec![
            Discipline::new(
                "first",
                vec!["x".into(), "b".into()],
                vec![Output::new("a", 1)],
                |u| Ok((&u.column(0) + &(&u.column(1) / 4.)).insert_axis(Axis(1))),
            ),
            Discipline::new(
                "second",
                vec!["z".into(), "a".into()],
                vec![Output::new("b", 1)],
                |u| Ok((&u.column(0) + &(&u.column(1) / 4.)).insert_axis(Axis(1))),
            ),
        ],
        vec![Term::new(vec!["a".into(), "b".into()], 1, |u| {
            Ok(u.mapv(|v| (v - 1.).powi(2))
                .sum_axis(Axis(1))
                .insert_axis(Axis(1)))
        })],
        vec![],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&model);
    owners.designs = vec![Some(0), Some(1)];
    let result = coordinate(
        &model,
        Distributed::Csso(Csso::default()),
        &owners,
        array![0., 0.].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(result.success, "{}", result.status);
    assert!(
        result
            .design()
            .unwrap()
            .iter()
            .all(|v| (v - 0.75).abs() < 1e-5)
    );
    assert!(result.objective_value().unwrap() < 1e-9);
    let refit = result.history[0]
        .decisions
        .iter()
        .filter(|entry| entry.label == "CSSO coupled samples")
        .nth(1)
        .unwrap();
    // With z fixed at zero, b = a/4. The local minimum occurs at a = 20/17.
    let values = refit.values.as_slice().unwrap();
    let local = &values[values.len() - 8..];
    for (i, row) in local.as_chunks::<4>().0.iter().enumerate() {
        assert_eq!(row[1 - i], 0.);
        assert!((row[i] - 15. / 16. * 20. / 17.).abs() < 1e-5);
        assert!((row[2] - row[0] - row[3] / 4.).abs() < 1e-9);
        assert!((row[3] - row[1] - row[2] / 4.).abs() < 1e-9);
    }
    Ok(())
}

/// A constant fit can report the target value at an unchanged design.
/// Its physical response error must prevent convergence.
#[test]
fn a_feasible_stationary_prediction_still_needs_an_accurate_response() -> Result<()> {
    let model = Problem::new(
        vec![Design::new("x", array![0.]).bounds(array![-2.], array![2.])],
        vec![Discipline::new(
            "identity",
            vec!["x".into()],
            vec![Output::new("y", 1)],
            |u| Ok(u.to_owned()),
        )],
        vec![Term::new(vec!["y".into()], 1, |u| {
            Ok(u.mapv(|v| (v - 1.).powi(2)))
        })],
        vec![],
        vec![],
    )?;
    let method = Csso {
        fitter: Fitter::Custom {
            name: "constant".into(),
            fit: Some(Arc::new(|x, y| {
                Ok(Predictor::new(x.ncols(), y.ncols(), |_| Ok(array![1.])))
            })),
        },
        ..Default::default()
    };
    let result = coordinate(
        &model,
        Distributed::Csso(method),
        &Decomposition::shared(&model),
        array![0.].view(),
        &CoordinationOptions {
            max_iterations: 2,
            ..Default::default()
        },
    )?;
    assert!(!result.success);
    assert_eq!(result.status, "max_iterations");
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.objective_value(), Some(1.));
    Ok(())
}
