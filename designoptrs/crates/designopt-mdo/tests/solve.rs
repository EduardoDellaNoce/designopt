//! Check solver coordinates and feasibility against a known physical optimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    Architecture, Design, Discipline, Input, Output, Problem, SolveOptions, Term, solve,
};
use ndarray::array;

fn twice_model(bound_only: bool) -> Result<Problem> {
    let upper = if bound_only { 1.0 } else { 3.0 };
    let x = Design::new("x", array![0.25])
        .bounds(array![-2.0], array![upper])
        .scale(array![2.0]);
    let twice = Discipline::new(
        "twice",
        vec![Input::from("x")],
        vec![Output::new("y", 1)],
        |rows| Ok(&rows * 2.0),
    )
    .jacobian(|_| Ok(array![[2.0]]));
    let cost = Term::new(vec![Input::from("y")], 1, |rows| {
        Ok(rows.mapv(|y| (y - 4.0).powi(2)))
    })
    .jacobian(|y| Ok(array![[2.0 * (y[0] - 4.0)]]));
    let inequalities = if bound_only {
        vec![]
    } else {
        vec![
            Term::new(vec![Input::from("y")], 1, |rows| Ok(&rows - 2.0))
                .jacobian(|_| Ok(array![[1.0]])),
        ]
    };
    Problem::new(vec![x], vec![twice], vec![cost], inequalities, vec![])
}

/// A bound on x and a constraint on y = 2x must give the same physical endpoint.
#[test]
fn active_limits_with_analytical_and_numerical_derivatives() -> Result<()> {
    for bound_only in [false, true] {
        let problem = twice_model(bound_only)?;
        for analytical in [false, true] {
            let options = SolveOptions {
                analytical,
                ..Default::default()
            };
            let run = solve(&problem, Architecture::Mdf, array![0.5].view(), &options)?;
            assert!(
                run.success,
                "bound_only={bound_only} analytical={analytical} {}",
                run.status
            );
            assert_eq!(run.feasible, Some(true));
            assert!((run.design().unwrap()[0] - 1.0).abs() < 1e-6);
            assert!((run.objective_value().unwrap() - 4.0).abs() < 1e-5);
        }
    }
    Ok(())
}

/// The first derivative must respect the same row limit as the initial analysis.
#[test]
fn one_row_cannot_pay_for_a_model_and_its_jacobian() -> Result<()> {
    let options = SolveOptions {
        analytical: true,
        max_discipline_rows: Some(1),
        ..Default::default()
    };
    let run = solve(
        &twice_model(false)?,
        Architecture::Mdf,
        array![0.5].view(),
        &options,
    )?;
    assert!(!run.success);
    assert_eq!(run.status, "max_discipline_rows");
    assert_eq!(run.work.total(), 1);
    Ok(())
}

/// A reservation for a later parallel call must not hide an earlier model error.
#[test]
fn callback_failure_precedes_row_limit() -> Result<()> {
    let problem = Problem::new(
        vec![Design::new("x", array![1.])],
        vec![
            Discipline::new("first", vec!["x".into()], vec![Output::new("y", 1)], |_| {
                Ok(array![[1., 2.]])
            }),
            Discipline::new("second", vec!["x".into()], vec![Output::new("z", 1)], |x| {
                Ok(x.to_owned())
            }),
        ],
        vec![Term::new(vec!["y".into()], 1, |y| Ok(y.to_owned()))],
        vec![],
        vec![],
    )?;
    let options = SolveOptions {
        max_discipline_rows: Some(1),
        analysis: designopt_mdo::AnalysisOptions {
            workers: 2,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = solve(&problem, Architecture::Mdf, array![1., 1.].view(), &options);
    assert!(
        matches!(result, Err(designopt_core::DesignOptError::Evaluation(_))),
        "{result:?}"
    );
    Ok(())
}
