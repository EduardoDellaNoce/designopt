//! Quasiseparable decomposition (QSD) with and without free local designs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(dead_code)]
mod common;

use designopt_core::Result;
use designopt_mdo::{
    CoordinationOptions, Decomposition, Design, Discipline, Distributed, Output, Problem, Qsd,
    Term, coordinate,
};
use ndarray::array;

/// At budget 6 the slacks (6-x)/2 and (x-1)/3 cross at x = 4.
/// The system can then reduce the budget to 1 without violating x >= 1.
#[test]
fn margin_balances_scaled_cost_and_requirement() -> Result<()> {
    let p = Problem::new(
        vec![Design::new("x", array![2.]).bounds(array![0.], array![8.])],
        vec![Discipline::new(
            "local",
            vec!["x".into()],
            vec![Output::new("y", 1)],
            |x| Ok(x.to_owned()),
        )],
        vec![Term::new(vec!["y".into()], 1, |y| Ok(y.to_owned()))],
        vec![Term::new(vec!["x".into()], 1, |x| Ok(1. - &x))],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&p);
    owners.designs[0] = Some(0);
    owners.objectives[0] = Some(0);
    owners.inequalities[0] = Some(0);
    let qsd = Qsd {
        initial_budgets: Some(vec![6.]),
        objective_scales: Some(vec![2.]),
        inequality_scales: Some(vec![3.]),
    };
    let run = coordinate(
        &p,
        Distributed::Qsd(qsd),
        &owners,
        array![0.].view(),
        &CoordinationOptions {
            max_system_evaluations: 500,
            ..Default::default()
        },
    )?;
    assert!((run.history[0].design[0] - 4.).abs() < 1e-6);
    let margins = run.history[0]
        .decisions
        .iter()
        .find(|d| d.label == "margins")
        .expect("Record the change in local slack when the budget changes.");
    assert!((margins.values[0] - 1.).abs() < 1e-6);
    assert!(run.success, "{}", run.status);
    assert!((run.design().unwrap()[0] - 1.).abs() < 1e-5);
    Ok(())
}

/// A system trial can correct a target that a fixed local design cannot match.
#[test]
fn fixed_subsystems_return_equations_to_the_system() -> Result<()> {
    let p = common::sellar()?;
    let run = coordinate(
        &p,
        Distributed::Qsd(Qsd::default()),
        &Decomposition::shared(&p),
        array![1., 1.].view(),
        &CoordinationOptions {
            max_system_evaluations: 2000,
            ..Default::default()
        },
    )?;
    assert!(!run.history[0].feasible);
    assert!(run.success, "{}", run.status);
    assert_eq!(run.feasible, Some(true));
    assert!((run.objective_value().unwrap() - 3.18339395).abs() < 1e-5);
    Ok(())
}
