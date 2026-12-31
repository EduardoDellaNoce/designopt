//! Enhanced collaborative optimization (ECO) on two adjustable responses and Sellar.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(dead_code)]
mod common;

use designopt_core::Result;
use designopt_mdo::{
    CoordinationOptions, Decomposition, Design, Discipline, Distributed, Eco, EcoSensitivity,
    Output, Problem, SubproblemSolver, Term, coordinate,
};
use ndarray::{Axis, array};

fn adjustable() -> Result<Problem> {
    let discipline = |name: &str, adjustment: &str, output: &str| {
        Discipline::new(
            name,
            vec!["x".into(), adjustment.into()],
            vec![Output::new(output, 1)],
            |u| Ok(u.sum_axis(Axis(1)).insert_axis(Axis(1))),
        )
    };
    Problem::new(
        vec![
            Design::new("x", array![0.]).bounds(array![0.], array![4.]),
            Design::new("u", array![0.]).bounds(array![0.], array![0.5]),
            Design::new("v", array![0.]).bounds(array![0.], array![0.5]),
        ],
        vec![
            discipline("first", "u", "a"),
            discipline("second", "v", "b"),
        ],
        vec![Term::new(vec!["x".into()], 1, |u| {
            Ok(u.mapv(|x| (x - 1.).powi(2)))
        })],
        vec![
            Term::new(vec!["a".into()], 1, |a| Ok(1.5 - &a)),
            Term::new(vec!["b".into()], 1, |b| Ok(2.5 - &b)),
        ],
        vec![],
    )
}

/// At x = 0 the limited adjustments leave shortfalls of one and two.
/// The second requirement implies x >= 2, so the minimum cost is one.
#[test]
fn local_shortfalls_move_the_shared_design() -> Result<()> {
    let p = adjustable()?;
    let mut assignment = Decomposition::shared(&p);
    assignment.designs = vec![None, Some(0), Some(1)];
    assignment.inequalities = vec![Some(0), Some(1)];
    let result = coordinate(
        &p,
        Distributed::Eco(Eco::default()),
        &assignment,
        array![0., 0.].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(result.success, "{}", result.status);
    let first = &result.history[0];
    let slack = first
        .decisions
        .iter()
        .find(|d| d.label == "elastic")
        .unwrap();
    assert!((slack.values[0] - 3.).abs() < 1e-6);
    assert!((first.design[0] - 2.).abs() < 1e-5);
    assert!((result.objective_value().unwrap() - 1.).abs() < 1e-5);
    Ok(())
}

/// At a fixed target a, the local optimum u = a - x has slopes (-1, 1, 0).
/// Redundant active slacks would make this sensitivity singular.
#[test]
fn response_sensitivity_tracks_a_local_adjustment() -> Result<()> {
    let p = Problem::new(
        vec![
            Design::new("x", array![1.]).bounds(array![0.], array![4.]),
            Design::new("u", array![0.5]).bounds(array![0.], array![4.]),
        ],
        vec![
            Discipline::new(
                "first",
                vec!["x".into(), "u".into()],
                vec![Output::new("a", 1)],
                |r| Ok(r.sum_axis(Axis(1)).insert_axis(Axis(1))),
            ),
            Discipline::new("second", vec!["a".into()], vec![Output::new("b", 1)], |r| {
                Ok(r.to_owned())
            }),
        ],
        vec![Term::new(vec!["x".into(), "a".into()], 1, |r| {
            Ok(
                r.map_axis(Axis(1), |u| (u[0] - 1.).powi(2) + (u[1] - 2.).powi(2))
                    .insert_axis(Axis(1)),
            )
        })],
        vec![],
        vec![],
    )?;
    let mut assignment = Decomposition::shared(&p);
    assignment.designs = vec![None, Some(0)];
    let result = coordinate(
        &p,
        Distributed::Eco(Eco {
            model_couplings: true,
            sensitivity: EcoSensitivity::Kkt,
            ..Default::default()
        }),
        &assignment,
        array![2., 2.].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(result.success, "{}", result.status);
    let slope = &result.history[0]
        .decisions
        .iter()
        .find(|d| d.label == "optimized_slopes:0")
        .unwrap()
        .values;
    for (v, expected) in slope.iter().zip([-1., 1., 0.]) {
        assert!((v - expected).abs() < 1e-6);
    }
    Ok(())
}

/// Response copies must match both Sellar disciplines at the active lower limit.
#[test]
fn response_models_recover_sellar_limit() -> Result<()> {
    let p = common::sellar()?;
    let mut assignment = Decomposition::shared(&p);
    let mut options = CoordinationOptions::default();
    for discipline in ["first", "second"] {
        options.discipline_solvers.insert(
            discipline.into(),
            SubproblemSolver::SqpWithRetry {
                max_iterations: 300,
                objective_tolerance: 1e-14,
                initial_radius: 0.1,
                final_radius: 1e-7,
            },
        );
    }
    for upper_owner in [0, 1] {
        assignment.inequalities = vec![Some(0), Some(upper_owner)];
        let result = coordinate(
            &p,
            Distributed::Eco(Eco {
                model_couplings: true,
                elastic_weight: 20.,
                ..Eco::default()
            }),
            &assignment,
            array![1., 1.].view(),
            &options,
        )?;
        assert!(
            result.success,
            "{} after {} iterations, {:?}",
            result.status,
            result.history.len(),
            result.objective_value()
        );
        assert!((result.objective_value().unwrap() - 3.183394).abs() < 1e-5);
    }
    Ok(())
}
