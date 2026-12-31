//! Check analytical target cascading (ATC) against a hand solution.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    Atc, CoordinationOptions, Decomposition, Design, Discipline, Distributed, Output, Problem,
    Term, check_hierarchy, coordinate,
};
use ndarray::array;

fn cart() -> Result<(Problem, Decomposition, Atc)> {
    let model = Problem::new(
        vec![Design::new("x", array![0.]).bounds(array![0.], array![5.])],
        vec![
            Discipline::new(
                "motor",
                vec!["x".into()],
                vec![Output::new("shaft", 1).bounds(array![0.], array![5.])],
                |x| Ok(x.to_owned()),
            ),
            Discipline::new(
                "gear",
                vec!["shaft".into()],
                vec![
                    Output::new("wheel", 1)
                        .bounds(array![0.], array![10.])
                        .scale(array![2.]),
                ],
                |u| Ok(2. * &u),
            ),
            Discipline::new(
                "body",
                vec!["wheel".into()],
                vec![Output::new("load", 1)],
                |u| Ok(&u / 2.),
            ),
        ],
        vec![
            Term::new(vec!["shaft".into()], 1, |u| {
                Ok(u.mapv(|v| 0.5 * (v - 1.).powi(2)))
            }),
            Term::new(vec!["shaft".into()], 1, |u| {
                Ok(u.mapv(|v| 0.5 * (v - 2.).powi(2)))
            }),
            Term::new(vec!["load".into()], 1, |u| {
                Ok(u.mapv(|v| 0.5 * (v - 3.).powi(2)))
            }),
        ],
        vec![],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&model);
    owners.designs[0] = Some(0);
    owners.objectives = vec![Some(0), Some(1), Some(2)];
    let atc = Atc {
        parents: Some(
            [
                ("motor", "drive"),
                ("gear", "drive"),
                ("body", "system"),
                ("drive", "system"),
            ]
            .into_iter()
            .map(|(a, b)| (a.into(), b.into()))
            .collect(),
        ),
        ..Default::default()
    };
    Ok((model, owners, atc))
}

/// Keep the internal shaft target in the drive and pass only wheel torque up.
/// Sending both to the root changes the first system update.
#[test]
fn three_levels_share_the_right_targets() -> Result<()> {
    let (model, owners, method) = cart()?;
    let result = coordinate(
        &model,
        Distributed::Atc(method),
        &owners,
        array![0., 0., 0.].view(),
        &CoordinationOptions {
            max_iterations: 100,
            ..Default::default()
        },
    )?;
    // The branch proposals for shaft torque are 1/2 and 2/3.
    // The drive and body propose wheel torques of 2/3 and 3.
    let first = &result.history[0];
    assert!(
        (first.outputs[0] - 7. / 12.).abs() < 1e-5,
        "{:?}",
        first.outputs
    );
    assert!(
        (first.outputs[1] - 11. / 6.).abs() < 1e-5,
        "{:?}",
        first.outputs
    );
    assert!(result.success, "{}", result.status);
    assert!((result.design().unwrap()[0] - 2.).abs() < 1e-5);
    assert!((result.objective_value().unwrap() - 1.).abs() < 1e-5);
    Ok(())
}

/// Reject cycles before a discipline runs. Parent traversal must terminate.
#[test]
fn reject_cyclic_parents() -> Result<()> {
    let (model, owners, mut method) = cart()?;
    method
        .parents
        .as_mut()
        .unwrap()
        .insert("drive".into(), "drive".into());
    assert!(check_hierarchy(&model, &owners, &method).is_err());
    Ok(())
}

/// Enforce the active system constraint even when no history is retained.
/// A fixed quadratic penalty alone leaves the optimum below the lower limit.
#[test]
fn projected_multiplier_enforces_a_system_inequality() -> Result<()> {
    let model = Problem::new(
        vec![Design::new("x", array![0.]).bounds(array![0.], array![2.])],
        vec![Discipline::new(
            "plant",
            vec!["x".into()],
            vec![Output::new("y", 1).bounds(array![0.], array![2.])],
            |x| Ok(x.to_owned()),
        )],
        vec![Term::new(vec!["y".into()], 1, |y| {
            Ok(y.mapv(|v| 0.5 * v * v))
        })],
        vec![Term::new(vec!["y".into()], 1, |y| Ok(1. - &y))],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&model);
    owners.designs[0] = Some(0);
    let mut options = CoordinationOptions {
        max_iterations: 100,
        ..Default::default()
    };
    options.history_options.history_limit = Some(0);
    let result = coordinate(
        &model,
        Distributed::Atc(Atc {
            growth: 1.,
            ..Default::default()
        }),
        &owners,
        array![0.].view(),
        &options,
    )?;
    assert!(result.success, "{}", result.status);
    assert!(result.history.is_empty());
    assert!((result.design().unwrap()[0] - 1.).abs() < 1e-5);
    Ok(())
}
