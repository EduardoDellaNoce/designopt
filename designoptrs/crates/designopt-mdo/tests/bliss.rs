//! Bilevel integrated system synthesis (BLISS) and post-optimality derivatives.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../examples/support/sellar.rs"]
mod common;

use designopt_core::Result;
use designopt_mdo::{
    Bliss, CoordinationOptions, Decomposition, Design, Discipline, Distributed, Output, Problem,
    Term, Values, coordinate, optimal_sensitivity,
};
use ndarray::{Axis, array};

/// Retain the local response region even when the shared objective prefers the opposite move.
#[test]
fn shared_step_follows_the_moving_local_optimum() -> Result<()> {
    // At fixed t, the local optimum is u=2t. Hence u-t increases with t.
    let p = Problem::new(
        vec![
            Design::new("t", array![1.5]).bounds(array![0.], array![2.]),
            Design::new("u", array![3.]).bounds(array![-1.], array![5.]),
        ],
        vec![Discipline::new(
            "first",
            vec!["t".into(), "u".into()],
            vec![Output::new("a", 1)],
            |u| Ok(u.sum_axis(Axis(1)).insert_axis(Axis(1))),
        )],
        vec![Term::new(vec!["u".into(), "t".into()], 1, |u| {
            Ok((&u.column(0) - &u.column(1)).insert_axis(Axis(1)))
        })],
        vec![Term::new(vec!["t".into(), "a".into()], 1, |u| {
            Ok((&u.column(0) * 3. - u.column(1)).insert_axis(Axis(1)))
        })],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&p);
    owners.designs[1] = Some(0);
    owners.inequalities[0] = Some(0);
    let r = coordinate(
        &p,
        Distributed::Bliss(Bliss::default()),
        &owners,
        array![4.5].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(r.success, "{}", r.status);
    assert!((r.history[0].design[0] - 1.).abs() < 1e-7);
    assert!(r.design().unwrap().iter().all(|v| v.abs() < 1e-7));
    Ok(())
}

/// A tied active basis needs a separate stationarity check at the verified Sellar design.
#[test]
fn verify_stationarity_when_local_bounds_coincide() -> Result<()> {
    let p = common::sellar()?;
    let mut owners = Decomposition::shared(&p);
    owners.designs[2] = Some(0);
    let r = coordinate(
        &p,
        Distributed::Bliss(Bliss {
            stationarity_tolerance: Some(1e-7),
            ..Default::default()
        }),
        &owners,
        array![1., 1.].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(r.success, "{} {:?} {:?}", r.status, r.design(), r.pending);
    assert!((r.objective_value().unwrap() - 3.183394).abs() < 1e-6);
    Ok(())
}

fn check_corner(t: f64, u: f64, weight: f64, stationary: bool) -> Result<()> {
    // At t + u = 1, the cost is 1 + (weight - 1) u.
    let p = Problem::new(
        vec![
            Design::new("t", array![t]).bounds(array![0.], array![2.]),
            Design::new("u", array![u]).bounds(array![0.], array![2.]),
        ],
        vec![Discipline::new(
            "local",
            vec!["t".into(), "u".into()],
            vec![Output::new("a", 1)],
            |u| Ok(u.sum_axis(Axis(1)).insert_axis(Axis(1))),
        )],
        vec![Term::new(vec!["t".into(), "u".into()], 1, move |u| {
            Ok((&u.column(0) + &u.column(1) * weight).insert_axis(Axis(1)))
        })],
        vec![Term::new(vec!["a".into()], 1, |a| Ok(1. - &a))],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&p);
    owners.designs[1] = Some(0);
    let r = coordinate(
        &p,
        Distributed::Bliss(Bliss {
            stationarity_tolerance: Some(1e-7),
            ..Default::default()
        }),
        &owners,
        array![t + u].view(),
        &CoordinationOptions::default(),
    )?;
    assert_eq!(r.feasible, Some(true));
    assert_eq!(r.success, stationary);
    if !stationary {
        assert_eq!(r.status, "sensitivity_unavailable");
    }
    Ok(())
}

/// Starting at the corner and reaching it must require the same nonnegative multipliers.
#[test]
fn corner_requires_nonnegative_multipliers() -> Result<()> {
    for (t, u) in [(1.5, 0.25), (1., 0.)] {
        check_corner(t, u, 2., true)?;
        check_corner(t, u, 0.5, false)?;
    }
    Ok(())
}

/// Differentiate an equality, moving inequality, fixed bound and free coordinate together.
#[test]
fn sensitivity_of_a_moving_active_limit() -> Result<()> {
    // For p > 0 the optimum is (p,0,0,p^2), with cost p^2 + 1.
    let r = optimal_sensitivity(
        |x, p| {
            let shift = x - &array![2. * p[0], 0., -1., p[0].powi(2)];
            Ok(Values {
                cost: shift.dot(&shift),
                inequalities: array![x[0] - p[0]],
                equalities: array![x[0] + x[1] - p[0]],
            })
        },
        &array![1., 0., 0., 1.],
        &array![1.],
        (&array![-3., -3., 0., -3.], &array![3., 3., 3., 3.]),
        1e-5,
        1e-4,
    )?;
    assert!(
        (&r.dx_dp.column(0) - &array![1., 0., 0., 2.])
            .iter()
            .all(|v| v.abs() < 1e-6)
    );
    assert!((r.df_dp[0] - 2.).abs() < 1e-7);
    assert_eq!(r.active, ["equality[0]", "inequality[0]", "lower[2]"]);
    assert!(
        (&r.multipliers - &array![0., 2., 2.])
            .iter()
            .all(|v| v.abs() < 1e-7)
    );
    Ok(())
}

/// Flat or negative tangent curvature cannot establish a regular minimum.
#[test]
fn reject_flat_stationary_point() {
    let result = optimal_sensitivity(
        |_, _| Ok(Values::cost(1.)),
        &array![0.],
        &array![1.],
        (&array![-1.], &array![1.]),
        1e-5,
        1e-4,
    );
    assert!(result.is_err());
}
