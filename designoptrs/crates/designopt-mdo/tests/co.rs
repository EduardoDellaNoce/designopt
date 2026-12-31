//! Collaborative optimization (CO) with two independent feasible projections.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    Co1, Co2, CoordinationOptions, Decomposition, Design, Discipline, Distributed, Output, Problem,
    SubproblemSolver, Term, coordinate,
};
use ndarray::array;

// Each local interval excludes part of the shared design range.
// Their intersection is [1, 3]. The system cost has its minimum at 2.
fn interval() -> Result<(Problem, Decomposition)> {
    let model = Problem::new(
        vec![Design::new("x", array![-1.]).bounds(array![-2.], array![4.])],
        vec![
            Discipline::new("first", vec!["x".into()], vec![Output::new("a", 1)], |x| {
                Ok(x.to_owned())
            }),
            Discipline::new("second", vec!["x".into()], vec![Output::new("b", 1)], |x| {
                Ok(&x * 2.)
            }),
        ],
        vec![Term::new(vec!["x".into()], 1, |x| {
            Ok(x.mapv(|v| (v - 2.).powi(2)))
        })],
        vec![
            Term::new(vec!["a".into()], 1, |a| Ok(1. - &a)),
            Term::new(vec!["b".into()], 1, |b| Ok(&b - 6.)),
        ],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&model);
    owners.inequalities = vec![Some(0), Some(1)];
    Ok((model, owners))
}

/// Both forms must project the first proposal and verify the shared solution.
#[test]
fn overlapping_feasible_intervals() -> Result<()> {
    let (model, owners) = interval()?;
    for method in [
        Distributed::Co1(Co1 {
            relaxation: 0.,
            relaxation_schedule: vec![0.1],
        }),
        Distributed::Co2(Co2::default()),
    ] {
        let run = coordinate(
            &model,
            method,
            &owners,
            array![0., 0.].view(),
            &CoordinationOptions {
                max_system_evaluations: 1000,
                discipline_solvers: ["first", "second"]
                    .into_iter()
                    .map(|name| {
                        (
                            name.into(),
                            SubproblemSolver::Cobyqa {
                                max_iterations: 400,
                                initial_radius: 0.5,
                                final_radius: 1e-8,
                            },
                        )
                    })
                    .collect(),
                ..Default::default()
            },
        )?;
        let first = &run.history[0];
        assert!((first.scaled_error - 2.).abs() < 1e-5);
        assert!(run.success, "{} {:?}", run.status, run.design());
        assert!((run.design().unwrap()[0] - 2.).abs() < 1e-5);
    }
    Ok(())
}

/// Reject access to a private design before starting any projection.
#[test]
fn inaccessible_design_is_invalid() -> Result<()> {
    let (model, mut owners) = interval()?;
    owners.designs[0] = Some(0);
    let result = coordinate(
        &model,
        Distributed::Co1(Co1::default()),
        &owners,
        array![0., 0.].view(),
        &CoordinationOptions::default(),
    );
    assert!(matches!(
        result,
        Err(designopt_core::DesignOptError::InvalidInput(_))
    ));
    Ok(())
}

/// A small squared distance can conceal an unacceptable physical discrepancy.
#[test]
fn squared_agreement_cannot_certify_unsquared_feasibility() -> Result<()> {
    let model = Problem::new(
        vec![Design::new("x", array![0.]).bounds(array![0.], array![0.])],
        vec![Discipline::new(
            "first",
            vec!["x".into()],
            vec![Output::new("a", 1).bounds(array![0.], array![0.])],
            |x| Ok(&x + 1e-4),
        )],
        vec![Term::new(vec!["a".into()], 1, |a| Ok(a.to_owned()))],
        vec![],
        vec![],
    )?;
    let run = coordinate(
        &model,
        Distributed::Co2(Co2::default()),
        &Decomposition::shared(&model),
        array![0.].view(),
        &CoordinationOptions::default(),
    )?;
    assert_eq!(run.status, "verification_failed");
    assert_eq!(run.feasible, Some(false));
    assert!(!run.success);
    Ok(())
}

/// A private design can move freely to match a system response target.
#[test]
fn keep_the_projected_private_design() -> Result<()> {
    let model = Problem::new(
        vec![Design::new("x", array![0.]).bounds(array![0.], array![2.])],
        vec![Discipline::new(
            "first",
            vec!["x".into()],
            vec![Output::new("a", 1).bounds(array![1.], array![1.])],
            |x| Ok(x.to_owned()),
        )],
        vec![Term::new(vec!["a".into()], 1, |a| Ok(a.to_owned()))],
        vec![],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&model);
    owners.designs[0] = Some(0);
    let run = coordinate(
        &model,
        Distributed::Co1(Co1::default()),
        &owners,
        array![1.].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(run.success, "{}", run.status);
    assert!((run.design().unwrap()[0] - 1.).abs() < 1e-6);
    Ok(())
}
