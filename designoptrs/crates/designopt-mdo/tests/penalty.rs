//! Check decomposition against hand-solvable costs and coupling constraints.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    CoordinationOptions, Decomposition, Design, Discipline, Distributed, Epd, Ipd, Output, Problem,
    Term, coordinate,
};
use ndarray::array;

// The disciplines prefer values one and three units above the lower bound.
// The second reads its shared copy or the first discipline's response.
fn preferences(shared: bool, offset: f64) -> Result<(Problem, Decomposition)> {
    let model = Problem::new(
        vec![Design::new("x", array![offset + 2.5]).bounds(array![offset], array![offset + 4.])],
        vec![
            Discipline::new(
                "first",
                vec!["x".into()],
                vec![
                    Output::new("a", 1)
                        .bounds(array![offset], array![offset + 4.])
                        .scale(array![2.]),
                ],
                |x| Ok(x.to_owned()),
            ),
            Discipline::new(
                "second",
                vec![if shared { "x" } else { "a" }.into()],
                vec![Output::new("b", 1)],
                |x| Ok(x.to_owned()),
            ),
        ],
        vec![
            Term::new(vec!["a".into()], 1, move |a| {
                Ok(a.mapv(|v| (v - offset - 1.).powi(2)))
            }),
            Term::new(vec!["b".into()], 1, move |b| {
                Ok(b.mapv(|v| (v - offset - 3.).powi(2)))
            }),
        ],
        vec![],
        vec![],
    )?;
    let mut assignment = Decomposition::shared(&model);
    assignment.objectives = vec![Some(0), Some(1)];
    if !shared {
        assignment.designs[0] = Some(0);
    }
    Ok((model, assignment))
}

/// A positive barrier leaves a copy gap even at the optimal shared design.
#[test]
fn exact_penalty_retains_first_barrier_gap() -> Result<()> {
    let (model, assignment) = preferences(true, 0.)?;
    let method = Distributed::Epd(Epd {
        weight: 3.,
        barrier: 0.16,
        ..Default::default()
    });
    let options = CoordinationOptions {
        max_iterations: 1,
        // The barrier meets its limit. Disagreement alone must prevent success.
        step_tolerance: 0.16,
        ..Default::default()
    };
    let run = coordinate(
        &model,
        method,
        &assignment,
        array![2.5, 2.5].view(),
        &options,
    )?;
    assert_eq!(run.status, "max_iterations");
    let first = &run.history[0];
    assert!((first.design[0] - 2.).abs() < 1e-5);
    // At the left minimizer the positive slack is 2/15 and the excess is 1/30.
    assert!((first.scaled_error - 0.1).abs() < 1e-5);
    let metric = |key: &str| {
        first
            .decisions
            .iter()
            .find(|item| item.label == key)
            .unwrap()
            .values[0]
    };
    assert!((metric("first slack") - 2. / 15.).abs() < 1e-5);
    assert!((metric("first excess") - 1. / 30.).abs() < 1e-5);
    assert!(!first.feasible && !run.success);
    Ok(())
}

/// The quadratic master must include both local costs and scaled target error.
#[test]
fn quadratic_penalty_reoptimizes_local_design_at_each_target() -> Result<()> {
    let (model, assignment) = preferences(false, 0.)?;
    let method = Distributed::Ipd(Ipd {
        weight: 4.,
        growth: 12.,
        ..Default::default()
    });
    let run = coordinate(
        &model,
        method,
        &assignment,
        array![2.5, 2.5].view(),
        &CoordinationOptions::default(),
    )?;
    // Weight four divided by scale squared gives (target - x)^2.
    let first = &run.history[0];
    assert!((first.design[0] - 5. / 3.).abs() < 1e-5);
    assert!((first.outputs[0] - 7. / 3.).abs() < 1e-5);
    assert!((first.scaled_error - 1. / 3.).abs() < 1e-5);
    let master = first
        .decisions
        .iter()
        .find(|item| item.label == "master value")
        .unwrap();
    assert!((master.values[0] - 4. / 3.).abs() < 1e-5);
    assert!(!first.feasible);
    assert!(run.success, "{}", run.status);
    assert!((run.objective_value().unwrap() - 2.).abs() < 1e-5);
    Ok(())
}

/// A high weight must not hide a slope by rounding each probe to the center.
#[test]
fn quadratic_penalty_resolves_a_shifted_design() -> Result<()> {
    for offset in [1e6, 1e7] {
        let (model, assignment) = preferences(true, offset)?;
        let run = coordinate(
            &model,
            Distributed::Ipd(Ipd {
                weight: 1e8,
                ..Default::default()
            }),
            &assignment,
            array![offset + 2.5, offset + 2.5].view(),
            &CoordinationOptions::default(),
        )?;
        assert!(run.success, "{}", run.status);
        assert!((run.objective_value().unwrap() - 2.).abs() < 1e-5);
    }
    Ok(())
}

/// A fixed incoming target violates an owned constraint at the first trial.
#[test]
fn input_copies_allow_an_infeasible_target_start() -> Result<()> {
    let problem = Problem::new(
        vec![Design::new("x", array![3.]).bounds(array![0.], array![4.])],
        vec![
            Discipline::new(
                "source",
                vec!["x".into()],
                vec![Output::new("a", 1).bounds(array![0.], array![4.])],
                |x| Ok(x.to_owned()),
            ),
            Discipline::new("sink", vec!["a".into()], vec![Output::new("b", 1)], |a| {
                Ok(2. * &a)
            }),
        ],
        vec![Term::new(vec!["b".into()], 1, |b| {
            Ok(b.mapv(|v| (v - 2.).powi(2)))
        })],
        vec![Term::new(vec!["a".into()], 1, |a| Ok(&a - 1.5))],
        vec![],
    )?;
    let mut owners = Decomposition::shared(&problem);
    owners.designs[0] = Some(0);
    owners.objectives[0] = Some(1);
    owners.inequalities[0] = Some(1);
    let solve = |method| {
        coordinate(
            &problem,
            method,
            &owners,
            array![3., 6.].view(),
            &CoordinationOptions::default(),
        )
    };
    let fixed = solve(Distributed::Ipd(Ipd::default()))?;
    assert_eq!(fixed.status, "subproblem_failed");
    for method in [
        Distributed::Ipd(Ipd {
            copy_inputs: true,
            ..Default::default()
        }),
        Distributed::Epd(Epd {
            copy_inputs: true,
            ..Default::default()
        }),
    ] {
        let run = solve(method)?;
        assert!(run.success, "{}", run.status);
        let last = run.final_observation.unwrap();
        let copies = &last
            .decisions
            .iter()
            .find(|row| row.label == "sink input copies")
            .unwrap()
            .values;
        // The constraint and callback must share one copy.
        assert_eq!(copies.len(), 1);
        assert!((copies[0] - last.outputs[0]).abs() <= 1e-6);
        assert!((last.design[0] - 1.).abs() < 1e-4);
    }
    Ok(())
}
