//! Analytic checks for asymmetric suboptimization and independent subspaces.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    Aso, CoordinationOptions, Decomposition, Design, Discipline, Distributed, Mdois, Output,
    Problem, Term, coordinate,
};
use ndarray::{Axis, array};

#[allow(dead_code)]
mod common;

/// Sellar's optimum activates a local design bound and a system inequality.
#[test]
fn aso_handles_a_bound_active_local_optimum() -> Result<()> {
    let model = common::sellar()?;
    let mut owners = Decomposition::shared(&model);
    owners.designs[2] = Some(0);
    let options = CoordinationOptions {
        max_system_evaluations: 500,
        ..Default::default()
    };
    let result = coordinate(
        &model,
        Distributed::Aso(Aso::new("first")),
        &owners,
        array![1., 1.].view(),
        &options,
    )?;
    assert!(result.success, "{} {:?}", result.status, result.design());
    let last = result.final_observation.unwrap();
    assert!((last.design[0] - 1.97763888).abs() < 1e-5);
    assert!(last.design[1] < 1e-5 && last.design[2] < 1e-5);
    assert!((last.objective_value - 3.18339395).abs() < 1e-5);
    Ok(())
}

fn feedback(name: &str, x: &str, input: &str, output: &str) -> Discipline {
    Discipline::new(
        name,
        vec![x.into(), input.into()],
        vec![Output::new(output, 1)],
        |rows| Ok((&rows.column(0) + &(&rows.column(1) * 0.25)).insert_axis(Axis(1))),
    )
}

fn embedded_model(initial: f64) -> Result<Problem> {
    Problem::new(
        vec![
            Design::new("x", array![initial]).bounds(array![-1.], array![4.]),
            Design::new("z", array![1.]).bounds(array![-4.], array![4.]),
        ],
        vec![
            feedback("first", "x", "b", "a"),
            Discipline::new(
                "second",
                vec!["z".into()],
                vec![Output::new("b", 1)],
                |rows| Ok(rows.to_owned()),
            ),
        ],
        vec![Term::new(vec!["a".into(), "b".into()], 1, |rows| {
            Ok(rows
                .map_axis(Axis(1), |r| (r[0] - 2.).powi(2) + r[1].powi(2))
                .insert_axis(Axis(1)))
        })],
        vec![Term::new(vec!["a".into(), "b".into()], 1, |rows| {
            Ok((&rows.column(0) * 0.5 - rows.column(1)).insert_axis(Axis(1)))
        })],
        vec![],
    )
}

/// A zero multiplier at a change of active set makes the branch derivative ambiguous.
#[test]
fn aso_reports_unavailable_sensitivity_at_a_switch() -> Result<()> {
    let model = embedded_model(0.)?;
    let mut owners = Decomposition::shared(&model);
    owners.designs[1] = Some(1);
    owners.inequalities[0] = Some(1);
    let result = coordinate(
        &model,
        Distributed::Aso(Aso::new("second")),
        &owners,
        array![0., 0.].view(),
        &CoordinationOptions::default(),
    )?;
    assert_eq!(result.status, "sensitivity_unavailable");
    assert!(!result.success);
    Ok(())
}

/// The active constraint makes the optimal local design a function of the outer design.
#[test]
fn aso_differentiates_the_embedded_optimum_through_feedback() -> Result<()> {
    let model = embedded_model(0.875)?;
    let mut owners = Decomposition::shared(&model);
    owners.designs[1] = Some(1);
    owners.inequalities[0] = Some(1);
    let result = coordinate(
        &model,
        Distributed::Aso(Aso::new("second")),
        &owners,
        array![0., 0.].view(),
        &CoordinationOptions::default(),
    )?;
    assert!(result.success, "{} {:?}", result.status, result.design());
    // z = b = a/2 and a = x + b/4 imply z = 4x/7.
    let first = &result.history[0];
    let decision = |label| {
        first
            .decisions
            .iter()
            .find(|d| d.label == label)
            .unwrap()
            .values[0]
    };
    assert!((decision("local_derivative") - 4. / 7.).abs() < 1e-5);
    assert!((decision("gradient") + 12. / 7.).abs() < 1e-5);
    let last = result.final_observation.unwrap();
    assert!((last.design[0] - 1.4).abs() < 1e-5);
    assert!((last.design[1] - 0.8).abs() < 1e-5);
    assert!((last.objective_value - 0.8).abs() < 1e-6);
    Ok(())
}

/// Both optimizers must see the same incoming responses, even when the first solution changes.
#[test]
fn mdois_rechecks_a_simultaneous_update_before_accepting_it() -> Result<()> {
    let model = Problem::new(
        ["x", "z"]
            .map(|v| Design::new(v, array![0.]).bounds(array![0.], array![2.]))
            .to_vec(),
        vec![
            feedback("first", "x", "b", "a"),
            feedback("second", "z", "a", "b"),
        ],
        ["x", "z"]
            .map(|v| Term::new(vec![v.into()], 1, |rows| Ok(rows.to_owned())))
            .into(),
        ["a", "b"]
            .map(|v| Term::new(vec![v.into()], 1, |rows| Ok(4. / 3. - &rows)))
            .into(),
        vec![],
    )?;
    let mut owners = Decomposition::shared(&model);
    let solve = |owners: &Decomposition| {
        coordinate(
            &model,
            Distributed::Mdois(Mdois::default()),
            owners,
            array![0., 0.].view(),
            &CoordinationOptions::default(),
        )
    };
    assert!(solve(&owners).is_err());
    owners.designs = vec![Some(0), Some(1)];
    owners.objectives = owners.designs.clone();
    owners.inequalities = owners.designs.clone();
    let result = solve(&owners)?;
    assert!(result.success, "{} {:?}", result.status, result.design());
    for x in &result.history[0].design {
        assert!((x - 4. / 3.).abs() < 1e-6);
    }
    for x in &result.history[1].design {
        assert!((x - 8. / 9.).abs() < 1e-6);
    }
    assert!(!result.history[1].feasible);
    assert!((result.history[1].violation - 4. / 27.).abs() < 1e-6);
    let last = result.final_observation.unwrap();
    assert!((last.objective_value - 2.).abs() < 1e-5);
    Ok(())
}
