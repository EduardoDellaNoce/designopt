//! Retain a verified exchange when a later trial spends the last available row.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(dead_code)]
mod common;

use designopt_core::Result;
use designopt_mdo::{
    CoordinationOptions, Decomposition, Distributed, Qsd, coordinate, read_coordination_results,
    write_coordination_results,
};
use ndarray::array;
use std::path::PathBuf;

struct RecordedRun(PathBuf);

impl Drop for RecordedRun {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// A partial trial cannot be the final exchange, even when history is disabled.
#[test]
fn budget_preserves_previous_check() -> Result<()> {
    let model = common::sellar()?;
    let run = |limit| {
        let mut options = CoordinationOptions {
            max_discipline_rows: limit,
            max_system_evaluations: 500,
            ..Default::default()
        };
        options.history_options.retain_evaluations = false;
        coordinate(
            &model,
            Distributed::Qsd(Qsd::default()),
            &Decomposition::shared(&model),
            array![1., 1.].view(),
            &options,
        )
    };
    let initial = run(Some(0))?;
    assert_eq!(initial.feasible, None);
    assert_eq!(initial.work.total(), 0);
    let completed = run(None)?;
    assert!(completed.success);
    assert!(completed.history.is_empty());
    let partial = run(Some(completed.work.total() - 1))?;
    assert!(!partial.success);
    assert_eq!(partial.status, "max_discipline_rows");
    assert!(partial.final_observation.is_some());
    let file = RecordedRun(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("coordination-{}.json", std::process::id())),
    );
    write_coordination_results(&file.0, &partial)?;
    let saved = read_coordination_results(&file.0)?;
    assert_eq!(saved.objective_value(), partial.objective_value());
    assert_eq!(saved.feasible, partial.feasible);
    assert_eq!(saved.work.rows, partial.work.rows);
    let mut invalid = completed;
    let mut last = invalid.final_observation.clone().unwrap();
    last.objective_value += 1.;
    invalid.history.push(last);
    assert!(write_coordination_results(file.0.with_extension("invalid"), &invalid).is_err());
    Ok(())
}

/// A failed local solve after a feasible check still prevents success.
#[test]
fn archive_rejects_success_after_a_local_failure() -> Result<()> {
    use designopt_mdo::{Co1, Design, Discipline, LocalSolveOptions, Output, Problem, Term};
    let mut local = LocalSolveOptions::new(array![2.]);
    local.max_iterations = 0;
    let d = Discipline::implicit(
        "feedback",
        vec!["x".into(), "y".into()],
        vec![Output::new("y", 1)],
        vec![],
        |r| Ok((&r.column(2) - &r.column(0) - 0.5 * &r.column(1)).insert_axis(ndarray::Axis(1))),
    )
    .local_solve(local);
    let p = Problem::new(
        vec![Design::new("x", array![1.]).bounds(array![1.], array![1.])],
        vec![d],
        vec![Term::new(vec!["y".into()], 1, |r| Ok(r.to_owned()))],
        vec![],
        vec![],
    )?;
    let mut result = coordinate(
        &p,
        Distributed::Co1(Co1::default()),
        &Decomposition::shared(&p),
        array![2.].view(),
        &CoordinationOptions::default(),
    )?;
    assert_eq!(result.status, "local_solve_failed");
    assert_eq!(result.feasible, Some(true));
    let file = RecordedRun(
        PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("failed-run-{}.json", std::process::id())),
    );
    write_coordination_results(&file.0, &result)?;
    result.status = "converged".to_string();
    result.success = true;
    let altered = RecordedRun(file.0.with_extension("altered"));
    assert!(write_coordination_results(&altered.0, &result).is_err());
    Ok(())
}
