//! Compare four ways to enforce the same two feedback equations.
//!
//! Substitution gives a = 4x/3 and b = 5x/3. The constraint b >= 5
//! requires x >= 3. The cost x² + (a/2)² increases with positive x,
//! so the minimum is 13 at x = 3. Compare the work spent reaching it.
//!
//! Run with `--output NEW_DIRECTORY` to save each run and draw the
//! checks from its reopened results. Each discipline row is one sample
//! evaluated by one discipline. The multidisciplinary feasible (MDF)
//! formulation uses the inner feedback
//! tolerance (1e-10 here). The others use the optimization tolerance (1e-6).
//! A mark at or below the line meets that tolerance. Only a green
//! square also passes the remaining requirements.
//! An incomplete check spends rows without adding a marker. A solver
//! probe can meet all requirements without becoming an accepted iterate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "support/output.rs"]
mod output;
mod support;

use designopt_mdo::{
    Architecture, Design, Discipline, Output, Problem, SolveOptions, Term, read_results, solve,
    write_results,
};
use ndarray::{Axis, array};

fn feedback() -> designopt_core::Result<Problem> {
    let x = Design::new("x", array![4.]).bounds(array![0.], array![6.]);
    let first = Discipline::new(
        "first",
        vec!["x".into(), "b".into()],
        vec![Output::new("a", 1)],
        |u| Ok((&u.column(0) + &(&u.column(1) * 0.2)).insert_axis(Axis(1))),
    )
    .algebraic();
    let second = Discipline::new(
        "second",
        vec!["x".into(), "a".into()],
        vec![Output::new("b", 1)],
        |u| Ok((&u.column(0) + &(&u.column(1) * 0.5)).insert_axis(Axis(1))),
    )
    .algebraic();
    let cost = Term::new(vec!["x".into(), "a".into()], 1, |u| {
        Ok(u.map_axis(Axis(1), |r| r[0].powi(2) + (r[1] / 2.).powi(2))
            .insert_axis(Axis(1)))
    });
    let limit = Term::new(vec!["b".into()], 1, |u| Ok(5. - &u));
    Problem::new(
        vec![x],
        vec![first, second],
        vec![cost],
        vec![limit],
        vec![],
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = output::directory()?;
    let problem = feedback()?;
    for method in Architecture::ALL {
        let run = solve(
            &problem,
            method,
            array![4., 5.].view(),
            &SolveOptions::default(),
        )?;
        let name = method.as_str();
        if let Some(dir) = &output {
            let path = dir.join(format!("{name}.json"));
            write_results(&path, &run)?;
            let saved = read_results(path)?;
            support::plot_progress("Linear feedback", &saved)?
                .write(dir.join(format!("{name}.svg")))?;
        }
        if !run.success {
            return Err(format!("{name} stopped with {}", run.status).into());
        }
        let x = run.design().ok_or("missing final design")?[0];
        let cost = run.objective_value().ok_or("missing final cost")?;
        println!(
            "{name:4}  x = {x:.7}  cost = {cost:.7}  rows = {}",
            run.work.total()
        );
    }
    Ok(())
}
