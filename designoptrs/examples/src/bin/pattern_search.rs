//! Which neighbor should pattern search try next?
//!
//! A poll compares nearby designs. Start at (-3, 1) on the elliptical bowl.
//! A mesh size of 10% of each bound width lets us move one unit along either
//! axis. The cost starts at 20. Moving up costs 16 and moving right costs 13.
//! A complete poll takes the better move. Success doubles the mesh size.
//! A failed poll halves it. A small mesh alone cannot prove optimality.
//!
//! Try `complete_poll: false`. Which improvement comes first? Compare the
//! number of objective evaluations and the distance to (1, 2).
//! Run `cargo run -p designopt-examples --bin pattern_search` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_path, say};
use designopt_point::{
    PatternSearchOptions, PointBounds, pattern_search, trajectory::RetainedTrajectory,
};
use ndarray::{ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Which neighbor should pattern search try next?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let start = array![-3.0, 1.0];
    let options = PatternSearchOptions {
        complete_poll: true,
        ..Default::default()
    };
    let result = pattern_search(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        start.view(),
        &bounds.finite_box()?,
        &options,
        None,
    )?;
    explain_steps(&out, &bounds, &start, &options, &result)?;

    let target = array![1.0, 2.0];
    let error = &result.point - &target;
    let distance = error.dot(&error).sqrt();
    say!(
        out,
        "Final design {}   cost {:.5e}   distance to {} = {distance:.3e}",
        result.point,
        bowl(result.point.view()),
        target
    );
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    if out.diagnostics() {
        for step in &result.history {
            say!(
                out,
                "Poll {}   mesh {:.4e}   accepted {}   cost {:.5e}",
                step.iteration,
                step.mesh_size,
                step.accepted,
                step.objective_value
            );
        }
    }
    show_path(
        &out,
        "Pattern search",
        &result.trajectory(),
        &bounds,
        bowl,
        &[],
    )?;
    if !result.success || !distance.is_finite() || distance > 1e-5 {
        return Err(DesignOptError::Numerical(
            "The solver did not converge to the known minimum.".into(),
        ));
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &PointBounds,
    start: &ndarray::Array1<f64>,
    options: &PatternSearchOptions,
    result: &designopt_point::pattern_search::PatternSearchResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("The lesson needs a poll.".into()))?;

    // All four coordinate moves fit inside the box at this start.
    let width = bounds.lengths();
    let mut best = start.clone();
    for (axis, sign) in [(0, -1.0), (1, -1.0), (1, 1.0), (0, 1.0)] {
        let mut neighbor = start.clone();
        neighbor[axis] += sign * options.initial_mesh_size * width[axis];
        let cost = bowl(neighbor.view());
        say!(out, "Neighbor {neighbor} costs {cost}.");
        if cost < bowl(best.view()) {
            best = neighbor;
        }
    }
    say!(
        out,
        "Best of all four {best}. Recorded move to {} after {} evaluations.",
        first.point,
        first.n_poll_evaluations
    );
    say!(
        out,
        "Mesh size changed from {:.1}% to {:.1}%.",
        100.0 * first.mesh_size,
        100.0 * first.next_mesh_size
    );
    if options.complete_poll && first.point != best {
        return Err(DesignOptError::Numerical(
            "The complete poll missed its best neighbor.".into(),
        ));
    }
    Ok(())
}
