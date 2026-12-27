//! How can a random triangular basis find a valley between the axes?
//!
//! Lower triangular mesh adaptive direct search (LTMADS) polls both signs
//! of each basis vector. On a new mesh level, the solver draws one random
//! column and saves it for later visits. A triangular construction supplies
//! the other columns. Their nonzero diagonal keeps them independent.
//!
//! The cost is |3x - 4y| + (x - 4)^2 / 4. Both terms vanish at (4, 3).
//! At (0, 0), each coordinate move raises the cost. Three failed polls
//! reduce the spacing from 8 to 1/8. With seed 49, the fourth poll includes
//! (8, 6) in mesh units. This step stays on the valley floor.
//!
//! Try random_seed = 4. Compare the final cost and status with seed 49.
//! A small mesh can miss descent along the valley.
//! Run `cargo run -p designopt-examples --bin ltmads` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_point::{
    PatternSearchOptions, PatternSearchPoll, PointBounds, pattern_search,
    trajectory::RetainedTrajectory,
};
use ndarray::{ArrayView1, array};

fn objective(p: ArrayView1<'_, f64>) -> f64 {
    (3. * p[0] - 4. * p[1]).abs() + (p[0] - 4.).powi(2) / 4.
}
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("How does a triangular basis find a valley between the axes?")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let bounds = PointBounds::new(array![-16., -16.], array![16., 16.])?;
    let options = PatternSearchOptions {
        random_seed: 49,
        poll: PatternSearchPoll::Ltmads,
        initial_mesh_size: 0.25,
        complete_poll: true,
        ..Default::default()
    };
    let result = pattern_search(
        &mut |p: ArrayView1<'_, f64>| Ok(objective(p)),
        array![0., 0.].view(),
        &bounds.finite_box()?,
        &options,
        None,
    )?;
    explain_steps(&out, &bounds, &options, &result)?;

    show_path(
        &out,
        "LTMADS",
        &result.trajectory(),
        &bounds,
        objective,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &PointBounds,
    options: &PatternSearchOptions,
    result: &designopt_point::pattern_search::PatternSearchResult,
) -> Result<()> {
    let fourth = &result.history[3];
    let spacing = bounds.lengths()[0] * fourth.mesh_size;
    // At x = 8 mesh units, cancel the term 3x - 4y to stay on the valley floor.
    let valley_step = array![8., 3. * 8. / 4.] * spacing;
    say!(
        out,
        "Valley step if sampled {valley_step}, cost {}",
        objective(valley_step.view())
    );
    for trial in &fourth.poll_evaluations {
        say!(
            out,
            "Trial in mesh units {}   cost {}",
            (&trial.point - &fourth.starting_point) / spacing,
            trial.objective_value
        );
    }
    let distance = (result.point[0] - 4.).hypot(result.point[1] - 3.);
    say!(
        out,
        "Fourth design {}. Final design {}. Distance to (4,3) = {distance:.3e}.",
        fourth.point,
        result.point
    );
    if options.random_seed == 49
        && !(result.success && fourth.point == valley_step && distance < 1e-8)
    {
        return Err(DesignOptError::Numerical(
            "The illustrated fourth poll must enter the valley and lead to (4, 3).".into(),
        ));
    }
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
                "Iteration {}   design {}   cost {:.6e}",
                step.iteration,
                step.point,
                step.objective_value
            );
        }
    }
    Ok(())
}
