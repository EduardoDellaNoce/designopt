//! Why does Nelder-Mead move beyond the reflected vertex?
//!
//! A simplex in two dimensions is a triangle. Start at (-3, 1) on the bowl.
//! The other vertices lie half a unit toward each coordinate's farther bound.
//! Reflect the worst vertex (-3, 0.5) through the midpoint of the opposite edge.
//! The resulting cost of 13.25 beats the best vertex cost of 16.25. Doubling
//! the distance from the midpoint lowers the cost further. This expansion
//! replaces the worst vertex. Poor reflections can lead to contraction or shrinkage.
//!
//! Try `expansion: 5.0`. Which trial wins now? The path follows the best vertex.
//! Run `cargo run -p designopt-examples --bin nelder_mead` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_path, say};
use designopt_point::{
    PointBounds,
    nelder_mead::{NelderMeadOptions, nelder_mead},
    trajectory::RetainedTrajectory,
};
use ndarray::{ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Why does Nelder-Mead move beyond the reflected vertex?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let start = array![-3.0, 1.0];
    let options = NelderMeadOptions {
        expansion: 2.0,
        ..Default::default()
    };
    let result = nelder_mead(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        start.view(),
        &bounds,
        None,
        &options,
        None,
    )?;
    explain_steps(&out, &options, &result)?;

    let target = array![1.0, 2.0];
    let error = &result.point - &target;
    let distance = error.dot(&error).sqrt();
    say!(
        out,
        "Final design {:.7}   cost {:.5e}   distance to {} = {distance:.3e}",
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
                "Iteration {}   {}   diameter {:.4e}   cost {:.5e}",
                step.iteration,
                step.operation.as_str(),
                step.simplex_diameter,
                step.objective_value
            );
        }
    }
    show_path(
        &out,
        "Nelder-Mead",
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
    options: &NelderMeadOptions,
    result: &designopt_point::nelder_mead::NelderMeadResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("The lesson needs a simplex update.".into()))?;
    let vertices = first
        .starting_simplex
        .as_ref()
        .expect("simplex retained by default");
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| bowl(vertices.row(a)).total_cmp(&bowl(vertices.row(b))));
    let [best, middle, worst] = order;
    let center = (&vertices.row(best) + &vertices.row(middle)) / 2.0;
    let reflected = &center + options.reflection * (&center - &vertices.row(worst));
    let expanded = &center + options.expansion * (&reflected - &center);
    let reflection_cost = bowl(reflected.view());
    let expansion_cost = bowl(expanded.view());
    say!(
        out,
        "Worst vertex {:.2}. Opposite midpoint {center:.2}.",
        vertices.row(worst)
    );
    say!(out, "Best initial cost {:.5}.", bowl(vertices.row(best)));
    say!(out, "Reflection {reflected:.2} costs {reflection_cost:.5}.");
    say!(out, "Expansion {expanded:.2} costs {expansion_cost:.5}.");
    say!(
        out,
        "Recorded operation {}. New best vertex {:.2}.",
        first.operation.as_str(),
        first.point
    );
    if (first.objective_value - reflection_cost.min(expansion_cost)).abs() > 1e-10 {
        return Err(DesignOptError::Numerical(
            "The simplex missed the better trial.".into(),
        ));
    }
    Ok(())
}
