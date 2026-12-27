//! How does one saved step change the next direction?
//!
//! Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) stores recent
//! displacements s and gradient changes y. Its two-loop recursion applies an
//! approximate inverse Hessian to the gradient without forming a dense matrix.
//!
//! On the bowl, Armijo backtracking accepts the displacement (2, 2). The
//! gradient changes by (4, 16). For this one pair, remove a multiple of y
//! from the new gradient, scale the remainder, and add a multiple of s.
//! Negating the result gives the second direction.
//!
//! Try `memory_size: 1` in the Rosenbrock valley. How many steps does it take?
//! Run `cargo run -p designopt-examples --bin limited_memory_bfgs` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{
    RunOptions,
    gradient_views::{show_path, show_search},
    say,
};
use designopt_point::{
    LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs, trajectory::RetainedTrajectory,
};
use ndarray::{ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn valley(x: ArrayView1<'_, f64>) -> f64 {
    (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("How does one saved step change the next direction?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let start = array![-3.0, 1.0];
    let options = LimitedMemoryBfgsOptions {
        memory_size: 2,
        ..Default::default()
    };
    let example = limited_memory_bfgs(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        start.view(),
        &bounds,
        &options,
        None,
        None,
    )?;
    explain_steps(&out, &example)?;

    let bounds = PointBounds::new(array![0.0, 0.0], array![1.5, 1.5])?;
    let result = limited_memory_bfgs(
        &mut |x: ArrayView1<'_, f64>| Ok(valley(x)),
        array![0.1, 0.5].view(),
        &bounds,
        &options,
        None,
        None,
    )?;
    let sizes: Vec<_> = result
        .history
        .iter()
        .take(5)
        .map(|step| step.next_memory_size)
        .collect();
    say!(
        out,
        "Stored pairs after the first steps in the valley {sizes:?}"
    );

    let target = array![1.0, 1.0];
    let error = &result.point - &target;
    let distance = error.dot(&error).sqrt();
    say!(
        out,
        "Final design {:.7}   cost {:.5e}   distance to {} = {distance:.3e}",
        result.point,
        valley(result.point.view()),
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
                "Iteration {}   pairs {}   step {:.5e}   cost {:.5e}",
                step.iteration,
                step.next_memory_size,
                step.step_size,
                step.objective_value
            );
        }
    }
    let directions: Vec<_> = result
        .history
        .iter()
        .map(|step| step.search_direction.view())
        .collect();
    show_path(
        &out,
        "Limited-memory BFGS",
        &result.trajectory(),
        &bounds,
        valley,
        &directions,
    )?;
    let step = result.history.get(1).ok_or_else(|| {
        DesignOptError::Numerical("The valley illustration needs a second line search.".into())
    })?;
    show_search(
        &out,
        "",
        step.iteration,
        &step.line_search,
        step.step_size,
        step.objective_value,
        |t| valley((&step.starting_point + t * &step.search_direction).view()),
    )?;
    if !result.success || !distance.is_finite() || distance > 5e-5 {
        return Err(DesignOptError::Numerical(
            "The solver did not converge to the known minimum.".into(),
        ));
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    example: &designopt_point::OptimizationResult,
) -> Result<()> {
    let [first, second, ..] = example.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "The bowl comparison needs two gradients.".into(),
        ));
    };

    // Each loop has a single term after one accepted step.
    let s = &first.point - &first.starting_point;
    let y = &second.gradient - &first.gradient;
    let curvature = s.dot(&y);
    let alpha = s.dot(&second.gradient) / curvature;
    let remainder = &second.gradient - alpha * &y;
    let scale = curvature / y.dot(&y);
    let scaled = scale * remainder;
    let beta = y.dot(&scaled) / curvature;
    let direction = -(scaled + (alpha - beta) * &s);
    say!(out, "Bowl displacement {s:.4}   gradient change {y:.4}");
    say!(
        out,
        "Curvature {curvature:.6}   initial inverse scale {scale:.6}"
    );
    say!(
        out,
        "One-pair direction {direction:.6}   recorded {:.6}",
        second.search_direction
    );
    if !(&direction - &second.search_direction)
        .iter()
        .all(|d| d.abs() < 1e-8)
    {
        return Err(DesignOptError::Numerical(
            "The one-pair calculation disagrees with the second direction.".into(),
        ));
    }
    Ok(())
}
