//! Why does steepest descent zigzag?
//!
//! At (-3, 1) the negative gradient (8, 8) points across the valley.
//! The minimum (1, 2) lies along (4, 1). The cost along the first direction is
//! 20 - 128 t + 320 t², so t = 0.2 takes y past 2. At an interior line minimum
//! the next gradient is perpendicular to the previous direction. Watch y alternate.
//!
//! Try starting at (-3, 2). Why does one step now suffice?
//! Run `cargo run -p designopt-examples --bin steepest_descent` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_run, say};
use designopt_point::{
    PointBounds,
    gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent},
};
use ndarray::{ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Why does steepest descent zigzag?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let start = array![-3.0, 1.0];
    // Let the gradient test decide convergence when cost changes become small.
    let local = LocalOptions {
        objective_tolerance: 1e-12,
        ..Default::default()
    };

    let result = steepest_descent(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        start.view(),
        &bounds,
        &local,
        GradientCallbacks::default(),
    )?;
    explain_steps(&out, &start, &result)?;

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
    show_run(&out, "Steepest descent", &result, &bounds, bowl)?;
    if !result.success || !distance.is_finite() || distance > 1e-5 {
        return Err(DesignOptError::Numerical(
            "The solver did not converge to the known minimum.".into(),
        ));
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    start: &ndarray::Array1<f64>,
    result: &designopt_point::gradient_methods::GradientOptimizationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Choose a start away from the minimum.".into()))?;
    let d = first
        .search_direction
        .as_ref()
        .expect("directions retained by default");
    let slope = 2.0 * (start[0] - 1.0) * d[0] + 8.0 * (start[1] - 2.0) * d[1];
    let curvature = 2.0 * d[0].powi(2) + 8.0 * d[1].powi(2);
    say!(
        out,
        "Downhill direction {d}   predicted step {:.6}   recorded step {:.6}",
        -slope / curvature,
        first.step_size
    );
    say!(out, "First design {}", first.point);
    let ys: Vec<_> = result.history.iter().take(4).map(|s| s.point[1]).collect();
    say!(out, "First accepted y values {ys:.4?}");
    Ok(())
}
