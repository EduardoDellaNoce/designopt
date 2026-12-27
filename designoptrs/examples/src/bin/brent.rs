//! Why does Brent still sample after finding the bottom?
//!
//! From (-3, 1), steepest descent follows (8, 8). The upper bound y = 5
//! limits the step t to 0.5. Along this line, (x - 1)² + 4(y - 2)² becomes
//! 20 - 128 t + 320 t². Its derivative vanishes at t = 0.2.
//!
//! Two endpoints cannot define a parabola. A golden-section step supplies
//! a third value. Brent tries the vertex when it lies inside the interval
//! and the move is small enough. Otherwise a golden-section step explores
//! the longer side. On this single valley, a worse trial can still narrow
//! the interval. Zoom in on the steps around 0.2. The search checks both
//! sides, then evaluates the selected step again to confirm the decrease.
//!
//! Try `max_iterations: 2`. Does the cost decrease before the interval meets
//! its tolerance? Compare the two decisions.
//!
//! From DesignOptRs, run `cargo run -p designopt-examples --bin brent`.
//! Add `-- --no-show` to save the views without opening them.
//! Add `-- --no-save` to check the calculations without writing files.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_run, say};
use designopt_point::{
    PointBounds,
    gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent_with_line_search},
    line_search::{BrentOptions, LineSearchPhase, brent_search},
};
use ndarray::{Array1, ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn gradient(x: ArrayView1<'_, f64>) -> Array1<f64> {
    array![2.0 * (x[0] - 1.0), 8.0 * (x[1] - 2.0)]
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Why does Brent still sample after finding the bottom?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let start = array![-3.0, 1.0];
    let direction = -gradient(start.view());
    let maximum = bounds.maximum_step(start.view(), direction.view())?;
    let slope = gradient(start.view()).dot(&direction);
    let curvature = 2.0 * direction[0].powi(2) + 8.0 * direction[1].powi(2);
    let mut objective = |x: ArrayView1<'_, f64>| Ok(bowl(x));
    let mut derivative = |x: ArrayView1<'_, f64>| Ok(gradient(x));
    let mut options = BrentOptions::default();
    let search = brent_search(
        &mut objective,
        start.view(),
        direction.view(),
        maximum,
        0.0,
        Some(&bounds),
        &options,
        None,
    )?;
    say!(
        out,
        "First line from {start} along {direction} up to t = {maximum}"
    );
    explain_steps(&out, slope, curvature, &search)?;

    let local = LocalOptions {
        objective_tolerance: 1e-12,
        ..Default::default()
    };
    let result = steepest_descent_with_line_search(
        &mut objective,
        start.view(),
        &bounds,
        &local,
        GradientCallbacks {
            gradient: Some(&mut derivative),
            ..Default::default()
        },
        &mut options,
    )?;
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Choose a start away from the minimum.".into()))?;
    let difference = first.step_size - search.step_size;
    say!(
        out,
        "First solver step t = {:.8}. First design {}. Difference from the standalone step {difference:.3e}",
        first.step_size,
        first.point
    );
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
    show_run(&out, "Steepest descent (Brent)", &result, &bounds, bowl)?;
    if !search.converged
        || !first.step_accepted
        || !difference.is_finite()
        || difference.abs() > 1e-12
    {
        return Err(DesignOptError::Numerical(
            "The two searches did not accept the same first step.".into(),
        ));
    }
    if !result.success || !distance.is_finite() || distance > 1e-5 {
        return Err(DesignOptError::Numerical(
            "The solver did not converge to the known minimum.".into(),
        ));
    }
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    slope: f64,
    curvature: f64,
    search: &designopt_point::line_search::BrentSearchResult,
) -> Result<()> {
    say!(
        out,
        "Phase                              t           cost   working interval"
    );
    let mut best = f64::INFINITY;
    for trial in &search.iterations {
        let value = trial.objective_value.expect("sampled cost");
        let (left, right) = trial.working_interval;
        let decision = if trial.phase == LineSearchPhase::Selection {
            "confirm best"
        } else if value < best {
            best = value;
            "new best"
        } else {
            "keep best"
        };
        say!(
            out,
            "{:23} {:.10} {value:14.11}   [{left:.10}, {right:.10}] {decision}",
            trial.phase.as_str(),
            trial.step_size,
        );
    }
    say!(
        out,
        "Final interval {:?}   within tolerance {}",
        search.final_interval,
        search.interval_converged,
    );
    say!(
        out,
        "Line minimum at t = {:.6}. Selected t = {:.8}. Step accepted {}. {} objective evaluations.",
        -slope / curvature,
        search.step_size,
        search.converged,
        search.n_evaluations
    );
    Ok(())
}
