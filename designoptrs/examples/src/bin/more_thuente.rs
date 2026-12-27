//! How close to horizontal must the line become?
//!
//! From (-3, 1), steepest descent follows (8, 8). The upper bound y = 5
//! limits the step t to 0.5. Along this line, (x - 1)² + 4(y - 2)² becomes
//! 20 - 128 t + 320 t². Its derivative vanishes at t = 0.2.
//!
//! The strong Wolfe conditions require enough decrease and a small absolute
//! slope. The first trial goes uphill. Moré and Thuente initially interpolate
//! the difference between the cost and its Armijo limit. Its derivative
//! vanishes at 0.2 * (1 - c1), where c1 is the required fraction of the
//! predicted decrease. This explains the slight offset from the line minimum.
//! Both tests pass there, so the search stops.
//!
//! Try `initial_step: 0.35`. Then tighten `curvature_fraction` to 0.1. Does the
//! first trial meet the decrease test in both runs? What about its slope?
//!
//! From DesignOptRs, run `cargo run -p designopt-examples --bin more_thuente`.
//! Add `-- --no-show` to save the views without opening them.
//! Add `-- --no-save` to check the calculations without writing files.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_run, say};
use designopt_point::{
    PointBounds,
    gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent},
    line_search::{LineSearchOptions, StrongWolfeOptions, strong_wolfe_search},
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
        .read_env("How close to horizontal must the line become?")?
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
    let options = StrongWolfeOptions::default();
    let search = strong_wolfe_search(
        &mut objective,
        start.view(),
        direction.view(),
        maximum,
        Some(&bounds),
        &mut derivative,
        None,
        &options,
        None,
    )?;
    say!(
        out,
        "First line from {start} along {direction} up to t = {maximum}"
    );
    explain_steps(&out, slope, curvature, &options, &search)?;

    let local = LocalOptions {
        objective_tolerance: 1e-12,
        line_search: LineSearchOptions::StrongWolfe(options),
        ..Default::default()
    };
    let result = steepest_descent(
        &mut objective,
        start.view(),
        &bounds,
        &local,
        GradientCallbacks {
            gradient: Some(&mut derivative),
            ..Default::default()
        },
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
    show_run(
        &out,
        "Steepest descent (strong Wolfe)",
        &result,
        &bounds,
        bowl,
    )?;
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
    options: &StrongWolfeOptions,
    search: &designopt_point::line_search::ScalarLineSearchResult,
) -> Result<()> {
    let initial = &search.history[0];
    let value = initial.objective_value.expect("start cost");
    let initial_slope = initial.directional_derivative.expect("start slope");
    let limit = options.curvature_fraction * initial_slope.abs();
    say!(
        out,
        "Start cost {value}, slope {initial_slope}. Required |slope| <= {limit}"
    );
    for trial in &search.history[1..] {
        let change = trial.objective_value.expect("sampled cost") - value;
        let armijo = options.sufficient_decrease_fraction * trial.step_size * initial_slope;
        let magnitude = trial.directional_derivative.expect("sampled slope").abs();
        say!(
            out,
            "{} t = {:.6}, change {change:.6} <= {armijo:.6} ({}), |slope| {magnitude:.6} <= {limit} ({})",
            trial.phase.as_str(),
            trial.step_size,
            change <= armijo,
            magnitude <= limit,
        );
    }
    say!(
        out,
        "Acceptance condition {}",
        search.acceptance_condition.map_or("none", |a| a.as_str())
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
