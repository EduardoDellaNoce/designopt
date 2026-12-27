//! What if rounding hides a decrease?
//!
//! From (-3, 1), steepest descent follows (8, 8). The upper bound y = 5
//! limits the step t to 0.5. Along this line, (x - 1)² + 4(y - 2)² becomes
//! 20 - 128 t + 320 t². Its derivative vanishes at t = 0.2.
//!
//! Ordinary Wolfe requires enough decrease and a slope above a lower limit.
//! The trial at t = 0.5 fails the decrease test. The opposite slopes at
//! the start and the trial bracket a minimum. A secant step joins those
//! slopes with a straight line and tries its zero. Here the slope is linear,
//! so the secant finds the line minimum.
//!
//! A second example minimizes 1 + x² from x = 1e-9. Both costs round to 1.
//! The approximate Wolfe test allows a small increase and puts an upper
//! limit on the slope as well. A zero slope passes both slope limits.
//!
//! Try removing the constant 1 in `rounded_search`. Which test accepts now?
//!
//! From DesignOptRs, run `cargo run -p designopt-examples --bin hager_zhang`.
//! Add `-- --no-show` to save the views without opening them.
//! Add `-- --no-save` to check the calculations without writing files.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{
    RunOptions, RunOutput,
    gradient_views::{show_run, show_wolfe},
    say,
};
use designopt_point::{
    PointBounds,
    gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent},
    line_search::{
        ApproximateWolfeOptions, LineSearchOptions, ScalarLineSearchResult,
        approximate_wolfe_search,
    },
};
use ndarray::{Array1, ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn gradient(x: ArrayView1<'_, f64>) -> Array1<f64> {
    array![2.0 * (x[0] - 1.0), 8.0 * (x[1] - 2.0)]
}

/// Compare the recorded changes and slopes with both Wolfe tests.
fn explain(out: &RunOutput, search: &ScalarLineSearchResult, options: &ApproximateWolfeOptions) {
    let first = &search.history[0];
    let initial = first.objective_value.expect("start cost");
    let slope = first.directional_derivative.expect("start slope");
    let fraction = options.sufficient_decrease_fraction;
    let lower = options.curvature_fraction * slope;
    let upper = (2.0 * fraction - 1.0) * slope;
    let allowance = options.relative_value_tolerance * initial.abs();
    say!(out, "Start cost {initial}, slope {slope:e}");
    say!(
        out,
        "Ordinary Wolfe requires Armijo and slope >= {lower:.6e}"
    );
    say!(
        out,
        "Approximate Wolfe requires change <= {allowance:e} and {lower:.6e} <= slope <= {upper:.6e}",
    );
    for trial in &search.history[1..] {
        let cost = trial.objective_value.expect("sampled cost");
        let change = cost - initial;
        let armijo = fraction * trial.step_size * slope;
        say!(
            out,
            "{} t = {:.6}, cost {cost}, change {change:.6e}, Armijo limit {armijo:.6e}, slope {:.6e}",
            trial.phase.as_str(),
            trial.step_size,
            trial.directional_derivative.expect("sampled slope"),
        );
    }
    say!(
        out,
        "Acceptance condition {}",
        search.acceptance_condition.map_or("none", |a| a.as_str())
    );
}

/// A change of 1e-18 disappears when added to 1.
fn rounded_search(out: &RunOutput) -> Result<()> {
    let options = ApproximateWolfeOptions::default();
    let rounded = approximate_wolfe_search(
        &mut |x: ArrayView1<'_, f64>| Ok(1.0 + x[0].powi(2)),
        array![1e-9].view(),
        array![-1e-9].view(),
        1.0,
        None,
        &mut |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]),
        None,
        &options,
        None,
    )?;
    say!(out, "Near the minimum of the small example");
    explain(out, &rounded, &options);
    show_wolfe(out, "rounded_wolfe.svg", &rounded)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("What if rounding hides a decrease?")?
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
    let options = ApproximateWolfeOptions::default();
    let search = approximate_wolfe_search(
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
        line_search: LineSearchOptions::ApproximateWolfe(options),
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
    rounded_search(&out)?;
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
        "Steepest descent (Hager and Zhang)",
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
    options: &ApproximateWolfeOptions,
    search: &ScalarLineSearchResult,
) -> Result<()> {
    explain(out, search, options);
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
