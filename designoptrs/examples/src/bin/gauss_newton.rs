//! Why can the best linear fit give a poor first trial?
//!
//! Fit x² to two conflicting observations, 3 and 5. Fit y to 1.
//! Half the sum of squared residuals is (x² − 4)² + 1 + (y − 1)² / 2.
//! At (2, 1) the two errors cancel in the gradient. The minimum cost
//! is one. No design solves all three equations.
//!
//! Gauss-Newton fits a linear approximation r + J p to zero. The Jacobian J
//! holds the residual derivatives. Starting at x = 0.25 underestimates how
//! quickly x² grows. Armijo backtracking requires sufficient cost decrease.
//! Look for the shorter accepted step in `line_search.svg`. Follow the
//! successive reductions in `trial_order.svg`.
//!
//! Try starting at (1.5, 0). Does the first full step now pass the test?
//!
//! Run `cargo run -p designopt-examples --bin gauss_newton` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{draw_search, show_path};
use designopt_examples::{RunOptions, say};
use designopt_plotting::{LineSearchTrace, LineSearchTrial};
use designopt_point::{
    PointBounds,
    least_squares::{GaussNewtonOptions, gauss_newton},
    trajectory::RetainedTrajectory,
};
use ndarray::{Array1, Array2, ArrayView1, array};

fn residuals(p: ArrayView1<'_, f64>) -> Array1<f64> {
    array![p[0].powi(2) - 3., p[0].powi(2) - 5., p[1] - 1.]
}

fn jacobian(p: ArrayView1<'_, f64>) -> Array2<f64> {
    array![[2. * p[0], 0.], [2. * p[0], 0.], [0., 1.]]
}

fn cost(p: ArrayView1<'_, f64>) -> f64 {
    let r = residuals(p);
    0.5 * r.dot(&r)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Why can the best linear fit give a poor first trial?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let start = array![0.25, 0.0];
    let bounds = PointBounds::unbounded(2)?;
    let result = gauss_newton(
        &mut |p: ArrayView1<'_, f64>| Ok(residuals(p)),
        start.view(),
        Some(&bounds),
        &GaussNewtonOptions::default(),
        Some(&mut |p: ArrayView1<'_, f64>| Ok(jacobian(p))),
        None,
    )?;
    explain_steps(&out, &start, &result)?;

    let target = array![2., 1.];
    let gap = &result.point - &target;
    let distance = gap.dot(&gap).sqrt();
    let errors = residuals(result.point.view());
    let gradient = jacobian(result.point.view()).t().dot(&errors);
    say!(
        out,
        "{} at {:.6} after {} iterations and {} residual evaluations.",
        result.status.as_str(),
        result.point,
        result.n_iterations,
        result.counts.objective
    );
    say!(
        out,
        "Residuals {errors:.5}. Gradient {gradient:.3e}. Cost {:.8}. Minimum 1. Distance to {target} = {distance:.3e}.",
        cost(result.point.view())
    );
    if !result.success || !distance.is_finite() || distance > 1e-7 {
        return Err(DesignOptError::Numerical(format!(
            "The fit missed the positive minimum. {}",
            result.message
        )));
    }
    if out.diagnostics() {
        for row in &result.history {
            say!(
                out,
                "Iteration {}   point {:.6}   cost {:.6}   accepted {}",
                row.iteration,
                row.point,
                row.objective_value,
                row.step_accepted
            );
        }
    }
    let directions: Vec<_> = result
        .history
        .iter()
        .map(|row| row.search_direction.view())
        .collect();
    show_path(
        &out,
        "Gauss-Newton",
        &result.trajectory(),
        &bounds,
        cost,
        &directions,
    )?;
    // The first row is the known cost at the start of this line search.
    let first = &result.history[0];
    let trials: Vec<_> = first
        .trials
        .iter()
        .map(|trial| LineSearchTrial {
            step_size: trial.step_size,
            objective_value: Some(trial.objective_value),
            phase: if trial.step_size == 0. {
                "start"
            } else {
                "backtracking"
            },
        })
        .collect();
    let trace = LineSearchTrace {
        iteration: first.iteration,
        trials: &trials,
        search_step_size: first.step_size,
        design_step_size: first.step_size,
        converged: first.step_accepted,
        selected_objective_value: first.objective_value,
    };
    draw_search(&out, "", &trace, |t| {
        cost((&start + t * &first.search_direction).view())
    })?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    start: &Array1<f64>,
    result: &designopt_point::least_squares::LeastSquaresResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("No first trial.".into()))?;
    // The linear prediction of x² must reach the mean of 3 and 5.
    let prediction = array![(4. - start[0].powi(2)) / (2. * start[0]), 1.0];
    let trial = start + &prediction;
    say!(
        out,
        "Linear fit predicts {prediction:.5}. Recorded direction {:.5}.",
        first.search_direction
    );
    say!(
        out,
        "Initial cost {:.5}. Full trial cost {:.5}. Accepted fraction {}.",
        cost(start.view()),
        cost(trial.view()),
        first.step_size
    );
    Ok(())
}
