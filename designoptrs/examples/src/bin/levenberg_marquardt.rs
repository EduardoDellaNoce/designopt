//! How does damping rescue an overambitious linear prediction?
//!
//! Fit x² to two conflicting observations, 3 and 5. Fit y to 1.
//! Half the sum of squared residuals is (x² − 4)² + 1 + (y − 1)² / 2.
//! At (2, 1) the two errors cancel in the gradient. The minimum cost
//! is one. No design solves all three equations.
//!
//! Levenberg-Marquardt adds a penalty proportional to the squared step length.
//! Its coefficient is the damping. Compare the predicted decrease in the
//! original linearized fit with the decrease in the true cost. Poor agreement
//! increases the damping. A rejected trial leaves the current design in place.
//!
//! Try setting the initial damping to 2. Compare the first trial and total work.
//!
//! Run `cargo run -p designopt-examples --bin levenberg_marquardt` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_path;
use designopt_examples::{RunOptions, say};
use designopt_point::{
    PointBounds,
    least_squares::{LevenbergMarquardtOptions, levenberg_marquardt},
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
        .read_env("How does damping rescue an overambitious linear prediction?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let start = array![0.25, 0.0];
    let bounds = PointBounds::unbounded(2)?;
    let result = levenberg_marquardt(
        &mut |p: ArrayView1<'_, f64>| Ok(residuals(p)),
        start.view(),
        Some(&bounds),
        &LevenbergMarquardtOptions {
            initial_damping: 0.1,
            ..Default::default()
        },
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
        "Levenberg-Marquardt",
        &result.trajectory(),
        &bounds,
        cost,
        &directions,
    )?;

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
    let first_trial = first
        .trials
        .first()
        .ok_or_else(|| DesignOptError::Numerical("No damped trial.".into()))?;
    let step = &first_trial.point - start;
    let model = residuals(start.view()) + jacobian(start.view()).dot(&step);
    let predicted = cost(start.view()) - 0.5 * model.dot(&model);
    let actual = cost(start.view()) - cost(first_trial.point.view());
    say!(
        out,
        "First trial {:.5}. Predicted decrease {predicted:.4}. Actual {actual:.4}.",
        first_trial.point
    );
    say!(
        out,
        "Agreement ratio {:.5}. Recorded {:.5}. Accepted {}.",
        actual / predicted,
        first.agreement_ratio.expect("damped trial ratio"),
        first.step_accepted
    );
    say!(
        out,
        "Damping {}. Next damping {}.",
        first.damping.expect("initial damping"),
        first.next_damping.expect("updated damping")
    );
    Ok(())
}
