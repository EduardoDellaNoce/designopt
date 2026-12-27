//! Why do the asymptotes move closer after a reversal?
//!
//! Minimize half the squared distance to (2, 0) on the unit disk.
//! The nearest point is (1, 0), with cost 0.5. The residual
//! c = x² + y² - 1 is positive outside the disk.
//!
//! The method of moving asymptotes approximates cost and constraints
//! with reciprocal terms. Each term has a pole where it grows without bound.
//! At (0.5, 0) the x slope of c is 1. With poles a distance d away,
//! the leading term for a step t is d t / (d - t). It has the same slope
//! at zero. A small symmetric term adds curvature without changing that slope.
//!
//! The first trial satisfies the model but violates the actual constraint.
//! The next step reverses direction. The third model pulls its poles closer
//! to increase curvature and discourage further oscillation.
//!
//! Try `initial_asymptote_fraction: 0.5`. Does the first trial move less?
//!
//! Run `cargo run -p designopt-examples --bin method_of_moving_asymptotes` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::{RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, MovingAsymptotesOptions, NonlinearConstraints,
    method_of_moving_asymptotes,
};
use ndarray::{ArrayView1, array};

fn cost(p: ArrayView1<'_, f64>) -> f64 {
    ((p[0] - 2.).powi(2) + p[1].powi(2)) / 2.
}

fn circle(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![p.dot(&p) - 1.], array![])
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect a reciprocal model before and after the first reversal.")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let start = array![0.5, 0.];
    let bounds = PointBounds::new(array![-2., -2.], array![3., 2.])?;
    let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
    let mut residuals = circle;
    let mut limits = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let options = MovingAsymptotesOptions {
        initial_asymptote_fraction: 1.,
        ..Default::default()
    };
    let result = method_of_moving_asymptotes(
        &mut |p: ArrayView1<'_, f64>| Ok(cost(p)),
        start.view(),
        &bounds,
        &mut limits,
        &options,
        None,
    )?;
    explain_steps(&out, &start, &options, &result)?;

    let point = result.point.view();
    let residual = point.dot(&point) - 1.;
    let error = cost(point) - 0.5;
    let distance = (point[0] - 1.).hypot(point[1]);
    say!(
        out,
        "{} after {} iterations and {} objective evaluations. Final design {:.9}.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective,
        point
    );
    say!(
        out,
        "Circle residual {residual:.3e}. Cost minus 0.5 {error:.3e}. Distance to (1, 0) {distance:.3e}."
    );
    if !(result.success && residual <= 1e-6 && distance < 2e-6 && error.abs() < 2e-6) {
        return Err(DesignOptError::Numerical(format!(
            "Expected the closest point (1, 0) on the disk. {}",
            result.message
        )));
    }
    show_constrained(
        &out,
        "Method of moving asymptotes",
        &result,
        start.view(),
        &bounds,
        cost,
        circle,
        &tolerances,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    start: &ndarray::Array1<f64>,
    options: &MovingAsymptotesOptions,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;

    // Symmetry keeps y at zero. Rebuild the reciprocal constraint along x.
    let distance = 5. * options.initial_asymptote_fraction;
    let t = first.point[0] - start[0];
    let common = 0.001 + options.raa0 / 5.;
    let symmetric = 2. * common * distance * t * t / (distance * distance - t * t);
    let model = -0.75 + distance * t / (distance - t) + symmetric;
    let actual = first.point.dot(&first.point) - 1.;
    say!(
        out,
        "First model residual {model:.3e}. Actual residual {actual:.6}."
    );
    for step in result.history.iter().take(3) {
        let poles = step
            .moving_asymptotes
            .as_ref()
            .ok_or_else(|| DesignOptError::Numerical("Missing asymptotes.".into()))?;
        say!(
            out,
            "Pole spacing {:.4}. Trial x {:.7}.",
            poles.upper_poles[0] - poles.lower_poles[0],
            step.point[0]
        );
    }
    if !(model.abs() < 1e-5 && actual > 0.) {
        return Err(DesignOptError::Numerical(
            "Expected the first model to underestimate the constraint at its boundary.".into(),
        ));
    }
    Ok(())
}
