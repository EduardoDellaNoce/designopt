//! How much can a linear model promise on a curved disk?
//!
//! Minimize half the squared distance to (2, 0) on the unit disk.
//! The nearest point is (1, 0), with cost 0.5. The residual
//! c = x² + y² - 1 is positive outside the disk.
//!
//! At (0.5, 0.5) the cost gradient is (-1.5, 0.5). The linear model
//! therefore favors increasing x and decreasing y. The move box limits
//! each change to 0.5. The corner step (0.5, -0.5) satisfies the
//! linear constraint dx + dy <= 0.5 and predicts a cost decrease of 1.
//! The true cost falls by 0.75. Its curvature accounts for the difference.
//!
//! Try `move_limit: 0.25`. How much of the predicted decrease survives?
//!
//! Run `cargo run -p designopt-examples --bin sequential_linear_programming` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::{RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, SlpOptions,
    sequential_linear_programming,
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
        .read_env("Compare the predicted and actual decrease in a move box.")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let start = array![0.5, 0.5];
    let bounds = PointBounds::new(array![-2., -2.], array![3., 2.])?;
    let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
    let mut residuals = circle;
    let mut limits = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let options = SlpOptions {
        move_limit: 0.5,
        ..Default::default()
    };
    let result = sequential_linear_programming(
        &mut |p: ArrayView1<'_, f64>| Ok(cost(p)),
        start.view(),
        &bounds,
        &mut limits,
        &options,
        None,
    )?;
    explain_steps(&out, &options, &result)?;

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
        "Sequential linear programming",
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
    options: &SlpOptions,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;

    let step = first
        .slp
        .as_ref()
        .ok_or_else(|| DesignOptError::Numerical("Missing first linear model.".into()))?;
    let corner = array![options.move_limit, -options.move_limit];
    let predicted = -array![-1.5, 0.5].dot(&corner);
    let actual = predicted - corner.dot(&corner) / 2.;
    say!(
        out,
        "Predicted corner step {corner}. Recorded {}.",
        step.step
    );
    say!(
        out,
        "Linear decrease {predicted:.6}. Decrease with curvature {actual:.6}."
    );
    say!(
        out,
        "Recorded merit decreases {:.6} predicted and {:.6} actual.",
        step.predicted_merit_reduction,
        step.actual_merit_reduction
    );
    if !((step.predicted_merit_reduction - predicted).abs() < 1e-6
        && (step.actual_merit_reduction - actual).abs() < 1e-6)
    {
        return Err(DesignOptError::Numerical(
            "The first move box should give a feasible corner.".into(),
        ));
    }
    Ok(())
}
