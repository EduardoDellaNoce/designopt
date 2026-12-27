//! What can a search remember about a constraint violation?
//!
//! Minimize half the squared distance to (2, 0) on the unit disk.
//! The nearest point is (1, 0), with cost 0.5. The residual
//! c = x² + y² - 1 is positive outside the disk.
//!
//! The augmented Lagrangian adds a penalty with a multiplier estimate m.
//! After each inner search it sets m to max(0, m + p c), where p is the
//! penalty weight. The first update starts at zero. A positive estimate
//! makes the next search pay for moving outward even at the boundary.
//! At (1, 0) the objective gradient (-1, 0) and constraint gradient (2, 0)
//! balance when m = 0.5. The penalty weight can stay finite.
//!
//! How much does the penalty change while the multiplier approaches 0.5?
//!
//! Run `cargo run -p designopt-examples --bin augmented_lagrangian` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::{RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    augmented_lagrangian,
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
        .read_env("Follow the multiplier as the search approaches the circle.")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let start = array![0.5, 0.5];
    let bounds = PointBounds::new(array![-2., -2.], array![3., 2.])?;
    let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
    let mut residuals = circle;
    let mut limits = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let options = AugmentedLagrangianOptions::default();
    let result = augmented_lagrangian(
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
        "Augmented Lagrangian",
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
    options: &AugmentedLagrangianOptions,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;

    // The first multiplier estimate is zero.
    let predicted = (options.initial_penalty * (first.point.dot(&first.point) - 1.)).max(0.);
    say!(
        out,
        "Predicted first multiplier {predicted:.6}. Recorded {:.6}.",
        first.inequality_multipliers[0]
    );
    for step in &result.history {
        say!(
            out,
            "Penalty {:.2}. Multiplier {:.7}.",
            step.penalty_parameter,
            step.inequality_multipliers[0]
        );
    }
    let multiplier = result.inequality_multipliers[0];
    let balance = (1. + 2. * multiplier) * &result.point - array![2., 0.];
    say!(out, "Stationarity residual {balance:.3e}.");
    if !((predicted - first.inequality_multipliers[0]).abs() < 1e-10
        && (multiplier - 0.5).abs() < 1e-5)
    {
        return Err(DesignOptError::Numerical(
            "Expected the multiplier to balance both gradients.".into(),
        ));
    }
    Ok(())
}
