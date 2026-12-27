//! Why does a log barrier leave a gap?
//!
//! Minimize half the squared distance to (2, 0) on the unit disk.
//! The nearest point is (1, 0), with cost 0.5. The residual
//! c = x² + y² - 1 is positive outside the disk.
//!
//! The barrier adds -mu log(-c) to the cost for c < 0. Each inner search
//! finds its lowest value at y = 0 for fixed x. On that axis the slope
//! is x - 2 + 2 mu x / (1 - x²). At mu = 1 the zero lies between 0 and 1.
//! The barrier weakens as mu falls. Each new minimum moves closer to the
//! circle. The finite-difference step must fit inside the remaining gap.
//!
//! Set `initial_penalty_factor` to 0.5. How does the first gap change?
//!
//! Run `cargo run -p designopt-examples --bin barrier` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::show_constrained;
use designopt_examples::{RunOptions, say};
use designopt_point::CoordinateControl;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedInnerSolver, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    PenaltyMode, PenaltyOptions, penalty_barrier,
};
use designopt_point::gradient_methods::{LocalOptions, QuasiNewtonOptions};
use ndarray::{ArrayView1, array};

fn cost(p: ArrayView1<'_, f64>) -> f64 {
    ((p[0] - 2.).powi(2) + p[1].powi(2)) / 2.
}

fn circle(p: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![p.dot(&p) - 1.], array![])
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Inspect how a log barrier keeps the search inside a disk.")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let start = array![0.5, 0.5];
    let bounds = PointBounds::new(array![-2., -2.], array![3., 2.])?;
    let tolerances = ConstraintTolerances::uniform(1, 0, 1e-6)?;
    let mut residuals = circle;
    let mut limits = NonlinearConstraints::new(&mut residuals, tolerances.clone())?;
    let options = PenaltyOptions {
        mode: PenaltyMode::Barrier,
        initial_penalty_factor: 1.,
        inner_solver: Some(ConstrainedInnerSolver::QuasiNewton(QuasiNewtonOptions {
            local: LocalOptions {
                gradient_step: CoordinateControl::Scalar(1e-8),
                use_relative_step_size: false,
                objective_tolerance: 1e-12,
                ..Default::default()
            },
            ..Default::default()
        })),
        ..Default::default()
    };
    let result = penalty_barrier(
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
        "Log barrier",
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
    options: &PenaltyOptions,
    result: &designopt_point::constrained::ConstrainedOptimizationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;

    // The slope on this interval is increasing. Bisect to locate its zero.
    let mu = options.initial_penalty_factor;
    let (mut low, mut high) = (0., 1.);
    for _ in 0..40 {
        let x = (low + high) / 2.;
        let slope = x - 2. + 2. * mu * x / (1. - x * x);
        if slope < 0. {
            low = x;
        } else {
            high = x;
        }
    }
    let predicted = (low + high) / 2.;
    say!(
        out,
        "Predicted first minimum ({predicted:.7}, 0). Recorded {:.7}.",
        first.point
    );
    for step in result.history.iter().take(3) {
        say!(
            out,
            "Factor {:.4}. Circle residual {:.6}.",
            step.penalty_parameter,
            step.point.dot(&step.point) - 1.
        );
    }
    if !((first.point[0] - predicted).abs() < 1e-5
        && first.point[1].abs() < 1e-5
        && result
            .history
            .iter()
            .all(|step| step.point.dot(&step.point) < 1.))
    {
        return Err(DesignOptError::Numerical(
            "The inner search disagrees with the predicted minimum or the approach to the disk."
                .into(),
        ));
    }
    Ok(())
}
