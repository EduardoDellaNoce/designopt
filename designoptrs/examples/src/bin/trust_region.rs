//! How far can we trust a quadratic prediction?
//!
//! A trust region limits the step while the solver minimizes a local quadratic
//! model. Steihaug conjugate gradient can stop at the boundary, when it detects
//! nonpositive curvature, or when the model equation is sufficiently accurate.
//!
//! On the bowl the model is exact. The first downhill direction (8, 8) reaches
//! the unit circle before its line minimum. The measured decrease agrees with
//! the prediction and the radius doubles. In the Rosenbrock valley the cost
//! increases on the first trial. The solver rejects it and shrinks the radius.
//!
//! Try `initial_radius: 0.25`. Which trial does the valley accept first?
//! Run `cargo run -p designopt-examples --bin trust_region` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, gradient_views::show_path, say};
use designopt_point::{
    PointBounds,
    trajectory::RetainedTrajectory,
    trust_region::{TrustRegionOptions, trust_region},
};
use ndarray::{ArrayView1, array};

fn bowl(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0).powi(2) + 4.0 * (x[1] - 2.0).powi(2)
}

fn valley(x: ArrayView1<'_, f64>) -> f64 {
    (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0].powi(2)).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("How far can we trust a quadratic prediction?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let start = array![-3.0, 1.0];
    let options = TrustRegionOptions {
        initial_radius: 1.0,
        gradient_tolerance: 1e-8,
        ..Default::default()
    };
    let example = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(bowl(x)),
        start.view(),
        &bounds,
        &options,
        None,
        None,
        None,
        None,
    )?;
    explain_steps(&out, &start, &options, &example)?;

    let bounds = PointBounds::new(array![0.0, 0.0], array![1.5, 1.5])?;
    let result = trust_region(
        &mut |x: ArrayView1<'_, f64>| Ok(valley(x)),
        array![0.1, 0.5].view(),
        &bounds,
        &options,
        None,
        None,
        None,
        None,
    )?;
    for trial in result.history.iter().take(2) {
        let step = &trial.trial_point - &trial.starting_point;
        let g = trial.gradient.as_ref().expect("retained gradient");
        let h = trial.hessian.as_ref().expect("retained dense Hessian");
        let predicted = -(g.dot(&step) + step.dot(&h.dot(&step)) / 2.0);
        let actual = valley(trial.starting_point.view()) - valley(trial.trial_point.view());
        let ratio = actual / predicted;
        say!(
            out,
            "Valley trial {:.5}   radius {}",
            trial.trial_point,
            trial.trust_radius
        );
        say!(
            out,
            "Decrease ratio {ratio:.5}   threshold {}   accepted {}   kept {:.5}",
            options.acceptance_threshold,
            trial.step_accepted,
            trial.point
        );
        if !ratio.is_finite() || (ratio > options.acceptance_threshold) != trial.step_accepted {
            return Err(DesignOptError::Numerical(
                "The model agreement test disagrees with the retained step.".into(),
            ));
        }
    }

    let target = array![1.0, 1.0];
    let error = &result.point - &target;
    let distance = error.dot(&error).sqrt();
    say!(
        out,
        "Final design {:.7}   cost {:.5e}   distance to {} = {distance:.3e}",
        result.point,
        valley(result.point.view()),
        target
    );
    say!(
        out,
        "{} after {} iterations and {} objective evaluations.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective
    );
    if out.diagnostics() {
        for step in &result.history {
            say!(
                out,
                "Trial {}   {}   radius {:.4e}   accepted {}   cost {:.5e}",
                step.iteration,
                step.cg_stop_reason.as_str(),
                step.trust_radius,
                step.step_accepted,
                step.objective_value
            );
        }
    }
    let directions: Vec<_> = result
        .history
        .iter()
        .map(|step| step.search_direction.view())
        .collect();
    show_path(
        &out,
        "Steihaug trust region",
        &result.trajectory(),
        &bounds,
        valley,
        &directions,
    )?;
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
    options: &TrustRegionOptions,
    example: &designopt_point::trust_region::TrustRegionResult,
) -> Result<()> {
    let first = example
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("The bowl needs a trial.".into()))?;
    let gradient = array![-8.0_f64, -8.0];
    let hessian = array![[2.0, 0.0], [0.0, 8.0]];
    let step = -&gradient * (options.initial_radius / gradient.dot(&gradient).sqrt());
    let predicted = -(gradient.dot(&step) + step.dot(&hessian.dot(&step)) / 2.0);
    say!(
        out,
        "Bowl boundary step {step:.5}   recorded {:.5}",
        first.search_direction
    );
    say!(
        out,
        "Predicted decrease {predicted:.6}   measured {:.6}   next radius {}",
        bowl(start.view()) - bowl(first.trial_point.view()),
        first.next_trust_radius
    );
    Ok(())
}
