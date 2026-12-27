//! Why does a proximal step set one coordinate exactly to zero?
//!
//! Minimize half the squared distance to (3, -0.5) plus |x| + |y|.
//! The absolute values have corners at zero. The iterative shrinkage-thresholding
//! algorithm (ISTA) takes a gradient step on the smooth term. Its proximal
//! step handles the absolute values exactly. For a forward coordinate z
//! and a step size t, this step minimizes (u - z)^2 / (2t) + |u|.
//! The solution moves z toward zero by t and stops if it reaches zero.
//! This rule is called soft thresholding.
//!
//! At t = 1, the proximal subproblem equals the original problem, up to
//! a constant. Its solution is (2, 0). The run uses t = 1/2 so the first
//! coordinate approaches 2 over several steps.
//!
//! Try initial_lipschitz = 1. How many iterations does the solver need?
//! Compare the final smooth gradient with the gradient mapping norm.
//! Run `cargo run -p designopt-examples --bin proximal_gradient` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::composite::{CompositeProblem, prox_l1};
use designopt_point::proximal_gradient::{
    ProximalGradientAcceleration, ProximalGradientOptions, proximal_gradient,
};
use ndarray::{ArrayView1, ArrayView2, array};

fn smooth_cost(p: ArrayView1<'_, f64>) -> f64 {
    0.5 * ((p[0] - 3.).powi(2) + (p[1] + 0.5).powi(2))
}

fn penalty(p: ArrayView1<'_, f64>) -> f64 {
    p[0].abs() + p[1].abs()
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("Why does a proximal step set one coordinate exactly to zero?")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let target = array![3., -0.5];
    let mut smooth = |x: ArrayView1<'_, f64>| Ok(smooth_cost(x));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(&x - &target);
    let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1., None);
    let mut term = |x: ArrayView1<'_, f64>| Ok(penalty(x));
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        array![0., 0.],
        None,
        Default::default(),
    )?;
    let options = ProximalGradientOptions {
        acceleration: ProximalGradientAcceleration::None,
        initial_lipschitz: 2.,
        ..Default::default()
    };
    let result = proximal_gradient(&mut problem, &options, None)?;
    explain_steps(&out, &target, &result)?;

    let path = recorded_path(
        result.initial_point.view(),
        result.initial_objective_value,
        result
            .history
            .iter()
            .map(|s| (s.iteration, s.point.view(), s.objective_value)),
    );
    show_path(
        &out,
        "Proximal gradient",
        &path,
        &PointBounds::unbounded(2)?,
        |p| smooth_cost(p) + penalty(p),
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    target: &ndarray::Array1<f64>,
    result: &designopt_point::proximal_gradient::ProximalGradientResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;
    let step = first.lipschitz.recip();
    let start = &result.initial_point;
    let forward = start - step * (start - target);
    let predicted = forward.mapv(|v| v.signum() * (v.abs() - step).max(0.));
    let distance = (result.point[0] - 2.).hypot(result.point[1]);
    say!(out, "Smooth step reaches {forward}. Threshold {step}.");
    say!(
        out,
        "After shrinkage {predicted}. Recorded first design {}.",
        first.point
    );
    say!(
        out,
        "Final smooth gradient {}. Mapping norm {:?}.",
        &result.point - target,
        result.mapping_norm
    );
    say!(
        out,
        "Final design {}. Distance to (2,0) = {distance:.3e}.",
        result.point
    );
    if !(result.success
        && distance < 3e-6
        && (&first.point - &predicted).iter().all(|v| v.abs() < 1e-10))
    {
        return Err(DesignOptError::Numerical(
            "Expected soft thresholding and convergence to (2, 0).".into(),
        ));
    }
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
                "Iteration {}   design {}   cost {:.6e}",
                step.iteration,
                step.point,
                step.objective_value
            );
        }
    }
    Ok(())
}
