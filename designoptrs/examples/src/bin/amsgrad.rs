//! How does AMSGrad remember a large squared gradient?
//!
//! AMSGrad modifies adaptive moment estimation (Adam). Before bias correction
//! it keeps the largest exponential average of squared gradients so far.
//! Here that average falls from 3.6 to about 3.465. AMSGrad keeps 3.6 in
//! the denominator calculation. The second step is shorter than in Adam.
//! The cosine schedule lowers the rate over the run.
//!
//! Each of four samples has loss w(x - 2)^2 / 2. Positive weights give the
//! same minimum x = 2 and different slopes. Each epoch shuffles the samples
//! into two pairs. The gradient of each pair is its mean weight times (x - 2).
//! Seed 12 gives mean weights 3 and 2 in the first epoch.
//!
//! Compare the second step with Adam. Which method crosses farther past 2?
//! Run `cargo run -p designopt-examples --bin amsgrad` from DesignOptRs.
//! Add `-- --no-show` to save the views without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::gradient_views::{recorded_path, show_path};
use designopt_examples::{RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::stochastic::StochasticProblem;
use designopt_point::stochastic_gradient::LearningRateSchedule;
use designopt_point::stochastic_gradient::{
    StochasticGradientOptions, StochasticGradientUpdate, stochastic_gradient,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

const WEIGHTS: [f64; 4] = [4., 1., 2., 3.];

fn full_loss(x: ArrayView1<'_, f64>) -> f64 {
    0.5 * (x[0] - 2.).powi(2) * WEIGHTS.iter().sum::<f64>() / WEIGHTS.len() as f64
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), true)
        .read_env("How does AMSGrad remember a large squared gradient?")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let mut loss = |x: ArrayView2<'_, f64>, indices: &[usize]| {
        Ok(Array1::from_shape_fn(indices.len(), |i| {
            0.5 * WEIGHTS[indices[i]] * (x[[i, 0]] - 2.).powi(2)
        }))
    };
    let mut gradient = |x: ArrayView2<'_, f64>, indices: &[usize]| {
        Ok(Array2::from_shape_fn(x.dim(), |(i, j)| {
            WEIGHTS[indices[i]] * (x[[i, j]] - 2.)
        }))
    };
    let mut problem = StochasticProblem::new(
        &mut loss,
        &mut gradient,
        WEIGHTS.len(),
        array![0.],
        None,
        Default::default(),
    )?;
    let options = StochasticGradientOptions {
        update: StochasticGradientUpdate::AmsGrad,
        learning_rate: 1.25,
        beta1: 0.5,
        beta2: 0.9,
        schedule: LearningRateSchedule::Cosine,
        batch_size: 2,
        max_iterations: 100,
        record_full_objective: true,
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(12);
    let x = explain_steps(&out, &options, &rng)?;

    let result = stochastic_gradient(&mut problem, &mut rng, &options, None)?;
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical(result.message.clone()))?;
    let distance = (result.point[0] - 2.).abs();
    say!(out, "Recorded first endpoint {:.8}.", first.point[0]);
    say!(
        out,
        "{} after {} epochs and {} objective rows. Full gradient norm {:?}.",
        result.status.as_str(),
        result.n_iterations,
        result.counts.objective,
        result.projected_gradient_norm
    );
    say!(
        out,
        "Final design {}. Distance to 2 = {distance:.3e}.",
        result.point
    );
    if out.diagnostics() {
        for row in &result.history {
            say!(
                out,
                "Epoch {}   x {:.8}   full loss {:.6e}",
                row.iteration,
                row.point[0],
                row.objective_value.expect("full objective retained")
            );
        }
    }
    if !((first.point[0] - x).abs() < 1e-10 && result.success && distance < 2e-6) {
        return Err(DesignOptError::Numerical(
            "Expected the two predicted updates and convergence to x = 2.".into(),
        ));
    }
    let path = recorded_path(
        result.initial_point.view(),
        result.initial_objective_value,
        result.history.iter().map(|s| {
            (
                s.iteration,
                s.point.view(),
                s.objective_value.expect("full objective retained"),
            )
        }),
    );
    show_path(
        &out,
        "AMSGrad",
        &path,
        &PointBounds::unbounded(1)?,
        full_loss,
        &[],
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    options: &StochasticGradientOptions,
    rng: &ChaCha8Rng,
) -> Result<f64> {
    // A copy of the generator gives the same first two pairs without consuming the solver's draws.
    let mut weights = WEIGHTS;
    weights.shuffle(&mut rng.clone());
    let mut x = 0.0;
    let mut first_moment = 0.;
    let mut second_moment = 0.;
    let mut largest = 0.0_f64;
    for (k, pair) in (1..).zip(weights.chunks_exact(options.batch_size)) {
        let slope = 0.5 * (pair[0] + pair[1]) * (x - 2.);
        first_moment = options.beta1 * first_moment + (1. - options.beta1) * slope;
        second_moment = options.beta2 * second_moment + (1. - options.beta2) * slope.powi(2);
        let corrected_mean = first_moment / (1. - options.beta1.powi(k));
        largest = largest.max(second_moment);
        let corrected_square = largest / (1. - options.beta2.powi(k));
        say!(
            out,
            "Second moment {second_moment:.6}. Largest so far {largest:.6}."
        );
        x -= options.learning_rate * corrected_mean / (corrected_square.sqrt() + options.epsilon);
        say!(
            out,
            "Pair weights {pair:?}   gradient {slope:.6}   predicted x {x:.8}"
        );
    }
    Ok(x)
}
