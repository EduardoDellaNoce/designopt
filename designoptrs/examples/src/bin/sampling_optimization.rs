//! How much does one batch of random samples tell us?
//!
//! Himmelblau's function has four wells on [-4, 4]². The two squares
//! vanish together at (3, 2), so zero is the global minimum cost.
//!
//! Start at (-3, 0). Seven uniform draws complete the first batch. All eight
//! designs satisfy the bounds. Their costs alone decide which row to keep.
//! Each later batch can improve this incumbent, the best design seen so far.
//! The objective history follows the incumbent. Each batch contains independent
//! draws. No previous winner influences the next batch.
//!
//! Change SEED to 7. Which well attracts the best observation?
//! Run `cargo run -p designopt-examples --bin sampling_optimization` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_population, say};
use designopt_point::population::{BruteForceOptions, brute_force_sampling};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const SEED: u64 = 11;
const BATCH_SIZE: usize = 8;

fn himmelblau(x: ArrayView1<'_, f64>) -> f64 {
    (x[0].powi(2) + x[1] - 11.).powi(2) + (x[0] + x[1].powi(2) - 7.).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("How much does one batch of random samples tell us?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![-4., -4.], array![4., 4.])?;

    let options = BruteForceOptions {
        batch_size: Some(BATCH_SIZE),
        max_evaluations: 128,
        initial_designs: Some(array![[-3., 0.]]),
        ..Default::default()
    };
    let result = brute_force_sampling(
        &mut |x: ArrayView1<'_, f64>| Ok(himmelblau(x)),
        &bounds,
        None,
        &mut ChaCha8Rng::seed_from_u64(SEED),
        &options,
        None,
    )?;

    explain_steps(&out, &result)?;

    show_population(&out, "Direct sampling", &result, &bounds, himmelblau, 0.)?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::population::PopulationResult,
) -> Result<()> {
    let population = result
        .final_population
        .as_ref()
        .ok_or_else(|| DesignOptError::Numerical("No retained samples.".into()))?;
    let costs: Vec<_> = population.points.outer_iter().map(himmelblau).collect();
    let mut best = 0;
    for (batch, values) in costs.chunks(BATCH_SIZE).enumerate() {
        for (i, &cost) in values.iter().enumerate() {
            if cost < costs[best] {
                best = BATCH_SIZE * batch + i;
            }
        }
        let retained = &result.history[batch];
        if retained
            .point
            .as_ref()
            .is_none_or(|point| point.view() != population.points.row(best))
            || retained.objective_value != Some(costs[best])
        {
            return Err(DesignOptError::Numerical(
                "The first cheapest design must remain the incumbent.".into(),
            ));
        }
        if batch == 0 {
            say!(out, "First batch costs {values:.3?}.");
            say!(
                out,
                "Row {} wins with cost {:.4} at {}.",
                best + 1,
                costs[best],
                population.points.row(best)
            );
        }
    }
    say!(
        out,
        "Row {} has the lowest cost across all batches.",
        best + 1
    );
    if result.public_status() != designopt_point::OptimizationStatus::MaxEvaluations
        || result.success
    {
        return Err(DesignOptError::Numerical(
            "Exhausting the budget gives no success signal.".into(),
        ));
    }
    Ok(())
}
