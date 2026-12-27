//! How does a draw select the first parent?
//!
//! Himmelblau's function has four wells on [-4, 4]². The two squares
//! vanish together at (3, 2), so zero is the global minimum cost.
//!
//! Roulette-wheel selection gives each parent a slice of the unit interval.
//! The slice width is proportional to fitness. Here fitness falls linearly
//! from one at the best cost to zero at the worst. A uniform draw picks the
//! slice that contains it. The second parent cannot be the first.
//! Crossover combines parents. Mutation replaces coordinates at random.
//! Survivor selection can keep an older design when the new one costs more.
//! Even a population that converges can stop above the known minimum.
//!
//! Change SEED to 7. Which well attracts the best observation?
//! Run `cargo run -p designopt-examples --bin genetic_algorithm` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_population, say};
use designopt_point::population::{
    GeneticAlgorithmOptions, PopulationDetails, PopulationOptions, genetic_algorithm,
};
use ndarray::{ArrayView1, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SEED: u64 = 4;
fn himmelblau(x: ArrayView1<'_, f64>) -> f64 {
    (x[0].powi(2) + x[1] - 11.).powi(2) + (x[0] + x[1].powi(2) - 7.).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("How does a draw select the first parent?")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![-4., -4.], array![4., 4.])?;
    let initial = array![
        [-3., 0.],
        [-2., 3.],
        [-3., -2.],
        [-1., -1.],
        [1., 1.],
        [2., 3.],
        [3., -1.],
        [0., -3.]
    ];
    let options = GeneticAlgorithmOptions {
        population: PopulationOptions {
            population_size: initial.nrows(),
            max_iterations: 45,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = genetic_algorithm(
        &mut |x: ArrayView1<'_, f64>| Ok(himmelblau(x)),
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(SEED),
        &options,
        None,
    )?;
    explain_steps(&out, &initial, &result)?;

    show_population(&out, "Genetic algorithm", &result, &bounds, himmelblau, 0.)?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    initial: &ndarray::Array2<f64>,
    result: &designopt_point::population::PopulationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Missing generation one.".into()))?;
    let Some(PopulationDetails::Genetic {
        fitness,
        parent_indices,
        ..
    }) = &first.details
    else {
        return Err(DesignOptError::Numerical(
            "Missing first-generation decisions.".into(),
        ));
    };
    // The supplied population leaves the first random draw for parent selection.
    let costs: Vec<_> = initial.outer_iter().map(himmelblau).collect();
    let worst = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let best = costs.iter().copied().fold(f64::INFINITY, f64::min);
    let weights: Vec<_> = costs
        .iter()
        .map(|value| (worst - value) / (worst - best))
        .collect();
    let total: f64 = weights.iter().sum();
    let draw = ChaCha8Rng::seed_from_u64(SEED).random::<f64>();
    let [a, b] = parent_indices[0];
    let lower = weights[..a].iter().sum::<f64>() / total;
    let upper = lower + weights[a] / total;
    say!(
        out,
        "The first draw is {draw:.4}. Member {} owns the interval [{lower:.4}, {upper:.4}).",
        a + 1
    );
    say!(
        out,
        "The first couple is {} and {}. Their costs are {} and {}.",
        a + 1,
        b + 1,
        costs[a],
        costs[b]
    );
    if !(lower..upper).contains(&draw)
        || weights
            .iter()
            .zip(fitness)
            .any(|(x, y)| (x - y).abs() > 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "The chosen parent must own the sampled interval.".into(),
        ));
    }
    Ok(())
}
