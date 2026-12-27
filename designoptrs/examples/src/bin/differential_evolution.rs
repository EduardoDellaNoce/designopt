//! When can a difference between two designs displace a third?
//!
//! Himmelblau's function has four wells on [-4, 4]². The two squares
//! vanish together at (3, 2), so zero is the global minimum cost.
//!
//! Three members supply a donor for a separate target. Add a scaled difference
//! of two members to the remaining member, then clip to the bounds. Binomial
//! recombination copies some donor coordinates into the target. At least one
//! coordinate must come from the donor. The trial replaces the target only
//! when its cost is lower. Follow the highlighted target through the first generation.
//!
//! Change SEED to 7. Which well attracts the best observation?
//! Run `cargo run -p designopt-examples --bin differential_evolution` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_population, say};
use designopt_point::population::{
    DifferentialEvolutionOptions, PopulationDetails, PopulationOptions, differential_evolution,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

const SEED: u64 = 4;
fn himmelblau(x: ArrayView1<'_, f64>) -> f64 {
    (x[0].powi(2) + x[1] - 11.).powi(2) + (x[0] + x[1].powi(2) - 7.).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("When can a difference between two designs displace a third?")?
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
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: initial.nrows(),
            max_iterations: 45,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = differential_evolution(
        &mut |x: ArrayView1<'_, f64>| Ok(himmelblau(x)),
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(SEED),
        &options,
        None,
    )?;
    explain_steps(&out, &initial, &options, &result)?;

    show_population(
        &out,
        "Differential evolution",
        &result,
        &bounds,
        himmelblau,
        0.,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    initial: &ndarray::Array2<f64>,
    options: &DifferentialEvolutionOptions,
    result: &designopt_point::population::PopulationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Missing generation one.".into()))?;
    let Some(PopulationDetails::DifferentialEvolution {
        donor_indices,
        trials,
        recombination_factors,
        forced_coordinates,
        accepted,
        ..
    }) = &first.details
    else {
        return Err(DesignOptError::Numerical(
            "Missing first-generation decisions.".into(),
        ));
    };
    // The stage view highlights the first accepted trial, or row zero if all lose.
    let i = accepted.iter().position(|&win| win).unwrap_or(0);
    let sources = donor_indices.row(i);
    let a = initial.row(sources[0]);
    let b = initial.row(sources[1]);
    let c = initial.row(sources[2]);
    let donor = &a + &((&b - &c) * options.mutation_factor);
    let mut trial = initial.row(i).to_owned();
    for j in 0..2 {
        if forced_coordinates[i] == Some(j)
            || recombination_factors[(i, j)] < options.crossover_probability
        {
            trial[j] = donor[j].clamp(-4., 4.);
        }
    }
    let old = himmelblau(initial.row(i));
    let new = himmelblau(trial.view());
    say!(
        out,
        "Donor before clipping {a} + {} * ({b} - {c}) = {donor:.3}.",
        options.mutation_factor
    );
    say!(
        out,
        "Target {} at {} costs {old}. Trial {trial:.3} costs {new:.4}. Accepted {}.",
        i + 1,
        initial.row(i),
        accepted[i]
    );
    if trials.row(i) != trial || accepted[i] != (new < old) {
        return Err(DesignOptError::Numerical(
            "The donor and cost comparison must explain the trial.".into(),
        ));
    }
    Ok(())
}
