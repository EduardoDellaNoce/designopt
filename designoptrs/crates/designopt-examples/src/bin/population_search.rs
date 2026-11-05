//! Compare three population searches on the four-well Himmelblau function.
//! From `designoptrs`: `cargo run -p designopt-examples --bin population_search`.
//!
//! The Himmelblau function `(x^2 + y - 11)^2 + (x + y^2 - 7)^2` has four equal minima of value zero in `[-4, 4]^2`.
//! A population search keeps many designs at once, moves them with random rules, and returns the best design that it saw.
//! The example runs a genetic algorithm, differential evolution, and particle swarm optimization.
//! Each search has its own generator with the same seed, so a run repeats. No search needs a gradient.
//!
//! A search can end near a different minimum from another search, and a work limit is not convergence.
//! The printed `success` flag is true only when the method's own convergence test passed.
//! The best observed design describes tested designs. It does not prove a global minimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::population::{
    DifferentialEvolutionOptions, GeneticAlgorithmOptions, ParticleSwarmOptions, PopulationOptions,
    PopulationResult, differential_evolution, genetic_algorithm, particle_swarm,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Himmelblau's function. It is nonnegative, with four global minima of value zero.
fn himmelblau(point: ArrayView1<'_, f64>) -> Result<f64> {
    let (x, y) = (point[0], point[1]);
    Ok((x * x + y - 11.0).powi(2) + (x + y * y - 7.0).powi(2))
}

/// Print one result row: the best design, its objective error to the known minimum value zero, and the actual work.
fn report(name: &str, result: &PopulationResult) {
    println!(
        "{name}: status {}; success {}; best {:?}; objective error {:?}; generations {}; objective calls {}",
        result.status.as_str(),
        result.success,
        result.point.as_ref().map(|point| point.to_vec()),
        result.objective_value,
        result.n_iterations,
        result.evaluations
    );
}

/// Run the three searches from the same box, start design, population size, and generation limit.
fn main() -> Result<()> {
    let bounds = DesignBox::new(array![-4.0, -4.0], array![4.0, 4.0])?;
    // The first population contains this design. The sampler fills the other members uniformly.
    let initial = array![[-3.0, 0.0]];
    let population = PopulationOptions {
        population_size: 40,
        max_iterations: 30,
        ..Default::default()
    };

    // Genetic algorithm: fitness-weighted parents, heuristic crossover, and coordinate mutation.
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let genetic = genetic_algorithm(
        &mut himmelblau,
        &bounds,
        Some(initial.view()),
        &mut rng,
        &GeneticAlgorithmOptions {
            population: population.clone(),
            ..Default::default()
        },
        None,
    )?;
    report("Genetic algorithm", &genetic);

    // Differential evolution: each trial adds a scaled difference of two members to a third member.
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let evolution = differential_evolution(
        &mut himmelblau,
        &bounds,
        Some(initial.view()),
        &mut rng,
        &DifferentialEvolutionOptions {
            population: population.clone(),
            ..Default::default()
        },
        None,
    )?;
    report("Differential evolution", &evolution);

    // Particle swarm: each particle blends its inertia, its own best design, and the swarm's best design.
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let swarm = particle_swarm(
        &mut himmelblau,
        &bounds,
        Some(initial.view()),
        &mut rng,
        &ParticleSwarmOptions {
            population,
            ..Default::default()
        },
        None,
    )?;
    report("Particle swarm", &swarm);
    println!(
        "Known minima: [3, 2], [-2.805118, 3.131312], [-3.779310, -3.283186], [3.584428, -1.848126]"
    );
    Ok(())
}
