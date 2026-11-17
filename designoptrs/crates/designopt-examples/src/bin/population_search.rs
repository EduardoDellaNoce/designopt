//! Compare three population searches on the four-well Himmelblau function.
//! From `designoptrs`: `cargo run -p designopt-examples --bin population_search`.
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//!
//! The Himmelblau function `(x^2 + y - 11)^2 + (x + y^2 - 7)^2` has four equal minima of value zero in `[-4, 4]^2`.
//! A population search keeps many designs at once, moves them with random rules, and returns the best design that it saw.
//! The example runs a genetic algorithm, differential evolution, and particle swarm optimization.
//! Each search has its own generator with the same seed, so a run repeats. No search needs a gradient.
//!
//! A search can end near a different minimum from another search, and a work limit is not convergence.
//! The printed `success` flag is true only when the method's own convergence test passed.
//! The best observed design describes tested designs. It does not prove a global minimum.
//!
//! # Particle swarm settings
//!
//! Each particle has a position `x`, a velocity `v`, its own best design `p` (personal memory),
//! and the best design of the swarm `g` (global memory). One generation updates every coordinate as
//! `v = w*v + r1*c1*(p - x) + r2*c2*(g - x)` and then `x = x + v`.
//! Here `w` is the inertia, `c1` the cognitive weight, and `c2` the social weight.
//! The factors `r1` and `r2` are new uniform draws on `[0, 1)` for each particle and coordinate.
//! The library clips each velocity coordinate to the velocity bound, a fraction of the box width,
//! and clips each position to the box.
//!
//! The options change these settings for the swarm only:
//! `--inertia W`, `--cognitive C1`, `--social C2`, and `--velocity-bound FRACTION`.
//! Each value must be a finite nonnegative number.
//! The defaults are the library defaults: `w = 0.7298`, `c1 = c2 = 1.49618`, and the bound 0.2.
//! Here the bound 0.2 of the width 8 limits each step to 1.6 design units.
//!
//! Theory: hold `p` and `g` fixed, as near the end of a search (the stagnation assumption), and
//! ignore the clipping. The position is then a linear recurrence with random coefficients.
//! Its mean converges when `|w| < 1` and `0 < c1 + c2 < 4*(1 + w)` (order-1 stability; the mean of each random factor is 1/2).
//! Its variance also converges when `c1 + c2 < 24*(1 - w^2)/(7 - 5*w)` for `-1 < w < 1`
//! (order-2, or mean-square, stability; Poli's stability region). Only then do the particles
//! contract around their memories. The defaults are the Clerc-Kennedy constriction values:
//! `c1 + c2 = 2.99` is below the order-2 limit 3.35 at `w = 0.7298`, so the swarm contracts.
//!
//! Exercise: run `-- --inertia 0.95 --cognitive 0.9 --social 1.9`. Then `c1 + c2 = 2.8` is far
//! above the order-2 limit 1.04 at `w = 0.95`. The variance grows, so the particles keep wide
//! oscillations, and only the velocity bound and the box keep them finite. Over seeds 1 to 30 at
//! the lesson budget, this setting gave a median objective error of 8.6e-3, against 1.2e-4 for the
//! defaults. A smaller velocity bound, such as 0.125 (one design unit), gave a lower median error
//! (8.9e-5) but a lower error on only 15 of the 30 seeds, so the lesson keeps the library bound.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_point::population::{
    DifferentialEvolutionOptions, GeneticAlgorithmOptions, ParticleSwarmOptions, PopulationOptions,
    PopulationResult, VelocityBounds, differential_evolution, genetic_algorithm, particle_swarm,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Himmelblau's function. It is nonnegative, with four global minima of value zero.
fn himmelblau(point: ArrayView1<'_, f64>) -> Result<f64> {
    let (x, y) = (point[0], point[1]);
    Ok((x * x + y - 11.0).powi(2) + (x + y * y - 7.0).powi(2))
}

/// Print one result row through `out`: the best design, its objective error to the known minimum value zero,
/// and the actual work.
fn report(out: &RunOutput, name: &str, result: &PopulationResult) {
    say!(
        out,
        "{name}: status {}; success {}; best {:?}; objective error {:?}; generations {}; objective calls {}",
        result.status.as_str(),
        result.success,
        result.point.as_ref().map(|point| point.to_vec()),
        result.objective_value,
        result.n_iterations,
        result.evaluations
    );
}

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options `--no-save` and `--output DIRECTORY` go to the returned [`RunOptions`].
/// The swarm options `--inertia`, `--cognitive`, `--social`, and `--velocity-bound` replace the library
/// defaults. Each swarm option needs a finite nonnegative number, which is the domain that `particle_swarm`
/// requires. The velocity bound is a fraction of the box width. The domain check runs here, so invalid
/// input creates no run folder and runs no search.
///
/// Output: the run options, which have not created a folder yet, and the swarm options.
/// Return an input error for an unknown option, a missing value, or a value outside the domain.
fn parse_arguments(
    arguments: impl IntoIterator<Item = String>,
) -> Result<(RunOptions, ParticleSwarmOptions)> {
    let mut options = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    );
    let mut swarm = ParticleSwarmOptions::default();
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if options.accept(&flag, &mut inputs)? {
            continue;
        }
        let value = inputs
            .next()
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))
            .and_then(|text| {
                text.parse::<f64>()
                    .ok()
                    .filter(|number| number.is_finite() && *number >= 0.0)
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(format!(
                            "{flag} requires a finite nonnegative number, not {text}"
                        ))
                    })
            });
        match flag.as_str() {
            "--inertia" => swarm.inertia = value?,
            "--cognitive" => swarm.cognitive = value?,
            "--social" => swarm.social = value?,
            "--velocity-bound" => swarm.velocity_bounds = VelocityBounds::Magnitude(value?),
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the swarm options are --inertia, --cognitive, --social, and --velocity-bound, and the run options are {}",
                    options.accepted_options()
                )));
            }
        }
    }
    Ok((options, swarm))
}

/// Run the three searches from the same box, start design, population size, and generation limit.
/// Print the swarm settings with their order-2 stability limit before the swarm runs.
fn main() -> Result<()> {
    let (options, swarm_options) = parse_arguments(std::env::args().skip(1))?;
    let out = options.start()?;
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
    report(&out, "Genetic algorithm", &genetic);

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
    report(&out, "Differential evolution", &evolution);

    // Particle swarm: each particle blends its inertia, its own best design, and the swarm's best design.
    let (w, c1, c2) = (
        swarm_options.inertia,
        swarm_options.cognitive,
        swarm_options.social,
    );
    if w.abs() < 1.0 {
        let limit = 24.0 * (1.0 - w * w) / (7.0 - 5.0 * w);
        say!(
            out,
            "Swarm settings: inertia {w}, cognitive {c1}, social {c2}; c1 + c2 = {:.4}, order-2 limit {limit:.4} ({})",
            c1 + c2,
            if c1 + c2 < limit {
                "the swarm contracts"
            } else {
                "outside the order-2 region; the variance grows"
            }
        );
    } else {
        say!(
            out,
            "Swarm settings: inertia {w}, cognitive {c1}, social {c2}; |inertia| >= 1 is outside every stability region"
        );
    }
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let swarm = particle_swarm(
        &mut himmelblau,
        &bounds,
        Some(initial.view()),
        &mut rng,
        &ParticleSwarmOptions {
            population,
            ..swarm_options
        },
        None,
    )?;
    report(&out, "Particle swarm", &swarm);
    say!(
        out,
        "Known minima: [3, 2], [-2.805118, 3.131312], [-3.779310, -3.283186], [3.584428, -1.848126]"
    );
    out.finish()
}
