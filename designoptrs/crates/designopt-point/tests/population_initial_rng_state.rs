//! Initial random-generator state in the population and Pareto results.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array1, ArrayView1, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return a `ChaCha8Rng` seeded with 7 and advanced by three draws, so its state differs from
/// every freshly seeded generator.
fn advanced_generator() -> ChaCha8Rng {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    for _ in 0..3 {
        rng.next_u64();
    }
    rng
}

/// Minimize the two-dimensional sphere `x0^2 + x1^2`.
fn sphere(x: ArrayView1<'_, f64>) -> Result<f64> {
    Ok(x[0].powi(2) + x[1].powi(2))
}

#[test]
/// A run records a copy of an advanced `ChaCha8Rng` before its first draw, and a new run from
/// that copy repeats the result, for differential evolution, Pareto search, and the domain
/// genetic algorithm.
///
/// Regression: the record is taken after a draw, or it does not replay the run.
fn advanced_generator_is_recorded_before_the_first_draw() {
    let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    let population = PopulationOptions {
        population_size: 6,
        max_iterations: 4,
        ..PopulationOptions::default()
    };

    let options = DifferentialEvolutionOptions {
        population: population.clone(),
        ..DifferentialEvolutionOptions::default()
    };
    let mut rng = advanced_generator();
    let first =
        differential_evolution(&mut sphere, &bounds, None, &mut rng, &options, None).unwrap();
    assert_eq!(first.initial_rng_state, Some(advanced_generator()));
    let mut replay_rng = first.initial_rng_state.clone().unwrap();
    let replay =
        differential_evolution(&mut sphere, &bounds, None, &mut replay_rng, &options, None)
            .unwrap();
    assert_eq!(replay.point, first.point);
    assert_eq!(replay.objective_value, first.objective_value);
    assert_eq!(replay.counts, first.counts);

    let mut vector = |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> {
        Ok(array![x[0].powi(2), (x[0] - 1.0).powi(2) + x[1].powi(2)])
    };
    let pareto_options = ParetoSearchOptions {
        population_size: 6,
        max_iterations: 4,
        ..ParetoSearchOptions::default()
    };
    let mut rng = advanced_generator();
    let first = pareto_search(&mut vector, &bounds, None, &mut rng, &pareto_options, None).unwrap();
    assert_eq!(first.initial_rng_state, Some(advanced_generator()));
    let mut replay_rng = first.initial_rng_state.clone().unwrap();
    let replay = pareto_search(
        &mut vector,
        &bounds,
        None,
        &mut replay_rng,
        &pareto_options,
        None,
    )
    .unwrap();
    assert_eq!(replay.pareto_designs, first.pareto_designs);
    assert_eq!(replay.pareto_objectives, first.pareto_objectives);
    assert_eq!(replay.counts, first.counts);

    let genetic = GeneticAlgorithmOptions {
        population,
        ..GeneticAlgorithmOptions::default()
    };
    let run_genetic = |rng: &mut ChaCha8Rng| {
        let mut objective = sphere;
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.5 - x[0]], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        genetic_algorithm_with_domain(
            &mut problem,
            None,
            rng,
            &genetic,
            &PopulationFeasibilityOptions::default(),
            None,
        )
        .unwrap()
    };
    let first = run_genetic(&mut advanced_generator());
    assert_eq!(first.initial_rng_state, Some(advanced_generator()));
    let replay = run_genetic(&mut first.initial_rng_state.clone().unwrap());
    assert_eq!(replay.point, first.point);
    assert_eq!(replay.objective_value, first.objective_value);
    assert_eq!(replay.counts, first.counts);
}

/// A small linear congruential generator, a generator type whose state a run cannot copy.
struct CongruentialGenerator(u64);

impl RngCore for CongruentialGenerator {
    /// Return the upper half of the next 64-bit state.
    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Advance the state with Knuth's multiplier and increment, and return it.
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// Fill the buffer with little-endian bytes of successive states.
    fn fill_bytes(&mut self, destination: &mut [u8]) {
        for chunk in destination.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

#[test]
/// A generator of another type gives no state, and direct sampling of explicit points, which
/// draws nothing, records none either.
///
/// Regression: an unknown or unused generator claims a replay state.
fn unknown_generator_and_explicit_samples_record_no_state() {
    let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    let options = DifferentialEvolutionOptions {
        population: PopulationOptions {
            population_size: 6,
            max_iterations: 2,
            ..PopulationOptions::default()
        },
        ..DifferentialEvolutionOptions::default()
    };
    let result = differential_evolution(
        &mut sphere,
        &bounds,
        None,
        &mut CongruentialGenerator(3),
        &options,
        None,
    )
    .unwrap();
    assert!(result.point.is_some());
    assert_eq!(result.initial_rng_state, None);

    let points = array![[0.5, 0.5], [1.0, -1.0]];
    let sampled = brute_force_sampling(
        &mut sphere,
        &bounds,
        Some(points.view()),
        &mut ChaCha8Rng::seed_from_u64(7),
        &BruteForceOptions::default(),
        None,
    )
    .unwrap();
    assert_eq!(sampled.evaluations, 2);
    assert_eq!(sampled.initial_rng_state, None);
}
