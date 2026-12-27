//! How far can the fastest particle move?
//!
//! Himmelblau's function has four wells on [-4, 4]². The two squares
//! vanish together at (3, 2), so zero is the global minimum cost.
//!
//! A particle carries a velocity and remembers its best position. Inertia
//! keeps part of the old velocity. Independent random pulls attract the
//! particle to its personal best and the swarm's best. The first personal
//! pull vanishes because the particle starts at its own best. Each velocity
//! component can cover at most one fifth of the box width per step.
//! The particle moves even if its cost rises. Only an improvement changes
//! its memory.
//!
//! Change SEED to 7. Which well attracts the best observation?
//! Run `cargo run -p designopt-examples --bin particle_swarm` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_population, say};
use designopt_point::population::{
    ParticleSwarmOptions, PopulationDetails, PopulationOptions, particle_swarm,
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
        .read_env("How far can the fastest particle move?")?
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
    let options = ParticleSwarmOptions {
        population: PopulationOptions {
            population_size: initial.nrows(),
            max_iterations: 45,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = particle_swarm(
        &mut |x: ArrayView1<'_, f64>| Ok(himmelblau(x)),
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(SEED),
        &options,
        None,
    )?;
    explain_steps(&out, &initial, &options, &result)?;

    show_population(&out, "Particle swarm", &result, &bounds, himmelblau, 0.)?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    initial: &ndarray::Array2<f64>,
    options: &ParticleSwarmOptions,
    result: &designopt_point::population::PopulationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Missing generation one.".into()))?;
    let Some(PopulationDetails::ParticleSwarm {
        velocities,
        starting_global_best,
        ..
    }) = &first.details
    else {
        return Err(DesignOptError::Numerical(
            "Missing first-generation decisions.".into(),
        ));
    };
    // Select the longest velocity, as in the stage figure. Keep the first tie.
    let mut i = 0;
    for (j, v) in velocities.outer_iter().enumerate() {
        if v.dot(&v) > velocities.row(i).dot(&velocities.row(i)) {
            i = j;
        }
    }
    let leader = starting_global_best
        .as_ref()
        .ok_or_else(|| DesignOptError::Numerical("Missing swarm leader.".into()))?;
    let limit = 0.2 * 8.;
    // Each particle starts at its personal best. Its first personal pull is zero.
    let mut replay = ChaCha8Rng::seed_from_u64(SEED);
    let initial_velocity = initial.mapv(|_| limit * (2. * replay.random::<f64>() - 1.));
    let mut position = initial.row(i).to_owned();
    for row in 0..=i {
        for j in 0..2 {
            let _personal = replay.random::<f64>();
            let social = replay.random::<f64>();
            if row == i {
                let v = options.inertia * initial_velocity[(i, j)]
                    + options.social * social * (leader[j] - position[j]);
                position[j] = (position[j] + v.clamp(-limit, limit)).clamp(-4., 4.);
                say!(
                    out,
                    "Coordinate {} velocity {v:.4}, limited to {:.4}.",
                    j + 1,
                    v.clamp(-limit, limit)
                );
            }
        }
    }
    let next = first
        .population
        .as_ref()
        .ok_or_else(|| DesignOptError::Numerical("Missing moved particles.".into()))?;
    say!(
        out,
        "Particle {} at {} follows leader {leader}. Predicted {position:.4}. Recorded {:.4}.",
        i + 1,
        initial.row(i),
        next.points.row(i)
    );
    if position
        .iter()
        .zip(next.points.row(i))
        .any(|(a, b)| (a - b).abs() > 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "The limited velocity must explain the move.".into(),
        ));
    }
    Ok(())
}
