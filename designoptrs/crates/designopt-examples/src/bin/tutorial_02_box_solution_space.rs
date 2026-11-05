//! Grow and trim a box inside a dimensionless circular requirement.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_02_box_solution_space -- --diagnostics`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result, sample_box};
use designopt_examples::{LessonOptions, unit_disk};
use designopt_plotting::{PlotOptions, scatter_svg};
use designopt_sso::{BoxSsoOptions, RequirementSpace, label_evaluation, optimize_box_seeded};
use ndarray::array;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Search in `[-1.2, 1.2]^2` from the feasible origin and print independent sampled acceptance.
/// The returned box is approximate. Neither iteration termination nor perfect sampled purity certifies every design.
fn main() -> Result<()> {
    let command = LessonOptions::from_env()?;
    let domain = DesignBox::new(array![-1.2, -1.2], array![1.2, 1.2])?;
    let initial = DesignBox::new(array![0.0, 0.0], array![0.0, 0.0])?;
    let options = BoxSsoOptions {
        number_samples: 200,
        maximum_iterations: Some(30),
        retain_history: command.diagnostics,
        save_evaluated_samples: command.diagnostics,
        save_labels: command.diagnostics,
        ..Default::default()
    };
    // Each iteration grows, samples, evaluates, labels, and trims. Rejected samples constrain the next box faces.
    let result = optimize_box_seeded(&mut unit_disk, &initial, &domain, &options, 12)?;
    let candidate = &result.candidate_box;
    println!(
        "Termination: {:?}; iterations: {}; search rows: {}",
        result.termination_reason, result.n_iterations, result.evaluated_rows
    );
    println!(
        "Candidate: {} to {}; area: {:.6}",
        candidate.lower(),
        candidate.upper(),
        candidate.volume()
    );
    println!("Analytic largest inscribed square: half-width 1/sqrt(2), area 2");

    // A separate generator keeps validation independent of search decisions and search work counts.
    let validation = sample_box(candidate, 4000, &mut ChaCha8Rng::seed_from_u64(912))?;
    let labels = label_evaluation(&unit_disk(validation.view())?, RequirementSpace::Omega1)?;
    let accepted = labels.is_acceptable.iter().filter(|label| **label).count();
    println!(
        "Independent sampled purity: {accepted}/4000 = {:.5}",
        accepted as f64 / 4000.0
    );
    let farthest_squared_radius: f64 = (0..2)
        .map(|axis| {
            candidate.lower()[axis]
                .abs()
                .max(candidate.upper()[axis].abs())
                .powi(2)
        })
        .sum();
    println!(
        "Farthest corner squared radius: {farthest_squared_radius:.6}; a value above one proves a violation"
    );
    for record in &result.iterations {
        println!(
            "{:?} {}: purity {:.4}, measure {:.6}, rollback {}",
            record.phase, record.iteration, record.purity, record.measure_after, record.rolled_back
        );
    }
    if command.output_directory.is_some() {
        let plot = scatter_svg(
            validation.view(),
            Some(&labels.is_acceptable.to_vec()),
            &PlotOptions {
                title: "Independent validation of the sampled solution box".into(),
                ..Default::default()
            },
        )?;
        command.write_svg("box_validation.svg", &plot)?;
    }
    Ok(())
}
