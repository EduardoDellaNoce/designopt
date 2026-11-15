//! Independently qualify and repair stored quadrotor product starts with caller-owned component catalogues.
//! From designoptrs, run `cargo run --release -p designopt-examples --features catalogue-io --bin application_uav_seed_search -- CATALOGUE_FOLDER`.
//! The folder must hold the five component facet files of `designopt-applications`. This example has no bundled catalogue default.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_applications::load_quadrotor_catalogues;
use designopt_examples::uav_seed_search::{
    UavSeedSearchOptions, UavSeedStarts, uav_problem, uav_seed_search, uav_variant_evaluator,
};
use ndarray::{Axis, Slice};

/// Check each product's stored start, apply at most 60 local BFGS SQP iterations when it fails, and report independent qualification.
/// A missing seed is an incomplete local search, not proof of infeasibility. All model units follow the component guide.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args_os().skip(1);
    let folder = arguments
        .next()
        .ok_or("supply exactly one caller-owned catalogue folder")?;
    if arguments.next().is_some() {
        return Err("supply exactly one caller-owned catalogue folder".into());
    }
    println!("Reading the five caller-owned component catalogue boundaries.");
    let loaded = load_quadrotor_catalogues(folder, &Default::default())?;
    let problem = uav_problem()?;
    let mut options = UavSeedSearchOptions::new(1, 1)?;
    // The quadrotor model is deterministic, so a repeated repair design can reuse its model row.
    options.repair.reuse_repeated_designs = true;
    for (variant, name) in problem.variant_names.iter().enumerate() {
        println!("Checking stored start for {name}; repair runs only when qualification fails.");
        let mut evaluator = uav_variant_evaluator(&problem, variant, &loaded.catalogues)?;
        let rows = problem
            .initial_designs
            .slice_axis(Axis(0), Slice::from(variant..variant + 1));
        let result = uav_seed_search(
            &mut evaluator,
            &problem.design_space,
            UavSeedStarts::Samples(rows),
            &options,
            None,
        )?;
        println!(
            "{name}: accepted {}, attempts {}, complete {}, repaired {}, elapsed {:.3} s",
            result.accepted,
            result.attempts,
            result.complete,
            result.repairs.first().is_some_and(Option::is_some),
            result.elapsed_seconds,
        );
        println!(
            "    final original deficits: {:?}",
            result.residuals.first()
        );
        if let Some(Some(repair)) = result.repairs.first() {
            println!(
                "    repair model rows: {}; epigraph slack: {}",
                repair.model_evaluations, repair.largest_deficit
            );
            if let Some(solver) = &repair.solver_result {
                println!(
                    "    native solver status: {:?}; iterations: {}; message: {}",
                    solver.status, solver.n_iterations, solver.message
                );
            }
        }
    }
    Ok(())
}
