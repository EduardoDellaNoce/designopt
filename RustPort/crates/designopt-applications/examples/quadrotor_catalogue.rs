//! Evaluate the reference quadrotor using an explicitly supplied caller-owned catalogue folder.
//!
//! The folder holds the five component facet files `motor_facets.csv`, `frame_facets.csv`, `esc_facets.csv`,
//! `battery_facets.csv`, and `propeller_facets.csv`. The crate README describes their columns.
//! The crate folder `data/quadrotor_catalogues` holds one such catalogue.
//!
//! Run with `cargo run -p designopt-applications --features catalogue-io --example quadrotor_catalogue -- <folder>`.
//! Source designs use rpm/V, amperes, grams, inches, and milliampere-hours. Physical outputs retain documented units.
//! No catalogue data or inferred feasibility region is supplied by this example.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_applications::{
    FleetConfig, QUADROTOR_COMPONENT_NAMES, QUADROTOR_PERFORMANCE_NAMES, QuadrotorOptions,
    drone_individual_design_model_with_options, load_quadrotor_catalogues,
    reference_quadrotor_design,
};
use designopt_io::csv::CsvOptions;

/// Load the five caller-owned files, evaluate one fleet alternative, and print physical meaning and catalogue evidence.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args_os().skip(1);
    let folder = arguments.next().ok_or("supply exactly one caller-owned catalogue folder; this example has no bundled default data")?;
    if arguments.next().is_some() {
        return Err("supply exactly one caller-owned catalogue folder".into());
    }
    println!("Reading five caller-provided component boundaries.");
    let loaded = load_quadrotor_catalogues(folder, &CsvOptions::default())?;
    let design = reference_quadrotor_design();
    let fleet = FleetConfig::new(200.0, 10, -0.2)?;
    let result = drone_individual_design_model_with_options(
        design.view(),
        &fleet,
        &loaded.catalogues,
        &QuadrotorOptions {
            keep_diagnostics: true,
            ..Default::default()
        },
    )?;
    println!("Reference design with 200 g carried payload; ten-aircraft fleet.");
    println!("Supply voltage [V]: {}", fleet.system().battery_voltage());
    println!(
        "Accepted motor speed [rev/s]: {}; voltage bound active: {}",
        result.speed_diagnostics().accepted_rotational_speed[0],
        result.speed_diagnostics().voltage_bound_active[0],
    );
    println!(
        "Available thrust supports weight: {}",
        result.can_hover()[0]
    );
    for (column, name) in QUADROTOR_PERFORMANCE_NAMES.iter().enumerate() {
        println!("    {name}: {:.10e}", result.performance()[[0, column + 5]]);
    }
    if !result.can_hover()[0] {
        println!(
            "Ideal hover minutes remain a conditional energy estimate. This design cannot sustain hover."
        );
    }
    for (column, name) in QUADROTOR_COMPONENT_NAMES.iter().enumerate() {
        println!(
            "    fleet {name} cost, source monetary units: {:.10e}",
            result.performance()[[0, column]]
        );
        println!(
            "    {name} signed caller-boundary score: {:.10e}",
            result.physical_feasibility()[[0, column]]
        );
    }
    println!("Catalogue membership is interpolation evidence, not proof of product availability.");
    Ok(())
}
