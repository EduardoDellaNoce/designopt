//! Evaluate the reference quadrotor with the bundled catalogue or a caller catalogue folder.
//!
//! The example evaluates one design for a ten-aircraft fleet with a 200 g payload. It prints the motor
//! speed bound, whether the thrust supports the weight, the five physical responses, and, per component,
//! the fleet cost and the catalogue score. A nonpositive score means that the component lies inside the
//! catalogue hull. Membership marks the interpolation range of the catalogue, not product availability.
//!
//! Run `cargo run -p designopt-examples --example quadrotor_catalogue` to use the bundled catalogue.
//! Add `-- <folder>` to read the five facet files `motor_facets.csv`, `frame_facets.csv`, `esc_facets.csv`,
//! `battery_facets.csv`, and `propeller_facets.csv` of that folder instead.
//! `catalogue_csv_header` and `catalogue_hull_from_csv_records` document their columns.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::applications::{
    FleetConfig, QUADROTOR_COMPONENT_NAMES, QUADROTOR_PERFORMANCE_NAMES, QuadrotorOptions,
    bundled_quadrotor_catalogues, drone_individual_design_model_with_options,
    load_quadrotor_catalogues, reference_quadrotor_design,
};
use designopt_io::csv::CsvOptions;

/// Use the bundled catalogue or load the five caller files, evaluate one fleet alternative, and print
/// its responses, costs, and catalogue scores.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args_os().skip(1);
    let folder = arguments.next();
    if arguments.next().is_some() {
        return Err("supply at most one caller-owned catalogue folder".into());
    }
    let catalogues = match folder {
        Some(folder) => {
            println!("Reading five caller-provided component boundaries.");
            load_quadrotor_catalogues(folder, &CsvOptions::default())?.catalogues
        }
        None => {
            println!("Using the bundled quadrotor catalogue.");
            bundled_quadrotor_catalogues()?
        }
    };
    let design = reference_quadrotor_design();
    let fleet = FleetConfig::new(200.0, 10, -0.2)?;
    let result = drone_individual_design_model_with_options(
        design.view(),
        &fleet,
        &catalogues,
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
