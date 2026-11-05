//! Inspect native two-variable sections of a five-variable constant-force crash model.
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_xray -- --diagnostics --output YOUR_DIRECTORY`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::LessonOptions;
use designopt_examples::crash_xray::{CRASH_EVALUATOR_ID, evaluate_crash};
use designopt_xray::{
    DesignParameter, DesignVariable, JobControl, MeasuresEvaluator, QuantityOfInterest, XRayConfig,
    XRayDomain, XRaySession, compute_projections,
};

/// Sample two chosen force/force and force/mass sections, with hidden coordinates sampled in the solution box.
/// The model uses SI units and constant force absorption. It has no time history or occupant dynamics.
/// Print actual work and acceptance counts. Optional exports contain native SVG, CSV, and a portable JSON session.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let command = LessonOptions::from_env()?;
    let mut variables = vec![
        DesignVariable::new("force_1", 0.0, 1e6, 300e3, 450e3)?,
        DesignVariable::new("force_2", 0.0, 1e6, 450e3, 600e3)?,
        DesignVariable::new("mass", 1500.0, 2500.0, 1900.0, 2100.0)?,
        DesignVariable::new("distance_1", 0.0, 0.6, 0.3, 0.45)?,
        DesignVariable::new("distance_2", 0.0, 0.6, 0.3, 0.45)?,
    ];
    for (variable, unit) in variables.iter_mut().zip(["N", "N", "kg", "m", "m"]) {
        variable.unit = unit.into();
    }
    let mut quantities = vec![
        QuantityOfInterest::new("energy_balance", f64::NEG_INFINITY, 0.0)?,
        QuantityOfInterest::new("peak_acceleration", 0.0, 320.0)?,
        QuantityOfInterest::new("deformation_order", f64::NEG_INFINITY, 0.0)?,
    ];
    for (quantity, unit) in quantities.iter_mut().zip(["J", "m/s^2", "N"]) {
        quantity.unit = unit.into();
    }
    let mut config = XRayConfig::new(variables, quantities, CRASH_EVALUATOR_ID)?;
    config
        .parameters
        .push(DesignParameter::new("impact_speed", 15.4)?);
    config.desired_pairs = vec![[0, 1], [1, 2]];
    config.samples_per_pair = 500;
    config.batch_size = 128;
    config.retain_raw_measures = command.diagnostics;
    let plan = config.plan_workload()?;
    println!("Declared workload: {plan:?}");
    let domain = XRayDomain::new(config)?;
    let mut evaluator = MeasuresEvaluator {
        evaluator: evaluate_crash,
    };
    let control = JobControl::new(30.0)?;

    // X-Ray evaluates sections of the full design space. Hidden coordinates vary inside their selected box ranges.
    // A projection mixes these hidden values. It does not mark every unobserved design at a plotted location feasible.
    let result = compute_projections(&domain, &mut evaluator, 23, &control)?;
    for projection in &result.projections {
        println!(
            "Pair {:?}: {} acceptable rows of {}",
            projection.pair,
            projection
                .is_acceptable
                .iter()
                .filter(|label| **label)
                .count(),
            projection.samples.nrows()
        );
    }
    println!(
        "Batches: {}; elapsed: {:.6} seconds; random generator: {}",
        result.evaluation_batches, result.elapsed_seconds, result.random_algorithm
    );
    let mut session = XRaySession::new(domain);
    session.commit_projections(result)?;
    println!(
        "Evidence matches current configuration: {}",
        session.projections_current()
    );
    if let Some(directory) = &command.output_directory {
        std::fs::create_dir_all(directory)?;
        for path in session.export_bundle(directory.join("xray_crash"))? {
            println!("Export: {}", path.display());
        }
    }
    Ok(())
}
