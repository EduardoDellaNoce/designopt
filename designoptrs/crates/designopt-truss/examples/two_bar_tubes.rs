//! Evaluate two steel tube designs under a 60 kN downward load.
//!
//! Run `cargo run -p designopt-truss --example two_bar_tubes` from designoptrs.
//! Lengths use metres, forces use newtons, and moduli use pascals.
//! Change the radius, thickness, or modulus below to inspect stiffness and mass tradeoffs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_truss::{
    TrussEvaluationOptions, evaluate_truss_bar_properties_fixed_material_with_options,
    two_bar_definition,
};
use ndarray::array;

/// Evaluate two positive tube-property rows and print aligned engineering measures and equilibrium evidence.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let definition = two_bar_definition(-60_000.0)?;
    // Each element consumes radius, wall thickness, and Young's modulus.
    let designs = array![
        [0.03, 0.003, 210e9, 0.03, 0.003, 210e9],
        [0.04, 0.003, 210e9, 0.04, 0.003, 210e9]
    ];
    let result = evaluate_truss_bar_properties_fixed_material_with_options(
        designs.view(),
        &definition,
        7_850.0,
        250e6,
        None,
        &TrussEvaluationOptions {
            keep_diagnostics: true,
            ..Default::default()
        },
    )?;
    for sample in 0..designs.nrows() {
        println!("Design {sample}");
        for (column, name) in result.performance_names.iter().enumerate() {
            println!("    {name}: {:.8e}", result.performance[[sample, column]]);
        }
        let diagnostics = result.diagnostics.as_ref().expect("diagnostics requested");
        if let Some(response) = &diagnostics.responses[sample] {
            println!(
                "    axial force, tension positive: {:?} N",
                response.axial_force
            );
            println!(
                "    equilibrium backward error: {:.3e}",
                response.equilibrium_backward_error
            );
        }
    }
    Ok(())
}
