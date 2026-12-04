//! Evaluate two steel tube designs of the two-bar truss under a 60 kN downward load.
//!
//! Each design row holds the outer radius, the wall thickness, and Young's modulus of both bars.
//! The density and the yield strength of steel are fixed. The example shows how a parametric
//! evaluator turns design rows into named performance measures.
//!
//! Run `cargo run -p designopt-truss --example two_bar_tubes` from designoptrs.
//! Lengths use metres, forces newtons, moduli and stresses pascals, and mass kilograms.
//!
//! What the output means, per design:
//!
//! - `displacement_in_load_direction` is the displacement of the loaded node along the load.
//! - `mass` is the total bar mass.
//! - `stress_to_yield_ratio[i]` above one means that bar `i` yields.
//! - `buckling_ratio[i]` above one means that the compression of bar `i` exceeds its Euler load.
//! - The axial forces are positive in tension; the equilibrium backward error checks the solve.
//!
//! The second design has a larger radius, so it is stiffer and heavier. Change the radius, thickness,
//! or modulus below to see the tradeoff between stiffness and mass.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_truss::{
    TrussEvaluationOptions, evaluate_truss_bar_properties_fixed_material_with_options,
    two_bar_definition,
};
use ndarray::array;

/// Evaluate the two designs and print their performance measures and their axial forces.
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
