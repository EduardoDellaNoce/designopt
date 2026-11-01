//! Solve a supported two-bar truss and compare axial forces with hand statics.
//! From `RustPort`: `cargo run -p designopt-examples --bin application_truss -- --diagnostics --output YOUR_DIRECTORY`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::LessonOptions;
use designopt_plotting::{PlotOptions, truss_svg};
use designopt_truss::{
    TrussAnalysisOptions, TrussModel, analyze_truss_with_options, prepare_truss_geometry,
    two_bar_definition,
};

/// Analyze metre-scale steel bars under a 1000-newton downward force at `(1, 0.5)`.
/// Each bar has area `1e-4 m^2` and Young's modulus `210e9 Pa`. Displacements use metres and stress uses pascals.
/// Positive axial force means tension. Supports fix both coordinates of the two left nodes.
/// Pin joints, linear elasticity, axial action, and small displacements define the model's domain.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let command = LessonOptions::from_env()?;
    let definition = two_bar_definition(-1000.0)?;
    let model = TrussModel::new(
        definition.node_positions().clone(),
        definition.connectivity().clone(),
        1e-4,
        210e9,
        definition.node_forces().clone(),
        definition.prescribed_displacements().clone(),
    )?;
    let geometry = prepare_truss_geometry(&model)?;
    // Geometry preparation can be reused. Each solve still assembles stiffness for the current areas and moduli.
    let result = analyze_truss_with_options(
        &model,
        Some(&geometry),
        &TrussAnalysisOptions {
            keep_diagnostics: command.diagnostics,
        },
    )?;
    let expected_force = 1000.0 * 1.25_f64.sqrt();
    println!("Axial forces [N]: {}", result.axial_force);
    println!(
        "Hand statics [N]: [{:.8}, {:.8}]",
        -expected_force, expected_force
    );
    if (result.axial_force[0] + expected_force).abs() > 1e-6
        || (result.axial_force[1] - expected_force).abs() > 1e-6
    {
        return Err("native truss forces disagree with hand statics by more than 1e-6 N".into());
    }
    println!(
        "Stress [Pa]: {}; displacement [m]:\n{}",
        result.stress, result.displacements
    );
    println!("Support reactions [N]:\n{}", result.reactions);
    println!(
        "Equilibrium backward error: {:.3e}; condition estimate: {:.3e} ({:?}); conditioning warning: {}",
        result.equilibrium_backward_error,
        result.conditioning_estimate,
        result.condition_estimate_kind,
        result.conditioning_warning
    );
    println!(
        "Equilibrium checks numerical consistency. It does not validate the physical idealizations."
    );
    if let Some(diagnostics) = &result.diagnostics {
        println!("Analysis diagnostics: {diagnostics:?}");
    }
    if command.output_directory.is_some() {
        let members: Vec<[usize; 2]> = model
            .connectivity()
            .rows()
            .into_iter()
            .map(|row| [row[0], row[1]])
            .collect();
        command.write_svg(
            "truss.svg",
            &truss_svg(
                model.node_positions().view(),
                &members,
                [0, 1],
                Some(&result.axial_force.to_vec()),
                Some(result.displacements.view()),
                100.0,
                &PlotOptions {
                    title: "Two-bar truss; deformation magnified 100 times".into(),
                    x_label: "x [m]".into(),
                    y_label: "y [m]".into(),
                    ..Default::default()
                },
            )?,
        )?;
    }
    Ok(())
}
