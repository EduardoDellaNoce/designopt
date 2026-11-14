//! Minimize mapped cantilever mass using explicit response columns and native constrained point optimization.
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_beam_point -- --diagnostics`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{
    LessonOptions,
    beam_point::{BeamPointStudy, minimize_beam_mass},
};
use designopt_point::constrained::{ConstrainedOptions, SequentialOptions};
use ndarray::array;

/// Minimize mass for a 0.04 m wide steel cantilever by choosing height in [0.02, 0.12] metres.
/// Deflection is at most 0.005 m and stress is at most 150 MPa. Print raw response channels and normalized residuals.
/// Deterministic response reuse (the last design, then the retained responses) shares physical evidence between
/// objective and constraint callbacks; physical work remains separately counted.
fn main() -> Result<()> {
    let command = LessonOptions::from_env_for(true, false)?;
    let study = BeamPointStudy {
        objective_column: 0,   // Explicitly select mass, not deflection or stress.
        objective_scale: 30.0, // Fixed kilograms; no observed-data normalization.
        ..Default::default()
    };
    let bounds = DesignBox::new(array![0.02], array![0.12])?;
    println!(
        "Objective column {} / fixed scale {} kg; deflection scale {} m; stress scale {} Pa",
        study.objective_column,
        study.objective_scale,
        study.maximum_deflection,
        study.maximum_stress
    );
    println!(
        "Solver feasibility tolerance: 1e-8 per normalized residual; exact satisfaction uses residual <= 0."
    );
    let p = study.parameters;
    let minimum_height = bounds.lower()[0]
        .max(
            (4.0 * p.force * p.length.powi(3)
                / (p.young_modulus * study.fixed_width * study.maximum_deflection))
                .cbrt(),
        )
        .max((6.0 * p.force * p.length / (study.fixed_width * study.maximum_stress)).sqrt());
    let result = minimize_beam_mass(
        study,
        &bounds,
        0.09,
        &SequentialOptions {
            common: ConstrainedOptions {
                max_iterations: 60,
                max_evaluations: Some(400),
                retain_history: command.diagnostics,
                ..Default::default()
            },
            quadratic_program_options: designopt_point::programming::ActiveSetOptions {
                retain_history: command.diagnostics,
                ..Default::default()
            },
            ..Default::default()
        },
        true, // This fixed-parameter physical model is deterministic. Disable reuse for noisy or stateful mappings.
    )?;
    let solver = &result.optimization;
    println!("Analytic minimum height: {minimum_height:.10} m");
    println!(
        "Height: {} m; scaled mass objective: {:?}; status {}; feasible {:?}; final checked {}; success {}",
        solver.point,
        solver.objective_value,
        solver.status.as_str(),
        solver.feasible,
        solver.final_checked,
        solver.success
    );
    println!(
        "Objective callbacks {}; constraint callbacks {}; actual physical rows {}; cache hits {}",
        solver.counts.objective,
        solver.counts.constraints,
        result.work.physical_rows,
        result.work.cache_hits
    );
    if let Some(final_evaluation) = &result.final_evaluation {
        println!(
            "Raw columns [mass kg, deflection m, stress Pa]: {}",
            final_evaluation.raw_response.performance_measure()
        );
        println!(
            "Performance inequalities [inactive mass, deflection, stress]: {}",
            final_evaluation.performance_residuals
        );
        println!(
            "Separate physical-feasibility inequalities: {}",
            final_evaluation.physical_residuals
        );
    }
    println!(
        "Final callback checks can reuse one physical response under the explicit deterministic cache policy."
    );
    if !solver.success
        || !solver.final_checked
        || solver.feasible != Some(true)
        || (solver.point[0] - minimum_height).abs() > 1e-6
    {
        return Err(DesignOptError::Numerical(
            "beam recipe did not reach its analytic minimum; inspect actual solver and physical evidence".into(),
        ));
    }
    Ok(())
}
