//! Minimize mapped cantilever mass using explicit response columns and native constrained point optimization.
//!
//! A 0.04 m wide steel cantilever carries a tip force. The lesson chooses the height in `[0.02, 0.12]` m
//! that minimizes mass, with tip deflection at most 0.005 m and stress at most 150 MPa
//! ([`designopt_examples::beam_point`]). The deflection limit decides the analytic minimum height, so the
//! lesson can check the solver result. It prints the solver status, the raw response columns, and the
//! normalized inequalities: a value at or below zero satisfies a requirement. The callback counts and the
//! actual model calls differ, because the objective and constraint callbacks share one response.
//!
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_beam_point -- --diagnostics`.
//!
//! A plain run saves `Console Output.txt` into a new run folder
//! `RESULTS/application_beam_point/YYYY-MM-DD_HH-MM-SS` below the current folder. The lesson draws no figure.
//! `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder.
//! `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{
    Capabilities, RunOptions,
    beam_point::{BeamPointStudy, minimize_beam_mass},
    say,
};
use designopt_point::constrained::{ConstrainedOptions, SequentialOptions};
use ndarray::array;

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Minimize mapped cantilever mass using explicit \
     response columns and native constrained point optimization.";

/// Minimize the beam mass over the height, print the responses, residuals, and work counts, and return a
/// numerical error when the solver result does not reach the analytic minimum height.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: false,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let study = BeamPointStudy {
        objective_column: 0,   // Explicitly select mass, not deflection or stress.
        objective_scale: 30.0, // Fixed kilograms; no observed-data normalization.
        ..Default::default()
    };
    let bounds = DesignBox::new(array![0.02], array![0.12])?;
    say!(
        out,
        "Objective column {} / fixed scale {} kg; deflection scale {} m; stress scale {} Pa",
        study.objective_column,
        study.objective_scale,
        study.maximum_deflection,
        study.maximum_stress
    );
    say!(
        out,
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
                retain_history: out.diagnostics(),
                ..Default::default()
            },
            quadratic_program_options: designopt_point::programming::ActiveSetOptions {
                retain_history: out.diagnostics(),
                ..Default::default()
            },
            ..Default::default()
        },
        true, // This fixed-parameter physical model is deterministic. Disable reuse for noisy or stateful mappings.
    )?;
    let solver = &result.optimization;
    say!(out, "Analytic minimum height: {minimum_height:.10} m");
    say!(
        out,
        "Height: {} m; scaled mass objective: {:?}; status {}; feasible {:?}; final checked {}; success {}",
        solver.point,
        solver.objective_value,
        solver.status.as_str(),
        solver.feasible,
        solver.final_checked,
        solver.success
    );
    say!(
        out,
        "Objective callbacks {}; constraint callbacks {}; actual physical rows {}; cache hits {}",
        solver.counts.objective,
        solver.counts.constraints,
        result.work.physical_rows,
        result.work.cache_hits
    );
    if let Some(final_evaluation) = &result.final_evaluation {
        say!(
            out,
            "Raw columns [mass kg, deflection m, stress Pa]: {}",
            final_evaluation.raw_response.performance_measure()
        );
        say!(
            out,
            "Performance inequalities [inactive mass, deflection, stress]: {}",
            final_evaluation.performance_residuals
        );
        say!(
            out,
            "Separate physical-feasibility inequalities: {}",
            final_evaluation.physical_residuals
        );
    }
    say!(
        out,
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
    out.finish()
}
