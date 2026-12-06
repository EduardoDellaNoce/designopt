//! Inspect native two-variable sections of a five-variable constant-force crash model.
//!
//! A five-variable design space cannot be drawn at once. X-Ray samples two chosen coordinates on a plane
//! and the hidden coordinates inside the solution box, then marks each sample as good or bad. The lesson
//! draws a force/force and a force/mass section of the crash model of [`designopt_examples::crash_measures`],
//! which uses SI units and constant force absorption, with no time history or occupant dynamics. A
//! projection mixes hidden values: a good-looking location does not make every hidden combination good.
//! The run prints the sample counts and acceptance counts of each section.
//!
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_xray -- --diagnostics`.
//!
//! A plain run saves `Console Output.txt` into a new run folder
//! `RESULTS/application_xray/YYYY-MM-DD_HH-MM-SS` below the current folder. It exports the X-Ray bundle
//! (one SVG figure per pair, CSV results, and a portable JSON session) into the new subfolder `xray_crash`
//! of the run folder, then opens the figure index of the SVG figures.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY`
//! replaces `RESULTS` as the parent of the run folder. `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::crash_xray::{CRASH_EVALUATOR_ID, evaluate_crash};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_xray::{
    DesignParameter, DesignVariable, JobControl, MeasuresEvaluator, QuantityOfInterest, XRayConfig,
    XRayDomain, XRaySession, compute_projections,
};

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Inspect native two-variable sections of a five-variable constant-force crash model.";

/// Sample the two sections, print the work and acceptance counts, and export the X-Ray bundle of a saved run.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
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
    // Each violated requirement gets its own color and a plain-language legend text, the values of
    // the DesignOptPy crash workbook, so the bad classes stay apart in the figures.
    let legends = [
        ("J", [238, 102, 119], "Absorption capacity is insufficient"),
        (
            "m/s^2",
            [170, 51, 119],
            "Acceleration exceeds the allowed maximum",
        ),
        ("N", [204, 187, 68], "Deformation order is invalid"),
    ];
    for (quantity, (unit, color, text)) in quantities.iter_mut().zip(legends) {
        quantity.unit = unit.into();
        quantity.violation_color = color;
        quantity.violation_text = text.into();
    }
    let mut config = XRayConfig::new(variables, quantities, CRASH_EVALUATOR_ID)?;
    config
        .parameters
        .push(DesignParameter::new("impact_speed", 15.4)?);
    config.desired_pairs = vec![[0, 1], [1, 2]];
    config.samples_per_pair = 500;
    config.batch_size = 128;
    config.retain_raw_measures = out.diagnostics();
    let plan = config.plan_workload()?;
    say!(out, "Declared workload: {plan:?}");
    let domain = XRayDomain::new(config)?;
    let mut evaluator = MeasuresEvaluator {
        evaluator: evaluate_crash,
    };
    let control = JobControl::new(30.0)?;

    // X-Ray evaluates sections of the full design space. Hidden coordinates vary inside their selected box ranges.
    // A projection mixes these hidden values. It does not mark every unobserved design at a plotted location feasible.
    let result = compute_projections(&domain, &mut evaluator, 23, &control)?;
    for projection in &result.projections {
        say!(
            out,
            "Pair {:?}: {} acceptable rows of {}",
            projection.pair,
            (0..projection.len())
                .filter(|&row| projection.row_labels(row).is_acceptable)
                .count(),
            projection.len()
        );
    }
    say!(
        out,
        "Batches: {}; elapsed: {:.6} seconds; random generator: {}",
        result.evaluation_batches,
        result.elapsed_seconds,
        result.random_algorithm
    );
    let mut session = XRaySession::new(domain);
    session.commit_projections(result)?;
    say!(
        out,
        "Evidence matches current configuration: {}",
        session.projections_current()
    );
    // The run folder is new, so the bundle folder does not exist yet. The export never replaces a path.
    if let Some(folder) = out.folder() {
        for path in session.export_bundle(folder.join("xray_crash"))? {
            say!(out, "Export: {}", path.display());
        }
    }
    out.finish()?;
    Ok(())
}
