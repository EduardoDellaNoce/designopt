//! Explore stored car-crash responses with X-Ray, without evaluating a model inside X-Ray.
//! From `designoptrs`: `cargo run --release -p designopt-examples --bin application_xray_stored_data -- --optimize`.
//!
//! The example draws uniform five-variable crash designs and evaluates the crash model once.
//! It binds these designs and their direct responses to an X-Ray domain.
//! Each projection shows the stored rows whose other coordinates lie inside the solution box.
//! Changing a requirement relabels the rows without running the model again.
//! The rows describe tested designs only. An empty part of a plot is not evidence that designs there are good.
//!
//! Options: `--rows N` (default 50000), `--seed N` (default 5), and `--optimize`.
//! `--optimize` trims the solution box to the valid stored rows. It evaluates no new design and does not grow the box.
//!
//! A plain run saves `Console Output.txt` into a new run folder
//! `RESULTS/application_xray_stored_data/YYYY-MM-DD_HH-MM-SS` below the current folder. It exports the X-Ray
//! bundle (one SVG figure per pair, CSV results, and a portable JSON session) into the new subfolder
//! `xray_stored_data` of the run folder, then opens the figure index of the SVG figures.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY`
//! replaces `RESULTS` as the parent of the run folder.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

use designopt_core::sample_box;
use designopt_examples::crash_xray::{CRASH_EVALUATOR_ID, CRASH_EVALUATOR_VERSION, evaluate_crash};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_xray::{
    JobControl, XRayDomain, XRaySampleData, XRaySession, compute_stored_projections,
    trim_stored_box,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Command-line inputs of this example. Every option has a default, so the example runs without arguments.
struct Arguments {
    rows: usize,
    seed: u64,
    optimize: bool,
}

/// Read the three options of this example and the common run options, and reject anything else.
/// `--rows` must be a positive integer and `--seed` an unsigned integer.
/// Return the example inputs and the run options (`--no-show`, `--no-save`, `--output DIRECTORY`).
/// Reading the options creates no file.
fn arguments() -> std::result::Result<(Arguments, RunOptions), Box<dyn std::error::Error>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut arguments = Arguments {
        rows: 50_000,
        seed: 5,
        optimize: false,
    };
    let mut inputs = std::env::args().skip(1);
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        match flag.as_str() {
            "--optimize" => arguments.optimize = true,
            "--rows" | "--seed" => {
                let value = inputs
                    .next()
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                match flag.as_str() {
                    "--rows" => arguments.rows = value.parse()?,
                    _ => arguments.seed = value.parse()?,
                }
            }
            _ => {
                return Err(format!(
                    "unknown option {flag}; use --rows N, --seed N, --optimize, {}",
                    run.accepted_options()
                )
                .into());
            }
        }
    }
    if arguments.rows == 0 {
        return Err("--rows must be positive".into());
    }
    Ok((arguments, run))
}

/// Draw crash designs, evaluate the model once, and explore the stored rows.
/// The packaged workbook declares the variables, the impact speed, and the three requirements.
/// A good design meets all three requirements. The model has no physical feasibility requirement,
/// so a good design is valid. The trimmed box describes stored evidence and does not certify unsampled designs.
/// A saved run exports the X-Ray bundle into the run folder.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let (arguments, run) = arguments()?;
    let workbook = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/XRayInputCarCrash.xlsx");
    let config = designopt_xray::workbook::read_xray_workbook(
        &workbook,
        CRASH_EVALUATOR_ID,
        CRASH_EVALUATOR_VERSION,
        &Default::default(),
        &Default::default(),
    )?;
    // The inputs and the packaged workbook are valid, so the run folder can start.
    let out = run.start()?;

    // One model run: uniform designs over the design space, then their direct responses.
    let mut rng = ChaCha8Rng::seed_from_u64(arguments.seed);
    let designs = sample_box(&config.design_space()?, arguments.rows, &mut rng)?;
    let speed: Vec<f64> = config.parameters.iter().map(|p| p.value).collect();
    let measures = evaluate_crash(designs.view(), &speed)?.performance;
    let data = XRaySampleData::new(
        designs.view(),
        measures.view(),
        None,
        config.variables.iter().map(|v| v.name.clone()).collect(),
        config.quantities.iter().map(|q| q.name.clone()).collect(),
    )?;
    say!(out, "Stored {} rows from one model run.", arguments.rows);

    // From here on, X-Ray has no model. It selects and labels the stored rows.
    let mut domain = XRayDomain::from_samples(config, data)?;
    if arguments.optimize {
        let trimmed = trim_stored_box(&domain, None, arguments.seed)?;
        say!(
            out,
            "Trimmed box holds {} of {} valid rows and {} other rows; search complete: {}; passes: {}",
            trimmed.number_valid_rows,
            trimmed.total_valid_rows,
            trimmed.number_other_rows,
            trimmed.trimming_complete,
            trimmed.trimming_passes
        );
        domain.set_solution_box(&trimmed.candidate_box)?;
    }
    let control = JobControl::new(domain.config().limits.maximum_wall_time_seconds)?;
    let result = compute_stored_projections(&domain, arguments.seed, &control)?;
    for projection in &result.projections {
        // A stored panel holds the indices of its rows into the shared stored evaluation.
        let rows = projection.len();
        let good = (0..rows)
            .filter(|&row| projection.row_labels(row).is_good_performance)
            .count();
        say!(
            out,
            "Pair {:?}: {rows} stored rows inside the other-coordinate box, {good} good",
            projection.pair
        );
    }
    say!(
        out,
        "Evaluator rows: 0; sampler calls: {}; projections: {}",
        result.sampling.calls,
        result.projections.len()
    );
    let mut session = XRaySession::new(domain);
    session.commit_projections(result)?;
    // The run folder is new, so the bundle folder does not exist yet. The export never replaces a path.
    if let Some(folder) = out.folder() {
        for path in session.export_bundle(folder.join("xray_stored_data"))? {
            say!(out, "Export: {}", path.display());
        }
    }
    out.finish()?;
    Ok(())
}
