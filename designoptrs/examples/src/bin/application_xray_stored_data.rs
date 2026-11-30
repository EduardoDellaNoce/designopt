//! Explore stored car-crash responses with X-Ray, without evaluating a model inside X-Ray.
//! From `designoptrs`: `cargo run --release -p designopt-examples --bin application_xray_stored_data -- --optimize`.
//! Optional desktop use: add `--features gui` before `--bin`, then pass `--gui` after `--`.
//!
//! The example draws uniform five-variable crash designs and evaluates the crash model once.
//! It binds these designs and their direct responses to an X-Ray domain.
//! Each projection shows the stored rows whose other coordinates lie inside the solution box.
//! Changing a requirement relabels the rows without running the model again.
//! The rows describe tested designs only. An empty part of a plot is not evidence that designs there are good.
//!
//! Options: `--workbook FILE` (default: the packaged `data/XRayInputCarCrash.xlsx`; an `.xlsx` or `.ods` X-Ray
//! workbook), `--rows N` (default 50000), `--seed N` (default 5), `--monitor N` (one-based; replaces the workbook
//! monitor, 2 in the packaged workbook), `--optimize`, and `--gui`.
//! The crash model is fixed, so the workbook must declare five design variables `[F1, F2, m, d1, d2]`, one
//! impact-speed parameter, and three quantities of interest, in this order. The run checks these counts, the options,
//! and the workbook before it creates a run folder, so an invalid input creates no folder.
//! `--optimize` trims the solution box to the valid stored rows. It evaluates no new design and does not grow the box.
//! Native seeds do not reproduce the DesignOptPy numbers.
//!
//! A plain run saves `Console Output.txt` into a new run folder
//! `RESULTS/application_xray_stored_data/YYYY-MM-DD_HH-MM-SS` below the current folder. It exports the X-Ray
//! bundle (one SVG figure per pair, CSV results, and a portable JSON session) into the new subfolder
//! `xray_stored_data` of the run folder. Its last result file is `Results.json`, with the settings and the number of
//! computed projections; it names the export folder and repeats no row. The run then opens the figure index of the
//! SVG figures.
//! With `--gui`, the native window opens on the stored rows instead of the figure index. The index is still saved.
//! The window evaluates no model, and it blocks until it closes. `--gui` needs the `gui` feature and cannot be
//! combined with `--no-show`. When a window opens, a monitor above the number of connected monitors selects the last.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY`
//! replaces `RESULTS` as the parent of the run folder.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

use designopt_core::sample_box;
use designopt_examples::crash_xray::{
    CRASH_EVALUATOR_ID, CRASH_EVALUATOR_VERSION, apply_monitor_override, check_crash_declarations,
    evaluate_crash,
};
use designopt_examples::run_results::optional_count;
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_xray::{
    JobControl, XRayDomain, XRayError, XRaySampleData, XRaySession, compute_stored_projections,
    trim_stored_box,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;

/// Help text of the example options.
const HELP: &str = "Stored crash rows in X-Ray

--workbook FILE     .xlsx or .ods X-Ray workbook with the five crash variables, one speed, and three quantities
                    (default: the packaged data/XRayInputCarCrash.xlsx)
--rows N            Positive number of stored crash designs (default 50000)
--seed N            Native random seed (default 5)
--monitor N         One-based display monitor; replaces the workbook value (the last monitor when N exceeds the count)
--optimize          Trim the solution box to the valid stored rows; evaluates no new design
--gui               Open the optional native window after the run instead of the figure index; requires --features gui
--no-show           Save the run folder, but do not open the figure index
--no-save           Write no file (no run folder, X-Ray bundle, or Results.json)
--output DIRECTORY  Create the run folder below DIRECTORY instead of RESULTS

A plain run saves Console Output.txt, the X-Ray bundle (CSV, JSON, and SVG), and Results.json into
RESULTS/application_xray_stored_data/YYYY-MM-DD_HH-MM-SS and opens the figure index.";

/// Command-line inputs of this example. Every option has a default, so the example runs without arguments.
struct Arguments {
    /// The X-Ray workbook that declares the crash variables, the impact speed, and the requirements.
    workbook: PathBuf,
    /// Number of stored crash designs.
    rows: usize,
    /// Seed of the design draws, the projections, and the trimming.
    seed: u64,
    /// Trim the solution box to the valid stored rows before the projections.
    optimize: bool,
    /// One-based monitor that replaces the workbook value, or `None` to keep it.
    monitor: Option<usize>,
    /// Open the native window after the run.
    gui: bool,
}

/// Read the options of this example and the common run options, and reject anything else.
///
/// Output: `None` after printing the help text, otherwise the example inputs and the run options (`--no-show`,
/// `--no-save`, `--output DIRECTORY`). `--rows` and `--monitor` must be positive integers and `--seed` an unsigned
/// integer. `--gui` requires the `gui` feature, and it cannot be combined with `--no-show`, because it opens a window.
/// Reading the options creates no file.
fn arguments() -> designopt_xray::Result<Option<(Arguments, RunOptions)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut arguments = Arguments {
        workbook: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/XRayInputCarCrash.xlsx"),
        rows: 50_000,
        seed: 5,
        optimize: false,
        monitor: None,
        gui: false,
    };
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        let text = flag.to_string_lossy();
        match text.as_ref() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!("{HELP}");
                return Ok(None);
            }
            "--optimize" => arguments.optimize = true,
            "--gui" => arguments.gui = true,
            "--workbook" | "--rows" | "--seed" | "--monitor" => {
                let value = inputs
                    .next()
                    .ok_or_else(|| XRayError::InvalidInput(format!("{text} requires a value")))?;
                let positive = |name: &str| -> designopt_xray::Result<usize> {
                    match value.to_string_lossy().parse::<usize>() {
                        Ok(count) if count > 0 => Ok(count),
                        Ok(_) => Err(XRayError::InvalidInput(format!("{name} must be positive"))),
                        Err(_) => Err(XRayError::InvalidInput(format!(
                            "{name} must be a positive integer"
                        ))),
                    }
                };
                match text.as_ref() {
                    "--workbook" => arguments.workbook = PathBuf::from(&value),
                    "--rows" => arguments.rows = positive("rows")?,
                    "--monitor" => arguments.monitor = Some(positive("monitor")?),
                    _ => {
                        arguments.seed = value.to_string_lossy().parse().map_err(|_| {
                            XRayError::InvalidInput("seed must be an unsigned integer".into())
                        })?;
                    }
                }
            }
            _ => {
                return Err(XRayError::InvalidInput(format!(
                    "unknown option {text}; use --workbook FILE, --rows N, --seed N, --monitor N, --optimize, --gui, --help, {}",
                    run.accepted_options()
                )));
            }
        }
    }
    if arguments.gui && !cfg!(feature = "gui") {
        return Err(XRayError::InvalidInput(
            "--gui requires the examples gui feature; a run without --gui needs no GUI dependency"
                .into(),
        ));
    }
    if arguments.gui && !run.show {
        return Err(XRayError::InvalidInput(
            "--gui opens a window, so it cannot be combined with --no-show".into(),
        ));
    }
    if arguments.gui {
        // The native window is the display of a `--gui` run. The figure index is still written, but not opened.
        run.show = false;
    }
    Ok(Some((arguments, run)))
}

/// Draw crash designs, evaluate the model once, and explore the stored rows.
/// The workbook declares the variables, the impact speed, and the three requirements.
/// A good design meets all three requirements. The model has no physical feasibility requirement,
/// so a good design is valid. The trimmed box describes stored evidence and does not certify unsampled designs.
/// The options, the workbook, and its crash declarations are checked before the run folder is created.
/// A saved run exports the X-Ray bundle into the run folder and then writes `Results.json`. With `--gui`,
/// the native window opens after the run folder is complete; it shows the stored rows and evaluates no model.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let Some((arguments, run)) = arguments()? else {
        return Ok(());
    };
    let mut config = designopt_xray::workbook::read_xray_workbook(
        &arguments.workbook,
        CRASH_EVALUATOR_ID,
        CRASH_EVALUATOR_VERSION,
        &Default::default(),
        &Default::default(),
    )?;
    check_crash_declarations(&config)?;
    let workbook_monitor = config.monitor;
    let monitor = apply_monitor_override(&mut config, arguments.monitor)?;
    // The inputs and the workbook are valid, so the run folder can start.
    let out = run.start()?;
    say!(out, "Workbook: {}", arguments.workbook.display());
    say!(
        out,
        "Display settings: monitor {monitor} ({}); maximum plot columns {}",
        if arguments.monitor.is_some() {
            format!("--monitor replaces the workbook value {workbook_monitor}")
        } else {
            "workbook value".to_string()
        },
        config.maximum_number_of_plots_per_row
    );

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
    // The commit moves the record, so the count is read before it.
    let projection_count = result.projections.len();
    let mut session = XRaySession::new(domain);
    session.commit_projections(result)?;
    // The run folder is new, so the bundle folder does not exist yet. The export never replaces a path.
    if let Some(folder) = out.folder() {
        for path in session.export_bundle(folder.join("xray_stored_data"))? {
            say!(out, "Export: {}", path.display());
        }
    }
    // The results file is the last result file of a saved run. The export keeps the rows and the samples; the
    // file names the export folder and repeats neither. Without a run folder, it writes nothing.
    out.write_results(
        json!({
            "workbook": arguments.workbook.file_name().unwrap_or_default().to_string_lossy(),
            "optimize": arguments.optimize,
            "seed": arguments.seed,
            "monitor": optional_count(arguments.monitor),
            "number_rows": arguments.rows,
        }),
        json!({
            "projections": projection_count,
            "xray_export": "xray_stored_data",
        }),
    )?;
    out.finish()?;
    // A stored session evaluates no model, so the registry of the window holds no evaluator.
    // `arguments()` accepts `--gui` only with the gui feature.
    #[cfg(feature = "gui")]
    if arguments.gui {
        designopt_xray::gui::run_native(
            session,
            designopt_xray::EvaluatorRegistry::default(),
            arguments.seed,
            designopt_core::parallel::WorkerCount::ONE,
        )?;
    }
    Ok(())
}
