//! Run the packaged crash workbook with its actual compiled native evaluator.
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_crash_workbook`.
//! Optional desktop use: add `--features gui` before `--bin`, then pass `--gui` after `--`.
//! The workbook selects the display monitor. `--monitor N` replaces that value for one run.
//! `--workbook FILE` reads another `.xlsx` or `.ods` X-Ray workbook. The crash model is fixed, so the workbook must
//! declare five design variables `[F1, F2, m, d1, d2]`, one impact-speed parameter, and three quantities of interest,
//! in this order. The run checks these counts before it creates a run folder.
//!
//! A plain run computes every declared projection without a native window. It saves `Console Output.txt`
//! into a new run folder `RESULTS/application_crash_workbook/YYYY-MM-DD_HH-MM-SS` below the current folder.
//! It exports the X-Ray bundle (one SVG figure per pair, CSV results, and a portable JSON session) into
//! the new subfolder `xray_crash_workbook` of the run folder. Its last result file is `Results.json`, with the
//! settings and the number of computed projections; it names the export folder and repeats no sample. The run then
//! opens the figure index of the SVG figures.
//! With `--gui`, the native window with the computed projections opens instead of the figure index.
//! The index is still saved. The window blocks until it closes.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY`
//! replaces `RESULTS` as the parent of the run folder.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

use designopt_examples::crash_xray::{
    CRASH_EVALUATOR_ID, CRASH_EVALUATOR_VERSION, apply_monitor_override, check_crash_declarations,
    crash_registry,
};
use designopt_examples::run_results::optional_count;
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_xray::{JobControl, XRayDomain, XRayError, XRaySession, compute_projections};
use serde_json::json;

/// Explicit launcher inputs and the run options. Without `--gui`, the launcher creates no window.
struct Arguments {
    workbook: PathBuf,
    samples: Option<usize>,
    monitor: Option<usize>,
    seed: u64,
    gui: bool,
    /// The common options `--no-show`, `--no-save`, and `--output DIRECTORY`.
    run: RunOptions,
}

/// Read native flags and return `None` after displaying help.
/// Reject unknown controls. Optional sample counts and monitor ordinals must be positive; seeds are unsigned integers.
/// `--gui` requires the `gui` feature, and it cannot be combined with `--no-show`, because it opens a window.
/// Reading the flags creates no file.
fn arguments() -> designopt_xray::Result<Option<Arguments>> {
    let mut arguments = Arguments {
        workbook: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/XRayInputCarCrash.xlsx"),
        samples: None,
        monitor: None,
        seed: 31,
        gui: false,
        run: RunOptions::new(
            env!("CARGO_BIN_NAME"),
            Capabilities {
                diagnostics: false,
                figures: true,
            },
        ),
    };
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        if arguments.run.accept(&flag, &mut inputs)? {
            continue;
        }
        let text = flag.to_string_lossy();
        match text.as_ref() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Native crash workbook\n\n--workbook FILE     Override the packaged workbook with an .xlsx or .ods X-Ray workbook that declares\n                    the five crash variables, one impact speed, and three quantities\n--gui               Open the optional native GUI after the run instead of the figure index; requires --features gui\n--samples N         Explicit positive projection sample override\n--monitor N         One-based display monitor; replaces the workbook value (the last monitor when N exceeds the count)\n--seed N            Native random seed (default 31)\n--no-show           Save the run folder, but do not open the figure index\n--no-save           Write no file (no run folder, X-Ray bundle, or Results.json)\n--output DIRECTORY  Create the run folder below DIRECTORY instead of RESULTS\n\nA plain run saves Console Output.txt, the X-Ray bundle (CSV, JSON, and SVG), and Results.json into\nRESULTS/application_crash_workbook/YYYY-MM-DD_HH-MM-SS and opens the figure index."
                );
                return Ok(None);
            }
            "--gui" => arguments.gui = true,
            "--workbook" | "--samples" | "--monitor" | "--seed" => {
                let value = inputs
                    .next()
                    .ok_or_else(|| XRayError::InvalidInput(format!("{text} requires a value")))?;
                match text.as_ref() {
                    "--workbook" => arguments.workbook = PathBuf::from(value),
                    "--samples" => {
                        let count = value.to_string_lossy().parse::<usize>().map_err(|_| {
                            XRayError::InvalidInput("samples must be a positive integer".into())
                        })?;
                        if count == 0 {
                            return Err(XRayError::InvalidInput("samples must be positive".into()));
                        }
                        arguments.samples = Some(count);
                    }
                    "--monitor" => {
                        let ordinal = value.to_string_lossy().parse::<usize>().map_err(|_| {
                            XRayError::InvalidInput("monitor must be a positive integer".into())
                        })?;
                        if ordinal == 0 {
                            return Err(XRayError::InvalidInput("monitor must be positive".into()));
                        }
                        arguments.monitor = Some(ordinal);
                    }
                    _ => {
                        arguments.seed = value.to_string_lossy().parse().map_err(|_| {
                            XRayError::InvalidInput("seed must be an unsigned integer".into())
                        })?
                    }
                }
            }
            _ => {
                return Err(XRayError::InvalidInput(format!(
                    "unknown crash launcher flag: {text}; use --help to list the flags"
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
    if arguments.gui && !arguments.run.show {
        return Err(XRayError::InvalidInput(
            "--gui opens a window, so it cannot be combined with --no-show".into(),
        ));
    }
    if arguments.gui {
        // The native window is the display of a `--gui` run. The figure index is still written, but not opened.
        arguments.run.show = false;
    }
    Ok(Some(arguments))
}

/// Load the five-variable crash study, bind its compiled model, and evaluate all declared projection pairs.
/// The model uses SI units, constant collapse forces, and one nonnegative impact-speed parameter.
/// Workbook display controls remain attached to the configuration. A run without a window preserves their values.
/// The workbook and the overrides are checked before the run folder is created, so invalid input creates no folder.
/// A saved run exports the X-Ray bundle into a new subfolder of the run folder and then writes `Results.json`.
/// Finite projection evidence does not certify unsampled designs. With `--gui`, the native window opens after the
/// run folder is complete.
fn main() -> designopt_xray::Result<()> {
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let mut config = designopt_xray::workbook::read_xray_workbook(
        &arguments.workbook,
        CRASH_EVALUATOR_ID,
        CRASH_EVALUATOR_VERSION,
        &Default::default(),
        &Default::default(),
    )?;
    // The compiled model is fixed, so a workbook with other declarations fails here, before the run folder.
    check_crash_declarations(&config)?;
    let workbook_samples = config.samples_per_pair;
    if let Some(count) = arguments.samples {
        config.samples_per_pair = count;
    }
    let registry = crash_registry()?;
    let mut evaluator = registry.create(&config)?;
    let plan = config.plan_workload()?;
    let workbook_monitor = config.monitor;
    let monitor = apply_monitor_override(&mut config, arguments.monitor)?;
    let domain = XRayDomain::new(config)?;
    let out = arguments.run.start()?;
    if let Some(count) = arguments.samples {
        say!(
            out,
            "Explicit projection sample override: {workbook_samples} -> {count}"
        );
    }
    let config = domain.config();
    say!(
        out,
        "Workbook: {}; compiled evaluator: {} version {}",
        arguments.workbook.display(),
        config.evaluator_id,
        config.evaluator_version
    );
    say!(out, "Work plan: {plan:?}");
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
    let mut session = XRaySession::new(domain);
    let control = JobControl::new(session.domain.config().limits.maximum_wall_time_seconds)?;
    let projections = compute_projections(
        &session.domain,
        evaluator.as_mut(),
        arguments.seed,
        &control,
    )?;
    say!(
        out,
        "Complete pairs: {}; evaluated rows: {}; batches: {}; elapsed {:.6} seconds",
        projections.projections.len(),
        projections.work_plan.evaluation_count,
        projections.evaluation_batches,
        projections.elapsed_seconds
    );
    // The commit moves the record, so the count is read before it.
    let projection_count = projections.projections.len();
    session.commit_projections(projections)?;
    // The run folder is new, so the bundle folder does not exist yet. The export never replaces a path.
    if let Some(folder) = out.folder() {
        for path in session.export_bundle(folder.join("xray_crash_workbook"))? {
            say!(out, "Export: {}", path.display());
        }
    }
    // The results file is the last result file of a saved run. The export keeps the configuration and the
    // samples; the file names the export folder and repeats neither. Without a run folder, it writes nothing.
    out.write_results(
        json!({
            "workbook": arguments.workbook.file_name().unwrap_or_default().to_string_lossy(),
            "seed": arguments.seed,
            "monitor": optional_count(arguments.monitor),
            // Unavailable when the run keeps the workbook value.
            "number_samples_per_plot": optional_count(arguments.samples),
        }),
        json!({
            "projections": projection_count,
            "xray_export": "xray_crash_workbook",
        }),
    )?;
    out.finish()?;
    // The window shows the committed projections, so it does not compute them again.
    // `arguments()` accepts `--gui` only with the gui feature.
    #[cfg(feature = "gui")]
    if arguments.gui {
        return designopt_xray::gui::run_native(
            session,
            registry,
            arguments.seed,
            designopt_core::parallel::WorkerCount::ONE,
        );
    }
    Ok(())
}
