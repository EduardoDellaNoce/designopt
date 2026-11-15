//! Run the packaged crash workbook with its actual compiled native evaluator.
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_crash_workbook -- --headless`.
//! Optional desktop use: add `--features gui` before `--bin`, then pass `--gui` after `--`.
//! The workbook selects the display monitor. `--monitor N` replaces that value for one run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

use designopt_examples::crash_xray::{
    CRASH_EVALUATOR_ID, CRASH_EVALUATOR_VERSION, apply_monitor_override, crash_registry,
};
use designopt_xray::{JobControl, XRayDomain, XRayError, XRaySession, compute_projections};

/// Explicit launcher inputs. Headless execution is the default and creates no window.
struct Arguments {
    workbook: PathBuf,
    output: Option<PathBuf>,
    samples: Option<usize>,
    monitor: Option<usize>,
    seed: u64,
    gui: bool,
}

/// Read native flags and return `None` after displaying help.
/// Reject unknown controls. Optional sample counts and monitor ordinals must be positive; seeds are unsigned integers.
fn arguments() -> designopt_xray::Result<Option<Arguments>> {
    let mut arguments = Arguments {
        workbook: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data/XRayInputCarCrash.xlsx"),
        output: None,
        samples: None,
        monitor: None,
        seed: 31,
        gui: false,
    };
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        let text = flag.to_string_lossy();
        match text.as_ref() {
            "--help" | "-h" => {
                println!(
                    "Native crash workbook\n\n--workbook FILE  Override the packaged workbook\n--headless       Compute without a window (default)\n--gui            Open the optional native GUI; requires --features gui\n--samples N      Explicit positive projection sample override\n--monitor N      One-based display monitor; replaces the workbook value (the last monitor when N exceeds the count)\n--seed N         Native random seed (default 31)\n--output NEW_DIR Export headless CSV, JSON, and SVG evidence to a new directory"
                );
                return Ok(None);
            }
            "--headless" => arguments.gui = false,
            "--gui" => arguments.gui = true,
            "--workbook" | "--output" | "--samples" | "--monitor" | "--seed" => {
                let value = inputs
                    .next()
                    .ok_or_else(|| XRayError::InvalidInput(format!("{text} requires a value")))?;
                match text.as_ref() {
                    "--workbook" => arguments.workbook = PathBuf::from(value),
                    "--output" => arguments.output = Some(PathBuf::from(value)),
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
                    "unknown crash launcher flag: {text}"
                )));
            }
        }
    }
    if arguments.gui && arguments.output.is_some() {
        return Err(XRayError::InvalidInput(
            "--output exports headless results; use --headless or omit --output for interactive GUI use"
                .into(),
        ));
    }
    Ok(Some(arguments))
}

/// Load the five-variable crash study, bind its compiled model, and evaluate all declared projection pairs.
/// The model uses SI units, constant collapse forces, and one nonnegative impact-speed parameter.
/// Workbook display controls remain attached to the configuration. Headless execution preserves their values.
/// Optional exports require a new output directory. Finite projection evidence does not certify unsampled designs.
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
    if let Some(count) = arguments.samples {
        println!(
            "Explicit projection sample override: {} -> {count}",
            config.samples_per_pair
        );
        config.samples_per_pair = count;
    }
    let registry = crash_registry()?;
    let mut evaluator = registry.create(&config)?;
    println!(
        "Workbook: {}; compiled evaluator: {} version {}",
        arguments.workbook.display(),
        config.evaluator_id,
        config.evaluator_version
    );
    println!("Work plan: {:?}", config.plan_workload()?);
    let workbook_monitor = config.monitor;
    let monitor = apply_monitor_override(&mut config, arguments.monitor)?;
    println!(
        "Display settings: monitor {monitor} ({}); maximum plot columns {}",
        if arguments.monitor.is_some() {
            format!("--monitor replaces the workbook value {workbook_monitor}")
        } else {
            "workbook value".to_string()
        },
        config.maximum_number_of_plots_per_row
    );
    let domain = XRayDomain::new(config)?;
    let mut session = XRaySession::new(domain);
    if arguments.gui {
        #[cfg(feature = "gui")]
        return designopt_xray::gui::run_native(
            session,
            registry,
            arguments.seed,
            designopt_core::parallel::WorkerCount::ONE,
        );
        #[cfg(not(feature = "gui"))]
        return Err(XRayError::InvalidInput(
            "--gui requires the examples gui feature; headless execution needs no GUI dependency"
                .into(),
        ));
    }
    let control = JobControl::new(session.domain.config().limits.maximum_wall_time_seconds)?;
    let projections = compute_projections(
        &session.domain,
        evaluator.as_mut(),
        arguments.seed,
        &control,
    )?;
    println!(
        "Complete pairs: {}; evaluated rows: {}; batches: {}; elapsed {:.6} seconds",
        projections.projections.len(),
        projections.work_plan.evaluation_count,
        projections.evaluation_batches,
        projections.elapsed_seconds
    );
    session.commit_projections(projections)?;
    if let Some(directory) = arguments.output {
        for path in session.export_bundle(directory)? {
            println!("Export: {}", path.display());
        }
    }
    Ok(())
}
