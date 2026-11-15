//! Launch the actual compiled native Box X-Ray demo, registered model, or saved session.
//! Headless mode performs numerical work and optional file export without creating a window.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::parallel::WorkerCount;
use designopt_xray::{
    BuiltinProjectionSampler, JobControl, Result, XRayDomain, XRayError, XRaySession,
    compute_optimization, compute_projections_in_parallel, demo,
};
use std::path::PathBuf;

/// Command-line inputs for one finite native workflow.
#[derive(Default)]
struct Arguments {
    headless: bool,
    optimize: bool,
    render_check: bool,
    list: bool,
    seed: u64,
    samples: Option<usize>,
    max_seconds: Option<f64>,
    workbook: Option<PathBuf>,
    session: Option<PathBuf>,
    write_workbook: Option<PathBuf>,
    output: Option<PathBuf>,
    evaluator: Option<String>,
    retain_diagnostics: bool,
    diagnostic_archive: Option<PathBuf>,
    sampler: Option<String>,
    sampler_options: Option<serde_json::Value>,
    /// Threads for model evaluation over projection pairs and for plot meshes. Default: one.
    workers: WorkerCount,
}

/// Run one explicit native command and report typed failures with a nonzero exit status.
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

/// Parse options, resolve a compiled model, and run the requested native GUI or headless workflow.
fn run() -> Result<()> {
    let Some(args) = parse_arguments()? else {
        return Ok(());
    };
    let registry = demo::registry()?;
    if args.list {
        for (id, version) in registry.models() {
            println!("{id}\t{version}");
        }
        return Ok(());
    }
    let mut session = if let Some(path) = &args.session {
        XRaySession::read_session(path, &Default::default(), &Default::default())?
    } else {
        let config = if let Some(path) = &args.workbook {
            // A workbook with a Stored Samples sheet needs no model. Without that sheet, the default model is the demo.
            let data = designopt_io::workbook::read_xlsx(path, &Default::default())?;
            let default_model = if designopt_xray::workbook::has_stored_samples(&data) {
                ""
            } else {
                "demo.sphere"
            };
            // The values are read once: they choose the default model and then give the configuration.
            designopt_xray::workbook::read_xray_workbook_with_data(
                path,
                &data,
                args.evaluator.as_deref().unwrap_or(default_model),
                "1",
                &Default::default(),
                &Default::default(),
            )?
        } else {
            demo::configuration()?
        };
        XRaySession::new(XRayDomain::new(config)?)
    };
    if args.diagnostic_archive.is_some() && !args.headless && !args.render_check {
        return Err(XRayError::InvalidInput("--diagnostic-archive requires --headless or --render-check; the GUI has a separate diagnostic export control".into()));
    }
    if args.samples.is_some()
        || args.max_seconds.is_some()
        || args.evaluator.is_some()
        || args.retain_diagnostics
        || args.sampler.is_some()
        || args.sampler_options.is_some()
    {
        let mut config = session.domain.config().clone();
        if let Some(id) = args.sampler {
            config.projection_sampling.id = id;
            config.projection_sampling.version = "1".into();
            config.projection_sampling.options = serde_json::json!({});
        }
        if let Some(options) = args.sampler_options {
            config.projection_sampling.options = options;
        }
        if let Some(n) = args.samples {
            config.samples_per_pair = n;
        }
        if let Some(seconds) = args.max_seconds {
            config.limits.maximum_wall_time_seconds = seconds;
        }
        if let Some(id) = args.evaluator {
            config.evaluator_id = id;
        }
        if args.retain_diagnostics {
            let mut options = config.effective_optimization_options();
            options.retain_history = true;
            options.save_evaluated_samples = true;
            options.save_evaluation = true;
            options.save_labels = true;
            options.save_candidate_box_before_trim = true;
            options.save_candidate_box_after_trim = true;
            config.optimization_options = Some(options);
        }
        session.domain.replace_config(config)?;
    }
    if let Some(path) = args.write_workbook {
        designopt_xray::workbook::write_xray_workbook(
            path,
            session.domain.config(),
            &Default::default(),
        )?;
    }
    registry.bind_domain(&mut session.domain)?;
    if session.domain.config().sample_data.is_some() {
        if args.optimize {
            let selected = designopt_xray::trim_stored_box(&session.domain, None, args.seed)?;
            println!(
                "Stored-only trim: {} valid rows and {} other rows inside; complete: {}; passes: {}",
                selected.number_valid_rows,
                selected.number_other_rows,
                selected.trimming_complete,
                selected.trimming_passes
            );
            session.domain.set_solution_box(&selected.candidate_box)?;
        }
        if args.diagnostic_archive.is_some() {
            return Err(XRayError::InvalidInput("stored trimming has no model-optimization diagnostic archive; export its row evidence instead".into()));
        }
        if !args.headless && !args.render_check {
            return open_window(session, registry, args.seed, args.workers);
        }
        let control = JobControl::new(session.domain.config().limits.maximum_wall_time_seconds)?;
        let result =
            designopt_xray::compute_stored_projections(&session.domain, args.seed, &control)?;
        println!(
            "Stored projections: {}; retained panel rows: {}; evaluator rows: 0; sampler calls: 0",
            result.projections.len(),
            result.work_plan.sample_count
        );
        session.commit_projections(result)?;
        if let Some(path) = args.output {
            let files = session.export_bundle(&path)?;
            println!("Exported {} files to {}", files.len(), path.display());
        }
        if args.render_check {
            return render_check(session, registry, args.seed, args.workers);
        }
        return Ok(());
    }
    let mut evaluator = registry.create_for_domain(&session.domain)?;
    if args.headless || args.render_check {
        if args.optimize {
            let control =
                JobControl::new(session.domain.config().limits.maximum_wall_time_seconds)?;
            let result =
                compute_optimization(&session.domain, evaluator.as_mut(), args.seed, &control)?;
            println!(
                "SSO termination: {:?}; evaluated rows: {}; iterations: {}",
                result.termination_reason, result.evaluated_rows, result.n_iterations
            );
            session.commit_optimization(result)?;
        }
        if let Some(path) = args.diagnostic_archive {
            session.export_diagnostics(&path)?;
            println!(
                "Exported exact native optimization diagnostics to {}",
                path.display()
            );
        }
        let control = JobControl::new(session.domain.config().limits.maximum_wall_time_seconds)?;
        // With one worker, this is the serial `compute_projections`. Each further worker gets its
        // own model instance from the registry factory.
        let more_evaluators = || registry.create_for_domain(&session.domain);
        let result = compute_projections_in_parallel(
            &session.domain,
            evaluator.as_mut(),
            &more_evaluators,
            &mut BuiltinProjectionSampler,
            args.seed,
            &control,
            args.workers,
        )?;
        println!(
            "Projection sampler: {} version {}; completed sampler calls: {}; returned sample rows: {}; predictor work: {}",
            result.configuration.projection_sampling.id,
            result.configuration.projection_sampling.version,
            result.sampling.calls,
            result.sampling.returned_rows,
            result.sampling.prediction_work.map_or_else(
                || "unavailable".into(),
                |work| format!("{} rows / {} batches", work.rows, work.batches)
            )
        );
        println!(
            "Complete projections: {}; evaluated rows: {}; evaluator batches: {}; elapsed seconds: {:.6}",
            result.projections.len(),
            result.work_plan.evaluation_count,
            result.evaluation_batches,
            result.elapsed_seconds
        );
        session.commit_projections(result)?;
        if let Some(path) = args.output {
            let files = session.export_bundle(&path)?;
            println!("Exported {} files to {}", files.len(), path.display());
        }
        if args.render_check {
            return render_check(session, registry, args.seed, args.workers);
        }
        return Ok(());
    }
    open_window(session, registry, args.seed, args.workers)
}

/// Render one offscreen frame of the native GUI and print the paint counts. Requires the `gui` feature.
/// `workers` is the number of mesh threads (see `XRayApp::set_mesh_workers`).
fn render_check(
    session: XRaySession,
    registry: designopt_xray::EvaluatorRegistry,
    seed: u64,
    workers: WorkerCount,
) -> Result<()> {
    #[cfg(feature = "gui")]
    {
        let mut app = designopt_xray::gui::XRayApp::new(session, registry, seed);
        app.set_model_workers(workers);
        app.set_mesh_workers(workers);
        let rendering = app.render_headless(1280.0, 900.0)?;
        println!(
            "Headless egui: {} shapes; {} primitives; {} panels; {} samples; {} columns",
            rendering.shapes,
            rendering.primitives,
            rendering.displayed_panels,
            rendering.displayed_samples,
            rendering.displayed_columns
        );
        Ok(())
    }
    #[cfg(not(feature = "gui"))]
    {
        let _ = (session, registry, seed, workers);
        Err(XRayError::InvalidInput(
            "--render-check requires the optional gui feature".into(),
        ))
    }
}

/// Open the native desktop window with `workers` threads for the model and the meshes. Requires the `gui` feature.
fn open_window(
    session: XRaySession,
    registry: designopt_xray::EvaluatorRegistry,
    seed: u64,
    workers: WorkerCount,
) -> Result<()> {
    #[cfg(feature = "gui")]
    {
        designopt_xray::gui::run_native(session, registry, seed, workers)
    }
    #[cfg(not(feature = "gui"))]
    {
        let _ = (session, registry, seed, workers);
        Err(XRayError::InvalidInput(
            "this build has no desktop GUI; use --headless or rebuild with --features gui".into(),
        ))
    }
}

/// Parse documented options without importing model source or silently accepting unknown flags.
fn parse_arguments() -> Result<Option<Arguments>> {
    let mut args = Arguments::default();
    let mut inputs = std::env::args().skip(1);
    while let Some(argument) = inputs.next() {
        let mut value = || {
            inputs
                .next()
                .ok_or_else(|| XRayError::InvalidInput(format!("{argument} requires a value")))
        };
        match argument.as_str() {
            "--help" | "-h" => {
                println!(
                    "DesignOptRs Box X-Ray — compiled Rust models\n\nUsage: designopt-xray --demo [--headless] [--optimize] [--seed N] [--samples N] [--output NEW_FOLDER]\n       designopt-xray --workbook FILE [--evaluator REGISTERED_ID] [--headless]  (a Stored Samples sheet needs no evaluator)\n       designopt-xray --session FILE [--headless]\n\nOptions:\n  --demo                 Use the compiled three-variable sphere/sum model (default)\n  --list-evaluators      List compiled evaluator IDs and versions\n  --headless             Compute without creating a native window\n  --render-check         Compute and tessellate egui without a window (requires gui feature)\n  --optimize             Run native box SSO before projections in headless mode\n  --seed N               Native ChaCha8 seed (default 0)\n  --samples N            Positive samples per pair\n  --max-seconds SECONDS  Cooperative per-calculation time limit\n  --output NEW_FOLDER    Export CSV, SVG panels, and session JSON\n  --write-workbook FILE  Save the selected configuration to a new workbook\n\nBuild GUI: cargo run -p designopt-xray --features gui -- --demo\nSamples are evidence. They do not certify unsampled designs."
                );
                println!(
                    "Diagnostic options:\n  --retain-diagnostics       Retain actual SSO samples, deficits, labels, and box snapshots\n  --diagnostic-archive FILE  Write retained native SSO diagnostics to a new exact-array archive\nExample: --demo --headless --optimize --retain-diagnostics --diagnostic-archive optimization.xray.zip"
                );
                println!(
                    "Sampling options:\n  --sampler ID           uniform (default) or latin-hypercube\n  --sampler-options JSON A numerical options object; Latin supports scramble (default true)"
                );
                println!(
                    "Thread options:
  --workers N            Threads for model evaluation over projection pairs and for plot meshes (default 1)
                         More than one needs the worst marker criterion and independent model instances"
                );
                return Ok(None);
            }
            "--demo" => {}
            "--headless" => args.headless = true,
            "--optimize" => args.optimize = true,
            "--render-check" => args.render_check = true,
            "--list-evaluators" => args.list = true,
            "--retain-diagnostics" => args.retain_diagnostics = true,
            "--diagnostic-archive" => args.diagnostic_archive = Some(value()?.into()),
            "--sampler" => args.sampler = Some(value()?),
            "--sampler-options" => {
                args.sampler_options = Some(serde_json::from_str(&value()?).map_err(|error| {
                    XRayError::InvalidInput(format!("sampler options require valid JSON: {error}"))
                })?)
            }
            "--workers" => {
                args.workers = value()?
                    .parse()
                    .ok()
                    .and_then(WorkerCount::new)
                    .ok_or_else(|| {
                        XRayError::InvalidInput("workers must be a positive integer".into())
                    })?
            }
            "--seed" => {
                args.seed = value()?.parse().map_err(|_| {
                    XRayError::InvalidInput("seed must be an unsigned 64-bit integer".into())
                })?
            }
            "--samples" => {
                args.samples = Some(value()?.parse().map_err(|_| {
                    XRayError::InvalidInput("samples must be a positive integer".into())
                })?)
            }
            "--max-seconds" => {
                args.max_seconds = Some(value()?.parse().map_err(|_| {
                    XRayError::InvalidInput("max-seconds must be a positive finite number".into())
                })?)
            }
            "--workbook" => args.workbook = Some(value()?.into()),
            "--session" => args.session = Some(value()?.into()),
            "--write-workbook" => args.write_workbook = Some(value()?.into()),
            "--output" => args.output = Some(value()?.into()),
            "--evaluator" => args.evaluator = Some(value()?),
            _ => {
                return Err(XRayError::InvalidInput(format!(
                    "unknown option {argument}; use --help"
                )));
            }
        }
    }
    if args.workbook.is_some() && args.session.is_some() {
        return Err(XRayError::InvalidInput(
            "select one workbook or one session file".into(),
        ));
    }
    Ok(Some(args))
}
