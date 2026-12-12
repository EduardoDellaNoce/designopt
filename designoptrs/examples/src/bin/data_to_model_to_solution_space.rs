//! Learn a model from workbook data and find a box solution space, or explore the model with X-Ray.
//! From `designoptrs`: `cargo run -p designopt-examples --bin data_to_model_to_solution_space`.
//! Optional desktop use: add `--features gui` before `--bin`, then pass `--use-xray --gui` after `--`.
//!
//! Problem: the packaged workbook `data/NoisyLinearData.xlsx` holds 100 data rows of three design variables `x1` in
//! [10, 20], `x2` in [20, 30], `x3` in [30, 40] and two measured quantities of interest `y1` and `y2`. The packaged
//! X-Ray workbook `data/XRayInputNoisyLinearData.xlsx` defines the problem: the design space
//! `[10, 20] x [20, 30] x [30, 40]`, the requirements `260 <= y1 <= 275` and `550 <= y2 <= 600`, the projection
//! pairs, and the display settings. The model has no physical feasibility requirement, so a good design is valid.
//!
//! Steps:
//!
//! 1. Read the data workbook and the X-Ray workbook. The X-Ray workbook must declare the data columns in data order.
//!    The fit uses only the complete rows: the rows that are finite in every design and every measure column
//!    (`WorkbookModelData::complete_rows`, complete-case filtering).
//! 2. Fit an affine linear model by least squares, cross-validate it with random folds, and refit it on all complete
//!    rows. Cross-validation predicts each row with a model that was fitted without the fold of that row; the
//!    R-squared `1 - sum((y - yhat)^2) / sum((y - mean(y))^2)` of these held-out predictions estimates the prediction
//!    quality on new data.
//! 3. Use the fitted model as a system: its predictions are the measures of the solution space tools.
//! 4. Build two records that hold numbers and text only (`data_to_model::LinearModelRecord` and
//!    `XRayProblemRecord`), and check that the model record rebuilds the model predictions.
//! 5. X-Ray branch (`--use-xray`): register the fitted model as the evaluator `examples.noisy_linear_surrogate` and
//!    compute the workbook projections. With `--gui`, the native window opens on them after the run.
//! 6. Box branch (the default): search a seed design with the performance-score optimizer (native sequential quadratic
//!    programming) from the design-space midpoint, grow a box with box Solution Space Optimization (SSO) from the
//!    zero-volume box at the seed, and check the box with new uniform designs evaluated by the reference relation of
//!    the packaged data.
//!
//! Theory: an affine model `y = c0 + x c` is a weighted sum of the design variables plus a constant; least squares
//! chooses the coefficients that minimize the squared residuals. `--no-intercept` drops `c0`. The requirements turn
//! each prediction into signed deficits; a deficit at most zero meets its requirement. Only active quantities
//! constrain the box. An X-Ray projection varies two variables over the design space and keeps the others inside the
//! box; its colors show good designs and the violated requirements. The seed only starts the search: trimming keeps
//! the trial box of the largest measure that excludes the bad samples, so the box can move away from the seed.
//! Reference check: the packaged data follow `y1_ref = 100 + x1 + 2 x2 + 3 x3` and `y2_ref = 200 + 4 x1 + 5 x2 + 6 x3`
//! within noise of at most 5 and 10, so the box branch checks the box with this relation, not with the model. The
//! check runs only for the packaged data file with its packaged column split; other data have no known system.
//! Limits: the solution spaces describe the model, not the physical system. A model can be inaccurate outside its
//! data. The box comes from finite samples. `--seed-max-evaluations` caps the solver rows of the seed search, but not
//! its preparation or final checks. A small allowance can return the midpoint itself as the seed.
//!
//! A plain run prints the data, the problem, the cross-validation result, the record check, then the X-Ray line or the
//! seed, box, and reference-check lines, the record paths, and the elapsed time (figures included). It shows the
//! cross-validation and SSO INFO records live. It saves into a new run folder
//! `RESULTS/data_to_model_to_solution_space/YYYY-MM-DD_HH-MM-SS` below the current folder: `Console Output.txt`, copies of
//! both workbooks, `model_record.json`, `problem_record.json`, and the figures `data_scatter_designs.svg`,
//! `data_scatter_measures.svg` (the data as two report-sized scatter matrices: the design variables among themselves,
//! then each measure against each design variable),
//! `cross_validation_predictions.svg`, `model_sections.svg`, and (box branch) `solution_box_projections.svg`. The X-Ray
//! branch exports the X-Ray bundle into the subfolder `xray_data_to_model` instead of the projection figure. The last
//! result file is `Results.json`, with the settings after the defaults and the numerical outcomes; it names the two
//! records and the export folder and is written before the analytic checks. The run then opens the figure index.
//! `--no-show` saves without opening the index, `--no-save` writes no file and builds no figure, and
//! `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder.
//!
//! Options (`--help` lists them): `--data-file FILE` and `--xray-file FILE` (`.xlsx` or `.ods` workbooks with different
//! file names; defaults: the packaged files), `--quantity-columns I,J` (zero-based measure columns, default `3,4`),
//! `--no-intercept`, `--cross-validation-folds K` (default 5, in `[2, complete rows]`), `--use-xray`, `--gui`,
//! `--iterations-per-phase N` (default 20), `--samples-per-iteration N` (default 100), `--seed-max-evaluations N`
//! (default: no cap), `--validation-samples N` (default 5000), and `--seed S` (default 4; the folds, the box search, and
//! the projections use it, the reference check a separate generator seeded with `S + 1`). Every input and both
//! workbooks are checked before the run folder is created.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluator, DesignOptError, MappedDesignEvaluator,
    MappingResponse, format_general,
};
use designopt_examples::data_to_model::{
    LinearModelRecord, MODEL_RECORD_FILE, PROBLEM_RECORD_FILE, SURROGATE_EVALUATOR_ID,
    SURROGATE_EVALUATOR_VERSION, XRayProblemRecord, reference_relation,
};
use designopt_examples::lesson_records::{bounds_record, box_reason_text};
use designopt_examples::run_results::{
    number, numbers, optional_count, optional_number, unavailable,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_io::model_data::read_workbook_model_data;
use designopt_io::workbook::WorkbookLimits;
use designopt_plotting::style::nearest_shape_height;
use designopt_plotting::{
    AxesOptions, CrossValidationData, CrossValidationPanels, CrossValidationPlotOptions,
    FigureOptions, MarkerOptions, MatrixLayout, MatrixPairs, ProjectionData, ProjectionStyle,
    RegressionMetricsView, SectionPlotOptions, SectionPrediction, cross_validation_svg,
    scatter_matrix_svg, surrogate_sections_svg,
};
use designopt_point::EvaluationBudget;
use designopt_point::workflow::{
    MappedOptions, PerformanceScoreOptions, PerformanceScorers, PointSolver, SolverSelection,
    optimize_performance_score,
};
use designopt_sso::evaluation::{FastForwardEvaluator, PredictionGroup, PredictionRange};
use designopt_sso::{
    BoxSsoOptions, PurityRegion, SsoTerminationReason, estimate_solution_space_purity,
    optimize_box_seeded,
};
use designopt_surrogate::{
    CrossValidationOptions, LinearOptions, LinearSurrogate, PredictionModel, RegressionMetrics,
    SurrogateModel, UncertaintyKind, cross_validate,
};
use designopt_xray::{
    EvaluatorRegistry, JobControl, MarkerCriterion, MeasureResponse, MeasuresEvaluator, XRayDomain,
    XRaySession, compute_projections, projection_style,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Result type of this lesson: library, X-Ray, and file errors share one boxed error.
type LessonResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Help text of the lesson options.
const HELP: &str = "Data to model to solution space

--data-file FILE              .xlsx or .ods data workbook with one header row (default: data/NoisyLinearData.xlsx)
--quantity-columns I,J        Unique zero-based measure columns; the others are design variables (default 3,4)
--xray-file FILE              .xlsx or .ods X-Ray workbook that declares the data columns in data order
                              (default: data/XRayInputNoisyLinearData.xlsx); its file name must differ from the data file
--no-intercept                Fit a linear model through the origin instead of an affine model
--cross-validation-folds K    Random folds, at least 2 and at most the complete data rows (default 5)
--use-xray                    Compute the X-Ray projections of the fitted model instead of a box
--gui                         With --use-xray: open the native window after the run; requires --features gui
--iterations-per-phase N      Iterations of exploration and of consolidation, at least 0 (default 20)
--samples-per-iteration N     Sampled designs per SSO iteration, at least 1 (default 100)
--seed-max-evaluations N      Solver-row allowance of the seed search, at least 1 (default: no cap)
--validation-samples N        New uniform designs of the reference check, at least 1 (default 5000)
--seed S                      Native seed of the folds, the search, and the projections (default 4)
--no-show                     Save the run folder, but do not open the figure index
--no-save                     Write no file and build no figure
--output DIRECTORY            Create the run folder below DIRECTORY instead of RESULTS

A plain run saves Console Output.txt, both workbooks, model_record.json, problem_record.json, the SVG
figures, and Results.json into RESULTS/data_to_model_to_solution_space/YYYY-MM-DD_HH-MM-SS and opens the
figure index.";

/// Lesson inputs after the defaults and the command-line options.
struct Settings {
    /// Data workbook with one header row.
    data_file: PathBuf,
    /// Unique zero-based measure columns of the data workbook.
    quantity_columns: Vec<usize>,
    /// X-Ray workbook that defines the problem.
    xray_file: PathBuf,
    /// Fit an affine model (true) or a linear model through the origin (false).
    include_intercept: bool,
    /// Number of random cross-validation folds.
    cross_validation_folds: usize,
    /// Compute the X-Ray projections instead of a box.
    use_xray: bool,
    /// Open the native window after an X-Ray run.
    gui: bool,
    /// Iterations of each SSO phase.
    iterations_per_phase: usize,
    /// Sampled designs of each SSO iteration.
    samples_per_iteration: usize,
    /// Solver-row allowance of the seed search, or `None` for no cap.
    seed_max_evaluations: Option<usize>,
    /// New uniform designs of the reference check.
    validation_samples: usize,
    /// Seed of the folds, the box search, and the projections; the reference check uses `seed + 1`.
    seed: u64,
}

/// Return the packaged file `name` of the data folder of this crate.
fn packaged(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join(name)
}

impl Default for Settings {
    /// Return the reference lesson: the option defaults listed in the file header.
    fn default() -> Self {
        Self {
            data_file: packaged("NoisyLinearData.xlsx"),
            quantity_columns: vec![3, 4],
            xray_file: packaged("XRayInputNoisyLinearData.xlsx"),
            include_intercept: true,
            cross_validation_folds: 5,
            use_xray: false,
            gui: false,
            iterations_per_phase: 20,
            samples_per_iteration: 100,
            seed_max_evaluations: None,
            validation_samples: 5_000,
            seed: 4,
        }
    }
}

/// Return an input error with `message`.
fn invalid(message: impl Into<String>) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

/// Read one count for the option `flag`, at least `minimum`. Errors: an input error that names the flag otherwise.
fn count(flag: &str, text: &str, minimum: usize) -> Result<usize, DesignOptError> {
    match text.parse::<usize>() {
        Ok(value) if value >= minimum => Ok(value),
        _ => Err(invalid(format!(
            "{flag} must be an integer of at least {minimum}"
        ))),
    }
}

/// Read the lesson options and the common run options, and return `None` after printing the help text.
///
/// Inputs: the process arguments. Output: the settings and the run options. Errors (input errors that name the
/// option): an unknown option, a missing value, a count below its minimum, quantity columns that are not unique
/// nonnegative integers (comma-separated without spaces), `--gui` without `--use-xray`, without the `gui` feature, or
/// with `--no-show`. Reading the options creates no file; the workbooks are checked in `main` before the run folder.
fn arguments() -> Result<Option<(Settings, RunOptions)>, DesignOptError> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut settings = Settings::default();
    let mut inputs = std::env::args_os().skip(1);
    while let Some(word) = inputs.next() {
        if run.accept(&word, &mut inputs)? {
            continue;
        }
        let flag = word.to_string_lossy().into_owned();
        match flag.as_str() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!("{HELP}");
                return Ok(None);
            }
            "--no-intercept" => settings.include_intercept = false,
            "--use-xray" => settings.use_xray = true,
            "--gui" => settings.gui = true,
            "--data-file"
            | "--xray-file"
            | "--quantity-columns"
            | "--cross-validation-folds"
            | "--iterations-per-phase"
            | "--samples-per-iteration"
            | "--seed-max-evaluations"
            | "--validation-samples"
            | "--seed" => {
                let value = inputs
                    .next()
                    .ok_or_else(|| invalid(format!("{flag} requires a value")))?;
                let text = value.to_string_lossy().into_owned();
                match flag.as_str() {
                    "--data-file" => settings.data_file = PathBuf::from(value),
                    "--xray-file" => settings.xray_file = PathBuf::from(value),
                    "--quantity-columns" => {
                        settings.quantity_columns = text
                            .split(',')
                            .map(|item| item.parse::<usize>())
                            .collect::<Result<Vec<_>, _>>()
                            .map_err(|_| {
                                invalid("--quantity-columns must hold unique nonnegative integers")
                            })?;
                    }
                    "--cross-validation-folds" => {
                        settings.cross_validation_folds = count(&flag, &text, 2)?;
                    }
                    "--iterations-per-phase" => {
                        settings.iterations_per_phase = count(&flag, &text, 0)?;
                    }
                    "--samples-per-iteration" => {
                        settings.samples_per_iteration = count(&flag, &text, 1)?;
                    }
                    "--seed-max-evaluations" => {
                        settings.seed_max_evaluations = Some(count(&flag, &text, 1)?);
                    }
                    "--validation-samples" => {
                        settings.validation_samples = count(&flag, &text, 1)?;
                    }
                    _ => {
                        settings.seed = text
                            .parse()
                            .map_err(|_| invalid("--seed must be an unsigned integer"))?;
                    }
                }
            }
            _ => {
                return Err(invalid(format!(
                    "unknown option {flag}; use --help to list the lesson options, or {}",
                    run.accepted_options()
                )));
            }
        }
    }
    let mut unique = settings.quantity_columns.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != settings.quantity_columns.len() {
        return Err(invalid(
            "--quantity-columns must hold unique nonnegative integers",
        ));
    }
    if settings.gui && !settings.use_xray {
        return Err(invalid(
            "--gui opens the X-Ray window, so it needs --use-xray",
        ));
    }
    if settings.gui && !cfg!(feature = "gui") {
        return Err(invalid(
            "--gui requires the examples gui feature; a run without --gui needs no GUI dependency",
        ));
    }
    if settings.gui && !run.show {
        return Err(invalid(
            "--gui opens a window, so it cannot be combined with --no-show",
        ));
    }
    if settings.gui {
        // The native window is the display of a `--gui` run. The figure index is still written, but not opened.
        run.show = false;
    }
    Ok(Some((settings, run)))
}

/// Return the file name of `path` in lower case, for the comparison of two copied file names.
fn lower_case_name(path: &Path) -> Option<String> {
    path.file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
}

/// Return `[a, b, ...]` text with four significant digits, like C `%.4g`.
fn numbers_text(values: impl IntoIterator<Item = f64>) -> String {
    let texts: Vec<String> = values
        .into_iter()
        .map(|value| format_general(value, 4))
        .collect();
    format!("[{}]", texts.join(", "))
}

/// Return the shared kebab-case spelling of a termination reason, such as `consolidation-complete`.
fn reason_text(reason: SsoTerminationReason) -> Result<String, DesignOptError> {
    match serde_json::to_value(reason) {
        Ok(serde_json::Value::String(text)) => Ok(text),
        _ => Err(DesignOptError::Numerical(
            "a termination reason has no text form".into(),
        )),
    }
}

/// Return the two metrics that the cross-validation figure displays, as views.
fn metrics_view(metrics: &RegressionMetrics) -> RegressionMetricsView<'_> {
    RegressionMetricsView {
        r_squared: metrics.r_squared.view(),
        rmse: metrics.rmse.view(),
    }
}

/// Return a fitted-model X-Ray evaluator: raw measures are the model predictions; the parameter slice is empty.
fn surrogate_measures(
    model: Arc<LinearSurrogate>,
) -> MeasuresEvaluator<
    impl for<'a, 'b> FnMut(ArrayView2<'a, f64>, &'b [f64]) -> designopt_core::Result<MeasureResponse>
    + Send,
> {
    MeasuresEvaluator {
        evaluator: move |samples: ArrayView2<'_, f64>, _: &[f64]| {
            Ok(MeasureResponse::performance_only(
                model.predict(samples)?.mean,
            ))
        },
    }
}

/// Fit a model to workbook data, record it, and find its box solution space or compute its X-Ray projections.
///
/// Reference result (default inputs): five-fold held-out R-squared about 0.92 and 0.94 (the reference test limit is
/// 0.85); the model record reproduces the model predictions within rounding; the problem record holds the design space
/// `[10, 20] x [20, 30] x [30, 40]`; the box lies inside the design space, and its reference-relation purity is
/// close to one. The seed and the box depend on the native random draws and on the native solver.
///
/// Analytic checks (an `Err` when one fails): the record predictions equal the model predictions on the retained rows
/// within `1e-9 * max(1, |prediction|)`, and the box lies inside the design space. A saved run writes `Results.json`
/// before these checks, so the file stays for inspection when a check fails.
///
/// Limits: the solution spaces describe the model, not the physical system, and the box comes from finite samples.
fn main() -> LessonResult<()> {
    let started = Instant::now();
    let Some((settings, mut run)) = arguments()? else {
        return Ok(());
    };
    // Check every input before the run folder exists, so an invalid call creates no folder.
    if lower_case_name(&settings.data_file) == lower_case_name(&settings.xray_file) {
        return Err(invalid(
            "--data-file and --xray-file must have different file names, because both are copied into the run folder",
        )
        .into());
    }
    // Step 1: the data and the problem. The X-Ray workbook binds the identity of the fitted-model evaluator.
    let data = read_workbook_model_data(
        &settings.data_file,
        &settings.quantity_columns,
        true,
        &WorkbookLimits::default(),
    )?;
    let config = designopt_xray::workbook::read_xray_workbook(
        &settings.xray_file,
        SURROGATE_EVALUATOR_ID,
        SURROGATE_EVALUATOR_VERSION,
        &Default::default(),
        &Default::default(),
    )?;
    let variable_names: Vec<String> = config.variables.iter().map(|v| v.name.clone()).collect();
    let quantity_names: Vec<String> = config.quantities.iter().map(|q| q.name.clone()).collect();
    if data.design_variable_names != variable_names || data.measure_names != quantity_names {
        return Err(invalid(format!(
            "the X-Ray workbook must declare the data columns in data order: design variables {:?} and quantities of interest {:?}",
            data.design_variable_names, data.measure_names
        ))
        .into());
    }
    // The fit uses the complete rows only: one nonfinite value leaves a row undefined.
    let row_count = data.design_samples.nrows();
    let retained = data.complete_rows();
    if settings.cross_validation_folds > retained.len() {
        return Err(invalid(format!(
            "--cross-validation-folds must be at most the {} complete data rows",
            retained.len()
        ))
        .into());
    }
    let designs = data.design_samples.select(Axis(0), &retained);
    let measures = data.measure_samples.select(Axis(0), &retained);
    // Requirements of the active quantities; an inactive quantity constrains nothing.
    let lower: Array1<f64> = config
        .quantities
        .iter()
        .map(|q| if q.active { q.lower } else { f64::NEG_INFINITY })
        .collect();
    let upper: Array1<f64> = config
        .quantities
        .iter()
        .map(|q| if q.active { q.upper } else { f64::INFINITY })
        .collect();
    let design_space = config.design_space()?;

    // The lesson shows INFO records, so the cross-validation and SSO records appear live.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    if let Some(folder) = out.folder() {
        // Both workbooks go to the run folder root under their own names; the names differ (checked above).
        for source in [&settings.data_file, &settings.xray_file] {
            let target = folder.join(source.file_name().unwrap_or_default());
            std::fs::copy(source, &target).map_err(|error| {
                DesignOptError::Io(format!("copy {}: {error}", source.display()))
            })?;
        }
    }
    say!(
        out,
        "Data: {row_count} samples, {} design variables, {} quantities of interest ({} -> {}).",
        variable_names.len(),
        quantity_names.len(),
        variable_names.join(", "),
        quantity_names.join(", ")
    );
    if retained.len() < row_count {
        let excluded: Vec<usize> = (0..row_count)
            .filter(|row| retained.binary_search(row).is_err())
            .collect();
        say!(
            out,
            "Excluded data rows with a NaN or infinite value: {excluded:?}."
        );
    }
    let space_text: Vec<String> = design_space
        .lower()
        .iter()
        .zip(design_space.upper())
        .map(|(a, b)| format!("[{}, {}]", format_general(*a, 6), format_general(*b, 6)))
        .collect();
    let requirements: Vec<String> = config
        .quantities
        .iter()
        .filter(|q| q.active)
        .map(|q| {
            format!(
                "{} <= {} <= {}",
                format_general(q.lower, 6),
                q.name,
                format_general(q.upper, 6)
            )
        })
        .collect();
    say!(
        out,
        "Problem: design space {}; requirements {}.",
        space_text.join(" x "),
        if requirements.is_empty() {
            "none".to_string()
        } else {
            requirements.join(", ")
        }
    );

    // Step 2: cross-validated fit, then the refit on all complete rows.
    let include_intercept = settings.include_intercept;
    let mut cross_validation = cross_validate(
        || {
            LinearSurrogate::new(LinearOptions {
                include_intercept,
                ..Default::default()
            })
        },
        designs.view(),
        measures.view(),
        &CrossValidationOptions {
            folds: settings.cross_validation_folds,
            seed: settings.seed,
            ..Default::default()
        },
    )?;
    // The default `refit_all_rows` keeps the all-rows fit, so the model is present.
    let model = Arc::new(cross_validation.model.take().ok_or_else(|| {
        DesignOptError::Numerical("cross-validation returned no refitted linear model".into())
    })?);
    say!(
        out,
        "Cross-validation, {} folds: held-out R-squared {}; RMSE {}.",
        cross_validation.fold_metrics.len(),
        numbers_text(cross_validation.metrics.r_squared.iter().copied()),
        numbers_text(cross_validation.metrics.rmse.iter().copied())
    );

    // Step 4: the records, and a check that the model record rebuilds the predictions.
    let model_record = LinearModelRecord::from_linear_surrogate(&model, &data)?;
    let problem_record = XRayProblemRecord::from_config(&config);
    let record_predictions = model_record.predict(designs.view())?;
    let model_predictions = model.predict(designs.view())?.mean;
    let difference = record_predictions
        .iter()
        .zip(&model_predictions)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    say!(
        out,
        "Model record reproduces the model predictions (largest difference {}).",
        format_general(difference, 3)
    );
    let record_matches = record_predictions
        .iter()
        .zip(&model_predictions)
        .all(|(a, b)| (a - b).abs() <= 1e-9 * b.abs().max(1.0));

    let mut session_and_registry = None;
    let mut solution_box = None;
    // The branch objects of `Results.json`. Each one stays unavailable in the other branch.
    let mut xray_record = unavailable();
    let mut seed_search_record = unavailable();
    let mut termination_reason = unavailable();
    let mut reference_check = unavailable();
    if settings.use_xray {
        // Step 5: the X-Ray projections of the fitted model. The registry gives each job its own evaluator.
        let mut registry = EvaluatorRegistry::default();
        let shared = Arc::clone(&model);
        registry.register(
            SURROGATE_EVALUATOR_ID,
            SURROGATE_EVALUATOR_VERSION,
            Arc::new(move || Box::new(surrogate_measures(Arc::clone(&shared)))),
        )?;
        // The predictions do not depend on the limits, so a limit edit relabels the samples without a model call.
        registry.declare_limit_independent_measures(SURROGATE_EVALUATOR_ID)?;
        let mut evaluator = registry.create(&config)?;
        let domain = XRayDomain::new(config.clone())?;
        let control = JobControl::new(domain.config().limits.maximum_wall_time_seconds)?;
        let projections =
            compute_projections(&domain, evaluator.as_mut(), settings.seed, &control)?;
        let projection_count = projections.projections.len();
        let mut session = XRaySession::new(domain);
        session.commit_projections(projections)?;
        say!(
            out,
            "X-Ray: {projection_count} projections of the fitted model, {} samples per projection.",
            config.samples_per_pair
        );
        xray_record = json!({
            "projections": projection_count,
            "samples_per_projection": config.samples_per_pair,
            "xray_export": "xray_data_to_model",
        });
        // The run folder is new, so the bundle folder does not exist yet. The export never replaces a path.
        if let Some(folder) = out.folder() {
            let export = folder.join("xray_data_to_model");
            session.export_bundle(&export)?;
            say!(out, "X-Ray export: {}", export.display());
        }
        session_and_registry = Some((session, registry));
    } else {
        // Step 6: the fitted model as a system with the workbook limits (limit-based normalization).
        let performance = PredictionGroup::new(
            |samples: ArrayView2<'_, f64>| Ok(model.predict(samples)?.mean),
            DeficitConversionPolicy {
                lower_limit: Some(lower.clone()),
                upper_limit: Some(upper.clone()),
                ..Default::default()
            },
            PredictionRange::Unrestricted,
        )?;
        let physical = PredictionGroup::default_deficit(Array1::zeros(0))?;
        let mut evaluator = FastForwardEvaluator::new(performance, physical);

        // Seed search from the design-space midpoint, which lies inside every interval.
        let midpoint = (design_space.lower() + design_space.upper()) * 0.5;
        let optimum = optimize_performance_score(
            &mut evaluator,
            midpoint.view().insert_axis(Axis(0)),
            design_space.lower().view(),
            design_space.upper().view(),
            SolverSelection::Native(&PointSolver::default()),
            &PerformanceScoreOptions {
                mapped: MappedOptions {
                    evaluation_budget: EvaluationBudget {
                        total: settings.seed_max_evaluations,
                    },
                    ..Default::default()
                },
                ..Default::default()
            },
            PerformanceScorers::default(),
        )?;
        let seed = optimum.design.clone();
        if seed.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "the seed search returned no design; increase --seed-max-evaluations".into(),
            )
            .into());
        }
        let seed_is_good = evaluator
            .evaluate(seed.view().insert_axis(Axis(0)))?
            .performance_deficit()
            .iter()
            .all(|deficit| *deficit <= 0.0);
        say!(
            out,
            "Seed design {}, score {} (solver status {}, {} design, {} model rows).",
            numbers_text(seed.iter().copied()),
            optimum
                .objective
                .map_or_else(|| "unavailable".to_string(), |s| format_general(s, 4)),
            optimum.optimization.status.as_str(),
            if seed_is_good { "good" } else { "bad" },
            optimum.number_of_evaluations
        );
        seed_search_record = json!({
            "design": numbers(seed.iter().copied()),
            "score": optional_number(optimum.objective),
            "status": optimum.optimization.status.as_str(),
            "good": seed_is_good,
            "model_rows": optimum.number_of_evaluations,
        });

        // Box SSO from the zero-volume box at the seed.
        let initial = DesignBox::new(seed.clone(), seed)?;
        let solution_space = optimize_box_seeded(
            &mut evaluator,
            &initial,
            &design_space,
            &BoxSsoOptions {
                number_samples: settings.samples_per_iteration,
                maximum_exploration_iterations: Some(settings.iterations_per_phase),
                maximum_consolidation_iterations: Some(settings.iterations_per_phase),
                ..Default::default()
            },
            settings.seed,
        )?;
        let candidate = solution_space.candidate_box.clone();
        let volume = candidate.volume();
        let space_volume = design_space.volume();
        let intervals: Vec<String> = variable_names
            .iter()
            .zip(candidate.lower().iter().zip(candidate.upper()))
            .map(|(name, (a, b))| {
                format!(
                    "{name} in [{}, {}]",
                    format_general(*a, 4),
                    format_general(*b, 4)
                )
            })
            .collect();
        say!(
            out,
            "Solution box: {}; volume {} of design-space volume {} ({:.2} percent); termination {}.",
            intervals.join(", "),
            format_general(volume, 4),
            format_general(space_volume, 4),
            100.0 * volume / space_volume,
            reason_text(solution_space.termination_reason)?
        );
        termination_reason = Value::from(box_reason_text(solution_space.termination_reason));

        // Reference check: only the packaged data with its packaged column split follow the reference relation.
        let same_file = |a: &Path, b: &Path| match (a.canonicalize(), b.canonicalize()) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        };
        let packaged_data = same_file(&settings.data_file, &packaged("NoisyLinearData.xlsx"))
            && data.design_variable_names == ["x1", "x2", "x3"]
            && data.measure_names == ["y1", "y2"];
        let validation = if packaged_data {
            let mut reference = MappedDesignEvaluator::new(
                |samples: ArrayView2<'_, f64>| {
                    MappingResponse::new(
                        reference_relation(samples)?,
                        Array2::zeros((samples.nrows(), 0)),
                    )
                },
                DeficitConversionPolicy {
                    lower_limit: Some(lower.clone()),
                    upper_limit: Some(upper.clone()),
                    ..Default::default()
                },
                DeficitConversionPolicy::default(),
            )?;
            // A separate generator keeps the check independent of the search draws.
            estimate_solution_space_purity(
                &mut reference,
                PurityRegion::Box(&candidate),
                settings.validation_samples,
                &mut ChaCha8Rng::seed_from_u64(settings.seed.wrapping_add(1)),
            )?
        } else {
            None
        };
        let estimate = validation.as_ref().and_then(|estimate| {
            Some((
                estimate,
                estimate.empirical_purity?,
                estimate.purity_interval?,
            ))
        });
        match estimate {
            Some((estimate, purity, (low, high))) => say!(
                out,
                "Reference check: {} of {} new uniform designs in the box are good for the reference relation (purity {purity:.4}, 95 percent Wilson interval [{low:.4}, {high:.4}]).",
                estimate.accepted_count,
                estimate.draw_count
            ),
            None if !packaged_data => say!(
                out,
                "Reference check: skipped, because no reference relation is known for this data file."
            ),
            None => say!(
                out,
                "Reference check: unavailable, because no design entered the box."
            ),
        }
        // A skipped check stays unavailable.
        reference_check = validation.as_ref().map_or_else(unavailable, |estimate| {
            json!({
                "draw_count": estimate.draw_count,
                "accepted_count": estimate.accepted_count,
                "empirical_purity": optional_number(estimate.empirical_purity),
                "purity_interval": estimate
                    .purity_interval
                    .map_or_else(unavailable, |(low, high)| numbers([low, high])),
            })
        });
        solution_box = Some(candidate);
    }

    // Step 7: the records of a saved run.
    if let Some(folder) = out.folder() {
        for (name, record) in [
            (MODEL_RECORD_FILE, model_record.to_json()),
            (PROBLEM_RECORD_FILE, problem_record.to_json()),
        ] {
            let path = folder.join(name);
            let text = serde_json::to_string_pretty(&record)? + "\n";
            std::fs::write(&path, text).map_err(|error| {
                DesignOptError::Io(format!("write {}: {error}", path.display()))
            })?;
            say!(out, "Record: {}", path.display());
        }
    }

    // The figures are built only for a saved run.
    if out.folder().is_some() {
        // The data as two report-sized scatter matrices: each pair of the design variables once,
        // then each measure against each design variable.
        let names: Vec<String> = data
            .design_variable_names
            .iter()
            .chain(&data.measure_names)
            .cloned()
            .collect();
        let columns = ndarray::concatenate(
            Axis(1),
            &[data.design_samples.view(), data.measure_samples.view()],
        )?;
        out.write_svg(
            "data_scatter_designs.svg",
            &scatter_matrix_svg(
                data.design_samples.view(),
                &data.design_variable_names,
                None,
                None,
                &MatrixLayout {
                    pairs: MatrixPairs::LowerTriangle,
                    measure_count: 0,
                },
                &FigureOptions {
                    title: "Data scatter: design variables".into(),
                    ..FigureOptions::default()
                },
                &AxesOptions::default(),
            )?,
        )?;
        out.write_svg(
            "data_scatter_measures.svg",
            &scatter_matrix_svg(
                columns.view(),
                &names,
                None,
                None,
                &MatrixLayout {
                    pairs: MatrixPairs::MeasureVariable,
                    measure_count: data.measure_names.len(),
                },
                &FigureOptions {
                    title: "Data scatter: measures against design variables".into(),
                    ..FigureOptions::default()
                },
                &AxesOptions::default(),
            )?,
        )?;
        // One panel per measure and fold, titled with the fold R-squared and RMSE.
        let fold_metrics: Vec<Option<RegressionMetricsView<'_>>> = cross_validation
            .fold_metrics
            .iter()
            .map(|metrics| metrics.as_ref().map(metrics_view))
            .collect();
        let held_out = CrossValidationData {
            true_measures: cross_validation.true_measures.view(),
            predictions: cross_validation.predictions.view(),
            fold_index: &cross_validation.fold_index,
            metrics: metrics_view(&cross_validation.metrics),
            fold_metrics: &fold_metrics,
        };
        out.write_svg(
            "cross_validation_predictions.svg",
            &cross_validation_svg(
                &held_out,
                // Three compact panels per row fill the 640-pixel column width.
                &CrossValidationPlotOptions {
                    panels: CrossValidationPanels::PerFold,
                    measure_names: Some(data.measure_names.clone()),
                    max_columns: 3,
                    panel_width: 213,
                    panel_height: 232,
                    ..Default::default()
                },
            )?,
        )?;
        // One-variable sections through the training-data mean.
        let training = model.training_data().ok_or_else(|| {
            DesignOptError::Numerical("the fitted model holds no training data".into())
        })?;
        let mut predict =
            |query: ArrayView2<'_, f64>| -> designopt_core::Result<SectionPrediction> {
                let prediction = model.predict(query)?;
                Ok(SectionPrediction {
                    mean: prediction.mean,
                    standard_deviation: prediction.standard_deviation,
                    includes_observation_noise: prediction
                        .uncertainty_kind
                        .map(|kind| kind == UncertaintyKind::Response),
                })
            };
        out.write_svg(
            "model_sections.svg",
            &surrogate_sections_svg(
                training.samples.view(),
                training.measures.view(),
                &mut predict,
                &SectionPlotOptions {
                    interpolation_points: 100,
                    design_variable_names: Some(data.design_variable_names.clone()),
                    measure_names: Some(data.measure_names.clone()),
                    // Three variable columns fill the 640-pixel column width.
                    panel_width: 250,
                    ..Default::default()
                },
            )?,
        )?;
        if let Some(candidate) = &solution_box {
            // The workbook pairs around the box, sampled with the fitted model.
            let mut domain = XRayDomain::new(config.clone())?;
            domain.set_solution_box(candidate)?;
            let control = JobControl::new(domain.config().limits.maximum_wall_time_seconds)?;
            let mut evaluator = surrogate_measures(Arc::clone(&model));
            let projections =
                compute_projections(&domain, &mut evaluator, settings.seed, &control)?;
            let mut session = XRaySession::new(domain);
            session.commit_projections(projections)?;
            let config = session.domain.config();
            let mut style = ProjectionStyle {
                valid_options: MarkerOptions {
                    label: Some("good design".into()),
                    ..Default::default()
                },
                ..projection_style(config)?
            };
            // Red marks every violated requirement, as in the other figures; the marker shape tells the
            // requirements apart. The labels name the requirement and its quantity.
            style.requirement_colors = ProjectionStyle::default().requirement_colors;
            // Lower-case keys, as the other entries of this legend and the DesignOptPy projection.
            style.box_label = "solution box".into();
            style.interval_label = "box bounds".into();
            style.outside_label = "outside the design space".into();
            if config.marker_criterion.is_some() {
                style.requirement_labels = config
                    .quantities
                    .iter()
                    .enumerate()
                    .map(|(index, quantity)| {
                        format!(
                            "violates requirement {} ({})",
                            index + 1,
                            subscripted(&quantity.name)
                        )
                    })
                    .collect();
            } else {
                style.requirement_labels = vec!["bad design".into()];
            }
            // The rows of each projection as the X-Ray export draws them: the common bad class merges
            // every violated requirement into the first class.
            let result = session
                .projection_result()
                .ok_or_else(|| invalid("the projections are missing"))?;
            let common = config.marker_criterion.is_none();
            let mut owned = Vec::new();
            for projection in &result.projections {
                let rows = projection.len();
                let points = Array2::from_shape_fn((rows, 2), |(r, c)| {
                    projection.coordinate(r, projection.pair[c])
                });
                let labels: Vec<_> = (0..rows).map(|row| projection.row_labels(row)).collect();
                owned.push((
                    points,
                    labels
                        .iter()
                        .map(|l| l.is_good_performance)
                        .collect::<Vec<_>>(),
                    labels
                        .iter()
                        .map(|l| l.is_physically_feasible)
                        .collect::<Vec<_>>(),
                    labels.iter().map(|l| l.model_rejected).collect::<Vec<_>>(),
                    labels
                        .iter()
                        .map(|l| l.violated_requirement.map(|q| if common { 0 } else { q }))
                        .collect::<Vec<_>>(),
                ));
            }
            let panels: Vec<ProjectionData<'_>> = result
                .projections
                .iter()
                .zip(&owned)
                .map(
                    |(projection, (points, good, feasible, rejected, violated))| {
                        let [a, b] = projection.pair;
                        let (va, vb) = (&config.variables[a], &config.variables[b]);
                        ProjectionData {
                            points: points.view(),
                            is_good: good,
                            is_physically_feasible: feasible,
                            model_rejected: rejected,
                            violated_requirement: violated,
                            design_lower: [va.lower, vb.lower],
                            design_upper: [va.upper, vb.upper],
                            box_lower: [va.box_lower, vb.box_lower],
                            box_upper: [va.box_upper, vb.box_upper],
                            physical_feasibility_required: !config.physical_quantities.is_empty(),
                        }
                    },
                )
                .collect();
            let labels: Vec<[String; 2]> = result
                .projections
                .iter()
                .map(|projection| {
                    let [a, b] = projection.pair;
                    [
                        subscripted(&config.variables[a].label()),
                        subscripted(&config.variables[b].label()),
                    ]
                })
                .collect();
            // Square panels in two columns below one legend; the notes below the panels name the model that labels
            // the samples, in the note style of the other figures.
            let columns = panels
                .len()
                .min(config.maximum_number_of_plots_per_row)
                .clamp(1, 2);
            let width = 640;
            style.notes.push(format!(
                "{} samples per panel, labeled by the fitted surrogate model; other variables sampled inside the solution box",
                config.samples_per_pair
            ));
            // The share of good samples inside the box is the result of a solution box, and a mark on
            // the outline does not show its side of a bound, so the note counts both per panel.
            let physical = !config.physical_quantities.is_empty();
            let (inside, failed): (Vec<String>, Vec<String>) = panels
                .iter()
                .map(|panel| {
                    let rows: Vec<usize> = (0..panel.points.nrows())
                        .filter(|&r| {
                            (0..2).all(|c| {
                                let value = panel.points[[r, c]];
                                value >= panel.box_lower[c] && value <= panel.box_upper[c]
                            })
                        })
                        .collect();
                    let failed = rows
                        .iter()
                        .filter(|&&r| {
                            !(panel.is_good[r]
                                && panel.is_physically_feasible[r]
                                && !panel.model_rejected[r])
                        })
                        .count();
                    (rows.len().to_string(), failed.to_string())
                })
                .unzip();
            style.notes.push(format!(
                "samples inside the solution box, by panel: {}; {} among them: {}",
                inside.join(", "),
                if physical { "not valid" } else { "bad" },
                failed.join(", ")
            ));
            // One mark per bad sample: name the rule that picks its requirement.
            match config.marker_criterion {
                _ if config.quantities.len() < 2 => {}
                Some(MarkerCriterion::Worst) => style
                    .notes
                    .push("a bad sample shows its most violated requirement".into()),
                Some(MarkerCriterion::Random) => style
                    .notes
                    .push("a bad sample shows one violated requirement, chosen at random".into()),
                None => {}
            }
            // The figure height is an upper bound: the figure takes the lower height of its square panels,
            // so no blank band lies above or below them.
            let rows = panels.len().div_ceil(columns);
            let natural = 110.0 + rows as f64 * (f64::from(width) / columns as f64 - 20.0);
            let plot = ProjectionData::grid_svg(
                &panels,
                &labels,
                columns,
                "",
                &style,
                &FigureOptions {
                    width,
                    height: nearest_shape_height(width, natural),
                    ..FigureOptions::default()
                },
            )?;
            // The figure has no visible title, so its accessible name would list only the axis
            // pairs; this name states what the panels compare.
            let name = format!(
                "Solution box and samples classified by the fitted surrogate model in {} coordinate projection{}",
                panels.len(),
                if panels.len() == 1 { "" } else { "s" }
            );
            out.write_svg(
                "solution_box_projections.svg",
                &plot.with_description(&name, "")?,
            )?;
        }
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // The results file is the last result file of a saved run. It names the two records and the X-Ray export and
    // repeats neither. It comes before the analytic checks, so a saved run whose check fails keeps it for
    // inspection. Without a run folder, the call checks the values and writes nothing.
    out.write_results(
        json!({
            "data_file": settings.data_file.file_name().unwrap_or_default().to_string_lossy(),
            "xray_file": settings.xray_file.file_name().unwrap_or_default().to_string_lossy(),
            "quantity_columns": settings.quantity_columns,
            "include_intercept": settings.include_intercept,
            "cross_validation_folds": settings.cross_validation_folds,
            "use_xray": settings.use_xray,
            "iterations_per_phase": settings.iterations_per_phase,
            "samples_per_iteration": settings.samples_per_iteration,
            "seed_max_evaluations": optional_count(settings.seed_max_evaluations),
            "validation_samples": settings.validation_samples,
            "seed": settings.seed,
        }),
        json!({
            "data_rows": row_count,
            "retained_rows": retained.len(),
            "design_variable_names": data.design_variable_names,
            "measure_names": data.measure_names,
            "r_squared": numbers(cross_validation.metrics.r_squared.iter().copied()),
            "rmse": numbers(cross_validation.metrics.rmse.iter().copied()),
            "record_prediction_difference": number(difference),
            "model_record_file": MODEL_RECORD_FILE,
            "problem_record_file": PROBLEM_RECORD_FILE,
            "xray": xray_record,
            "seed_search": seed_search_record,
            "solution_box": solution_box.as_ref().map_or_else(unavailable, bounds_record),
            "box_volume": optional_number(solution_box.as_ref().map(DesignBox::volume)),
            "design_space_volume": number(design_space.volume()),
            "termination_reason": termination_reason,
            "reference_check": reference_check,
        }),
    )?;

    // Analytic checks: a failure is a defect of the records or of the search.
    let mut failures = Vec::new();
    if !record_matches {
        failures.push("the model record does not reproduce the model predictions");
    }
    if let Some(candidate) = &solution_box
        && !(0..candidate.dimension()).all(|axis| {
            candidate.lower()[axis] >= design_space.lower()[axis]
                && candidate.upper()[axis] <= design_space.upper()[axis]
        })
    {
        failures.push("the box leaves the design space");
    }
    if !failures.is_empty() {
        return Err(DesignOptError::Numerical(format!(
            "data_to_model_to_solution_space analytic check failed: {}; inspect the printed evidence",
            failures.join("; ")
        ))
        .into());
    }
    out.finish()?;
    // The window shows the committed projections, so it does not compute them again.
    // `arguments()` accepts `--gui` only with the gui feature and `--use-xray`.
    #[cfg(feature = "gui")]
    if settings.gui
        && let Some((session, registry)) = session_and_registry
    {
        designopt_xray::gui::run_native(
            session,
            registry,
            settings.seed,
            designopt_core::parallel::WorkerCount::ONE,
        )?;
    }
    // Without the gui feature, no window takes the session and the registry, so they end here.
    #[cfg(not(feature = "gui"))]
    drop(session_and_registry);
    Ok(())
}

/// Return a name with the digits after its leading letters as a subscript, such as "$x_{1}$ (mm)" for "x1 (mm)",
/// as the other figures write variable names. A name of another form stays unchanged.
fn subscripted(name: &str) -> String {
    let (word, rest) = name.split_at(name.find(' ').unwrap_or(name.len()));
    let letters = word.trim_end_matches(|c: char| c.is_ascii_digit());
    if letters.is_empty()
        || letters.len() == word.len()
        || !letters.chars().all(|c| c.is_ascii_alphabetic())
    {
        return name.to_string();
    }
    let digits = &word[letters.len()..];
    format!("${letters}_{{{digits}}}${rest}")
}
