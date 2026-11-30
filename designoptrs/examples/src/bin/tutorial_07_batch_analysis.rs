//! Tutorial 07: run a workbook of SSO option cases as one batch and compare them.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_07_batch_analysis --release`.
//!
//! The problem: each row of a case table is one case, one set of solution space optimization (SSO) options.
//! Every case searches the radius-five ball around the origin (a design is good when its distance `d = |x|` meets
//! `d <= 5`) for three variables in `[-6, 6]`, from the point `[0, 0, 0]`, with the same evaluator and bounds. The
//! distance is the system function idea of tutorial 01. The packaged workbook `data/batch_tutorial_sphere.xlsx`
//! holds six cases: the reference case S001 and five cases that change one of its options (the sample count, the
//! growth rate, the consolidation purity, or the total iteration count). One fixed option applies to every case:
//! adaptive growth is off, so each case keeps its growth rate. The batch runner starts every case from a clone of
//! one generator. The solution-space type selects box SSO, or component SSO with the variable groups `[x1, x3]` and
//! `x2` (planar component regions).
//!
//! A plain run prints the SSO progress records of every case, the case-limit warnings, one line per case with the
//! settings that it ran and its result, and the elapsed time. It saves its console lines, a copy of the case table
//! in `Files/<table file name>`, the figures below `batch_metrics`: the comparison and sensitivity figures of all
//! cases and, by default, the metric figures of each case (`batch_metrics/<case>/...`), and `Results.json` (the
//! settings, and per case the executed settings and the search record). A saved run keeps the optimization result
//! of each case for its search record; the retention changes no search result. Then it opens the figure index
//! `index.html`. `--no-case-figures` skips the case figures, `--no-show` keeps the viewer closed, `--no-save`
//! writes no file and draws no figure, and `--output DIRECTORY` replaces `RESULTS`. The deepest figure path below
//! that folder, `tutorial_07_batch_analysis/<time>/batch_metrics/OptionSensitivity/<option>/<case>/Sensitivity.svg`,
//! has about 120 characters. On Windows without long-path support a path above 260 characters fails to save, so keep
//! the results folder path short.
//!
//! Options (`--help` lists them): `--seed N` (4), `--cases PATH` (a case table in any format of
//! `read_batch_cases`: delimited text `.csv`, `.tsv`, `.txt`, `.dat`, the Excel workbooks `.xlsx`, `.xlsm`, `.xltx`,
//! `.xltm`, or an OpenDocument workbook `.ods`; default the packaged workbook), `--solution-space-type
//! box|component` (`box`), `--maximum-iterations N` (a cap of each phase iteration limit; default none),
//! `--sample-count N` (a cap of the largest phase sample count that scales the sample settings of all cases by
//! one factor; default none), and `--case-figures` (default) or `--no-case-figures`. With both caps, each case
//! may evaluate at most `2 * sample-count * maximum-iterations` designs; a product above the largest `usize` count
//! is an input error before the run starts. `--fast-first-run` starts from the caps 3 iterations and 50 samples
//! wherever it appears; every explicit option then replaces one value. Component mode costs more than box mode, so
//! start it with small caps.
//!
//! Theory: a case states only the options that it changes; the fixed options and the defaults fill the rest. Every
//! case starts from the same generator state (common random numbers), so the differences come from the options,
//! not from sampling luck. A cap can change a case or make two cases equal (for example S001 and S006 with
//! `--maximum-iterations 3`); the lesson then prints a `CaseLimitsWarning`, and the executed options state what
//! each case ran. The sensitivity figures read the executed options, so cases that ran alike show no effect.
//! Limits: changes across cases show the sensitivity of this problem, but random variation also affects each
//! outcome; one run per case gives no replicate evidence (tutorial 10 repeats cases with several seeds). The same
//! seed repeats every result. Native seeds do not reproduce DesignOptPy (NumPy) draws.
//!
//! Measured with the default run (seed 4, box mode, no caps) on one development computer: the cases evaluated 8000,
//! 4000, 12000, 8000, 8000, and 4000 designs and ended with the final box measures 229.7 (S001), 248.7 (S002), 215.1
//! (S003), 224.7 (S004), 400.8 (S005), and 257.7 (S006). S001 to S005 ended with `consolidation-complete` and S006
//! with `iteration-limit`. S005, whose consolidation stops at the purity 0.85, has the largest box and the last sample
//! purity 0.945. Every final volume exceeds the volume 192.45 of the largest cube in the ball (tutorial 04), so every
//! box holds bad designs, also where the last sample purity is 1. A saved default run writes 61 figures (9 per case
//! and 7 summary figures). The run-time tables of the crate README give the saved run as a multiple of
//! `tutorial_02_box_solution_space` in each build.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluation, DesignOptError, Result, format_general,
    measure_to_deficit,
};
use designopt_examples::batch_figures::{
    BatchFigureOptions, batch_box_metric_svgs, batch_component_metric_svgs,
};
use designopt_examples::lesson_records::{box_search_record, component_search_record};
use designopt_examples::run_results::{number, optional_count, unavailable};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::NamedPlot;
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::BoxSsoOptions;
use designopt_sso::batch::{
    BatchBoxRun, BatchCase, BatchCaseLimitDiagnostics, BatchCaseLimits, BatchComponentRun,
    BatchConfiguration, BatchFailure, BatchPlotFamily, BatchTableOptions, BoxMeasureNormalization,
    iter_batch_box, iter_batch_components, prepare_box_batch_cases, prepare_component_batch_cases,
    read_batch_cases,
};
use designopt_sso::components::{
    ComponentCountSchedule, ComponentLayout, ComponentRegionKind, ComponentSsoOptions,
    initialize_component_regions,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Half-width of the design space `[-6, 6]^3`.
const DESIGN_BOUND: f64 = 6.0;
/// Largest good distance from the origin: the radius of the ball.
const UPPER_LIMIT: f64 = 5.0;

/// The search type of every case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SolutionSpaceType {
    /// `box`: box SSO.
    Box,
    /// `component`: component SSO with the variable groups `[x1, x3]` and `x2`.
    Component,
}

impl SolutionSpaceType {
    /// Return the command-line spelling of the search type, which equals the DesignOptPy value: `box` or
    /// `component`.
    fn name(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Component => "component",
        }
    }
}

/// The lesson settings after the command-line options.
#[derive(Clone, Debug)]
struct Settings {
    /// Seed of the common start generator of every case. Default 4.
    seed: u64,
    /// The case table. Default: the packaged workbook.
    cases: PathBuf,
    /// Box or component SSO. Default box.
    solution_space_type: SolutionSpaceType,
    /// Positive cap of each phase iteration limit, or `None`. Default `None`.
    maximum_iterations: Option<usize>,
    /// Positive cap of the largest phase sample count, or `None`. Default `None`.
    sample_count: Option<usize>,
    /// Save the metric figures of each case. Default true; a run without a folder draws no figure.
    case_figures: bool,
}

/// Parse one value of a flag. Return an input error that names the flag when the value does not parse.
fn parse<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T> {
    value.parse().map_err(|_| {
        DesignOptError::InvalidInput(format!("{flag} cannot read the value {value:?}"))
    })
}

/// Parse a positive count of a flag. Return an input error that names the flag for zero.
fn positive(flag: &str, value: &str) -> Result<usize> {
    let count: usize = parse(flag, value)?;
    if count == 0 {
        return Err(DesignOptError::InvalidInput(format!(
            "{flag} must be at least 1"
        )));
    }
    Ok(count)
}

/// Read the options from the command line. `--fast-first-run` sets the caps 3 iterations and 50 samples wherever
/// it appears; every other option then replaces one value. The common options go to [`RunOptions`]; the lesson
/// prints no optional diagnostic record, so it rejects `--diagnostics`. `--help` prints the options and returns `None`.
/// Return an input error for an unknown option, a missing value, or a value outside its domain. Reading creates no
/// file.
fn arguments() -> Result<Option<(Settings, RunOptions)>> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let inputs: Vec<OsString> = std::env::args_os().skip(1).collect();
    let fast = inputs.iter().any(|input| input == "--fast-first-run");
    let mut settings = Settings {
        seed: 4,
        cases: Path::new(env!("CARGO_MANIFEST_DIR")).join("data/batch_tutorial_sphere.xlsx"),
        solution_space_type: SolutionSpaceType::Box,
        maximum_iterations: fast.then_some(3),
        sample_count: fast.then_some(50),
        case_figures: true,
    };
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut inputs = inputs.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Tutorial 07: a workbook of SSO option cases as one batch\n\n\
                     --seed N                  Seed of the common start generator (default 4)\n\
                     --cases PATH              Case table (.csv, .tsv, .txt, .dat, .xlsx, .xlsm, .xltx, .xltm, .ods;\n\
                     \x20                         default the packaged data/batch_tutorial_sphere.xlsx)\n\
                     --solution-space-type T   box or component (default box)\n\
                     --maximum-iterations N    Cap of each phase iteration limit (default none)\n\
                     --sample-count N          Cap of the largest phase sample count (default none)\n\
                     --case-figures            Save the metric figures of each case (default)\n\
                     --no-case-figures         Skip the metric figures of each case\n\
                     --fast-first-run          Start from the caps 3 iterations and 50 samples\n\
                     --no-show                 Save the run folder, but do not open the figure index\n\
                     --no-save                 Write no file and draw no figure\n\
                     --output DIRECTORY        Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--fast-first-run" => continue,
            "--case-figures" => {
                settings.case_figures = true;
                continue;
            }
            "--no-case-figures" => {
                settings.case_figures = false;
                continue;
            }
            _ => {}
        }
        let value = inputs
            .next()
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        // The case table keeps its operating-system path, also when it is not valid Unicode. The other values
        // are text.
        if flag == "--cases" {
            settings.cases = PathBuf::from(value);
            continue;
        }
        let value = value.to_string_lossy().into_owned();
        match flag.as_str() {
            "--seed" => settings.seed = parse(&flag, &value)?,
            "--solution-space-type" => {
                settings.solution_space_type =
                    match designopt_core::choice!(value.as_str(), ["box", "component"]) {
                        Some("box") => SolutionSpaceType::Box,
                        Some("component") => SolutionSpaceType::Component,
                        _ => {
                            return Err(DesignOptError::InvalidInput(
                                "--solution-space-type must be box or component".into(),
                            ));
                        }
                    };
            }
            "--maximum-iterations" => settings.maximum_iterations = Some(positive(&flag, &value)?),
            "--sample-count" => settings.sample_count = Some(positive(&flag, &value)?),
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some((settings, run)))
}

/// Return the deficit evaluation of the ball `d <= 5` for design rows: the distance from the origin (the square
/// root of the left-to-right sum of squares), converted with the upper limit 5 and no lower limit, and no physical
/// feasibility requirement (zero columns). Errors: the conversion errors.
fn ball_evaluation(designs: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let distance = Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        designs
            .row(row)
            .iter()
            .fold(0.0, |sum, value| sum + value * value)
            .sqrt()
    });
    let conversion = DeficitConversionPolicy {
        lower_limit: None,
        upper_limit: Some(array![UPPER_LIMIT]),
        ..Default::default()
    };
    let (performance_deficit, _) = measure_to_deficit(distance.view(), &conversion)?;
    DesignEvaluation::new(performance_deficit, Array2::zeros((designs.nrows(), 0)))
}

/// Return the interface name of a termination reason, such as `consolidation-complete`: the variant name in kebab
/// case. This is the serde name of `SsoTerminationReason` and `ComponentTerminationReason` (`rename_all =
/// "kebab-case"`) and the DesignOptPy value; the two enums have no `as_str`.
fn reason_name(reason: impl std::fmt::Debug) -> String {
    let variant = format!("{reason:?}");
    let mut name = String::with_capacity(variant.len() + 4);
    for (index, character) in variant.chars().enumerate() {
        if character.is_ascii_uppercase() {
            if index > 0 {
                name.push('-');
            }
            name.push(character.to_ascii_lowercase());
        } else {
            name.push(character);
        }
    }
    name
}

/// Return the printed form of one phase sample schedule: `c` for a constant count, else `(a, b, ...)`.
fn schedule_text(counts: &[usize]) -> String {
    match counts {
        [count] => count.to_string(),
        _ => format!(
            "({})",
            counts
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Return the counts of a component schedule: one count for `Fixed`, the list for `Values`.
fn component_counts(schedule: Option<&ComponentCountSchedule>, fallback: usize) -> Vec<usize> {
    match schedule {
        Some(ComponentCountSchedule::Fixed(count)) => vec![*count],
        Some(ComponentCountSchedule::Values(values)) => values.clone(),
        None => vec![fallback],
    }
}

/// The settings that one case ran and its result, as one printed line.
struct CaseLine {
    /// Case ID.
    id: String,
    /// Reference case ID, or `None`.
    reference: Option<String>,
    /// Executed sample schedules of exploration and consolidation.
    samples: (Vec<usize>, Vec<usize>),
    /// Executed iteration limits of exploration and consolidation.
    iterations: (usize, usize),
    /// Executed initial growth rate (adaptive growth is off, so it is not clipped).
    growth_rate: f64,
    /// Final measure, or `None` when it is unavailable.
    final_measure: Option<f64>,
    /// Sampled purity before trimming of the last retained iteration, or `None` without a retained record.
    last_purity: Option<f64>,
    /// Evaluated rows of the run, counted also without history.
    evaluations: usize,
    /// Termination reason name.
    termination: String,
}

impl CaseLine {
    /// Return the settings and result of one box case from its executed options and metrics.
    /// Error: the input errors of `BoxSsoOptions::effective_options`.
    fn from_box(case: &BatchCase<BoxSsoOptions>, run: &BatchBoxRun) -> Result<Self> {
        let effective = run.executed_options.effective_options()?;
        Ok(Self {
            id: case.id.clone(),
            reference: case.reference_id.clone(),
            samples: (
                effective.exploration_samples.clone(),
                effective.consolidation_samples.clone(),
            ),
            iterations: (
                effective.maximum_exploration_iterations.unwrap_or(0),
                effective.maximum_consolidation_iterations.unwrap_or(0),
            ),
            growth_rate: effective.growth_rate,
            // A NaN box measure is unavailable, not a number.
            final_measure: Some(run.metrics.final_measure).filter(|value| !value.is_nan()),
            last_purity: run
                .metrics
                .history
                .as_ref()
                .and_then(|history| history.last())
                .map(|record| record.purity_before_trim),
            evaluations: run.metrics.evaluated_rows,
            termination: reason_name(run.metrics.termination_reason),
        })
    }

    /// Return the settings and result of one component case from its executed options and metrics.
    /// Error: the input errors of `ComponentSsoOptions::effective_options`.
    fn from_component(
        case: &BatchCase<ComponentSsoOptions>,
        run: &BatchComponentRun,
    ) -> Result<Self> {
        let effective = run.executed_options.effective_options()?;
        Ok(Self {
            id: case.id.clone(),
            reference: case.reference_id.clone(),
            samples: (
                component_counts(
                    effective.exploration_samples.as_ref(),
                    effective.number_samples,
                ),
                component_counts(
                    effective.consolidation_samples.as_ref(),
                    effective.number_samples,
                ),
            ),
            iterations: (
                effective.maximum_exploration_iterations.unwrap_or(0),
                effective.maximum_consolidation_iterations.unwrap_or(0),
            ),
            growth_rate: effective.growth_rate,
            final_measure: run.metrics.final_measure,
            last_purity: run
                .metrics
                .history
                .as_ref()
                .and_then(|history| history.last())
                .map(|record| record.purity_before_trim),
            evaluations: run.metrics.evaluated_rows,
            termination: reason_name(run.metrics.termination_reason),
        })
    }

    /// Print the line: `<id> (reference <reference or ->): <samples> samples, <exploration> + <consolidation>
    /// iterations, growth rate <%g>; final measure <%.4g>, last sample purity <%.3f>, <total> evaluations,
    /// <termination reason>`. Equal schedules of both phases print once; otherwise `<exploration> /
    /// <consolidation>`. A missing value prints `unavailable`.
    fn say(&self, out: &RunOutput) {
        let (exploration, consolidation) = (
            schedule_text(&self.samples.0),
            schedule_text(&self.samples.1),
        );
        let samples = if exploration == consolidation {
            exploration
        } else {
            format!("{exploration} / {consolidation}")
        };
        let unavailable = || "unavailable".to_string();
        say!(
            out,
            "{} (reference {}): {samples} samples, {} + {} iterations, growth rate {}; final measure {}, last sample purity {}, {} evaluations, {}",
            self.id,
            self.reference.as_deref().unwrap_or("-"),
            self.iterations.0,
            self.iterations.1,
            format_general(self.growth_rate, 6),
            self.final_measure
                .map_or_else(unavailable, |value| format_general(value, 4)),
            self.last_purity
                .map_or_else(unavailable, |value| format!("{value:.3}")),
            self.evaluations,
            self.termination
        );
    }
}

/// Return the reference case ID of a case for the results file: the text, or the unavailable tag when the case has
/// none (an empty ID counts as none, as in DesignOptPy).
fn reference_record(reference_id: Option<&str>) -> Value {
    reference_id
        .filter(|id| !id.is_empty())
        .map_or_else(unavailable, Value::from)
}

/// Return one box case as an object of the `results` part of `Results.json`.
///
/// Inputs: the executed case and its run. Output: the keys of DesignOptPy: `id`, `reference_id` (text or the
/// unavailable tag), `number_samples` (the executed count, an integer), `maximum_exploration_iterations` and
/// `maximum_consolidation_iterations` (the executed limits, integers or the unavailable tag), `growth_rate` (of the
/// effective executed options), and `search` (`box_search_record` of the optimization result; the unavailable tag
/// when the case table switched `retain_history` off, because a missing record is unavailable evidence, not an
/// error). Errors: the input errors of `effective_options` and of the record builder.
fn box_case_record(case: &BatchCase<BoxSsoOptions>, run: &BatchBoxRun) -> Result<Value> {
    let executed = &run.executed_options;
    let search = match &run.optimization_result {
        Some(result) if executed.retain_history => box_search_record(result)?,
        _ => unavailable(),
    };
    Ok(json!({
        "id": case.id,
        "reference_id": reference_record(case.reference_id.as_deref()),
        "number_samples": executed.number_samples,
        "maximum_exploration_iterations": optional_count(executed.maximum_exploration_iterations),
        "maximum_consolidation_iterations": optional_count(executed.maximum_consolidation_iterations),
        "growth_rate": number(executed.effective_options()?.growth_rate),
        "search": search,
    }))
}

/// Return one component case as an object of the `results` part of `Results.json`.
///
/// Inputs and output as [`box_case_record`]. `number_samples` is the executed common schedule, the Rust form of the
/// DesignOptPy `number_samples`: the count of `sample_schedule` (an integer for `Fixed`, a list of integers for
/// `Values`), or `number_samples` without a schedule. `search` is `component_search_record`, or the unavailable tag
/// when the case table switched `retain_iterations` off.
fn component_case_record(
    case: &BatchCase<ComponentSsoOptions>,
    run: &BatchComponentRun,
) -> Result<Value> {
    let executed = &run.executed_options;
    let number_samples = match &executed.sample_schedule {
        Some(ComponentCountSchedule::Fixed(count)) => Value::from(*count),
        Some(ComponentCountSchedule::Values(counts)) => Value::from(counts.clone()),
        None => Value::from(executed.number_samples),
    };
    let search = match &run.optimization_result {
        Some(result) if executed.retain_iterations => component_search_record(result)?,
        _ => unavailable(),
    };
    Ok(json!({
        "id": case.id,
        "reference_id": reference_record(case.reference_id.as_deref()),
        "number_samples": number_samples,
        "maximum_exploration_iterations": optional_count(executed.maximum_exploration_iterations),
        "maximum_consolidation_iterations": optional_count(executed.maximum_consolidation_iterations),
        "growth_rate": number(executed.effective_options()?.growth_rate),
        "search": search,
    }))
}

/// Print the case-limit warnings of a batch, with the category name `CaseLimitsWarning` that the DesignOptPy
/// console and the DesignOptRs Python binding show. Without changed or equalized cases nothing prints.
fn say_limit_warnings(out: &RunOutput, diagnostics: &BatchCaseLimitDiagnostics) {
    if !diagnostics.changed_cases.is_empty() {
        say!(
            out,
            "CaseLimitsWarning: case_limits changed the executed settings of cases {}. executed_options records the settings that ran.",
            diagnostics.changed_cases.join(", ")
        );
    }
    if !diagnostics.equalized_cases.is_empty() {
        let pairs = diagnostics
            .equalized_cases
            .iter()
            .map(|(first, second)| format!("{first} and {second}"))
            .collect::<Vec<_>>()
            .join("; ");
        say!(
            out,
            "CaseLimitsWarning: case_limits made these cases execute equal settings: {pairs}. Their comparison cannot show the effect of their declared differences."
        );
    }
}

/// Print the failed case and its error, and return the original error with its category. The batch stream stops
/// after the first failure.
fn failed(out: &RunOutput, failure: BatchFailure) -> DesignOptError {
    say!(out, "Stopped: {failure}");
    failure.source
}

/// Save named batch figures below `batch_metrics` of the run folder. A name such as `S001/TotalMeasure` holds `/`
/// for a subfolder. Errors: the errors of [`RunOutput::write_svg`].
fn write_figures(out: &RunOutput, figures: &[NamedPlot]) -> Result<()> {
    for figure in figures {
        out.write_svg(&format!("batch_metrics/{}.svg", figure.name), &figure.plot)?;
    }
    Ok(())
}

/// Return the figure options of one or more families with the default print width and record cap.
fn families(plot_families: Vec<BatchPlotFamily>) -> BatchFigureOptions {
    BatchFigureOptions {
        plot_families,
        ..Default::default()
    }
}

/// Run every case of a case table as one SSO batch, print what each ran, and save the figures and `Results.json`.
///
/// Reference: no analytical answer, a sensitivity study. Uncapped, S001 (40 iterations in total) runs up to 20 + 20
/// iterations and S006 (20) up to 10 + 10. The run fails with an error when a case evaluates more designs than the
/// cap `2 * sample-count * maximum-iterations` with both caps (after a saved run wrote its figures and
/// `Results.json`), or when a case fails. Before the run starts, it fails with an input error when that cap exceeds
/// the largest `usize` count.
fn main() -> Result<()> {
    let Some((settings, mut run)) = arguments()? else {
        return Ok(());
    };
    // Read the cases first, so an unreadable table creates no run folder.
    let cases: Vec<BatchCase<BatchConfiguration>> =
        read_batch_cases(&settings.cases, &BatchTableOptions::default())?;
    // A saved run keeps its input table: `start` copies it to `Files/<file name>` of the run folder.
    let table_name = settings
        .cases
        .file_name()
        .map(PathBuf::from)
        .ok_or_else(|| {
            DesignOptError::InvalidInput(format!("--cases {:?} names no file", settings.cases))
        })?;
    // `Results.json` names the case table by its file name, never by its path.
    let case_table = table_name.to_string_lossy().into_owned();
    let table_folder = match settings.cases.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    run.archive_files = vec![table_name];
    run.archive_search_folders = vec![table_folder];
    // The evaluation cap of step 2 is a row count (`usize`). Check its product first, so a cap above the largest
    // count is an input error that creates no run folder.
    let evaluation_cap = settings
        .sample_count
        .zip(settings.maximum_iterations)
        .map(|(samples, iterations)| {
            samples
                .checked_mul(iterations)
                .and_then(|rows| rows.checked_mul(2))
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(format!(
                        "--sample-count {samples} and --maximum-iterations {iterations} give the evaluation cap \
                         2 * {samples} * {iterations}, which exceeds the largest count {}",
                        usize::MAX
                    ))
                })
        })
        .transpose()?;
    // The DesignOptPy lesson displays INFO records, so the SSO iteration records of every case appear live here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let started = Instant::now();
    let draw = out.folder().is_some();
    let case_figures = settings.case_figures && draw;

    // Step 1: one evaluator, bounds, and start point for every case.
    let mut evaluator = ball_evaluation;
    let domain = DesignBox::new(
        Array1::from_elem(3, -DESIGN_BOUND),
        Array1::from_elem(3, DESIGN_BOUND),
    )?;
    let initial = DesignBox::new(Array1::zeros(3), Array1::zeros(3))?;
    // Every case starts from a clone of this generator (common random numbers).
    let baseline = ChaCha8Rng::seed_from_u64(settings.seed);

    // Step 2: the caps. With both caps, the evaluation cap `2 * sample-count * maximum-iterations` (checked before
    // the run started) covers both phases.
    let limits = BatchCaseLimits {
        sample_count: settings.sample_count,
        maximum_iterations: settings.maximum_iterations,
        maximum_function_evaluations: evaluation_cap,
    };

    // Step 3: run every case with the fixed option `adaptive_growth: false` over the case options, print the
    // limit warnings and one line per case, and draw the figures. The per-case line and the figures read only the
    // metrics and the executed options. A saved run keeps the complete optimization result of each case for its
    // search record in `Results.json`; a `--no-save` run keeps none. Retention changes no search result.
    let mut evaluations = Vec::new();
    let mut case_records = Vec::new();
    match settings.solution_space_type {
        SolutionSpaceType::Box => {
            let prepared = prepare_box_batch_cases(
                &cases,
                &BoxSsoOptions {
                    adaptive_growth: false,
                    ..Default::default()
                },
            )?;
            let batch = iter_batch_box(
                &prepared,
                &mut evaluator,
                &initial,
                &domain,
                &baseline,
                out.folder().is_some(),
                Some(&limits),
            )?;
            say_limit_warnings(&out, &batch.limit_diagnostics);
            let mut runs = Vec::new();
            for item in batch {
                let completed = item.map_err(|failure| failed(&out, failure))?;
                CaseLine::from_box(&completed.case, &completed.result)?.say(&out);
                evaluations.push((
                    completed.case.id.clone(),
                    completed.result.metrics.evaluated_rows,
                ));
                if draw {
                    case_records.push(box_case_record(&completed.case, &completed.result)?);
                }
                runs.push(completed.result);
            }
            if case_figures {
                write_figures(
                    &out,
                    &batch_box_metric_svgs(
                        &cases,
                        &runs,
                        &families(vec![BatchPlotFamily::Individual]),
                    )?,
                )?;
            }
            if draw {
                write_figures(
                    &out,
                    &batch_box_metric_svgs(
                        &cases,
                        &runs,
                        &families(vec![
                            BatchPlotFamily::Comparison,
                            BatchPlotFamily::Sensitivity,
                        ]),
                    )?,
                )?;
            }
        }
        SolutionSpaceType::Component => {
            let prepared = prepare_component_batch_cases(
                &cases,
                &ComponentSsoOptions {
                    adaptive_growth: false,
                    ..Default::default()
                },
            )?;
            let layout = ComponentLayout::new(vec![vec![0, 2], vec![1]], 3)?;
            // Planar regions are the DesignOptPy default region of component SSO.
            let regions = initialize_component_regions(
                &initial,
                &domain,
                &layout,
                &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
                &GeometryWorkPolicy::default(),
            )?;
            let batch = iter_batch_components(
                &prepared,
                &mut evaluator,
                &regions,
                &domain,
                &layout,
                &baseline,
                out.folder().is_some(),
                Some(&limits),
            )?;
            say_limit_warnings(&out, &batch.limit_diagnostics);
            let mut runs = Vec::new();
            for item in batch {
                let completed = item.map_err(|failure| failed(&out, failure))?;
                CaseLine::from_component(&completed.case, &completed.result)?.say(&out);
                evaluations.push((
                    completed.case.id.clone(),
                    completed.result.metrics.evaluated_rows,
                ));
                if draw {
                    case_records.push(component_case_record(&completed.case, &completed.result)?);
                }
                runs.push(completed.result);
            }
            // Component mode draws the raw measures: no box run divides them.
            let raw = BoxMeasureNormalization::default();
            if case_figures {
                write_figures(
                    &out,
                    &batch_component_metric_svgs(
                        &cases,
                        &runs,
                        None,
                        &raw,
                        &families(vec![BatchPlotFamily::Individual]),
                    )?,
                )?;
            }
            if draw {
                write_figures(
                    &out,
                    &batch_component_metric_svgs(
                        &cases,
                        &runs,
                        None,
                        &raw,
                        &families(vec![
                            BatchPlotFamily::Comparison,
                            BatchPlotFamily::Sensitivity,
                        ]),
                    )?,
                )?;
            }
        }
    }

    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // Step 4: the results file of a saved run. Each case holds the settings that it executed. Inside this block the
    // run has a folder, so `case_figures` equals the flag.
    if out.folder().is_some() {
        out.write_results(
            json!({
                "seed": settings.seed,
                "case_table": case_table,
                "solution_space_type": settings.solution_space_type.name(),
                "maximum_iterations": optional_count(settings.maximum_iterations),
                "sample_count": optional_count(settings.sample_count),
                "case_figures": case_figures,
                "fixed_options": {"adaptive_growth": false},
            }),
            json!({ "cases": case_records }),
        )?;
    }
    // The analytic check of the caps: with both caps, no case may evaluate more designs than the evaluation cap. It
    // runs after `Results.json`, so a saved run whose check fails keeps the file for inspection; the error still
    // ends the run.
    if let Some(cap) = evaluation_cap
        && let Some((id, count)) = evaluations.iter().find(|(_, count)| *count > cap)
    {
        return Err(DesignOptError::Numerical(format!(
            "case {id} evaluated {count} designs, more than the evaluation cap {cap}"
        )));
    }
    out.finish()
}
