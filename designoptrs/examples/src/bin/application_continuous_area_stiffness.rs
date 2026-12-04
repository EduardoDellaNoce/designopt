//! Compare box, planar, and corner solution spaces for the varying areas of two parallel bars.
//!
//! The study runs every combination of a division count (area values per bar), a sample count, and a
//! seed. Each run searches a box and two component solution spaces, then checks each returned region with
//! independent designs drawn inside it, with a 95 percent Wilson interval of the purity.
//!
//! From `designoptrs`, run `cargo run --release -p designopt-examples --bin application_continuous_area_stiffness`.
//! A call without options runs the full study of `ContinuousAreaStudyOptions::default()`: 4 division
//! counts and 5 sample counts give 20 runs with 50 iterations per phase. It is a long run.
//! For a fast first run with small budgets, add `-- --fast-first-run`.
//! Options replace single settings; `--help` lists them. Lists are comma-separated, such as `--divisions 1,4`.
//!
//! A plain run saves into a new run folder `RESULTS/application_continuous_area_stiffness/YYYY-MM-DD_HH-MM-SS`
//! below the current folder: `Console Output.txt`, the summary figures (SVG), the case figures of each
//! run (unless `--no-case-figures`), `Summary.csv`, and, as the last result file, `Results.json` with the
//! settings and the values of every run and method (no regions, designs, or figures). The case figures of
//! a run are the component region of each bar, the metric views of each method, and the comparison views
//! of the methods, in `Divisions-<n>/Sample-<count>/Seed-<seed>`. At its end, the run opens the figure index.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY`
//! replaces `RESULTS` as the parent of the run folder.
//!
//! `--threads N` runs the methods of all runs on up to N threads. Each method of a run starts its own
//! generators from the seeds of the run, so the results are the same with any N. With one thread (the
//! default), each line prints as it occurs. With more threads, the lines of one method print together
//! when it and every earlier method have ended, in run and method order, and the printed times include
//! the wait for a processor.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Instant;

use designopt_core::parallel::WorkerCount;
use designopt_core::{DesignOptError, Result};
use designopt_examples::continuous_area_stiffness::{
    ContinuousAreaMethod, ContinuousAreaProgress, ContinuousAreaRun, ContinuousAreaStudyOptions,
    IterationLogLevel, area_distribution_plot, case_figures, normalized_measure_plots,
    results_record, results_settings, run_continuous_area_study_with_progress, run_summary_lines,
    summary_table,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};

/// Command-line inputs: the study options, the run options, and the case-figure choice.
struct Arguments {
    options: ContinuousAreaStudyOptions,
    run: RunOptions,
    /// Save the case figures of each run. Default: true; a run without a folder saves no figure.
    case_figures: bool,
}

/// Parse one value of a flag. Return an input error that names the flag when the value does not parse.
fn parse<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T> {
    value.parse().map_err(|_| {
        DesignOptError::InvalidInput(format!("{flag} cannot read the value {value:?}"))
    })
}

/// Parse a comma-separated list of values of a flag.
fn parse_list<T: std::str::FromStr>(flag: &str, value: &str) -> Result<Vec<T>> {
    value
        .split(',')
        .map(|item| parse(flag, item.trim()))
        .collect()
}

/// Read the options from the command line. `--fast-first-run` sets the starting budgets wherever it
/// appears; every other option then replaces one setting. The run options `--no-show`, `--no-save`,
/// and `--output DIRECTORY` go to [`RunOptions`]. `--help` prints the options and returns `None`.
/// Return an input error for an unknown option, a missing value, or a value that does not parse.
/// The study checks the domains of the values (for example, positive divisions). Reading creates no file.
fn arguments() -> Result<Option<Arguments>> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let inputs: Vec<OsString> = std::env::args_os().skip(1).collect();
    let mut options = if inputs.iter().any(|input| input == "--fast-first-run") {
        ContinuousAreaStudyOptions::fast_first_run()
    } else {
        ContinuousAreaStudyOptions::default()
    };
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut case_figures = true;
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
                let defaults = ContinuousAreaStudyOptions::default();
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Continuous-area study\n\n\
                     --fast-first-run           Start from the small budgets of ContinuousAreaStudyOptions::fast_first_run()\n\
                     --seeds LIST               Search seeds, one run each (default {:?})\n\
                     --divisions LIST           Area values per bar, one run each (default {:?})\n\
                     --samples LIST             Samples per iteration, one run each (default {:?})\n\
                     --methods LIST             box, planar, corner (default all three)\n\
                     --iterations N             Fixed iterations of each phase (default {})\n\
                     --growth-rate X            Initial growth rate (default {})\n\
                     --minimum-padding N        Fewest padding rows per component iteration (default {})\n\
                     --maximum-padding N        Most padding rows per component iteration (default {})\n\
                     --integration-points N     Quadrature points per bar (default {})\n\
                     --validation-samples N     Independent draws per region; 0 skips validation (default {})\n\
                     --random-trusses N         Trusses of each area figure; 0 skips it (default {})\n\
                     --iteration-log LEVEL      off, info, or all (default all)\n\
                     --threads N                Threads of the methods of all runs; equal results (default 1)\n\
                     --no-show                  Save the run folder, but do not open the figure index\n\
                     --no-save                  Write no file (no run folder, figures, Summary.csv, or Results.json)\n\
                     --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS\n\
                     --no-case-figures          Skip the case figures of each run\n\
                     --case-figures             Save the case figures of each run: bar regions, metric and comparison views (default)",
                    defaults.seeds,
                    defaults.divisions,
                    defaults.sample_counts,
                    defaults.iterations_per_phase,
                    defaults.growth_rate,
                    defaults.minimum_padding,
                    defaults.maximum_padding,
                    defaults.integration_points,
                    defaults.validation_samples,
                    defaults.random_truss_count
                );
                return Ok(None);
            }
            "--fast-first-run" => continue,
            "--case-figures" => {
                case_figures = true;
                continue;
            }
            "--no-case-figures" => {
                case_figures = false;
                continue;
            }
            _ => {}
        }
        let value = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--seeds" => options.seeds = parse_list(&flag, &value)?,
            "--divisions" => options.divisions = parse_list(&flag, &value)?,
            "--samples" => options.sample_counts = parse_list(&flag, &value)?,
            "--methods" => {
                options.methods = value
                    .split(',')
                    .map(|name| ContinuousAreaMethod::from_name(name.trim()))
                    .collect::<Result<_>>()?;
            }
            "--iterations" => options.iterations_per_phase = parse(&flag, &value)?,
            "--growth-rate" => options.growth_rate = parse(&flag, &value)?,
            "--minimum-padding" => options.minimum_padding = parse(&flag, &value)?,
            "--maximum-padding" => options.maximum_padding = parse(&flag, &value)?,
            "--integration-points" => options.integration_points = parse(&flag, &value)?,
            "--validation-samples" => options.validation_samples = parse(&flag, &value)?,
            "--random-trusses" => options.random_truss_count = parse(&flag, &value)?,
            "--iteration-log" => {
                options.iteration_log =
                    match designopt_core::choice!(value.as_str(), ["off", "info", "all"]) {
                        Some("off") => IterationLogLevel::Off,
                        Some("info") => IterationLogLevel::Info,
                        Some("all") => IterationLogLevel::All,
                        _ => {
                            return Err(DesignOptError::InvalidInput(
                                "--iteration-log accepts off, info, or all".into(),
                            ));
                        }
                    };
            }
            "--threads" => {
                options.workers = WorkerCount::new(parse(&flag, &value)?).ok_or_else(|| {
                    DesignOptError::InvalidInput("--threads must be at least 1".into())
                })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some(Arguments {
        options,
        run,
        case_figures,
    }))
}

/// Write the case figures of one run (see `case_figures`) into `Divisions-<n>/Sample-<count>/Seed-<seed>`
/// of the run folder of `out`: `ComponentSolutionSpace1.svg` and `ComponentSolutionSpace2.svg` (at most
/// three divisions), and the views in the subfolders `ResultsBox`, `ResultsPlanarTrimming`,
/// `ResultsCornerRemoval`, and `ResultsComparison`. The division and sample numbers have leading zeros
/// to the width of the largest value, so folders sort.
fn write_case_figures(
    out: &RunOutput,
    run: &ContinuousAreaRun,
    options: &ContinuousAreaStudyOptions,
) -> Result<()> {
    let division_width = options
        .divisions
        .iter()
        .max()
        .map_or(1, |value| value.to_string().len());
    let sample_width = options
        .sample_counts
        .iter()
        .max()
        .map_or(1, |value| value.to_string().len());
    // The relative path uses the separator of the platform, so the printed paths are uniform.
    let case_folder = PathBuf::from(format!("Divisions-{:0division_width$}", run.divisions))
        .join(format!("Sample-{:0sample_width$}", run.samples))
        .join(format!("Seed-{}", run.seed));
    for figure in case_figures(run)? {
        // A figure name such as `ResultsBox/TotalMeasure` holds `/` for a subfolder. Each part is
        // joined on its own, so the path keeps the separator of the platform.
        let mut parts: Vec<&str> = figure.name.split('/').collect();
        let stem = parts.pop().unwrap_or_default();
        let mut file_name = case_folder.clone();
        file_name.extend(parts);
        file_name.push(format!("{stem}.svg"));
        out.write_svg(&file_name.to_string_lossy(), &figure.plot)?;
    }
    Ok(())
}

/// Run the study and print the progress as it occurs: the iteration records, then one line for each run
/// and one line for each method. A saved run writes the figures, the summary table, and the results file
/// `Results.json` (`results_settings` and `results_record`) into its run folder.
/// Areas lie in `[0.001,1]` square metres by default; each bar is one metre long with Young's modulus 45 GPa.
/// The normalized measure is the region volume divided by the design-space volume.
/// Sampled purity is an estimate, not a certificate.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let options = &arguments.options;
    // Check the settings before the start lines and before any folder is created.
    options.validate()?;
    let mut run = arguments.run;
    // The study prints its own ordered iteration lines, so INFO records would repeat them. Records from worker
    // threads would also break the item order of the progress blocks, so more workers show no record.
    if !options.workers.is_serial() {
        run.log_level = log::LevelFilter::Off;
    }
    let out = run.start()?;
    let case_figures = arguments.case_figures && out.folder().is_some();
    say!(
        out,
        "Continuous-area study: divisions {:?}, samples {:?}, seeds {:?}, {} fixed iterations per phase, \
         {} to {} padding rows, {} integration points, {} validation draws per region.",
        options.divisions,
        options.sample_counts,
        options.seeds,
        options.iterations_per_phase,
        options.minimum_padding,
        options.maximum_padding,
        options.integration_points,
        options.validation_samples
    );
    say!(out, "Fast first run: add -- --fast-first-run");
    let study = run_continuous_area_study_with_progress(options, &mut |event| {
        match event {
            ContinuousAreaProgress::Iteration(line) => say!(out, "{line}"),
            ContinuousAreaProgress::Run {
                index,
                count,
                run,
                seconds,
            } => {
                say!(
                    out,
                    "Run {index} of {count}: {} divisions, {} samples, seed {}, {seconds:.1} s.",
                    run.divisions,
                    run.samples,
                    run.seed
                );
                for line in run_summary_lines(run) {
                    say!(out, "{line}");
                }
                // Every run adds its own case figures (two region figures, about ten views per
                // method, and the comparison views), so a large study writes many files.
                // `--no-case-figures` skips them; the summary figures below are always saved.
                if case_figures {
                    write_case_figures(&out, run, options)?;
                }
            }
        }
        Ok(())
    })?;

    // Plot the normalized measures, their tendency, and the area distributions. Each area figure
    // samples a region of the last run of its division count.
    if out.folder().is_some() {
        let figures = normalized_measure_plots(&study.runs)?;
        for (divisions, plot) in &figures.measures {
            out.write_svg(
                &format!("NormalizedMeasures-{divisions:02}-Divisions.svg"),
                plot,
            )?;
        }
        if let Some(plot) = figures.tendency {
            out.write_svg("NormalizedMeasureTendency.svg", &plot)?;
        }
        if options.random_truss_count > 0 {
            for &divisions in &options.divisions {
                let Some(last) = study
                    .runs
                    .iter()
                    .rev()
                    .find(|run| run.divisions == divisions)
                else {
                    continue;
                };
                match area_distribution_plot(last, options.area_bounds, options.random_truss_count)?
                {
                    Some(plot) => out.write_svg(
                        &format!("AreaDistribution-{divisions:02}-Divisions.svg"),
                        &plot,
                    )?,
                    None => say!(
                        out,
                        "No area figure for {divisions} divisions: the region could not be sampled."
                    ),
                }
            }
        }
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    if let Some(folder) = out.folder() {
        std::fs::write(folder.join("Summary.csv"), summary_table(&study.runs))
            .map_err(|error| DesignOptError::Io(error.to_string()))?;
        // The results file is the last result file of a saved run. Inside this block `case_figures`
        // equals the flag.
        out.write_results(
            results_settings(options, case_figures),
            results_record(&study),
        )?;
    }
    out.finish()
}
