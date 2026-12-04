//! Compare box and component solution spaces for the node positions of a truss.
//! From designoptrs, run `cargo run --release -p designopt-examples --bin application_truss_movable_node_solution_spaces`.
//!
//! The coordinates of each movable node of a truss form one component, so each node gets its own region
//! and the position of one node does not restrict the others. The study compares a box solution space with
//! planar-trimming and corner-removal component solution spaces for up to three requirement studies:
//! the displacement, the mass, or both may not exceed those of the initial truss. A design is good when its
//! responses meet the limits of the study; a rejected geometry is bad, and the structural solve decides
//! physical feasibility. After each study, the run prints one line per method with the normalized measure,
//! the termination reason, and, with validation draws, the validation purity with its 95 percent Wilson
//! interval. Optional genetic-algorithm reference searches find a good design of each study first.
//!
//! A call without options runs the full study of `MovableNodeStudyOptions::default()`: the 36-coordinate
//! spatial truss, the displacement study with the box and planar trimming, and 300 iterations per phase of
//! 100 samples. It is a long run in the release build and a very long run in the debug build. For a fast
//! first run on the 4-coordinate planar truss with 10 iterations per phase, add `-- --fast-first-run`.
//! Options replace single settings; `--help` lists them.
//! Lists are comma-separated, such as `--studies displacement,mass`; `--component-methods ""` runs the box
//! only.
//!
//! A plain run saves into a new run folder
//! `RESULTS/application_truss_movable_node_solution_spaces/YYYY-MM-DD_HH-MM-SS` below the current folder:
//! `Console Output.txt`; after each study at once, the comparison views of its methods
//! (`PerformanceComparison<Label>/`) and, unless `--no-case-figures`, the metric views of each method
//! (`PerformanceBox<Label>/`, `PerformancePlanarTrimming<Label>/`, `PerformanceCornerRemoval<Label>/`);
//! after all studies, the truss figures (SVG): `InitialTruss`, with reference searches the reference
//! figures, and per study `TrussResult<Label>/InitialTrussBoxComponent` (the initial truss with the box
//! and component regions at the nodes they move) and `TrussResult<Label>/InitialRandomTrussComponent<k>`
//! (a truss sampled inside a region, with both deformations); `Summary.csv` with one row per study and
//! method; and, as the last result file, `Results.json` with the settings and the values of every study and
//! method. A spatial truss also saves one camera turn of 150 frames of each truss figure as one GIF file
//! `<figure>.gif` at half the figure size. A figure without region layers also saves the frame sequence
//! `<figure>-rotation/`, which the figure index plays with a slider. A figure with region layers saves
//! only the GIF, because SVG frames of such a figure, which hold every region triangle, would take
//! hundreds of megabytes. The GIF needs the Cargo feature `gif-export`, which is on by default; a build
//! with `--no-default-features` saves no GIF (so no turn of the figures with region layers) and prints
//! one note.
//! `--no-rotating-views` skips the turns. At its end, the run opens the figure index. `--no-show` saves
//! without opening the index, `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS` as
//! the parent of the run folder.
//!
//! The binary keeps the run-logger threshold `Warn`: the study prints its own ordered iteration lines
//! (`--iteration-log off|info|all`, default `info`), so library INFO records would repeat them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use designopt_examples::continuous_area_stiffness::IterationLogLevel;
use designopt_examples::truss_movable_nodes::{
    MovableNodeComponentMethod, MovableNodeFigureLayers, MovableNodeProgress,
    MovableNodeSearchMethod, MovableNodeSearchResult, MovableNodeStudyKind,
    MovableNodeStudyOptions, MovableNodeStudyRun, draw_study_trusses, movable_node_displacements,
    movable_node_study_figures, movable_node_truss_figure, run_movable_node_study_with_progress,
    study_results_record, study_results_settings, study_summary_lines, study_summary_table,
    write_movable_node_figure,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_regions::Region;
use designopt_sso::TrimmingPasses;
use designopt_sso::components::ComponentLayout;
use designopt_truss::{MovableNodeTrussStudy, MovableNodeTrussStudyName};
use ndarray::{Array1, Array2, Axis};

/// Command-line inputs: the study options, the run options, and the figure choices.
struct Arguments {
    options: MovableNodeStudyOptions,
    run: RunOptions,
    /// Save the metric views of each method. Default: true; a run without a folder saves no figure.
    case_figures: bool,
    /// Save one camera turn of each spatial truss figure. Default: true.
    rotating_views: bool,
}

/// Parse one value of a flag. Return an input error that names the flag when the value does not parse.
fn parse<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T> {
    value.parse().map_err(|_| {
        DesignOptError::InvalidInput(format!("{flag} cannot read the value {value:?}"))
    })
}

/// Read a comma-separated list of names with `read`; an empty value is an empty list.
fn parse_names<T>(value: &str, read: fn(&str) -> Result<T>) -> Result<Vec<T>> {
    if value.trim().is_empty() {
        return Ok(Vec::new());
    }
    value.split(',').map(|name| read(name.trim())).collect()
}

/// Read the options from the command line. `--fast-first-run` sets the starting settings wherever it
/// appears; every other option then replaces one setting. The run options `--no-show`, `--no-save`, and
/// `--output DIRECTORY` go to [`RunOptions`]. `--help` prints the options and returns `None`.
/// Return an input error for an unknown option, a missing value, or a value that does not parse.
/// The study checks the domains of the values. Reading creates no file.
fn arguments() -> Result<Option<Arguments>> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let inputs: Vec<OsString> = std::env::args_os().skip(1).collect();
    let mut options = if inputs.iter().any(|input| input == "--fast-first-run") {
        MovableNodeStudyOptions::fast_first_run()
    } else {
        MovableNodeStudyOptions::default()
    };
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut case_figures = true;
    let mut rotating_views = true;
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
                let defaults = MovableNodeStudyOptions::default();
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Movable-node solution-space study\n\n\
                     --fast-first-run               Start from MovableNodeStudyOptions::fast_first_run() (4-coordinate-planar, 10 iterations)\n\
                     --topology NAME                Catalogue truss (default {})\n\
                     --studies LIST                 displacement, mass, displacement-and-mass (default displacement)\n\
                     --component-methods LIST       planar, corner; \"\" runs the box only (default planar)\n\
                     --start-components-from-box    Start the component searches from the box result\n\
                     --samples N                    Samples per iteration (default: catalogue, 100)\n\
                     --iterations N                 Fixed iterations of each phase (default: catalogue value of each study)\n\
                     --growth-rate X                Initial growth rate (default: catalogue value of each study)\n\
                     --trimming-passes NAME         single, reduced, or full (default: catalogue, reduced)\n\
                     --maximum-evaluations N        Largest number of model rows of each search (default: no limit)\n\
                     --minimum-padding N            Fewest padding rows per component iteration (default {})\n\
                     --maximum-padding N            Most padding rows per component iteration (default {})\n\
                     --validation-samples N         Independent draws per region; 0 skips validation (default {})\n\
                     --validation-seed N            Seed of the validation draws (default: (seed + 104729) mod 2^32)\n\
                     --reference-searches           Run one genetic-algorithm reference search per study first\n\
                     --reference-population-size N  Population of the genetic algorithm (default 40)\n\
                     --reference-max-iterations N   Generations of the genetic algorithm (default 100)\n\
                     --random-trusses N             Trusses sampled inside a region of each study (default {})\n\
                     --seed N                       Seed of the searches, sampled trusses, and genetic algorithm (default {})\n\
                     --iteration-log LEVEL          off, info, or all (default info)\n\
                     --no-case-figures              Skip the metric views of each method\n\
                     --case-figures                 Save the metric views of each method (default)\n\
                     --no-rotating-views            Save no camera turn of the spatial truss figures\n\
                     --no-show                      Save the run folder, but do not open the figure index\n\
                     --no-save                      Write no file (no run folder, figures, Summary.csv, or Results.json)\n\
                     --output DIRECTORY             Create the run folder below DIRECTORY instead of RESULTS",
                    defaults.topology.name(),
                    defaults.minimum_padding,
                    defaults.maximum_padding,
                    defaults.validation_samples,
                    defaults
                        .random_truss_count
                        .map_or("catalogue".to_string(), |count| count.to_string()),
                    defaults.seed
                );
                return Ok(None);
            }
            "--fast-first-run" => continue,
            "--start-components-from-box" => {
                options.start_components_from_box = true;
                continue;
            }
            "--reference-searches" => {
                options.reference_searches = true;
                continue;
            }
            "--case-figures" => {
                case_figures = true;
                continue;
            }
            "--no-case-figures" => {
                case_figures = false;
                continue;
            }
            "--no-rotating-views" => {
                rotating_views = false;
                continue;
            }
            _ => {}
        }
        let value = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--topology" => options.topology = MovableNodeTrussStudyName::from_name(&value)?,
            "--studies" => options.studies = parse_names(&value, MovableNodeStudyKind::from_name)?,
            "--component-methods" => {
                options.component_methods =
                    parse_names(&value, MovableNodeComponentMethod::from_name)?;
            }
            "--samples" => options.number_samples = Some(parse(&flag, &value)?),
            "--iterations" => options.maximum_iterations_per_phase = Some(parse(&flag, &value)?),
            "--growth-rate" => options.growth_rate = Some(parse(&flag, &value)?),
            "--trimming-passes" => {
                options.trimming_passes =
                    Some(TrimmingPasses::from_name(&value).ok_or_else(|| {
                        DesignOptError::InvalidInput(
                            "--trimming-passes accepts single, reduced, or full".into(),
                        )
                    })?);
            }
            "--maximum-evaluations" => {
                options.maximum_function_evaluations = Some(parse(&flag, &value)?);
            }
            "--minimum-padding" => options.minimum_padding = parse(&flag, &value)?,
            "--maximum-padding" => options.maximum_padding = parse(&flag, &value)?,
            "--validation-samples" => options.validation_samples = parse(&flag, &value)?,
            "--validation-seed" => options.validation_seed = Some(parse(&flag, &value)?),
            "--reference-population-size" => {
                options.reference_population_size = Some(parse(&flag, &value)?);
            }
            "--reference-max-iterations" => {
                options.reference_max_iterations = Some(parse(&flag, &value)?);
            }
            "--random-trusses" => options.random_truss_count = Some(parse(&flag, &value)?),
            "--seed" => options.seed = parse(&flag, &value)?,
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
        rotating_views,
    }))
}

/// Save the metric and comparison views of one study (see `movable_node_study_figures`) into the run
/// folder. A view name such as `PerformanceComparisonDisplacement/Measure` holds `/` for a subfolder;
/// each part is joined on its own, so the printed paths keep the separator of the platform.
fn write_study_views(out: &RunOutput, run: &MovableNodeStudyRun, case_figures: bool) -> Result<()> {
    for view in movable_node_study_figures(run, case_figures)? {
        let mut parts: Vec<&str> = view.name.split('/').collect();
        let stem = parts.pop().unwrap_or_default();
        let mut file_name: PathBuf = parts.iter().collect();
        file_name.push(format!("{stem}.svg"));
        out.write_svg(&file_name.to_string_lossy(), &view.plot)?;
    }
    Ok(())
}

/// Return the displacements of one drawn design, or `None` and the printed note when its truss has no
/// equilibrium.
fn displacements(
    out: &RunOutput,
    study: &MovableNodeTrussStudy,
    design: &Array1<f64>,
    what: &str,
) -> Result<Option<Array2<f64>>> {
    let motion = movable_node_displacements(study, design.view())?;
    if motion.is_none() {
        say!(
            out,
            "{what} has no equilibrium; it is drawn without deformation."
        );
    }
    Ok(motion)
}

/// Return the candidate regions of the component search of one method, or `None` when the study did
/// not run it.
fn regions(run: &MovableNodeStudyRun, method: MovableNodeSearchMethod) -> Option<&[Region]> {
    run.searches
        .iter()
        .find(|search| search.method == method)
        .and_then(|search| match &search.result {
            MovableNodeSearchResult::Components(result) => {
                Some(result.candidate_regions.as_slice())
            }
            MovableNodeSearchResult::Box(_) => None,
        })
}

/// Save the truss figures of one study: its regions at the nodes they move, and the trusses sampled
/// inside them, each with both deformations and only the region that it came from.
///
/// Output: the region method of the sampled trusses (planar, else corner, else box), or `None` when no
/// truss was drawn (`count` is 0, or the region could not be sampled). `Results.json` records it.
#[allow(
    clippy::too_many_arguments,
    reason = "The figure inputs of one study stay explicit in the lesson file."
)]
fn write_study_trusses(
    out: &RunOutput,
    study: &MovableNodeTrussStudy,
    layout: &ComponentLayout,
    run: &MovableNodeStudyRun,
    initial_motion: Option<&Array2<f64>>,
    count: usize,
    seed: u64,
    rotating_views: bool,
) -> Result<Option<MovableNodeSearchMethod>> {
    let initial = study.initial_design.to_vec();
    let box_space = run.searches.iter().find_map(|search| match &search.result {
        MovableNodeSearchResult::Box(result) => Some(&result.candidate_box),
        MovableNodeSearchResult::Components(_) => None,
    });
    let planar = regions(run, MovableNodeSearchMethod::Planar);
    let corner = regions(run, MovableNodeSearchMethod::Corner);
    let folder = format!("TrussResult{}", run.kind.label());
    let write = |stem: String, layers: MovableNodeFigureLayers<'_>| {
        write_movable_node_figure(
            out,
            &stem,
            &movable_node_truss_figure(study, &layers)?,
            rotating_views,
        )
    };
    write(
        format!("{folder}/InitialTrussBoxComponent"),
        MovableNodeFigureLayers {
            initial_design: Some(&initial),
            box_solution_space: box_space,
            planar_regions: planar,
            corner_regions: corner,
            ..MovableNodeFigureLayers::default()
        },
    )?;
    // The sampled trusses come from the planar regions, else the corner regions, else the box.
    let Some(trusses) = draw_study_trusses(run, layout, count, seed)? else {
        if count > 0 {
            say!(
                out,
                "No sampled truss for the {} study: the region could not be sampled.",
                run.kind.name()
            );
        }
        return Ok(None);
    };
    let digits = count.to_string().len();
    for (index, design) in trusses.designs.rows().into_iter().enumerate() {
        let design = design.to_owned();
        let motion = displacements(out, study, &design, &format!("Sampled truss {}", index + 1))?;
        let sample = design.view().insert_axis(Axis(0));
        let sample_motion = motion
            .as_ref()
            .map(|motion| motion.view().insert_axis(Axis(0)));
        write(
            format!("{folder}/InitialRandomTrussComponent{:0digits$}", index + 1),
            MovableNodeFigureLayers {
                initial_design: Some(&initial),
                initial_displacements: initial_motion.map(|motion| motion.view()),
                sample_designs: Some(sample),
                sample_displacements: sample_motion,
                box_solution_space: box_space
                    .filter(|_| trusses.method == MovableNodeSearchMethod::Box),
                planar_regions: planar
                    .filter(|_| trusses.method == MovableNodeSearchMethod::Planar),
                corner_regions: corner
                    .filter(|_| trusses.method == MovableNodeSearchMethod::Corner),
                ..MovableNodeFigureLayers::default()
            },
        )?;
    }
    Ok(Some(trusses.method))
}

/// Run the study and print the progress as it occurs: the start lines, the reference searches, the
/// iteration records, and after each study one line per method. A saved run writes the metric and
/// comparison views of each study as soon as it ends, then the truss figures, the summary table, and the
/// results file.
///
/// Finite sampling estimates the regions and certifies nothing. The genetic algorithm limits bound its
/// population and generations, not its time. The support wall is drawn at `x = 0` for every topology;
/// it is an illustration.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let options = &arguments.options;
    // Check the settings before the start lines and before any folder is created.
    options.validate()?;
    // The study prints its own ordered iteration lines, so the run keeps the default threshold Warn:
    // INFO records of the searches would repeat them. WARN records (rollbacks) still appear.
    let out = arguments.run.start()?;
    let case_figures = arguments.case_figures && out.folder().is_some();
    say!(out, "Fast first run: add -- --fast-first-run");
    let result = run_movable_node_study_with_progress(options, &mut |event| {
        match event {
            MovableNodeProgress::Line(line) => say!(out, "{line}"),
            MovableNodeProgress::Study(run) => {
                say!(out, "{} study: solution spaces computed.", run.kind.label());
                for line in study_summary_lines(run) {
                    say!(out, "{line}");
                }
                if out.folder().is_some() {
                    write_study_views(&out, run, case_figures)?;
                }
            }
        }
        Ok(())
    })?;

    // Draw the truss figures into the run folder: the initial truss, the reference designs, and the
    // regions and sampled trusses of each study. The method of the sampled trusses of each study goes to
    // the results file.
    let mut sampled_methods = Vec::with_capacity(result.studies.len());
    if out.folder().is_some() {
        let study = &result.study;
        let initial = study.initial_design.to_vec();
        let base = MovableNodeFigureLayers {
            initial_design: Some(&initial),
            ..MovableNodeFigureLayers::default()
        };
        let write = |stem: &str, layers: MovableNodeFigureLayers<'_>| {
            write_movable_node_figure(
                &out,
                stem,
                &movable_node_truss_figure(study, &layers)?,
                arguments.rotating_views,
            )
        };
        // The camera turn of a spatial figure is a GIF file, which needs the Cargo feature
        // gif-export; a figure with region layers has no other turn. A build without it says so once.
        #[cfg(not(feature = "gif-export"))]
        if arguments.rotating_views && study.definition.node_positions().ncols() == 3 {
            say!(
                out,
                "Note: this build has no Cargo feature gif-export (a default feature of designopt-examples), so the spatial truss figures save no GIF turn: figures with region layers save no camera turn, and the others save only their SVG frames."
            );
        }
        write("InitialTruss", base)?;
        let initial_motion =
            displacements(&out, study, &study.initial_design, "The initial truss")?;
        if !result.references.is_empty() {
            write(
                "InitialTrussDeformation",
                MovableNodeFigureLayers {
                    initial_displacements: initial_motion.as_ref().map(|motion| motion.view()),
                    ..base
                },
            )?;
            for reference in &result.references {
                let design = reference.result.design.to_vec();
                write(
                    &format!("InitialOptimizedTruss{}", reference.kind.label()),
                    MovableNodeFigureLayers {
                        optimized_design: Some(&design),
                        ..base
                    },
                )?;
                if reference.kind == MovableNodeStudyKind::Displacement {
                    let motion = displacements(
                        &out,
                        study,
                        &reference.result.design,
                        "The displacement reference design",
                    )?;
                    write(
                        "InitialOptimizedTrussDeformation",
                        MovableNodeFigureLayers {
                            initial_displacements: initial_motion
                                .as_ref()
                                .map(|motion| motion.view()),
                            optimized_design: Some(&design),
                            optimized_displacements: motion.as_ref().map(|motion| motion.view()),
                            ..base
                        },
                    )?;
                }
            }
        }
        let count = options
            .random_truss_count
            .unwrap_or(study.random_truss_count);
        for run in &result.studies {
            let sampled_method = write_study_trusses(
                &out,
                study,
                &result.component_layout,
                run,
                initial_motion.as_ref(),
                count,
                options.seed,
                arguments.rotating_views,
            )?;
            sampled_methods.push(sampled_method);
        }
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    if let Some(folder) = out.folder() {
        std::fs::write(
            folder.join("Summary.csv"),
            study_summary_table(&result.studies),
        )
        .map_err(|error| DesignOptError::Io(error.to_string()))?;
        // The results file is the last result file of a saved run. Inside this block `case_figures`
        // equals the flag.
        out.write_results(
            study_results_settings(
                options,
                &result.study,
                case_figures,
                arguments.rotating_views,
            ),
            study_results_record(&result, &sampled_methods)?,
        )?;
    }
    out.finish()
}
