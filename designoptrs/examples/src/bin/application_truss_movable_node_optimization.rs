//! Optimize the node positions of a truss for displacement, for mass, and for both together.
//! From designoptrs, run `cargo run --release -p designopt-examples --bin application_truss_movable_node_optimization`.
//!
//! The coordinates of the movable nodes of a truss are the design variables. The lesson solves three
//! separate problems with a point solver and compares the optimal geometries: the minimum tip
//! displacement from the initial truss, the minimum mass from the initial truss, and the best combined
//! margin score of displacement and mass from the displacement design. The requirement limits of the
//! combined problem are the responses of the initial truss, so a good combined design is neither more
//! flexible nor heavier than the initial truss. After each problem, the lesson prints its optimum and one
//! status line.
//!
//! A call without options runs the full lesson of `MovableNodeOptimizationOptions::default()`: the
//! `16-coordinate-planar` truss with sequential quadratic programming (SQP) and its solver default limit of
//! 100 iterations per problem. For a fast first run with at most 5 iterations per problem,
//! add `-- --fast-first-run`. Options replace single settings; `--help` lists them.
//!
//! A plain run saves into a new run folder `RESULTS/application_truss_movable_node_optimization/YYYY-MM-DD_HH-MM-SS`
//! below the current folder: `Console Output.txt`, the truss figures (SVG: the initial truss, its
//! deformation, and each optimal truss beside the initial truss without and with both deformations),
//! `Summary.csv` with one row per problem, and `Results.json` with the settings and the values of every
//! problem, the last result file. A spatial truss also saves one camera turn of each figure as a
//! frame sequence `<figure>-rotation/` (150 frames), which the figure index plays with a slider, and as
//! one GIF file `<figure>.gif` at half the figure size. The GIF needs the Cargo feature `gif-export`,
//! which is on by default; a build with `--no-default-features` saves only the frames and prints one
//! note. `--no-rotating-views` skips the turns.
//! At its end, the run opens the figure index. `--no-show` saves without opening the index,
//! `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder.
//!
//! Printed values have six significant digits. An unavailable objective (the evaluation budget denied the
//! first batch) prints `unavailable`, and the success flag prints `true` or `false`, the `Summary.csv`
//! spelling. The lesson prints one start line with its settings and the fast-first-run hint, as the long
//! Rust studies do.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use designopt_examples::truss_movable_nodes::{
    MovableNodeFigureLayers, MovableNodeOptimizationOptions, MovableNodeSolver,
    MovableNodeStudyKind, movable_node_displacements, movable_node_truss_figure,
    optimization_results_record, optimization_results_settings, optimization_summary_table,
    run_movable_node_optimization_with_progress, write_movable_node_figure,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_point::workflow::MappedOptimizationResult;
use designopt_truss::{MovableNodeTrussStudy, MovableNodeTrussStudyName};
use ndarray::Array2;

/// Command-line inputs: the lesson options, the run options, and the rotation choice.
struct Arguments {
    options: MovableNodeOptimizationOptions,
    run: RunOptions,
    /// Save one camera turn of each spatial figure. Default true; a run without a folder saves none.
    rotating_views: bool,
}

/// Parse one value of a flag. Return an input error that names the flag when the value does not parse.
fn parse<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T> {
    value.parse().map_err(|_| {
        DesignOptError::InvalidInput(format!("{flag} cannot read the value {value:?}"))
    })
}

/// Read the options from the command line. `--fast-first-run` sets the starting settings wherever it
/// appears; every other option then replaces one setting. The run options `--no-show`, `--no-save`, and
/// `--output DIRECTORY` go to [`RunOptions`]. `--help` prints the options and returns `None`.
/// Return an input error for an unknown option, a missing value, or a value that does not parse.
/// Reading creates no file.
fn arguments() -> Result<Option<Arguments>> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let inputs: Vec<OsString> = std::env::args_os().skip(1).collect();
    let mut options = if inputs.iter().any(|input| input == "--fast-first-run") {
        MovableNodeOptimizationOptions::fast_first_run()
    } else {
        MovableNodeOptimizationOptions::default()
    };
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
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
                let defaults = MovableNodeOptimizationOptions::default();
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Movable-node optimization lesson\n\n\
                     --fast-first-run           Start from MovableNodeOptimizationOptions::fast_first_run() (at most 5 iterations)\n\
                     --topology NAME            Catalogue truss (default {})\n\
                     --solver NAME              sqp or genetic-algorithm (default {})\n\
                     --iterations N             Iteration limit of each problem (default: the solver default, 100)\n\
                     --evaluations N            Largest number of model rows of each problem (default: no budget)\n\
                     --seed N                   Seed of the genetic algorithm, below 2^32 (default {})\n\
                     --no-rotating-views        Save no camera turn of the spatial figures\n\
                     --no-show                  Save the run folder, but do not open the figure index\n\
                     --no-save                  Write no file (no run folder, figures, Summary.csv, or Results.json)\n\
                     --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS",
                    defaults.topology.name(),
                    defaults.solver.name(),
                    defaults.seed
                );
                return Ok(None);
            }
            "--fast-first-run" => continue,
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
            "--solver" => options.solver = MovableNodeSolver::from_name(&value)?,
            "--iterations" => options.max_iterations = Some(parse(&flag, &value)?),
            "--evaluations" => options.max_evaluations = Some(parse(&flag, &value)?),
            "--seed" => options.seed = parse(&flag, &value)?,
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
        rotating_views,
    }))
}

/// Check that a reported objective equals the model response at its design: an unavailable objective
/// is skipped, `+inf` must meet a `+inf` response, and a finite objective must agree within `1e-10`
/// relative. Return a numerical error that names the problem otherwise.
fn check_objective(problem: &str, result: &MappedOptimizationResult, response: f64) -> Result<()> {
    let Some(objective) = result.objective else {
        return Ok(());
    };
    let agrees = if objective.is_finite() {
        (objective - response).abs() <= 1e-10 * response.abs().max(f64::MIN_POSITIVE)
    } else {
        objective == response
    };
    if agrees {
        Ok(())
    } else {
        Err(DesignOptError::Numerical(format!(
            "the {problem} objective {objective:e} differs from the model response {response:e} at its design"
        )))
    }
}

/// Return the displacements of one drawn design, or `None` and the printed note when its truss has no
/// equilibrium.
fn displacements(
    out: &RunOutput,
    study: &MovableNodeTrussStudy,
    design: &ndarray::Array1<f64>,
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

/// Run the lesson, print each problem when it ends, check the reported objectives, and save the
/// figures, the summary table, and the results file of a saved run.
///
/// The reference check: the displacement and mass objectives equal the model responses at the returned
/// designs (relative `1e-10`); the binary returns an error otherwise. Each result is a local optimum; a
/// termination status does not certify a global optimum. Check that the combined score is negative: the
/// lesson prints a note when it is not.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let options = &arguments.options;
    // Check the settings before the start lines and before any folder is created.
    options.validate()?;
    let mut run = arguments.run;
    // The DesignOptPy lesson calls logging.basicConfig(level=logging.INFO), so library INFO records appear.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    say!(
        out,
        "Movable-node optimization {}: solver {}, {} iterations per problem, {}.",
        options.topology.name(),
        options.solver.name(),
        options
            .max_iterations
            .map_or("solver default".to_string(), |value| value.to_string()),
        options
            .max_evaluations
            .map_or("no evaluation budget".to_string(), |value| format!(
                "at most {value} model rows per problem"
            ))
    );
    say!(out, "Fast first run: add -- --fast-first-run");
    let lesson = run_movable_node_optimization_with_progress(options, &mut |line| {
        say!(out, "{line}");
        Ok(())
    })?;
    check_objective(
        "displacement",
        &lesson.displacement,
        lesson.design_performance[[0, 0]],
    )?;
    check_objective("mass", &lesson.mass, lesson.design_performance[[1, 1]])?;

    // Draw the trusses into the run folder: the initial truss, its deformation, each optimal truss
    // beside the initial truss, and both deformations of each problem.
    if out.folder().is_some() {
        let study = &lesson.study;
        let initial = study.initial_design.to_vec();
        let initial_motion =
            displacements(&out, study, &study.initial_design, "The initial truss")?;
        let write = |stem: &str, layers: MovableNodeFigureLayers<'_>| {
            write_movable_node_figure(
                &out,
                stem,
                &movable_node_truss_figure(study, &layers)?,
                arguments.rotating_views,
            )
        };
        let base = MovableNodeFigureLayers {
            initial_design: Some(&initial),
            ..MovableNodeFigureLayers::default()
        };
        // The GIF turn of a spatial figure needs the Cargo feature gif-export. A build without it
        // says so once.
        #[cfg(not(feature = "gif-export"))]
        if arguments.rotating_views && study.definition.node_positions().ncols() == 3 {
            say!(
                out,
                "Note: this build has no Cargo feature gif-export (a default feature of designopt-examples), so the spatial truss figures save no GIF turn: figures with region layers save no camera turn, and the others save only their SVG frames."
            );
        }
        write("InitialTruss", base)?;
        write(
            "InitialTrussDeformation",
            MovableNodeFigureLayers {
                initial_displacements: initial_motion.as_ref().map(|motion| motion.view()),
                ..base
            },
        )?;
        let results = [&lesson.displacement, &lesson.mass, &lesson.combined];
        let designs: Vec<Vec<f64>> = results
            .iter()
            .map(|result| result.design.to_vec())
            .collect();
        for (kind, design) in MovableNodeStudyKind::ALL.into_iter().zip(&designs) {
            write(
                &format!("InitialOptimizedTruss{}", kind.label()),
                MovableNodeFigureLayers {
                    optimized_design: Some(design),
                    ..base
                },
            )?;
        }
        for ((kind, result), design) in MovableNodeStudyKind::ALL
            .into_iter()
            .zip(results)
            .zip(&designs)
        {
            let what = if kind == MovableNodeStudyKind::DisplacementAndMass {
                "The combined design".to_string()
            } else {
                format!("The {} design", kind.name())
            };
            let motion = displacements(&out, study, &result.design, &what)?;
            write(
                &format!("InitialOptimized{}TrussDeformation", kind.label()),
                MovableNodeFigureLayers {
                    initial_displacements: initial_motion.as_ref().map(|motion| motion.view()),
                    optimized_design: Some(design),
                    optimized_displacements: motion.as_ref().map(|motion| motion.view()),
                    ..base
                },
            )?;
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
            optimization_summary_table(&lesson),
        )
        .map_err(|error| DesignOptError::Io(error.to_string()))?;
        // The results file is the last result file of a saved run.
        out.write_results(
            optimization_results_settings(options, arguments.rotating_views),
            optimization_results_record(&lesson),
        )?;
    }
    out.finish()
}
