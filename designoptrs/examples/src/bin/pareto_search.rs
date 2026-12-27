//! Search a constrained two-objective problem whose Pareto front and hypervolume are known.
//! From `designoptrs`: `cargo run -p designopt-examples --bin pareto_search`.
//! A plain run saves its console lines, the archive view `pareto_archive.svg` and the comparison with
//! the analytical front `front_check.svg` of the default search, and `Results.json` (the settings and the
//! front checks of the three searches) in a new run folder below `RESULTS`, then opens the figure index.
//! Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Problem: minimize `f1 = x1^2 + x2^2` and `f2 = (x1 - 1)^2 + x2^2` subject to `x1 >= 0.25` on
//! `[-2, 2]^2`. The constrained front is `sqrt(f1) + sqrt(f2) = 1` from `[0.0625, 0.5625]` to `[1, 0]`,
//! and its hypervolume up to `[1, 1]` is `1251/1536 = 0.814453`. The module
//! `designopt_examples::pareto_search_demo` derives both and checks each archive against them.
//!
//! In the nondominated sorting genetic algorithm II (NSGA-II), a design dominates
//! another when it is no worse on either objective and improves one. The first
//! rank contains the nondominated designs. When they cannot all survive, the
//! extremes stay. The sum of the normalized gaps between neighbors measures
//! crowding. Larger gaps win. Compare four survivors with the entire archive.
//!
//! The lesson then runs three searches with the same seed: the default search, a search with the
//! hypervolume target 0.8 (reachable), and one with the target 0.82 (above the exact hypervolume, so
//! unreachable). It prints one archive line per search, the target lines, one sentence on the targets,
//! and the elapsed time. The archives are random evidence, not analytic checks, so the lesson returns
//! no error for them.
//!
//! Options (each checked before the run folder opens): `--seed N` (default 1, a nonnegative integer),
//! `--max-iterations N` (generation limit, default 100, a nonnegative integer), and
//! `--population-size N` (default 40, at least 2). They set all three searches; the targets stay 0.8 and
//! 0.82. `--help` lists the options. The archives change with the seed; the front checks hold for every seed.
//! Experiment: `-- --max-iterations 200` moves the archive closer to the front and fills its gaps.
//! "Feasible" in this lesson refers to the constraint and the bounds of the optimization problem only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::time::Instant;

use designopt_core::DesignBox;
use designopt_core::{DesignOptError, Result};
use designopt_examples::pareto_search_demo::{
    EXACT_FRONT_HYPERVOLUME, HYPERVOLUME_REFERENCE_POINT, ParetoDemoOptions, ParetoDemoResult,
    archive_line, front_check_svg, target_line,
};
use designopt_examples::pareto_search_demo::{
    check_archive, distance_objectives, x1_at_least_quarter,
};
use designopt_examples::run_results::{number, numbers, optional_number, unavailable};
use designopt_examples::{Capabilities, PANEL_SIZE, RunOptions, say};
use designopt_plotting::{
    FigureOptions, ParetoArchiveData, ParetoArchivePlotOptions, pareto_archive_svg,
};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::population::{
    ParetoProblem, PopulationFeasibilityOptions, pareto_search_with_domain,
};
use ndarray::Array2;
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Hypervolume targets of the two target experiments: 0.8 is reachable, and 0.82 lies above the exact
/// hypervolume `1251/1536`, so it is unreachable.
const HYPERVOLUME_TARGETS: [f64; 2] = [0.8, 0.82];

/// Return one search of the demo as an object of the `results` part of `Results.json`.
///
/// Input: one search and its front check. Output: the keys `status` (text), `solver_success` and `useful_completion`
/// (Booleans), `feasible` (Boolean, or the unavailable tag when the final check was unavailable), `archive_size` (the
/// archive designs, an integer), and `front_design_deviation`, `front_residual`, `archive_hypervolume`, and
/// `final_hypervolume` (floats, or the unavailable tag for an empty archive or a search without a target).
fn search_record(demo: &ParetoDemoResult) -> Value {
    json!({
        "status": demo.status,
        "solver_success": demo.solver_success,
        "useful_completion": demo.useful_completion,
        "feasible": demo.feasible.map_or_else(unavailable, Value::from),
        "archive_size": demo.pareto_designs.nrows(),
        "front_design_deviation": optional_number(demo.front.front_design_deviation),
        "front_residual": optional_number(demo.front.front_residual),
        "archive_hypervolume": optional_number(demo.front.archive_hypervolume),
        "final_hypervolume": optional_number(demo.final_hypervolume),
    })
}

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options go to the returned [`RunOptions`]; `--seed`, `--max-iterations`, and
/// `--population-size` set the seed and the demo settings. Output: the run options (no folder yet),
/// the seed, and the settings, already validated; `None` after `--help` or `-h`, which prints the options
/// and starts no run. Errors: an input error for an unknown option, a missing value, a value that is not a
/// nonnegative integer, or a population size below two.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, u64, ParetoDemoOptions)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut seed = 1;
    let mut options = ParetoDemoOptions::default();
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!(
                "{}",
                run.help_text(
                    "Search a constrained two-objective problem whose Pareto front and hypervolume are known.\n\n\
                     --seed N                      Seed of the three searches (default 1)\n\
                     --max-iterations N            Generation limit of each search (default 100)\n\
                     --population-size N           Population size of each search, at least 2 (default 40)"
                )
            );
            return Ok(None);
        }
        let text = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        let number = |text: &str| {
            text.parse::<u64>().map_err(|_| {
                DesignOptError::InvalidInput(format!(
                    "{flag} requires a nonnegative integer, not {text}"
                ))
            })
        };
        match flag.as_str() {
            "--seed" => seed = number(&text)?,
            "--max-iterations" => {
                options.max_iterations = usize::try_from(number(&text)?)
                    .map_err(|_| DesignOptError::InvalidInput(format!("{flag} is too large")))?
            }
            "--population-size" => {
                options.population_size = usize::try_from(number(&text)?)
                    .map_err(|_| DesignOptError::InvalidInput(format!("{flag} is too large")))?
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --seed, --max-iterations, and --population-size, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    options.validate()?;
    Ok(Some((run, seed, options)))
}

/// Run the default search and the two target experiments, print their checks, draw two figures, and
/// write `Results.json`.
///
/// The searches are random evidence, so no check of this lesson returns an error.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, seed, options)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    explain_steps(&out)?;

    let started = Instant::now();
    let mut searches = Vec::new();
    let [reachable, unreachable] = HYPERVOLUME_TARGETS;
    for hypervolume_target in [None, Some(reachable), Some(unreachable)] {
        let search = ParetoDemoOptions {
            hypervolume_target,
            ..options.clone()
        }
        .search_options()?;
        let bounds = DesignBox::new(array![-2.0, -2.0], array![2.0, 2.0])?;
        let mut objectives =
            |x: ArrayView1<'_, f64>| -> Result<Array1<f64>> { Ok(distance_objectives(x)) };
        let mut residuals = x1_at_least_quarter;
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
        let mut problem = ParetoProblem::new(&mut objectives, &bounds);
        problem.constraints = Some(&mut constraints);
        let result = pareto_search_with_domain(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(seed),
            &search,
            &PopulationFeasibilityOptions::default(),
            None,
        )?;
        let demo = check_archive(result)?;
        say!(out, "{}", archive_line(&demo));
        if let Some(line) = target_line(&demo) {
            say!(out, "{line}");
        }
        searches.push(demo);
    }
    say!(
        out,
        "A finite archive can reach 0.8. The whole front falls short of 0.82."
    );
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    if out.folder().is_some() {
        let default = &searches[0];
        // The final population of the default search, a NaN row for a member without objectives.
        let population = default.result.final_population.as_ref().map(|members| {
            let mut objectives = Array2::from_elem((members.len(), 2), f64::NAN);
            for (mut row, member) in objectives.rows_mut().into_iter().zip(members) {
                if let Some(values) = &member.objectives {
                    row.assign(values);
                }
            }
            objectives
        });
        let archive = pareto_archive_svg(
            &ParetoArchiveData {
                pareto_designs: default.pareto_designs.view(),
                pareto_objectives: default.pareto_objectives.view(),
                final_population_objectives: population.as_ref().map(|matrix| matrix.view()),
                lower_bounds: &[-2.0, -2.0],
                upper_bounds: &[2.0, 2.0],
            },
            &ParetoArchivePlotOptions::default(),
            // The objective and design panels stand side by side: two square panels of half the
            // column width make a 2:1 view as wide as the column.
            &FigureOptions {
                width: PANEL_SIZE[0] / 2,
                height: PANEL_SIZE[0] / 2,
                ..FigureOptions::default()
            },
        )?;
        out.write_svg("pareto_archive.svg", &archive)?;
        out.write_svg("front_check.svg", &front_check_svg(default)?)?;
    }
    // The results file is the last result file. A `--no-save` run builds and checks it and writes nothing.
    out.write_results(
        json!({
            "seed": seed,
            "max_iterations": options.max_iterations,
            "population_size": options.population_size,
            "hypervolume_reference_point": numbers(HYPERVOLUME_REFERENCE_POINT),
            "hypervolume_targets": numbers(HYPERVOLUME_TARGETS),
        }),
        json!({
            "exact_front_hypervolume": number(EXACT_FRONT_HYPERVOLUME),
            "default": search_record(&searches[0]),
            "reachable_target": search_record(&searches[1]),
            "unreachable_target": search_record(&searches[2]),
        }),
    )?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    use designopt_point::population::{ParetoSearchOptions, pareto_search};
    let parents = array![[0.25, 0.], [0.5, 0.], [0.75, 0.], [1., 0.]];
    let mut distances = |x: ArrayView1<'_, f64>| {
        Ok(designopt_examples::pareto_search_demo::distance_objectives(
            x,
        ))
    };
    let first = pareto_search(
        &mut distances,
        &designopt_core::DesignBox::new(array![0.25, -2.], array![1., 2.])?,
        Some(parents.view()),
        &mut rand_chacha::ChaCha8Rng::seed_from_u64(1),
        &ParetoSearchOptions {
            population_size: 4,
            offspring_size: Some(1),
            max_iterations: 1,
            crossover_rate: 1.,
            mutation_rate: 0.,
            ..Default::default()
        },
        None,
    )?;
    let mut x = first.pareto_designs.column(0).to_vec();
    x.sort_by(f64::total_cmp);
    let spans: Vec<_> = x
        .windows(3)
        .map(|w| {
            (w[2].powi(2) - w[0].powi(2)) / (1. - 0.25_f64.powi(2))
                + ((1. - w[0]).powi(2) - (1. - w[2]).powi(2)) / 0.75_f64.powi(2)
        })
        .collect();
    let mut kept = first
        .final_population
        .as_ref()
        .expect("retained survivors")
        .points
        .column(0)
        .to_vec();
    kept.sort_by(f64::total_cmp);
    say!(
        out,
        "Locations {x:.4?}   Interior crowding distances {spans:.4?}   Survivors {kept:.4?}"
    );
    let removed = 1 + spans
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .expect("interior members")
        .0;
    x.remove(removed);
    if x != kept {
        return Err(DesignOptError::Numerical(
            "Expected the most crowded interior member to leave.".into(),
        ));
    }
    Ok(())
}
