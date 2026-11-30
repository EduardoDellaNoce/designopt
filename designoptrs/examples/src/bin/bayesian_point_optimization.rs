//! Find a feasible minimum by Bayesian optimization with a modeled probability of feasibility.
//! From `designoptrs`: `cargo run --release -p designopt-examples --bin bayesian_point_optimization -- --diagnostics`.
//!
//! Problem: minimize `f(x) = (x - 0.5)^2` on `[0, 1]` subject to `c(x) = 0.04 - (x - 0.5)^2 <= 0`. The constraint
//! forbids the open interval `(0.3, 0.7)`, so the feasible set is `[0, 0.3]` and `[0.7, 1]`. The exact feasible
//! optima are `x = 0.3` and `x = 0.7` with the objective `0.04`. The search starts from the two supplied designs
//! `0.45` and `0.55`; both lie in the forbidden interval (`c = 0.0375`), and `initial_evaluations = 2` adds no other
//! initial row.
//!
//! Method: the library solver `designopt_point::bayesian::bayesian_optimization` with
//! `BayesianOptions::modeled_feasibility`, the constraint tolerance 0, and the seed 41 (`ChaCha8Rng`). Each iteration
//! fits one Gaussian process to the objective and one to the constraint residual. The acquisition search has no
//! constraint and makes no constraint query. It maximizes a score of the two models:
//!
//! - Without a feasible observation, the score is the probability of feasibility `PF(x)`, so the first iteration seeks
//!   feasibility (`acquisition_kind` `feasibility`).
//! - With a feasible observation, the score is the expected improvement over the best feasible objective times `PF(x)`
//!   (`feasibility_weighted`), the expected feasible improvement.
//!
//! A plain run prints the status, the evaluation counts, the model fits, the acquisition rows, and the iteration count.
//! Then it prints the analytic optimum and the best feasible observation with its residual. It saves its console
//! lines, `bayesian_observations.svg` (the observations, colored by feasibility, and the analytic optima), and
//! `Results.json` in a new run folder below `RESULTS`, then opens the figure index.
//!
//! Options: `--diagnostics` keeps the optimizer outputs of every iteration and prints one line per iteration: the
//! score kind, the largest probability of feasibility among the candidates, and how many acquisition searches
//! converged. `--no-show` keeps the viewer closed. `--no-save` writes no file. `--output DIRECTORY` creates the run
//! folder below DIRECTORY instead of `RESULTS`. `--trial-batch-size N` sets the positive number of acquisition starts
//! per iteration (default 100, the library default); a smaller number runs faster and searches the score less
//! thoroughly. `--help` lists the options.
//!
//! Cost of the acquisition starts: each start runs one native sequential quadratic programming search of the score
//! with central-difference derivatives, so the acquisition rows (`acquisition_rows`) grow in proportion to the start
//! count. The run prints the actual count. Tradeoff: fewer starts can miss the best score peak, so the selected
//! designs, the incumbent, and the work counts can change. The starts come from the random stream of the run, so a
//! different count also changes that stream.
//!
//! Theory: `PF(x) = Phi((t - mu(x)) / sigma(x))` for the tolerance `t`, the latent mean `mu` and deviation `sigma` of
//! the constraint model, and the standard normal distribution function `Phi`. The score rewards designs that are
//! likely feasible and likely better, and it needs no feasible region in the search. The probability guides the
//! search only: an actual evaluation decides feasibility, so only evaluated feasible rows can become the incumbent.
//! The two models are assumed independent.
//!
//! The two initial residuals are equal, so the first constraint model is flat with a tiny latent deviation: its
//! probability of feasibility underflows to zero on the whole interval, every score of the first iteration is zero,
//! and the search evaluates its first trial start. In the native run with the seed 41 that start (`x` near 0.575) is
//! infeasible too, so every observed residual is still positive and the second iteration also prints `largest PF 0`
//! and evaluates its first trial start, which is feasible (`x` near 0.086). Once the observations hold feasible and
//! infeasible residuals, the constraint model separates the two regions, and the later iterations weight the
//! expected improvement by a probability near one outside the forbidden interval (`largest PF 1` with
//! `--diagnostics`). The run ends near the optimum `x = 0.3` (objective about 0.0402).
//! DesignOptPy teaches the same lesson in `examples/simple_examples/bayesian_feasibility_search.py`; the native random
//! stream differs from the NumPy stream, so the numbers differ between the two lessons.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;

use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_examples::{Capabilities, RunOptions, run_results, say};
use designopt_plotting::style::{BAD_COLOR, GOOD_COLOR, MarkerShape, NEUTRAL_COLOR};
use designopt_plotting::{OverlayGeometry, OverlayLayer, OverlayOptions, PlotOptions, overlay_svg};
use designopt_point::bayesian::{BayesianOptions, bayesian_optimization};
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::population::PopulationProblem;
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Seed of the random generator of the trial starts.
const SEED: u64 = 41;
/// Acquisition iterations of the lesson (the solver default).
const MAX_ITERATIONS: usize = 30;
/// The exact feasible optima as `[x, objective]` pairs.
const ANALYTIC_OPTIMA: [[f64; 2]; 2] = [[0.3, 0.04], [0.7, 0.04]];
/// Marker size of the observations, in pixels.
const OBSERVATION_SIZE: f64 = 7.0;

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options `--diagnostics`, `--no-show`, `--no-save`, and `--output DIRECTORY` go to the
/// returned [`RunOptions`]. `--trial-batch-size N` sets the positive number of acquisition starts
/// per iteration. Output: the run options, which have not created a folder yet, and the start count,
/// 100 (the library default) by default. `--help` or `-h` prints the options and returns `None`, so
/// no run starts. Return an input error for an unknown argument, a missing value, or a start count
/// that is not positive.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, usize)>> {
    let mut options = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
    );
    let mut trial_batch_size = BayesianOptions::default().trial_batch_size;
    let mut arguments = arguments.into_iter();
    while let Some(argument) = arguments.next() {
        if options.accept(&argument, &mut arguments)? {
            continue;
        }
        if argument == "--help" || argument == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!(
                "{}",
                options.help_text(
                    "Find a feasible minimum by Bayesian optimization with a modeled probability of \
                     feasibility.\n\n\
                     --trial-batch-size N          Positive number of acquisition starts per iteration (default 100)"
                )
            );
            return Ok(None);
        }
        if argument == "--trial-batch-size" {
            trial_batch_size = arguments
                .next()
                .and_then(|value| value.to_str().and_then(|text| text.parse().ok()))
                .filter(|count| *count > 0)
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(
                        "--trial-batch-size requires a positive integer".into(),
                    )
                })?;
        } else {
            return Err(DesignOptError::InvalidInput(format!(
                "unknown argument {argument:?}; use --trial-batch-size N or the run options {}",
                options.accepted_options()
            )));
        }
    }
    Ok(Some((options, trial_batch_size)))
}

/// Return the objective `(x - 0.5)^2` of one design.
fn objective(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 0.5).powi(2)
}

/// Return the inequality residual `0.04 - (x - 0.5)^2` of one design; a residual at or below zero
/// is feasible.
fn constraint(x: ArrayView1<'_, f64>) -> f64 {
    0.04 - (x[0] - 0.5).powi(2)
}

/// Search `x` in `[0, 1]` for the minimum of `(x - 0.5)^2` subject to `0.04 - (x - 0.5)^2 <= 0`.
///
/// The open interval `(0.3, 0.7)` is forbidden; the exact feasible optima are 0.3 and 0.7 with the
/// objective 0.04. Both initial designs are infeasible, so the first iteration seeks feasibility. A
/// finite Bayesian search returns its best evaluated feasible observation and certifies neither optimum.
fn main() -> Result<()> {
    // Reading the options creates no folder, so an invalid start count leaves no run folder behind.
    let Some((run, trial_batch_size)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let options = BayesianOptions {
        modeled_feasibility: true,
        constraint_tolerance: Some(0.0),
        initial_evaluations: 2,
        trial_batch_size,
        max_iterations: MAX_ITERATIONS,
        // Every record stays, so `acquisition_kinds` lists every iteration; the optimizer outputs that
        // the per-iteration lines read stay only with `--diagnostics`.
        retain_trial_points: out.diagnostics(),
        ..BayesianOptions::default()
    };
    say!(
        out,
        "Bayesian search with modeled feasibility, {trial_batch_size} acquisition starts per iteration, up to {MAX_ITERATIONS} iterations..."
    );
    let mut evaluate = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(objective(x)) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![constraint(x)], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let mut problem = PopulationProblem::new(&mut evaluate, &bounds);
    problem.constraints = Some(&mut constraints);
    let result = bayesian_optimization(
        &mut problem,
        Some(array![[0.45], [0.55]].view()),
        &mut ChaCha8Rng::seed_from_u64(SEED),
        &options,
    )?;
    let residual: Vec<f64> = result
        .evaluated_constraints
        .iter()
        .map(|record| record.inequality[0])
        .collect();
    let feasible: Vec<bool> = residual.iter().map(|value| *value <= 0.0).collect();
    say!(out, "Status: {}", result.status.as_str());
    say!(
        out,
        "Evaluations: {} objective rows, {} constraint rows",
        result.counts.objective,
        result.counts.constraints
    );
    say!(
        out,
        "Model fits: {}; acquisition rows: {}; iterations: {}",
        result.model_fits,
        result.acquisition_rows,
        result.n_iterations
    );
    say!(
        out,
        "Analytic feasible optimum: objective 0.04 at x=0.3 or x=0.7"
    );
    // The best feasible observation: the lowest objective among the feasible rows, the first on a tie.
    let best = (0..feasible.len())
        .filter(|&row| feasible[row])
        .reduce(|best, row| {
            if result.evaluated_objectives[row] < result.evaluated_objectives[best] {
                row
            } else {
                best
            }
        });
    let best_feasible = match best {
        Some(row) => {
            let (x, value) = (
                result.evaluated_points[[row, 0]],
                result.evaluated_objectives[row],
            );
            say!(
                out,
                "Best feasible observation: x={}, objective {}, residual {}",
                format_general(x, 6),
                format_general(value, 6),
                format_general(residual[row], 3)
            );
            json!({
                "x": run_results::number(x),
                "objective": run_results::number(value),
                "residual": run_results::number(residual[row]),
            })
        }
        None => {
            say!(out, "No feasible observation was obtained");
            run_results::unavailable()
        }
    };
    if out.diagnostics() {
        for record in &result.history {
            let largest =
                record
                    .predicted_feasibility
                    .as_ref()
                    .map_or_else(String::new, |values| {
                        let top = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        format!(", largest PF {}", format_general(top, 3))
                    });
            let outputs = &record.acquisition_optimizer_outputs;
            let converged = outputs
                .iter()
                .filter(|output| output.converged == Some(true))
                .count();
            say!(
                out,
                "  Iteration {}: {}{largest}, {converged} of {} acquisition searches converged",
                record.iteration,
                record.acquisition_kind.as_str(),
                outputs.len()
            );
        }
    }
    say!(
        out,
        "Acquisition maxima are proposals. Only evaluated feasible rows can become the incumbent."
    );
    if out.folder().is_some() {
        let points = |keep: bool| -> Vec<[f64; 2]> {
            (0..feasible.len())
                .filter(|&row| feasible[row] == keep)
                .map(|row| {
                    [
                        result.evaluated_points[[row, 0]],
                        result.evaluated_objectives[row],
                    ]
                })
                .collect()
        };
        let markers = |label: &str, color, shape, size, points| OverlayLayer {
            label: label.into(),
            color,
            geometry: OverlayGeometry::Markers {
                points,
                shape,
                size,
            },
        };
        let layers = [
            markers(
                "Feasible observations",
                GOOD_COLOR,
                MarkerShape::Circle,
                OBSERVATION_SIZE,
                points(true),
            ),
            markers(
                "Infeasible observations",
                BAD_COLOR,
                MarkerShape::Cross,
                OBSERVATION_SIZE,
                points(false),
            ),
            // The analytic optima are plus signs of about twice the observation size.
            markers(
                "Analytic feasible optima",
                NEUTRAL_COLOR,
                MarkerShape::Plus,
                2.0 * OBSERVATION_SIZE,
                ANALYTIC_OPTIMA.to_vec(),
            ),
        ];
        out.write_svg(
            "bayesian_observations.svg",
            &overlay_svg(
                &layers,
                &OverlayOptions::default(),
                &PlotOptions {
                    title: "Bayesian-search observations; color shows feasibility".into(),
                    x_label: "x".into(),
                    y_label: "Objective".into(),
                    ..Default::default()
                },
            )?,
        )?;
        let settings = json!({
            "trial_batch_size": trial_batch_size,
            "initial_evaluations": options.initial_evaluations,
            "max_iterations": options.max_iterations,
            "constraint_tolerance": run_results::optional_number(options.constraint_tolerance),
            "seed": SEED,
        });
        let results = json!({
            "status": result.status.as_str(),
            "n_iterations": result.n_iterations,
            "model_fits": result.model_fits,
            "acquisition_rows": result.acquisition_rows,
            "best_feasible": best_feasible,
            "observations": {
                "x": run_results::numbers(result.evaluated_points.column(0).iter().copied()),
                "objective": run_results::numbers(result.evaluated_objectives.iter().copied()),
                "residual": run_results::numbers(residual.iter().copied()),
                "feasible": feasible.iter().map(|value| Value::Bool(*value)).collect::<Vec<_>>(),
            },
            "acquisition_kinds": result
                .history
                .iter()
                .map(|record| Value::from(record.acquisition_kind.as_str()))
                .collect::<Vec<_>>(),
        });
        out.write_results(settings, results)?;
    }
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The start count keeps the library default of 100 unless `--trial-batch-size` replaces it, and
    /// the run options pass through to [`RunOptions`].
    ///
    /// Regression: a smaller lesson count reduced the acquisition search without a visible switch, a
    /// zero count reached the Bayesian search, the removed `--acquisition-starts` is still accepted,
    /// or the lesson parser rejected the run options (`--no-save`, which qualification passes to every
    /// lesson, or `--no-show`).
    #[test]
    fn trial_batch_size_switch_keeps_the_library_default_and_rejects_zero() {
        let words =
            |text: &str| -> Vec<OsString> { text.split_whitespace().map(OsString::from).collect() };
        let (options, starts) = parse_arguments(words("--diagnostics --no-show --no-save"))
            .unwrap()
            .unwrap();
        assert!(options.diagnostics && !options.show);
        assert_eq!(options.results_folder, None);
        assert_eq!(starts, 100);
        assert_eq!(
            parse_arguments(words("--trial-batch-size 20"))
                .unwrap()
                .unwrap()
                .1,
            20
        );
        assert!(parse_arguments(words("--trial-batch-size 0")).is_err());
        assert!(parse_arguments(words("--trial-batch-size")).is_err());
        assert!(parse_arguments(words("--acquisition-starts 20")).is_err());
    }
}
