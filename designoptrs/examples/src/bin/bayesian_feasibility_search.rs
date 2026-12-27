//! Find a feasible minimum by Bayesian optimization with a modeled probability of feasibility.
//! From `designoptrs`: `cargo run --release -p designopt-examples --bin bayesian_feasibility_search -- --diagnostics`.
//!
//! Problem: minimize `f(x) = (x - 0.5)^2` on `[0, 1]` subject to `c(x) = 0.04 - (x - 0.5)^2 <= 0`. The constraint
//! forbids the open interval `(0.3, 0.7)`, so the feasible set is `[0, 0.3]` and `[0.7, 1]`. The exact feasible
//! optima are `x = 0.3` and `x = 0.7` with the objective `0.04`. The search starts from the two supplied designs
//! `0.45` and `0.55`; both lie in the forbidden interval (`c = 0.0375`), and `initial_evaluations = 2` adds no other
//! initial row.
//!
//! Method: the library solver [`designopt_point::bayesian::bayesian_optimization`] with
//! `BayesianOptions::modeled_feasibility`, the constraint tolerance 0, and the seed 41 (`ChaCha8Rng`). Each iteration
//! fits one Gaussian process to the objective and one to the constraint residual. The acquisition search has no
//! constraint and makes no constraint query. It maximizes a score of the two models:
//!
//! - Without a feasible observation, the score is the probability of feasibility `PF(x)`, so the first iteration seeks
//!   feasibility (`acquisition_kind` `feasibility`).
//! - With a feasible observation, the score is the expected improvement over the best feasible objective times `PF(x)`
//!   (`feasibility_weighted`), the expected feasible improvement.
//!
//! Compare the measurements with the predicted feasibility scores in the progress frames.
//! The acquisition panels show the model before measurement. The upper panels show the refit.
//! Try `--trial-batch-size 10`. Fewer starts cost less work and can miss the highest score.
//! Use `--diagnostics` for the individual search counts. Use `--no-show` to skip the viewer.
//!
//! Theory. `PF(x) = Phi((t - mu(x)) / sigma(x))` for the tolerance `t`, the latent mean `mu` and deviation `sigma` of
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

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;

use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_examples::{RunOptions, run_results, say};
use designopt_plotting::style::{BAD_COLOR, GOOD_COLOR, MarkerShape, NEUTRAL_COLOR};
use designopt_plotting::{
    AxesOptions, FigureOptions, OverlayGeometry, OverlayLayer, OverlayOptions, overlay_svg,
};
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
    let mut options = RunOptions::optimization(env!("CARGO_BIN_NAME"), true);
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
        retain_trial_points: true,
        retain_surrogates: true,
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

    explain_steps(&out, &result)?;

    report_search(&out, &result, &bounds, &options)?;
    out.finish()
}

fn report_search(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::bayesian::BayesianOptimizationResult,
    bounds: &DesignBox,
    options: &BayesianOptions,
) -> Result<()> {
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
    if let Some(row) = best
        && (result.feasible != Some(true)
            || result.objective_value != Some(result.evaluated_objectives[row])
            || result.evaluated_objectives[row] < 0.04 - 1e-12
            || constraint(result.point.view()) > 0.
            || objective(result.point.view()) != result.evaluated_objectives[row])
    {
        return Err(DesignOptError::Numerical(
            "Expected the best measured feasible cost.".into(),
        ));
    }

    if out.folder().is_some() {
        use designopt_examples::bayesian_progress::{
            BayesianProgressOptions, ObjectiveCurve, bayesian_history, bayesian_progress_1d,
        };
        let path = designopt_examples::gradient_views::recorded_path(
            result.initial_point.view(),
            result.initial_objective_value,
            result
                .history
                .iter()
                .map(|r| (r.iteration, r.point.view(), r.objective_value)),
        );
        // A low objective in the forbidden interval cannot be the feasible minimum.
        let records = path
            .points
            .rows()
            .into_iter()
            .enumerate()
            .map(|(path_row, x)| {
                let row = result
                    .evaluated_points
                    .rows()
                    .into_iter()
                    .position(|measured| measured == x)
                    .ok_or_else(|| {
                        DesignOptError::Numerical("The incumbent needs a measured residual.".into())
                    })?;
                Ok(designopt_plotting::ConstraintRecord {
                    path_row,
                    violation: residual[row].max(0.),
                    feasible: feasible[row],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let replay = designopt_examples::progress_views::ConstraintReplay {
            path: path.points,
            iterations: std::iter::once(0)
                .chain(result.history.iter().map(|r| r.iteration))
                .collect(),
            objective: path
                .objective_values
                .iter()
                .map(|v| v.unwrap_or(f64::NAN))
                .collect(),
            records,
            tolerance: options.constraint_tolerance,
        };
        let limits = designopt_point::PointBounds::new(array![0.], array![1.])?;
        designopt_examples::gradient_views::show_constraint_replay(
            out,
            "Bayesian feasibility search",
            &replay,
            &limits,
            objective,
            |x| ConstraintResiduals::new(array![constraint(x)], array![]),
        )?;
        let figure = designopt_plotting::FigureOptions {
            width: 640,
            height: 389,
            ..Default::default()
        };
        let history = designopt_plotting::bayesian_history_svg(
            &bayesian_history(result),
            &Default::default(),
            &figure,
        )?;
        out.write_svg("history.svg", &history)?;
        // Read the saved models. Drawing these curves requires no new objective measurement.
        let frames = bayesian_progress_1d(
            result,
            bounds,
            None,
            &mut designopt_point::bayesian::AcquisitionFunction::ExpectedImprovement,
            &BayesianProgressOptions {
                objective_curve: ObjectiveCurve::Omit,
                ..Default::default()
            },
            &figure,
        )?;
        out.write_replay("model", frames.len(), 0, |k| Ok(frames[k].plot.clone()))?;

        show_observations(out, result, &feasible)?;
        let settings = json!({
            "trial_batch_size": options.trial_batch_size,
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
    Ok(())
}

fn show_observations(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::bayesian::BayesianOptimizationResult,
    feasible: &[bool],
) -> Result<()> {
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
            &FigureOptions {
                title: "Bayesian-search observations; color shows feasibility".into(),
                ..FigureOptions::default()
            },
            &AxesOptions {
                x_label: "x".into(),
                y_label: "Objective".into(),
                ..AxesOptions::default()
            },
        )?,
    )?;
    Ok(())
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::bayesian::BayesianOptimizationResult,
) -> Result<()> {
    let first = result
        .history
        .first()
        .ok_or_else(|| DesignOptError::Numerical("Missing first acquisition.".into()))?;
    let model = first
        .previous_feasibility_model
        .as_ref()
        .ok_or_else(|| DesignOptError::Numerical("Missing constraint model.".into()))?;
    let prediction = model.inequality_models[0].predict(
        first.candidate_points.view(),
        designopt_point::bayesian::UncertaintyKind::Latent,
    )?;
    let mut best = 0;
    for (i, &score) in first.predicted_improvement.iter().enumerate() {
        let mean = prediction.mean()[i];
        let deviation = prediction.standard_deviation()[i];
        let probability = if deviation > 0. {
            designopt_surrogate::normal_cdf(-mean / deviation)
        } else {
            f64::from(mean <= 0.)
        };
        if (probability - score).abs() > 1e-10 {
            return Err(DesignOptError::Numerical(
                "Expected feasibility alone to set the first scores.".into(),
            ));
        }
        if score > first.predicted_improvement[best] {
            best = i;
        }
    }
    if first.candidate_points.row(best) != first.evaluated_points.row(0) {
        return Err(DesignOptError::Numerical(
            "The first trial must have the largest feasibility score.".into(),
        ));
    }
    say!(
        out,
        "First predicted probability {}   tested x = {:.6}   measured residual {:.6}",
        first.predicted_improvement[best],
        first.evaluated_points[[0, 0]],
        constraint(first.evaluated_points.row(0))
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The start count defaults to 100, `--trial-batch-size` sets it and rejects 0, and run options pass through.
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
