//! Minimize an expensive quadratic while a forbidden interval excludes its unconstrained optimum.
//! From `designoptrs`: `cargo run --release -p designopt-examples --bin bayesian_point_optimization -- --diagnostics`.
//!
//! A plain run saves its console lines and `bayesian_observations.svg` in a new run folder below `RESULTS`,
//! then opens the figure index.
//!
//! Options: `--diagnostics` prints the round and fit records. `--no-show` keeps the viewer closed.
//! `--no-save` writes no file. `--output DIRECTORY` creates the run folder below DIRECTORY instead of `RESULTS`.
//! `--acquisition-starts N` sets the positive number of acquisition starts per round. The default is the
//! module default of 100. `--help` lists the options.
//!
//! Cost of the acquisition starts: each round refines every start with a bounded coordinate search on
//! the Gaussian-process predictor. A start predicts at least 19 rows: the start, then at least 18
//! step halvings from 0.25 to 1e-6 with one or two rows each (a poll row that the box clamps back
//! onto the incumbent is not predicted). With two rows per halving, the usual case away from a box
//! face, a start predicts 37 rows, one round with 100 starts about 3,700 rows, and 30 rounds about
//! 111,000 rows. The run prints the actual count.
//! The predicted rows fall in proportion to the start count. Tradeoff: fewer starts can miss the best
//! acquisition peak, so the selected designs, the incumbent, and the work counts can change. The starts
//! come from the same random stream as the initial rows, so a different count also changes that stream.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{
    Capabilities, RunOptions,
    bayesian::{BayesianPointOptions, bayesian_point},
    say,
};
use designopt_plotting::{PlotOptions, scatter_svg};
use ndarray::{Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options `--diagnostics`, `--no-show`, `--no-save`, and `--output DIRECTORY` go to the
/// returned [`RunOptions`]. `--acquisition-starts N` sets the positive acquisition start count.
/// Output: the run options, which have not created a folder yet, and the start count, 100 by default.
/// `--help` or `-h` prints the options and returns `None`, so no run starts.
/// Return an input error for an unknown argument, a missing value, or a start count that is not positive.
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
    let mut starts = BayesianPointOptions::default().acquisition_starts;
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
                    "Minimize an expensive quadratic while a forbidden interval excludes its unconstrained \
                     optimum.\n\n\
                     --acquisition-starts N        Positive number of acquisition starts per round (default 100)"
                )
            );
            return Ok(None);
        }
        if argument == "--acquisition-starts" {
            starts = arguments
                .next()
                .and_then(|value| value.to_str().and_then(|text| text.parse().ok()))
                .filter(|count| *count > 0)
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(
                        "--acquisition-starts requires a positive integer".into(),
                    )
                })?;
        } else {
            return Err(DesignOptError::InvalidInput(format!(
                "unknown argument {argument:?}; use --acquisition-starts N or the run options {}",
                options.accepted_options()
            )));
        }
    }
    Ok(Some((options, starts)))
}

/// Search dimensionless `x` in `[0,1]` for minimum `(x-0.5)^2`, subject to `0.04-(x-0.5)^2 <= 0`.
/// The open interval `(0.3,0.7)` is forbidden. Exact feasible optima are 0.3 and 0.7, with objective 0.04.
/// Two initial observations are infeasible, so the workflow must first seek physical feasibility.
/// Finite Bayesian search returns its best actual feasible observation and does not certify either optimum.
fn main() -> Result<()> {
    // Reading the options creates no folder, so an invalid start count leaves no run folder behind.
    let Some((options, acquisition_starts)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = options.start()?;
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let result = bayesian_point(
        |samples| {
            Ok(Array2::from_shape_fn(
                (samples.nrows(), 2),
                |(row, column)| {
                    let squared = (samples[(row, 0)] - 0.5).powi(2);
                    if column == 0 { squared } else { 0.04 - squared }
                },
            ))
        },
        &domain,
        array![[0.45], [0.55]].view(),
        1,
        &BayesianPointOptions {
            retain_history: out.diagnostics(),
            acquisition_starts,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(41),
    )?;
    say!(
        out,
        "Termination: {:?}; physical rows {}; fit calls {}; acquisition predictor rows {}; acquisition searches {}",
        result.termination,
        result.physical_rows,
        result.model_fits,
        result.acquisition_rows,
        result.acquisition_searches
    );
    say!(
        out,
        "Analytic feasible optimum: objective 0.04 at x=0.3 or x=0.7"
    );
    say!(
        out,
        "Covariance likelihood evaluations {}; reduced fitting fallbacks {}",
        result.likelihood_evaluations,
        result.fitting_fallbacks
    );
    if let Some(incumbent) = result.incumbent() {
        say!(
            out,
            "Best actual feasible observation: x={}, objective {:.8}, physical residuals {}",
            incumbent.point,
            incumbent.objective,
            incumbent.inequalities
        );
    } else {
        say!(out, "No physically feasible observation was obtained");
    }
    if let Some(history) = &result.history {
        for record in history {
            say!(
                out,
                "Observation {}: {:?}; local acquisition converged {}; predictor rows {}",
                record.observation,
                record.acquisition_kind,
                record.search.converged,
                record.search.predictor_rows
            );
        }
    }
    if let Some(fits) = &result.fit_diagnostics {
        for (index, fit) in fits.iter().enumerate() {
            for (output, fitted) in fit.outputs.iter().enumerate() {
                say!(
                    out,
                    "Fit {index}, output {output}: {:?}; likelihood evaluations {}; primary evaluations {:?}; fallback {}; primary failure {:?}",
                    fitted.search_termination,
                    fitted.likelihood_evaluations,
                    fitted.primary_likelihood_evaluations,
                    fitted.used_fallback,
                    fitted.primary_failure
                );
            }
        }
    }
    say!(
        out,
        "Acquisition maxima are proposals. Only evaluated feasible rows can become the incumbent."
    );
    if out.folder().is_some() {
        let points = Array2::from_shape_fn((result.observations.len(), 2), |(row, column)| {
            if column == 0 {
                result.observations[row].point[0]
            } else {
                result.observations[row].objective
            }
        });
        let labels: Vec<bool> = result
            .observations
            .iter()
            .map(|observation| observation.feasible)
            .collect();
        out.write_svg(
            "bayesian_observations.svg",
            &scatter_svg(
                points.view(),
                Some(&labels),
                &PlotOptions {
                    title: "Actual Bayesian-search observations; color shows physical feasibility"
                        .into(),
                    x_label: "x".into(),
                    y_label: "Original objective".into(),
                    ..Default::default()
                },
            )?,
        )?;
    }
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The start count keeps the module default of 100 unless `--acquisition-starts` replaces it,
    /// and the run options pass through to [`RunOptions`].
    ///
    /// Regression: a smaller example count reduced the acquisition search without a visible switch,
    /// a zero count reached the Bayesian search, or the lesson parser rejected the run options
    /// (`--no-save`, which qualification passes to every lesson, or `--no-show`).
    #[test]
    fn acquisition_start_switch_keeps_the_module_default_and_rejects_zero() {
        let words =
            |text: &str| -> Vec<OsString> { text.split_whitespace().map(OsString::from).collect() };
        let (options, starts) = parse_arguments(words("--diagnostics --no-show --no-save"))
            .unwrap()
            .unwrap();
        assert!(options.diagnostics && !options.show);
        assert_eq!(options.results_folder, None);
        assert_eq!(starts, 100);
        assert_eq!(
            parse_arguments(words("--acquisition-starts 20"))
                .unwrap()
                .unwrap()
                .1,
            20
        );
        assert!(parse_arguments(words("--acquisition-starts 0")).is_err());
        assert!(parse_arguments(words("--acquisition-starts")).is_err());
    }
}
