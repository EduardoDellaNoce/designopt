//! Minimize an expensive quadratic while a forbidden interval excludes its unconstrained optimum.
//! From `designoptrs`: `cargo run -p designopt-examples --bin bayesian_point_optimization -- --diagnostics`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_examples::{
    LessonOptions,
    bayesian::{BayesianPointOptions, bayesian_point},
};
use designopt_plotting::{PlotOptions, scatter_svg};
use ndarray::{Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Search dimensionless `x` in `[0,1]` for minimum `(x-0.5)^2`, subject to `0.04-(x-0.5)^2 <= 0`.
/// The open interval `(0.3,0.7)` is forbidden. Exact feasible optima are 0.3 and 0.7, with objective 0.04.
/// Two initial observations are infeasible, so the workflow must first seek physical feasibility.
/// Finite Bayesian search returns its best actual feasible observation and does not certify either optimum.
fn main() -> Result<()> {
    let command = LessonOptions::from_env()?;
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
            retain_history: command.diagnostics,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(41),
    )?;
    println!(
        "Termination: {:?}; physical rows {}; fit calls {}; acquisition predictor rows {}; acquisition searches {}",
        result.termination,
        result.physical_rows,
        result.model_fits,
        result.acquisition_rows,
        result.acquisition_searches
    );
    println!("Analytic feasible optimum: objective 0.04 at x=0.3 or x=0.7");
    println!(
        "Covariance likelihood evaluations {}; reduced fitting fallbacks {}",
        result.likelihood_evaluations, result.fitting_fallbacks
    );
    if let Some(incumbent) = result.incumbent() {
        println!(
            "Best actual feasible observation: x={}, objective {:.8}, physical residuals {}",
            incumbent.point, incumbent.objective, incumbent.inequalities
        );
    } else {
        println!("No physically feasible observation was obtained");
    }
    if let Some(history) = &result.history {
        for record in history {
            println!(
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
                println!(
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
    println!(
        "Acquisition maxima are proposals. Only evaluated feasible rows can become the incumbent."
    );
    if command.output_directory.is_some() {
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
        command.write_svg(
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
    Ok(())
}
