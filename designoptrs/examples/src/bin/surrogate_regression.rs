//! Fit two native response models and validate them at points excluded from training.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_regression -- --diagnostics`.
//! A plain run saves its console lines and `surrogate_validation.svg` in a new run folder below `RESULTS`,
//! then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//! `--diagnostics` also prints the fit diagnostics of both models. `--help` lists the options.
//!
//! Problem: approximate the cubic spring force `F = 1000 x + 10000 x^3` (newtons, `x` in metres) on
//! displacements from -0.1 to 0.1. The spring law is a teaching model without hysteresis or rate effects.
//! Nine training displacements lie on the grid `-0.1, -0.075, ..., 0.1`. Eight validation displacements lie at
//! the midpoints between them, so no validation point was used in training.
//!
//! Models: a degree-three polynomial contains the exact spring law, so least squares recovers it up to
//! rounding. A Gaussian process fits a smooth covariance model; its uncertainty depends on the kernel and
//! noise assumptions. A constant equal to the mean training force is the baseline.
//!
//! Output: the root-mean-square validation error in newtons of each model, and whether each model reports a
//! prediction uncertainty. A predictive standard deviation describes the fitted model; it does not certify
//! the physical prediction error. The figure compares the Gaussian-process predictions with the true forces:
//! the left panel against the identity line, the right panel as residuals on their own force scale, where
//! the ±1 standard deviation bars are long enough to read.
//!
//! Read tutorials 01 and 02 first. Tutorial 03 continues with surrogate models: it trains a surrogate of a
//! three-variable distance by two-stage active learning and checks its labels.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{FigureColumn, FigureShape, figure_size};
use designopt_plotting::{AxesOptions, FigureOptions, surrogate_validation_svg};
use designopt_surrogate::{
    GaussianProcessOptions, GaussianProcessSurrogate, PolynomialOptions, PolynomialSurrogate,
    PredictionModel, TrainableModel, regression_metrics,
};
use ndarray::Array2;

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Fit two native response models and validate them at points excluded from training.";

/// Fit both models to the spring force of the file header and print their validation errors.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let training = Array2::from_shape_fn((9, 1), |(row, _)| -0.1 + row as f64 * 0.025);
    let force = training.mapv(|x| 1000.0 * x + 10000.0 * x.powi(3));
    let validation = Array2::from_shape_fn((8, 1), |(row, _)| -0.0875 + row as f64 * 0.025);
    let truth = validation.mapv(|x| 1000.0 * x + 10000.0 * x.powi(3));

    // Model 1: the degree-three polynomial, which contains the exact spring law.
    let mut polynomial = PolynomialSurrogate::new(PolynomialOptions {
        degree: 3,
        ..Default::default()
    });
    polynomial.fit(training.view(), force.view())?;
    let polynomial_prediction = polynomial.predict(validation.view())?;
    let polynomial_metrics = regression_metrics(
        truth.view(),
        polynomial_prediction.mean.view(),
        None,
        polynomial.n_predictors(),
    )?;

    // Model 2: the Gaussian process with its default kernel search.
    let mut gaussian = GaussianProcessSurrogate::new(GaussianProcessOptions {
        retain_history: out.diagnostics(),
        ..Default::default()
    });
    gaussian.fit(training.view(), force.view())?;
    let gaussian_prediction = gaussian.predict(validation.view())?;
    let gaussian_metrics =
        regression_metrics(truth.view(), gaussian_prediction.mean.view(), None, None)?;
    let mean_force = force.sum() / force.len() as f64;
    let baseline = Array2::from_elem(truth.dim(), mean_force);
    let baseline_metrics = regression_metrics(truth.view(), baseline.view(), None, None)?;
    say!(
        out,
        "Independent midpoint validation: {} rows",
        validation.nrows()
    );
    say!(
        out,
        "Root-mean-square error [N]: polynomial {:.8e}; Gaussian process {:.8e}; constant mean {:.8e}",
        polynomial_metrics.rmse[0],
        gaussian_metrics.rmse[0],
        baseline_metrics.rmse[0]
    );
    say!(
        out,
        "Polynomial uncertainty available: {}",
        polynomial_prediction.standard_deviation.is_some()
    );
    say!(
        out,
        "Gaussian uncertainty available: {}",
        gaussian_prediction.standard_deviation.is_some()
    );
    say!(
        out,
        "A predictive deviation describes the fitted model. It does not certify physical prediction error."
    );
    if out.diagnostics() {
        say!(out, "Polynomial fit: {:?}", polynomial.diagnostics);
        say!(out, "Gaussian fit: {:?}", gaussian.diagnostics);
    }
    if out.folder().is_some() {
        let observed = truth.column(0).to_vec();
        let predicted = gaussian_prediction.mean.column(0).to_vec();
        let deviation = gaussian_prediction
            .standard_deviation
            .as_ref()
            .map(|values| values.column(0).to_vec());
        // Two square panels of single-column width side by side, with the statistics once below
        // them: the predictions span ±100 N, so their intervals show on the residual view only.
        // The composed figure has the full-column width, so it takes the full-column text sizes.
        let [width, height] = figure_size(FigureShape::Square, FigureColumn::Single);
        let panel = |title: &str| FigureOptions {
            title: title.into(),
            width,
            height,
            ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        };
        // The accessible description states the result: the error, the bias, and the share of
        // observations inside one predictive standard deviation.
        let residuals: Vec<f64> = predicted
            .iter()
            .zip(&observed)
            .map(|(p, o)| p - o)
            .collect();
        let bias = residuals.iter().sum::<f64>() / residuals.len() as f64;
        let mut description = format!(
            "The Gaussian process predicts {} validation forces with a root-mean-square error of {:.3e} N \
             and a mean residual of {bias:.3e} N",
            observed.len(),
            gaussian_metrics.rmse[0]
        );
        if let Some(deviation) = &deviation {
            let within = residuals
                .iter()
                .zip(deviation)
                .filter(|(residual, deviation)| residual.abs() <= **deviation)
                .count();
            description.push_str(&format!(
                "; {within} of {} residuals lie within one predictive standard deviation (68 % if calibrated and Gaussian)",
                residuals.len()
            ));
        }
        description.push('.');
        out.write_svg(
            "surrogate_validation.svg",
            &surrogate_validation_svg(
                &observed,
                &predicted,
                deviation.as_deref(),
                "Gaussian-process validation on a cubic spring",
                [
                    &panel("Prediction against observation"),
                    &panel("Residual against observation"),
                ],
                [
                    &AxesOptions {
                        x_label: "observed force (N)".into(),
                        y_label: "predicted force (N)".into(),
                        ..AxesOptions::default()
                    },
                    &AxesOptions {
                        x_label: "observed force (N)".into(),
                        y_label: "residual (N)".into(),
                        ..AxesOptions::default()
                    },
                ],
            )?
            .with_description("", &description)?,
        )?;
    }
    out.finish()
}
