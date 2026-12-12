//! Cross-validate an affine model of noisy data and draw the data, fold, and section views.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_cross_validation_plots`.
//!
//! Problem: the lesson draws 100 Latin hypercube designs in the box with the lower bounds `[10, 20, 30]` and the upper
//! bounds `[20, 30, 40]`. A Latin hypercube divides each variable range into 100 equal intervals and places one
//! coordinate in each interval. Two affine responses with uniform noise follow:
//! `f_1 = 100 + 1 x_1 + 2 x_2 + 3 x_3 + 10 (u_1 - 0.5)` and `f_2 = 200 + 4 x_1 + 5 x_2 + 6 x_3 + 20 (u_2 - 0.5)`, with
//! `u_1` and `u_2` uniform on `[0, 1)`. The noise is therefore uniform on `[-5, 5]` for `f_1` and on `[-10, 10]` for
//! `f_2`. An affine response is a weighted sum of the design coordinates plus a constant.
//!
//! Model: `cross_validate` fits an affine `LinearSurrogate` in five-fold cross-validation with shuffled folds, and then
//! refits it on all rows. Cross-validation holds out one fold at a time: the model of a fold is fitted without the
//! fold's rows and predicts them. These held-out predictions compare the model with observations that its fit did not
//! see, so they estimate its performance on unseen observations.
//!
//! Expected magnitudes: the share of the response variance that the model can explain is the R-squared value. For `f_1`
//! the signal variance is `(1 + 4 + 9) * 100 / 12 = 116.7` and the noise variance `100 / 12 = 8.3`, so R-squared is
//! about 0.93; for `f_2` the values are 641.7 and 33.3, so R-squared is about 0.95. The slope standard error is about
//! 0.1 for `f_1` and 0.2 for `f_2`. The intercept is poorly determined: the designs lie far from the origin, so a small
//! slope change moves the intercept a lot. The lesson prints the fitted intercepts but does not compare them with the
//! true values.
//!
//! A plain run records its console lines and three figures in a new run folder below `RESULTS`, then opens the figure
//! index. Each figure comes from the library plotter with its defaults; the column names carry subscripts, as in the
//! Python figures:
//!
//! - `data_scatter_designs.svg` and `data_scatter_measures.svg`: the data as two scatter matrices, each narrow enough
//!   for a report page. The first draws each pair of the design variables `x1, x2, x3` once, with a histogram of each
//!   variable on the diagonal. The second draws each measure `f1, f2` against each design variable (6 panels): the
//!   pairs that the model learns. A full matrix of all five columns (`MatrixPairs::Full`) suits a screen. A scatter
//!   matrix shows associations, not causes.
//! - `cross_validation_predictions.svg`: one panel per measure and fold (10 panels, one row per measure and one column
//!   per fold, in compact 197-pixel panels). A panel plots the observed values of the fold's held-out rows against
//!   their held-out predictions, with the identity line. Its title holds the fold's R-squared and root-mean-square
//!   error (RMSE).
//! - `model_sections.svg`: one panel per measure and design variable. A section varies one design variable over its
//!   training range while the others stay at their training means, and draws the predicted measure. A section does not
//!   show interactions away from that point. The linear model reports no prediction uncertainty, so no band is drawn.
//!
//! Add `--no-show` to keep the viewer closed, or `--no-save` to write no file. `--help` lists the options.
//! The lesson uses seed 4 of a `ChaCha8Rng` for the data and seed 4 for the fold shuffle. Change a seed to see how much
//! the fitted values and the fold metrics vary.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result, sample_latin_hypercube};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::{
    AxesOptions, CrossValidationData, CrossValidationPanels, CrossValidationPlotOptions,
    FigureOptions, MatrixLayout, MatrixPairs, RegressionMetricsView, SectionPlotOptions,
    SectionPrediction, cross_validation_svg, scatter_matrix_svg, surrogate_sections_svg,
};
use designopt_surrogate::{
    CrossValidationOptions, LinearOptions, LinearSurrogate, PredictionModel, RegressionMetrics,
    SurrogateModel, UncertaintyKind, cross_validate,
};
use ndarray::{Array2, ArrayView2, Axis, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Number of designs.
const NUMBER_SAMPLES: usize = 100;

/// Number of points of each section line. It changes the plot resolution, not the fit.
const INTERPOLATION_POINTS: usize = 100;

/// Number of shuffled folds.
const NUMBER_FOLDS: usize = 5;

/// Width of the uniform noise interval of each measure: `[-5, 5]` and `[-10, 10]`.
const NOISE_WIDTHS: [f64; 2] = [10.0, 20.0];

/// Return the true affine coefficients: row 0 the intercepts, rows 1 to 3 the slopes of `x_1` to `x_3`; one column per
/// measure.
fn true_coefficients() -> Array2<f64> {
    array![[100.0, 200.0], [1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
}

/// Return `value` with three decimals, or `unavailable` for a fold without metrics.
fn decimals(value: Option<f64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| format!("{value:.3}"))
}

/// View the two metrics that the cross-validation figure displays.
fn metrics_view(metrics: &RegressionMetrics) -> RegressionMetricsView<'_> {
    RegressionMetricsView {
        r_squared: metrics.r_squared.view(),
        rmse: metrics.rmse.view(),
    }
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Cross-validate an affine model of noisy data and draw the data, fold, and section views.";

/// Generate the noisy affine data, cross-validate a linear model, print the tables, and draw the three views.
///
/// Reference result: every fitted slope lies within about 1 of its true value (the slope standard errors are about 0.1
/// for `f1` and 0.2 for `f2`). The binary returns a numerical error when a slope error exceeds 1.0. The intercepts are
/// not checked, and the fold metrics are estimates for unseen designs inside the box only.
fn main() -> Result<()> {
    let Some(mut run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    // Show INFO records, so the cross-validation fold records appear in the console.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let true_coefficients = true_coefficients();
    let design_box = DesignBox::new(array![10.0, 20.0, 30.0], array![20.0, 30.0, 40.0])?;
    let designs = sample_latin_hypercube(&design_box, NUMBER_SAMPLES, &mut rng)?;
    // The noise is drawn after the designs, row by row.
    let noise = Array2::from_shape_fn((NUMBER_SAMPLES, 2), |(_, column)| {
        NOISE_WIDTHS[column] * (rng.random::<f64>() - 0.5)
    });
    let slopes = true_coefficients.slice_axis(Axis(0), (1..4).into());
    let measures = designs.dot(&slopes) + true_coefficients.row(0) + &noise;
    say!(
        out,
        "Data: {NUMBER_SAMPLES} Latin hypercube designs in [10, 20] x [20, 30] x [30, 40]; \
         f1 = 100 + 1 x1 + 2 x2 + 3 x3 + noise on [-5, 5], f2 = 200 + 4 x1 + 5 x2 + 6 x3 + noise on [-10, 10]."
    );

    // Five shuffled folds; every row is predicted once by the model of the fold that held it out. Then the model is
    // refitted on all rows.
    let result = cross_validate(
        || LinearSurrogate::new(LinearOptions::default()),
        designs.view(),
        measures.view(),
        &CrossValidationOptions {
            folds: NUMBER_FOLDS,
            seed: 4,
            ..Default::default()
        },
    )?;
    say!(out, "Held-out metrics of each fold:");
    say!(
        out,
        "  {:>4}  {:>4}  {:>8}  {:>7}  {:>8}  {:>7}",
        "fold",
        "rows",
        "RMSE f1",
        "R^2 f1",
        "RMSE f2",
        "R^2 f2"
    );
    for (fold, metrics) in result.fold_metrics.iter().enumerate() {
        // The folds are zero-based in the result and one-based in the table.
        let rows = result
            .fold_index
            .iter()
            .filter(|&&index| index == fold)
            .count();
        let rmse = metrics.as_ref().map(|metrics| &metrics.rmse);
        let r_squared = metrics.as_ref().map(|metrics| &metrics.r_squared);
        say!(
            out,
            "  {:>4}  {rows:>4}  {:>8}  {:>7}  {:>8}  {:>7}",
            fold + 1,
            decimals(rmse.map(|values| values[0])),
            decimals(r_squared.map(|values| values[0])),
            decimals(rmse.map(|values| values[1])),
            decimals(r_squared.map(|values| values[1]))
        );
    }
    let overall = &result.metrics;
    say!(
        out,
        "Out-of-fold metrics of all {NUMBER_SAMPLES} rows: f1 RMSE {:.3}, R^2 {:.3}; f2 RMSE {:.3}, R^2 {:.3}",
        overall.rmse[0],
        overall.r_squared[0],
        overall.rmse[1],
        overall.r_squared[1]
    );

    // The default `refit_all_rows` keeps the final all-rows fit, so the model is always present here.
    let model = result.model.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput("cross-validation kept no all-rows model".into())
    })?;
    let coefficients = model.coefficients().ok_or_else(|| {
        DesignOptError::InvalidInput("the fitted linear model reported no coefficients".into())
    })?;
    say!(out, "Coefficients of the all-rows model:");
    say!(
        out,
        "  {:<10}{:>11}{:>9}{:>11}{:>9}",
        "term",
        "f1 fitted",
        "f1 true",
        "f2 fitted",
        "f2 true"
    );
    for (term, (fitted, truth)) in ["intercept", "x1", "x2", "x3"].iter().zip(
        coefficients
            .rows()
            .into_iter()
            .zip(true_coefficients.rows()),
    ) {
        say!(
            out,
            "  {term:<10}{:>11.3}{:>9.0}{:>11.3}{:>9.0}",
            fitted[0],
            truth[0],
            fitted[1],
            truth[1]
        );
    }
    let slope_errors: Vec<f64> = (1..4)
        .flat_map(|row| (0..2).map(move |column| (row, column)))
        .map(|index| (coefficients[index] - true_coefficients[index]).abs())
        .collect();
    let largest_slope_error = slope_errors.iter().copied().fold(0.0, f64::max);
    say!(
        out,
        "Largest slope error {largest_slope_error:.3}. The intercept is poorly determined, because the designs lie \
         far from the origin: a small slope change moves it a lot."
    );

    // The figures are drawn only when the run saves them.
    if out.folder().is_some() {
        // The five data columns: three design variables, then two measures.
        let samples = ndarray::concatenate(Axis(1), &[designs.view(), measures.view()])
            .map_err(|error| DesignOptError::InvalidInput(format!("data columns: {error}")))?;
        // Unicode subscript digits write x₁ and f₁ as the Python figures do.
        let names: Vec<String> = [
            "x\u{2081}",
            "x\u{2082}",
            "x\u{2083}",
            "f\u{2081}",
            "f\u{2082}",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let design_names = names[..3].to_vec();
        let measure_names = names[3..].to_vec();
        // Two report pictures: the design variables among themselves, then each measure against
        // each design variable. No title, as in the Python view.
        let designs_scatter = scatter_matrix_svg(
            designs.view(),
            &design_names,
            None,
            None,
            &MatrixLayout {
                pairs: MatrixPairs::LowerTriangle,
                measure_count: 0,
            },
            &FigureOptions::default(),
            &AxesOptions::default(),
        )?;
        out.write_svg("data_scatter_designs.svg", &designs_scatter)?;
        let measures_scatter = scatter_matrix_svg(
            samples.view(),
            &names,
            None,
            None,
            &MatrixLayout {
                pairs: MatrixPairs::MeasureVariable,
                measure_count: measure_names.len(),
            },
            &FigureOptions::default(),
            &AxesOptions::default(),
        )?;
        out.write_svg("data_scatter_measures.svg", &measures_scatter)?;

        // One panel per measure and fold with the fold's R-squared and RMSE.
        let fold_metrics: Vec<Option<RegressionMetricsView<'_>>> = result
            .fold_metrics
            .iter()
            .map(|metrics| metrics.as_ref().map(metrics_view))
            .collect();
        let predictions = cross_validation_svg(
            &CrossValidationData {
                true_measures: result.true_measures.view(),
                predictions: result.predictions.view(),
                fold_index: &result.fold_index,
                metrics: metrics_view(&result.metrics),
                fold_metrics: &fold_metrics,
            },
            // Three compact panels per row fill the 640-pixel column width; the five folds of a
            // measure take two rows. The tick-label gutter and the right margin take about 95
            // pixels of the width, and the two-line fit titles and the axis bands about 140 pixels
            // of the height. The four rows make the figure about 1.5 times as high as wide: three
            // columns are the most that keep the fold titles at full size in 640 pixels.
            &CrossValidationPlotOptions {
                panels: CrossValidationPanels::PerFold,
                measure_names: Some(measure_names.clone()),
                max_columns: 3,
                panel_width: 213,
                panel_height: 232,
                ..Default::default()
            },
        )?;
        // The accessible description states the pooled out-of-fold fit of each measure.
        let pooled: Vec<String> = measure_names
            .iter()
            .enumerate()
            .map(|(column, name)| {
                format!(
                    "{name} root-mean-square error {:.3}, R² {:.3}",
                    overall.rmse[column], overall.r_squared[column]
                )
            })
            .collect();
        let description = format!(
            "Held-out predictions of {NUMBER_SAMPLES} rows in {} folds against the observed values; pooled out-of-fold fit: {}.",
            result.fold_metrics.len(),
            pooled.join("; ")
        );
        out.write_svg(
            "cross_validation_predictions.svg",
            &predictions.with_description("", &description)?,
        )?;

        // One panel per measure and design variable through the training means of the all-rows model.
        let training = model.training_data().ok_or_else(|| {
            DesignOptError::InvalidInput("the all-rows model kept no training data".into())
        })?;
        let mut predict = |query: ArrayView2<'_, f64>| -> Result<SectionPrediction> {
            let prediction = model.predict(query)?;
            Ok(SectionPrediction {
                mean: prediction.mean,
                standard_deviation: prediction.standard_deviation,
                includes_observation_noise: prediction
                    .uncertainty_kind
                    .map(|kind| kind == UncertaintyKind::Response),
            })
        };
        let sections = surrogate_sections_svg(
            training.samples.view(),
            training.measures.view(),
            &mut predict,
            &SectionPlotOptions {
                interpolation_points: INTERPOLATION_POINTS,
                design_variable_names: Some(design_names.clone()),
                measure_names: Some(measure_names.clone()),
                // Three variable columns fill the 640-pixel column width.
                panel_width: 250,
                ..Default::default()
            },
        )?;
        // The accessible description states the slope of each response along each design
        // variable: the sections of a linear model are straight lines.
        let slopes: Vec<String> = measure_names
            .iter()
            .enumerate()
            .map(|(column, name)| {
                let along: Vec<String> = design_names
                    .iter()
                    .enumerate()
                    .map(|(row, variable)| {
                        format!("{:.3} along {variable}", coefficients[[row + 1, column]])
                    })
                    .collect();
                format!("{name} changes by {} per unit", along.join(", "))
            })
            .collect();
        let description = format!(
            "Straight sections of the linear model through the training mean: {}.",
            slopes.join("; ")
        );
        out.write_svg(
            "model_sections.svg",
            &sections.with_description("", &description)?,
        )?;
    }

    // About five standard errors for f2 and ten for f1: a larger error means wrong data or a wrong fit.
    if !slope_errors.iter().all(|error| *error <= 1.0) {
        return Err(DesignOptError::Numerical(
            "surrogate_cross_validation_plots did not recover every slope within 1.0; inspect the printed evidence"
                .into(),
        ));
    }
    out.finish()
}
