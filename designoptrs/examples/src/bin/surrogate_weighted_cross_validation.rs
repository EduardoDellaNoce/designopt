//! Compare ordinary and weighted least squares under noise whose size changes with the design.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_weighted_cross_validation`.
//!
//! Problem: the lesson draws 60 designs `x` uniformly on `[0, 1)`. The noise standard deviation `s(x) = 0.01 + 0.99 x`
//! grows from 0.01 at `x = 0` to 1 at `x = 1`. The observations are `y = 2 + 3 x + s(x) e` with a standard normal `e`.
//! Noise whose variance changes along the data is heteroscedastic noise. Each observation gets the weight
//! `w = 1 / s(x)^2`, its inverse noise variance: a precise observation gets a large weight.
//!
//! Two runs of `cross_validate` fit the affine model `y = c + b x` (an intercept and a slope) with `LinearSurrogate`:
//!
//! - the ordinary run fits each fold by ordinary least squares, which minimizes `sum(r^2)`;
//! - the weighted run sets `training_weights` to `ValidationTrainingWeights::Observation(w)`. Training weights change
//!   the fit: each fold model minimizes `sum(w r^2)` over its own training rows, with only their weights.
//!
//! Here `r` is a residual, a prediction minus its observation. Both runs use the identical folds: row `i` (zero-based)
//! has the fold label `(i mod 5) + 1`, given as `partition`. Both runs also set `diagnostic_weights` to `w`.
//! Diagnostic weights change only the scores, not the fit. The held-out error of a fold is then the weighted
//! root-mean-square error (RMSE) `sqrt(sum(w_i r_i^2) / sum(w_i))` over its held-out rows `i`. So the two runs measure
//! the same error on the same rows, and only the fit differs.
//!
//! Theory: weighted least squares minimizes `sum(w r^2)`. With `w` equal to the inverse noise variance, its estimate is
//! the best linear unbiased estimate: no other unbiased estimate that is linear in the observations has a smaller
//! variance. This statement is the Gauss-Markov theorem in the form of Aitken. It assumes a full-rank affine design and
//! uncorrelated zero-mean errors with the stated variances. Wrong weights can make the fit worse than ordinary least
//! squares. The theorem describes the spread of the estimate over many data sets, not one data set; with 60
//! observations one comparison is noisy. A repetition study therefore draws 100 new data sets from the same generator
//! and fits both lines to each, without cross-validation. Its mean errors show what the theorem promises.
//!
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--help` lists the options.
//! The lesson draws no figure. It uses seed 8 of a `ChaCha8Rng`, the seed of the DesignOptPy lesson. Native seeds do not
//! reproduce NumPy samples, so the printed values differ from the DesignOptPy run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_surrogate::{
    CrossValidationOptions, CrossValidationResult, LinearOptions, LinearSurrogate, TrainableModel,
    ValidationTrainingWeights, cross_validate,
};
use ndarray::{Array1, Array2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Intercept `c` of the true line `y = 2 + 3 x`.
const TRUE_INTERCEPT: f64 = 2.0;

/// Slope `b` of the true line `y = 2 + 3 x`.
const TRUE_SLOPE: f64 = 3.0;

/// Number of observations per data set.
const NUMBER_SAMPLES: usize = 60;

/// Number of new data sets of the repetition study.
const REPETITIONS: usize = 100;

/// Number of fixed folds.
const NUMBER_FOLDS: usize = 5;

/// Draw one standard normal value with the Box-Muller transform, which maps two uniform draws to a Gaussian one.
fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u: f64 = 1.0 - rng.random::<f64>();
    let v: f64 = rng.random();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Draw one data set: the designs `(n, 1)`, the observations `(n, 1)`, and the inverse-variance weights `(n,)`.
///
/// The designs are drawn first, then one standard normal value per observation. The weights lie between 1 and 10,000.
fn observations(rng: &mut ChaCha8Rng) -> (Array2<f64>, Array2<f64>, Array1<f64>) {
    let designs = Array2::from_shape_fn((NUMBER_SAMPLES, 1), |_| rng.random::<f64>());
    let deviation = designs.column(0).mapv(|x| 0.01 + 0.99 * x);
    let measures = Array2::from_shape_fn((NUMBER_SAMPLES, 1), |(row, _)| {
        TRUE_INTERCEPT + TRUE_SLOPE * designs[(row, 0)] + deviation[row] * standard_normal(rng)
    });
    let weights = deviation.mapv(|s| 1.0 / (s * s));
    (designs, measures, weights)
}

/// Return `max(|c - 2|, |b - 3|)` of a fitted line `y = c + b x`, or an input error for a model without coefficients.
fn largest_coefficient_error(model: &LinearSurrogate) -> Result<f64> {
    let coefficients = model.coefficients().ok_or_else(|| {
        DesignOptError::InvalidInput("the fitted linear model reported no coefficients".into())
    })?;
    Ok((coefficients[(0, 0)] - TRUE_INTERCEPT)
        .abs()
        .max((coefficients[(1, 0)] - TRUE_SLOPE).abs()))
}

/// Return the weighted held-out RMSE of each fold, `None` for a fold without metrics.
fn fold_rmse(result: &CrossValidationResult<LinearSurrogate>) -> Vec<Option<f64>> {
    result
        .fold_metrics
        .iter()
        .map(|metrics| metrics.as_ref().map(|metrics| metrics.rmse[0]))
        .collect()
}

/// Return a value in the general format with three significant digits, or `unavailable`.
fn general(value: Option<f64>) -> String {
    value.map_or_else(
        || "unavailable".to_owned(),
        |value| format_general(value, 3),
    )
}

/// Return the all-rows model of a cross-validation run, or an input error when the run kept none.
fn all_rows_model(result: &CrossValidationResult<LinearSurrogate>) -> Result<&LinearSurrogate> {
    // The default `refit_all_rows` keeps the final all-rows fit, so the model is always present here.
    result.model.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput("cross-validation kept no all-rows model".into())
    })
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Compare ordinary and weighted least squares under noise whose size changes with the design.";

/// Cross-validate ordinary and weighted line fits on identical folds, then repeat both fits on new data sets.
///
/// Reference result: both runs report five fold metrics on equal folds, and over the 100 data sets of the repetition
/// study the weighted fit has the smaller mean largest coefficient error, as the Gauss-Markov theorem expects
/// (DesignOptPy: 200 of 200 independent studies agree). The binary returns a numerical error when one of these checks
/// fails. One data set can favor either fit, so the single comparison is printed but not checked.
fn main() -> Result<()> {
    let Some(mut run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records, so the cross-validation fold records appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let mut rng = ChaCha8Rng::seed_from_u64(8);
    let (designs, measures, weights) = observations(&mut rng);
    // Row i has the fold label (i mod 5) + 1. Explicit labels are never shuffled.
    let labels: Vec<usize> = (0..NUMBER_SAMPLES).map(|i| 1 + i % NUMBER_FOLDS).collect();
    say!(
        out,
        "Data: {NUMBER_SAMPLES} designs x uniform on [0, 1); y = 2 + 3 x + s(x) e with standard normal e and noise \
         standard deviation s(x) = 0.01 + 0.99 x; weights w = 1 / s(x)^2; row i belongs to fold (i mod 5) + 1."
    );

    // Both runs score the held-out rows with the same diagnostic weights; only the second run also weights each fold
    // fit with the training weights of its own rows.
    let ordinary = cross_validate(
        || LinearSurrogate::new(LinearOptions::default()),
        designs.view(),
        measures.view(),
        &CrossValidationOptions {
            partition: Some(labels.clone()),
            diagnostic_weights: Some(weights.clone()),
            ..Default::default()
        },
    )?;
    let weighted = cross_validate(
        || LinearSurrogate::new(LinearOptions::default()),
        designs.view(),
        measures.view(),
        &CrossValidationOptions {
            partition: Some(labels.clone()),
            diagnostic_weights: Some(weights.clone()),
            training_weights: Some(ValidationTrainingWeights::Observation(weights.clone())),
            ..Default::default()
        },
    )?;
    let ordinary_fold_rmse = fold_rmse(&ordinary);
    let weighted_fold_rmse = fold_rmse(&weighted);
    say!(
        out,
        "Weighted held-out RMSE of each fold (same folds, same diagnostic weights):"
    );
    say!(
        out,
        "  {:>4}  {:>12}  {:>12}",
        "fold",
        "ordinary fit",
        "weighted fit"
    );
    for (fold, (ordinary_rmse, weighted_rmse)) in ordinary_fold_rmse
        .iter()
        .zip(&weighted_fold_rmse)
        .enumerate()
    {
        say!(
            out,
            "  {:>4}  {:>12}  {:>12}",
            fold + 1,
            general(*ordinary_rmse),
            general(*weighted_rmse)
        );
    }
    say!(
        out,
        "Out-of-fold weighted RMSE of all {NUMBER_SAMPLES} rows: ordinary fit {}, weighted fit {}",
        format_general(ordinary.metrics.rmse[0], 3),
        format_general(weighted.metrics.rmse[0], 3)
    );

    let ordinary_error = largest_coefficient_error(all_rows_model(&ordinary)?)?;
    let weighted_error = largest_coefficient_error(all_rows_model(&weighted)?)?;
    say!(
        out,
        "Largest coefficient error max(|c - 2|, |b - 3|) of the all-rows models: ordinary {}, weighted {}",
        format_general(ordinary_error, 3),
        format_general(weighted_error, 3)
    );

    // The repetition study: new data sets from the same generator, two plain fits each.
    let mut repeated_ordinary = Vec::with_capacity(REPETITIONS);
    let mut repeated_weighted = Vec::with_capacity(REPETITIONS);
    for _ in 0..REPETITIONS {
        let (new_designs, new_measures, new_weights) = observations(&mut rng);
        let mut ordinary_fit = LinearSurrogate::new(LinearOptions::default());
        ordinary_fit.fit(new_designs.view(), new_measures.view())?;
        repeated_ordinary.push(largest_coefficient_error(&ordinary_fit)?);
        let mut weighted_fit = LinearSurrogate::new(LinearOptions::default());
        weighted_fit.fit_weighted(
            new_designs.view(),
            new_measures.view(),
            Some(new_weights.view()),
        )?;
        repeated_weighted.push(largest_coefficient_error(&weighted_fit)?);
    }
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let mean_ordinary = mean(&repeated_ordinary);
    let mean_weighted = mean(&repeated_weighted);
    if REPETITIONS > 0 {
        // A data set counts as closer for the weighted fit only when its error is strictly smaller.
        let closer = repeated_ordinary
            .iter()
            .zip(&repeated_weighted)
            .filter(|(ordinary, weighted)| weighted < ordinary)
            .count();
        say!(
            out,
            "Over {REPETITIONS} new data sets: mean largest coefficient error ordinary {}, weighted {}; \
             the weighted fit was closer in {closer} data sets.",
            format_general(mean_ordinary, 3),
            format_general(mean_weighted, 3)
        );
        say!(
            out,
            "One data set can favor either fit. The Gauss-Markov theorem describes the spread of the estimates \
             over many data sets."
        );
    }

    let five_fold_metrics = [&ordinary_fold_rmse, &weighted_fold_rmse]
        .iter()
        .all(|rmse| rmse.len() == NUMBER_FOLDS && rmse.iter().all(Option::is_some));
    let identical_folds = ordinary.fold_index == weighted.fold_index;
    let weighting_helps = mean_weighted < mean_ordinary;
    if !five_fold_metrics || !identical_folds || !weighting_helps {
        return Err(DesignOptError::Numerical(
            "surrogate_weighted_cross_validation did not score five identical folds or did not lower the mean \
             coefficient error by weighting; inspect the printed evidence"
                .into(),
        ));
    }
    out.finish()
}
