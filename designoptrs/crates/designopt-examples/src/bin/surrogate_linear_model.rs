//! Fit an affine linear model to ten noisy designs and read which coefficients the data fix.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_linear_model`.
//!
//! Problem: ten designs `x_i = [i, 10 + i, 20 + i] + 0.1 u_i` for `i = 1, ..., 10` have three design variables, with
//! each `u_i` uniform on `[0, 1)^3`. Two responses `y_i = [100 + 10 i, 300 + 10 i] + v_i` add noise `v_i` that is
//! uniform on `[0, 1)^2`.
//!
//! Model: `LinearSurrogate` fits the affine model `f_k(x) = c_k + b_1k x_1 + b_2k x_2 + b_3k x_3` for each response
//! `k`. An affine model is a weighted sum of the design variables plus a constant, the intercept `c_k`. The fit is
//! least squares: it selects the coefficients that minimize the sum of squared residuals. A residual is a prediction
//! minus its observed response. The noise prevents exact agreement, so the residuals are not zero.
//!
//! Near collinearity: the three design columns move together (`x_2` is about `x_1 + 10`, `x_3` about `x_1 + 20`), and
//! only the noise of size 0.1 separates them. Many coefficient sets then fit the data almost equally well, so the
//! individual coefficients depend strongly on the noise. This condition is near collinearity (or multicollinearity):
//! the least-squares problem is ill-conditioned, and a small change of the data gives a large change of the
//! coefficients. Along the common direction `[i, 10 + i, 20 + i]` the model gives
//! `f_k = (c_k + 10 b_2k + 20 b_3k) + (b_1k + b_2k + b_3k) i`, and the data rise by 10 per unit step of `i`.
//! So the data determine two combinations well: the slope sum `b_1k + b_2k + b_3k`, near 10 for both responses, and
//! the shifted intercept `c_k + 10 b_2k + 20 b_3k`, the prediction at the design `[0, 10, 20]`, near 100 and 300.
//! On average the noise moves each response up by 0.5 and each design coordinate up by 0.05; a design shift of 0.05
//! along the common direction raises the model by `10 * 0.05 = 0.5`, so the two shifts cancel in the shifted intercept.
//!
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--help` lists the options.
//! The lesson draws no figure. It uses seed 4 of a `ChaCha8Rng`, the seed of the DesignOptPy lesson. Native seeds do
//! not reproduce NumPy samples, so the printed values differ from the DesignOptPy run; the slope sums and the shifted
//! intercepts agree within their noise.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_surrogate::{LinearOptions, LinearSurrogate, PredictionModel, TrainableModel};
use ndarray::{Array1, Array2, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return `text` with `indent` before each of its lines, for a matrix printed below its heading.
fn indented(text: &str, indent: &str) -> String {
    text.lines()
        .map(|line| format!("{indent}{line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Fit an affine linear model to ten noisy designs and read which coefficients the data fix.";

/// Generate the ten noisy designs, fit the affine model, and print what the data determine.
///
/// Reference result: each slope sum `b_1k + b_2k + b_3k` lies near 10 (standard deviation about 0.04 over many seeds),
/// and each shifted intercept `c_k + 10 b_2k + 20 b_3k` near 100 and 300 (about 0.3). The binary returns a numerical
/// error when a slope sum lies more than 0.3 from 10. The individual coefficients are not checked: a single slope can
/// change by more than 10 between seeds. The check covers the ten training designs only, not extrapolation.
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
    // The DesignOptPy counterpart displays INFO records, so library records at INFO appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let mut rng = ChaCha8Rng::seed_from_u64(4);

    // The design noise is drawn first, row by row, then the response noise.
    let designs = Array2::from_shape_fn((10, 3), |(row, column)| {
        (row + 1) as f64 + 10.0 * column as f64 + 0.1 * rng.random::<f64>()
    });
    let measures = Array2::from_shape_fn((10, 2), |(row, column)| {
        10.0 * (row + 1) as f64 + 100.0 + 200.0 * column as f64 + rng.random::<f64>()
    });
    say!(
        out,
        "Data: x_i = [i, 10 + i, 20 + i] + 0.1 u_i and y_i = [100 + 10 i, 300 + 10 i] + v_i \
         for i = 1..10, with u_i and v_i uniform on [0, 1)."
    );

    // Least squares with an intercept: coefficient row 0 is the intercept, rows 1 to 3 the slopes of x1, x2, and x3;
    // one column per response.
    let mut model = LinearSurrogate::new(LinearOptions::default());
    model.fit(designs.view(), measures.view())?;
    let coefficients = model
        .coefficients()
        .ok_or_else(|| {
            DesignOptError::InvalidInput("the fitted linear model reported no coefficients".into())
        })?
        .clone();
    say!(out, "Fitted coefficients (rows: term; columns: response):");
    say!(out, "  {:<10}{:>12}{:>12}", "term", "f1", "f2");
    for (term, row) in ["intercept", "x1", "x2", "x3"]
        .iter()
        .zip(coefficients.rows())
    {
        say!(out, "  {term:<10}{:>12.4}{:>12.4}", row[0], row[1]);
    }
    say!(out, "Designs:");
    say!(out, "{}", indented(&format!("{designs:.4}"), "  "));
    say!(out, "Responses:");
    say!(out, "{}", indented(&format!("{measures:.4}"), "  "));
    let predictions = model.predict(designs.view())?.mean;
    say!(out, "Predictions at the training designs:");
    say!(out, "{}", indented(&format!("{predictions:.4}"), "  "));
    let residuals = &predictions - &measures;
    say!(out, "Residuals (prediction minus observation):");
    say!(out, "{}", indented(&format!("{residuals:.4}"), "  "));
    let rmse = residuals
        .mapv(|value| value * value)
        .mean_axis(Axis(0))
        .expect("ten residual rows")
        .mapv(f64::sqrt);
    say!(out, "Residual RMSE: f1 {:.4}, f2 {:.4}", rmse[0], rmse[1]);

    // Along the common direction [i, 10 + i, 20 + i], the model rises by the slope sum per unit step of i, and its
    // value at i = 0 is the shifted intercept.
    let slope_sums: Array1<f64> = (0..2)
        .map(|k| coefficients[(1, k)] + coefficients[(2, k)] + coefficients[(3, k)])
        .collect();
    let shifted_intercepts: Array1<f64> = (0..2)
        .map(|k| coefficients[(0, k)] + 10.0 * coefficients[(2, k)] + 20.0 * coefficients[(3, k)])
        .collect();
    say!(
        out,
        "Slope sums b1 + b2 + b3: f1 {:.4}, f2 {:.4} (reference 10 for both)",
        slope_sums[0],
        slope_sums[1]
    );
    say!(
        out,
        "Shifted intercepts c + 10 b2 + 20 b3: f1 {:.4}, f2 {:.4} (references 100 and 300)",
        shifted_intercepts[0],
        shifted_intercepts[1]
    );
    say!(
        out,
        "The design columns move together (x2 is about x1 + 10, x3 about x1 + 20), so the individual \
         coefficients depend on the noise and change strongly with the seed. The data fix only the slope sum \
         and the shifted intercept of each response."
    );

    // About seven standard deviations of the slope sum: a larger deviation means wrong data or wrong rows.
    if slope_sums.iter().any(|sum| (sum - 10.0).abs() > 0.3) {
        return Err(DesignOptError::Numerical(
            "surrogate_linear_model did not recover the slope sum 10 within 0.3; inspect the printed evidence"
                .into(),
        ));
    }
    out.finish()
}
