//! Compare a fixed regression formula with a cascade-forward network on a response with a cross term.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_formula_versus_network`.
//!
//! Problem: the response `y = x_1^2 + 0.5 x_2 + x_1 x_2` is defined on the unit square `[0, 1]^2`. The lesson draws
//! 40 training designs and 200 test designs uniformly in the square. The test error of a model is its root-mean-square
//! error (RMSE), `sqrt(mean((prediction - y)^2))` over the 200 test designs.
//!
//! Two models learn the same training data:
//!
//! - `NonlinearSurrogate` with its default formula `y = b_0 + b_1 x_1 + b_2 x_2 + b_3 x_1^2 + b_4 x_2^2`: an intercept,
//!   the linear terms, and the squared terms, but no mixed product `x_1 x_2`. A nonlinear regression fits the
//!   parameters of a chosen formula by least squares. Its error is small only when the formula can represent the response.
//! - `NeuralNetworkSurrogate` with `NeuralNetworkOptions::cascade_forward()` and one hidden layer of 8 neurons. A neural
//!   network is a flexible family of functions whose weights are fitted iteratively. In a cascade-forward network, the
//!   output layer receives the hidden activations and also the inputs directly; these direct input-to-output
//!   connections are the cascade-forward connections. The network can represent the cross term. It trains on all 40
//!   rows, without a validation split, with limited-memory BFGS (Broyden-Fletcher-Goldfarb-Shanno) and at most 500
//!   iterations.
//!
//! The smallest error of a formula without interaction: write `x_1 x_2 = (x_1 - 1/2)(x_2 - 1/2) + x_1/2 + x_2/2 - 1/4`.
//! Under the uniform distribution on the unit square, `x_1` and `x_2` are independent, so the product
//! `r = (x_1 - 1/2)(x_2 - 1/2)` is orthogonal to every function `g(x_1)`: `E[r g(x_1)] = E[(x_1 - 1/2) g(x_1)] E[x_2 - 1/2] = 0`,
//! and likewise to every function of `x_2` alone. The rest of `y`, `x_1^2 + 0.5 x_2 + x_1/2 + x_2/2 - 1/4`, lies in the
//! span of the default formula, with `b = [-0.25, 0.5, 1, 1, 0]`. So the best default formula leaves the residual `r`,
//! with mean square `E[r^2] = (1/12)(1/12) = 1/144`: its smallest possible RMSE over the unit square is exactly `1/12`,
//! about 0.0833. The same bound holds for every additive function `g(x_1) + h(x_2)`. The formula fitted to 40 rows and
//! tested on 200 rows scatters around this value. The network can go far below it.
//!
//! The formula is nonlinear in the design variables but linear in its five parameters, so its least-squares problem has
//! one minimum, which the solver finds from any start. A formula that is nonlinear in its parameters can have several
//! local minima. The network loss is not convex, and its training starts from random initial weights, so the network
//! result depends on those weights: another seed gives another network and another test error. Test errors on the unit
//! square do not establish accuracy outside it.
//!
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.
//! `--help` lists the options.
//! The lesson draws no figure. It uses seed 5 of a `ChaCha8Rng` for the designs and seed 5 for the initial network
//! weights, the seed of the DesignOptPy lesson. Native seeds do not reproduce NumPy samples, so the printed values differ
//! from the DesignOptPy run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_surrogate::{
    NeuralNetworkOptions, NeuralNetworkSurrogate, NonlinearSurrogate, PredictionModel,
    TrainableModel,
};
use ndarray::{Array2, ArrayView2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Smallest RMSE that any formula without interaction can reach over the unit square.
const NO_INTERACTION_RMSE_BOUND: f64 = 1.0 / 12.0;

/// Number of training designs.
const NUMBER_TRAINING_SAMPLES: usize = 40;

/// Number of test designs.
const NUMBER_TEST_SAMPLES: usize = 200;

/// Number of neurons in the hidden layer of the network.
const HIDDEN_UNITS: usize = 8;

/// Return the response with a cross term, `x_1^2 + 0.5 x_2 + x_1 x_2`, as one column.
///
/// Input: designs with two columns, one per row, normally in the unit square. Output: one response row per design.
fn response(designs: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        let (x1, x2) = (designs[(row, 0)], designs[(row, 1)]);
        x1 * x1 + 0.5 * x2 + x1 * x2
    })
}

/// Return the root-mean-square difference of two one-column matrices of equal shape.
fn rmse(prediction: &Array2<f64>, truth: &Array2<f64>) -> f64 {
    (prediction - truth)
        .mapv(|value| value * value)
        .mean()
        .unwrap_or(f64::NAN)
        .sqrt()
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Compare a fixed regression formula with a \
     cascade-forward network on a response with a cross term.";

/// Fit the formula and the network to the same data and print their test errors.
///
/// Reference result: the formula test RMSE scatters around the population bound `1/12`, and the network test RMSE lies
/// below it. The binary returns a numerical error when the formula test RMSE is below 0.05 (a 200-row estimate of the
/// bound lies above 0.057 with a margin of five standard deviations) or when the network does not beat the formula.
/// The checks hold on the unit square only and say nothing about extrapolation.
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
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let training = Array2::from_shape_fn((NUMBER_TRAINING_SAMPLES, 2), |_| rng.random::<f64>());
    let test = Array2::from_shape_fn((NUMBER_TEST_SAMPLES, 2), |_| rng.random::<f64>());
    let truth = response(test.view());
    say!(
        out,
        "Response y = x1^2 + 0.5 x2 + x1 x2 on [0, 1]^2: {NUMBER_TRAINING_SAMPLES} training designs and \
         {NUMBER_TEST_SAMPLES} test designs, uniform."
    );

    // The default formula: intercept, linear terms, and squared terms; no cross term.
    let mut formula = NonlinearSurrogate::default();
    formula.fit(training.view(), response(training.view()).view())?;
    let formula_rmse = rmse(&formula.predict(test.view())?.mean, &truth);
    let used_fallback = formula
        .diagnostics
        .first()
        .is_some_and(|diagnostics| diagnostics.used_fallback);
    // A failed formula fit uses the linear recovery, whose coefficients the model does not report.
    match formula.parameters().first().copied().flatten() {
        Some(parameters) => {
            let labels = ["b0", "b1 x1", "b2 x2", "b3 x1^2", "b4 x2^2"];
            let values: Vec<String> = labels
                .iter()
                .zip(parameters)
                .map(|(label, value)| format!("{label} {value:.4}"))
                .collect();
            say!(
                out,
                "Fitted formula parameters: {}; linear fallback used: {used_fallback}",
                values.join(", ")
            );
        }
        None => say!(
            out,
            "Fitted formula parameters: not reported for the linear recovery; linear fallback used: {used_fallback}"
        ),
    }
    say!(
        out,
        "Nonlinear regression (quadratic, no cross term): test RMSE {} (the smallest RMSE of any formula \
         without interaction over the whole unit square is 1/12 = {NO_INTERACTION_RMSE_BOUND:.4})",
        format_general(formula_rmse, 4)
    );

    // One hidden layer; the inputs also reach the output layer directly.
    let mut network = NeuralNetworkSurrogate::new(NeuralNetworkOptions {
        hidden_layer_sizes: vec![HIDDEN_UNITS],
        seed: 5,
        ..NeuralNetworkOptions::cascade_forward()
    });
    network.fit(training.view(), response(training.view()).view())?;
    let network_rmse = rmse(&network.predict(test.view())?.mean, &truth);
    let status = match &network.diagnostics {
        Some(diagnostics) if diagnostics.converged => "fit converged".to_owned(),
        Some(diagnostics) => format!("fit stopped at a limit: {:?}", diagnostics.termination),
        None => "fit status unavailable".to_owned(),
    };
    say!(
        out,
        "Cascade-forward network ({HIDDEN_UNITS} hidden neurons): test RMSE {}; {status}",
        format_general(network_rmse, 4)
    );
    say!(
        out,
        "Both errors hold on the unit square only; they do not establish accuracy outside the region of the data."
    );

    if !(formula_rmse >= 0.05 && network_rmse < formula_rmse) {
        return Err(DesignOptError::Numerical(
            "surrogate_formula_versus_network did not show the missing cross term (formula RMSE at least 0.05, \
             network RMSE below it); inspect the printed evidence"
                .into(),
        ));
    }
    out.finish()
}
