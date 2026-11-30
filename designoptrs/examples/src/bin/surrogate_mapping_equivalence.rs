//! Show that a fitted surrogate used as a mapping returns exactly the model's own predictions.
//! From `designoptrs`: `cargo run -p designopt-examples --bin surrogate_mapping_equivalence`.
//!
//! A bottom-up mapping turns designs into system measures. A fitted surrogate model can serve as this mapping
//! (`SurrogateMapping`), so a solution space search can use it instead of the original system calculation. This
//! lesson checks two things on an affine system with three design variables on the box `[10, 20] x [20, 30] x
//! [30, 40]` and two outputs `y = x C + b`, `C = [[1, 4], [2, 5], [3, 6]]` (one row per variable), `b = (100, 200)`:
//! the mapping response equals the direct model prediction exactly, because both paths run the same model arithmetic
//! and the mapping only moves arrays; and least squares recovers the analytic coefficients from affine data without
//! noise. Steps:
//!
//! 1. Draw `--sample-count` designs (default 12, at least 4) by Latin hypercube sampling from the lesson generator.
//! 2. Measures: `y = x C + b + noise_scale * (u - 0.5)`, with `u` uniform in `[0, 1)`, one draw per measure entry from
//!    the same generator after the designs, row by row. `--noise-scale A,B` gives the two noise widths (default `0,0`).
//! 3. Fit a linear least-squares model with intercept (`LinearSurrogate` with the default `LinearOptions`).
//! 4. Direct predictions: the model at the training designs. Mapping response: a surrogate mapping with this model as
//!    its performance model, at the same designs.
//! 5. Compare: the two arrays must be exactly equal.
//! 6. Report the fitted coefficients and intercept beside `C` and `b`, the largest slope error, the largest intercept
//!    error, and the root-mean-square (RMS) residual of each output. Without noise, the coefficients must lie within
//!    `1e-9` of the analytic values.
//!
//! A plain run saves `Console Output.txt` and `mapping_parity.svg` (observed outputs against mapping responses, one
//! panel per output) into a new run folder `RESULTS/surrogate_mapping_equivalence/YYYY-MM-DD_HH-MM-SS` below the
//! current folder, then opens the figure index. `--no-show` saves without opening the index, `--no-save` writes no
//! file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder. `--seed N` (default 4) seeds the
//! `ChaCha8Rng` lesson generator; native seeds do not reproduce the NumPy draws of DesignOptPy, so the designs and the
//! noisy errors differ between the implementations. `--help` lists the options.
//!
//! Printed output numbers are one-based ("output 1"). Arrays are zero-based.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DesignBox, DesignOptError, MappingPrediction, Result, SurrogateMapping, format_general,
    sample_latin_hypercube,
};
use designopt_examples::product_family_demos::{checked_count, scientific};
use designopt_examples::{Capabilities, PANEL_SIZE, RunOptions, say};
use designopt_plotting::{PlotOptions, surrogate_svg, svg_grid};
use designopt_surrogate::{LinearOptions, LinearSurrogate, PredictionModel, TrainableModel};
use ndarray::{Array1, Array2, Axis, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Domain message of `--sample-count`, the DesignOptPy message of `sample_count`.
const SAMPLE_MESSAGE: &str = "sample_count must be an integer of at least 4";
/// Domain message of `--noise-scale`, the DesignOptPy message of `noise_scale`.
const NOISE_MESSAGE: &str = "noise_scale must hold two finite nonnegative numbers";

/// Command-line inputs of the lesson.
struct Arguments {
    /// Number of training designs, at least 4 (the model has four coefficients per output).
    sample_count: usize,
    /// Width of the uniform noise of each output, two finite nonnegative numbers.
    noise_scale: [f64; 2],
    /// Seed of the lesson generator.
    seed: u64,
    run: RunOptions,
}

/// Read the noise widths `A,B`: two finite nonnegative numbers. Errors (`InvalidInput`): the DesignOptPy message
/// `"noise_scale must hold two finite nonnegative numbers"` for any other text.
fn noise_scale(value: &str) -> Result<[f64; 2]> {
    let widths: Vec<f64> = value
        .split(',')
        .map(|item| item.trim().parse::<f64>())
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| DesignOptError::InvalidInput(NOISE_MESSAGE.into()))?;
    match widths.as_slice() {
        &[a, b]
            if [a, b]
                .iter()
                .all(|width| width.is_finite() && *width >= 0.0) =>
        {
            Ok([a, b])
        }
        _ => Err(DesignOptError::InvalidInput(NOISE_MESSAGE.into())),
    }
}

/// Read the options from the command line and check their domains before the run folder exists.
/// `--help` prints the options and returns `None`. Return an input error for an unknown option, a missing value, or a
/// value outside its domain. Reading creates no file.
fn arguments() -> Result<Option<Arguments>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let (mut sample_count, mut noise, mut seed) = (12, [0.0, 0.0], 4);
    // `args_os` keeps a non-Unicode word, such as a Windows path with an unpaired surrogate, as an `OsString`.
    // `args` would panic on that word, so `--output` passes the directory to `RunOptions` unchanged.
    let mut inputs = std::env::args_os().skip(1);
    while let Some(argument) = inputs.next() {
        if run.accept(&argument, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = argument.to_string_lossy();
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!(
                "Fitted linear surrogate versus surrogate mapping\n\n\
                 --sample-count N           Training designs, at least 4 (default 12)\n\
                 --noise-scale A,B          Uniform noise widths of the two outputs, finite and nonnegative (default 0,0)\n\
                 --seed N                   Seed of the ChaCha8 lesson generator (default 4)\n\
                 --no-show                  Save the run folder, but do not open the figure index\n\
                 --no-save                  Write no file (no run folder, no figure)\n\
                 --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS"
            );
            return Ok(None);
        }
        // Every value is numeric, so the lossy text of a non-Unicode value fails its domain check.
        let value = inputs
            .next()
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?
            .to_string_lossy()
            .into_owned();
        match flag.as_ref() {
            "--sample-count" => {
                sample_count = checked_count(&value, 4..=usize::MAX, SAMPLE_MESSAGE)?
            }
            "--noise-scale" => noise = noise_scale(&value)?,
            "--seed" => {
                seed = value.parse().map_err(|_| {
                    DesignOptError::InvalidInput("--seed must be a nonnegative integer".into())
                })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some(Arguments {
        sample_count,
        noise_scale: noise,
        seed,
        run,
    }))
}

/// Return the largest absolute entry of an array, or 0 for an empty array.
fn largest_magnitude(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().map(f64::abs).fold(0.0, f64::max)
}

/// Fit an affine surrogate, use it as a mapping, and compare the two response paths.
///
/// Expected default result: the difference is 0 and the fit reproduces `C` and `b` up to rounding: the largest slope
/// and intercept errors and both RMS residuals are of order `1e-13`. With `--noise-scale 1,5` the difference stays 0,
/// while the coefficient errors and residuals grow (the intercept most, because the designs lie far from the origin,
/// so the fit extrapolates to `x = 0`). Noise changes the fit accuracy, not the equivalence.
///
/// Limits: agreement with the mapping says nothing about agreement with an unseen physical system. The `1e-9`
/// coefficient check runs only without noise, because noisy data do not determine the analytic coefficients.
fn main() -> Result<()> {
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let count = arguments.sample_count;
    let scale = arguments.noise_scale;
    let mut run = arguments.run;
    // The DesignOptPy counterpart displays INFO records, so library INFO records appear here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let domain = DesignBox::new(array![10.0, 20.0, 30.0], array![20.0, 30.0, 40.0])?;
    let analytic_coefficients = array![[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]];
    let analytic_intercept = array![100.0, 200.0];

    // Steps 1 and 2: designs first, then one noise draw per measure entry, row by row.
    let mut rng = ChaCha8Rng::seed_from_u64(arguments.seed);
    let designs = sample_latin_hypercube(&domain, count, &mut rng)?;
    let draws: Vec<f64> = (0..2 * count).map(|_| rng.random::<f64>()).collect();
    let noise = Array2::from_shape_vec((count, 2), draws)
        .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
    let widths = Array1::from(scale.to_vec());
    let measures =
        designs.dot(&analytic_coefficients) + &analytic_intercept + (noise - 0.5) * &widths;

    // Step 3: linear least squares with intercept; row 0 of the coefficients is the intercept.
    let mut model = LinearSurrogate::new(LinearOptions::default());
    model.fit(designs.view(), measures.view())?;
    let coefficients = model
        .coefficients()
        .ok_or_else(|| DesignOptError::Numerical("the fitted model must have coefficients".into()))?
        .clone();
    let fitted_intercept = coefficients.row(0).to_owned();
    let fitted_coefficients = coefficients.slice_axis(Axis(0), (1..).into()).to_owned();

    // Steps 4 and 5: both response paths at the training designs, compared exactly.
    let predictions = model.predict(designs.view())?.mean;
    let mut mapping = SurrogateMapping::new().with_performance_model(|samples| {
        Ok(MappingPrediction::from_values(model.predict_mean(samples)?))
    });
    let response = mapping.response(designs.view())?;
    let mapped = response
        .performance()
        .ok_or_else(|| {
            DesignOptError::Numerical("the mapping must return performance measures".into())
        })?
        .clone();
    let maximum_difference = largest_magnitude((&predictions - &mapped).iter().copied());
    if predictions != mapped {
        return Err(DesignOptError::Numerical(
            "the surrogate mapping must return the direct predictions".into(),
        ));
    }

    // Step 6: coefficient errors and residuals.
    let slope_error = largest_magnitude(
        (&fitted_coefficients - &analytic_coefficients)
            .iter()
            .copied(),
    );
    let intercept_error =
        largest_magnitude((&fitted_intercept - &analytic_intercept).iter().copied());
    let residuals = &measures - &predictions;
    let rms: Vec<f64> = residuals
        .axis_iter(Axis(1))
        .map(|column| (column.mapv(|value| value * value).sum() / count as f64).sqrt())
        .collect();
    say!(
        out,
        "{count} designs, noise widths ({}, {}); largest difference between mapping response and direct prediction: {}",
        format_general(scale[0], 6),
        format_general(scale[1], 6),
        format_general(maximum_difference, 6)
    );
    say!(out, "Coefficients (fitted | analytic):");
    let joined = |values: &[String]| values.join(", ");
    for variable in 0..analytic_coefficients.nrows() {
        let fitted: Vec<String> = fitted_coefficients
            .row(variable)
            .iter()
            .map(|value| format!("{value:.6}"))
            .collect();
        let analytic: Vec<String> = analytic_coefficients
            .row(variable)
            .iter()
            .map(|value| format_general(*value, 6))
            .collect();
        say!(
            out,
            "  x{}: {} | {}",
            variable + 1,
            joined(&fitted),
            joined(&analytic)
        );
    }
    let fitted: Vec<String> = fitted_intercept
        .iter()
        .map(|value| format!("{value:.6}"))
        .collect();
    let analytic: Vec<String> = analytic_intercept
        .iter()
        .map(|value| format_general(*value, 6))
        .collect();
    say!(
        out,
        "  intercept: {} | {}",
        joined(&fitted),
        joined(&analytic)
    );
    say!(
        out,
        "Largest slope error {}, largest intercept error {}",
        scientific(slope_error, 1),
        scientific(intercept_error, 1)
    );
    for (output, value) in rms.iter().enumerate() {
        say!(
            out,
            "RMS residual of output {}: {}",
            output + 1,
            scientific(*value, 1)
        );
    }
    say!(
        out,
        "Noise changes the fit accuracy, not the equivalence. Agreement with the mapping says nothing about agreement \
         with an unseen physical system."
    );
    // Reference check of exact affine data: least squares recovers the analytic coefficients up to rounding.
    if scale == [0.0, 0.0] && (slope_error > 1e-9 || intercept_error > 1e-9) {
        return Err(DesignOptError::Numerical(
            "zero-noise affine data must recover the analytic coefficients".into(),
        ));
    }

    // The figure: observed outputs against mapping responses, one panel per output, with the identity line. The two
    // panels stand side by side, so each keeps the 640 x 480 panel size (a 1280 x 480 comparison).
    if out.folder().is_some() {
        let mut panels = Vec::new();
        for (output, residual) in rms.iter().enumerate() {
            let observed: Vec<f64> = measures.column(output).to_vec();
            let responses: Vec<f64> = mapped.column(output).to_vec();
            panels.push(surrogate_svg(
                &observed,
                &responses,
                None,
                &PlotOptions {
                    title: format!(
                        "output {}: RMS residual {}",
                        output + 1,
                        scientific(*residual, 1)
                    ),
                    x_label: format!("observed output {}", output + 1),
                    y_label: format!("mapping response {}", output + 1),
                    width: PANEL_SIZE[0],
                    height: PANEL_SIZE[1],
                    ..Default::default()
                },
            )?);
        }
        out.write_svg("mapping_parity.svg", &svg_grid(&panels, 2)?)?;
    }
    out.finish()
}
