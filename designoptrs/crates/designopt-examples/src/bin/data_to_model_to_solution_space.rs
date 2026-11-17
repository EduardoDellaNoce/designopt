//! Fit a surrogate to noisy data, search a solution box with it, and check the box on the true system.
//! From `designoptrs`: `cargo run -p designopt-examples --bin data_to_model_to_solution_space`.
//!
//! The data come from a two-measure affine system on `[-1, 1]^3` plus Gaussian noise.
//! A cross-validated linear surrogate predicts both measures. Box search uses only that surrogate.
//! The final check draws new designs inside the box and evaluates the noise-free system.
//! It measures how many designs of the box are good. This purity is a Monte Carlo estimate, not a proof.
//!
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluation, DesignEvaluator, DesignOptError, Result,
    sample_box,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_sso::evaluation::{FastForwardEvaluator, PredictionGroup, PredictionRange};
use designopt_sso::{
    BoxSsoOptions, PurityRegion, estimate_solution_space_purity, optimize_box_seeded,
};
use designopt_surrogate::{
    CrossValidationOptions, LinearOptions, LinearSurrogate, PredictionModel, cross_validate,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Accepted interval of both measures.
const LOWER: f64 = 0.70;
const UPPER: f64 = 1.30;

/// Return the two noise-free affine measures of each three-variable design row.
/// Both columns are dimensionless. They constrain different directions of the design space.
fn noise_free_system(designs: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((designs.nrows(), 2), |(row, column)| {
        let x = designs.row(row);
        if column == 0 {
            1.0 + 0.8 * x[0] + 0.25 * x[1] - 0.2 * x[2]
        } else {
            1.0 - 0.3 * x[0] + 0.7 * x[1] + 0.4 * x[2]
        }
    })
}

/// Draw one standard normal value with the Box-Muller transform, which maps two uniform draws to a Gaussian one.
fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u: f64 = 1.0 - rng.random::<f64>();
    let v: f64 = rng.random();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Return the deficit of each measure: positive above `UPPER` or below `LOWER`, zero or negative inside.
/// A design is good when both deficits are nonpositive. The system has no physical feasibility requirement.
fn deficits(measures: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficit = measures.mapv(|m| (LOWER - m).max(m - UPPER));
    DesignEvaluation::new(deficit, Array2::zeros((measures.nrows(), 0)))
}

/// Run the data-to-model-to-solution-space workflow with one seeded generator.
fn main() -> Result<()> {
    let out = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    )?
    .start()?;
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let domain = DesignBox::new(Array1::from_elem(3, -1.0), Array1::from_elem(3, 1.0))?;

    // Data: noisy measurements of the true system at 80 uniform designs.
    let designs = sample_box(&domain, 80, &mut rng)?;
    let mut measures = noise_free_system(designs.view());
    measures.mapv_inplace(|m| m + 0.025 * standard_normal(&mut rng));

    // Model: five-fold cross-validation reports prediction error on withheld data and returns the final fit.
    let validation = cross_validate(
        || LinearSurrogate::new(LinearOptions::default()),
        designs.view(),
        measures.view(),
        &CrossValidationOptions {
            seed: 4,
            ..Default::default()
        },
    )?;
    say!(
        out,
        "Cross-validation RMSE per measure: {:?}",
        validation.metrics.rmse
    );
    // The default `refit_all_rows` keeps the final all-rows fit, so the model is always present here.
    let model = validation.model.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput("cross-validation kept no all-rows model".into())
    })?;
    let policy = DeficitConversionPolicy {
        lower_limit: Some(array![LOWER, LOWER]),
        upper_limit: Some(array![UPPER, UPPER]),
        ..Default::default()
    };
    let performance = PredictionGroup::new(
        |samples| Ok(model.predict(samples)?.mean),
        policy,
        PredictionRange::Unrestricted,
    )?;
    let physical = PredictionGroup::default_deficit(Array1::zeros(0))?;
    let mut surrogate = FastForwardEvaluator::new(performance, physical);

    // Seed: of 2000 candidate designs, choose the one with the largest margin to the requirement limits.
    let candidates = sample_box(&domain, 2000, &mut rng)?;
    let candidate_deficits = surrogate.evaluate(candidates.view())?;
    let worst = candidate_deficits
        .performance_deficit()
        .map_axis(Axis(1), |row| row.iter().copied().fold(f64::MIN, f64::max));
    let best = (0..worst.len())
        .min_by(|a, b| worst[*a].total_cmp(&worst[*b]))
        .expect("2000 candidates");
    let seed_design = candidates.row(best).to_owned();
    say!(
        out,
        "Seed design: {seed_design}; worst surrogate deficit: {:.4}",
        worst[best]
    );

    // Search: grow a box from the zero-volume seed box, using only the surrogate.
    let initial = DesignBox::new(seed_design.clone(), seed_design)?;
    let options = BoxSsoOptions {
        number_samples: 200,
        maximum_iterations: Some(8),
        ..Default::default()
    };
    let result = optimize_box_seeded(&mut surrogate, &initial, &domain, &options, 4)?;
    let candidate = &result.candidate_box;
    say!(
        out,
        "Termination: {:?}; iterations: {}; surrogate rows: {}",
        result.termination_reason,
        result.n_iterations,
        result.evaluated_rows
    );
    say!(
        out,
        "Solution box: {} to {}",
        candidate.lower(),
        candidate.upper()
    );

    // Check: new designs in the box, judged by the noise-free system instead of the surrogate.
    let mut truth = |samples: ArrayView2<'_, f64>| deficits(noise_free_system(samples).view());
    let estimate =
        estimate_solution_space_purity(&mut truth, PurityRegion::Box(candidate), 5000, &mut rng)?;
    match estimate {
        Some(estimate) => say!(
            out,
            "Independent noise-free purity: {:.4}; 95 percent Wilson interval: {:?}",
            estimate.empirical_purity.unwrap_or(f64::NAN),
            estimate.purity_interval
        ),
        None => say!(
            out,
            "Independent purity: unavailable, no draw was requested"
        ),
    }
    out.finish()
}
