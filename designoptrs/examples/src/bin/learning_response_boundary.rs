//! Add native model observations near an uncertain requirement boundary and retain explicit learning work.
//! From `designoptrs`: `cargo run -p designopt-examples --bin learning_response_boundary -- --diagnostics`.
//! A plain run saves its console lines and `learned_boundary.svg` in a new run folder below `RESULTS`,
//! then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//! `--diagnostics` retains the learning history and prints one line per round. `--help` lists the options.
//!
//! Problem: learn the dimensionless response `y = x^2` on `[-1, 1]` with the requirement `y <= 0.25`. The exact
//! acceptable interval is `[-0.5, 0.5]`, so the requirement boundary lies at `x = -0.5` and `x = 0.5`.
//!
//! Method: active learning fits a Gaussian-process surrogate to three initial observations at `x = -1, 0, 1`. Each
//! of six rounds predicts a fresh random pool of 128 candidates, ranks the uncertain locations near the limit,
//! evaluates one selected design, and refits. The run uses at most nine response rows. The surrogate keeps one
//! kernel and one trend family, so the lesson isolates the boundary sampling.
//!
//! Output: the stop reason, the completed rounds, the response rows, the model fits, and the elapsed time. Then the
//! root-mean-square error and the classification errors of the surrogate mean on a fixed grid of 200 midpoints. The
//! figure compares the predicted and the true responses on that grid, with the predicted standard deviation.
//!
//! Limits: acquisition scores guide the learning; they do not certify the classification. A finite random pool can
//! miss a better acquisition location, and a larger pool spends more prediction work. Change `candidate_count` or
//! `iterations` and compare the classification errors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{FigureColumn, FigureShape};
use designopt_plotting::{AxesOptions, FigureOptions, surrogate_svg};
use designopt_surrogate::{
    GaussianProcessOptions, GaussianProcessSurrogate, LearningRunOptions, LimitCandidateStrategy,
    PredictionModel, ResponseLimits, regression_metrics, train_active,
};
use ndarray::{Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Add native model observations near an uncertain \
     requirement boundary and retain explicit learning work.";

/// Learn the boundary of the file-header problem, then validate the surrogate on a fixed grid.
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
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = array![[-1.0], [0.0], [1.0]];
    let mut strategy = LimitCandidateStrategy {
        limits: ResponseLimits::broadcast(f64::NEG_INFINITY, 0.25, 1)?,
        exploration_factor: 2.0,
        candidate_count: 128,
        retain_candidates: out.diagnostics(),
    };
    let options = LearningRunOptions {
        iterations: 6,
        initial_evaluations: 3,
        batch_size: 1,
        max_evaluations: Some(9),
        retain_history: out.diagnostics(),
        retain_training_snapshots: out.diagnostics(),
        ..Default::default()
    };
    let result = train_active(
        || {
            // Keep one kernel and trend family so this lesson isolates boundary sampling.
            // General Gaussian defaults also compare model families before fitting each output.
            GaussianProcessSurrogate::new(GaussianProcessOptions {
                kernel_candidates: None,
                basis_candidates: None,
                retain_history: out.diagnostics(),
                ..Default::default()
            })
        },
        |samples| Ok(samples.mapv(|value| value * value)),
        &domain,
        initial.view(),
        &mut strategy,
        &options,
        &mut ChaCha8Rng::seed_from_u64(31),
    )?;
    say!(
        out,
        "Learning termination: {:?}; completed rounds: {}; actual response rows: {}; fits: {}; elapsed {:.6} seconds",
        result.stop_reason,
        result.completed_rounds,
        result.evaluated_rows,
        result.model_fits,
        result.elapsed_seconds
    );
    let model = result
        .model
        .as_ref()
        .ok_or_else(|| DesignOptError::Evaluation("learning returned no fitted model".into()))?;
    let validation = Array2::from_shape_fn((200, 1), |(row, _)| -0.995 + row as f64 * 0.01);
    let truth = validation.mapv(|x| x * x);
    let prediction = model.predict(validation.view())?;
    let metrics = regression_metrics(truth.view(), prediction.mean.view(), None, None)?;
    let classification_errors = truth
        .iter()
        .zip(prediction.mean.iter())
        .filter(|(observed, estimated)| (**observed <= 0.25) != (**estimated <= 0.25))
        .count();
    say!(
        out,
        "Fixed midpoint-grid root-mean-square error: {:.6e}; classification errors: {classification_errors}/200",
        metrics.rmse[0]
    );
    say!(
        out,
        "Exact acceptable interval: [-0.5, 0.5]. Finite validation does not certify the entire interval."
    );
    if let Some(history) = &result.history {
        for record in history {
            say!(
                out,
                "Round {}: designs {}, response rows {}, fits {}",
                record.iteration,
                record.selection.designs,
                record.evaluated_rows,
                record.model_fits
            );
        }
    }
    if out.folder().is_some() {
        let observed = truth.column(0).to_vec();
        let predicted = prediction.mean.column(0).to_vec();
        let deviation = prediction
            .standard_deviation
            .as_ref()
            .map(|values| values.column(0).to_vec());
        out.write_svg(
            "learned_boundary.svg",
            &surrogate_svg(
                &observed,
                &predicted,
                deviation.as_deref(),
                &FigureOptions {
                    title: "Response validation after sequential learning".into(),
                    ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
                },
                &AxesOptions::default(),
            )?,
        )?;
    }
    out.finish()
}
