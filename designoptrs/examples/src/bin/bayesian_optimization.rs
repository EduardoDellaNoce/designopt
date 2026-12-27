//! Which design offers the largest gain?
//!
//! Minimize (2x - 1.25)² on [0, 1]. Its minimum is zero at x = 0.625.
//! A Gaussian process predicts a cost and a standard deviation s. Let m be
//! the best observation minus the exploration offset and the predicted cost.
//! For positive s the probability of improvement is Phi(m/s). Here Phi is the
//! standard normal distribution function. Integrating the positive gain gives
//! m Phi(m/s) + s phi(m/s), where phi is the standard normal density.
//!
//! Each search starts with the same observations. Compare the first trials.
//! The lower panel scores candidates before measurement. The upper panel shows
//! the refitted model. Try a larger exploration offset. Does uncertainty matter more?
//!
//! Run `cargo run -p designopt-examples --bin bayesian_optimization` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};

use designopt_core::DesignBox;
use designopt_point::bayesian::{
    AcquisitionFunction, BayesianCallbacks, BayesianOptions, UncertaintyKind,
    bayesian_optimization_with_callbacks,
};
use designopt_point::population::PopulationProblem;
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn objective(x: ArrayView1<'_, f64>) -> f64 {
    (2. * x[0] - 1.25).powi(2)
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Which design offers the largest gain?")?
    else {
        return Ok(());
    };
    let out = run.start()?;

    let bounds = DesignBox::new(array![0.], array![1.])?;
    let options = BayesianOptions {
        initial_evaluations: 3,
        trial_batch_size: 12,
        max_iterations: 8,
        initial_exploration: 0.01,
        retain_trial_points: true,
        retain_surrogates: true,
        ..Default::default()
    };
    for (name, prefix, acquisition) in [
        (
            "Expected improvement",
            "expected_",
            AcquisitionFunction::ExpectedImprovement,
        ),
        (
            "Probability of improvement",
            "probability_",
            AcquisitionFunction::ProbabilityOfImprovement,
        ),
    ] {
        let mut measure = |x: ArrayView1<'_, f64>| Ok(objective(x));
        let mut problem = PopulationProblem::new(&mut measure, &bounds);
        let mut callbacks = BayesianCallbacks {
            acquisition_function: acquisition,
            ..Default::default()
        };
        let result = bayesian_optimization_with_callbacks(
            &mut problem,
            Some(array![[0.], [0.5], [1.]].view()),
            &mut ChaCha8Rng::seed_from_u64(7),
            &options,
            &mut callbacks,
        )?;
        explain_steps(&out, &result, &callbacks, name)?;

        let measured = objective(result.point.view());
        say!(
            out,
            "{}   {} objective rows   {} fits   {} scored rows",
            result.status.as_str(),
            result.counts.objective,
            result.model_fits,
            result.acquisition_rows
        );
        say!(
            out,
            "Best observed x = {:.6}   cost {measured:.6}   minimum 0 at x = 0.625",
            result.point[0]
        );
        if result.objective_value != Some(measured)
            || measured
                != result
                    .evaluated_objectives
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min)
        {
            return Err(DesignOptError::Numerical(
                "The result must be the best observation.".into(),
            ));
        }

        if out.folder().is_some() {
            show_search(
                &out,
                &result,
                &bounds,
                &mut callbacks.acquisition_function,
                prefix,
                name,
            )?;
        }
    }
    out.finish()
}

fn show_search(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::bayesian::BayesianOptimizationResult,
    bounds: &DesignBox,
    acquisition: &mut AcquisitionFunction<'_>,
    prefix: &str,
    name: &str,
) -> Result<()> {
    use designopt_examples::bayesian_progress::{
        BayesianProgressOptions, ObjectiveCurve, bayesian_history, bayesian_progress_1d,
    };
    let path = designopt_examples::gradient_views::recorded_path(
        result.initial_point.view(),
        result.initial_objective_value,
        result
            .history
            .iter()
            .map(|r| (r.iteration, r.point.view(), r.objective_value)),
    );
    let limits = designopt_point::PointBounds::new(array![0.], array![1.])?;
    designopt_examples::gradient_views::show_named_path(
        out, prefix, name, &path, &limits, objective,
    )?;
    let figure = designopt_plotting::FigureOptions {
        width: 640,
        height: 389,
        ..Default::default()
    };
    let history = designopt_plotting::bayesian_history_svg(
        &bayesian_history(result),
        &Default::default(),
        &figure,
    )?;
    let stem = prefix;
    out.write_svg(&format!("{stem}history.svg"), &history)?;
    // Read the saved models. Drawing these curves requires no new objective measurement.
    let frames = bayesian_progress_1d(
        result,
        bounds,
        None,
        acquisition,
        &BayesianProgressOptions {
            objective_curve: ObjectiveCurve::Omit,
            ..Default::default()
        },
        &figure,
    )?;
    out.write_replay(&format!("{prefix}model"), frames.len(), 0, |k| {
        Ok(frames[k].plot.clone())
    })?;
    Ok(())
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    result: &designopt_point::bayesian::BayesianOptimizationResult,
    callbacks: &BayesianCallbacks<'_>,
    name: &str,
) -> Result<()> {
    let first = &result.history[0];
    let model = first
        .previous_surrogate
        .as_ref()
        .expect("retained initial model");
    let prediction = model.predict(first.candidate_points.view(), UncertaintyKind::Latent)?;
    let mut winner = 0;
    for (i, &recorded) in first.predicted_improvement.iter().enumerate() {
        let margin = first.previous_best_value - first.exploration - prediction.mean()[i];
        let spread = prediction.standard_deviation()[i];
        let (chance, gain) = if spread > 0. {
            let z = margin / spread;
            let chance = designopt_surrogate::normal_cdf(z);
            let density = (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
            (chance, margin * chance + spread * density)
        } else {
            (f64::from(margin > 0.), margin.max(0.))
        };
        let score = if matches!(
            callbacks.acquisition_function,
            AcquisitionFunction::ExpectedImprovement
        ) {
            gain
        } else {
            chance
        };
        if (score - recorded).abs() > 1e-9 {
            return Err(DesignOptError::Numerical(
                "The first acquisition score disagrees with the normal prediction.".into(),
            ));
        }
        if recorded > first.predicted_improvement[winner] {
            winner = i;
        }
    }
    if first.candidate_points.row(winner) != first.evaluated_points.row(0) {
        return Err(DesignOptError::Numerical(
            "The first measurement must maximize the candidate score.".into(),
        ));
    }
    say!(
        out,
        "{name}   largest score {:.6} at x = {:.6}",
        first.predicted_improvement[winner],
        first.candidate_points[[winner, 0]]
    );
    say!(
        out,
        "Predicted cost {:.6}   deviation {:.6}   measured {:.6}",
        prediction.mean()[winner],
        prediction.standard_deviation()[winner],
        first.evaluated_objectives[0]
    );
    Ok(())
}
