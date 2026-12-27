//! How can one surrogate explore a whole front?
//!
//! Pareto efficient global optimization (ParEGO) draws new weights at each step.
//! A design x on the integers from zero to nine has costs 1 + x and 10 - x²/9.
//! They move in opposite directions, so all ten designs are nondominated.
//!
//! Scale observed costs to [0, 1] and multiply by the weights. The larger term
//! plus a fraction of their sum rewards improvements in both costs. A Gaussian
//! process predicts this score. The largest expected decrease wins a measurement.
//! The next weights change the score. Compare coverage using measured pairs.
//! Try a different seed. How does the first weight change the first evaluation?
//!
//! Run `cargo run -p designopt-examples --bin parego` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};

use designopt_core::DesignBox;
use designopt_point::{
    bayesian::expected_improvement,
    multiobjective_bayesian_optimization::{
        MultiobjectiveBayesianAcquisition, MultiobjectiveBayesianOptions,
        multiobjective_bayesian_optimization,
    },
    population::ParetoProblem,
};
use ndarray::{ArrayView1, Axis, Slice, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "How can one surrogate explore a whole front?",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![0.0], array![9.0])?;
    let mut costs = |point: ArrayView1<'_, f64>| {
        let x = point[0];
        Ok(array![1.0 + x, 10.0 - x.powi(2) / 9.0])
    };
    let mut problem = ParetoProblem::new(&mut costs, &bounds);
    problem.integer_variables = vec![0];
    let options = MultiobjectiveBayesianOptions {
        acquisition: MultiobjectiveBayesianAcquisition::ParEgo,
        initial_evaluations: 3,
        trial_batch_size: 64,
        max_iterations: 5,
        hypervolume_reference_point: Some(array![11.0, 11.0]),
        ..Default::default()
    };
    let full = multiobjective_bayesian_optimization(
        &mut problem,
        Some(array![[0.0], [3.0], [9.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(4),
        &options,
        None,
    )?;

    explain_steps(&out, &options, &full)?;

    let exact: f64 = (0..=9).map(|x| 1. + f64::from(x * x) / 9.).sum();
    let area = full
        .final_hypervolume
        .ok_or_else(|| DesignOptError::Numerical("Expected a checked hypervolume.".into()))?;
    say!(
        out,
        "Full search {}   {} objective rows   {} model fits   {} scored candidates",
        full.status.as_str(),
        full.counts.objective,
        full.model_fits,
        full.acquisition_rows
    );
    say!(out, "Observed area {area:.6}   complete area {exact:.6}");
    if area > exact + 1e-10 || full.pareto_designs.nrows() != full.counts.objective {
        return Err(DesignOptError::Numerical(
            "Expected one tradeoff per measured design.".into(),
        ));
    }

    if out.folder().is_some() {
        let side = designopt_examples::PANEL_SIZE[0] / 2;
        let front = designopt_plotting::pareto_archive_svg(
            &designopt_plotting::ParetoArchiveData {
                pareto_designs: full.pareto_designs.view(),
                pareto_objectives: full.pareto_objectives.view(),
                final_population_objectives: Some(full.final_population_objectives.view()),
                lower_bounds: &[0.],
                upper_bounds: &[9.],
            },
            &Default::default(),
            &designopt_plotting::FigureOptions {
                width: side,
                height: side,
                ..Default::default()
            },
        )?;
        out.write_svg("front.svg", &front)?;
    }

    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    options: &MultiobjectiveBayesianOptions,
    full: &designopt_point::multiobjective_bayesian_optimization::MultiobjectiveBayesianResult,
) -> Result<()> {
    let first = &full.history[0];
    let weights = first.weights.as_ref().expect("ParEGO weights");
    let values = first
        .population_objectives
        .slice_axis(Axis(0), Slice::from(..first.training_sample_count));
    let low = values.fold_axis(Axis(0), f64::INFINITY, |a, b| a.min(*b));
    let high = values.fold_axis(Axis(0), f64::NEG_INFINITY, |a, b| a.max(*b));
    let weighted = (&values - &low) / (&high - &low) * weights;
    let scores = weighted.map_axis(Axis(1), |row| {
        row[0].max(row[1]) + options.augmentation * row.sum()
    });
    let best = scores.iter().copied().fold(f64::INFINITY, f64::min);
    let gains = expected_improvement(first.trial_points.view(), &first.surrogates[0], best, 0.)?;
    let winner = (0..gains.len())
        .max_by(|&a, &b| gains[a].total_cmp(&gains[b]))
        .expect("new trials");
    if (&gains - &first.predicted_improvement)
        .iter()
        .any(|g| g.abs() > 1e-9)
        || first.trial_points.row(winner) != first.offspring.row(0)
    {
        return Err(DesignOptError::Numerical(
            "The scalarized first scores must predict the measured design.".into(),
        ));
    }
    say!(
        out,
        "First weights {weights:.4}   scaled scores {scores:.4}"
    );
    say!(
        out,
        "Expected gain {:.6e} at x = {}   measured costs {}",
        gains[winner],
        first.trial_points[[winner, 0]],
        first.offspring_objectives.row(0)
    );
    Ok(())
}
