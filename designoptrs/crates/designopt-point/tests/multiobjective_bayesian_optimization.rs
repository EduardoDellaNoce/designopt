//! Acquisition rankings, callback costs and archive evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::bayesian::expected_improvement;
use designopt_point::benchmarks::zdt;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::hypervolume::pareto_hypervolume;
use designopt_point::multiobjective_bayesian_optimization::{
    MultiobjectiveBayesianAcquisition::Ehvi, MultiobjectiveBayesianIteration,
    MultiobjectiveBayesianOptions, multiobjective_bayesian_optimization,
};
use designopt_point::population::{ParetoProblem, RowBatchMultiObjective};
use designopt_point::{EvaluationBudget, EvaluationLedger, OptimizationStatus};
use ndarray::{ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    max_evaluations: usize,
    status: String,
    objective: usize,
    model_fits: usize,
    acquisition_rows: usize,
    final_hypervolume: f64,
    history: Vec<Step>,
}

#[derive(Deserialize)]
struct Step {
    trial_points: Vec<Vec<f64>>,
    predicted_improvement: Vec<f64>,
}

/// With only one unobserved integer, the acquisition and budget stops are deterministic.
#[test]
fn g135_multiobjective_bayesian_reference() -> Result<()> {
    let reference: Reference = serde_json::from_str(include_str!(
        "data/reference-vectors/G135-multiobjective-bayesian.json"
    ))
    .unwrap();
    let bounds = DesignBox::new(array![0.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], 2.0 - x[0]]);
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    for case in reference.cases {
        let options = MultiobjectiveBayesianOptions {
            acquisition: Ehvi,
            initial_evaluations: 2,
            trial_batch_size: 3,
            max_iterations: 2,
            max_evaluations: Some(case.max_evaluations),
            hypervolume_reference_point: Some(array![3.0, 3.0]),
            fit_hyperparameters: false,
            ..Default::default()
        };
        let result = multiobjective_bayesian_optimization(
            &mut problem,
            Some(array![[1.0], [2.0]].view()),
            &mut ChaCha8Rng::seed_from_u64(4),
            &options,
            None,
        )?;
        assert_eq!(result.status.as_str(), case.status);
        assert!(!result.success);
        assert_eq!(result.counts.objective, case.objective);
        assert_eq!(result.model_fits, case.model_fits);
        assert_eq!(result.acquisition_rows, case.acquisition_rows);
        assert_eq!(result.final_hypervolume, Some(case.final_hypervolume));
        assert_eq!(result.history.len(), case.history.len());
        for (step, expected) in result.history.iter().zip(case.history) {
            assert_eq!(
                step.trial_points
                    .rows()
                    .into_iter()
                    .map(|x| x.to_vec())
                    .collect::<Vec<_>>(),
                expected.trial_points
            );
            assert_eq!(
                step.predicted_improvement.len(),
                expected.predicted_improvement.len()
            );
            for (gain, target) in step
                .predicted_improvement
                .iter()
                .zip(expected.predicted_improvement)
            {
                assert!((gain - target).abs() <= 1e-10, "{gain} vs {target}");
            }
        }
    }
    Ok(())
}

/// Changing weights must rescore earlier observations before selecting the next trial.
#[test]
fn parego_refits_every_response_and_selects_expected_improvement() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok(array![100.0 * x[0], (1.0 - x[0]).powi(2), 1.0]);
    let options = MultiobjectiveBayesianOptions {
        initial_evaluations: 3,
        trial_batch_size: 16,
        max_iterations: 2,
        ..Default::default()
    };
    let result = multiobjective_bayesian_optimization(
        &mut ParetoProblem::new(&mut objective, &bounds),
        Some(array![[0.0], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert_eq!((result.model_fits, result.counts.subproblems), (2, 2));
    assert_ne!(result.history[0].weights, result.history[1].weights);
    for step in &result.history {
        let weights = step.weights.as_ref().unwrap();
        assert!((weights.sum() - 1.0).abs() < 1e-14);
        let model = &step.surrogates[0];
        assert_eq!(model.training_values().len(), step.population.nrows() - 1);
        let mut best = f64::INFINITY;
        for (row, value) in step
            .population_objectives
            .rows()
            .into_iter()
            .zip(model.training_values())
        {
            let a = weights[0] * row[0] / 100.0;
            let b = weights[1] * row[1];
            let score = a.max(b) + 0.05 * (a + b);
            assert!((value - score).abs() < 1e-14);
            best = best.min(*value);
        }
        let gains = expected_improvement(step.trial_points.view(), model, best, 0.0)?;
        assert_eq!(step.predicted_improvement, gains);
        let selected = gains
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(step.offspring.row(0), step.trial_points.row(selected));
        assert_eq!(
            step.log_marginal_likelihoods[0],
            model.log_marginal_likelihood()
        );
    }
    Ok(())
}

/// Endpoint boxes overlap. Inclusion-exclusion must count their intersection only once.
#[test]
fn planar_gain_matches_inclusion_exclusion_on_zdt1() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 0.0])?;
    let mut objective = RowBatchMultiObjective::new(|x: ArrayView2<'_, f64>| zdt(x, 1));
    let options = MultiobjectiveBayesianOptions {
        acquisition: Ehvi,
        initial_evaluations: 2,
        trial_batch_size: 12,
        max_iterations: 2,
        hypervolume_reference_point: Some(array![1.5, 1.5]),
        ..Default::default()
    };
    let result = multiobjective_bayesian_optimization(
        &mut ParetoProblem::new(&mut objective, &bounds),
        Some(array![[0.0, 0.0], [1.0, 0.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(8),
        &options,
        None,
    )?;
    assert_eq!(
        (result.counts.objective, result.counts.objective_batches),
        (4, 3)
    );
    assert_eq!(result.pareto_designs.nrows(), 4);
    let first = &result.history[0];
    let length = |axis: usize, threshold| {
        expected_improvement(
            first.trial_points.view(),
            &first.surrogates[axis],
            threshold,
            0.0,
        )
    };
    let (x0, x1, xr) = (length(0, 0.0)?, length(0, 1.0)?, length(0, 1.5)?);
    let (y0, y1, yr) = (length(1, 0.0)?, length(1, 1.0)?, length(1, 1.5)?);
    let exact =
        &xr * &yr - (&xr - x0) * (&yr - &y1) - (&xr - &x1) * (&yr - y0) + (&xr - x1) * (&yr - y1);
    for (gain, target) in first.predicted_improvement.iter().zip(exact) {
        assert!((gain - target).abs() < 1e-13);
    }
    assert_eq!(result.final_hypervolume, result.history[1].hypervolume);
    Ok(())
}

/// Sampled EHVI requires explicit opt-in. Model retention must not change its random draws.
#[test]
fn sampled_gain_replays_and_keeps_exact_volumes_after_thinning() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], x[0].powi(2), x[0] + 1.0]);
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    let initial = array![[0.4], [0.8]];
    let mut options = MultiobjectiveBayesianOptions {
        acquisition: Ehvi,
        initial_evaluations: 2,
        trial_batch_size: 3,
        fit_hyperparameters: false,
        history_limit: Some(1),
        ..Default::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let error = multiobjective_bayesian_optimization(
        &mut problem,
        Some(initial.view()),
        &mut rng,
        &options,
        None,
    )
    .unwrap_err();
    assert!(error.to_string().contains("monte_carlo_samples"));
    options.monte_carlo_samples = Some(16384);
    let mut seen = Vec::new();
    for retain in [true, false] {
        options.retain_surrogates = retain;
        let mut stop = |step: &MultiobjectiveBayesianIteration| {
            seen.push(step.clone());
            step.iteration == 2
        };
        let result = multiobjective_bayesian_optimization(
            &mut problem,
            Some(initial.view()),
            &mut rng,
            &options,
            Some(&mut stop),
        )?;
        assert_eq!(result.status, OptimizationStatus::Stopped);
        assert_eq!(
            (result.n_iterations, result.history.len(), result.model_fits),
            (2, 1, 6)
        );
        let reference = result.hypervolume_reference_point.unwrap();
        assert_eq!(
            result.final_hypervolume,
            pareto_hypervolume(result.pareto_objectives.view(), reference.view())?
        );
        rng = result.initial_rng_state.unwrap();
    }
    assert_eq!(seen.len(), 4);
    for (first, replay) in seen[..2].iter().zip(&seen[2..]) {
        assert_eq!(first.predicted_improvement, replay.predicted_improvement);
        assert_eq!(first.population, replay.population);
        assert!(replay.surrogates.is_empty());
        assert_eq!(replay.log_marginal_likelihoods.len(), 3);
    }
    // A single initial row dominates the other. Remove the expected overlap
    // of its box with the trial's box from the full expected volume.
    let first = &seen[0];
    let mut total = ndarray::Array1::<f64>::ones(first.trial_points.nrows());
    let mut overlap = total.clone();
    for (j, model) in first.surrogates.iter().enumerate() {
        let low = first.population_objectives[[0, j]];
        let high = first.population_objectives[[1, j]];
        let length = expected_improvement(
            first.trial_points.view(),
            model,
            high + 0.1 * (high - low),
            0.0,
        )?;
        total *= &length;
        overlap *= &(length - expected_improvement(first.trial_points.view(), model, low, 0.0)?);
    }
    let exact = total - overlap;
    let tolerance = 0.1 * exact.iter().copied().fold(0.0, f64::max);
    for (score, expected) in first.predicted_improvement.iter().zip(exact) {
        assert!((score - expected).abs() <= tolerance);
    }
    Ok(())
}

/// Denied observations and denied final checks must keep distinct evidence.
#[test]
fn partial_budget_charges_callbacks_and_preserves_the_observed_archive() -> Result<()> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], x[0].powi(2)]);
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1.0 - x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    problem.integer_variables = vec![0];
    for cap in 0..=5 {
        let options = MultiobjectiveBayesianOptions {
            acquisition: Ehvi,
            initial_evaluations: 2,
            trial_batch_size: 3,
            max_iterations: 1,
            max_evaluations: Some(5),
            evaluation_ledger: Some(EvaluationLedger::new(EvaluationBudget { total: Some(cap) })),
            ..Default::default()
        };
        let result = multiobjective_bayesian_optimization(
            &mut problem,
            Some(array![[0.0], [0.0]].view()),
            &mut ChaCha8Rng::seed_from_u64(5),
            &options,
            None,
        )?;
        assert_eq!(
            result.status,
            if cap == 5 {
                OptimizationStatus::MaxIterations
            } else {
                OptimizationStatus::MaxEvaluations
            }
        );
        assert_eq!(result.counts.total(), cap);
        assert_eq!(result.counts.objective, cap.div_ceil(2).min(2));
        assert_eq!(result.model_fits, if cap < 3 { 0 } else { 2 });
        assert_eq!(result.counts.subproblems, usize::from(cap >= 3));
        assert_eq!(result.n_iterations, usize::from(cap >= 4));
        assert_eq!(result.qualification_available, matches!(cap, 2 | 3 | 5));
        assert_eq!(result.final_population_constraints.is_some(), cap >= 2);
        if cap >= 4 {
            assert_eq!(result.solver_status, OptimizationStatus::MaxIterations);
            assert_eq!(result.pareto_designs, array![[1.0]]);
            assert_eq!(result.hypervolume_reference_point, Some(array![1.0, 1.0]));
            assert_eq!(result.feasible, (cap == 5).then_some(true));
            assert_eq!(result.final_hypervolume, (cap == 5).then_some(0.0));
            let observations = result.final_population_constraints.unwrap();
            assert_eq!(observations[0].inequality, array![1.0]);
            assert_eq!(observations[1].inequality, array![0.0]);
        }
    }
    Ok(())
}

/// Sampling cannot change an exact planar acquisition or a ParEGO score.
#[test]
fn invalid_options_name_the_offending_field() -> Result<()> {
    let mut options = MultiobjectiveBayesianOptions {
        augmentation: f64::INFINITY,
        ..Default::default()
    };
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("augmentation")
    );
    options.augmentation = 0.05;
    options.monte_carlo_samples = Some(20);
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("monte_carlo_samples")
    );
    options.acquisition = Ehvi;
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(array![x[0], x[0]]);
    let error = multiobjective_bayesian_optimization(
        &mut ParetoProblem::new(&mut objective, &bounds),
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        None,
    )
    .unwrap_err();
    assert!(error.to_string().contains("monte_carlo_samples"));
    Ok(())
}
