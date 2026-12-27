//! Check the Parzen search split, candidate scores and observation budget.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::{PI, SQRT_2};

use designopt_core::Result;
use designopt_point::benchmarks::branin;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::tree_parzen_estimator::{
    TreeParzenEstimatorIteration, TreeParzenEstimatorOptions, tree_parzen_estimator,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationOptions, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, Axis, array};

/// A seeded search can approach the Branin minimum without certifying it.
#[test]
fn seeded_branin_search_replays_through_the_last_budget_row() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(branin(x.insert_axis(Axis(0)))?[0]);
    let bounds = PointBounds::new(array![-5., 0.], array![10., 15.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0., 1.].view());
    let options = TreeParzenEstimatorOptions {
        seed: 42,
        history_stride: 10,
        ..Default::default()
    };
    let result = tree_parzen_estimator(&mut problem, &options, None)?;
    let value = result.objective_value.unwrap();
    assert!(
        (value - 10.0 / (8.0 * PI)).abs() < 0.1,
        "Branin merit {value}"
    );
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, options.max_evaluations);
    assert_eq!(
        result.n_iterations,
        options.max_evaluations - options.n_startup
    );
    assert_eq!(result.model_fits, 2 * result.n_iterations);
    assert_eq!(result.counts.subproblems, result.model_fits);
    assert_eq!(
        result.acquisition_rows,
        options.n_candidates * result.n_iterations
    );
    assert_eq!(
        result.history.last().unwrap().iteration,
        result.n_iterations
    );
    assert!(
        result
            .observed_points
            .outer_iter()
            .all(|x| problem.bounds.contains(x))
    );
    let replay = tree_parzen_estimator(
        &mut problem,
        &TreeParzenEstimatorOptions {
            retain_history: false,
            ..options
        },
        None,
    )?;
    assert!(replay.history.is_empty());
    assert_eq!(replay.n_iterations, result.n_iterations);
    assert_eq!(replay.observed_points, result.observed_points);
    Ok(())
}

/// A penalty can reverse the ranking, and only the first largest integer mass ratio gets a trial.
#[test]
fn integer_scores_use_bin_masses_and_penalized_ranks() -> Result<()> {
    let mut seen = Vec::new();
    let mut objective = |x: ArrayView1<'_, f64>| {
        seen.push(x[0]);
        Ok(x[0])
    };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![102. - x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?;
    let bounds = PointBounds::new(array![99.2], array![102.9])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![100.].view());
    problem.initial_design = array![[100.], [102.]];
    problem.integer_variables = vec![0];
    problem.constraints = Some(&mut constraints);
    let options = TreeParzenEstimatorOptions {
        seed: 7,
        n_startup: 2,
        max_evaluations: 7,
        evaluation: EvaluationOptions {
            inequality_merit_weight: array![2.],
            ..Default::default()
        },
        ..Default::default()
    };
    let result = tree_parzen_estimator(&mut problem, &options, None)?;
    let step = &result.history[0];
    assert_eq!(step.ranked_indices, [1, 0]);
    assert_eq!(step.split_index, 1);
    let candidates = step.candidate_points.as_ref().unwrap().column(0);
    let scores = step.log_ratios.as_ref().unwrap();
    assert_eq!(candidates.len(), options.n_candidates);
    assert_eq!(scores.len(), candidates.len());

    // Both groups mix one endpoint kernel with the same prior at the box center.
    for (&x, &score) in candidates.iter().zip(scores) {
        assert!(x.fract() == 0.0 && (100.0..=102.0).contains(&x));
        let mass = |center: f64, deviation: f64| {
            let cumulative = |edge: f64| libm::erf((edge - center) / (SQRT_2 * deviation));
            (cumulative(x + 0.5) - cumulative(x - 0.5)) / (cumulative(102.5) - cumulative(99.5))
        };
        let prior = mass(101., 3.);
        let ratio = (mass(102., 1.) + prior) / (mass(100., 1.) + prior);
        assert!((score - ratio.ln()).abs() < 1e-14);
    }
    assert_eq!(
        step.trial_index,
        candidates.iter().position(|&x| x == 102.0).unwrap()
    );
    assert_eq!(seen, [100., 102., 102.]);
    assert_eq!((result.counts.objective, result.counts.constraints), (3, 3));
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.final_constraints.unwrap().inequality, array![0.]);
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    Ok(())
}

/// Ties preserve observation order and history thinning cannot hide trials from the callback.
#[test]
fn tied_merits_keep_stable_quantiles_through_thinning() -> Result<()> {
    let mut objective = |_: ArrayView1<'_, f64>| Ok(0.);
    let bounds = PointBounds::new(array![-1., -2.], array![1., 2.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0., 0.].view());
    problem.integer_variables = vec![1];
    let options = TreeParzenEstimatorOptions {
        gamma: 0.25,
        n_startup: 4,
        multivariate: false,
        seed: 3,
        history_limit: Some(1),
        retain_candidates: false,
        ..Default::default()
    };
    let mut splits = Vec::new();
    let mut stop = |step: &TreeParzenEstimatorIteration| {
        assert!(
            step.ranked_indices
                .iter()
                .copied()
                .eq(0..3 + step.iteration)
        );
        assert!(step.candidate_points.is_none() && step.log_ratios.is_none());
        splits.push(step.split_index);
        step.iteration == 3
    };
    let result = tree_parzen_estimator(&mut problem, &options, Some(&mut stop))?;
    assert_eq!(splits, [1, 2, 2]);
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, 3);
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.history[0].iteration, 3);
    assert!(
        result
            .observed_points
            .outer_iter()
            .all(|x| problem.bounds.contains(x) && x[1].fract() == 0.)
    );
    Ok(())
}

/// A single finite design leaves the upper group empty even after repeated rejections.
#[test]
fn rejected_trials_leave_the_prior_as_the_upper_density() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(if x[0] == 0. { 0. } else { f64::INFINITY });
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows).with_rejection();
    let bounds = PointBounds::new(array![-1.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    problem.constraints = Some(&mut constraints);
    problem.initial_design = array![[1.], [0.]];
    let options = TreeParzenEstimatorOptions {
        n_startup: 2,
        n_candidates: 1,
        max_iterations: 2,
        ..Default::default()
    };
    let result = tree_parzen_estimator(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert_eq!(result.observed_points, array![[0.]]);
    assert_eq!(result.counts.objective, 4);
    assert_eq!(result.history.len(), 2);
    for step in result.history {
        assert_eq!(step.ranked_indices, [0]);
        assert_eq!(step.split_index, 1);
        assert!(step.log_ratios.unwrap()[0].is_finite());
        assert_eq!(step.trial_value, f64::INFINITY);
    }
    Ok(())
}

/// A partial startup cannot bypass validation of integer coordinates or half-unit edges.
#[test]
fn invalid_integer_domains_fail_before_callbacks() -> Result<()> {
    let mut unexpected =
        |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("unexpected evaluation") };
    let bounds = PointBounds::new(array![0.], array![2.0_f64.powi(52)])?;
    let mut problem = PointProblem::new(&mut unexpected, bounds, array![0.].view());
    let options = TreeParzenEstimatorOptions {
        max_evaluations: 1,
        ..Default::default()
    };
    for (column, field) in [(0, "Integer"), (1, "integer_variables")] {
        problem.integer_variables = vec![column];
        let error = tree_parzen_estimator(&mut problem, &options, None).unwrap_err();
        assert!(error.to_string().contains(field));
    }
    Ok(())
}

/// Invalid quantiles and undersized batches identify the offending field.
#[test]
fn invalid_split_and_batch_options_name_the_field() {
    for (gamma, n_startup, n_candidates, field) in [
        (0.3, 2, 1, "gamma"),
        (0.1, 1, 1, "n_startup"),
        (0.1, 2, 0, "n_candidates"),
    ] {
        let options = TreeParzenEstimatorOptions {
            gamma,
            n_startup,
            n_candidates,
            ..Default::default()
        };
        assert!(options.validate().unwrap_err().to_string().contains(field));
    }
}
