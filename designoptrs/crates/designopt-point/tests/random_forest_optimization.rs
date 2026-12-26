//! Check forest search decisions, improvement scores and callback accounting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::random_forest_optimization::{
    RandomForestIteration, RandomForestOptions, RandomForestSource, random_forest_optimization,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationOptions, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use std::f64::consts::{PI, SQRT_2};

/// A local step must reach the only new integer even when a uniform draw repeats a start.
#[test]
fn distinct_local_starts_and_uniform_candidates_compete() -> Result<()> {
    let bounds = PointBounds::new(array![-0.4, 1.7], array![2.4, 2.3])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.).powi(2));
    let mut problem = PointProblem::new(&mut objective, bounds, array![0., 2.].view());
    problem.initial_design = array![[0., 2.], [2., 2.], [0., 2.]];
    problem.integer_variables = vec![0, 1];
    let mut local = false;
    let mut pool = false;
    for seed in 0..24 {
        let options = RandomForestOptions {
            initial_evaluations: 3,
            random_candidates: 1,
            local_steps: 1,
            max_evaluations: 4,
            seed,
            ..Default::default()
        };
        let result = random_forest_optimization(&mut problem, &options, None)?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success);
        assert_eq!(result.point, array![1., 2.]);
        assert_eq!(result.objective_value, Some(0.));
        let step = &result.history[0];
        assert_eq!(step.acquisition_rows, 1 + 2 + 4);
        assert_eq!(step.expected_improvement, Some(0.));
        local |= step.source == RandomForestSource::Local;
        pool |= step.source == RandomForestSource::Pool;
    }
    assert!(local && pool);
    Ok(())
}

/// Extreme merit differences and distant outliers must preserve a representable expected gain.
#[test]
fn improvement_uses_the_local_prediction_scale() -> Result<()> {
    for (values, starts, missing, scale) in [
        (
            [-1e-20, 0., 1e-20, 1e308],
            array![[0.], [0.], [2.], [2.], [2.], [2.], [2.], [3.]],
            1.,
            1e-20,
        ),
        (
            [-1.7e308, 1.7e308, 0., 1.7e308],
            array![[0.], [1.], [3.]],
            2.,
            1.7e308,
        ),
    ] {
        let bounds = PointBounds::new(array![0.], array![3.])?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(values[x[0] as usize]);
        let mut problem = PointProblem::new(&mut objective, bounds, starts.row(0));
        problem.integer_variables.push(0);
        problem.initial_design = starts;
        let options = RandomForestOptions {
            initial_evaluations: problem.initial_design.nrows(),
            n_trees: 256,
            max_iterations: 1,
            ..Default::default()
        };
        let result = random_forest_optimization(&mut problem, &options, None)?;
        assert_eq!(result.status, OptimizationStatus::MaxIterations);
        let step = &result.history[0];
        assert_eq!(step.trial_point, array![missing]);
        let deviation = step.predicted_standard_deviation.unwrap() / scale;
        assert!(deviation > 0. && deviation <= 1.);
        let delta = -1. - step.predicted_mean.unwrap() / scale;
        let z = delta / deviation;
        let expected = delta * libm::erfc(-z / SQRT_2) / 2.
            + deviation * (-0.5 * z * z).exp() / (2. * PI).sqrt();
        assert!(expected > 0.);
        assert!((step.expected_improvement.unwrap() / scale / expected - 1.).abs() < 1e-8);
    }
    Ok(())
}

/// Periodic exploration must spend no model work and must keep the original constraint witness.
#[test]
fn callback_sees_random_draws_and_last_affordable_trial() -> Result<()> {
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut rows = Vec::new();
    let mut constraint = |x: ArrayView1<'_, f64>| {
        rows.push(x[0]);
        ConstraintResiduals::new(array![1. - x[0]], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut constraint, None, None)?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    problem.initial_design = array![[0.], [1.]];
    problem.constraints = Some(&mut constraints);
    let options = RandomForestOptions {
        initial_evaluations: 2,
        random_interval: 2,
        max_evaluations: 11,
        evaluation: EvaluationOptions {
            inequality_merit_weight: array![3.],
            ..Default::default()
        },
        history_limit: Some(1),
        ..Default::default()
    };
    let mut seen = Vec::new();
    let mut stop = |step: &RandomForestIteration| {
        seen.push(step.iteration);
        if step.iteration == 2 {
            assert_eq!(step.source, RandomForestSource::Random);
            assert!(step.predicted_mean.is_none());
            assert!(step.predicted_standard_deviation.is_none());
            assert!(step.expected_improvement.is_none());
            assert_eq!(step.acquisition_rows, 0);
            assert_eq!(step.counts.subproblems, 1);
        }
        step.iteration == 3
    };
    let result = random_forest_optimization(&mut problem, &options, Some(&mut stop))?;
    assert_eq!(seen, [1, 2, 3]);
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.n_iterations, 3);
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.history[0].iteration, 3);
    assert_eq!(result.model_fits, 2);
    assert_eq!(result.counts.subproblems, result.model_fits);
    assert_eq!(result.counts.objective, 5);
    assert_eq!(result.counts.constraints, 5);
    assert_eq!(rows, result.observed_points.column(0).to_vec());
    assert_eq!(result.point, array![1.]);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.final_constraints.unwrap().inequality, array![0.]);
    Ok(())
}

/// Reject controls that disable tree disagreement or all model searches.
#[test]
fn invalid_controls_name_the_field() {
    for (options, field) in [
        (
            RandomForestOptions {
                n_trees: 1,
                ..Default::default()
            },
            "n_trees",
        ),
        (
            RandomForestOptions {
                random_interval: 1,
                ..Default::default()
            },
            "random_interval",
        ),
    ] {
        assert!(options.validate().unwrap_err().to_string().contains(field));
    }
}
