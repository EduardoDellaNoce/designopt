//! Check stochastic radial basis search and the evidence for each trial.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::radial_basis_optimization::{
    RadialBasisCandidates, RadialBasisOptions, radial_basis_optimization,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{EvaluationOptions, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

/// Neither policy can certify the Hock-Schittkowski 5 minimum from predictions.
#[test]
fn seeded_trials_approach_the_reference_minimum_within_budget() -> Result<()> {
    let reference = hock_schittkowski(5)?;
    let case = &reference.problem;
    let mut objective = |x: ArrayView1<'_, f64>| case.objective(x);
    let mut problem = PointProblem::new(
        &mut objective,
        case.bounds.clone(),
        case.initial_design.view(),
    );
    for candidates in RadialBasisCandidates::ALL {
        let options = RadialBasisOptions {
            candidates,
            seed: 3,
            max_evaluations: 60,
            ..Default::default()
        };
        let result = radial_basis_optimization(&mut problem, &options, None)?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert!(!result.success && result.budget_exhausted);
        assert!((result.objective_value.unwrap() - reference.value).abs() < 0.01);
        assert!(
            result
                .observed_points
                .rows()
                .into_iter()
                .all(|x| case.bounds.contains(x))
        );
        assert_eq!(result.counts.objective, options.max_evaluations);
        assert_eq!(result.observed_points.nrows(), result.counts.objective);
        assert_eq!(
            result.n_iterations,
            options.max_evaluations - options.initial_evaluations
        );
        assert_eq!(result.model_fits, result.n_iterations);
        assert_eq!(result.counts.subproblems, result.model_fits);
        assert_eq!(
            result.acquisition_rows,
            result.n_iterations * options.candidate_count
        );
        assert_eq!(result.history.len(), result.n_iterations);
        for step in &result.history {
            let expected = match candidates {
                RadialBasisCandidates::GlobalLocal => 1.0,
                RadialBasisCandidates::Dycors => {
                    1.0 - (step.iteration as f64).ln() / (result.n_iterations as f64).ln()
                }
            };
            assert!((step.perturbation_probability - expected).abs() < 1e-14);
        }
        let replay = radial_basis_optimization(&mut problem, &options, None)?;
        assert_eq!(replay.observed_points, result.observed_points);
    }
    Ok(())
}

/// Duplicate designs cost callback rows but contribute only once to the fit.
#[test]
fn leave_one_out_errors_use_distinct_scaled_designs_and_constraint_merit() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[1] / 1e5).powi(2));
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[1] / 1e5 - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residual, None, None)?;
    let bounds = PointBounds::new(array![3., 0.], array![3., 1e5])?;
    let starts = array![[3., 5e4], [3., 0.], [3., 5e4], [3., 1e5]];
    let mut problem = PointProblem::new(&mut objective, bounds, starts.row(0));
    problem.initial_design = starts;
    problem.constraints = Some(&mut constraints);
    let options = RadialBasisOptions {
        initial_evaluations: 4,
        max_evaluations: 11,
        seed: 2,
        evaluation: EvaluationOptions {
            inequality_merit_weight: array![1.0],
            ..Default::default()
        },
        ..Default::default()
    };
    let result = radial_basis_optimization(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.counts.objective, 5);
    assert_eq!(result.counts.constraints, 5);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.final_constraints.unwrap().inequality, array![-0.5]);
    assert_eq!(result.history.len(), 1);
    let step = &result.history[0];
    assert_eq!(step.trial_point[0], 3.0);
    assert_eq!(step.prediction_weight, 0.3);
    // Each omitted merit is compared with the line through the other two.
    // The distinct merits in observation order are 0.25, 0 and 1.5.
    assert_eq!(step.loo_errors.len(), 3);
    for (actual, expected) in step.loo_errors.iter().zip([-0.5, 1.0, 1.0]) {
        assert!((actual - expected).abs() < 1e-12);
    }
    Ok(())
}

/// Exploration restores rank after collinear starts, but the first off-line point is essential.
#[test]
fn progress_distinguishes_unavailable_fits_and_unavailable_folds() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let bounds = PointBounds::new(array![0., 0.], array![1., 1.])?;
    let starts = array![[0., 0.], [0.5, 0.], [1., 0.]];
    let mut problem = PointProblem::new(&mut objective, bounds, starts.row(0));
    problem.initial_design = starts;
    let options = RadialBasisOptions {
        initial_evaluations: 3,
        history_limit: Some(1),
        seed: 4,
        ..Default::default()
    };
    let mut steps = Vec::new();
    let result = radial_basis_optimization(
        &mut problem,
        &options,
        Some(&mut |record| {
            steps.push(record.clone());
            record.iteration == 2
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.counts.objective, 5);
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.history[0].iteration, 2);
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].prediction_weight, 0.0);
    assert_eq!(steps[0].loo_errors.len(), 3);
    assert!(steps[0].loo_errors.iter().all(|&x| x == f64::INFINITY));
    assert!(steps[0].trial_point[1] > 0.0);
    assert_eq!(steps[1].prediction_weight, 0.5);
    assert!(steps[1].loo_errors.iter().take(3).all(|x| x.is_finite()));
    assert_eq!(steps[1].loo_errors[3], f64::INFINITY);
    Ok(())
}

/// A fixed box cannot supply a model or evidence of convergence.
#[test]
fn fixed_box_only_repeats_the_start() -> Result<()> {
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
    let bounds = PointBounds::new(array![1.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![1.].view());
    let options = RadialBasisOptions {
        candidates: RadialBasisCandidates::Dycors,
        initial_evaluations: 1,
        max_iterations: 2,
        retain_history: false,
        ..Default::default()
    };
    let result = radial_basis_optimization(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxIterations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, 3);
    assert_eq!(result.model_fits, 0);
    assert_eq!(result.n_iterations, 2);
    assert!(result.history.is_empty());
    assert_eq!(result.observed_points, array![[1.], [1.], [1.]]);
    Ok(())
}

/// Both candidate sources need space in the pool and continuous bounds.
#[test]
fn invalid_controls_and_integer_variables_fail_before_search() -> Result<()> {
    let mut objective =
        |_: ArrayView1<'_, f64>| -> Result<f64> { panic!("invalid search reached the objective") };
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem = PointProblem::new(&mut objective, bounds, array![0.].view());
    for (field, options) in [
        (
            "candidate_count",
            RadialBasisOptions {
                candidate_count: 1,
                ..Default::default()
            },
        ),
        (
            "perturbation_scale",
            RadialBasisOptions {
                perturbation_scale: f64::NAN,
                ..Default::default()
            },
        ),
    ] {
        let error = radial_basis_optimization(&mut problem, &options, None).unwrap_err();
        assert!(error.to_string().contains(field));
    }
    problem.integer_variables.push(0);
    let error =
        radial_basis_optimization(&mut problem, &RadialBasisOptions::default(), None).unwrap_err();
    assert!(error.to_string().contains("integer_variables"));
    Ok(())
}
