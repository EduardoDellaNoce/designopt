//! Protect custom multiplier selection, independent endpoint evidence, and shared objective budgets.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::gradient_methods::{
    ConjugateGradientOptions, GradientCallbacks, GradientMethod, LocalOptions,
    ModifiedNewtonOptions, QuasiNewtonOptions, conjugate_gradient_with_line_search,
    modified_newton_with_line_search, quasi_newton_with_line_search,
    steepest_descent_with_line_search,
};
use designopt_point::line_search::LineTrials;
use designopt_point::line_search::{GoldenSectionOptions, LineSearchPhase, golden_section_search};
use designopt_point::{LineSearchResult, OptimizationStatus};
use ndarray::{ArrayView1, array};

/// All four methods reject an incomplete custom selection without committing its endpoint.
#[test]
fn incomplete_custom_selection_keeps_the_accepted_design() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let options = LocalOptions {
        max_iterations: 1,
        ..Default::default()
    };
    for method in [
        GradientMethod::SteepestDescent,
        GradientMethod::ConjugateGradient,
        GradientMethod::QuasiNewton,
        GradientMethod::ModifiedNewton,
    ] {
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(x[0].powi(2))
        };
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
        let mut hessian = |_x: ArrayView1<'_, f64>| Ok(array![[2.0]]);
        let mut searches = 0;
        let mut search = |_scalar: &mut dyn LineTrials,
                          point: ArrayView1<'_, f64>,
                          direction: ArrayView1<'_, f64>,
                          maximum: f64| {
            searches += 1;
            assert_eq!(point, array![0.25].view());
            assert!(direction[0] < 0.0 && maximum > 0.0);
            Ok(LineSearchResult {
                step_size: maximum,
                converged: false,
                n_trials: usize::MAX,
                iterations: Vec::new(),
                ..Default::default()
            })
        };
        let callbacks = GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        };
        let initial = array![0.25];
        let result = match method {
            GradientMethod::SteepestDescent => steepest_descent_with_line_search(
                &mut objective,
                initial.view(),
                &bounds,
                &options,
                callbacks,
                &mut search,
            )?,
            GradientMethod::ConjugateGradient => conjugate_gradient_with_line_search(
                &mut objective,
                initial.view(),
                &bounds,
                &ConjugateGradientOptions {
                    local: options.clone(),
                    ..Default::default()
                },
                callbacks,
                None,
                &mut search,
            )?,
            GradientMethod::QuasiNewton => quasi_newton_with_line_search(
                &mut objective,
                initial.view(),
                &bounds,
                &QuasiNewtonOptions {
                    local: options.clone(),
                    ..Default::default()
                },
                callbacks,
                &mut search,
            )?,
            GradientMethod::ModifiedNewton => modified_newton_with_line_search(
                &mut objective,
                initial.view(),
                &bounds,
                &ModifiedNewtonOptions {
                    local: options.clone(),
                    ..Default::default()
                },
                callbacks,
                Some(&mut hessian),
                &mut search,
            )?,
        };
        assert_eq!(result.point, array![0.25]);
        assert_eq!(result.objective_value, Some(0.0625));
        assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
        assert!(!result.success && !result.history[0].step_accepted);
        assert_eq!(result.counts.objective, 1);
        assert_eq!(calls, 1);
        assert_eq!(searches, 1);
        let evidence = result.history[0].line_search.as_ref().unwrap();
        assert!(!evidence.converged);
        assert_eq!(evidence.n_evaluations, 0);
        assert_eq!(evidence.objective_value, None);
        assert_eq!(evidence.best_objective_value, 0.0625);
    }
    Ok(())
}

/// A swallowed callback budget error and a blocked endpoint check both retain the accepted design.
#[test]
fn custom_scalar_and_endpoint_checks_share_the_hard_objective_budget() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for probe in [false, true] {
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(x[0].powi(2))
        };
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
        let mut search = |scalar: &mut dyn LineTrials,
                          point: ArrayView1<'_, f64>,
                          _direction: ArrayView1<'_, f64>,
                          _maximum: f64| {
            if probe {
                scalar.evaluate(array![0.0].view())?;
                assert!(scalar.evaluate(point).is_err());
            }
            Ok(LineSearchResult {
                step_size: 0.5,
                converged: true,
                n_trials: 0,
                iterations: Vec::new(),
                ..Default::default()
            })
        };
        let limit = if probe { 2 } else { 1 };
        let result = steepest_descent_with_line_search(
            &mut objective,
            array![1.0].view(),
            &bounds,
            &LocalOptions {
                max_evaluations: Some(limit),
                ..Default::default()
            },
            GradientCallbacks {
                gradient: Some(&mut gradient),
                ..Default::default()
            },
            &mut search,
        )?;
        assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
        assert_eq!(result.point, array![1.0]);
        assert_eq!(result.objective_value, Some(1.0));
        assert_eq!(result.counts.objective, limit);
        assert_eq!(calls, limit);
        assert!(!result.success);
    }
    Ok(())
}

/// Invalid multipliers fail before endpoint evaluation; zero choices keep distinct failure signals.
#[test]
fn custom_invalid_and_unchanged_choices_do_not_certify_convergence() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for step in [f64::NAN, -1.0, 10.0, 0.0] {
        for converged in [false, true] {
            let mut calls = 0;
            let mut objective = |x: ArrayView1<'_, f64>| {
                calls += 1;
                Ok(x[0].powi(2))
            };
            let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
            let mut search = |_scalar: &mut dyn LineTrials,
                              _point: ArrayView1<'_, f64>,
                              _direction: ArrayView1<'_, f64>,
                              _maximum: f64| {
                Ok(LineSearchResult {
                    step_size: step,
                    converged,
                    n_trials: 0,
                    iterations: Vec::new(),
                    ..Default::default()
                })
            };
            let result = steepest_descent_with_line_search(
                &mut objective,
                array![1.0].view(),
                &bounds,
                &LocalOptions::default(),
                GradientCallbacks {
                    gradient: Some(&mut gradient),
                    ..Default::default()
                },
                &mut search,
            );
            if step == 0.0 {
                let result = result?;
                assert!(!result.success);
                assert_eq!(
                    result.status,
                    if converged {
                        OptimizationStatus::NoRepresentableProgress
                    } else {
                        OptimizationStatus::NoFeasibleStep
                    }
                );
                assert_eq!(calls, 1);
            } else {
                assert!(result.is_err());
                assert_eq!(calls, 1);
            }
        }
    }
    let large_bounds = PointBounds::new(array![0.0], array![2e16])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut gradient = |_x: ArrayView1<'_, f64>| Ok(array![1.0]);
    let mut search = |_scalar: &mut dyn LineTrials,
                      _point: ArrayView1<'_, f64>,
                      _direction: ArrayView1<'_, f64>,
                      _maximum: f64| {
        Ok(LineSearchResult {
            step_size: 1.0,
            converged: false,
            n_trials: 0,
            iterations: Vec::new(),
            ..Default::default()
        })
    };
    let result = steepest_descent_with_line_search(
        &mut objective,
        array![1e16].view(),
        &large_bounds,
        &LocalOptions::default(),
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        &mut search,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
    assert_eq!(result.projected_gradient_norm, Some(1.0));
    assert_eq!(result.history[0].step_size, 0.0);
    assert!(!result.success);
    Ok(())
}

/// A native scalar search can serve as a custom callback through the documented result conversion.
#[test]
fn native_golden_section_can_be_reused_as_a_custom_search() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
    let mut search = |scalar: &mut dyn LineTrials,
                      point: ArrayView1<'_, f64>,
                      direction: ArrayView1<'_, f64>,
                      maximum: f64| {
        golden_section_search(
            scalar,
            point,
            direction,
            maximum,
            None,
            &GoldenSectionOptions {
                ..Default::default()
            },
            None,
        )
        .map(Into::into)
    };
    let result = steepest_descent_with_line_search(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &LocalOptions::default(),
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        &mut search,
    )?;
    assert!(result.success);
    assert!(result.point[0].abs() < 1e-6);
    let history = &result.history[0].line_search.as_ref().unwrap().history;
    let proposal = history.last().unwrap();
    assert_eq!(proposal.phase, LineSearchPhase::QuadraticInterpolation);
    assert!(proposal.objective_value.is_some());
    assert!(
        proposal.working_interval.0 <= proposal.step_size
            && proposal.step_size <= proposal.working_interval.1
    );
    Ok(())
}

/// Custom labels, real working intervals, and unavailable scalars survive endpoint verification.
#[test]
fn custom_trace_preserves_missing_scalar_and_reported_search_metadata() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
    let mut search = |_scalar: &mut dyn LineTrials,
                      point: ArrayView1<'_, f64>,
                      direction: ArrayView1<'_, f64>,
                      _maximum: f64| {
        Ok(LineSearchResult {
            step_size: 0.25,
            converged: true,
            n_trials: 999,
            iterations: vec![designopt_point::LineSearchIteration {
                iteration: 7,
                phase: LineSearchPhase::Custom("model proposal".into()),
                step_size: 0.25,
                point: &point + &(&direction * 0.25),
                objective_value: None,
                working_interval: (0.125, 0.5),
                directional_derivative: None,
            }],
            ..Default::default()
        })
    };
    let result = steepest_descent_with_line_search(
        &mut objective,
        array![1.0].view(),
        &bounds,
        &LocalOptions {
            max_iterations: 1,
            ..Default::default()
        },
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        &mut search,
    )?;
    assert_eq!(result.point, array![0.5]);
    assert_eq!(result.objective_value, Some(0.25));
    assert_eq!(result.counts.objective, 2);
    let line = result.history[0].line_search.as_ref().unwrap();
    assert_eq!(line.n_evaluations, 0);
    let record = &line.history[0];
    assert_eq!(record.objective_value, None);
    assert_eq!(record.phase.as_str(), "model proposal");
    assert_eq!(record.working_interval, (0.125, 0.5));
    assert_eq!(record.iteration, 7);
    Ok(())
}
