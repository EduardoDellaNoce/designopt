//! Protect the evidence, probes and stopping rules of the Wolfe line searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::gradient_methods::{
    GradientCallbacks, LocalOptions, QuasiNewtonOptions, quasi_newton,
    quasi_newton_with_line_search,
};
use designopt_point::line_search::{
    ApproximateWolfeOptions, LineSearchOptions, LineTrials, StrongWolfeOptions, WolfeAcceptance,
    approximate_wolfe_search, strong_wolfe_search,
};
use designopt_point::{
    LimitedMemoryBfgsOptions, LineSearchResult, Objective, ObjectiveGradient, OptimizationStatus,
    PointBounds, limited_memory_bfgs,
};
use ndarray::{ArrayView1, array};
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    let target = expected.as_f64().unwrap();
    assert!(
        (actual - target).abs() <= 1e-12 * target.abs(),
        "{actual} != {target}"
    );
}

/// Compare expansion, interpolation, rounding and endpoint decisions to the Python reference.
#[test]
fn wolfe_search_matches_reference() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G057-wolfe-search.json"
    ))
    .unwrap();
    let bounds = PointBounds::new(array![0.0], array![1.0])?;
    for case in data["cases"].as_array().unwrap() {
        let name = case["objective"].as_str().unwrap();
        let mut f = |x: ArrayView1<'_, f64>| {
            Ok(match name {
                "rational" => -x[0] / (x[0].powi(2) + 2.0),
                "cubic" => x[0].powi(3) / 3.0 - x[0],
                "hidden" => 1e24 + (x[0] - 1.0).powi(2),
                "linear" => -x[0],
                "saturating" => 1e-17 * (-1e-303 * x[0]).exp_m1(),
                "smallest-normal" => -f64::MIN_POSITIVE * x[0],
                _ => panic!("unknown test objective"),
            })
        };
        let mut g = |x: ArrayView1<'_, f64>| {
            Ok(array![match name {
                "rational" => (x[0].powi(2) - 2.0) / (x[0].powi(2) + 2.0).powi(2),
                "cubic" => x[0].powi(2) - 1.0,
                "hidden" => 2.0 * (x[0] - 1.0),
                "linear" => -1.0,
                "saturating" => -1e-320 * (-1e-303 * x[0]).exp(),
                "smallest-normal" => -f64::MIN_POSITIVE,
                _ => panic!("unknown test gradient"),
            }])
        };
        let start = array![case["starting_point"][0].as_f64().unwrap()];
        let direction = array![case["direction"][0].as_f64().unwrap()];
        let maximum = case["maximum_step"].as_f64().unwrap();
        let initial_step = case["initial_step"].as_f64().unwrap();
        let curvature_fraction = case["curvature_fraction"].as_f64().unwrap();
        let max_iterations = case["max_iterations"].as_u64().unwrap_or(40) as usize;
        let domain = (name == "linear").then_some(&bounds);
        let result = if case["method"] == "strong" {
            strong_wolfe_search(
                &mut f,
                start.view(),
                direction.view(),
                maximum,
                domain,
                &mut g,
                None,
                &StrongWolfeOptions {
                    initial_step,
                    curvature_fraction,
                    max_iterations,
                    ..Default::default()
                },
                None,
            )
        } else {
            approximate_wolfe_search(
                &mut f,
                start.view(),
                direction.view(),
                maximum,
                domain,
                &mut g,
                None,
                &ApproximateWolfeOptions {
                    initial_step,
                    curvature_fraction,
                    max_iterations,
                    ..Default::default()
                },
                None,
            )
        };
        if case["error"] == "ValueError" {
            assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
            continue;
        }
        let result = result?;
        let controls = result.wolfe_options.unwrap();
        let first = &result.history[0];
        let slope = first.directional_derivative.unwrap();
        let limits = controls.limits(
            first.objective_value.unwrap(),
            slope,
            result.acceptance_condition,
        )?;
        if name == "smallest-normal" {
            assert!(limits.slope_lower > slope);
        }
        if name == "saturating" {
            assert!(controls.armijo_change(slope, initial_step)? < -9e-17);
        }
        if case["method"] == "approximate" {
            let ordinary = matches!(
                result.acceptance_condition,
                Some(WolfeAcceptance::Wolfe | WolfeAcceptance::BoundEndpoint)
            );
            assert_eq!(limits.slope_upper.is_none(), ordinary);
            assert_eq!(limits.relaxed_change.is_none(), ordinary);
        } else {
            assert_eq!(limits.slope_upper, Some(-limits.slope_lower));
            assert_eq!(limits.relaxed_change, None);
        }
        close(result.step_size, &case["step_size"]);
        assert_eq!(case["converged"], result.converged);
        assert_eq!(case["n_evaluations"], result.n_evaluations);
        assert_eq!(
            case["n_gradient_evaluations"],
            result.n_gradient_evaluations.unwrap()
        );
        assert_eq!(
            case["acceptance_condition"].as_str(),
            result.acceptance_condition.map(WolfeAcceptance::as_str)
        );
        let expected = case["iterations"].as_array().unwrap();
        assert_eq!(expected.len(), result.history.len());
        for (trial, target) in result.history.iter().zip(expected) {
            assert_eq!(target["search_type"], trial.phase.as_str());
            close(trial.step_size, &target["step_size"]);
            close(trial.objective_value.unwrap(), &target["objective"]);
            close(
                trial.directional_derivative.unwrap(),
                &target["directional_derivative"],
            );
        }
    }
    Ok(())
}

/// A subnormal slope that remains unchanged must fail the curvature test.
#[test]
fn rounding_cannot_supply_curvature() -> Result<()> {
    let slope = -f64::from_bits(1);
    let mut f = |x: ArrayView1<'_, f64>| Ok(slope * x[0]);
    let mut g = |_: ArrayView1<'_, f64>| Ok(array![slope]);
    let start = array![0.0];
    let direction = array![1.0];
    let strong = strong_wolfe_search(
        &mut f,
        start.view(),
        direction.view(),
        1.0,
        None,
        &mut g,
        None,
        &StrongWolfeOptions::default(),
        None,
    )?;
    let approximate = approximate_wolfe_search(
        &mut f,
        start.view(),
        direction.view(),
        1.0,
        None,
        &mut g,
        None,
        &ApproximateWolfeOptions::default(),
        None,
    )?;
    assert!(!strong.converged && !approximate.converged);
    Ok(())
}

/// A hidden Armijo decrease cannot be proved by comparing two negative infinities.
#[test]
fn overflow_does_not_prove_sufficient_decrease() -> Result<()> {
    let start = (15.0_f64 / 17.0).acos();
    let step = 2.0 * std::f64::consts::PI * 1e6 + std::f64::consts::PI - start;
    let result = strong_wolfe_search(
        &mut |x: ArrayView1<'_, f64>| Ok(1.7e308 * x[0].cos()),
        array![start].view(),
        array![1.0].view(),
        f64::INFINITY,
        None,
        &mut |x: ArrayView1<'_, f64>| Ok(array![-1.7e308 * x[0].sin()]),
        None,
        &StrongWolfeOptions {
            initial_step: step,
            max_iterations: 1,
            ..Default::default()
        },
        None,
    )?;
    assert!(!result.converged && result.acceptance_condition.is_none());
    Ok(())
}

/// A trial beyond the barrier has no slope. Retention does not change the final evidence.
#[test]
fn barrier_trial_skips_gradient_and_keeps_final_evidence() -> Result<()> {
    let result = approximate_wolfe_search(
        &mut |x: ArrayView1<'_, f64>| {
            Ok(if x[0] < 0.75 {
                (x[0] - 0.2).powi(2)
            } else {
                f64::INFINITY
            })
        },
        array![0.0].view(),
        array![1.0].view(),
        f64::INFINITY,
        None,
        &mut |x: ArrayView1<'_, f64>| {
            assert!(x[0] < 0.75);
            Ok(array![2.0 * (x[0] - 0.2)])
        },
        Some(-0.4),
        &ApproximateWolfeOptions {
            retain_history: false,
            ..Default::default()
        },
        Some(0.2_f64.powi(2)),
    )?;
    assert!(result.converged && result.history.is_empty());
    assert_eq!(
        result.n_gradient_evaluations,
        Some(result.n_evaluations - 1)
    );
    assert!(
        result
            .accepted_trial
            .unwrap()
            .directional_derivative
            .is_some()
    );
    Ok(())
}

/// Each trial costs one gradient. The accepted gradient also supplies the following iterate.
#[test]
fn solvers_reuse_the_accepted_slope_gradient() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    for line_search in [
        LineSearchOptions::StrongWolfe(Default::default()),
        LineSearchOptions::ApproximateWolfe(Default::default()),
    ] {
        let mut f = |x: ArrayView1<'_, f64>| Ok((x[0] - 0.25).powi(2));
        let mut g = |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] - 0.25)]);
        let result = quasi_newton(
            &mut f,
            array![1.0].view(),
            &bounds,
            &QuasiNewtonOptions {
                local: LocalOptions {
                    line_search: line_search.clone(),
                    ..Default::default()
                },
                ..Default::default()
            },
            GradientCallbacks {
                gradient: Some(&mut g),
                ..Default::default()
            },
        )?;
        assert!(result.success);
        assert_eq!(result.counts.objective, result.counts.gradient);
        assert!(result.counts.gradient > 1 + result.n_iterations);
        assert!(
            result.history[0]
                .line_search
                .as_ref()
                .unwrap()
                .acceptance_condition
                .is_some()
        );
        let lbfgs = limited_memory_bfgs(
            &mut f,
            array![1.0].view(),
            &bounds,
            &LimitedMemoryBfgsOptions {
                line_search: Some(line_search),
                ..Default::default()
            },
            Some(&mut g),
            None,
        )?;
        assert!(lbfgs.success);
        assert_eq!(lbfgs.counts.objective, lbfgs.counts.gradient);
        assert!(lbfgs.history[0].line_search.acceptance_condition.is_some());
    }
    Ok(())
}

/// An interrupted analytic probe counts as an attempt but leaves the iterate unchanged.
#[test]
fn trial_gradient_respects_the_shared_budget() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut g = ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
        scalar.evaluate(x)?;
        Ok(array![2.0 * x[0]])
    });
    let r = quasi_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.0].view(),
        &bounds,
        &QuasiNewtonOptions {
            local: LocalOptions {
                line_search: LineSearchOptions::StrongWolfe(Default::default()),
                max_evaluations: Some(3),
                ..Default::default()
            },
            ..Default::default()
        },
        GradientCallbacks {
            gradient: Some(&mut g),
            ..Default::default()
        },
    )?;
    assert_eq!(r.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(r.counts.objective, 3);
    assert_eq!(r.counts.analytic_gradient, Some(2));
    assert_eq!(r.counts.gradient, 1);
    assert_eq!(r.point, array![1.0]);
    Ok(())
}

/// A smooth callback receives the actual starting evidence and the counted trial derivative.
#[test]
fn custom_search_can_read_a_trial_gradient() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let mut search =
        |line: &mut dyn LineTrials, x: ArrayView1<'_, f64>, d: ArrayView1<'_, f64>, _: f64| {
            assert_eq!(line.starting_value(), 1.0);
            assert_eq!(line.directional_derivative(), -4.0);
            // An analytic gradient alone does not require the objective at this point.
            assert_eq!(line.trial_gradient(array![0.5].view())?, array![1.0]);
            let trial = &x + &(&d * 0.5);
            assert!(line.bounds().contains(trial.view()));
            assert_eq!(line.evaluate(trial.view())?, 0.0);
            assert_eq!(line.trial_gradient(trial.view())?, array![0.0]);
            Ok(LineSearchResult {
                step_size: 0.5,
                converged: true,
                ..Default::default()
            })
        };
    let r = quasi_newton_with_line_search(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.0].view(),
        &bounds,
        &Default::default(),
        GradientCallbacks {
            gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]])),
            ..Default::default()
        },
        &mut search,
    )?;
    assert!(r.success);
    assert_eq!(r.counts.objective, 2);
    assert_eq!(r.counts.gradient, 3);
    let line = r.history[0].line_search.as_ref().unwrap();
    assert_eq!(line.n_evaluations, 1);
    assert_eq!(line.n_gradient_evaluations, Some(2));
    Ok(())
}

/// Both central differences reuse their measured centers under an exact objective budget.
#[test]
fn numerical_trial_gradients_reuse_known_values() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0], array![2.0])?;
    let r = quasi_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.0].view(),
        &bounds,
        &QuasiNewtonOptions {
            local: LocalOptions {
                line_search: LineSearchOptions::StrongWolfe(StrongWolfeOptions {
                    initial_step: 0.5,
                    ..Default::default()
                }),
                gradient_step: 0.25.into(),
                max_evaluations: Some(6),
                ..Default::default()
            },
            ..Default::default()
        },
        GradientCallbacks::default(),
    )?;
    assert!(r.success);
    assert_eq!(r.counts.objective, 6);
    assert_eq!(r.counts.gradient, 2);
    let line = r.history[0].line_search.as_ref().unwrap();
    assert_eq!(line.n_evaluations, 1);
    assert_eq!(line.n_gradient_evaluations, Some(1));
    Ok(())
}

/// A standalone objective-aware gradient adds scalar work without consuming the trial limit.
#[test]
fn standalone_search_counts_gradient_probes() -> Result<()> {
    let mut gradient =
        ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
            scalar.evaluate(x)?;
            Ok(array![2.0 * x[0]])
        });
    let r = strong_wolfe_search(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.0].view(),
        array![-1.0].view(),
        2.0,
        None,
        &mut gradient,
        None,
        &StrongWolfeOptions {
            max_iterations: 1,
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(r.acceptance_condition, Some(WolfeAcceptance::StrongWolfe));
    assert_eq!(r.n_evaluations, 4);
    assert_eq!(r.n_gradient_evaluations, Some(2));
    Ok(())
}
