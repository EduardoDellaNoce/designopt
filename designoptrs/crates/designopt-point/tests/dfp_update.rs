//! Guard Davidon-Fletcher-Powell (DFP) curvature decisions and exact quadratic steps.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::differentiation::{InverseUpdateForm, dfp_inverse_update};
use designopt_point::gradient_methods::{
    GradientCallbacks, LocalOptions, QuasiNewtonOptions, QuasiNewtonUpdate,
    quasi_newton_with_line_search,
};
use designopt_point::line_search::LineTrials;
use designopt_point::{LineSearchResult, OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde::Deserialize;

#[derive(Deserialize)]
struct Cases {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    inverse_hessian: Vec<Vec<f64>>,
    step: Vec<f64>,
    gradient_change: Vec<f64>,
    curvature_tolerance: f64,
    form: InverseUpdateForm,
    applied: Option<bool>,
    matrix: Option<Vec<Vec<f64>>>,
    error: Option<String>,
}

/// Every guard and both forms agree with the DesignOptPy reference.
#[test]
fn dfp_update_matches_reference() -> Result<()> {
    let source = include_str!("data/reference-vectors/G064-dfp-inverse-update.json");
    let Cases { cases } = serde_json::from_str(source).unwrap();
    for case in cases {
        let n = case.step.len();
        let initial = Array2::from_shape_fn((n, n), |(i, j)| case.inverse_hessian[i][j]);
        let step = Array1::from(case.step);
        let change = Array1::from(case.gradient_change);
        let result = dfp_inverse_update(
            &initial,
            step.view(),
            change.view(),
            case.curvature_tolerance,
            case.form,
        );
        if let Some(error) = case.error {
            assert_eq!(error, "ValueError");
            assert!(matches!(
                result,
                Err(designopt_core::DesignOptError::InvalidInput(_))
            ));
            continue;
        }
        let (matrix, applied) = result?;
        assert_eq!(Some(applied), case.applied);
        let expected = case.matrix.unwrap();
        for ((i, j), value) in matrix.indexed_iter() {
            assert!((value - expected[i][j]).abs() <= 2e-15);
        }
        if applied {
            let residual = matrix.dot(&change) - &step;
            assert!(residual.iter().all(|v| v.abs() < 2e-15));
        } else {
            assert_eq!(matrix, initial);
        }
    }
    Ok(())
}

/// Exact line searches reach the minimum in two steps with different learned matrices.
#[test]
fn observed_curvature_selects_the_second_step() -> Result<()> {
    let bounds = PointBounds::new(array![-3., -3.], array![3., 3.])?;
    for update in QuasiNewtonUpdate::ALL {
        for form in [
            None,
            Some(InverseUpdateForm::Product),
            Some(InverseUpdateForm::RankTwo),
        ] {
            let mut objective = |x: ArrayView1<'_, f64>| Ok(0.5 * x[0].powi(2) + x[1].powi(2));
            let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![x[0], 2. * x[1]]);
            let mut exact = |_: &mut dyn LineTrials,
                             x: ArrayView1<'_, f64>,
                             d: ArrayView1<'_, f64>,
                             max: f64| {
                let slope = x[0] * d[0] + 2. * x[1] * d[1];
                let curvature = d[0].powi(2) + 2. * d[1].powi(2);
                Ok(LineSearchResult {
                    step_size: (-slope / curvature).min(max),
                    converged: true,
                    ..Default::default()
                })
            };
            let options = QuasiNewtonOptions {
                local: LocalOptions {
                    max_iterations: 3,
                    ..Default::default()
                },
                update,
                inverse_update_form: form,
                ..Default::default()
            };
            let result = quasi_newton_with_line_search(
                &mut objective,
                array![2., 1.].view(),
                &bounds,
                &options,
                GradientCallbacks {
                    gradient: Some(&mut gradient),
                    ..Default::default()
                },
                &mut exact,
            )?;
            assert_eq!(result.status, OptimizationStatus::Converged);
            assert_eq!(result.n_iterations, 2);
            assert_eq!(result.counts.objective, 3);
            assert_eq!(result.counts.gradient, 3);
            assert!(result.point.iter().all(|v| v.abs() < 1e-14));
            assert_eq!(result.history[0].update_applied, None);
            assert_eq!(result.history[1].update_applied, Some(true));
            // The first step is (-4/3, -4/3) and its gradient change is (-4/3, -8/3).
            let expected = match update {
                QuasiNewtonUpdate::Dfp => array![[17., -1.], [-1., 8.]] / 15.,
                QuasiNewtonUpdate::Bfgs => array![[11., -1.], [-1., 5.]] / 9.,
            };
            let error = result.history[1].inverse_hessian.as_ref().unwrap() - &expected;
            assert!(error.iter().all(|v| v.abs() < 1e-14));
        }
    }
    Ok(())
}

/// A linear objective supplies no curvature. A denied third step keeps the second endpoint.
#[test]
fn dfp_records_a_skip_before_a_budget_stop() -> Result<()> {
    let options = QuasiNewtonOptions {
        local: LocalOptions {
            max_evaluations: Some(3),
            ..Default::default()
        },
        update: QuasiNewtonUpdate::Dfp,
        ..Default::default()
    };
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut gradient = |_: ArrayView1<'_, f64>| Ok(array![1.]);
    let mut quarter =
        |_: &mut dyn LineTrials, _: ArrayView1<'_, f64>, _: ArrayView1<'_, f64>, _: f64| {
            Ok(LineSearchResult {
                step_size: 0.25,
                converged: true,
                ..Default::default()
            })
        };
    let result = quasi_newton_with_line_search(
        &mut objective,
        array![1.].view(),
        &PointBounds::new(array![-2.], array![2.])?,
        &options,
        GradientCallbacks {
            gradient: Some(&mut gradient),
            ..Default::default()
        },
        &mut quarter,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(result.counts.objective, 3);
    assert_eq!(result.point, array![0.5]);
    assert_eq!(result.history[1].update_applied, Some(false));
    assert_eq!(result.history[1].inverse_hessian, Some(array![[1.]]));
    Ok(())
}
