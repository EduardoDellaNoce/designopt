//! Check conjugacy formulas, optional restarts and the direction before normalization.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::gradient_methods::{
    ConjugateGradientBeta as Beta, ConjugateGradientOptions, ConjugateGradientRestart as Restart,
    GradientCallbacks, LocalOptions, conjugate_gradient, conjugate_gradient_with_line_search,
    dai_yuan_coefficient, fletcher_reeves_coefficient, hager_zhang_coefficient,
    hestenes_stiefel_coefficient, polak_ribiere_plus_coefficient,
};
use designopt_point::line_search::{LineSearchOptions, LineTrials};
use designopt_point::{LineSearchResult, OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, array};
use serde_json::Value;

fn pair(vector: &Value) -> Array1<f64> {
    array![vector[0].as_f64().unwrap(), vector[1].as_f64().unwrap()]
}

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() <= 1e-14,
        "{actual} != {expected}"
    );
}

/// Check the coefficients and the accepted second steps against the DesignOptPy reference.
#[test]
fn formulas_and_powell_restart_match_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G066-conjugate-gradient.json"
    ))
    .unwrap();
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    for case in data["cases"].as_array().unwrap() {
        if let Some(error) = case["error"].as_str() {
            let name = case[error].as_str().unwrap();
            match error {
                "beta" => assert_eq!(Beta::from_name(name), None),
                "restart" => assert_eq!(Restart::from_name(name), None),
                _ => panic!("unknown option"),
            }
            continue;
        }
        let beta = Beta::from_name(case["beta"].as_str().unwrap()).unwrap();
        if let Some(expected) = case.get("coefficient") {
            let formula = match beta {
                Beta::FletcherReeves => fletcher_reeves_coefficient,
                Beta::PolakRibierePlus => polak_ribiere_plus_coefficient,
                Beta::HestenesStiefel => hestenes_stiefel_coefficient,
                Beta::DaiYuan => dai_yuan_coefficient,
                Beta::HagerZhang => hager_zhang_coefficient,
            };
            close(
                formula(
                    pair(&case["current_gradient"]).view(),
                    pair(&case["previous_gradient"]).view(),
                    pair(&case["previous_direction"]).view(),
                )?,
                expected,
            );
            continue;
        }
        let options = ConjugateGradientOptions {
            local: LocalOptions {
                max_iterations: 2,
                retain_line_search: false,
                line_search: LineSearchOptions::StrongWolfe(Default::default()),
                ..Default::default()
            },
            beta,
            restart: Restart::from_name(case["restart"].as_str().unwrap()).unwrap(),
        };
        let result = conjugate_gradient(
            &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) / 4.0 + x[1].powi(2)),
            pair(&case["initial_design"]).view(),
            &bounds,
            &options,
            GradientCallbacks {
                gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(array![0.5 * x[0], 2.0 * x[1]])),
                ..Default::default()
            },
            None,
        )?;
        let step = &result.history[1];
        assert_eq!(case["status"], result.status.as_str());
        assert_eq!(case["objective"], result.counts.objective);
        assert_eq!(case["gradient"], result.counts.gradient);
        assert_eq!(case["restarted"], step.restarted);
        assert_eq!(case["line_search_name"], step.line_search_name.unwrap());
        assert!(step.line_search.is_none());
        close(
            step.conjugacy_coefficient.unwrap(),
            &case["conjugacy_coefficient"],
        );
        close(
            step.effective_coefficient.unwrap(),
            &case["effective_coefficient"],
        );
        for (i, &x) in result.point.iter().enumerate() {
            close(x, &case["point"][i]);
        }
    }
    Ok(())
}

/// All formulas reach the exact quadratic minimum in two steps even with normalized line directions.
#[test]
fn exact_lines_preserve_conjugacy() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    for beta in Beta::ALL {
        let options = ConjugateGradientOptions {
            local: LocalOptions {
                max_iterations: 3,
                normalize_direction: true,
                ..Default::default()
            },
            beta,
            ..Default::default()
        };
        let mut exact =
            |_: &mut dyn LineTrials, x: ArrayView1<'_, f64>, d: ArrayView1<'_, f64>, _: f64| {
                let step =
                    -(x[0] * d[0] + 10.0 * x[1] * d[1]) / (d[0].powi(2) + 10.0 * d[1].powi(2));
                Ok(LineSearchResult {
                    step_size: step,
                    converged: true,
                    ..Default::default()
                })
            };
        let result = conjugate_gradient_with_line_search(
            &mut |x: ArrayView1<'_, f64>| Ok(0.5 * x[0].powi(2) + 5.0 * x[1].powi(2)),
            array![1.0, 1.0].view(),
            &bounds,
            &options,
            GradientCallbacks {
                gradient: Some(&mut |x: ArrayView1<'_, f64>| Ok(array![x[0], 10.0 * x[1]])),
                ..Default::default()
            },
            None,
            &mut exact,
        )?;
        assert_eq!(result.status, OptimizationStatus::Converged);
        assert_eq!(result.n_iterations, 2);
        assert!(result.point.iter().all(|x| x.abs() < 1e-12));
        assert_eq!(result.history[0].line_search_name, Some("custom"));
    }
    Ok(())
}

/// A custom coefficient must not silently override an explicitly selected alternative.
#[test]
fn callback_conflict_stops_before_evaluation() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0], array![5.0])?;
    let options = ConjugateGradientOptions {
        beta: Beta::DaiYuan,
        ..Default::default()
    };
    let result = conjugate_gradient(
        &mut |_: ArrayView1<'_, f64>| panic!("unexpected objective call"),
        array![1.0].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
        Some(&mut fletcher_reeves_coefficient),
    );
    assert!(result.unwrap_err().to_string().contains("beta"));
    Ok(())
}
