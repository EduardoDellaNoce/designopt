//! Protect the public constrained first-order stationarity check and the evidence that constrained results keep.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::path::Path;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, ConstraintTolerances,
    NonlinearConstraints, SequentialOptions, StationarityCheck, StationarityOptions,
    sequential_linear_programming, verify_constrained_stationarity,
    verify_constrained_stationarity_with,
};
use designopt_point::{
    CoordinateControl, Objective, ObjectiveGradient, OptimizationStatus, PointBounds,
    RowBatchObjective,
};
use ndarray::{Array1, ArrayView1, ArrayView2, Axis, array};
use serde_json::Value;

/// Read a JSON number, or a nonfinite number in the `{"state": "nonfinite"}` form of the reference vectors.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    match value["value"].as_str() {
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        Some("nan") => f64::NAN,
        _ => panic!("expected a number: {value}"),
    }
}

/// Read a JSON array of numbers as an owned vector.
fn numbers(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .expect("JSON array")
        .iter()
        .map(number)
        .collect()
}

/// Read a JSON array of Booleans as an owned mask.
fn mask(value: &Value) -> Array1<bool> {
    value
        .as_array()
        .expect("JSON array")
        .iter()
        .map(|entry| entry.as_bool().expect("JSON Boolean"))
        .collect()
}

/// Return true for the `{"state": "unavailable"}` form of an absent value.
fn unavailable(value: &Value) -> bool {
    value["state"].as_str() == Some("unavailable")
}

/// The public check reproduces the verdict, measure, threshold, direction, activity, counts, and LP status of DesignOptPy.
///
/// The cases come from `tests/data/reference-vectors/G073-stationarity-evidence.json`, which the DesignOptPy check
/// wrote. Each case has one inequality with the constraint tolerance of the case, analytic gradient and Jacobian
/// providers, and the known residuals as `constraint_values`. Comparisons: `stationary`, the three activity masks,
/// the counts, and the LP status exactly; `threshold` with relative `1e-15`; `measure` with relative `1e-10` and
/// absolute `1e-12`; `direction` with absolute `1e-12` where the case gives it.
///
/// Regression: the native check diverges from DesignOptPy, or the activity, threshold, or multiplier rule changes.
#[test]
fn stationarity_check_matches_the_reference_evidence() -> Result<()> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G073-stationarity-evidence.json");
    let text = std::fs::read_to_string(&path).expect("reference vector file");
    let document: Value = serde_json::from_str(&text).expect("strict JSON");
    let cases = document["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 7);
    for case in cases {
        let name = case["name"].as_str().expect("case name");
        let objective_model = &case["objective"];
        let objective_kind = objective_model["kind"].as_str().expect("objective kind");
        let (coefficients, weight, center) = match objective_kind {
            "linear" => (numbers(&objective_model["coefficients"]), 0.0, array![]),
            "shifted-square" => (
                array![],
                number(&objective_model["weight"]),
                numbers(&objective_model["center"]),
            ),
            other => panic!("{name}: unknown objective {other}"),
        };
        let objective_value = |x: ArrayView1<'_, f64>| -> f64 {
            if objective_kind == "linear" {
                coefficients.dot(&x)
            } else {
                weight
                    * x.iter()
                        .zip(&center)
                        .map(|(a, z)| (a - z).powi(2))
                        .sum::<f64>()
            }
        };
        let objective_gradient = |x: ArrayView1<'_, f64>| -> Array1<f64> {
            if objective_kind == "linear" {
                coefficients.clone()
            } else {
                Array1::from_iter(x.iter().zip(&center).map(|(a, z)| 2.0 * weight * (a - z)))
            }
        };
        let model = &case["inequality"];
        let kind = model["kind"].as_str().expect("inequality kind");
        let residual = |x: ArrayView1<'_, f64>| -> f64 {
            match kind {
                "constant" => number(&model["value"]),
                "linear" => numbers(&model["coefficients"]).dot(&x) - number(&model["offset"]),
                "sphere" => x.dot(&x) - number(&model["radius"]).powi(2),
                other => panic!("{name}: unknown inequality {other}"),
            }
        };
        let jacobian_row = |x: ArrayView1<'_, f64>| -> Array1<f64> {
            match kind {
                "constant" => Array1::zeros(x.len()),
                "linear" => numbers(&model["coefficients"]),
                "sphere" => x.mapv(|v| 2.0 * v),
                other => panic!("{name}: unknown inequality {other}"),
            }
        };
        let bounds = PointBounds::new(numbers(&case["lower"]), numbers(&case["upper"]))?;
        let point = numbers(&case["point"]);
        let known = ConstraintResiduals::new(array![residual(point.view())], array![])?;
        let mut callback =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![residual(x)], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut callback,
            ConstraintTolerances::uniform(1, 0, number(&case["constraint_tolerance"]))?,
        )?;
        let mut objective = |x: ArrayView1<'_, f64>| Ok(objective_value(x));
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(objective_gradient(x));
        let mut jacobian = |x: ArrayView1<'_, f64>| {
            Ok(ConstraintJacobians {
                inequality: jacobian_row(x).insert_axis(ndarray::Axis(0)),
                equality: ndarray::Array2::zeros((0, x.len())),
            })
        };
        let options = StationarityOptions {
            tolerance: (!unavailable(&case["tolerance"])).then(|| number(&case["tolerance"])),
            ..Default::default()
        };
        let multipliers = (!unavailable(&case["inequality_multipliers"]))
            .then(|| numbers(&case["inequality_multipliers"]));
        let check = StationarityCheck {
            scale: number(&case["scale"]),
            objective_value: Some(objective_value(point.view())),
            constraint_values: Some(&known),
            inequality_multipliers: multipliers.as_ref().map(|lambda| lambda.view()),
            ..Default::default()
        };
        let evidence = verify_constrained_stationarity_with(
            &mut objective,
            point.view(),
            &bounds,
            &mut constraints,
            &options,
            &check,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                ..Default::default()
            },
        )?;
        let expected = &case["expected"];
        assert_eq!(
            evidence.stationary,
            expected["stationary"].as_bool().expect("verdict"),
            "{name}: {evidence:#?}"
        );
        let wanted = number(&expected["threshold"]);
        assert!(
            (evidence.threshold - wanted).abs() <= 1e-15 * wanted.abs(),
            "{name}: threshold {} != {wanted}",
            evidence.threshold
        );
        let measure = evidence.measure.expect("finite measure");
        let wanted = number(&expected["measure"]);
        assert!(
            (measure - wanted).abs() <= 1e-12 + 1e-10 * wanted.abs(),
            "{name}: measure {measure} != {wanted}"
        );
        if !unavailable(&expected["direction"]) {
            let direction = numbers(&expected["direction"]);
            assert_eq!(evidence.direction.len(), direction.len(), "{name}");
            for (actual, wanted) in evidence.direction.iter().zip(&direction) {
                assert!(
                    (actual - wanted).abs() <= 1e-12,
                    "{name}: direction {actual} != {wanted}"
                );
            }
        }
        assert_eq!(
            evidence.active_inequalities,
            mask(&expected["active_inequalities"]),
            "{name}"
        );
        assert_eq!(
            evidence.active_lower_bounds,
            mask(&expected["active_lower_bounds"]),
            "{name}"
        );
        assert_eq!(
            evidence.active_upper_bounds,
            mask(&expected["active_upper_bounds"]),
            "{name}"
        );
        assert_eq!(
            Some(evidence.gradient_evaluations as u64),
            expected["gradient_evaluations"].as_u64(),
            "{name}"
        );
        assert_eq!(
            Some(evidence.jacobian_evaluations as u64),
            expected["jacobian_evaluations"].as_u64(),
            "{name}"
        );
        let status = &expected["linear_program_status"];
        if unavailable(status) {
            assert!(evidence.linear_program.is_none(), "{name}");
            assert!(evidence.linearization.is_none(), "{name}");
        } else {
            let program = evidence.linear_program.as_ref().expect("LP result");
            assert_eq!(Some(program.status.as_str()), status.as_str(), "{name}");
            assert!(
                program.history.is_empty(),
                "{name}: the LP keeps no pivot record"
            );
            let linearization = evidence.linearization.as_ref().expect("derivatives");
            assert_eq!(linearization.point, point, "{name}");
        }
    }
    Ok(())
}

/// The public check rejects invalid inputs before any model callback.
///
/// A point outside the bounds, a zero scale, residuals of the wrong width, and a negative multiplier each return
/// `InvalidInput` with the documented message, and the counting objective and residual callbacks record no call.
///
/// Regression: invalid inputs reach the model or return a misleading verdict.
#[test]
fn stationarity_check_rejects_invalid_inputs_before_any_callback() -> Result<()> {
    let bounds = PointBounds::new(array![0.0, 0.0], array![1.0, 1.0])?;
    let wrong_width = ConstraintResiduals::new(array![-1.0, -1.0], array![])?;
    let negative = array![-1.0];
    let outside = array![2.0, 0.5];
    let inside = array![0.5, 0.5];
    let cases = [
        (
            outside.view(),
            StationarityCheck::default(),
            "point must be one finite design inside the bounds",
        ),
        (
            inside.view(),
            StationarityCheck {
                scale: 0.0,
                ..Default::default()
            },
            "scale must be finite and positive",
        ),
        (
            inside.view(),
            StationarityCheck {
                constraint_values: Some(&wrong_width),
                ..Default::default()
            },
            "constraint_values must match the residual counts of the constraints",
        ),
        (
            inside.view(),
            StationarityCheck {
                inequality_multipliers: Some(negative.view()),
                ..Default::default()
            },
            "inequality_multipliers must be finite, nonnegative, and one per inequality residual",
        ),
    ];
    for (point, check, message) in cases {
        let mut calls = 0;
        let mut objective = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(x.sum())
        };
        let mut residual_calls = 0;
        let mut callback = |x: ArrayView1<'_, f64>| {
            residual_calls += 1;
            ConstraintResiduals::new(array![x.sum() - 1.5], array![])
        };
        let mut constraints =
            NonlinearConstraints::new(&mut callback, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let result = verify_constrained_stationarity(
            &mut objective,
            point,
            &bounds,
            &mut constraints,
            &StationarityOptions::default(),
            &check,
        );
        assert!(
            matches!(&result, Err(DesignOptError::InvalidInput(actual)) if actual == message),
            "{message}: {result:?}"
        );
        assert_eq!((calls, residual_calls), (0, 0), "{message}");
    }
    Ok(())
}

/// A check without residual rows does not call the Jacobian provider, and its evidence reports no Jacobian evaluation.
///
/// The bound-only problem `min x^2` on `[-1, 1]` is checked at `x = 0` with analytic gradient and Jacobian providers.
/// The Jacobian provider counts its calls. The check is stationary with one gradient evaluation, zero Jacobian
/// evaluations, and zero Jacobian provider calls, as in DesignOptPy.
///
/// Regression: the check calls the Jacobian provider without residual rows while its evidence reports no Jacobian
/// evaluation.
#[test]
fn bound_only_stationarity_check_calls_no_jacobian_provider() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] * x[0]);
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * x[0]]);
    let mut jacobian_calls = 0;
    let mut jacobian = |x: ArrayView1<'_, f64>| {
        jacobian_calls += 1;
        Ok(ConstraintJacobians {
            inequality: ndarray::Array2::zeros((0, x.len())),
            equality: ndarray::Array2::zeros((0, x.len())),
        })
    };
    let mut callback = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut callback);
    let evidence = verify_constrained_stationarity_with(
        &mut objective,
        array![0.0].view(),
        &bounds,
        &mut constraints,
        &StationarityOptions::default(),
        &StationarityCheck::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut gradient),
            jacobian: Some(&mut jacobian),
            ..Default::default()
        },
    )?;
    assert!(evidence.stationary, "{evidence:#?}");
    assert_eq!(
        (evidence.gradient_evaluations, evidence.jacobian_evaluations),
        (1, 0)
    );
    assert_eq!(jacobian_calls, 0);
    Ok(())
}

/// The public check reports a refused nonfinite probe value as `Numerical` and keeps a callback error as `Evaluation`.
///
/// The bound-only problem on `[-1, 1]` is checked at `x = 0` with the known objective value 0, so the objective runs
/// only at the derivative probes, under the default `NonfiniteModelPolicy::Error`. An objective that returns positive
/// infinity there gives `Numerical`, because the derivative is unavailable. An objective that returns an evaluation
/// error there gives that error unchanged.
///
/// Regression: a refused nonfinite probe returns `Evaluation`, as a failed model would, or a callback error is
/// reported as an unavailable derivative.
#[test]
fn stationarity_check_reports_a_refused_nonfinite_probe_as_numerical() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let check = StationarityCheck {
        objective_value: Some(0.0),
        ..Default::default()
    };
    for nonfinite in [true, false] {
        let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> {
            if nonfinite {
                Ok(f64::INFINITY)
            } else {
                Err(DesignOptError::Evaluation("model failed".into()))
            }
        };
        let mut callback = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
        let mut constraints = NonlinearConstraints::bound_only(&mut callback);
        let result = verify_constrained_stationarity(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &StationarityOptions::default(),
            &check,
        );
        if nonfinite {
            assert!(
                matches!(result, Err(DesignOptError::Numerical(_))),
                "{result:?}"
            );
        } else {
            assert!(
                matches!(&result, Err(DesignOptError::Evaluation(message)) if message == "model failed"),
                "{result:?}"
            );
        }
    }
    Ok(())
}

/// A provider that recovers from a refused nonfinite probe leaves a later callback error as `Evaluation`.
///
/// The problem with `x - 2 <= 0` on `[-1, 1]` is checked at `x = 0` with the known objective value 0, under the
/// default `NonfiniteModelPolicy::Error`. The objective returns positive infinity, so the policy refuses the one
/// probe of the analytic gradient provider, and the provider receives `Numerical`. When the provider recovers and
/// returns a gradient, the Jacobian provider fails with an evaluation error, and the check returns that error
/// unchanged. When the provider returns the refusal, the check returns `Numerical`.
///
/// Regression: a recovered refused probe turns a later callback error into `Numerical`.
#[test]
fn stationarity_check_keeps_a_callback_error_after_a_recovered_refused_probe() -> Result<()> {
    let bounds = PointBounds::new(array![-1.0], array![1.0])?;
    let check = StationarityCheck {
        objective_value: Some(0.0),
        ..Default::default()
    };
    for recover in [true, false] {
        let mut objective = |_: ArrayView1<'_, f64>| Ok(f64::INFINITY);
        let mut refused_as_numerical = false;
        let mut gradient =
            ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
                let refusal = scalar
                    .evaluate(array![x[0] + 1e-6].view())
                    .expect_err("the policy refuses the positive-infinite probe");
                refused_as_numerical = matches!(refusal, DesignOptError::Numerical(_));
                if recover {
                    Ok(array![0.0])
                } else {
                    Err(refusal)
                }
            });
        let mut jacobian = |_: ArrayView1<'_, f64>| -> Result<ConstraintJacobians> {
            Err(DesignOptError::Evaluation(
                "jacobian callback failed".into(),
            ))
        };
        let mut callback =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 2.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut callback, ConstraintTolerances::uniform(1, 0, 1e-8)?)?;
        let result = verify_constrained_stationarity_with(
            &mut objective,
            array![0.0].view(),
            &bounds,
            &mut constraints,
            &StationarityOptions::default(),
            &check,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut gradient),
                jacobian: Some(&mut jacobian),
                ..Default::default()
            },
        );
        if recover {
            assert!(
                matches!(&result, Err(DesignOptError::Evaluation(message)) if message == "jacobian callback failed"),
                "{result:?}"
            );
        } else {
            assert!(
                matches!(result, Err(DesignOptError::Numerical(_))),
                "{result:?}"
            );
        }
        assert!(refused_as_numerical);
    }
    Ok(())
}

/// The public check applies its step mode, typical magnitudes, and row cap with the meanings of `ConstrainedOptions`.
///
/// The objective `f = x1^3 + x2^3` has no derivative callback, accepts row batches, and records the row count of each
/// `evaluate_rows` call. The bound-only problem on `[-10, 10]^2` is checked at `[2, 2]` with the known objective 16
/// and `gradient_step = 2^-6`, so every probe is exact. The central difference of `x^3` with step `h` is exactly
/// `3 x^2 + h^2`, so the gradient shows the step that the check used: the absolute step `h = 2^-6` gives
/// `12 + 2^-12`; the relative step with `typical_x = 1` gives `h = 2^-6 * max(2, 1)` and `12 + 2^-10`; per-coordinate
/// `typical_x = [1, 8]` gives `[12 + 2^-10, 12 + 2^-6]` (absolute tolerance `1e-10`). Without a row cap the objective
/// receives one call of 4 rows; with `Some(3)` it receives calls of 3 and 1 rows and gives the same gradient bits.
/// `Some(0)` returns `InvalidInput` before any call.
///
/// Regression: the public Rust check ignores a derivative control, or applies it with a meaning other than the
/// meaning of the solver option of the same name.
#[test]
fn stationarity_check_honors_its_derivative_controls() -> Result<()> {
    let bounds = PointBounds::new(array![-10.0, -10.0], array![10.0, 10.0])?;
    let step = 2.0_f64.powi(-6);
    let run = |check: StationarityCheck<'_>| -> (Result<Array1<f64>>, Vec<usize>) {
        let calls = RefCell::new(Vec::new());
        let mut objective = RowBatchObjective::new(|points: ArrayView2<'_, f64>| {
            calls.borrow_mut().push(points.nrows());
            Ok(points.map_axis(Axis(1), |row| row.mapv(|x| x.powi(3)).sum()))
        });
        let mut callback = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
        let mut constraints = NonlinearConstraints::bound_only(&mut callback);
        let evidence = verify_constrained_stationarity(
            &mut objective,
            array![2.0, 2.0].view(),
            &bounds,
            &mut constraints,
            &StationarityOptions::default(),
            &check,
        );
        let gradient = evidence.map(|evidence| {
            evidence
                .linearization
                .expect("a free design has derivatives")
                .objective_gradient
        });
        (gradient, calls.into_inner())
    };
    let base = || StationarityCheck {
        objective_value: Some(16.0),
        gradient_step: step,
        ..Default::default()
    };
    let cases = [
        (
            StationarityCheck {
                use_relative_step_size: false,
                ..base()
            },
            [12.0 + 2.0_f64.powi(-12), 12.0 + 2.0_f64.powi(-12)],
        ),
        (
            StationarityCheck {
                typical_x: 1.0.into(),
                ..base()
            },
            [12.0 + 2.0_f64.powi(-10), 12.0 + 2.0_f64.powi(-10)],
        ),
        (
            StationarityCheck {
                typical_x: CoordinateControl::PerCoordinate(array![1.0, 8.0]),
                ..base()
            },
            [12.0 + 2.0_f64.powi(-10), 12.0 + 2.0_f64.powi(-6)],
        ),
    ];
    for (check, expected) in cases {
        let (gradient, calls) = run(check);
        let gradient = gradient?;
        assert_eq!(gradient.len(), 2);
        for (actual, wanted) in gradient.iter().zip(expected) {
            assert!((actual - wanted).abs() <= 1e-10, "{actual} != {wanted}");
        }
        assert_eq!(calls, vec![4]);
    }
    let (single, single_calls) = run(base());
    let (capped, capped_calls) = run(StationarityCheck {
        evaluation_batch_size: Some(3),
        ..base()
    });
    let (single, capped) = (single?, capped?);
    assert_eq!(single_calls, vec![4]);
    assert_eq!(capped_calls, vec![3, 1]);
    assert_eq!(
        single.mapv(f64::to_bits),
        capped.mapv(f64::to_bits),
        "the row cap changes the calls only"
    );
    let (invalid, invalid_calls) = run(StationarityCheck {
        evaluation_batch_size: Some(0),
        ..base()
    });
    assert!(
        matches!(&invalid, Err(DesignOptError::InvalidInput(message))
            if message == "evaluation_batch_size must be positive when supplied"),
        "{invalid:?}"
    );
    assert!(invalid_calls.is_empty());
    Ok(())
}

/// A constrained result keeps the evidence of the final check, and that evidence agrees with the status.
///
/// SLP solves `min (x1 - 1)^2 + (x2 - 1)^2` subject to `x1 + x2 - 1 <= 0` on `[-2, 2]^2` from `[0, 0]`. With the
/// default options the evidence is present, its verdict equals `status == Converged`, its linearization belongs to
/// the returned design, and the scalar result fields equal the evidence. With `verify: false` no evidence exists.
///
/// Regression: the result hides the evidence, or the evidence disagrees with the status.
#[test]
fn constrained_results_keep_the_evidence_of_their_verdict() -> Result<()> {
    for verify in [true, false] {
        let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
        let mut objective =
            |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2));
        let mut callback =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 1.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut callback, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut options = SequentialOptions::default();
        options.common.stationarity.verify = verify;
        let result = sequential_linear_programming(
            &mut objective,
            array![0.0, 0.0].view(),
            &bounds,
            &mut constraints,
            &options,
            None,
        )?;
        if !verify {
            assert!(result.stationarity_evidence.is_none(), "{result:#?}");
            continue;
        }
        assert_eq!(result.status, OptimizationStatus::Converged, "{result:#?}");
        let evidence = result.stationarity_evidence.as_ref().expect("evidence");
        assert_eq!(
            evidence.stationary,
            result.status == OptimizationStatus::Converged
        );
        let linearization = evidence.linearization.as_ref().expect("derivatives");
        assert_eq!(linearization.point, result.point);
        assert_eq!(result.stationarity, evidence.measure);
        assert_eq!(result.stationarity_threshold, Some(evidence.threshold));
    }
    Ok(())
}
