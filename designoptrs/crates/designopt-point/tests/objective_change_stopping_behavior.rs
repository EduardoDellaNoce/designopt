//! Protect the objective-change stop rule with its relative tolerance, in the local, constrained,
//! and population routes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstrainedOptions, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    SequentialOptions, sequential_linear_programming,
};
use designopt_point::gradient_methods::{
    GradientCallbacks, LocalOptions, objective_change_within_tolerance, steepest_descent,
};
use designopt_point::population::{
    FeasiblePopulationCandidate, PopulationConvergenceState, best_objective_change,
};
use designopt_point::{EvaluationCounts, OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};
use serde_json::Value;

/// Read one reference-vector file of this crate.
fn reference_cases(name: &str) -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("reference vector file");
    let document: Value = serde_json::from_str(&text).expect("strict JSON");
    document["cases"].as_array().expect("cases").clone()
}

/// Decode a JSON number or a nonfinite tag of the reference vectors.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unexpected tag {value}");
    match value["value"].as_str().expect("nonfinite value") {
        "nan" => f64::NAN,
        "positive_infinity" => f64::INFINITY,
        "negative_infinity" => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other}"),
    }
}

/// Build a one-member incumbent with an equal objective and merit and no constraints.
fn incumbent(objective_value: f64) -> FeasiblePopulationCandidate {
    FeasiblePopulationCandidate {
        point: array![0.0],
        objective_value: Some(objective_value),
        merit: Some(objective_value),
        objective_skipped: false,
        residuals: ConstraintResiduals::new(array![], array![]).expect("empty residuals"),
        domain_feasible: true,
        physically_feasible: true,
        raw_violation: 0.0,
        violation: 0.0,
        evaluation: None,
    }
}

/// The criterion returns the DesignOptPy decision for every reference case, in both argument orders.
///
/// The cases come from `tests/data/reference-vectors/G074-objective-change-criterion.json`. They cover
/// the absolute rule near one million, nonfinite values, two zeros, equality at the allowance, opposite
/// values at `+-f64::MAX`, and relative decisions at the scales `1e-12`, `1`, and `1e12`. The booleans
/// compare exactly. The file parses with exact float round-trips, so `f64::MAX` stays finite. A negative,
/// NaN, or infinite tolerance is an input error.
///
/// Regression: a wrong scaled comparison, a false stop through `inf <= inf`, an asymmetric decision, or a
/// default that silently becomes relative.
#[test]
fn objective_change_criterion_matches_reference_decisions() {
    let cases = reference_cases("G074-objective-change-criterion.json");
    assert_eq!(cases.len(), 19);
    for case in &cases {
        let name = case["name"].as_str().expect("case name");
        let previous = number(&case["previous_value"]);
        let current = number(&case["current_value"]);
        let absolute = number(&case["absolute_tolerance"]);
        let relative = number(&case["relative_tolerance"]);
        let expected = case["expected"].as_bool().expect("expected decision");
        let forward = objective_change_within_tolerance(previous, current, absolute, relative)
            .expect("valid tolerances");
        let reverse = objective_change_within_tolerance(current, previous, absolute, relative)
            .expect("valid tolerances");
        assert_eq!(forward, expected, "{name}");
        assert_eq!(reverse, expected, "{name}, reversed");
    }
    for invalid in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            objective_change_within_tolerance(1.0, 1.0, invalid, 0.0),
            Err(DesignOptError::InvalidInput(_))
        ));
        assert!(matches!(
            objective_change_within_tolerance(1.0, 1.0, 1e-6, invalid),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
}

/// A relative tolerance of two stops steepest descent and SLP after their first step.
///
/// `|c - p| <= 2 max(|c|, |p|)` always holds, so the first completed step requests a stop. Steepest
/// descent on `(x0 - 1)^2 + 10 (x1 + 2)^2` from `[0, 0]` in `[-5, 5]^2` then ends `Stalled` after one
/// iteration; the default options take more iterations. SLP on `(x - 2)^2` subject to `x - 10 <= 0` from
/// `0` in `[-5, 5]` stops after one iteration without success; the default options take more iterations.
/// Iteration counts compare exactly.
///
/// Regression: the option is not wired into the local or the constrained stop rule.
#[test]
fn relative_objective_tolerance_two_stops_after_the_first_step() -> Result<()> {
    let bounds = PointBounds::new(array![-5.0, -5.0], array![5.0, 5.0])?;
    let run = |relative: f64| -> Result<_> {
        let mut objective =
            |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + 10.0 * (x[1] + 2.0).powi(2));
        steepest_descent(
            &mut objective,
            array![0.0, 0.0].view(),
            &bounds,
            &LocalOptions {
                objective_relative_tolerance: relative,
                ..Default::default()
            },
            GradientCallbacks::default(),
        )
    };
    let relative = run(2.0)?;
    assert_eq!(relative.n_iterations, 1, "{relative:?}");
    assert_eq!(relative.status, OptimizationStatus::Stalled);
    let default = run(0.0)?;
    assert!(default.n_iterations > 1, "{default:?}");

    let interval = PointBounds::new(array![-5.0], array![5.0])?;
    let slp = |relative: f64| -> Result<_> {
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 10.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        sequential_linear_programming(
            &mut objective,
            array![0.0].view(),
            &interval,
            &mut constraints,
            &SequentialOptions {
                common: ConstrainedOptions {
                    objective_relative_tolerance: relative,
                    ..Default::default()
                },
                ..Default::default()
            },
            None,
        )
    };
    let relative = slp(2.0)?;
    assert_eq!(relative.n_iterations, 1, "{relative:?}");
    assert!(!relative.success);
    let default = slp(0.0)?;
    assert!(default.n_iterations > 1, "{default:?}");
    assert!(matches!(
        slp(-1.0),
        Err(DesignOptError::InvalidInput(message)) if message.contains("objective_relative_tolerance")
    ));
    Ok(())
}

/// The population predicate returns the DesignOptPy decision for every reference case.
///
/// The cases come from `tests/data/reference-vectors/G339-best-objective-change.json`. Each case builds
/// a state with one-member incumbents whose merit equals the objective; a `null` previous best gives
/// `optimum_previous: None`. The booleans compare exactly. A negative, NaN, or infinite
/// `relative_tolerance` is an input error, also without a previous incumbent.
///
/// Regression: the relative term is ignored, an invalid tolerance passes silently, or the zero default
/// stops being the absolute rule.
#[test]
fn best_objective_change_matches_reference_decisions() {
    let cases = reference_cases("G339-best-objective-change.json");
    assert_eq!(cases.len(), 7);
    for case in &cases {
        let name = case["name"].as_str().expect("case name");
        let current = incumbent(number(&case["current_best"]));
        let previous =
            (!case["previous_best"].is_null()).then(|| incumbent(number(&case["previous_best"])));
        let population = [current.clone()];
        let state = PopulationConvergenceState {
            iteration: 2,
            population: &population,
            population_previous: None,
            optimum: Some(&current),
            optimum_previous: previous.as_ref(),
            counts: EvaluationCounts::default(),
        };
        let decision = best_objective_change(
            &state,
            number(&case["tolerance"]),
            number(&case["relative_tolerance"]),
        )
        .expect("valid tolerances");
        assert_eq!(
            decision,
            case["expected"].as_bool().expect("expected"),
            "{name}"
        );
    }
    let current = incumbent(1.0);
    let population = [current.clone()];
    let state = PopulationConvergenceState {
        iteration: 1,
        population: &population,
        population_previous: None,
        optimum: Some(&current),
        optimum_previous: None,
        counts: EvaluationCounts::default(),
    };
    for invalid in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(matches!(
            best_objective_change(&state, 1e-6, invalid),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
}
