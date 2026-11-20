//! Protect the minimum growth exponent of the two volume growth policies in box and component runs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_sso::components::{ComponentSsoOptions, adapt_component_growth};
use designopt_sso::{
    BoxSsoOptions, GrowthAdaptation, GrowthRateUpdate, OptimizationPhase, growth_rate_multiplier,
    optimize_box_seeded,
};
use ndarray::{Array2, ArrayView2, array};
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return the disk performance deficit `x1^2 + x2^2 - 0.5` without physical requirements.
fn disk(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = samples.map_axis(ndarray::Axis(1), |row| row.dot(&row) - 0.5);
    DesignEvaluation::new(
        deficits.insert_axis(ndarray::Axis(1)),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// The built-in volume policies reproduce the DesignOptPy policy functions for several minimum exponents.
/// Tolerance: relative `1e-12`.
///
/// Regression: the built-in volume policies ignore the minimum exponent and always use `1`.
#[test]
fn growth_multiplier_matches_the_python_reference_vectors() -> Result<()> {
    let vector = reference_vector("G000-growth-rate-adaptation.json");
    let cases = vector["cases"].as_array().expect("cases");
    assert!(cases.len() >= 10);
    for case in cases {
        let number = |key: &str| case[key].as_f64().expect("number");
        let policy = GrowthAdaptation::from_name(case["policy"].as_str().expect("policy"))
            .expect("known policy");
        let factor = growth_rate_multiplier(
            number("purity"),
            number("target"),
            case["dimension"].as_u64().expect("dimension") as usize,
            number("fraction"),
            policy,
            number("minimum_growth_exponent"),
        )?;
        let expected = number("factor");
        assert!(
            (factor - expected).abs() <= 1e-12 * expected.abs(),
            "{case}: {factor} != {expected}"
        );
    }
    Ok(())
}

/// The component rate update uses the minimum exponent of its options.
/// Hand derivation: `f = (2 * 0.8 - 1) / (2 - 1) = 0.6`. The factors `1.4696...` (`m = 1`) and `1.3093...`
/// (`m = 2`) lie inside `[0.2, 1.5]`, and the rates lie inside `[0, 0.2]`. Tolerance: absolute `1e-12`.
///
/// Regression: the option does not reach the component growth update.
#[test]
fn minimum_growth_exponent_changes_the_component_rate_update() -> Result<()> {
    let default_rate =
        adapt_component_growth(0.1, 0.8, 2.0, 1.0, 2, &ComponentSsoOptions::default())?;
    assert!((default_rate - 0.146_961_064_817_905_1).abs() <= 1e-12);
    let options = ComponentSsoOptions {
        minimum_growth_exponent: 2.0,
        ..ComponentSsoOptions::default()
    };
    let rate = adapt_component_growth(0.1, 0.8, 2.0, 1.0, 2, &options)?;
    assert!((rate - 0.130_930_734_141_595_45).abs() <= 1e-12);
    Ok(())
}

/// A seeded box run with `minimum_growth_exponent = n = 2` uses the fixed exponent `2` in every adapted update.
/// The next exploration rate equals `clip(rate * clip(((0.3 * p) / ((1 - p) * 0.7)) ** 0.5, 0.2, 1.5), 0, 0.2)`
/// with `p = clip(purity, 0.001, 0.999)`. Tolerance: relative `1e-12`.
///
/// Regression: the box workflow ignores the option.
#[test]
fn box_runs_apply_the_minimum_growth_exponent() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let initial = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let options = BoxSsoOptions {
        number_samples: 40,
        maximum_exploration_iterations: Some(10),
        maximum_consolidation_iterations: Some(0),
        minimum_growth_exponent: 2.0,
        ..BoxSsoOptions::default()
    };
    let mut evaluator = disk;
    let result = optimize_box_seeded(&mut evaluator, &initial, &domain, &options, 3)?;
    let mut adapted = 0;
    for pair in result.iterations.windows(2) {
        let (record, next) = (&pair[0], &pair[1]);
        if record.growth_rate_update != Some(GrowthRateUpdate::Adapted)
            || next.phase != OptimizationPhase::Exploration
        {
            continue;
        }
        let rate = record.growth_rate.expect("exploration rate");
        let purity = record.purity.clamp(0.001, 0.999);
        let factor = ((0.3 * purity) / ((1.0 - purity) * 0.7))
            .powf(0.5)
            .clamp(0.2, 1.5);
        let expected = (rate * factor).clamp(0.0, 0.2);
        let actual = next.growth_rate.expect("exploration rate");
        assert!(
            (actual - expected).abs() <= 1e-12 * expected.abs(),
            "{actual} != {expected}"
        );
        adapted += 1;
    }
    assert!(adapted > 0, "the seed must give an adapted record");
    Ok(())
}

/// Both option records and the public multiplier reject a minimum exponent that is not finite and positive.
///
/// Regression: a zero, negative, or nonfinite exponent reaches the growth update.
#[test]
fn minimum_growth_exponent_must_be_finite_and_positive() {
    let message = "minimum_growth_exponent must be finite and positive";
    let rejected = |result: Result<()>| matches!(result, Err(DesignOptError::InvalidInput(text)) if text == message);
    for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let boxes = BoxSsoOptions {
            minimum_growth_exponent: value,
            ..BoxSsoOptions::default()
        };
        assert!(rejected(boxes.validate()), "box {value}");
        let components = ComponentSsoOptions {
            minimum_growth_exponent: value,
            ..ComponentSsoOptions::default()
        };
        assert!(rejected(components.validate()), "component {value}");
        assert!(rejected(
            growth_rate_multiplier(0.8, 0.7, 2, 0.6, GrowthAdaptation::Linear, value).map(|_| ())
        ));
    }
}
