//! Protect how configuration edits keep projection pairs, option sources, and freshness consistent.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_sso::RequirementSpace;
use designopt_xray::{DesignVariable, QuantityOfInterest, XRayConfig, XRayDomain};

/// Build a model domain with variables a, b, and c, and the single pair (a, c).
fn domain() -> XRayDomain {
    let variables = ["a", "b", "c"]
        .into_iter()
        .map(|name| DesignVariable::new(name, 0.0, 1.0, 0.25, 0.75).unwrap())
        .collect();
    let quantities = vec![QuantityOfInterest::new("q", f64::NEG_INFINITY, 0.0).unwrap()];
    let config = XRayConfig::with_pairs(variables, quantities, "model", vec![[0, 2]]).unwrap();
    XRayDomain::new(config).unwrap()
}

/// A replacement that reorders variables and keeps the pair indices moves each pair with its variable names.
/// A removed variable selects all pairs again. This protects against a pair that plots a different variable.
#[test]
fn projection_pairs_follow_variable_names_after_reordering() {
    let mut domain = domain();
    let mut config = domain.config().clone();
    config.variables.swap(0, 1);
    domain.replace_config(config).unwrap();
    let names: Vec<&str> = domain
        .config()
        .variables
        .iter()
        .map(|v| v.name.as_str())
        .collect();
    assert_eq!(names, ["b", "a", "c"]);
    assert_eq!(domain.config().desired_pairs, vec![[1, 2]]);
    let mut config = domain.config().clone();
    config.variables.remove(1);
    domain.replace_config(config).unwrap();
    assert_eq!(domain.config().desired_pairs, vec![[0, 1]]);
}

/// The configuration owns the requirement space. Options with another space are rejected, not silently overwritten.
#[test]
fn optimization_options_cannot_hide_a_second_requirement_space() {
    let mut config = domain().config().clone();
    let mut options = config.effective_optimization_options();
    options.requirement_space = RequirementSpace::Omega0;
    config.optimization_options = Some(options);
    assert!(config.validate().is_err());
    config.requirement_space = RequirementSpace::Omega0;
    assert!(config.validate().is_ok());
}

/// The deadline and the evaluation batch size change no result, so editing them keeps accepted evidence current.
#[test]
fn work_settings_do_not_change_the_domain_revision() {
    let mut domain = domain();
    let mut config = domain.config().clone();
    config.batch_size = 7;
    config.limits.maximum_wall_time_seconds = 12.0;
    domain.replace_config(config).unwrap();
    assert_eq!(domain.revision(), 0);
    let mut config = domain.config().clone();
    config.samples_per_pair = 11;
    domain.replace_config(config).unwrap();
    assert_eq!(domain.revision(), 1);
}

/// A zero normalization factor, a negative weight, and a two-entry weight vector for three performance quantities
/// each fail `XRayConfig::validate`, naming the field, so no model call sees an invalid conversion policy.
/// Fixture: the model domain of `domain` with two more performance quantities.
/// Regression: an invalid policy reaches the model.
#[test]
fn invalid_deficit_options_fail_before_any_evaluation() {
    let mut base = domain().config().clone();
    for name in ["q2", "q3"] {
        base.quantities
            .push(QuantityOfInterest::new(name, f64::NEG_INFINITY, 0.0).unwrap());
    }
    base.validate().unwrap();
    let mut zero_factor = base.clone();
    zero_factor.performance_deficit_options.normalization_factor = vec![Some(0.0)];
    let mut negative_weight = base.clone();
    negative_weight.physical_deficit_options.weight = vec![-1.0];
    let mut short_vector = base.clone();
    short_vector.performance_deficit_options.weight = vec![1.0, 2.0];
    for (config, field) in [
        (
            zero_factor,
            "performance_deficit_options.normalization_factor",
        ),
        (negative_weight, "physical_deficit_options.weight"),
        (short_vector, "performance_deficit_options.weight"),
    ] {
        let error = config.validate().unwrap_err();
        assert!(error.to_string().contains(field), "{error}");
        assert!(XRayDomain::new(config).is_err());
    }
}
