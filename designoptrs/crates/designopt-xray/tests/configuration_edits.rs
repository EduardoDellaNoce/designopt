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
