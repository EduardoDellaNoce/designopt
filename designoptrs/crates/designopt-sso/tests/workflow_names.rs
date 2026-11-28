//! Workflow names select native SSO policies without changing search defaults.

use designopt_sso::{
    GrowthAdaptation, LeannessPolicy, RequirementSpace, TrimmingOrderMode, TrimmingPasses,
};

/// Check the names under the choice-name rule and the rejection of unrelated inputs for one native workflow policy.
fn check_names<T: Copy + std::fmt::Debug + PartialEq>(
    cases: &[(T, &str)],
    name: fn(T) -> &'static str,
    parse: fn(&str) -> Option<T>,
) {
    for &(policy, expected) in cases {
        assert_eq!(name(policy), expected);
        assert_eq!(parse(expected), Some(policy));
        assert_eq!(
            parse(&expected.to_ascii_uppercase().replace('-', "_")),
            Some(policy)
        );
    }
    for unsupported in ["", "ful l", "low-to-high", "unknown"] {
        assert_eq!(parse(unsupported), None);
    }
}

/// Stable lowercase controls retain all search choices and the established defaults.
#[test]
fn names_preserve_requirement_space_and_search_policies() {
    check_names(
        &[
            (RequirementSpace::Omega0, "Omega0"),
            (RequirementSpace::Omega1, "Omega1"),
            (RequirementSpace::Omega2, "Omega2"),
            (RequirementSpace::Omega3, "Omega3"),
        ],
        RequirementSpace::as_str,
        RequirementSpace::from_name,
    );
    check_names(
        &[
            (TrimmingPasses::Single, "single"),
            (TrimmingPasses::Full, "full"),
            (TrimmingPasses::Reduced, "reduced"),
        ],
        TrimmingPasses::as_str,
        TrimmingPasses::from_name,
    );
    check_names(
        &[
            (TrimmingOrderMode::ScoreAscending, "score-ascending"),
            (TrimmingOrderMode::ScoreDescending, "score-descending"),
            (
                TrimmingOrderMode::ScoreAscendingThenDescending,
                "score-ascending-then-descending",
            ),
            (TrimmingOrderMode::Random, "random"),
        ],
        TrimmingOrderMode::as_str,
        TrimmingOrderMode::from_name,
    );
    check_names(
        &[
            (LeannessPolicy::Always, "always"),
            (LeannessPolicy::EndOnly, "end-only"),
            (LeannessPolicy::Never, "never"),
        ],
        LeannessPolicy::as_str,
        LeannessPolicy::from_name,
    );
    check_names(
        &[
            (GrowthAdaptation::Linear, "linear"),
            (GrowthAdaptation::Volume, "volume"),
            (GrowthAdaptation::VolumeConservative, "volume-conservative"),
        ],
        GrowthAdaptation::as_str,
        GrowthAdaptation::from_name,
    );
    assert_eq!(RequirementSpace::default().as_str(), "Omega2");
    assert_eq!(TrimmingPasses::default().as_str(), "full");
    assert_eq!(
        TrimmingOrderMode::default().as_str(),
        "score-ascending-then-descending"
    );
    assert_eq!(LeannessPolicy::default().as_str(), "always");
    assert_eq!(GrowthAdaptation::default().as_str(), "volume");
    for retired in ["both", "low_to_high", "high_to_low", "score-both"] {
        assert_eq!(TrimmingOrderMode::from_name(retired), None);
    }
}
