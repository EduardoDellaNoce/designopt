//! Protects the choice-name rule of the SSO enumerations that tables and bindings parse.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_sso::{LeannessPolicy, RequirementSpace, TrimmingPasses};

/// Case and separator variants select the canonical SSO choice, and a near miss selects nothing.
#[test]
fn sso_names_select_the_canonical_choice() {
    assert_eq!(
        RequirementSpace::from_name("OMEGA1"),
        Some(RequirementSpace::Omega1)
    );
    assert_eq!(
        TrimmingPasses::from_name("FULL"),
        Some(TrimmingPasses::Full)
    );
    let policy = LeannessPolicy::from_name("End_Only").expect("End_Only names end-only");
    assert_eq!(policy, LeannessPolicy::EndOnly);
    assert_eq!(policy.as_str(), "end-only");
    // `end only` keeps its space and `omega_1` reads `_` as `-`, so neither names a choice.
    assert_eq!(LeannessPolicy::from_name("end only"), None);
    assert_eq!(RequirementSpace::from_name("omega_1"), None);
}
