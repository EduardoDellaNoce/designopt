//! Protect the budgeted unrestricted assignment enumeration against the DesignOptPy reference vectors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_sso::family::*;
use serde_json::Value;
use std::path::Path;

/// Read one reference vector file of this crate's test data.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("reference vector file exists");
    serde_json::from_str(&text).expect("reference vector file is JSON")
}

/// Decode a nonnegative integer, or `None` for the tag `{state: unavailable}`.
fn optional_count(value: &Value) -> Option<usize> {
    if value
        .get("state")
        .is_some_and(|state| state == "unavailable")
    {
        return None;
    }
    Some(value.as_u64().expect("nonnegative integer") as usize)
}

/// The budgeted enumeration returns the DesignOptPy schemes, completion, stop reason, and state count.
///
/// Every case of `G054-budgeted-enumeration.json` (`n = 0..4`, both orders, budgets none, 0, 1, 2, 3, 5,
/// 8, and 12) gives the same values (exact). A complete run also equals `all_assignment_schemes`.
/// Regression: a budget that counts results instead of entered states, a prefix that leaves the
/// group-count order, a budget that stops one state early or late, or an abbreviation of an order name.
/// Order names follow the choice-name rule, so `By_Groups` names `by-groups`.
#[test]
fn budgeted_enumeration_matches_reference_vectors() {
    let file = reference_vectors("G054-budgeted-enumeration.json");
    for case in file["cases"].as_array().expect("cases") {
        let n_variants = case["n_variants"].as_u64().unwrap() as usize;
        let name = case["order"].as_str().unwrap();
        let order = AssignmentOrder::from_name(name).expect("known order name");
        assert_eq!(order.as_str(), name);
        let budget = optional_count(&case["evaluation_budget"]);
        let label = format!("n = {n_variants}, {name}, budget {budget:?}");
        let result = enumerate_assignment_schemes(n_variants, order, budget).unwrap();
        let expected = &case["expected"];
        let schemes: Vec<Vec<usize>> = result
            .schemes
            .iter()
            .map(|scheme| scheme.groups().to_vec())
            .collect();
        let expected_schemes: Vec<Vec<usize>> =
            serde_json::from_value(expected["schemes"].clone()).unwrap();
        assert_eq!(schemes, expected_schemes, "{label}");
        assert_eq!(result.complete, expected["complete"], "{label}");
        assert_eq!(
            serde_json::to_value(result.stop_reason).unwrap(),
            expected["stop_reason"],
            "{label}"
        );
        assert_eq!(
            result.visited_states as u64,
            expected["visited_states"].as_u64().unwrap(),
            "{label}"
        );
        if result.complete {
            assert_eq!(
                result.schemes,
                all_assignment_schemes(n_variants, order).unwrap(),
                "{label}"
            );
        }
    }
    assert_eq!(AssignmentOrder::from_name("rgs"), None);
    assert_eq!(
        AssignmentOrder::from_name("By_Groups"),
        Some(AssignmentOrder::ByGroups)
    );
}
