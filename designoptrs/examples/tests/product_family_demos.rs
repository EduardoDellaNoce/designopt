//! Behavior tests of the product-family lessons: the clique-policy comparison and its shared evidence file, the
//! circle bounds, and the interval frontier agree with the DesignOptPy reference vectors, and the site helpers reject
//! malformed inputs with the shared input-rule message.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::{DesignBox, DesignOptError};
use designopt_examples::product_family_demos::{
    CIRCLE_CENTERS, CIRCLE_RADII, CliquePolicyCase, CliquePolicyRecord, circle_regions,
    clique_policy_cases, clique_policy_csv, clique_policy_grouping, compare_clique_policies,
    exact_minimum_groups, interval_commonality_frontier, site_coordinates, site_regions,
    stop_reason_name,
};
use designopt_regions::CandidateRegion;
use designopt_sso::family::{
    CliqueSelectionMethod, CommonDesignOptions, ContinuousSearchMethod, ContinuousSearchOptions,
    GroupingExecution, GroupingOptions, all_inclusive_bounds, common_bounds,
    validate_component_commonality,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return a JSON array of numbers as `f64` values.
fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

/// Return a JSON array of zero-based indices.
fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| usize::try_from(entry.as_u64().unwrap()).unwrap())
        .collect()
}

/// Return a JSON matrix of Booleans as rows.
fn bool_rows(value: &Value) -> Vec<Vec<bool>> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|entry| entry.as_bool().unwrap())
                .collect()
        })
        .collect()
}

/// Return a JSON count as `usize`.
fn count(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}

/// Compare one comparison record and its grouping with one expected record of `G066-clique-policy-cases.json`.
fn assert_clique_record(
    case: &CliquePolicyCase,
    record: &CliquePolicyRecord,
    budget: usize,
    expected: &Value,
) {
    let context = format!("{} {}", case.name, expected["requested_method"]);
    assert_eq!(
        record.requested_method.as_str(),
        expected["requested_method"],
        "{context}"
    );
    assert_eq!(
        record.selected_method.as_str(),
        expected["selected_method"],
        "{context}"
    );
    for (actual, key) in [
        (record.groups, "groups"),
        (record.subset_results, "subset_results"),
        (record.common_design_searches, "common_design_searches"),
        (record.cache_hits, "cache_hits"),
        (record.search_misses, "search_misses"),
        (record.assigned_products, "assigned_products"),
    ] {
        assert_eq!(actual, count(&expected[key]), "{context} {key}");
    }
    assert_eq!(
        record.complete,
        expected["complete"].as_bool().unwrap(),
        "{context}"
    );
    assert!(record.feasible, "{context}");
    let regions = site_regions(&case.allowed).unwrap();
    let refs: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let grouping = clique_policy_grouping(&refs, record.requested_method, Some(budget)).unwrap();
    assert_eq!(
        grouping.variant_indices,
        indices(&expected["variant_indices"]),
        "{context}"
    );
    assert_eq!(
        grouping.assignment.groups(),
        indices(&expected["assignment"]).as_slice(),
        "{context}"
    );
    assert_eq!(
        grouping.unresolved_variants,
        indices(&expected["unresolved_variants"]),
        "{context}"
    );
    assert_eq!(
        stop_reason_name(grouping.stop_reason),
        expected["stop_reason"],
        "{context}"
    );
}

/// The comparison reproduces every DesignOptPy record of the five site families and of the budget stop.
///
/// Fixture: `G066-clique-policy-cases.json`. The test checks that `clique_policy_cases` holds the vector's names and
/// allowed matrices, that `site_coordinates` gives its sites, and that `exact_minimum_groups` gives its minima. It
/// then runs `compare_clique_policies` with the four methods and budget 10000, and compares the method names, the
/// group count, the subset results, the searches, the cache hits, the search misses, completion, and the assigned
/// products of each record; the variant indices, assignment, unresolved variants, and stop reason come from
/// `clique_policy_grouping` with the same inputs. The budget case (separated-medium, pure backtracking, budget 45)
/// assigns `(0, 3, 6)` after 45 searches and stops with `evaluation-budget`. Everything compares exactly.
///
/// Regression: the native policies, counters, sites, or the exact reference diverge from DesignOptPy.
#[test]
fn clique_policy_cases_match_reference_vectors() {
    let vector = reference_vector("G066-clique-policy-cases.json");
    let inputs = &vector["inputs"];
    let methods: Vec<CliqueSelectionMethod> = inputs["methods"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| CliqueSelectionMethod::from_name(name.as_str().unwrap()).unwrap())
        .collect();
    let budget = count(&inputs["evaluation_budget"]);
    let cases = clique_policy_cases();
    let input_cases = inputs["cases"].as_array().unwrap();
    assert_eq!(cases.len(), input_cases.len());
    for (case, input) in cases.iter().zip(input_cases) {
        assert_eq!(case.name, input["name"]);
        assert_eq!(case.allowed, bool_rows(&input["allowed"]), "{}", case.name);
    }
    let records = compare_clique_policies(&cases, &methods, Some(budget)).unwrap();
    let expected_cases = vector["expected"]["cases"].as_array().unwrap();
    assert_eq!(records.len(), cases.len() * methods.len());
    for (index, (case, expected)) in cases.iter().zip(expected_cases).enumerate() {
        assert_eq!(case.name, expected["name"]);
        assert_eq!(
            site_coordinates(case.allowed[0].len()),
            floats(&expected["sites"]),
            "{}",
            case.name
        );
        assert_eq!(
            exact_minimum_groups(&case.allowed).unwrap(),
            count(&expected["exact_minimum_groups"]),
            "{}",
            case.name
        );
        let expected_records = expected["records"].as_array().unwrap();
        let case_records = &records[index * methods.len()..(index + 1) * methods.len()];
        for (record, wanted) in case_records.iter().zip(expected_records) {
            assert_eq!(record.case, case.name);
            assert_clique_record(case, record, budget, wanted);
        }
    }
    let budget_input = &inputs["budget_case"];
    let case = cases
        .iter()
        .find(|case| case.name == budget_input["case"])
        .unwrap();
    let method =
        CliqueSelectionMethod::from_name(budget_input["method"].as_str().unwrap()).unwrap();
    let budget = count(&budget_input["evaluation_budget"]);
    let records =
        compare_clique_policies(std::slice::from_ref(case), &[method], Some(budget)).unwrap();
    assert_clique_record(
        case,
        &records[0],
        budget,
        &vector["expected"]["budget_case"],
    );
}

/// The evidence file has the shared header, one line per record, lowercase Booleans, and six-decimal seconds.
///
/// Fixture: two hand-made records, the DesignOptPy test records (elapsed seconds `0.0123456789` and `2.5`). The
/// expected text is the DesignOptPy file text byte for byte; every line ends with `\n`.
///
/// Regression: the shared file format drifts from DesignOptPy.
#[test]
fn clique_policy_csv_has_the_shared_header_and_one_row_per_record() {
    let first = CliquePolicyRecord {
        case: "shared-small".into(),
        variants: 4,
        requested_method: CliqueSelectionMethod::Auto,
        selected_method: CliqueSelectionMethod::RepeatSearch,
        groups: 1,
        exact_minimum_groups: 1,
        feasible: true,
        subset_results: 7,
        common_design_searches: 7,
        cache_hits: 0,
        search_misses: 0,
        complete: true,
        assigned_products: 4,
        elapsed_seconds: 0.0123456789,
    };
    let second = CliquePolicyRecord {
        case: "separated-medium".into(),
        variants: 9,
        requested_method: CliqueSelectionMethod::PureBacktracking,
        selected_method: CliqueSelectionMethod::PureBacktracking,
        groups: 1,
        exact_minimum_groups: 3,
        feasible: true,
        subset_results: 4,
        common_design_searches: 45,
        cache_hits: 0,
        search_misses: 36,
        complete: false,
        assigned_products: 3,
        elapsed_seconds: 2.5,
    };
    assert_eq!(
        clique_policy_csv(&[first, second]),
        "case,variants,requested_method,selected_method,groups,exact_minimum_groups,feasible,\
         subset_results,common_design_searches,cache_hits,search_misses,complete,assigned_products,\
         elapsed_seconds\n\
         shared-small,4,auto,repeat-search,1,1,true,7,7,0,0,true,4,0.012346\n\
         separated-medium,9,pure-backtracking,pure-backtracking,1,3,true,4,45,0,36,false,3,2.500000\n"
    );
}

/// Both site helpers reject every malformed `allowed` input with the one input-rule message of DesignOptPy.
///
/// Fixture: no row, ragged rows (the Rust form of a non-matrix input), a row without a site column, and a product
/// without an accepted site. Each case expects `InvalidInput("every product must accept at least one site")` from
/// `site_regions` and from `exact_minimum_groups`.
///
/// Regression: a malformed input gives another message or another error kind.
#[test]
fn site_helpers_reject_a_bad_allowed_matrix_with_the_input_rule_message() {
    let cases: [Vec<Vec<bool>>; 4] = [
        Vec::new(),
        vec![vec![true, false], vec![true]],
        vec![Vec::new(), Vec::new()],
        vec![vec![true], vec![false]],
    ];
    let rule = |error: Option<DesignOptError>| {
        matches!(error, Some(DesignOptError::InvalidInput(message))
            if message == "every product must accept at least one site")
    };
    for allowed in &cases {
        assert!(
            rule(site_regions(allowed).err()),
            "site_regions {allowed:?}"
        );
        assert!(
            rule(exact_minimum_groups(allowed).err()),
            "exact_minimum_groups {allowed:?}"
        );
    }
}

/// Return the `{lower, upper}` box of a JSON record, or `None` for the `{"state": "unavailable"}` tag.
fn optional_box(value: &Value) -> Option<(Vec<f64>, Vec<f64>)> {
    (value.get("state").is_none()).then(|| (floats(&value["lower"]), floats(&value["upper"])))
}

/// Assert that two vectors agree within absolute `1e-12`.
fn assert_close(actual: &[f64], expected: &[f64], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}");
    for (value, target) in actual.iter().zip(expected) {
        assert!(
            (value - target).abs() <= 1e-12,
            "{context}: {actual:?} != {expected:?}"
        );
    }
}

/// The circle regions give the DesignOptPy common and all-inclusive bounds for 1 to 5 products, and the commonality
/// validation of 3 products certifies exactly the pair of products 1 and 2 by its empty common bounds.
///
/// Fixture: `G067-circle-bounds.json` (centers, radii, and the bounds of `c - r` and `c + r` in floating point). The
/// all-inclusive bounds come from the sampling boxes of the regions. The validation uses the lesson settings
/// (sequential quadratic programming with 5 iterations, 8 explicit checks). Tolerance: bounds absolute `1e-12`;
/// availability and masks exactly.
///
/// Regression: the circle construction or the bound semantics (empty common bounds as a proof) diverge.
#[test]
fn circle_bounds_match_reference_vectors() {
    let vector = reference_vector("G067-circle-bounds.json");
    let inputs = &vector["inputs"];
    let centers: Vec<Vec<f64>> = inputs["centers"]
        .as_array()
        .unwrap()
        .iter()
        .map(floats)
        .collect();
    assert_eq!(
        CIRCLE_CENTERS
            .iter()
            .map(|center| center.to_vec())
            .collect::<Vec<_>>(),
        centers
    );
    assert_eq!(CIRCLE_RADII.to_vec(), floats(&inputs["radii"]));
    for expected in vector["expected"]["bounds"].as_array().unwrap() {
        let products = count(&expected["number_variants"]);
        let regions = circle_regions(products).unwrap();
        let refs: Vec<&dyn CandidateRegion> = regions
            .iter()
            .map(|region| region as &dyn CandidateRegion)
            .collect();
        let shared = common_bounds(&refs).unwrap();
        match optional_box(&expected["common_bounds"]) {
            None => assert!(shared.is_none(), "{products} products: common bounds"),
            Some((lower, upper)) => {
                let shared = shared.expect("common bounds exist");
                assert_close(shared.lower().as_slice().unwrap(), &lower, "common lower");
                assert_close(shared.upper().as_slice().unwrap(), &upper, "common upper");
            }
        }
        let boxes: Vec<DesignBox> = refs
            .iter()
            .map(|region| region.sampling_box().clone())
            .collect();
        let inclusive = all_inclusive_bounds(&boxes).unwrap();
        let (lower, upper) = optional_box(&expected["inclusive_bounds"]).unwrap();
        assert_close(
            inclusive.lower().as_slice().unwrap(),
            &lower,
            "inclusive lower",
        );
        assert_close(
            inclusive.upper().as_slice().unwrap(),
            &upper,
            "inclusive upper",
        );
    }
    let regions = circle_regions(3).unwrap();
    let refs: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let commonality = validate_component_commonality(
        &refs,
        None,
        &CommonDesignOptions {
            search: ContinuousSearchOptions {
                method: ContinuousSearchMethod::SequentialQuadraticProgramming,
                maximum_iterations: 5,
                ..Default::default()
            },
            ..Default::default()
        },
        &GroupingOptions {
            evaluation_budget: Some(8),
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(4),
        &mut GroupingExecution::default(),
        None,
    )
    .unwrap();
    assert_eq!(
        commonality.failed_patterns,
        bool_rows(&vector["expected"]["certified_patterns_for_3"])
    );
}

/// The interval frontier with the midpoint rule gives the DesignOptPy witnessed, failed, and unresolved patterns,
/// witnesses, bounds, counts, and completion for the mixed and the disjoint interval families.
///
/// Fixture: `G069-commonality-frontier.json`: the mixed family `[0, 4]`, `[1, 3]`, `[3.5, 5]` (pair `011` certified,
/// triple pruned) and the disjoint family `[0, 1]`, `[2, 3]`, `[4, 5]` (every pair certified, no triple), each
/// validated by `interval_commonality_frontier` with 7 explicit checks. Patterns compare as sets with their witness and
/// bounds attached, because the level order of the two implementations may differ. Tolerance: witnesses and bounds
/// absolute `1e-12`; patterns, counts, completion, and the stop reason exactly.
///
/// Regression: the midpoint rule, the verified witness, the superset pruning, or the level stop diverges.
#[test]
fn commonality_frontier_matches_reference_vectors() {
    let vector = reference_vector("G069-commonality-frontier.json");
    for name in ["mixed", "disjoint"] {
        let intervals: Vec<[f64; 2]> = vector["inputs"][name]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let values = floats(row);
                [values[0], values[1]]
            })
            .collect();
        let result = interval_commonality_frontier(&intervals).unwrap();
        let expected = &vector["expected"][name];
        let patterns = bool_rows(&expected["patterns"]);
        let witnesses = floats(&expected["witnesses"]);
        let lower = floats(&expected["lower_bounds"]);
        let upper = floats(&expected["upper_bounds"]);
        assert_eq!(result.patterns.len(), patterns.len(), "{name}");
        for (row, pattern) in result.patterns.iter().enumerate() {
            let index = patterns
                .iter()
                .position(|wanted| wanted == pattern)
                .unwrap_or_else(|| panic!("{name}: unexpected pattern {pattern:?}"));
            assert_close(&[result.designs[row][0]], &[witnesses[index]], name);
            assert_close(&[result.lower_bounds[row][0]], &[lower[index]], name);
            assert_close(&[result.upper_bounds[row][0]], &[upper[index]], name);
        }
        let as_set = |rows: &[Vec<bool>]| {
            rows.iter()
                .cloned()
                .collect::<std::collections::BTreeSet<_>>()
        };
        assert_eq!(
            as_set(&result.failed_patterns),
            as_set(&bool_rows(&expected["failed_patterns"])),
            "{name}"
        );
        assert_eq!(
            as_set(&result.unresolved_patterns),
            as_set(&bool_rows(&expected["unresolved_patterns"])),
            "{name}"
        );
        assert_eq!(
            result.number_evaluations,
            count(&expected["number_evaluations"]),
            "{name}"
        );
        assert_eq!(
            result.number_pruned,
            count(&expected["number_pruned"]),
            "{name}"
        );
        assert_eq!(
            result.complete,
            expected["complete"].as_bool().unwrap(),
            "{name}"
        );
        assert_eq!(
            stop_reason_name(result.stop_reason),
            expected["stop_reason"],
            "{name}"
        );
    }
}
