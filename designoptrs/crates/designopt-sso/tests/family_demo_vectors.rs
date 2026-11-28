//! Protect the family behaviors that the product-family lessons show: the search-miss counter, the clique
//! method names, and the grouping, commonality, expansion, and enumeration results of the DesignOptPy lessons.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError};
use designopt_regions::{
    AnalyticalScoreProvider, CandidateRegion, DynamicRegion, RegionDescriptor, RegionResult,
    analytical_region,
};
use designopt_sso::family::{
    AssignmentOrder, AssignmentScheme, BinaryVectorIter, CliqueSelectionMethod,
    CommonDesignOptions, GroupingExecution, GroupingOptions, box_commonality,
    clique_compatible_groups, group_boxes, group_intervals, increase_binary_cardinality,
    restricted_assignment_schemes, vectors_for_assignment_schemes,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::path::Path;

/// Score of a region that accepts a few known points (sites): the distance to the nearest site, less `1e-8`.
#[derive(Clone)]
struct SiteScore {
    /// Accepted site coordinates, at least one.
    centers: Vec<f64>,
}

impl AnalyticalScoreProvider for SiteScore {
    /// Copy the owned sites into independent callback state.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(self.clone()))
    }

    /// Return one score per one-column row; a score at or below zero is inside, so only the sites are inside.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        Ok(Array1::from_shape_fn(samples.nrows(), |row| {
            self.centers
                .iter()
                .map(|center| (samples[[row, 0]] - center).abs())
                .fold(f64::INFINITY, f64::min)
                - 1e-8
        }))
    }
}

/// Return a one-dimensional region with declared and sampling bounds `[lower, upper]` that accepts only `site`
/// and retains it as an inside sample.
fn one_site_region(lower: f64, upper: f64, site: f64) -> DynamicRegion {
    analytical_region(
        RegionDescriptor::new("test.one-site", 1, serde_json::Value::Null).unwrap(),
        DesignBox::new(array![lower], array![upper]).unwrap(),
        None,
        true,
        Some(Box::new(SiteScore {
            centers: vec![site],
        })),
    )
    .unwrap()
    .with_evidence(array![[site]].view())
    .unwrap()
}

/// `search_misses` counts the actual searches that end with neither a witness nor a proof of infeasibility.
///
/// Fixture: region A accepts site 0.1 and region B site 0.9, both in bounds `[0, 1]`; region C accepts 2.5 in
/// `[2, 3]`. The search checks only the retained sites (`check_score_optimization = false`,
/// `stop_when_existing_feasible = true`). The automatic method selects repeat search for three products: it
/// searches the pairs AB (miss: the bounds `[0, 1]` prove nothing), AC and BC (certified by empty common
/// bounds), then AB again, then the three singletons. Without `reuse_search_misses`: 7 searches, 2 misses,
/// 0 cache hits; with it, the second AB query is a cache hit: 6 searches, 1 miss, 1 hit. Groups `(0, 1, 2)` in
/// both. These are the DesignOptPy values. Counts compare exactly.
///
/// Regression: a missed search is not counted, or a certified answer or a reused miss is counted as a miss.
#[test]
fn search_misses_count_searches_without_witness_or_proof() {
    let regions = [
        one_site_region(0.0, 1.0, 0.1),
        one_site_region(0.0, 1.0, 0.9),
        one_site_region(2.0, 3.0, 2.5),
    ];
    let refs: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let common = CommonDesignOptions {
        check_score_optimization: false,
        stop_when_existing_feasible: true,
        ..Default::default()
    };
    for (reuse, searches, misses, hits) in [(false, 7, 2, 0), (true, 6, 1, 1)] {
        let result = clique_compatible_groups(
            &refs,
            CliqueSelectionMethod::Auto,
            &common,
            &GroupingOptions {
                reuse_search_misses: reuse,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(0),
            &mut GroupingExecution::default(),
            None,
        )
        .unwrap();
        let diagnostics = &result.diagnostics;
        assert_eq!(result.assignment.groups(), &[0, 1, 2], "reuse {reuse}");
        assert_eq!(
            diagnostics.common_design_searches, searches,
            "reuse {reuse}"
        );
        assert_eq!(diagnostics.search_misses, misses, "reuse {reuse}");
        assert_eq!(diagnostics.cache_hits, hits, "reuse {reuse}");
    }
}

/// `CliqueSelectionMethod::as_str` gives the four DesignOptPy names, which equal the serde names, and
/// `from_name` reads them back under the choice-name rule (`Repeat_Search` names `repeat-search`).
///
/// Regression: the method names that cross into the shared clique-policy CSV file drift from DesignOptPy.
#[test]
fn clique_method_names_round_trip() {
    for (method, name) in [
        (CliqueSelectionMethod::Auto, "auto"),
        (CliqueSelectionMethod::RepeatSearch, "repeat-search"),
        (CliqueSelectionMethod::DepthLevel, "depth-level"),
        (CliqueSelectionMethod::PureBacktracking, "pure-backtracking"),
    ] {
        assert_eq!(method.as_str(), name);
        assert_eq!(
            CliqueSelectionMethod::from_name(method.as_str()),
            Some(method)
        );
        assert_eq!(
            serde_json::to_value(method).unwrap(),
            serde_json::Value::from(name)
        );
    }
    assert_eq!(
        CliqueSelectionMethod::from_name("Repeat_Search"),
        Some(CliqueSelectionMethod::RepeatSearch)
    );
    assert_eq!(CliqueSelectionMethod::from_name("repeat search"), None);
}

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Return a JSON list of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|item| item.as_f64().expect("number"))
        .collect()
}

/// Return a JSON list of zero-based labels.
fn labels(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|item| usize::try_from(item.as_u64().expect("label")).expect("label fits"))
        .collect()
}

/// Return a JSON matrix of Booleans as rows.
fn bool_rows(value: &Value) -> Vec<Vec<bool>> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| {
            row.as_array()
                .expect("row")
                .iter()
                .map(|item| item.as_bool().expect("flag"))
                .collect()
        })
        .collect()
}

/// Return a JSON matrix of numbers as rows.
fn number_rows(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .expect("rows")
        .iter()
        .map(numbers)
        .collect()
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

/// The greedy interval grouping, the decision of all 63 patterns, and the overlay rows of the shared-interval lesson
/// equal the DesignOptPy results.
///
/// Fixture: `G068-shared-intervals.json`, six intervals. `group_intervals` gives the labels `(0, 1, 2, 2, 0, 2)` and
/// the shared intervals `[4, 6]`, `[2, 3]`, `[8, 8]`. `box_commonality` of the one-dimensional boxes tests all 63
/// patterns in the library order; a pattern with an intersection is feasible and has the intersection bounds, an
/// empty one is infeasible (the vector writes NaN bounds). 23 patterns are feasible; the first four feasible rows are
/// the overlays. Everything compares exactly: the bounds are input values.
///
/// Regression: the grouping, the pattern order, or the intersection rule diverges from DesignOptPy.
#[test]
fn shared_interval_grouping_matches_reference_vectors() {
    let vector = reference_vector("G068-shared-intervals.json");
    let rows = number_rows(&vector["inputs"]["intervals"]);
    let intervals: Vec<[f64; 2]> = rows[0]
        .iter()
        .zip(&rows[1])
        .map(|(&lower, &upper)| [lower, upper])
        .collect();
    let expected = &vector["expected"];
    let grouping = group_intervals(&intervals).unwrap();
    assert_eq!(
        grouping.assignment.groups(),
        labels(&expected["group_labels"])
    );
    let shared = number_rows(&expected["shared_bounds"]);
    assert_eq!(grouping.shared_boxes.len(), shared[0].len());
    for (group, bounds) in grouping.shared_boxes.iter().enumerate() {
        assert_eq!(bounds.lower()[0], shared[0][group]);
        assert_eq!(bounds.upper()[0], shared[1][group]);
    }
    let boxes: Vec<DesignBox> = intervals
        .iter()
        .map(|[lower, upper]| DesignBox::new(array![*lower], array![*upper]).unwrap())
        .collect();
    let entries = box_commonality(&boxes, None, None, None, None)
        .unwrap()
        .remove(0)
        .entries;
    let patterns = bool_rows(&expected["patterns"]);
    let feasible = expected["feasible"].as_array().unwrap();
    let pattern_bounds = expected["pattern_bounds"].as_array().unwrap();
    assert_eq!(entries.len(), patterns.len());
    for (row, entry) in entries.iter().enumerate() {
        assert_eq!(entry.pattern, patterns[row], "row {row}");
        assert_eq!(
            entry.intersection.is_some(),
            feasible[row].as_bool().unwrap(),
            "row {row}"
        );
        match &entry.intersection {
            Some(bounds) => assert_eq!(
                vec![bounds.lower()[0], bounds.upper()[0]],
                numbers(&pattern_bounds[row]),
                "row {row}"
            ),
            None => {
                for value in pattern_bounds[row].as_array().unwrap() {
                    assert_eq!(value["state"], "nonfinite", "row {row}");
                    assert_eq!(value["value"], "nan", "row {row}");
                }
            }
        }
    }
    let rows: Vec<usize> = (0..entries.len())
        .filter(|&row| entries[row].intersection.is_some())
        .collect();
    assert_eq!(
        rows.len(),
        usize::try_from(expected["feasible_count"].as_u64().unwrap()).unwrap()
    );
    assert_eq!(rows[..4].to_vec(), labels(&expected["overlay_rows"]));
}

/// The feasible patterns, their intersections, the generated assignments, the packed lower bounds, the greedy box
/// groupings, and the analytic minimum costs of the box-family lesson equal the DesignOptPy results.
///
/// Fixture: `G068-box-family.json`, six boxes in three variables; component 1 uses `x1` and `x2`, component 2 uses
/// `x3`; cases with the first 3 and the first 6 products. `box_commonality` lists every tested pattern, so the test
/// keeps the entries with an intersection, in their order. `vectors_for_assignment_schemes` generates the assignments
/// (complete restricted enumeration, by-groups order) and packs the lower bounds. The analytic minimum cost
/// `k / 6 + sum_g n_g ||lower_g|| / (0.8 sqrt(2))` is written in this test. Tolerance: patterns and labels exactly;
/// bounds and costs absolute `1e-12`.
///
/// Regression: a library divergence in grouping, commonality, assignment generation, or packing.
#[test]
fn box_family_patterns_match_reference_vectors() {
    let vector = reference_vector("G068-box-family.json");
    let inputs = &vector["inputs"];
    let all_lower = number_rows(&inputs["lower"]);
    let all_upper = number_rows(&inputs["upper"]);
    let components: Vec<Vec<usize>> = inputs["components"]
        .as_array()
        .unwrap()
        .iter()
        .map(labels)
        .collect();
    for case in vector["expected"]["cases"].as_array().unwrap() {
        let count = usize::try_from(case["number_variants"].as_u64().unwrap()).unwrap();
        let boxes: Vec<DesignBox> = (0..count)
            .map(|index| {
                DesignBox::new(
                    Array1::from(all_lower[index].clone()),
                    Array1::from(all_upper[index].clone()),
                )
                .unwrap()
            })
            .collect();
        let commonality = box_commonality(&boxes, Some(&components), None, None, None).unwrap();
        let heuristics = group_boxes(&boxes, Some(&components)).unwrap();
        for (index, expected) in case["components"].as_array().unwrap().iter().enumerate() {
            let context = format!("{count} products, component {}", index + 1);
            let width = components[index].len();
            let feasible: Vec<_> = commonality[index]
                .entries
                .iter()
                .filter_map(|entry| Some((entry.pattern.clone(), entry.intersection.as_ref()?)))
                .collect();
            let patterns: Vec<Vec<bool>> = feasible
                .iter()
                .map(|(pattern, _)| pattern.clone())
                .collect();
            assert_eq!(patterns, bool_rows(&expected["patterns"]), "{context}");
            let lower = Array2::from_shape_vec(
                (feasible.len(), width),
                feasible
                    .iter()
                    .flat_map(|(_, bounds)| bounds.lower().to_vec())
                    .collect(),
            )
            .unwrap();
            let upper = Array2::from_shape_vec(
                (feasible.len(), width),
                feasible
                    .iter()
                    .flat_map(|(_, bounds)| bounds.upper().to_vec())
                    .collect(),
            )
            .unwrap();
            for (row, (low, high)) in number_rows(&expected["lower_bounds"])
                .iter()
                .zip(number_rows(&expected["upper_bounds"]))
                .enumerate()
            {
                assert_close(lower.row(row).as_slice().unwrap(), low, &context);
                assert_close(upper.row(row).as_slice().unwrap(), &high, &context);
            }
            let vectorization = vectors_for_assignment_schemes(
                &[count],
                std::slice::from_ref(&patterns),
                &[vec![lower.view()]],
                None,
            )
            .unwrap()
            .remove(0);
            let assignments: Vec<Vec<usize>> = vectorization
                .assignments
                .iter()
                .map(|assignment| assignment.groups().to_vec())
                .collect();
            assert_eq!(
                assignments,
                expected["assignments"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(labels)
                    .collect::<Vec<_>>(),
                "{context}"
            );
            let heuristic = &heuristics[index];
            assert_eq!(
                heuristic.assignment.groups(),
                labels(&expected["heuristic_labels"]),
                "{context}"
            );
            let bounds = expected["heuristic_bounds"].as_array().unwrap();
            for (group, shared) in heuristic.shared_boxes.iter().enumerate() {
                // The vector holds the shared boxes as (side, coordinate, group): lower bounds first.
                let side = |index: usize| -> Vec<f64> {
                    bounds[index]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|coordinate| coordinate[group].as_f64().unwrap())
                        .collect()
                };
                assert_close(shared.lower().as_slice().unwrap(), &side(0), &context);
                assert_close(shared.upper().as_slice().unwrap(), &side(1), &context);
            }
            if let Some(costs) = expected.get("analytic_minimum_costs") {
                let packed = number_rows(&expected["packed_lower_bounds"]);
                for (assignment, (values, (cost, wanted))) in vectorization.assignments.iter().zip(
                    vectorization
                        .values_by_assignment
                        .iter()
                        .zip(numbers(costs).iter().zip(&packed)),
                ) {
                    let lower = &values[0];
                    assert_close(lower.as_slice().unwrap(), wanted, &context);
                    let groups = assignment.number_of_groups();
                    let block = lower.len() / groups;
                    let weighted: f64 = assignment
                        .memberships()
                        .iter()
                        .enumerate()
                        .map(|(group, members)| {
                            let corner =
                                &lower.as_slice().unwrap()[group * block..(group + 1) * block];
                            members.len() as f64
                                * corner.iter().map(|value| value * value).sum::<f64>().sqrt()
                        })
                        .sum();
                    let minimum = groups as f64 / 6.0 + weighted / (0.8 * 2f64.sqrt());
                    assert!(
                        (minimum - cost).abs() <= 1e-12,
                        "{context}: {minimum} != {cost}"
                    );
                }
            }
        }
    }
}

/// The cardinality expansion of the commonality frontier and the Boolean vectors of one cardinality equal the
/// DesignOptPy results, and rows of different cardinality are an input error.
///
/// Fixture: `G069-cardinality-expansion.json`: six accepted cases (an example, a single row, the full level of width
/// 5 and cardinality 2, duplicates, a full-cardinality row, and no row) with their output rows in descending Boolean
/// order; the mixed case `100, 110`, which expects `InvalidInput("binary vectors must have one common cardinality")`;
/// and the rows of `BinaryVectorIter::new(n, k)` for `(4, 2)`, `(4, 0)`, and `(3, 4)`, the DesignOptPy
/// `all_binary_vectors`. Everything compares exactly.
///
/// Regression: duplicate rows or the row order change, or mixed cardinalities are accepted.
#[test]
fn cardinality_expansion_matches_reference_vectors() {
    let vector = reference_vector("G069-cardinality-expansion.json");
    let inputs = vector["inputs"]["expansions"].as_array().unwrap();
    let expected = vector["expected"]["expansions"].as_array().unwrap();
    assert_eq!(inputs.len(), expected.len());
    for (input, wanted) in inputs.iter().zip(expected) {
        let name = input["name"].as_str().unwrap();
        let result = increase_binary_cardinality(&bool_rows(&input["rows"]));
        if wanted["error"].as_bool().unwrap() {
            assert!(
                matches!(&result, Err(DesignOptError::InvalidInput(message))
                    if message == "binary vectors must have one common cardinality"),
                "{name}: {result:?}"
            );
        } else {
            assert_eq!(result.unwrap(), bool_rows(&wanted["rows"]), "{name}");
        }
    }
    let inputs = vector["inputs"]["binary_vectors"].as_array().unwrap();
    let expected = vector["expected"]["binary_vectors"].as_array().unwrap();
    for (input, wanted) in inputs.iter().zip(expected) {
        let n = usize::try_from(input["n_elements"].as_u64().unwrap()).unwrap();
        let k = usize::try_from(input["n_ones"].as_u64().unwrap()).unwrap();
        let rows: Vec<Vec<bool>> = BinaryVectorIter::new(n, k).collect();
        assert_eq!(rows, bool_rows(&wanted["rows"]), "n={n}, k={k}");
    }
}

/// The restricted assignment enumeration returns exactly the DesignOptPy assignments of a fixed four-product case
/// and of two independent component types in one call.
///
/// Fixture: `G069-restricted-assignments.json`. The four-product case allows `1100, 0011, 1010, 0101, 1000, 0100,
/// 0001` and gives `(0, 0, 1, 1)`, `(0, 1, 0, 1)`, `(0, 1, 0, 2)`, `(0, 1, 2, 2)` in by-groups order, the list of the
/// exhaustive filter of all 15 partitions. The two-component call gives no assignment for the first type (its two
/// allowed groups overlap in product 2) and `(0, 0)`, `(0, 1)` for the second. Everything compares exactly.
///
/// Regression: the pruned enumeration drops or adds an allowed assignment, or changes the by-groups order.
#[test]
fn restricted_assignments_match_reference_vectors() {
    let vector = reference_vector("G069-restricted-assignments.json");
    let groups = |schemes: &[AssignmentScheme]| -> Vec<Vec<usize>> {
        schemes
            .iter()
            .map(|scheme| scheme.groups().to_vec())
            .collect()
    };
    let expected_rows = |value: &Value| -> Vec<Vec<usize>> {
        value.as_array().unwrap().iter().map(labels).collect()
    };
    let single = &vector["inputs"]["single"];
    let result = restricted_assignment_schemes(
        &[usize::try_from(single["n_variants"].as_u64().unwrap()).unwrap()],
        &[bool_rows(&single["allowed"])],
        AssignmentOrder::ByGroups,
        None,
    )
    .unwrap();
    assert!(result.complete);
    assert_eq!(
        groups(&result.schemes_by_component[0]),
        expected_rows(&vector["expected"]["single"])
    );
    let components = vector["inputs"]["components"].as_array().unwrap();
    let widths: Vec<usize> = components
        .iter()
        .map(|component| usize::try_from(component["n_variants"].as_u64().unwrap()).unwrap())
        .collect();
    let allowed: Vec<Vec<Vec<bool>>> = components
        .iter()
        .map(|component| bool_rows(&component["allowed"]))
        .collect();
    let result =
        restricted_assignment_schemes(&widths, &allowed, AssignmentOrder::ByGroups, None).unwrap();
    let expected = vector["expected"]["components"].as_array().unwrap();
    assert_eq!(result.schemes_by_component.len(), expected.len());
    for (schemes, wanted) in result.schemes_by_component.iter().zip(expected) {
        assert_eq!(groups(schemes), expected_rows(wanted));
    }
}
