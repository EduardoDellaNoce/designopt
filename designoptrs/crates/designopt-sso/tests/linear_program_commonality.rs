//! Protect the linear-program test of planar commonality: a Chebyshev-center witness or a checked Farkas
//! certificate, never a false decision. The fixtures disable the score search, so the program alone decides.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, CornerCut, CornerRemovalRegion, PlanarCut, PlanarRegion,
};
use designopt_sso::family::*;
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::path::Path;

/// Return the unit square.
fn square() -> DesignBox {
    DesignBox::new(Array1::zeros(2), Array1::ones(2)).unwrap()
}

/// Return the planar region of the unit square that keeps `normal · (x - anchor) >= 0`.
fn half_plane(anchor: [f64; 2], normal: [f64; 2]) -> PlanarRegion {
    let cut = PlanarCut::new(
        Array1::from_vec(anchor.to_vec()),
        Array1::from_vec(normal.to_vec()),
        Array1::ones(2),
    )
    .unwrap();
    PlanarRegion::new(square(), vec![cut]).unwrap()
}

/// Return options in which only the linear program can decide.
fn linear_program_only() -> CommonDesignOptions {
    CommonDesignOptions {
        check_score_optimization: false,
        ..CommonDesignOptions::default()
    }
}

/// A thin strip without retained samples is found feasible at its Chebyshev center, with the DesignOptPy reason and status.
#[test]
fn thin_common_region_is_found_feasible() {
    let right = half_plane([0.5, 0.5], [1.0, 0.0]);
    let left = half_plane([0.5005, 0.5], [-1.0, 0.0]);
    let regions: [&dyn CandidateRegion; 2] = [&right, &left];
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let found = find_common_design(&regions, &linear_program_only(), &mut rng, None, None).unwrap();
    assert_eq!(found.outcome, SearchOutcome::Feasible);
    assert_eq!(found.reason, CommonDesignReason::LinearProgram);
    assert_eq!(
        serde_json::to_value(found.reason).unwrap(),
        "linear-program"
    );
    let design = found.design.unwrap();
    assert!(design[0] > 0.5 && design[0] < 0.5005);
    let evidence = found.linear_program.unwrap();
    assert_eq!(evidence.solver_status.as_deref(), Some("optimal"));
    assert_eq!(evidence.outcome, PolyhedralOutcome::Interior);
    assert!(evidence.largest_normalized_residual.unwrap() < 0.0);
    assert_eq!(found.diagnostics.linear_program_tests, 1);
    let without = find_common_design(
        &regions,
        &CommonDesignOptions {
            check_with_linear_program: false,
            ..linear_program_only()
        },
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_eq!(without.outcome, SearchOutcome::SearchMiss);
    assert!(without.linear_program.is_none());
}

/// Disjoint half-planes and an unmet constant row are certified empty with a negative residual; touching half-planes are not.
#[test]
fn only_disjoint_regions_are_certified_failed() {
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let right = half_plane([0.6, 0.5], [1.0, 0.0]);
    let left = half_plane([0.4, 0.5], [-1.0, 0.0]);
    let disjoint = find_common_design(
        &[&right, &left],
        &linear_program_only(),
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_eq!(disjoint.outcome, SearchOutcome::CertifiedInfeasible);
    assert_eq!(
        disjoint.reason,
        CommonDesignReason::LinearProgramCertificate
    );
    assert!(disjoint.design.is_none());
    assert!(
        disjoint
            .linear_program
            .unwrap()
            .certificate_residual
            .unwrap()
            < 0.0
    );
    // The shared line x = 0.5 has zero area but accepted points, so no certificate may hold.
    let touching_right = half_plane([0.5, 0.5], [1.0, 0.0]);
    let touching_left = half_plane([0.5, 0.5], [-1.0, 0.0]);
    let touching = find_common_design(
        &[&touching_right, &touching_left],
        &linear_program_only(),
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_ne!(touching.outcome, SearchOutcome::CertifiedInfeasible);
    assert_eq!(
        touching.linear_program.unwrap().outcome,
        PolyhedralOutcome::Undecided
    );
    // The constant row 0 * x <= -1 holds for no point of the square.
    let constant_rows = LinearInequalities {
        matrix: array![[0.0, 0.0]],
        rhs: array![-1.0],
    };
    let regions: [&dyn CandidateRegion; 1] = [&right];
    let constant = polyhedral_intersection(&regions, &square(), Some(&constant_rows), 0.0).unwrap();
    assert_eq!(constant.outcome, PolyhedralOutcome::Empty);
    assert!(constant.certificate_residual.unwrap() < 0.0);
}

/// Caller rows with extreme coefficients give a correct decision or none, never a false one.
#[test]
fn extreme_row_coefficients_give_no_false_decision() {
    let region = half_plane([0.25, 0.5], [1.0, 0.0]);
    let regions: [&dyn CandidateRegion; 1] = [&region];
    // x1 <= 0.5, written with a coefficient near the top of the floating-point range: feasible.
    let feasible_rows = LinearInequalities {
        matrix: array![[1e300, 0.0]],
        rhs: array![0.5e300],
    };
    let feasible =
        polyhedral_intersection(&regions, &square(), Some(&feasible_rows), 1e-6).unwrap();
    assert_ne!(feasible.outcome, PolyhedralOutcome::Empty);
    if let Some(point) = feasible.point {
        assert!(point[0] >= 0.25 && point[0] <= 0.5);
    }
    // x1 <= -1, written with tiny coefficients: no point of the square satisfies it.
    let empty_rows = LinearInequalities {
        matrix: array![[1e-300, 0.0]],
        rhs: array![-1e-300],
    };
    let empty = polyhedral_intersection(&regions, &square(), Some(&empty_rows), 0.0).unwrap();
    assert_ne!(empty.outcome, PolyhedralOutcome::Interior);
    assert!(empty.point.is_none());
}

/// A row that constraint generation leaves out cannot be violated by an interior answer.
#[test]
fn omitted_near_active_row_gives_no_false_interior() {
    // The generation tolerance ignores a row whose residual lies between the program value `s` and zero,
    // and a value just below zero does not prove that such a row holds.
    // The region keeps x >= 0, which is the whole square. The caller rows make a strip of width 2e-11.
    let region = half_plane([0.0, 0.5], [1.0, 0.0]);
    let regions: [&dyn CandidateRegion; 1] = [&region];
    let mut matrix = Vec::new();
    let mut rhs = Vec::new();
    for _ in 0..8 {
        matrix.extend([1.0, 0.0]); // x <= 0.25
        rhs.push(0.25);
        matrix.extend([-1.0, 0.0]); // x >= 0.25 - 2e-11
        rhs.push(-(0.25 - 2e-11));
    }
    matrix.extend([0.0, -1.0]); // y >= 4e-11
    rhs.push(-4e-11);
    let rows = LinearInequalities {
        matrix: ndarray::Array2::from_shape_vec((rhs.len(), 2), matrix).unwrap(),
        rhs: Array1::from_vec(rhs),
    };
    let evidence = polyhedral_intersection(&regions, &square(), Some(&rows), 0.0).unwrap();
    if evidence.outcome == PolyhedralOutcome::Interior {
        let point = evidence.point.unwrap();
        assert!(point[0] <= 0.25 && point[0] >= 0.25 - 2e-11, "{point}");
        assert!(point[1] >= 4e-11, "{point}");
    }
    assert_ne!(evidence.outcome, PolyhedralOutcome::Empty);
}

/// Return a planar region of the unit square: a regular polygon of `sides` cuts around a center.
fn polygon(center: [f64; 2], radius: f64, sides: usize) -> PlanarRegion {
    let cuts = (0..sides)
        .map(|k| {
            let angle = 2.0 * std::f64::consts::PI * k as f64 / sides as f64;
            let (sin, cos) = angle.sin_cos();
            // The cut keeps the side toward the center: normal points inward.
            PlanarCut::new(
                Array1::from_vec(vec![center[0] + radius * cos, center[1] + radius * sin]),
                Array1::from_vec(vec![-cos, -sin]),
                Array1::ones(2),
            )
            .unwrap()
        })
        .collect();
    PlanarRegion::new(square(), cuts).unwrap()
}

/// Many cuts are decided by the full row set: disjoint polygons are certified empty, and overlapping ones give a witness.
#[test]
fn many_cut_regions_are_decided_by_the_full_row_set() {
    let left = polygon([0.3, 0.5], 0.15, 16);
    let far = polygon([0.7, 0.5], 0.15, 16);
    let near = polygon([0.5, 0.5], 0.15, 16);
    let disjoint: [&dyn CandidateRegion; 2] = [&left, &far];
    let empty = polyhedral_intersection(&disjoint, &square(), None, 0.0).unwrap();
    assert_eq!(empty.row_count, 32);
    assert_eq!(empty.outcome, PolyhedralOutcome::Empty);
    assert!(empty.certificate_residual.unwrap() < 0.0);
    let overlapping: [&dyn CandidateRegion; 2] = [&left, &near];
    let interior = polyhedral_intersection(&overlapping, &square(), None, 0.0).unwrap();
    assert_eq!(interior.outcome, PolyhedralOutcome::Interior);
    let point = interior.point.unwrap();
    for region in overlapping {
        let classified = region
            .classify(point.view().insert_axis(ndarray::Axis(0)))
            .unwrap();
        assert!(classified.is_inside[0]);
    }
}

/// The early linear-program test ends a search without the score search and runs the program once.
#[test]
fn early_linear_program_skips_the_score_search() {
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let right = half_plane([0.6, 0.5], [1.0, 0.0]);
    let left = half_plane([0.4, 0.5], [-1.0, 0.0]);
    let before = CommonDesignOptions {
        linear_program_placement: LinearProgramPlacement::BeforeScoreSearch,
        ..CommonDesignOptions::default()
    };
    let disjoint = find_common_design(&[&right, &left], &before, &mut rng, None, None).unwrap();
    assert_eq!(disjoint.outcome, SearchOutcome::CertifiedInfeasible);
    assert_eq!(
        disjoint.reason,
        CommonDesignReason::LinearProgramCertificate
    );
    assert!(disjoint.search.is_none());
    assert_eq!(disjoint.diagnostics.linear_program_tests, 1);
    let thin_right = half_plane([0.5, 0.5], [1.0, 0.0]);
    let thin_left = half_plane([0.5005, 0.5], [-1.0, 0.0]);
    let witness_only = CommonDesignOptions {
        linear_program_placement: LinearProgramPlacement::WitnessBeforeScoreSearch,
        ..CommonDesignOptions::default()
    };
    let found = find_common_design(
        &[&thin_right, &thin_left],
        &witness_only,
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_eq!(found.outcome, SearchOutcome::Feasible);
    assert_eq!(found.reason, CommonDesignReason::LinearProgram);
    assert!(found.search.is_none());
    assert_eq!(found.diagnostics.linear_program_tests, 1);
    let design = found.design.unwrap();
    assert!(design[0] > 0.5 && design[0] < 0.5005);
}

/// A certificate whose multipliers lie on two of three regions also prunes the later request of those two.
#[test]
fn certified_empty_core_prunes_its_later_request() {
    let right = half_plane([0.6, 0.5], [1.0, 0.0]);
    let left = half_plane([0.4, 0.5], [-1.0, 0.0]);
    let upper = half_plane([0.5, 0.2], [0.0, 1.0]);
    let regions: [&dyn CandidateRegion; 3] = [&right, &left, &upper];
    let result = validate_component_commonality(
        &regions,
        Some(&[vec![true, true, true], vec![true, true, false]]),
        &CommonDesignOptions::default(),
        &GroupingOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(6),
        &mut GroupingExecution::default(),
        None,
    )
    .unwrap();
    assert_eq!(result.failed_patterns, vec![vec![true, true, true]]);
    assert_eq!(result.number_pruned, 1);
    assert_eq!(result.diagnostics.common_design_searches, 1);
    assert!(
        result
            .subset_results
            .iter()
            .any(|subset| subset.members == vec![0, 1]
                && subset.result.outcome == SearchOutcome::CertifiedInfeasible)
    );
}

/// A corner region has no linear membership description, so the test proves nothing about it.
#[test]
fn region_without_linear_membership_gives_no_emptiness_proof() {
    let planar = half_plane([0.6, 0.5], [1.0, 0.0]);
    let corner = CornerRemovalRegion::new(
        square(),
        vec![CornerCut::new(array![0.4, 0.0], array![true, false]).unwrap()],
    )
    .unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let result = find_common_design(
        &[&planar, &corner],
        &linear_program_only(),
        &mut rng,
        None,
        None,
    )
    .unwrap();
    assert_ne!(result.outcome, SearchOutcome::CertifiedInfeasible);
    let evidence = result.linear_program.unwrap();
    assert_eq!(evidence.outcome, PolyhedralOutcome::NotApplicable);
    assert!(!evidence.is_applicable);
}

/// Read one reference vector file of this crate's test data.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("reference vector file exists");
    serde_json::from_str(&text).expect("reference vector file is JSON")
}

/// Return true for the tag `{state: unavailable}`, the DesignOptPy `None`.
fn unavailable(value: &Value) -> bool {
    value
        .get("state")
        .is_some_and(|state| state == "unavailable")
}

/// Decode a number, or the tag `{state: nonfinite, value: NAME}`, as in `general_number_format.rs`.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other:?}"),
    }
}

/// Decode a vector of numbers, or `None` for the unavailable tag.
fn optional_vector(value: &Value) -> Option<Array1<f64>> {
    (!unavailable(value)).then(|| value.as_array().unwrap().iter().map(number).collect())
}

/// Decode a matrix stored as `{shape: [rows, columns], data: row-major values}`.
fn matrix(value: &Value) -> Array2<f64> {
    let shape: Vec<usize> = serde_json::from_value(value["shape"].clone()).unwrap();
    let data = value["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(number)
        .collect();
    Array2::from_shape_vec((shape[0], shape[1]), data).unwrap()
}

/// Decode caller rows `{matrix, rhs}`, or `None` for the unavailable tag.
fn caller_rows(value: &Value) -> Option<(Array2<f64>, Array1<f64>)> {
    (!unavailable(value)).then(|| {
        (
            matrix(&value["matrix"]),
            optional_vector(&value["rhs"]).unwrap(),
        )
    })
}

/// Return one bounding-box region whose domain and box are `[lower, upper]`, and those bounds.
fn bounds_region(case: &Value) -> (BoundingBoxRegion, DesignBox) {
    let bounds = DesignBox::new(
        optional_vector(&case["lower"]).unwrap(),
        optional_vector(&case["upper"]).unwrap(),
    )
    .unwrap();
    (BoundingBoxRegion::new(bounds.clone()).unwrap(), bounds)
}

/// Assert that an optional vector equals its reference within the absolute tolerance 1e-9.
fn assert_optional_vector(actual: Option<&Array1<f64>>, expected: &Value, label: &str) {
    match (actual, optional_vector(expected)) {
        (None, None) => {}
        (Some(actual), Some(expected)) => {
            assert_eq!(actual.len(), expected.len(), "{label}");
            for (a, e) in actual.iter().zip(&expected) {
                assert!(
                    (a - e).abs() <= 1e-9,
                    "{label}: {actual} differs from {expected}"
                );
            }
        }
        (actual, expected) => panic!("{label}: {actual:?} differs from {expected:?}"),
    }
}

/// Run the linear-program test of every case of one reference file and compare its evidence.
fn check_polyhedral_cases(file: &str) {
    for case in reference_vectors(file)["cases"].as_array().unwrap() {
        let label = case["name"].as_str().unwrap();
        let (region, bounds) = bounds_region(case);
        let inequalities = caller_rows(&case["inequalities"])
            .map(|(matrix, rhs)| LinearInequalities { matrix, rhs });
        let equalities =
            caller_rows(&case["equalities"]).map(|(matrix, rhs)| LinearEqualities { matrix, rhs });
        let regions: [&dyn CandidateRegion; 1] = [&region];
        let evidence = polyhedral_intersection_with_equalities(
            &regions,
            &bounds,
            inequalities.as_ref(),
            equalities.as_ref(),
            number(&case["feasibility_tolerance"]),
        )
        .unwrap();
        let expected = &case["expected"];
        assert_eq!(
            serde_json::to_value(evidence.outcome).unwrap(),
            expected["decision"],
            "{label}"
        );
        // DesignOptPy counts every inequality row, and Rust counts the rows after constant rows are removed.
        // No case has a constant row, so the counts agree.
        assert_eq!(
            evidence.row_count as u64,
            expected["row_count"].as_u64().unwrap(),
            "{label}"
        );
        assert_eq!(
            evidence.equality_count as u64,
            expected["equality_count"].as_u64().unwrap(),
            "{label}"
        );
        assert_optional_vector(evidence.point.as_ref(), &expected["point"], label);
        assert_optional_vector(
            evidence.minimax_point.as_ref(),
            &expected["minimax_point"],
            label,
        );
        let value = &expected["largest_normalized_residual"];
        match evidence.largest_normalized_residual {
            None => assert!(unavailable(value), "{label}: s is unavailable"),
            Some(actual) => assert!(
                !unavailable(value) && (actual - number(value)).abs() <= 1e-9,
                "{label}: s = {actual}, expected {value}"
            ),
        }
        let negative = &expected["certificate_residual_negative"];
        match evidence.certificate_residual {
            None => assert!(unavailable(negative), "{label}: no certificate was checked"),
            Some(residual) => assert_eq!(Some(residual < 0.0), negative.as_bool(), "{label}"),
        }
    }
}

/// Caller equality rows join the program and the certificate, with the feasibility tolerance as their allowance.
#[test]
fn equality_rows_match_reference_vectors() {
    check_polyhedral_cases("G059-polyhedral-equality-rows.json");
}

/// Every program optimum keeps its point as `minimax_point`, also for an empty or undecided test, and `point` stays interior.
#[test]
fn minimax_point_matches_reference_vectors() {
    check_polyhedral_cases("G060-minimax-point.json");
}

/// The common-design search checks the minimax point of an undecided test like any witness.
#[test]
fn undecided_program_point_matches_reference_vectors() {
    // The rows `x <= 0.4` and `x >= 0.4 + 5e-7` are empty only by a margin below the tolerance 1e-6, so the
    // minimax point 0.4 + 2.5e-7 meets them; it fails a physical residual of 1 everywhere.
    for case in reference_vectors("G325-undecided-linear-program-witness.json")["cases"]
        .as_array()
        .unwrap()
    {
        let label = case["name"].as_str().unwrap();
        let (region, _) = bounds_region(case);
        let (matrix, rhs) = caller_rows(&case["caller_rows"]).unwrap();
        let (coefficients, offsets) = caller_rows(&case["physical_residual_rows"]).unwrap();
        let options = CommonDesignOptions {
            check_existing_samples: case["options"]["check_existing_samples"].as_bool().unwrap(),
            check_score_optimization: case["options"]["check_score_optimization"]
                .as_bool()
                .unwrap(),
            feasibility_tolerance: number(&case["feasibility_tolerance"]),
            physical_linear_inequalities: Some(LinearInequalities { matrix, rhs }),
            ..CommonDesignOptions::default()
        };
        let mut physical = |point: ndarray::ArrayView1<'_, f64>| {
            Ok((coefficients.dot(&point) - &offsets).to_vec())
        };
        let regions: [&dyn CandidateRegion; 1] = [&region];
        let result = find_common_design(
            &regions,
            &options,
            &mut ChaCha8Rng::seed_from_u64(8),
            Some(&mut physical),
            None,
        )
        .unwrap();
        let expected = &case["expected"];
        assert_eq!(
            serde_json::to_value(result.linear_program.as_ref().unwrap().outcome).unwrap(),
            expected["linear_program_decision"],
            "{label}"
        );
        let feasible = expected["feasible"].as_bool().unwrap();
        assert_eq!(
            result.outcome == SearchOutcome::Feasible,
            feasible,
            "{label}"
        );
        if feasible {
            assert_eq!(result.reason, CommonDesignReason::LinearProgram, "{label}");
        } else {
            assert_eq!(
                result.reason,
                CommonDesignReason::ScoreSearchDisabled,
                "{label}"
            );
        }
        assert_optional_vector(result.design.as_ref(), &expected["design"], label);
    }
}
