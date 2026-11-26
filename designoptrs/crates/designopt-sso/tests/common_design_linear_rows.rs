//! Hard linear rows of the common-design search qualify retained designs, reach the linear program, constrain
//! the score search, and report their rejection reasons and residuals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError};
use designopt_regions::{BoundingBoxRegion, CandidateRegion};
use designopt_sso::family::*;
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::Value;
use std::path::Path;

/// Read one reference-vector file of `tests/data/reference-vectors`.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode a vector of finite numbers.
fn vector(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

/// Decode a matrix `{shape: [rows, columns], data: row-major values}`.
fn matrix(value: &Value) -> Array2<f64> {
    let shape = value["shape"].as_array().unwrap();
    let rows = shape[0].as_u64().unwrap() as usize;
    let columns = shape[1].as_u64().unwrap() as usize;
    Array2::from_shape_vec((rows, columns), vector(&value["data"]).to_vec()).unwrap()
}

/// Decode a box `{lower, upper}`.
fn design_box(value: &Value) -> DesignBox {
    DesignBox::new(vector(&value["lower"]), vector(&value["upper"])).unwrap()
}

/// Return whether a value is the unavailable tag `{"state": "unavailable"}`.
fn unavailable(value: &Value) -> bool {
    value.get("state") == Some(&Value::from("unavailable"))
}

/// Return the two bounding-box regions of the fixture: domain `[0, 4]`, boxes `[0, 2]` and `[1, 3]`.
fn fixture_regions() -> [BoundingBoxRegion; 2] {
    let domain = DesignBox::new(array![0.0], array![4.0]).unwrap();
    [
        BoundingBoxRegion::from_box(
            domain.clone(),
            DesignBox::new(array![0.0], array![2.0]).unwrap(),
        )
        .unwrap(),
        BoundingBoxRegion::from_box(domain, DesignBox::new(array![1.0], array![3.0]).unwrap())
            .unwrap(),
    ]
}

/// The common-design search with linear rows reproduces cases L1 to L6 of the DesignOptPy reference vector.
///
/// Fixture: the regions, known designs, flags, rows, and tolerance of each case of
/// `G342-common-design-linear-rows.json`. L1 to L3 qualify known designs (score search and linear program off);
/// L4 to L6 pass the rows to the linear-program test (no known design, score search off).
/// Tolerances: the outcome, the reason (`serde_json::to_value`, the DesignOptPy text), and the pooled counts
/// compare exactly; the design absolute `1e-9`.
///
/// Regression: the retained-row step or the linear-program test ignores the linear rows, the rows apply
/// without the allowance, or the certificate or the witness check of the program point ignores them.
#[test]
fn common_design_linear_rows_match_reference_vectors() {
    let vectors = reference_vectors("G342-common-design-linear-rows.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let domain = design_box(&case["domain"]);
        let regions = case["boxes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|candidate| {
                BoundingBoxRegion::from_box(domain.clone(), design_box(candidate)).unwrap()
            })
            .collect::<Vec<_>>();
        let references = regions
            .iter()
            .map(|region| region as &dyn CandidateRegion)
            .collect::<Vec<_>>();
        let known = matrix(&case["known_designs"]);
        let rows = |value: &Value| {
            (!unavailable(value)).then(|| (matrix(&value["matrix"]), vector(&value["rhs"])))
        };
        let flags = &case["options"];
        let options = CommonDesignOptions {
            known_designs: known.rows().into_iter().map(|row| row.to_owned()).collect(),
            check_existing_samples: flags["check_existing_samples"].as_bool().unwrap(),
            check_score_optimization: flags["check_score_optimization"].as_bool().unwrap(),
            check_with_linear_program: flags["check_with_linear_program"].as_bool().unwrap(),
            feasibility_tolerance: flags["feasibility_tolerance"].as_f64().unwrap(),
            linear_inequalities: rows(&case["linear_inequalities"])
                .map(|(matrix, rhs)| LinearInequalities { matrix, rhs }),
            linear_equalities: rows(&case["linear_equalities"])
                .map(|(matrix, rhs)| LinearEqualities { matrix, rhs }),
            ..CommonDesignOptions::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let result = find_common_design(&references, &options, &mut rng, None, None).unwrap();
        let expected = &case["expected"];
        assert_eq!(
            serde_json::to_value(result.outcome).unwrap(),
            expected["outcome"],
            "{name}"
        );
        assert_eq!(
            serde_json::to_value(result.reason).unwrap(),
            expected["reason"],
            "{name}"
        );
        assert_eq!(
            result.diagnostics.pooled_rows as u64,
            expected["pooled_rows"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            result.diagnostics.pooled_member_rows as u64,
            expected["pooled_member_rows"].as_u64().unwrap(),
            "{name}"
        );
        if unavailable(&expected["design"]) {
            assert!(result.design.is_none(), "{name}");
        } else {
            let design = result.design.as_ref().unwrap();
            let target = vector(&expected["design"]);
            assert_eq!(design.len(), target.len(), "{name}");
            for (actual, wanted) in design.iter().zip(&target) {
                assert!(
                    (actual - wanted).abs() <= 1e-9,
                    "{name}: {actual} != {wanted}"
                );
            }
        }
    }
}

/// The score search keeps its proposal inside a linear row and reports the rejected start with the reason and
/// the residuals; an overflowing residual rejects every point without an error.
///
/// Fixture: the two regions of the reference vector (common bounds `[1, 2]`), no known design, the native
/// sequential quadratic programming, and the linear program off. L7: the row `x <= 1.1`; the start is the
/// bound midpoint `1.5`, so its residual is `0.4`. L8: the row `f64::MAX * x <= -f64::MAX`, whose residual
/// overflows to `+inf` at every design of `[1, 2]`. Tolerances: the proposal lies in `[1, 1.1 + 1e-6]`; the L7
/// residual absolute `1e-12`; the L8 residual is exactly `+inf`.
///
/// Regression: the solver does not see the rows, the start passes a violated row, or an overflowing residual
/// raises an error or certifies a point.
#[test]
fn score_search_respects_and_reports_linear_rows() {
    let regions = fixture_regions();
    let references: [&dyn CandidateRegion; 2] = [&regions[0], &regions[1]];
    let search = |matrix: Array2<f64>, rhs: Array1<f64>| {
        let options = CommonDesignOptions {
            check_existing_samples: false,
            check_with_linear_program: false,
            linear_inequalities: Some(LinearInequalities { matrix, rhs }),
            ..CommonDesignOptions::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        find_common_design(&references, &options, &mut rng, None, None).unwrap()
    };

    let result = search(array![[1.0]], array![1.1]);
    assert_eq!(result.outcome, SearchOutcome::Feasible);
    assert_eq!(result.reason, CommonDesignReason::ScoreSearchProposal);
    let design = result.design.as_ref().unwrap()[0];
    assert!((1.0..=1.1 + 1e-6).contains(&design), "{design}");
    let incumbent = result
        .evidence
        .as_ref()
        .unwrap()
        .incumbent
        .as_ref()
        .unwrap();
    assert_eq!(incumbent.design, Some(array![1.5]));
    assert_eq!(
        incumbent.rejection_reason,
        Some(RejectionReason::LinearInequality)
    );
    assert_eq!(
        serde_json::to_value(incumbent.rejection_reason).unwrap(),
        "linear-inequality"
    );
    let residual = incumbent.linear_inequality.as_ref().unwrap();
    assert_eq!(residual.len(), 1);
    assert!((residual[0] - 0.4).abs() <= 1e-12, "{residual:?}");
    assert!(incumbent.linear_equality.is_none());
    assert!(incumbent.inequality.is_none());

    let result = search(array![[f64::MAX]], array![-f64::MAX]);
    assert_eq!(result.outcome, SearchOutcome::SearchMiss);
    assert_eq!(result.reason, CommonDesignReason::ScoreSearchMiss);
    let incumbent = result
        .evidence
        .as_ref()
        .unwrap()
        .incumbent
        .as_ref()
        .unwrap();
    assert_eq!(
        incumbent.rejection_reason,
        Some(RejectionReason::NonfiniteLinearResidual)
    );
    assert_eq!(
        serde_json::to_value(incumbent.rejection_reason).unwrap(),
        "nonfinite-linear-residual"
    );
    assert_eq!(incumbent.linear_inequality, Some(vec![f64::INFINITY]));
}

/// Linear rows of another width than the regions, or with a missing right-hand side, are input errors.
///
/// Fixture: the two one-coordinate regions; the row `[1, 2] x <= 1` (two columns), and the row `x <= [1, 2]`
/// (two right-hand sides for one row). Both give `InvalidInput` before any search work.
///
/// Regression: a malformed row set reaches the search and fails later, or is ignored.
#[test]
fn linear_rows_must_match_the_region_width() {
    let regions = fixture_regions();
    let references: [&dyn CandidateRegion; 2] = [&regions[0], &regions[1]];
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    for rows in [
        LinearInequalities {
            matrix: array![[1.0, 2.0]],
            rhs: array![1.0],
        },
        LinearInequalities {
            matrix: array![[1.0]],
            rhs: array![1.0, 2.0],
        },
    ] {
        let options = CommonDesignOptions {
            linear_inequalities: Some(rows),
            ..CommonDesignOptions::default()
        };
        let result = find_common_design(&references, &options, &mut rng, None, None);
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{:?}",
            result.map(|found| found.outcome)
        );
    }
}

/// The grouping functions reject linear rows of another width than the regions before a caller finder runs.
///
/// Fixture: the two one-coordinate regions, the row `[1, 1] x <= 1` (two columns), and a caller finder that counts
/// its calls and returns the witness `[1.5]` of the common bounds `[1, 2]`. A caller finder skips the width check of
/// `find_common_design`, but the grouping functions check its witness against the rows. Expected:
/// `validate_component_commonality` and `clique_compatible_groups` both give `InvalidInput`, and the finder never runs.
///
/// Regression: the witness check of a finder multiplies the rows with the witness and panics on the width mismatch.
#[test]
fn grouping_with_a_finder_rejects_linear_rows_of_another_width() {
    let regions = fixture_regions();
    let references: [&dyn CandidateRegion; 2] = [&regions[0], &regions[1]];
    let common = CommonDesignOptions {
        linear_inequalities: Some(LinearInequalities {
            matrix: array![[1.0, 1.0]],
            rhs: array![1.0],
        }),
        ..CommonDesignOptions::default()
    };
    let calls = std::cell::Cell::new(0_usize);
    let mut finder = |_: &[&dyn CandidateRegion]| {
        calls.set(calls.get() + 1);
        Ok(CommonDesignResult {
            linear_program: None,
            outcome: SearchOutcome::Feasible,
            design: Some(array![1.5]),
            score: Some(-1.0),
            bounds: None,
            termination: FamilyTermination::Complete,
            diagnostics: FamilyDiagnostics::default(),
            search: None,
            adapter_output: None,
            evidence: None,
            reason: CommonDesignReason::ConfiguredFinder,
        })
    };
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let mut execution = GroupingExecution {
        finder: Some(&mut finder),
        ..Default::default()
    };
    let validation = validate_component_commonality(
        &references,
        None,
        &common,
        &GroupingOptions::default(),
        &mut rng,
        &mut execution,
        None,
    );
    assert!(
        matches!(validation, Err(DesignOptError::InvalidInput(_))),
        "{:?}",
        validation.map(|found| found.complete)
    );
    let grouping = clique_compatible_groups(
        &references,
        CliqueSelectionMethod::Auto,
        &common,
        &GroupingOptions::default(),
        &mut rng,
        &mut execution,
        None,
    );
    assert!(
        matches!(grouping, Err(DesignOptError::InvalidInput(_))),
        "{:?}",
        grouping.map(|found| found.complete())
    );
    assert_eq!(calls.get(), 0);
}
