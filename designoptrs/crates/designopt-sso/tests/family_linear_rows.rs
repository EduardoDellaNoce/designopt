//! Prepared linear rows of each sharing assignment constrain the family cost search and its verification, and
//! malformed rows or common-design rows of a family search are input errors before any solve.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError};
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

/// Decode a matrix of nested row lists.
fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    let width = rows[0].as_array().unwrap().len();
    Array2::from_shape_fn((rows.len(), width), |(i, j)| rows[i][j].as_f64().unwrap())
}

/// Decode zero-based group labels.
fn labels(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_u64().unwrap() as usize)
        .collect()
}

/// The box family search with prepared linear rows reproduces the DesignOptPy reference vector.
///
/// Fixture: `G349-family-linear-rows.json`: two variant boxes `[0, 1]` on the component coordinate `[0]`, the
/// cost `sum(design)` of the packed design, the default native sequential quadratic programming, and the rows
/// `x >= 0.8` of `(0, 0)` and `x0 + x1 >= 1.2` of `(0, 1)` in `FamilyExecution::prepared_assignments`.
/// Per assignment: the cost and the design of `(0, 0)` absolute `1e-6` (the vector comes from SLSQP), the
/// design sum of `(0, 1)` at least `1.2 - 1e-6` (every optimum lies on `x0 + x1 = 1.2`), the source and the
/// incumbent reason (`serde_json::to_value`) exact, the incumbent design exact, and its linear residual
/// absolute `1e-12`.
///
/// Regression: a cost search ignores the rows, applies the rows of another assignment, or keeps a start that
/// violates its rows.
#[test]
fn prepared_linear_rows_match_the_reference_vector() {
    let vectors = reference_vectors("G349-family-linear-rows.json");
    let case = &vectors["cases"][0];
    let lower = matrix(&case["boxes"][0]);
    let upper = matrix(&case["boxes"][1]);
    let boxes = (0..lower.ncols())
        .map(|variant| {
            DesignBox::new(
                lower.column(variant).to_owned(),
                upper.column(variant).to_owned(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let coordinates = labels(&case["component_indices"][0]);
    let mut execution = FamilyExecution::default();
    for entry in case["linear_inequalities"].as_array().unwrap() {
        execution.prepared_assignments.insert(
            AssignmentScheme::new(labels(&entry["groups"])).unwrap(),
            PreparedFamilyAssignment {
                linear_inequalities: Some(LinearInequalities {
                    matrix: matrix(&entry["matrix"]),
                    rhs: vector(&entry["rhs"]),
                }),
                ..Default::default()
            },
        );
    }
    let options = FamilyOptimizationOptions {
        feasibility_tolerance: case["feasibility_tolerance"].as_f64().unwrap(),
        ..FamilyOptimizationOptions::default()
    };
    let result = optimize_product_family_with_execution(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &coordinates,
        },
        None,
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        |design, _| Ok(design.sum()),
        None,
        None,
        &mut execution,
    )
    .unwrap();
    let candidates = result.candidates.unwrap();
    for expected in case["expected"]["assignments"].as_array().unwrap() {
        let groups = labels(&expected["groups"]);
        let candidate = candidates
            .iter()
            .find(|candidate| candidate.assignment.groups() == groups.as_slice())
            .unwrap_or_else(|| panic!("no candidate {groups:?}"));
        let cost = candidate.cost.unwrap();
        assert!(
            (cost - expected["cost"].as_f64().unwrap()).abs() <= 1e-6,
            "{groups:?}: {cost}"
        );
        let design = candidate.design.as_ref().unwrap();
        if groups == [0, 0] {
            let wanted = vector(&expected["design"]);
            assert!((design[0] - wanted[0]).abs() <= 1e-6, "{design}");
        } else {
            assert!(design.sum() >= 1.2 - 1e-6, "{design}");
        }
        assert_eq!(
            serde_json::to_value(candidate.evidence.source).unwrap(),
            expected["source"]
        );
        let incumbent = candidate.evidence.incumbent.as_ref().unwrap();
        assert_eq!(
            incumbent.design,
            Some(vector(&expected["incumbent_design"]))
        );
        assert_eq!(
            serde_json::to_value(incumbent.rejection_reason).unwrap(),
            expected["incumbent_reason"]
        );
        let residual = incumbent.linear_inequality.as_ref().unwrap();
        let wanted = vector(&expected["incumbent_linear_inequality"]);
        assert_eq!(residual.len(), wanted.len());
        for (actual, target) in residual.iter().zip(&wanted) {
            assert!((actual - target).abs() <= 1e-12, "{groups:?}: {actual}");
        }
    }
}

/// Prepared rows of another packed width, and common-design rows of a family search, are input errors before
/// any cost call.
///
/// Fixture: the two variant boxes `[0, 1]` and a cost callback that counts its calls. The entry
/// `(0, 1): [1] x <= 0.5` has one column for a packed width of two; `FamilyOptimizationOptions` whose
/// `common_design.linear_inequalities` holds `x <= 0.5` must fail `validate`.
///
/// Regression: a malformed row set reaches a solve, or the witness search alone applies rows that the cost
/// check ignores.
#[test]
fn prepared_linear_rows_must_match_the_packed_width() {
    let boxes = [
        DesignBox::new(array![0.0], array![1.0]).unwrap(),
        DesignBox::new(array![0.0], array![1.0]).unwrap(),
    ];
    let mut calls = 0_usize;
    let mut execution = FamilyExecution::default();
    execution.prepared_assignments.insert(
        AssignmentScheme::new(vec![0, 1]).unwrap(),
        PreparedFamilyAssignment {
            linear_inequalities: Some(LinearInequalities {
                matrix: array![[1.0]],
                rhs: array![0.5],
            }),
            ..Default::default()
        },
    );
    let result = optimize_product_family_with_execution(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        None,
        &FamilyOptimizationOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
        |design, _| {
            calls += 1;
            Ok(design.sum())
        },
        None,
        None,
        &mut execution,
    );
    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    assert_eq!(calls, 0);

    let options = FamilyOptimizationOptions {
        common_design: CommonDesignOptions {
            linear_inequalities: Some(LinearInequalities {
                matrix: array![[1.0]],
                rhs: array![0.5],
            }),
            ..CommonDesignOptions::default()
        },
        ..FamilyOptimizationOptions::default()
    };
    match options.validate() {
        Err(DesignOptError::InvalidInput(message)) => {
            assert!(message.contains("linear rows"), "{message}")
        }
        other => panic!("expected an input error, got {other:?}"),
    }
}
