//! Protect the fill of movable node coordinates, the geometry that truss figures and models share.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "fixtures/reference_vectors.rs"]
mod reference_vectors;

use designopt_truss::{TrussApplicationDefinition, TrussError, movable_node_positions};
use ndarray::{Array2, array};
use reference_vectors::{index_matrix, matrix, number, reference_vector};
use serde_json::Value;

/// Build the truss definition that one reference-vector case stores.
fn case_definition(case: &Value) -> TrussApplicationDefinition {
    TrussApplicationDefinition::new(
        matrix(&case["node_positions"]),
        matrix(&case["prescribed_displacements"]),
        matrix(&case["node_forces"]),
        index_matrix(&case["connectivity"]),
    )
    .expect("reference definition is valid")
}

/// Return the designs of one case with the stored column count, so empty rows keep their width.
fn case_designs(case: &Value) -> Array2<f64> {
    let columns = usize::try_from(case["design_columns"].as_u64().expect("column count"))
        .expect("usize column count");
    let rows = case["designs"].as_array().expect("design rows");
    let values: Vec<f64> = rows
        .iter()
        .flat_map(|row| row.as_array().expect("design row").iter().map(number))
        .collect();
    Array2::from_shape_vec((rows.len(), columns), values).expect("rectangular designs")
}

/// Each design row fills the NaN coordinates of the base in row-major order, as DesignOptPy does.
///
/// Fixture: `G284-movable-node-positions.json`: partial and full NaN rows (case A), the 12-bar
/// spatial truss at its initial design (case B), and a base without movable coordinates with two
/// empty designs (case C). Tolerance: exact equality, because every value is a small integer or
/// half. Regression: a fill order that differs from DesignOptPy, so a figure shows another
/// geometry than the model evaluates.
#[test]
fn movable_node_positions_match_reference_vectors() {
    let vectors = reference_vector("G284-movable-node-positions.json");
    for case in vectors["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("case name");
        let definition = case_definition(case);
        let designs = case_designs(case);
        let positions = movable_node_positions(designs.view(), &definition).unwrap();
        let expected = case["expected"].as_array().expect("expected geometries");
        assert_eq!(positions.shape()[0], expected.len(), "{name}: sample count");
        for (geometry, target) in positions.outer_iter().zip(expected) {
            let target = matrix(target);
            assert_eq!(geometry.dim(), target.dim(), "{name}: geometry shape");
            assert!(
                geometry.iter().zip(target.iter()).all(|(a, b)| a == b),
                "{name}: actual {geometry}, expected {target}"
            );
        }
    }
}

/// A design with another column count, or with a nonfinite value, is an input error.
///
/// Fixture: base `[[0, NaN], [NaN, 2], [NaN, NaN]]` with four movable coordinates; designs of
/// three and five columns, and a four-column design with NaN. Regression: a short design that
/// leaves NaN coordinates in a drawn geometry, or a long design whose extra values are ignored.
#[test]
fn movable_node_positions_reject_wrong_column_counts() {
    let definition = TrussApplicationDefinition::new(
        array![[0.0, f64::NAN], [f64::NAN, 2.0], [f64::NAN, f64::NAN]],
        array![[0.0, 0.0], [f64::NAN, f64::NAN], [f64::NAN, f64::NAN]],
        Array2::zeros((3, 2)),
        array![[0, 1], [1, 2]],
    )
    .unwrap();
    for designs in [array![[1.0, 3.0, 4.0]], array![[1.0, 3.0, 4.0, 5.0, 6.0]]] {
        assert!(matches!(
            movable_node_positions(designs.view(), &definition),
            Err(TrussError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        movable_node_positions(array![[1.0, f64::NAN, 4.0, 5.0]].view(), &definition),
        Err(TrussError::InvalidInput(_))
    ));
}
