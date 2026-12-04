//! Behavior tests of the component product mesh: agreement with the DesignOptPy reference vectors
//! and rejection of malformed samples.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_plotting::{DesignOptError, component_product_mesh};
use ndarray::{Array1, Array2, array};
use serde_json::Value;
use std::path::Path;

/// Read a reference-vector JSON file of `tests/data/reference-vectors`.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode a JSON row list as a matrix with `columns` columns; `[]` gives a `(0, columns)` matrix.
fn matrix<T>(value: &Value, columns: usize, entry: impl Fn(&Value) -> T) -> Array2<T> {
    let rows = value.as_array().unwrap();
    let mut data = Vec::with_capacity(rows.len() * columns);
    for row in rows {
        let row = row.as_array().unwrap();
        assert_eq!(row.len(), columns, "a row of the reference matrix");
        data.extend(row.iter().map(&entry));
    }
    Array2::from_shape_vec((rows.len(), columns), data).unwrap()
}

/// Decode a JSON list of Booleans as one label per sample row.
fn labels(value: &Value) -> Array1<bool> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|label| label.as_bool().unwrap())
        .collect()
}

/// Return the bit patterns of a matrix, so the sign of a zero takes part in a comparison.
fn bits(values: &Array2<f64>) -> (Vec<usize>, Vec<u64>) {
    (
        values.shape().to_vec(),
        values.iter().map(|value| value.to_bits()).collect(),
    )
}

/// Every case of `G252-component-product-mesh.json` gives the DesignOptPy mesh exactly.
#[test]
fn component_product_mesh_matches_designoptpy_reference_vectors() {
    let vectors = reference_vectors("G252-component-product-mesh.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 11);
    let float = |value: &Value| value.as_f64().unwrap();
    let index = |value: &Value| usize::try_from(value.as_u64().unwrap()).unwrap();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let xy_samples = matrix(&case["xy_samples"], 2, float);
        let z_samples = matrix(&case["z_samples"], 1, float);
        let xy_inside = labels(&case["xy_inside"]);
        let z_inside = labels(&case["z_inside"]);
        let mesh = component_product_mesh(
            xy_samples.view(),
            xy_inside.view(),
            z_samples.view(),
            z_inside.view(),
        )
        .unwrap();

        let expected = &case["expected"];
        let vertices = matrix(&expected["vertices"], 3, float);
        let faces = matrix(&expected["faces"], 3, index);
        let projection_defined: Vec<bool> = labels(&expected["projection_defined"]).to_vec();
        // `{"state": "unavailable"}` is `None`; a number is the dimension.
        let product_dimension = expected["product_dimension"]
            .as_u64()
            .map(|dimension| usize::try_from(dimension).unwrap());
        if product_dimension.is_none() {
            assert_eq!(
                expected["product_dimension"]["state"].as_str(),
                Some("unavailable"),
                "{name}: a dimension tag"
            );
        }

        // Bit patterns keep the sign of a copied zero.
        assert_eq!(bits(&mesh.vertices), bits(&vertices), "{name}: vertices");
        assert_eq!(mesh.faces, faces, "{name}: faces");
        assert_eq!(
            mesh.projection_defined.to_vec(),
            projection_defined,
            "{name}: projection_defined"
        );
        assert_eq!(
            mesh.has_definition(),
            expected["has_definition"].as_bool().unwrap(),
            "{name}: has_definition"
        );
        assert_eq!(
            mesh.product_dimension, product_dimension,
            "{name}: product_dimension"
        );
    }
}

/// Malformed samples and label counts return `InvalidInput` with the DesignOptPy texts.
#[test]
fn component_product_mesh_rejects_malformed_samples() {
    let xy = array![[0.0, 0.0]];
    let xy_inside = array![true];
    let z = array![[0.0]];
    let z_inside = array![true];
    let cases = [
        (
            component_product_mesh(
                array![[0.0, 0.0, 0.0]].view(),
                xy_inside.view(),
                z.view(),
                z_inside.view(),
            ),
            "xy_samples must be a finite matrix with two columns",
        ),
        (
            component_product_mesh(
                xy.view(),
                array![true, false].view(),
                z.view(),
                z_inside.view(),
            ),
            "xy_inside must hold one binary label per xy sample",
        ),
        (
            component_product_mesh(
                xy.view(),
                xy_inside.view(),
                array![[0.0, 1.0]].view(),
                z_inside.view(),
            ),
            "z_samples must be a finite matrix with one column",
        ),
        (
            component_product_mesh(
                xy.view(),
                xy_inside.view(),
                z.view(),
                array![true, true].view(),
            ),
            "z_inside must hold one binary label per z sample",
        ),
        (
            component_product_mesh(
                array![[0.0, 0.0], [f64::NAN, 1.0]].view(),
                array![true, false].view(),
                z.view(),
                z_inside.view(),
            ),
            "xy_samples must be a finite matrix with two columns",
        ),
    ];
    for (result, text) in cases {
        match result {
            Err(DesignOptError::InvalidInput(message)) => assert_eq!(message, text),
            other => panic!("expected the input error {text:?}, got {other:?}"),
        }
    }
}
