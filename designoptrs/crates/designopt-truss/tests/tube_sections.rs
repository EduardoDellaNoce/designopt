//! Public tube section formulas and their range errors, checked with the DesignOptPy reference vector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "fixtures/reference_vectors.rs"]
mod reference_vectors;

use designopt_truss::{TrussError, TubeSectionProperties, tube_section_properties};
use ndarray::{Array1, Dimension, arr0};
use reference_vectors::{assert_values_close, number, numbers, reference_vector};

/// Twelve sections give the reference area, second moment, and wall deficit as one axis and as a `(3, 4)` array.
#[test]
fn tube_sections_match_the_reference_vectors() {
    // The cases hold thin, solid, and too-thick walls, and zero, negative, NaN, and infinite dimensions.
    let vector = reference_vector("G183-tube-section-properties.json");
    let radius = Array1::from(numbers(&vector["radius"]));
    let thickness = Array1::from(numbers(&vector["thickness"]));
    let flat = tube_section_properties(radius.view(), thickness.view()).unwrap();
    let grid_radius = radius.to_shape((3, 4)).unwrap();
    let grid_thickness = thickness.to_shape((3, 4)).unwrap();
    let grid = tube_section_properties(grid_radius.view(), grid_thickness.view()).unwrap();
    assert_eq!(grid.area.dim(), (3, 4));
    assert_eq!(grid.moment_of_inertia.dim(), (3, 4));
    assert_eq!(grid.geometry_deficit.dim(), (3, 4));
    for key in ["area", "moment_of_inertia", "geometry_deficit"] {
        let expected = numbers(&vector[key]);
        assert_values_close(field(&flat, key), &expected, 1e-15, 0.0, key);
        assert_values_close(field(&grid, key), &expected, 1e-15, 0.0, key);
    }
}

/// Return one array of a section record in row-major order, the order of the reference list.
fn field<D: Dimension>(sections: &TubeSectionProperties<D>, key: &str) -> Vec<f64> {
    let values = match key {
        "area" => &sections.area,
        "moment_of_inertia" => &sections.moment_of_inertia,
        _ => &sections.geometry_deficit,
    };
    values.iter().copied().collect()
}

/// An overflowing second moment of area is a numerical error that names the quantity, not an infinite value.
#[test]
fn tube_section_overflow_is_a_numerical_error() {
    // An infinite second moment would give a compressed bar zero buckling demand.
    let vector = reference_vector("G183-tube-section-properties.json");
    let overflow = &vector["overflow"];
    let quantity = overflow["quantity"].as_str().unwrap();
    let error = tube_section_properties(
        arr0(number(&overflow["radius"])).view(),
        arr0(number(&overflow["thickness"])).view(),
    )
    .unwrap_err();
    assert!(
        matches!(error, TrussError::Numerical(ref message) if message.contains(quantity)),
        "{error}"
    );
}
