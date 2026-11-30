//! Protect the bundled quadrotor catalogue: five facet tables in component order, read exactly.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::applications::{QuadrotorComponent, bundled_quadrotor_catalogues};

/// The bundled catalogue holds the five component facet tables with their facet counts, widths, and
/// exact first motor facet.
///
/// Fixture: the bundled files of `data/quadrotor_catalogues`, which are the DesignOptPy catalogue files.
/// Expected: facet counts 40, 6, 10, 26, 32 and widths 3, 2, 2, 3, 3 in component order; the first motor
/// facet point and inward normal equal the stored decimal values exactly (no tolerance).
/// Regression: a missing, reordered, or rounded table, or a rescaled normal.
#[test]
fn bundled_catalogue_holds_the_five_component_facet_tables() {
    let catalogues = bundled_quadrotor_catalogues().unwrap();
    let counts: Vec<(usize, usize)> = QuadrotorComponent::all()
        .iter()
        .map(|component| {
            let hull = catalogues.hull(*component);
            (hull.facet_count(), hull.dimension())
        })
        .collect();
    assert_eq!(counts, [(40, 3), (6, 2), (10, 2), (26, 3), (32, 3)]);
    let motor = catalogues.hull(QuadrotorComponent::Motor);
    assert_eq!(
        motor.facet_points().row(0).to_vec(),
        [7540.0, 38.300000000000004, 240.83333333333334]
    );
    assert_eq!(
        motor.inward_normals().row(0).to_vec(),
        [
            -0.0018868672857012198,
            0.9768158477872296,
            -0.2140729764439272
        ]
    );
}
