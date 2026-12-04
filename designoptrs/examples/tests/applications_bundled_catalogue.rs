//! Protect the bundled quadrotor catalogue: five facet tables in component order, read exactly.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::applications::{QuadrotorComponent, bundled_quadrotor_catalogues};

/// The bundled catalogue holds five facet tables in component order with exact stored values.
#[test]
fn bundled_catalogue_holds_the_five_component_facet_tables() {
    // The bundled files of `data/quadrotor_catalogues` are the DesignOptPy catalogue files.
    let catalogues = bundled_quadrotor_catalogues().unwrap();
    let counts: Vec<(usize, usize)> = QuadrotorComponent::all()
        .iter()
        .map(|component| {
            let hull = catalogues.hull(*component);
            (hull.facet_count(), hull.dimension())
        })
        .collect();
    assert_eq!(counts, [(40, 3), (6, 2), (10, 2), (26, 3), (32, 3)]);
    // The first motor facet compares exactly, so a rounded table or a rescaled normal fails.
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
