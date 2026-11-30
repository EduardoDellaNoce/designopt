//! Synthetic box catalogues of the UAV study tests: each catalogue hull is the box of the design bounds of its
//! component. They are test geometry, not product catalogue data.
//!
//! The test files include this file with `#[path = "fixtures/uav_catalogues.rs"] mod uav_catalogues;`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::applications::{CatalogueHull, QuadrotorCatalogues, QuadrotorComponent};
use designopt_examples::uav_product_family::component_columns;
use designopt_examples::uav_seed_search::UavProblem;
use ndarray::{Array1, Array2, Axis};

/// Return a box catalogue hull with the given bounds: two facets per coordinate, inward normals.
pub fn box_hull(lower: &Array1<f64>, upper: &Array1<f64>) -> CatalogueHull {
    let dimension = lower.len();
    let points = Array2::from_shape_fn((2 * dimension, dimension), |(facet, column)| {
        if facet < dimension && facet == column {
            lower[column]
        } else if facet >= dimension && facet - dimension == column {
            upper[column]
        } else {
            lower[column]
        }
    });
    let normals = Array2::from_shape_fn((2 * dimension, dimension), |(facet, column)| {
        if facet == column {
            1.0
        } else if facet == column + dimension {
            -1.0
        } else {
            0.0
        }
    });
    CatalogueHull::from_facets(points, normals).unwrap()
}

/// Return catalogues whose hulls are the boxes of the design bounds of each component.
/// Every in-bound design is then physically feasible, and the performance requirements decide validity.
pub fn bound_box_catalogues(problem: &UavProblem) -> QuadrotorCatalogues {
    let hulls: Vec<CatalogueHull> = QuadrotorComponent::all()
        .iter()
        .map(|component| {
            let columns = component_columns(*component);
            box_hull(
                &problem.design_space.lower().select(Axis(0), &columns),
                &problem.design_space.upper().select(Axis(0), &columns),
            )
        })
        .collect();
    let mut hulls = hulls.into_iter();
    QuadrotorCatalogues::new(
        hulls.next().unwrap(),
        hulls.next().unwrap(),
        hulls.next().unwrap(),
        hulls.next().unwrap(),
        hulls.next().unwrap(),
    )
    .unwrap()
}
