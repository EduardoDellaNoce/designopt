//! Protect both analytic crash-box branches, rejection of zero-area good-design sets, and the exact good share of a box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_examples::crash_measures;
use designopt_examples::crash_xray::{car_crash_good_geometry, good_area_fraction};
use ndarray::{Array2, array};

/// Check hand-computed triangle/quadrilateral boxes and every corner against crash performance requirements.
/// No inputs or return value. This regression protects both largest-box branches and zero-area rejection.
#[test]
fn analytic_crash_boxes_satisfy_energy_order_and_acceleration() {
    for (limit, lower, upper, vertices) in [
        (10.0, [0.0, 10.0], [10.0, 20.0], 5),
        (1.5, [1.5, 2.5], [2.5, 3.0], 4),
    ] {
        let result = car_crash_good_geometry([2.0, 1.0, 1.0, 2.0], limit).unwrap();
        assert_eq!(result.polygon.nrows(), vertices);
        for column in 0..2 {
            assert!((result.bounds.lower()[column] - lower[column]).abs() < 1e-12);
            assert!((result.bounds.upper()[column] - upper[column]).abs() < 1e-12);
        }
        let samples = Array2::from_shape_fn((4, 5), |(row, column)| match column {
            0 => {
                if row & 1 == 0 {
                    lower[0]
                } else {
                    upper[0]
                }
            }
            1 => {
                if row & 2 == 0 {
                    lower[1]
                } else {
                    upper[1]
                }
            }
            2 => 2.0,
            _ => 1.0,
        });
        let response = crash_measures(samples.view(), 2.0).unwrap();
        for row in response.performance_measure().rows() {
            assert!(row[0] <= 1e-12 && row[1] <= limit + 1e-12 && row[2] <= 1e-12);
        }
    }
    assert!(car_crash_good_geometry([2.0, 1.0, 1.0, 2.0], 1.0).is_err());
}

/// The exact good share of a box agrees with a fine grid of model labels, and the exact cases hold.
/// Regression: a clipping or area error in `good_area_fraction`, or a zero-area box reported as a number.
/// A straight border crosses at most `2*201` of the `201^2` grid cells, so each of the three borders
/// that cross the test box changes the grid share by at most `2/201`; the tolerance 0.03 covers all three.
#[test]
fn box_good_share_matches_the_crash_model() {
    let geometry = car_crash_good_geometry([2000.0, 0.3, 0.3, 15.6], 320.0).unwrap();
    // This box crosses the energy line, the acceleration limit F2 = 640000 N, and the order line F1 = F2.
    let candidate = DesignBox::new(array![3.0e5, 4.5e5], array![5.5e5, 6.6e5]).unwrap();
    let share = good_area_fraction(&geometry, &candidate).unwrap().unwrap();
    let cells = 201;
    let (lower, upper) = (candidate.lower(), candidate.upper());
    let centers = Array2::from_shape_fn((cells * cells, 5), |(row, column)| {
        let (i, j) = (row / cells, row % cells);
        match column {
            0 => lower[0] + (i as f64 + 0.5) * (upper[0] - lower[0]) / cells as f64,
            1 => lower[1] + (j as f64 + 0.5) * (upper[1] - lower[1]) / cells as f64,
            2 => 2000.0,
            _ => 0.3,
        }
    });
    let response = crash_measures(centers.view(), 15.6).unwrap();
    let good = response
        .performance_measure()
        .rows()
        .into_iter()
        .filter(|row| row[0] <= 0.0 && row[1] <= 320.0 && row[2] <= 0.0)
        .count();
    let grid_share = good as f64 / (cells * cells) as f64;
    assert!(0.0 < share && share < 1.0);
    assert!((share - grid_share).abs() < 0.03, "{share} vs {grid_share}");
    // The largest good box lies inside the polygon, a box below the energy line holds no good design,
    // and a box with a zero-width side has no area, so its share is unavailable.
    let inside = good_area_fraction(&geometry, &geometry.bounds)
        .unwrap()
        .unwrap();
    assert!((inside - 1.0).abs() < 1e-12);
    let below = DesignBox::new(array![1e5, 1e5], array![2e5, 2e5]).unwrap();
    assert_eq!(good_area_fraction(&geometry, &below).unwrap(), Some(0.0));
    let flat = DesignBox::new(array![4e5, 6e5], array![5e5, 6e5]).unwrap();
    assert_eq!(good_area_fraction(&geometry, &flat).unwrap(), None);
}
