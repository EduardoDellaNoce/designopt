//! Protect both analytic crash-box branches and rejection of zero-area good-design sets.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_examples::{crash_measures, crash_xray::car_crash_good_geometry};
use ndarray::Array2;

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
