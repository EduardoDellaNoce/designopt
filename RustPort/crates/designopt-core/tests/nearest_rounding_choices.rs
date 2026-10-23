//! Nearest decisions retain scalar winners and first ties around floating-point rounding boundaries.

use designopt_core::{
    DistanceMetric, DistanceMetricSource, PointDistanceOptions, PreparedDistanceMetric,
    RegionDistanceOptions, closest_points_with_different_labels, select_max_distance,
};
use ndarray::{Array1, Array2, array};

/// Exact mirror ties and one-bit perturbations keep scalar nearest winners across memory blocks.
#[test]
fn opposite_label_choices_keep_scalar_winners_near_rounding_ties() {
    let tiny = 2.0_f64.powi(-26);
    let points = array![
        [-1.0, tiny],
        [1.0, 0.0],
        [-1.0, -tiny],
        [1.0, tiny],
        [0.0, 0.0],
        [0.0, -tiny],
        [2.0, 0.0],
        [-2.0, 0.0],
        [2.0, tiny]
    ];
    // Five positive rows exercise both the four-pair group and its one-row tail.
    let labels = array![true, true, false, false, false, true, true, false, true];
    for metric in [
        DistanceMetric::Euclidean,
        DistanceMetric::SquaredEuclidean,
        DistanceMetric::StandardizedEuclidean {
            variance: array![0.5, 2.0],
        },
        DistanceMetric::Manhattan,
        DistanceMetric::Chebyshev,
        DistanceMetric::Mahalanobis {
            inverse_covariance: array![[2.0, 0.25], [0.25, 1.0]],
        },
    ] {
        let scalar = PreparedDistanceMetric::new(metric.clone(), 2).unwrap();
        let mut expected = Array1::from_elem(points.nrows(), false);
        for row in 0..points.nrows() {
            let mut winner = None;
            let mut distance = f64::INFINITY;
            for other in 0..points.nrows() {
                if labels[row] != labels[other] {
                    let value = scalar.distance(points.row(row), points.row(other)).unwrap();
                    if value < distance {
                        distance = value;
                        winner = Some(other);
                    }
                }
            }
            expected[winner.unwrap()] = true;
        }
        for limit in [Some(1), Some(3), Some(100), None] {
            let result = closest_points_with_different_labels(
                points.view(),
                labels.view(),
                &RegionDistanceOptions {
                    metric: DistanceMetricSource::Supplied(metric.clone()),
                    ..Default::default()
                },
                limit,
            )
            .unwrap();
            assert_eq!(result.selected, expected);
            assert_eq!(result.pairwise_evaluations, 20);
        }
    }
}

/// Returned maximin distances retain scalar bits when mirror ties and neighboring values compete.
#[test]
fn maximin_near_ties_keep_first_choice_and_scalar_distance_values() {
    let tiny = 2.0_f64.powi(-26);
    let reference = array![[0.0, 0.0]];
    let query = array![[1.0, 0.0], [-1.0, 0.0], [1.0, tiny], [0.0, 0.5]];
    let result = select_max_distance(
        reference.view(),
        query.view(),
        Some(1),
        &PointDistanceOptions {
            normalize_dimensions: false,
            ..Default::default()
        },
    )
    .unwrap();
    let scalar = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 2).unwrap();
    let expected = (0..query.nrows()).fold(0, |best, row| {
        if scalar.distance(query.row(row), reference.row(0)).unwrap()
            > scalar.distance(query.row(best), reference.row(0)).unwrap()
        {
            row
        } else {
            best
        }
    });
    assert_eq!(result.indices[0], expected);
    assert_eq!(
        result.nearest_distances[0].to_bits(),
        scalar
            .distance(query.row(expected), reference.row(0))
            .unwrap()
            .to_bits()
    );
    assert_eq!(result.distance_evaluations, query.nrows());
}

/// Extreme admitted coordinates and variance endpoints keep the same scalar opposite-label winners.
#[test]
fn opposite_label_choices_keep_scalar_winners_at_admitted_scale_endpoints() {
    let small = 2.0_f64.powi(-256);
    let large = 2.0_f64.powi(256);
    let points = Array2::from_shape_fn((8, 8), |(row, column)| {
        let sign = if row & 2 == 0 { 1.0 } else { -1.0 };
        match column & 3 {
            0 => sign * large,
            1 => (row as f64 - 3.0) * small,
            2 => sign * (1.0 + (row & 1) as f64 * f64::EPSILON),
            _ => row as f64 / 8.0,
        }
    });
    let labels = Array1::from_shape_fn(8, |row| row & 1 == 0);
    let metric = DistanceMetric::StandardizedEuclidean {
        variance: array![small, large, 0.7, 1.3, large, small, 1.3, 0.7],
    };
    let scalar = PreparedDistanceMetric::new(metric.clone(), points.ncols()).unwrap();
    let mut expected = Array1::from_elem(points.nrows(), false);
    for row in 0..points.nrows() {
        let mut winner = 0;
        let mut best = f64::INFINITY;
        for other in 0..points.nrows() {
            if labels[row] != labels[other] {
                let value = scalar.distance(points.row(row), points.row(other)).unwrap();
                if value < best {
                    best = value;
                    winner = other;
                }
            }
        }
        expected[winner] = true;
    }
    for limit in [Some(1), Some(3), Some(100), None] {
        let actual = closest_points_with_different_labels(
            points.view(),
            labels.view(),
            &RegionDistanceOptions {
                metric: DistanceMetricSource::Supplied(metric.clone()),
                ..Default::default()
            },
            limit,
        )
        .unwrap();
        assert_eq!(actual.selected, expected);
        assert_eq!(actual.pairwise_evaluations, 16);
    }
}
