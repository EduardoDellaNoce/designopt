//! Bounded matrix kernels retain exact reductions, cancellation signals, and scalar error priority.

use designopt_core::{
    DegenerateDistancePolicy, DistanceMetric, PreparedDistanceMetric, pairwise_distances,
};
use ndarray::{Array2, array};

/// Independent pair lanes retain scalar Manhattan and Chebyshev bits across widths and incomplete final tiles.
#[test]
fn absolute_distance_batches_keep_scalar_bits_and_signed_zero_contracts() {
    for width in [0, 1, 3, 5, 12] {
        for count in [1, 3, 4, 5] {
            let first =
                Array2::from_shape_fn((2, width), |(row, column)| (row + column) as f64 * 0.125);
            let second = Array2::from_shape_fn((count, width), |(row, column)| {
                (row as f64 - column as f64) * 0.25
            });
            for specification in [DistanceMetric::Manhattan, DistanceMetric::Chebyshev] {
                let metric = PreparedDistanceMetric::new(specification, width).unwrap();
                let matrix = pairwise_distances(first.view(), second.view(), &metric).unwrap();
                for ((row, column), value) in matrix.indexed_iter() {
                    assert_eq!(
                        value.to_bits(),
                        metric
                            .distance(first.row(row), second.row(column))
                            .unwrap()
                            .to_bits()
                    );
                }
            }
        }
    }
}

/// Difference-first cancellation and undefined angular rows retain exact zero signals and first errors.
/// Nonzero Mahalanobis norms permit only the documented shared-vector reduction bound.
#[test]
fn cancellation_and_angular_domains_keep_original_scalar_signals() {
    let large = 2.0_f64.powi(100);
    let points = array![[large, -large], [large.next_up(), -large.next_up()]];
    for specification in [
        array![[1.0, 1.0], [1.0, 1.0 + 2.0_f64.powi(-40)]],
        array![[1.0, 1.0], [1.0, 1.0]],
    ] {
        let metric = PreparedDistanceMetric::new_with_policy(
            DistanceMetric::Mahalanobis {
                inverse_covariance: specification,
            },
            2,
            DegenerateDistancePolicy::Pseudoinverse,
        )
        .unwrap();
        let matrix = pairwise_distances(points.view(), points.view(), &metric).unwrap();
        for ((row, column), value) in matrix.indexed_iter() {
            let stable = metric
                .distance(points.row(row), points.row(column))
                .unwrap();
            if *value == 0.0 || stable == 0.0 {
                assert_eq!(value.to_bits(), stable.to_bits());
            } else {
                let product = 36.0 * f64::EPSILON * 0.5;
                let relative = 64.0 * product / (1.0 - product);
                assert!((value - stable).abs() <= relative * value.abs());
            }
        }
    }
    let first = array![[1.0, 2.0, 4.0], [0.0, 0.0, 0.0]];
    let second = array![[2.0, 3.0, 5.0], [3.0, 3.0, 3.0]];
    for specification in [DistanceMetric::Cosine, DistanceMetric::Correlation] {
        let metric = PreparedDistanceMetric::new(specification, 3).unwrap();
        let expected = if matches!(metric.metric(), DistanceMetric::Correlation) {
            metric.distance(first.row(0), second.row(1)).unwrap_err()
        } else {
            metric.distance(first.row(1), second.row(0)).unwrap_err()
        };
        assert_eq!(
            pairwise_distances(first.view(), second.view(), &metric),
            Err(expected)
        );
    }
}
