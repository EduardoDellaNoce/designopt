//! Check compact numerical intervals for exact kernels and guarded norms of unchanged transformed vectors.

use super::*;
use ndarray::array;

/// Fast matrix intervals contain stable values for bounded, shifted, almost parallel, and near-null rows.
/// This protects the interval contract used by decision consumers. It does not inspect operation counts or kernel layout.
#[test]
fn compact_error_envelopes_contain_stable_scalar_distances() {
    let origin = 2.0_f64.powi(100);
    let populations = [
        array![[1.0, -2.0, 0.3], [2.0, 4.0, -0.5], [-1.0, 0.125, 0.25]],
        array![
            [origin, -origin, origin],
            [origin.next_up(), -origin, origin.next_down()],
            [origin, -origin.next_up(), origin]
        ],
        array![
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0_f64.next_up()],
            [2.0, 4.0, 6.0]
        ],
    ];
    for specification in [
        DistanceMetric::Manhattan,
        DistanceMetric::Chebyshev,
        DistanceMetric::Cosine,
        DistanceMetric::Correlation,
        DistanceMetric::Mahalanobis {
            inverse_covariance: array![
                [1.0, 1.0, 0.0],
                [1.0, 1.0 + 2.0_f64.powi(-40), 0.0],
                [0.0, 0.0, 1.0]
            ],
        },
    ] {
        let metric = PreparedDistanceMetric::new(specification, 3).unwrap();
        for points in &populations {
            let fast = try_fast_matrix(points.view(), points.view(), &metric, WorkerCount::ONE)
                .expect("bounded input")
                .unwrap();
            for ((row, column), actual) in fast.values.indexed_iter() {
                let stable = metric
                    .distance(points.row(row), points.row(column))
                    .unwrap();
                let error = fast.absolute_error(row, column);
                assert!(
                    (actual - stable).abs() <= error,
                    "stable value outside compact interval: row={row}, column={column}, error={error:e}"
                );
                if matches!(fast.roundoff, MatrixRoundoff::Exact) {
                    assert_eq!(actual.to_bits(), stable.to_bits());
                }
            }
        }
    }
}
