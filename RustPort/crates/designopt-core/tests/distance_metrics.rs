//! Formula-based distances protect stable reductions and fixed metric parameters.

use designopt_core::{DistanceMetric, PreparedDistanceMetric, pairwise_distances};
use ndarray::array;

/// Stable norms and supplied statistical scales agree with hand-calculated distances.
#[test]
fn prepared_norms_and_statistical_metrics_have_analytic_distances() {
    for (metric, displacement) in [
        (DistanceMetric::SquaredEuclidean, 1e-200),
        (
            DistanceMetric::StandardizedEuclidean {
                variance: array![1e308],
            },
            1e-300,
        ),
        (
            DistanceMetric::Mahalanobis {
                inverse_covariance: array![[1e-308]],
            },
            1e-300,
        ),
    ] {
        let metric = PreparedDistanceMetric::new(metric, 1).unwrap();
        assert!(matches!(
            metric.distance(array![0.0].view(), array![displacement].view()),
            Err(designopt_core::DesignOptError::Numerical(_))
        ));
    }
    for scale in [1e-200, 1.0, 1e200] {
        let metric = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 2).unwrap();
        let distance = metric
            .distance(
                array![0.0, 0.0].view(),
                array![3.0 * scale, 4.0 * scale].view(),
            )
            .unwrap();
        assert!((distance / (5.0 * scale) - 1.0).abs() < 1e-14);
    }
    for (metric, expected) in [
        (DistanceMetric::Manhattan, 7.0),
        (DistanceMetric::Chebyshev, 4.0),
        (DistanceMetric::Minkowski { power: 2.0 }, 5.0),
    ] {
        let metric = PreparedDistanceMetric::new(metric, 2).unwrap();
        assert!(
            (metric
                .distance(array![0.0, 0.0].view(), array![3.0, 4.0].view())
                .unwrap()
                - expected)
                .abs()
                < 1e-13
        );
    }
    let standard = PreparedDistanceMetric::new(
        DistanceMetric::StandardizedEuclidean {
            variance: array![1.0, 4.0],
        },
        2,
    )
    .unwrap();
    let mahalanobis = PreparedDistanceMetric::new(
        DistanceMetric::Mahalanobis {
            inverse_covariance: array![[1.0, 0.0], [0.0, 0.25]],
        },
        2,
    )
    .unwrap();
    for metric in [standard, mahalanobis] {
        assert!(
            (metric
                .distance(array![0.0, 0.0].view(), array![1.0, 2.0].view())
                .unwrap()
                - 2.0_f64.sqrt())
            .abs()
                < 1e-14
        );
        let matrix = pairwise_distances(
            array![[0.0, 0.0], [1.0, 2.0]].view(),
            array![[0.0, 0.0]].view(),
            &metric,
        )
        .unwrap();
        assert_eq!(matrix.dim(), (2, 1));
    }
}

/// Scaled cosine avoids overflowing vector norms and rejects undefined origin or constant vectors.
#[test]
fn cosine_and_correlation_keep_defined_extreme_inputs_and_reject_degenerate_vectors() {
    let cosine = PreparedDistanceMetric::new(DistanceMetric::Cosine, 4).unwrap();
    assert!(
        cosine
            .distance(
                array![1e308, 1e308, 1e308, 1e308].view(),
                array![1.0, 1.0, 1.0, 1.0].view()
            )
            .unwrap()
            .abs()
            < 1e-14
    );
    assert!(
        cosine
            .distance(
                array![0.0, 0.0, 0.0, 0.0].view(),
                array![1.0, 2.0, 3.0, 4.0].view()
            )
            .is_err()
    );
    let correlation = PreparedDistanceMetric::new(DistanceMetric::Correlation, 3).unwrap();
    assert!(
        correlation
            .distance(array![1.0, 2.0, 3.0].view(), array![3.0, 5.0, 7.0].view())
            .unwrap()
            .abs()
            < 1e-14
    );
    assert!(
        correlation
            .distance(array![1.0, 1.0, 1.0].view(), array![3.0, 5.0, 7.0].view())
            .is_err()
    );
    assert!(
        PreparedDistanceMetric::new(
            DistanceMetric::Mahalanobis {
                inverse_covariance: array![[1.0, 1.0], [1.0, 1.0]]
            },
            2
        )
        .is_err()
    );
}
