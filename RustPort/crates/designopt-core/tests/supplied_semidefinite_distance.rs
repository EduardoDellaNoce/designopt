//! Authoritative singular inverse covariance preserves its seminorm only under an explicit policy.

use designopt_core::{
    DegenerateDistancePolicy, DesignOptError, DistanceMetric, PreparedDistanceMetric,
};
use ndarray::array;

/// Supplied matrices are not inverted or replaced, and null directions retain legitimate zero distances.
#[test]
fn supplied_semidefinite_geometry_requires_explicit_policy_and_keeps_its_scale() {
    let metric = DistanceMetric::Mahalanobis {
        inverse_covariance: array![[1.0, 1.0], [1.0, 1.0]],
    };
    for policy in [
        DegenerateDistancePolicy::Error,
        DegenerateDistancePolicy::Euclidean,
    ] {
        assert!(PreparedDistanceMetric::new_with_policy(metric.clone(), 2, policy).is_err());
    }
    let prepared =
        PreparedDistanceMetric::new_with_policy(metric, 2, DegenerateDistancePolicy::Pseudoinverse)
            .unwrap();
    assert!(
        (prepared
            .distance(array![0.0, 0.0].view(), array![1.0, 1.0].view())
            .unwrap()
            - 2.0)
            .abs()
            < 1e-14
    );
    assert_eq!(
        prepared
            .distance(array![0.0, 0.0].view(), array![1.0, -1.0].view())
            .unwrap(),
        0.0
    );
    assert!(
        PreparedDistanceMetric::new_with_policy(
            DistanceMetric::Mahalanobis {
                inverse_covariance: array![[1.0, 2.0], [2.0, 1.0]]
            },
            2,
            DegenerateDistancePolicy::Pseudoinverse,
        )
        .is_err()
    );
    let tiny = PreparedDistanceMetric::new_with_policy(
        DistanceMetric::Mahalanobis {
            inverse_covariance: array![[1e-300, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        },
        3,
        DegenerateDistancePolicy::Pseudoinverse,
    )
    .unwrap();
    assert!(
        (tiny
            .distance(array![0.0, 0.0, 0.0].view(), array![1e150, 0.0, 0.0].view())
            .unwrap()
            - 1.0)
            .abs()
            < 1e-14
    );
    assert_eq!(
        tiny.distance(array![0.0, 0.0, 0.0].view(), array![0.0, 0.0, 8.0].view())
            .unwrap(),
        0.0
    );
    assert!(matches!(
        tiny.distance(
            array![0.0, 0.0, 0.0].view(),
            array![1e-175, 0.0, 0.0].view()
        ),
        Err(DesignOptError::Numerical(_))
    ));
    let smallest = f64::from_bits(1);
    assert!(matches!(
        PreparedDistanceMetric::new_with_policy(
            DistanceMetric::Mahalanobis {
                inverse_covariance: array![[smallest, smallest], [smallest, 2.0 * smallest]],
            },
            2,
            DegenerateDistancePolicy::Pseudoinverse,
        ),
        Err(DesignOptError::Numerical(_))
    ));
}
