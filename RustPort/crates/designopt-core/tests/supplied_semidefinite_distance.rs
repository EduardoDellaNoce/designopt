//! Supplied Mahalanobis matrices must define a finite, well-conditioned positive-definite geometry.

use designopt_core::{DesignOptError, DistanceMetric, PreparedDistanceMetric};
use ndarray::{Array2, array};

/// Singular, indefinite, ill-conditioned, asymmetric, nonfinite, and dimension-mismatched matrices reject as input errors.
#[test]
fn supplied_invalid_mahalanobis_matrices_reject_without_replacement() {
    for inverse_covariance in [
        array![[1.0, 1.0], [1.0, 1.0]],
        array![[1.0, 2.0], [2.0, 1.0]],
        array![[1.0, 0.0], [0.0, 1e-14]],
        array![[0.0, 0.0], [0.0, 0.0]],
        array![[1.0, 1.0], [0.0, 1.0]],
        array![[1.0, 0.0], [0.0, f64::NAN]],
        array![[1.0, 0.0], [0.0, f64::INFINITY]],
        array![[1.0]],
    ] {
        assert!(matches!(
            PreparedDistanceMetric::new(DistanceMetric::Mahalanobis { inverse_covariance }, 2),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
}

/// One global spacing tolerance permits small absolute asymmetry, including an opposite entry of zero.
/// The induced 1-norm condition can differ from the eigenvalue ratio of a positive-definite matrix.
#[test]
fn supplied_symmetry_and_condition_checks_follow_the_global_matrix_contract() {
    let spacing = 1.0_f64.next_up() - 1.0;
    for (difference, accepted) in [(50.0 * spacing, true), (150.0 * spacing, false)] {
        let result = PreparedDistanceMetric::new(
            DistanceMetric::Mahalanobis {
                inverse_covariance: array![[1.0, 0.0], [difference, 1.0]],
            },
            2,
        );
        assert_eq!(result.is_ok(), accepted);
    }
    let conditioned = PreparedDistanceMetric::new(
        DistanceMetric::Mahalanobis {
            inverse_covariance: array![[1.0, 0.0], [0.0, 1e-12]],
        },
        2,
    )
    .unwrap();
    assert!(
        (conditioned
            .distance(array![0.0, 0.0].view(), array![0.0, 1e6].view())
            .unwrap()
            - 1.0)
            .abs()
            < 1e-14
    );
    // The eigenvalue ratio is about 2.4e-14; reciprocal 1-norm condition is below 100 * EPSILON.
    let weak = 2.4e-14;
    let rotated = array![
        [0.8 + 0.2 * weak, 0.4 * (1.0 - weak)],
        [0.4 * (1.0 - weak), 0.2 + 0.8 * weak]
    ];
    assert!(matches!(
        PreparedDistanceMetric::new(DistanceMetric::Mahalanobis { inverse_covariance: rotated }, 2),
        Err(DesignOptError::InvalidInput(message)) if message.contains("ill-conditioned")
    ));
}

/// Uniform scaling preserves conditioning when an unscaled inverse would overflow.
/// Empty matrices define zero-coordinate distance without a positive-definiteness test.
#[test]
fn supplied_condition_checks_preserve_scaled_range_and_empty_geometry() {
    let metric = PreparedDistanceMetric::new(
        DistanceMetric::Mahalanobis {
            inverse_covariance: array![[1e-310]],
        },
        1,
    )
    .unwrap();
    let distance = metric
        .distance(array![0.0].view(), array![1e155].view())
        .unwrap();
    assert!((distance - 1.0).abs() < 1e-13);
    let empty = PreparedDistanceMetric::new(
        DistanceMetric::Mahalanobis {
            inverse_covariance: Array2::zeros((0, 0)),
        },
        0,
    )
    .unwrap();
    assert_eq!(
        empty.distance(array![].view(), array![].view()).unwrap(),
        0.0
    );
}
