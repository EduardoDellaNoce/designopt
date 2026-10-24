//! Pooled statistical distances preserve one population geometry and reject invalid estimates.

use designopt_core::{DesignOptError, DistanceMetric, PreparedDistanceMetric, StatisticalDistance};
use ndarray::{Array2, array};

/// Unbiased covariance and its coupled inverse agree with hand-calculated quadratic forms.
#[test]
fn pooled_covariance_uses_unbiased_statistics_and_preserves_coupled_geometry() {
    let population = array![[-1.0, -1.0], [1.0, 1.0], [0.0, -2.0], [0.0, 2.0]];
    let metric = PreparedDistanceMetric::from_population(
        population.view(),
        StatisticalDistance::Mahalanobis,
    )
    .unwrap();
    let DistanceMetric::Mahalanobis { inverse_covariance } = metric.metric() else {
        panic!("expected Mahalanobis geometry");
    };
    for (actual, expected) in inverse_covariance
        .iter()
        .zip(array![[1.875, -0.375], [-0.375, 0.375]].iter())
    {
        assert!((actual - expected).abs() < 1e-13);
    }
    let distance = metric
        .distance(array![0.0, 0.0].view(), array![1.0, 3.0].view())
        .unwrap();
    assert!((distance - 3.0_f64.sqrt()).abs() < 1e-13);
    let standard = PreparedDistanceMetric::from_population(
        population.view(),
        StatisticalDistance::StandardizedEuclidean,
    )
    .unwrap();
    assert!(
        (standard
            .distance(array![0.0, 0.0].view(), array![1.0, 3.0].view())
            .unwrap()
            - 4.2_f64.sqrt())
        .abs()
            < 1e-13
    );
    let tetrahedron = array![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ];
    let coupled = PreparedDistanceMetric::from_population(
        tetrahedron.view(),
        StatisticalDistance::Mahalanobis,
    )
    .unwrap();
    assert!(
        (coupled
            .distance(array![0.0, 0.0, 0.0].view(), array![1.0, 2.0, 3.0].view())
            .unwrap()
            - 150.0_f64.sqrt())
        .abs()
            < 1e-12
    );
}

/// Positive-dimensional singular and nonfinite estimates reject without selecting a different metric.
#[test]
fn singular_populations_reject_without_fallback_or_discarded_directions() {
    for population in [
        Array2::zeros((0, 2)),
        array![[1.0, 2.0]],
        array![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
        array![[f64::NAN, 0.0]],
    ] {
        for metric in [
            StatisticalDistance::Mahalanobis,
            StatisticalDistance::StandardizedEuclidean,
        ] {
            assert!(matches!(
                PreparedDistanceMetric::from_population(population.view(), metric),
                Err(DesignOptError::InvalidInput(_))
            ));
        }
    }
    let collinear = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert!(
        PreparedDistanceMetric::from_population(collinear.view(), StatisticalDistance::Mahalanobis)
            .is_err()
    );
    let standard = PreparedDistanceMetric::from_population(
        collinear.view(),
        StatisticalDistance::StandardizedEuclidean,
    )
    .unwrap();
    assert!(matches!(
        standard.metric(),
        DistanceMetric::StandardizedEuclidean { .. }
    ));
}

/// Mahalanobis rejects weak pooled directions; positive coordinate variances remain valid for standardized Euclidean distance.
#[test]
fn pooled_condition_checks_reject_weak_covariance_without_rejecting_positive_variances() {
    for (scale, accepted) in [(1e-7, false), (1e-6, true)] {
        let population = array![[-1.0, 0.0], [1.0, 0.0], [0.0, -scale], [0.0, scale]];
        let metric = PreparedDistanceMetric::from_population(
            population.view(),
            StatisticalDistance::Mahalanobis,
        );
        if accepted {
            let distance = metric
                .unwrap()
                .distance(array![0.0, 0.0].view(), array![0.0, scale].view())
                .unwrap();
            assert!((distance - 1.5_f64.sqrt()).abs() < 1e-13);
        } else {
            assert!(
                matches!(metric, Err(DesignOptError::InvalidInput(message)) if message.contains("ill-conditioned"))
            );
        }
        assert!(
            PreparedDistanceMetric::from_population(
                population.view(),
                StatisticalDistance::StandardizedEuclidean
            )
            .is_ok()
        );
    }
}

/// A weak accepted block retains its small correlation after global-scale eigenvalue convergence.
#[test]
fn pooled_weak_covariance_blocks_keep_their_analytic_correlation() {
    let scale = 1e-6;
    let correlation: f64 = 1e-4;
    let residual = (1.0 - correlation * correlation).sqrt();
    let population = array![
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -scale, -correlation * scale],
        [0.0, scale, correlation * scale],
        [0.0, 0.0, -residual * scale],
        [0.0, 0.0, residual * scale]
    ];
    let metric = PreparedDistanceMetric::from_population(
        population.view(),
        StatisticalDistance::Mahalanobis,
    )
    .unwrap();
    let distance = metric
        .distance(
            array![0.0, 0.0, 0.0].view(),
            array![0.0, scale, scale].view(),
        )
        .unwrap();
    assert!((distance - (5.0 / (1.0 + correlation)).sqrt()).abs() < 1e-13);
}

/// An empty coordinate domain has no singular direction, independently of its population row count.
#[test]
fn zero_coordinate_populations_keep_empty_parameters_and_zero_distance() {
    for rows in [0, 1, 3] {
        let population = Array2::zeros((rows, 0));
        for specification in [
            StatisticalDistance::Mahalanobis,
            StatisticalDistance::StandardizedEuclidean,
        ] {
            let metric =
                PreparedDistanceMetric::from_population(population.view(), specification).unwrap();
            assert_eq!(metric.dimension(), 0);
            assert_eq!(
                metric.distance(array![].view(), array![].view()).unwrap(),
                0.0
            );
            match metric.metric() {
                DistanceMetric::Mahalanobis { inverse_covariance } => {
                    assert_eq!(inverse_covariance.dim(), (0, 0))
                }
                DistanceMetric::StandardizedEuclidean { variance } => assert!(variance.is_empty()),
                _ => panic!("preparation changed the chosen statistical metric"),
            }
        }
    }
}
