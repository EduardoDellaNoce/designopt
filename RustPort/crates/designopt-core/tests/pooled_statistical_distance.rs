//! Pooled statistical distances preserve one population geometry and explicit singular policies.

use designopt_core::{
    DegenerateDistancePolicy, DistanceMetric, PreparedDistanceMetric, StatisticalDistance,
};
use ndarray::{Array2, array};

/// Unbiased covariance and its coupled inverse agree with hand-calculated quadratic forms.
#[test]
fn pooled_covariance_uses_unbiased_statistics_and_preserves_coupled_geometry() {
    let population = array![[-1.0, -1.0], [1.0, 1.0], [0.0, -2.0], [0.0, 2.0]];
    let metric = PreparedDistanceMetric::from_population(
        population.view(),
        StatisticalDistance::Mahalanobis,
        DegenerateDistancePolicy::Error,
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
        DegenerateDistancePolicy::Error,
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
        DegenerateDistancePolicy::Error,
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

/// Singular populations require a selected response; pseudoinverse distance discards unresolved directions.
#[test]
fn singular_populations_use_only_the_explicit_fallback_or_pseudoinverse() {
    let population = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    assert!(
        PreparedDistanceMetric::from_population(
            population.view(),
            StatisticalDistance::Mahalanobis,
            DegenerateDistancePolicy::Error
        )
        .is_err()
    );
    let fallback = PreparedDistanceMetric::from_population(
        population.view(),
        StatisticalDistance::Mahalanobis,
        DegenerateDistancePolicy::Euclidean,
    )
    .unwrap();
    assert!(matches!(fallback.metric(), DistanceMetric::Euclidean));
    let pseudo = PreparedDistanceMetric::from_population(
        population.view(),
        StatisticalDistance::Mahalanobis,
        DegenerateDistancePolicy::Pseudoinverse,
    )
    .unwrap();
    assert!(
        (pseudo
            .distance(array![0.0, 0.0].view(), array![1.0, 1.0].view())
            .unwrap()
            - 1.0)
            .abs()
            < 1e-14
    );
    assert!(
        pseudo
            .distance(array![0.0, 0.0].view(), array![1.0, -1.0].view())
            .unwrap()
            .abs()
            < 1e-14
    );
    let empty = Array2::<f64>::zeros((0, 2));
    let zero = PreparedDistanceMetric::from_population(
        empty.view(),
        StatisticalDistance::Mahalanobis,
        DegenerateDistancePolicy::Pseudoinverse,
    )
    .unwrap();
    assert_eq!(
        zero.distance(array![0.0, 0.0].view(), array![1.0, 1.0].view())
            .unwrap(),
        0.0
    );
    assert!(
        PreparedDistanceMetric::from_population(
            empty.view(),
            StatisticalDistance::StandardizedEuclidean,
            DegenerateDistancePolicy::Pseudoinverse
        )
        .is_err()
    );
    assert!(
        PreparedDistanceMetric::from_population(
            array![[f64::NAN]].view(),
            StatisticalDistance::Mahalanobis,
            DegenerateDistancePolicy::Euclidean
        )
        .is_err()
    );
}
