//! Guarded public norm arithmetic keeps numerical accuracy, exact extreme signals, and stable core decisions.

use designopt_core::{
    DesignOptError, DistanceMetric, PointDistanceOptions, PreparedDistanceMetric,
    closest_points_with_different_labels, pairwise_distances, select_max_distance,
    sort_min_distance,
};
use ndarray::{Array2, Axis, Slice, array};

/// Analytic Pythagorean distances span ordinary guarded scales without using the production norm as an oracle.
#[test]
fn guarded_norms_resolve_analytic_lengths_and_exact_zeros() {
    for scale in [2.0_f64.powi(-400), 1.0, 2.0_f64.powi(400)] {
        for (metric, expected) in [
            (DistanceMetric::Euclidean, 5.0 * scale),
            (DistanceMetric::SquaredEuclidean, 25.0 * scale * scale),
            (
                DistanceMetric::StandardizedEuclidean {
                    variance: array![1.0, 4.0],
                },
                5.0 * scale,
            ),
        ] {
            let second = if matches!(metric, DistanceMetric::StandardizedEuclidean { .. }) {
                array![[3.0 * scale, 8.0 * scale]]
            } else {
                array![[3.0 * scale, 4.0 * scale]]
            };
            let prepared = PreparedDistanceMetric::new(metric, 2).unwrap();
            let actual = pairwise_distances(array![[0.0, -0.0]].view(), second.view(), &prepared)
                .unwrap()[(0, 0)];
            assert!(actual > 0.0);
            assert!((actual - expected).abs() <= 32.0 * f64::EPSILON * expected.abs());
            let zero = pairwise_distances(second.view(), second.view(), &prepared).unwrap()[(0, 0)];
            assert_eq!(zero.to_bits(), 0.0_f64.to_bits());
        }
    }
    let prepared = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 2).unwrap();
    let storage = array![[0.0, f64::NAN, 0.0], [3.0, f64::NAN, 4.0]];
    let strided = storage.slice_axis(Axis(1), Slice::new(0, None, 2));
    assert_eq!(
        pairwise_distances(strided, strided, &prepared).unwrap()[(0, 1)],
        5.0
    );
}

/// Tiny and extreme pairs retain the stable scalar bits and the complete original numerical error text.
#[test]
fn guarded_norm_fallback_retains_nonzero_extremes_and_first_errors() {
    for value in [f64::from_bits(1), 1e-200, 1e200, f64::MAX] {
        let prepared = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 1).unwrap();
        let expected = prepared
            .distance(array![0.0].view(), array![value].view())
            .unwrap();
        let actual = pairwise_distances(array![[0.0]].view(), array![[value]].view(), &prepared)
            .unwrap()[(0, 0)];
        assert!(actual > 0.0);
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    let squared = PreparedDistanceMetric::new(DistanceMetric::SquaredEuclidean, 1).unwrap();
    assert_eq!(
        pairwise_distances(array![[0.0]].view(), array![[1e-200]].view(), &squared),
        Err(DesignOptError::Numerical(
            "squared Euclidean distance underflowed".into()
        ))
    );
    let metric = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 3).unwrap();
    assert_eq!(
        pairwise_distances(
            array![[f64::MAX, f64::MAX, f64::MAX]].view(),
            array![[0.0, 0.0, -f64::MAX]].view(),
            &metric
        ),
        Err(DesignOptError::Numerical(
            "distance coordinate difference is not representable as finite".into()
        ))
    );
    let metric = PreparedDistanceMetric::new(
        DistanceMetric::StandardizedEuclidean {
            variance: array![4.0],
        },
        1,
    )
    .unwrap();
    assert_eq!(
        pairwise_distances(
            array![[f64::MAX]].view(),
            array![[-f64::MAX]].view(),
            &metric
        )
        .unwrap()[(0, 0)]
            .to_bits(),
        f64::MAX.to_bits()
    );
}

/// Symmetric near ties keep lower indices and the original actual pair counts in every core decision consumer.
#[test]
fn rounded_distance_ties_keep_selection_path_and_boundary_decisions() {
    let tiny = 2.0_f64.powi(-27);
    let points = array![[0.0, 0.0, 0.0], [1.0, tiny, 0.0], [1.0, 0.0, tiny]];
    let boundary = closest_points_with_different_labels(
        points.view(),
        array![false, true, true].view(),
        &Default::default(),
        Some(1),
    )
    .unwrap();
    assert_eq!(boundary.selected, array![true, true, false]);
    assert_eq!(
        (boundary.pairwise_evaluations, boundary.distance_blocks),
        (2, 2)
    );
    let options = PointDistanceOptions {
        normalize_dimensions: false,
        ..Default::default()
    };
    let query = points.slice_axis(Axis(0), Slice::from(1..));
    let selection = select_max_distance(
        points.slice_axis(Axis(0), Slice::from(..1)),
        query,
        Some(2),
        &options,
    )
    .unwrap();
    assert_eq!(selection.indices, array![0, 1]);
    assert_eq!(selection.distance_evaluations, 4);
    let path = sort_min_distance(points.view(), Some(1), &options).unwrap();
    assert_eq!(path.order, array![0, 1, 2]);
    assert_eq!((path.starts_tested, path.distance_evaluations), (1, 9));
    let empty = Array2::zeros((0, 3));
    assert_eq!(
        select_max_distance(empty.view(), query, Some(0), &options)
            .unwrap()
            .distance_evaluations,
        0
    );
}
