//! Fixed geometry and source tie rules define boundary masks, farthest selections, and greedy paths.

use designopt_core::{
    BoundarySelectionOptions, DegenerateDistancePolicy, DesignOptError, DistanceMetric,
    DistanceMetricSource, PointDistanceOptions, RegionDistanceOptions, StatisticalDistance,
    boundary_samples, closest_points_with_different_labels, select_max_distance, sort_min_distance,
};
use ndarray::{Array2, array};

/// Block size changes storage and block counts without changing nearest-label selections or pooled geometry.
#[test]
fn nearest_opposite_label_ties_and_metric_unions_are_independent_of_block_size() {
    let points = array![[0.0], [1.0], [0.5], [1.5], [3.0]];
    let labels = array![false, false, true, true, true];
    let distance = RegionDistanceOptions {
        metric: DistanceMetricSource::Pooled(StatisticalDistance::StandardizedEuclidean),
        ..Default::default()
    };
    let blocked =
        closest_points_with_different_labels(points.view(), labels.view(), &distance, Some(1))
            .unwrap();
    let dense = closest_points_with_different_labels(points.view(), labels.view(), &distance, None)
        .unwrap();
    assert_eq!(blocked.selected, array![true, true, true, false, false]);
    assert_eq!(blocked.selected, dense.selected);
    assert_eq!(
        (blocked.pairwise_evaluations, blocked.distance_blocks),
        (6, 6)
    );
    assert_eq!((dense.pairwise_evaluations, dense.distance_blocks), (6, 1));
    let union = boundary_samples(
        points.view(),
        labels.view(),
        &BoundarySelectionOptions::default(),
    )
    .unwrap();
    assert_eq!(union.selected, blocked.selected);
    assert_eq!(union.pairwise_evaluations, 30);
    assert_eq!(union.effective_metrics.len(), 5);
    let single = closest_points_with_different_labels(
        points.view(),
        array![true, true, true, true, true].view(),
        &distance,
        Some(1),
    )
    .unwrap();
    assert!(single.selected.iter().all(|selected| !selected));
    assert_eq!(single.pairwise_evaluations, 0);
}

/// Farthest-first selection uses the current nearest distance and retains lower indices on ties or empty references.
#[test]
fn farthest_selection_keeps_reference_geometry_and_valid_seminorm_zero_ties() {
    let query = array![[1.0], [3.0], [5.0]];
    let options = PointDistanceOptions {
        normalize_dimensions: false,
        ..Default::default()
    };
    let selected = select_max_distance(array![[0.0]].view(), query.view(), None, &options).unwrap();
    assert_eq!(selected.indices, array![2, 1, 0]);
    assert_eq!(selected.nearest_distances, array![5.0, 2.0, 1.0]);
    assert_eq!(selected.distance_evaluations, 9);
    let empty_reference = Array2::zeros((0, 1));
    let seeded = select_max_distance(
        empty_reference.view(),
        query.view(),
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(seeded.indices, array![0, 2, 1]);
    assert_eq!(seeded.nearest_distances, array![f64::INFINITY, 1.0, 0.5]);
    assert_eq!(seeded.distance_evaluations, 6);
    let seminorm = PointDistanceOptions {
        normalize_dimensions: false,
        distance: RegionDistanceOptions {
            metric: DistanceMetricSource::Supplied(DistanceMetric::Mahalanobis {
                inverse_covariance: array![[0.0]],
            }),
            degenerate_distance_policy: DegenerateDistancePolicy::Pseudoinverse,
        },
    };
    assert_eq!(
        select_max_distance(array![[0.0]].view(), query.view(), None, &seminorm)
            .unwrap()
            .indices,
        array![0, 1, 2]
    );
}

/// Greedy paths preserve source tie rules and expose reduced-start quality controls without accepting undefined metrics.
#[test]
fn nearest_neighbor_paths_report_tested_starts_and_reject_undefined_normalized_cosine() {
    let query = array![[0.0], [3.0], [1.0], [2.0]];
    let path = sort_min_distance(query.view(), None, &Default::default()).unwrap();
    assert_eq!(path.order, array![0, 2, 3, 1]);
    for value in path.path_distance.iter().skip(1) {
        assert!((value - 1.0 / 3.0).abs() < 1e-15);
    }
    assert_eq!((path.starts_tested, path.distance_evaluations), (4, 16));
    assert_eq!(
        sort_min_distance(query.view(), Some(0), &Default::default())
            .unwrap()
            .starts_tested,
        1
    );
    let cosine = PointDistanceOptions {
        distance: RegionDistanceOptions {
            metric: DistanceMetricSource::Supplied(DistanceMetric::Cosine),
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(matches!(
        sort_min_distance(query.view(), None, &cosine),
        Err(DesignOptError::Numerical(_))
    ));
    let empty =
        select_max_distance(Array2::zeros((0, 1)).view(), query.view(), Some(0), &cosine).unwrap();
    assert!(empty.effective_metric.is_none());
    assert_eq!(empty.distance_evaluations, 0);
}
