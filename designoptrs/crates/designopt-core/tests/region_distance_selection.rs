//! Fixed geometry and source tie rules define boundary masks, farthest selections, and greedy paths.

use designopt_core::{
    BoundarySelectionOptions, DesignOptError, DistanceMetric, DistanceMetricSource,
    PointDistanceOptions, PreparedDistanceMetric, RegionDistanceOptions, StatisticalDistance,
    boundary_samples, closest_points_with_different_labels, select_max_distance, sort_min_distance,
    validate_boundary_inputs,
};
use ndarray::{Array2, array};

/// Block size changes storage and block counts without changing nearest-label selections or pooled geometry.
#[test]
fn nearest_opposite_label_ties_and_metric_unions_are_independent_of_block_size() {
    let points = array![[0.0], [1.0], [0.5], [1.5], [3.0]];
    let labels = array![false, false, true, true, true];
    let distance = RegionDistanceOptions {
        metric: DistanceMetricSource::Pooled(StatisticalDistance::StandardizedEuclidean),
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

/// Boundary validation rejects finite-domain and control errors before deciding whether geometry is required.
#[test]
fn boundary_input_validation_keeps_error_priority_and_single_class_returns() {
    let points = array![[0.0], [1.0]];
    assert!(validate_boundary_inputs(points.view(), array![false, true].view(), Some(1)).unwrap());
    assert!(!validate_boundary_inputs(points.view(), array![true, true].view(), None).unwrap());
    assert!(
        !validate_boundary_inputs(Array2::zeros((0, 1)).view(), array![].view(), None).unwrap()
    );
    assert!(matches!(
        validate_boundary_inputs(array![[f64::NAN]].view(), array![].view(), Some(0)),
        Err(DesignOptError::InvalidInput(message)) if message.contains("finite")
    ));
    assert!(matches!(
        validate_boundary_inputs(points.view(), array![true].view(), Some(0)),
        Err(DesignOptError::InvalidInput(message)) if message.contains("one Boolean")
    ));
    assert!(matches!(
        validate_boundary_inputs(points.view(), array![true, true].view(), Some(0)),
        Err(DesignOptError::InvalidInput(message)) if message.contains("block limit")
    ));
}

/// Farthest-first selection uses the current nearest distance and retains lower indices on ties or empty references.
#[test]
fn farthest_selection_keeps_reference_geometry_and_rejects_singular_mahalanobis() {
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
    let singular = PointDistanceOptions {
        normalize_dimensions: false,
        distance: RegionDistanceOptions {
            metric: DistanceMetricSource::Supplied(DistanceMetric::Mahalanobis {
                inverse_covariance: array![[0.0]],
            }),
        },
    };
    assert!(matches!(
        select_max_distance(array![[0.0]].view(), query.view(), None, &singular),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Farthest-first selection equals the greedy rule on scalar distances for every metric, bit for bit.
///
/// The reference computes each nearest distance with `PreparedDistanceMetric::distance` and then applies the greedy
/// rule: select the largest nearest distance, with the lower index on ties, and update with the selected row.
/// Protects the one-time range check and the per-metric column kernels of `select_max_distance` against a change of
/// any selected index, any selection distance bit, or the pair count, for the exact and the guarded kernels.
#[test]
fn farthest_selection_matches_the_scalar_greedy_rule_for_every_metric() {
    let reference = array![[0.3, -0.2, 0.9], [1.4, 0.5, -0.6], [-0.8, 1.1, 0.2]];
    let query = Array2::from_shape_fn((9, 3), |(row, column)| {
        let value = (row * 3 + column) as f64;
        (1.7 * value + 0.4).sin() + 0.1 * column as f64
    });
    let metrics = [
        DistanceMetric::Euclidean,
        DistanceMetric::Manhattan,
        DistanceMetric::Chebyshev,
        DistanceMetric::Minkowski { power: 3.0 },
        DistanceMetric::Cosine,
        DistanceMetric::Correlation,
        DistanceMetric::Mahalanobis {
            inverse_covariance: array![[2.0, 0.3, 0.1], [0.3, 1.5, -0.2], [0.1, -0.2, 1.0]],
        },
    ];
    for metric in metrics {
        let prepared = PreparedDistanceMetric::new(metric.clone(), 3).unwrap();
        let mut nearest: Vec<f64> = query
            .rows()
            .into_iter()
            .map(|point| {
                reference
                    .rows()
                    .into_iter()
                    .map(|other| prepared.distance(point, other).unwrap())
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let mut available = [true; 9];
        let mut expected = Vec::new();
        for _ in 0..9 {
            let chosen = (0..9)
                .filter(|&index| available[index])
                .reduce(|best, index| {
                    if nearest[index] > nearest[best] {
                        index
                    } else {
                        best
                    }
                })
                .unwrap();
            available[chosen] = false;
            expected.push((chosen, nearest[chosen].to_bits()));
            for (index, value) in nearest.iter_mut().enumerate() {
                let distance = prepared
                    .distance(query.row(index), query.row(chosen))
                    .unwrap();
                *value = value.min(distance);
            }
        }
        let options = PointDistanceOptions {
            normalize_dimensions: false,
            distance: RegionDistanceOptions {
                metric: DistanceMetricSource::Supplied(metric.clone()),
            },
        };
        let result = select_max_distance(reference.view(), query.view(), None, &options).unwrap();
        let actual: Vec<(usize, u64)> = result
            .indices
            .iter()
            .zip(&result.nearest_distances)
            .map(|(&index, distance)| (index, distance.to_bits()))
            .collect();
        assert_eq!(actual, expected, "{metric:?}");
        assert_eq!(result.distance_evaluations, 3 * 9 + 8 * 9, "{metric:?}");
    }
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
