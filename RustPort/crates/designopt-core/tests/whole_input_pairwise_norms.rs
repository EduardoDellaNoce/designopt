//! Whole-input norm bounds preserve analytic values, exact zeros, layout support, and refusal order.

use designopt_core::{
    DesignOptError, DistanceMetric, DistanceMetricSource, PointDistanceOptions,
    PreparedDistanceMetric, RegionDistanceOptions, closest_points_with_different_labels,
    pairwise_distances, select_max_distance, sort_min_distance,
};
use ndarray::{Array1, Array2, Axis, Slice, array};

/// Adjacent minimum inputs and maximum-width opposite endpoints retain exact power-of-two distances.
#[test]
fn input_domain_endpoints_keep_nonzero_distances_and_normal_products() {
    let minimum = 2.0_f64.powi(-256);
    let first = array![[minimum]];
    let second = array![[minimum.next_up()]];
    for (metric, expected) in [
        (DistanceMetric::Euclidean, 2.0_f64.powi(-308)),
        (DistanceMetric::SquaredEuclidean, 2.0_f64.powi(-616)),
        (
            DistanceMetric::StandardizedEuclidean {
                variance: array![2.0_f64.powi(256)],
            },
            2.0_f64.powi(-436),
        ),
    ] {
        let prepared = PreparedDistanceMetric::new(metric, 1).unwrap();
        let actual = pairwise_distances(first.view(), second.view(), &prepared).unwrap()[(0, 0)];
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    let first = Array2::from_elem((1, 1024), 2.0_f64.powi(256));
    let second = -&first;
    for (metric, expected) in [
        (DistanceMetric::Euclidean, 2.0_f64.powi(262)),
        (DistanceMetric::SquaredEuclidean, 2.0_f64.powi(524)),
        (
            DistanceMetric::StandardizedEuclidean {
                variance: Array1::from_elem(1024, 2.0_f64.powi(-256)),
            },
            2.0_f64.powi(390),
        ),
    ] {
        let prepared = PreparedDistanceMetric::new(metric, 1024).unwrap();
        let actual = pairwise_distances(first.view(), second.view(), &prepared).unwrap()[(0, 0)];
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
}

/// Every remainder width and strided layout returns the analytic constant-coordinate norm without losing zero signs.
#[test]
fn pairwise_norms_keep_analytic_values_across_widths_and_layouts() {
    for width in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 1024, 1025] {
        for standardized in [false, true] {
            let scales = Array1::from_shape_fn(width, |coordinate| {
                if standardized {
                    2.0_f64.powi([-128, 0, 128][coordinate % 3])
                } else {
                    1.0
                }
            });
            let first = Array2::from_elem((2, width), -0.0);
            let second =
                Array2::from_shape_fn((3, width), |(_, coordinate)| 2.0 * scales[coordinate]);
            let metric = if standardized {
                DistanceMetric::StandardizedEuclidean {
                    variance: scales.mapv(|value| value * value),
                }
            } else {
                DistanceMetric::Euclidean
            };
            let prepared = PreparedDistanceMetric::new(metric, width).unwrap();
            let expected = 2.0 * (width as f64).sqrt();
            for reversed in [false, true] {
                let first_view = if reversed {
                    first.slice_axis(Axis(0), Slice::new(0, None, -1))
                } else {
                    first.view()
                };
                let second_view = if reversed {
                    second.slice_axis(Axis(0), Slice::new(0, None, -1))
                } else {
                    second.view()
                };
                let actual = pairwise_distances(first_view, second_view, &prepared).unwrap();
                assert_eq!(actual.dim(), (2, 3));
                for value in &actual {
                    if width == 0 {
                        assert_eq!(value.to_bits(), 0.0_f64.to_bits());
                    } else {
                        assert!(*value > 0.0 && value.is_finite());
                        let unit_roundoff = 2.0_f64.powi(-53);
                        let stages = width as f64 + 24.0;
                        let gamma = stages * unit_roundoff / (1.0 - stages * unit_roundoff);
                        assert!((value - expected).abs() <= 8.0 * gamma * expected);
                    }
                }
            }
            let zero = pairwise_distances(first.view(), first.view(), &prepared).unwrap();
            assert!(
                zero.iter()
                    .all(|value| value.to_bits() == 0.0_f64.to_bits())
            );
        }
    }
}

/// Out-of-domain batches keep the original coordinate error even when another coordinate gives a finite total norm.
#[test]
fn whole_input_dispatch_keeps_mixed_underflow_and_late_coordinate_error_order() {
    let metric = PreparedDistanceMetric::new(
        DistanceMetric::StandardizedEuclidean {
            variance: array![1e308, 1.0],
        },
        2,
    )
    .unwrap();
    assert_eq!(
        pairwise_distances(
            array![[0.0, 0.0]].view(),
            array![[1e-300, 1.0]].view(),
            &metric
        ),
        Err(DesignOptError::Numerical(
            "a standardized coordinate difference underflowed".into()
        ))
    );
    assert_eq!(
        pairwise_distances(
            array![[0.0, f64::MAX]].view(),
            array![[1.0, -f64::MAX], [1e-300, f64::MAX]].view(),
            &metric
        ),
        Err(DesignOptError::Numerical(
            "distance coordinate difference is not representable as finite".into()
        ))
    );
    let prepared = PreparedDistanceMetric::new(DistanceMetric::Euclidean, 1).unwrap();
    for value in [2.0_f64.powi(-256).next_down(), 2.0_f64.powi(256).next_up()] {
        let actual = pairwise_distances(array![[0.0]].view(), array![[value]].view(), &prepared)
            .unwrap()[(0, 0)];
        assert_eq!(actual.to_bits(), value.to_bits());
    }
}

/// A scalar squared-norm tie keeps the original choices even when public direct sums distinguish its two candidates.
#[test]
fn squared_norm_rounding_does_not_change_boundary_path_or_maximin_ties() {
    let root_two = 2.0_f64.sqrt();
    let points = array![[0.0, 0.0], [root_two, 0.0], [1.0, 1.0]];
    let prepared = PreparedDistanceMetric::new(DistanceMetric::SquaredEuclidean, 2).unwrap();
    let first_stable = prepared.distance(points.row(0), points.row(1)).unwrap();
    let second_stable = prepared.distance(points.row(0), points.row(2)).unwrap();
    assert_eq!(
        first_stable.to_bits(),
        second_stable.to_bits(),
        "This fixture requires the established target's stable tie"
    );
    let numeric = pairwise_distances(points.view(), points.view(), &prepared).unwrap();
    assert!(numeric[(0, 2)] < numeric[(0, 1)]);
    let distance = RegionDistanceOptions {
        metric: DistanceMetricSource::Supplied(DistanceMetric::SquaredEuclidean),
        ..Default::default()
    };
    let boundary = closest_points_with_different_labels(
        points.view(),
        array![false, true, true].view(),
        &distance,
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
        distance,
    };
    let path = sort_min_distance(points.view(), Some(1), &options).unwrap();
    assert_eq!(path.order, array![0, 1, 2]);
    assert_eq!((path.starts_tested, path.distance_evaluations), (1, 9));
    let query = array![[1.0, 1.0], [root_two, 0.0]];
    let selection = select_max_distance(
        points.slice_axis(Axis(0), Slice::from(..1)),
        query.view(),
        Some(1),
        &options,
    )
    .unwrap();
    assert_eq!(selection.indices, array![0]);
    assert_eq!(
        selection.nearest_distances[0].to_bits(),
        first_stable.to_bits()
    );
    assert_eq!(selection.distance_evaluations, 2);
}
