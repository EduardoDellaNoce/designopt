//! Positive-centroid growth preserves stationary points and resolves genuine radial differences.

use designopt_core::{DesignBox, DesignOptError, grow_positive_label_region};
use ndarray::{Array1, Array2, array};

/// Repeating one exactly representable positive point must not manufacture a nonzero radial direction.
#[test]
fn repeated_centroid_points_remain_stationary_like_python() {
    let bounds = DesignBox::new(array![0.], array![1.]).unwrap();
    let points = Array2::from_elem((7, 1), 0.5);
    let labels = Array1::from_elem(7, true);
    let result = grow_positive_label_region(
        points.view(),
        labels.view(),
        &bounds,
        0.125,
        &Default::default(),
    )
    .unwrap();
    println!(
        "repeated centroid: center={:?}, samples={:?}, labels={:?}",
        result.positive_centroid, result.samples, result.labels
    );
    assert_eq!(
        result.samples,
        array![[0.5]],
        "seven identical positive centroid points must remain stationary"
    );
    assert_eq!(result.positive_centroid, array![0.5]);
    assert_eq!(result.labels, array![true]);
    assert_eq!(result.outward_steps, Array1::zeros(7));
    assert_eq!(result.inward_steps, Array1::zeros(7));
}

/// Constant coordinates and a point at a nonconstant population's exact centroid remain stationary.
#[test]
fn varying_positive_population_preserves_its_centroid_point_and_constant_coordinate() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let result = grow_positive_label_region(
        array![[0.25, 0.1], [0.5, 0.1], [0.75, 0.1]].view(),
        array![true, true, true].view(),
        &bounds,
        0.125,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(result.positive_centroid, array![0.5, 0.1]);
    assert_eq!(result.outward_steps, array![0.125, 0.0, 0.125]);
    assert_eq!(result.inward_steps, array![0.125, 0.0, 0.125]);
    assert!(result.samples.column(1).iter().all(|value| *value == 0.1));
}

/// A rounded centroid output does not erase directions between adjacent normal or subnormal unit coordinates.
#[test]
fn adjacent_positive_coordinates_keep_real_directions_without_a_tolerance_cutoff() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for (lower, upper) in [
        (0.5, f64::from_bits(0.5_f64.to_bits() + 1)),
        (
            f64::from_bits(0.5_f64.to_bits() + 1),
            f64::from_bits(0.5_f64.to_bits() + 2),
        ),
        (0.0, f64::from_bits(1)),
    ] {
        let result = grow_positive_label_region(
            array![[lower], [upper]].view(),
            array![true, true].view(),
            &bounds,
            0.125,
            &Default::default(),
        )
        .unwrap();
        let rounded_center = if lower.to_bits() & 1 == 0 {
            lower
        } else {
            upper
        };
        assert_eq!(result.positive_centroid, array![rounded_center]);
        assert_eq!(result.outward_steps, array![lower.min(0.125), 0.125]);
        assert_eq!(result.inward_steps, array![0.125, upper.min(0.125)]);
        assert_eq!(result.samples[(0, 0)], (lower - 0.125).max(0.0));
        assert_eq!(
            result.samples[(result.samples.nrows() - 1, 0)],
            upper + 0.125
        );
    }
}

/// An unrepresentable component is unavailable numerical geometry, rather than an artificial exactly zero direction.
#[test]
fn unrepresentable_growth_direction_component_returns_a_numerical_error() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let result = grow_positive_label_region(
        array![[0.0, 0.0], [0.0, f64::from_bits(1)], [1.0, 0.0]].view(),
        array![true, true, false].view(),
        &bounds,
        0.125,
        &Default::default(),
    );
    assert!(matches!(result, Err(DesignOptError::Numerical(_))));
}
