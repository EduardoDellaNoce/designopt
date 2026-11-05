//! Analytic behavior for native grids and classification metrics.

use designopt_core::{
    ClassificationCounts, DesignBox, GridResponse, classification_metrics,
    compute_design_space_grid_value, confusion_matrix,
};
use ndarray::{Array2, ArrayView2, array};

/// Binary diagnostic counts agree with analytic precision, recall, and undefined-population rules.
#[test]
fn classification_ratios_preserve_participating_populations() {
    let expected = array![true, true, false, false];
    let predicted = array![true, false, true, false];
    let masks = confusion_matrix(expected.view().into_dyn(), predicted.view().into_dyn()).unwrap();
    assert_eq!(masks.sample_count(), 4);
    assert_eq!(masks.counts().true_positive(), 1.0);
    let metrics =
        classification_metrics(expected.view().into_dyn(), predicted.view().into_dyn()).unwrap();
    assert_eq!(metrics.accuracy, 0.5);
    assert_eq!(metrics.precision, 0.5);
    assert_eq!(metrics.recall, 0.5);
    assert_eq!(metrics.matthews_correlation, 0.0);
    let only_negative = ClassificationCounts::new(0.0, 4.0, 0.0, 0.0)
        .unwrap()
        .metrics()
        .unwrap();
    assert!(only_negative.precision.is_nan());
    assert!(only_negative.recall.is_nan());
    assert!(only_negative.balanced_accuracy.is_nan());
    assert_eq!(only_negative.accuracy, 1.0);
}

/// Proportion-based Matthews correlation avoids overflowing valid weighted-count products.
#[test]
fn large_finite_weighted_counts_keep_finite_classification_metrics() {
    let metrics = ClassificationCounts::new(1e200, 1e200, 1e200, 1e200)
        .unwrap()
        .metrics()
        .unwrap();
    assert_eq!(metrics.accuracy, 0.5);
    assert_eq!(metrics.f1_score, 0.5);
    assert_eq!(metrics.balanced_accuracy, 0.5);
    assert_eq!(metrics.false_positive_rate, 0.5);
    assert_eq!(metrics.false_negative_rate, 0.5);
    assert_eq!(metrics.matthews_correlation, 0.0);
    assert!(
        ClassificationCounts::new(1e308, 1e308, 1e308, 1e308)
            .unwrap()
            .metrics()
            .is_err()
    );
}

/// Grids use Python xy axes and keep scalar and empty secondary output channels aligned with physical points.
#[test]
fn grid_axes_fixed_values_and_secondary_channels_follow_python_layout() {
    let bounds = DesignBox::new(array![0.0, 0.0, 2.0], array![1.0, 2.0, 4.0]).unwrap();
    let mut model = |points: ArrayView2<'_, f64>| {
        let primary = points
            .sum_axis(ndarray::Axis(1))
            .insert_axis(ndarray::Axis(1));
        GridResponse::new(
            primary,
            Some(Array2::zeros((points.nrows(), 0))),
            Some("retained metadata".to_string()),
        )
    };
    let result = compute_design_space_grid_value(
        &mut model,
        &bounds,
        &[2, 3],
        Some(array![f64::NAN, f64::NAN, 3.0].view()),
    )
    .unwrap();
    assert_eq!(result.grid_shape, vec![3, 2]);
    assert_eq!(result.primary_grid.shape(), &[3, 2, 3]);
    assert_eq!(result.secondary_grid.unwrap().shape(), &[3, 2, 2]);
    assert_eq!(
        result.points_evaluated,
        array![
            [0.0, 0.0, 3.0],
            [1.0, 0.0, 3.0],
            [0.0, 1.0, 3.0],
            [1.0, 1.0, 3.0],
            [0.0, 2.0, 3.0],
            [1.0, 2.0, 3.0]
        ]
    );
    assert_eq!(
        result.function_metadata.as_deref(),
        Some("retained metadata")
    );
}

/// A single grid node uses the midpoint, and outside fixed slices fail before model work.
#[test]
fn grid_midpoints_and_invalid_slices_are_explicit() {
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let mut model = |points: ArrayView2<'_, f64>| {
        GridResponse::scalar(
            points
                .sum_axis(ndarray::Axis(1))
                .insert_axis(ndarray::Axis(1)),
        )
    };
    let result = compute_design_space_grid_value(
        &mut model,
        &bounds,
        &[1],
        Some(array![f64::NAN, 0.25].view()),
    )
    .unwrap();
    assert_eq!(result.points_evaluated, array![[0.5, 0.25]]);
    let mut forbidden = |_: ArrayView2<'_, f64>| -> designopt_core::Result<GridResponse> {
        panic!("invalid grid must fail before model evaluation")
    };
    assert!(
        compute_design_space_grid_value(
            &mut forbidden,
            &bounds,
            &[2],
            Some(array![f64::NAN, 2.0].view())
        )
        .is_err()
    );
}
