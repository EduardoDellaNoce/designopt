//! Analytic behavior for native grids and classification metrics.

use designopt_core::{
    ClassificationCounts, ClassificationEvaluationArrays, ClassificationMetrics, DesignBox,
    GridResponse, classification_evaluation_metrics, classification_membership_metrics,
    classification_metrics, compute_design_space_grid_value, confusion_matrix,
};
use ndarray::{Array2, ArrayD, ArrayView2, IxDyn, array};
use serde_json::Value;
use std::path::Path;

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

/// The factored Matthews correlation multiplies bounded factors and avoids overflowing valid weighted-count products.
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

/// Metric names in the order of the reference file `metric_order`.
const METRIC_NAMES: [&str; 9] = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1_score",
    "balanced_accuracy",
    "false_positive_rate",
    "false_negative_rate",
    "matthews_correlation",
];

/// Decode one reference value: a JSON number, or the tag `{"state": "nonfinite", "value": NAME}`.
fn reference_value(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "unknown value tag {value}");
    match value["value"].as_str() {
        Some("nan") => f64::NAN,
        Some("positive_infinity") => f64::INFINITY,
        Some("negative_infinity") => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other:?}"),
    }
}

/// Return the nine scalar metrics in `METRIC_NAMES` order.
fn scalar_metrics(metrics: &ClassificationMetrics) -> [f64; 9] {
    [
        metrics.accuracy,
        metrics.precision,
        metrics.recall,
        metrics.specificity,
        metrics.f1_score,
        metrics.balanced_accuracy,
        metrics.false_positive_rate,
        metrics.false_negative_rate,
        metrics.matthews_correlation,
    ]
}

/// Return the nine metric arrays in `METRIC_NAMES` order.
fn array_metrics(metrics: &ClassificationEvaluationArrays) -> [&ArrayD<f64>; 9] {
    [
        &metrics.accuracy,
        &metrics.precision,
        &metrics.recall,
        &metrics.specificity,
        &metrics.f1_score,
        &metrics.balanced_accuracy,
        &metrics.false_positive_rate,
        &metrics.false_negative_rate,
        &metrics.matthews_correlation,
    ]
}

/// Assert `|actual - expected| <= atol + rtol * |expected|`, with NaN equal to NaN.
fn assert_close(actual: f64, expected: f64, rtol: f64, atol: f64, context: &str) {
    if expected.is_nan() {
        assert!(actual.is_nan(), "{context}: expected NaN, got {actual:e}");
    } else {
        assert!(
            (actual - expected).abs() <= atol + rtol * expected.abs(),
            "{context}: expected {expected:e}, got {actual:e}"
        );
    }
}

/// Build a Boolean membership array of shape `(samples, test columns)` from nested 0 and 1 rows.
fn membership(value: &Value) -> ArrayD<bool> {
    let rows = value.as_array().unwrap();
    let columns = rows.first().map_or(0, |row| row.as_array().unwrap().len());
    let entries = rows
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter())
        .map(|entry| entry.as_u64().unwrap() == 1)
        .collect();
    ArrayD::from_shape_vec(IxDyn(&[rows.len(), columns]), entries).unwrap()
}

/// The Matthews correlation and the other eight metrics of four counts or four membership arrays equal the
/// DesignOptPy values of `tests/data/reference-vectors/G159-matthews-correlation-extreme-counts.json`
/// within `rtol = 1e-14` and `atol = 1e-15`, with NaN equal to NaN. The scalar cases run through
/// `classification_evaluation_metrics`, the membership case through `classification_membership_metrics`.
///
/// Regression: a tiny positive count next to a huge negative count (`tp = 1e-308`, `tn = f64::MAX / 4`) must not
/// turn a perfect prediction into NaN, as it did when each count was first divided by the total.
#[test]
fn matthews_correlation_keeps_a_tiny_count_beside_a_huge_count() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G159-matthews-correlation-extreme-counts.json");
    let document: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let (rtol, atol) = (1e-14, 1e-15);
    let order: Vec<&str> = document["metric_order"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    assert_eq!(order, METRIC_NAMES);

    let scalar_cases = document["scalar_cases"].as_array().unwrap();
    assert!(!scalar_cases.is_empty());
    for case in scalar_cases {
        let name = case["name"].as_str().unwrap();
        let metrics = classification_evaluation_metrics(
            reference_value(&case["false_positive"]),
            reference_value(&case["false_negative"]),
            reference_value(&case["true_positive"]),
            reference_value(&case["true_negative"]),
        )
        .unwrap();
        for (metric, actual) in METRIC_NAMES.iter().zip(scalar_metrics(&metrics)) {
            let expected = reference_value(&case["metrics"][metric]);
            assert_close(actual, expected, rtol, atol, &format!("{name} {metric}"));
        }
    }

    let membership_cases = document["membership_cases"].as_array().unwrap();
    assert!(!membership_cases.is_empty());
    for case in membership_cases {
        let name = case["name"].as_str().unwrap();
        let [fp, fn_membership, tp, tn] = [
            "false_positive",
            "false_negative",
            "true_positive",
            "true_negative",
        ]
        .map(|key| membership(&case[key]));
        let metrics = classification_membership_metrics(
            fp.view(),
            fn_membership.view(),
            tp.view(),
            tn.view(),
        )
        .unwrap();
        for (metric, actual) in METRIC_NAMES.iter().zip(array_metrics(&metrics)) {
            let expected = case["metrics"][metric].as_array().unwrap();
            assert_eq!(actual.len(), expected.len(), "{name} {metric}");
            for (column, (value, reference)) in actual.iter().zip(expected).enumerate() {
                let context = format!("{name} {metric} column {column}");
                assert_close(*value, reference_value(reference), rtol, atol, &context);
            }
        }
    }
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
