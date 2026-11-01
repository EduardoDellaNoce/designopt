//! Membership diagnostics retain test axes and undefined-population signals after sample-axis reduction.

use designopt_core::classification_membership_metrics;
use ndarray::{ArrayD, IxDyn, array};

/// Each test column has independent sample counts and empty populations remain unavailable.
#[test]
fn membership_counts_reduce_only_the_first_axis_and_keep_undefined_ratios() {
    let fp = array![[false, true], [false, false], [false, false]].into_dyn();
    let fn_count = array![[false, false], [true, false], [false, false]].into_dyn();
    let tp = array![[true, false], [false, false], [true, false]].into_dyn();
    let tn = array![[false, false], [false, true], [false, true]].into_dyn();
    let result =
        classification_membership_metrics(fp.view(), fn_count.view(), tp.view(), tn.view())
            .unwrap();
    assert_eq!(result.accuracy, array![2.0 / 3.0, 2.0 / 3.0].into_dyn());
    assert_eq!(result.precision, array![1.0, 0.0].into_dyn());
    assert_eq!(result.recall[0], 2.0 / 3.0);
    assert!(result.recall[1].is_nan());
    assert_eq!(result.f1_score[0], 0.8);
    let empty = ArrayD::from_elem(IxDyn(&[0, 2, 3]), false);
    let unavailable =
        classification_membership_metrics(empty.view(), empty.view(), empty.view(), empty.view())
            .unwrap();
    assert_eq!(unavailable.accuracy.shape(), &[2, 3]);
    assert!(unavailable.accuracy.iter().all(|value| value.is_nan()));
    assert!(
        unavailable
            .balanced_accuracy
            .iter()
            .all(|value| value.is_nan())
    );
    assert!(
        unavailable
            .false_positive_rate
            .iter()
            .all(|value| value.is_nan())
    );
    assert!(
        unavailable
            .false_negative_rate
            .iter()
            .all(|value| value.is_nan())
    );
    assert!(
        unavailable
            .matthews_correlation
            .iter()
            .all(|value| value.is_nan())
    );
    let flat = array![true, false].into_dyn();
    let scalar =
        classification_membership_metrics(flat.view(), flat.view(), flat.view(), flat.view())
            .unwrap();
    assert_eq!(scalar.accuracy.ndim(), 0);
    assert_eq!(scalar.accuracy[IxDyn(&[])], 0.5);
}

/// Missing class populations stay NaN in balanced accuracy, error rates, and Matthews correlation.
#[test]
fn nine_membership_metrics_keep_independent_undefined_class_signals() {
    let fp = array![[false, true], [false, false]].into_dyn();
    let fn_count = array![[true, false], [false, false]].into_dyn();
    let tp = array![[false, false], [true, true]].into_dyn();
    let tn = array![[false, false], [false, false]].into_dyn();
    let metrics =
        classification_membership_metrics(fp.view(), fn_count.view(), tp.view(), tn.view())
            .unwrap();
    assert!(metrics.balanced_accuracy[0].is_nan());
    assert_eq!(metrics.balanced_accuracy[1], 0.5);
    assert!(metrics.false_positive_rate[0].is_nan());
    assert_eq!(metrics.false_positive_rate[1], 1.0);
    assert_eq!(metrics.false_negative_rate, array![0.5, 0.0].into_dyn());
    assert!(
        metrics
            .matthews_correlation
            .iter()
            .all(|value| value.is_nan())
    );
}
