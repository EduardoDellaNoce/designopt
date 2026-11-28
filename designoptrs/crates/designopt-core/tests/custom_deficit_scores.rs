//! User scores rank rows independently of requirement labels and explicit model rejection.

use designopt_core::{
    BadScorePolicy, DeficitScoringPolicy, GoodScorePolicy, score_deficits_with_callbacks,
    score_deficits_with_policy,
};
use ndarray::{Array1, ArrayView1, ArrayView2, array};

/// Workflow names select native policies under the choice-name rule (`worst_case` names `worst-case`), without
/// accepting archive spellings such as `WorstCase` or aliases.
///
/// Regression: a policy name accepted a near miss or an alias, or rejected a separator variant that DesignOptPy accepts.
#[test]
fn workflow_policy_names_preserve_selection_and_reject_unsupported_names() {
    for (policy, name) in [
        (GoodScorePolicy::GeometricMean, "geometric-mean"),
        (GoodScorePolicy::WorstCase, "worst-case"),
    ] {
        assert_eq!(policy.as_str(), name);
        assert_eq!(GoodScorePolicy::from_name(name), Some(policy));
    }
    for (policy, name) in [
        (BadScorePolicy::EuclideanNorm, "euclidean-norm"),
        (BadScorePolicy::WorstCase, "worst-case"),
    ] {
        assert_eq!(policy.as_str(), name);
        assert_eq!(BadScorePolicy::from_name(name), Some(policy));
    }
    assert_eq!(GoodScorePolicy::default().as_str(), "geometric-mean");
    assert_eq!(BadScorePolicy::default().as_str(), "euclidean-norm");
    assert_eq!(
        GoodScorePolicy::from_name("Geometric_Mean"),
        Some(GoodScorePolicy::GeometricMean)
    );
    assert_eq!(
        BadScorePolicy::from_name("WORST_CASE"),
        Some(BadScorePolicy::WorstCase)
    );
    for name in [
        "",
        "WorstCase",
        "worst case",
        "max",
        " euclidean-norm",
        "unknown",
    ] {
        assert_eq!(GoodScorePolicy::from_name(name), None);
        assert_eq!(BadScorePolicy::from_name(name), None);
    }
}

/// Custom score signs do not redefine labels, and explicit rejection bypasses callbacks.
#[test]
fn custom_scores_preserve_labels_and_receive_the_documented_row_groups() {
    let mut good_rows = 0;
    let mut bad_rows = 0;
    let mut good = |rows: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        good_rows += rows.nrows();
        assert!(rows[(0, 1)].is_nan());
        assert_eq!(weights, array![2.0, 2.0]);
        Ok(Array1::from_elem(rows.nrows(), 5.0))
    };
    let mut bad = |rows: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
        bad_rows += rows.nrows();
        assert_eq!(rows, array![[3.0, 0.0]]);
        Ok(Array1::from_elem(rows.nrows(), -5.0))
    };
    let (labels, scores) = score_deficits_with_callbacks(
        array![
            [-2.0, f64::NEG_INFINITY],
            [3.0, -1.0],
            [f64::INFINITY, -1.0]
        ]
        .view(),
        Some(array![2.0].view()),
        &DeficitScoringPolicy::default(),
        Some(&mut good),
        Some(&mut bad),
    )
    .unwrap();
    assert_eq!(labels, array![true, false, false]);
    assert_eq!(scores, array![5.0, -5.0, f64::INFINITY]);
    assert_eq!(good_rows, 1);
    assert_eq!(bad_rows, 1);
    let mut invalid = |_: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| Ok(array![f64::NAN]);
    assert!(
        score_deficits_with_callbacks(
            array![[-1.0]].view(),
            None,
            &DeficitScoringPolicy::default(),
            Some(&mut invalid),
            None
        )
        .is_err()
    );
}

/// Heavier requirements move satisfying margins and positive violations toward more restrictive worst-case scores.
#[test]
fn worst_case_weights_divide_satisfying_margins_and_multiply_violations() {
    let (labels, scores) = score_deficits_with_policy(
        array![
            [-0.5, -1.0],
            [3.0, -1.0],
            [f64::NEG_INFINITY, f64::NEG_INFINITY],
            [0.0, -1.0]
        ]
        .view(),
        Some(array![2.0, 1.0].view()),
        &DeficitScoringPolicy {
            good: GoodScorePolicy::WorstCase,
            bad: BadScorePolicy::WorstCase,
        },
    )
    .unwrap();
    assert_eq!(labels, array![true, false, true, true]);
    assert_eq!(scores, array![-0.25, 6.0, -1.0, 0.0]);
}
