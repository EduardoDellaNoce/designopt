//! Protect anchored box results, logical pass caps, ties, and deterministic callback reuse.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_sso::{
    TrimOptions, TrimmingPasses, box_measure_volume, trim_box, trim_box_with_measure,
};
use ndarray::array;

/// Return volume for finite fixture boxes; ignore the supplied viable fraction.
fn geometric_volume(bounds: &DesignBox, _fraction: Option<f64>) -> Result<f64> {
    box_measure_volume(bounds, 1.0)
}

/// Check selected geometry and evidence across policies, unequal orders, skipped rows, and pass caps.
/// The finite fixture has a late anchor exit, a retained anchor, and an initially outside viable row.
#[test]
fn selected_boxes_and_logical_caps_match_complete_pass_results() -> Result<()> {
    let samples = array![
        [1.0, 1.0],
        [5.0, 5.0],
        [6.0, 2.0],
        [2.0, 6.0],
        [6.0, 2.0],
        [20.0, 20.0]
    ];
    let viable = array![false, false, false, true, true, true];
    let bounds = DesignBox::new(array![0.0, 0.0], array![8.0, 8.0])?;
    // The repeated first rejection is already outside. The short order leaves the last rejection inside.
    let orders = [vec![0, 0, 1, 2], vec![0, 1]];
    // These three results follow the greedy cuts on the fixture, without replay assumptions.
    let unanchored = (
        DesignBox::new(array![1.5, 0.0], array![6.0, 3.5])?,
        15.75,
        1,
    );
    let anchored = (
        DesignBox::new(array![1.5, 5.5], array![8.0, 8.0])?,
        16.25,
        0,
    );
    let short_order = (
        DesignBox::new(array![1.5, 0.0], array![8.0, 3.5])?,
        22.75,
        1,
    );
    for (order_count, policy, cap, passes, complete, expected) in [
        (1, TrimmingPasses::Single, None, 1, true, &unanchored),
        (1, TrimmingPasses::Full, None, 3, true, &anchored),
        (1, TrimmingPasses::Reduced, None, 2, true, &anchored),
        (1, TrimmingPasses::Full, Some(1), 1, false, &unanchored),
        (1, TrimmingPasses::Full, Some(2), 2, false, &anchored),
        (1, TrimmingPasses::Full, Some(3), 3, true, &anchored),
        (1, TrimmingPasses::Reduced, Some(1), 1, false, &unanchored),
        (1, TrimmingPasses::Reduced, Some(2), 2, true, &anchored),
        (2, TrimmingPasses::Single, None, 2, true, &short_order),
        (2, TrimmingPasses::Full, None, 6, true, &short_order),
        (2, TrimmingPasses::Reduced, None, 4, true, &short_order),
        (2, TrimmingPasses::Single, Some(1), 1, false, &unanchored),
        (2, TrimmingPasses::Full, Some(2), 2, false, &short_order),
        (2, TrimmingPasses::Full, Some(4), 4, false, &short_order),
        (2, TrimmingPasses::Full, Some(6), 6, true, &short_order),
        (2, TrimmingPasses::Reduced, Some(4), 4, true, &short_order),
    ] {
        let result = trim_box_with_measure(
            samples.view(),
            viable.view(),
            &orders[..order_count],
            &bounds,
            &TrimOptions {
                passes: policy,
                maximum_passes: cap,
                ..TrimOptions::default()
            },
            &geometric_volume,
        )?;
        assert_eq!(result.candidate_box, expected.0);
        assert_eq!(result.measure, expected.1);
        assert_eq!(result.passes_completed, passes);
        assert_eq!(result.search_complete, complete);
        assert_eq!(result.residual_exclusions, expected.2);
        let inside = result.candidate_box.contains(samples.view())?;
        assert!(!inside[5]);
        assert_eq!(inside[3], expected.0.lower()[1] == 5.5);
        assert_eq!(inside[4], expected.0.lower()[1] == 0.0);
    }
    Ok(())
}

/// Keep the first dimension and lower face when coincident labels make all ranking values equal.
/// A fixed third coordinate makes every finite box volume zero; inclusive faces retain both labels.
#[test]
fn exact_ties_keep_first_lower_face_and_truthful_residuals() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0, -1.0, 0.0], array![1.0, 1.0, 0.0])?;
    let result = trim_box(
        array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]].view(),
        array![false, true].view(),
        &[vec![0]],
        &bounds,
        &TrimOptions::default(),
    )?;
    assert_eq!(result.candidate_box.lower(), &array![0.0, -1.0, 0.0]);
    assert_eq!(result.candidate_box.upper(), bounds.upper());
    assert_eq!(result.measure, 0.0);
    assert_eq!(result.residual_exclusions, 1);
    assert_eq!(result.passes_completed, 2);
    assert!(result.search_complete);
    Ok(())
}

/// Require deterministic measures to receive an ordered subsequence of the former calls.
/// Entries contain lower coordinates, upper coordinates, and viable fraction for finite two-dimensional boxes.
#[test]
fn deterministic_measure_calls_preserve_the_previous_subsequence() -> Result<()> {
    let samples = array![
        [1.0, 1.0],
        [5.0, 5.0],
        [6.0, 2.0],
        [2.0, 6.0],
        [6.0, 2.0],
        [20.0, 20.0]
    ];
    let calls = RefCell::new(Vec::<[f64; 5]>::new());
    let measure = |bounds: &DesignBox, fraction: Option<f64>| {
        let fraction = fraction.expect("a trim candidate has a fraction");
        calls.borrow_mut().push([
            bounds.lower()[0],
            bounds.lower()[1],
            bounds.upper()[0],
            bounds.upper()[1],
            fraction,
        ]);
        geometric_volume(bounds, Some(fraction))
    };
    let result = trim_box_with_measure(
        samples.view(),
        array![false, false, false, true, true, true].view(),
        &[vec![0, 0, 1, 2]],
        &DesignBox::new(array![0.0, 0.0], array![8.0, 8.0])?,
        &TrimOptions::default(),
        &measure,
    )?;
    // Source-derived trace of the previous full search, including its existing whole-pass skip.
    let previous_calls = [
        [1.5, 0.0, 8.0, 8.0, 0.5],
        [0.0, 0.0, 1.0, 8.0, 0.0],
        [0.0, 1.5, 8.0, 8.0, 0.5],
        [0.0, 0.0, 8.0, 1.0, 0.0],
        [5.5, 0.0, 8.0, 8.0, 0.5],
        [1.5, 0.0, 3.5, 8.0, 1.0],
        [1.5, 5.5, 8.0, 8.0, 1.0],
        [1.5, 0.0, 8.0, 3.5, 0.5],
        [6.0, 0.0, 8.0, 3.5, 0.5],
        [1.5, 0.0, 6.0, 3.5, 0.5],
        [1.5, 2.0, 8.0, 3.5, 0.5],
        [1.5, 0.0, 8.0, 2.0, 0.5],
        [1.5, 0.0, 6.0, 3.5, 0.5],
        [1.5, 0.0, 8.0, 8.0, 0.5],
        [0.0, 1.5, 8.0, 8.0, 0.5],
        [1.5, 0.0, 3.5, 8.0, 1.0],
        [1.5, 5.5, 8.0, 8.0, 1.0],
        [1.5, 5.5, 8.0, 8.0, 1.0],
    ];
    let observed = calls.into_inner();
    assert!(observed.len() < previous_calls.len());
    let mut remaining = previous_calls.iter();
    for call in observed {
        assert!(remaining.by_ref().any(|previous| *previous == call));
    }
    assert_eq!(result.candidate_box.lower(), &array![1.5, 5.5]);
    assert_eq!(result.measure, 16.25);
    assert_eq!(result.passes_completed, 3);
    Ok(())
}

/// Return the original callback error when an invoked finite trial cannot be measured.
#[test]
fn invoked_measure_errors_propagate_unchanged() -> Result<()> {
    let expected = DesignOptError::Evaluation("deterministic box measure failure".into());
    let measure = |bounds: &DesignBox, fraction: Option<f64>| {
        if bounds.lower() == array![1.5, 0.0] {
            Err(expected.clone())
        } else {
            geometric_volume(bounds, fraction)
        }
    };
    let error = trim_box_with_measure(
        array![[1.0, 1.0], [2.0, 2.0]].view(),
        array![false, true].view(),
        &[vec![0]],
        &DesignBox::new(array![0.0, 0.0], array![8.0, 8.0])?,
        &TrimOptions::default(),
        &measure,
    )
    .unwrap_err();
    assert_eq!(error, expected);
    Ok(())
}
