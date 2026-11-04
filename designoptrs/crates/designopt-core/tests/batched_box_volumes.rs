//! Batched box volumes retain scalar rounding and the native finite-bound input domain.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, box_measure, box_volumes};
use ndarray::{Array1, Array2, Axis, array};

/// Extreme and strided bound matrices return the scalar volume bits for every corresponding factor.
#[test]
fn batched_volumes_preserve_scalar_bits_for_compensated_and_strided_bounds() {
    let high = 2.0_f64.powi(900);
    let low = 2.0_f64.powi(-900);
    let mut lower = Array2::zeros((6, 4));
    lower[(1, 0)] = -1e308;
    let upper = array![
        [high, high, low, low],
        [1e308, 1e-308, 1.0, 1.0],
        [high, high, 1.0, 1.0],
        [low, low, 1.0, 1.0],
        [0.0, high, high, 1.0],
        [high, high, high, high],
    ];
    let factors = array![1.0, 1.0, 1.0, 1.0, 1.0, 0.0];
    for reverse in [false, true] {
        let mut lows = lower.view();
        let mut highs = upper.view();
        let mut scales = factors.view();
        if reverse {
            lows.invert_axis(Axis(0));
            lows.invert_axis(Axis(1));
            highs.invert_axis(Axis(0));
            highs.invert_axis(Axis(1));
            scales.invert_axis(Axis(0));
        }
        let volumes = box_volumes(lows, highs, Some(scales)).unwrap();
        for row in 0..lows.nrows() {
            let bounds =
                DesignBox::new(lows.row(row).to_owned(), highs.row(row).to_owned()).unwrap();
            let expected = box_measure(&bounds, scales[row], None, None).unwrap();
            assert_eq!(volumes[row].to_bits(), expected.to_bits());
        }
        if !reverse {
            assert_eq!(volumes[0], 1.0);
            assert_eq!(volumes[2], f64::INFINITY);
            assert_eq!(volumes[3].to_bits(), 0);
            assert_eq!(volumes[4].to_bits(), 0);
            assert_eq!(volumes[5].to_bits(), 0);
        }
    }
}

/// Per-row factors retain ties-to-even rounding at the smallest positive float64 value.
#[test]
fn batched_volumes_preserve_subnormal_rounding() {
    let lower = Array2::zeros((3, 1));
    let upper = Array2::from_elem((3, 1), f64::from_bits(1));
    let factors = array![0.5, 0.75, 1.5];
    let volumes = box_volumes(lower.view(), upper.view(), Some(factors.view())).unwrap();
    assert_eq!(volumes.mapv(f64::to_bits), array![0_u64, 1, 2]);
}

/// Missing factors use one; a single factor broadcasts; empty batches still validate supplied values and lengths.
#[test]
fn batched_volumes_broadcast_factors_and_validate_empty_batches() {
    let lower = Array2::zeros((2, 2));
    let upper = array![[2.0, 3.0], [4.0, 5.0]];
    assert_eq!(
        box_volumes(lower.view(), upper.view(), None).unwrap(),
        array![6.0, 20.0]
    );
    let factor = array![0.5];
    assert_eq!(
        box_volumes(lower.view(), upper.view(), Some(factor.view())).unwrap(),
        array![3.0, 10.0]
    );

    let empty = Array2::zeros((0, 2));
    let no_factors = Array1::zeros(0);
    for factors in [None, Some(factor.view()), Some(no_factors.view())] {
        assert!(
            box_volumes(empty.view(), empty.view(), factors)
                .unwrap()
                .is_empty()
        );
    }
    for invalid in [
        array![-1.0],
        array![f64::NAN],
        array![f64::INFINITY],
        array![1.0, 1.0],
    ] {
        assert!(matches!(
            box_volumes(empty.view(), empty.view(), Some(invalid.view())),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    for invalid in [
        array![-1.0, 0.0],
        array![0.0, f64::NAN],
        array![f64::INFINITY],
        array![1.0, 1.0, 1.0],
    ] {
        assert!(box_volumes(lower.view(), upper.view(), Some(invalid.view())).is_err());
    }
}

/// Reject mismatched shapes, nonfinite or reversed bounds, and zero coordinates even with zero factors or zero rows.
#[test]
fn batched_volumes_enforce_native_box_bounds_before_returning_zero() {
    let lower = array![[0.0, 0.0]];
    let zero_factor = array![0.0];
    for invalid in [
        array![[1.0, -1.0]],
        array![[f64::INFINITY, 1.0]],
        array![[1.0, f64::NAN]],
    ] {
        assert!(matches!(
            box_volumes(lower.view(), invalid.view(), Some(zero_factor.view())),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    let invalid_lower = array![[f64::NEG_INFINITY, 0.0]];
    assert!(box_volumes(invalid_lower.view(), lower.view(), Some(zero_factor.view())).is_err());
    assert!(box_volumes(lower.view(), Array2::zeros((1, 1)).view(), None).is_err());
    assert!(box_volumes(lower.view(), Array2::zeros((2, 2)).view(), None).is_err());
    for rows in [0, 1] {
        let zero_dimension = Array2::zeros((rows, 0));
        assert!(box_volumes(zero_dimension.view(), zero_dimension.view(), None).is_err());
    }
}
