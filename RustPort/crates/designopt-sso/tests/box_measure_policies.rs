//! Protect Python-backed weighted box formulas and truthful native numerical range checks.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_sso::{
    box_measure_minimum_length, box_measure_minimum_length_with_weights, box_measure_volume,
    box_measure_volume_with_reference, box_measure_volume_with_weights,
};
use ndarray::array;

/// Reference coordinates divide interval lengths before multiplying the useful fraction.
#[test]
fn reference_coordinates_give_a_dimensionless_volume() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![2.0, 4.0])?;
    let reference = DesignBox::new(array![0.0, 0.0], array![4.0, 8.0])?;
    assert_eq!(
        box_measure_volume_with_reference(&bounds, 0.5, array![1.0].view(), &reference)?,
        0.125
    );
    Ok(())
}

/// Per-axis exponents and divisors act before aggregation, as Python's box measure formulas require.
#[test]
fn per_axis_weights_match_hand_calculated_measures() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, -3.0], array![4.0, 6.0])?;
    let weights = array![0.5, 1.0];
    assert_eq!(
        box_measure_volume_with_weights(&bounds, 0.25, weights.view())?,
        4.5
    );
    assert_eq!(
        box_measure_minimum_length_with_weights(&bounds, 0.25, weights.view())?,
        8.0
    );
    assert_eq!(box_measure_volume(&bounds, 0.25)?, 9.0);
    assert_eq!(box_measure_minimum_length(&bounds, 0.25)?, 4.0);
    Ok(())
}

/// A single positive weight broadcasts to all dimensions, rather than weighting the final aggregate.
#[test]
fn scalar_weights_broadcast_to_every_interval() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![4.0, 9.0])?;
    let weights = array![2.0];
    let volume = box_measure_volume_with_weights(&bounds, 0.25, weights.view())?;
    // Shared rescaled powers preserve the formula within two relative machine epsilons.
    assert!((volume - 324.0).abs() <= 2.0 * f64::EPSILON * 324.0);
    assert_eq!(
        box_measure_minimum_length_with_weights(&bounds, 0.25, weights.view())?,
        2.0
    );
    Ok(())
}

/// The minimum-length policy ignores the common useful-fraction argument, including invalid volume fractions.
#[test]
fn minimum_length_ignores_every_useful_fraction_value() -> Result<()> {
    let bounds = DesignBox::new(array![0.0, 0.0], array![4.0, 9.0])?;
    for fraction in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 2.0, 0.0] {
        assert_eq!(box_measure_minimum_length(&bounds, fraction)?, 4.0);
        assert_eq!(
            box_measure_minimum_length_with_weights(&bounds, fraction, array![0.5, 1.0].view())?,
            8.0
        );
    }
    Ok(())
}

/// Both measure policies reject malformed or nonpositive weights before fixed-coordinate arithmetic.
#[test]
fn invalid_weights_and_volume_fractions_fail_before_measurement() -> Result<()> {
    let fixed = DesignBox::new(array![0.0, 0.0], array![0.0, 9.0])?;
    for weights in [
        array![],
        array![1.0, 1.0, 1.0],
        array![0.0],
        array![-1.0],
        array![f64::NAN],
        array![f64::INFINITY],
        array![1.0, f64::NEG_INFINITY],
    ] {
        assert!(matches!(
            box_measure_volume_with_weights(&fixed, 1.0, weights.view()),
            Err(DesignOptError::InvalidInput(_))
        ));
        assert!(matches!(
            box_measure_minimum_length_with_weights(&fixed, f64::NAN, weights.view()),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    for fraction in [f64::NAN, f64::INFINITY, -1.0, 2.0] {
        assert!(matches!(
            box_measure_volume_with_weights(&fixed, fraction, array![1.0].view()),
            Err(DesignOptError::InvalidInput(_))
        ));
        assert!(matches!(
            box_measure_volume(&fixed, fraction),
            Err(DesignOptError::InvalidInput(_))
        ));
    }
    Ok(())
}

/// A fixed interval has a true zero measure even when another positive interval exceeds numerical range.
#[test]
fn fixed_coordinates_preserve_true_zero_measures() -> Result<()> {
    let bounds = DesignBox::new(array![-f64::MAX, 2.0], array![f64::MAX, 2.0])?;
    assert_eq!(
        box_measure_volume_with_weights(&bounds, 1.0, array![2.0].view())?,
        0.0
    );
    assert_eq!(box_measure_volume(&bounds, 1.0)?, 0.0);
    assert_eq!(
        box_measure_minimum_length_with_weights(&bounds, f64::NAN, array![0.5].view())?,
        0.0
    );
    assert_eq!(box_measure_minimum_length(&bounds, f64::INFINITY)?, 0.0);
    let ordinary = DesignBox::new(array![0.0], array![4.0])?;
    assert_eq!(
        box_measure_volume_with_weights(&ordinary, 0.0, array![2.0].view())?,
        0.0
    );
    Ok(())
}

/// Final overflow and underflow follow shared box-measure signals; high-level workflows check finite measures.
#[test]
fn volume_reports_overflow_and_lost_positive_products() -> Result<()> {
    let underflow_product = DesignBox::new(array![0.0, 0.0], array![1e-200, 1e-200])?;
    assert_eq!(box_measure_volume(&underflow_product, 1.0)?, 0.0);
    let tiny = DesignBox::new(array![0.0], array![1e-200])?;
    assert_eq!(
        box_measure_volume_with_weights(&tiny, 1.0, array![2.0].view())?,
        0.0
    );
    let smallest = DesignBox::new(array![0.0], array![f64::from_bits(1)])?;
    assert_eq!(box_measure_volume(&smallest, 1.0)?, f64::from_bits(1));
    assert_eq!(box_measure_volume(&smallest, 0.5)?, 0.0);
    let overflowing = DesignBox::new(array![0.0, 0.0], array![1e200, 1e200])?;
    assert_eq!(box_measure_volume(&overflowing, 1.0)?, f64::INFINITY);
    assert_eq!(box_measure_volume(&overflowing, 0.0)?, 0.0);
    Ok(())
}

/// Scale opposite-sign endpoints before subtraction, and let a finite smaller interval determine the minimum.
#[test]
fn minimum_recovers_scaled_widths_and_ignores_nonminimal_overflow() -> Result<()> {
    let wide = DesignBox::new(array![-f64::MAX], array![f64::MAX])?;
    assert_eq!(
        box_measure_minimum_length_with_weights(&wide, 1.0, array![2.0].view())?,
        f64::MAX
    );
    let mixed = DesignBox::new(array![-f64::MAX, 0.0], array![f64::MAX, 9.0])?;
    assert_eq!(box_measure_minimum_length(&mixed, 1.0)?, 9.0);
    assert_eq!(
        box_measure_minimum_length_with_weights(&mixed, 1.0, array![1.0, 3.0].view())?,
        3.0
    );
    let finite_widths = DesignBox::new(array![0.0, 0.0], array![f64::MAX, 4.0])?;
    assert_eq!(
        box_measure_minimum_length_with_weights(&finite_widths, 1.0, array![0.5, 1.0].view())?,
        4.0
    );
    Ok(())
}

/// A positive minimum outside the finite nonzero range is an error, not geometric zero.
#[test]
fn minimum_rejects_unrepresentable_positive_results() -> Result<()> {
    let wide = DesignBox::new(array![-f64::MAX], array![f64::MAX])?;
    assert!(matches!(
        box_measure_minimum_length(&wide, 1.0),
        Err(DesignOptError::Numerical(_))
    ));
    let tiny = DesignBox::new(array![0.0], array![f64::from_bits(1)])?;
    assert!(matches!(
        box_measure_minimum_length_with_weights(&tiny, 1.0, array![2.0].view()),
        Err(DesignOptError::Numerical(_))
    ));
    Ok(())
}
