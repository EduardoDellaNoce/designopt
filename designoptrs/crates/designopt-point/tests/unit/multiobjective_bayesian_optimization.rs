//! Numerical limits of scalar scores and expected hypervolume improvement.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{ehvi::expected_gain, parego_scores};
use designopt_core::Result;
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Normalizing adjacent large values and opposite extremes must preserve the midpoint.
#[test]
fn parego_preserves_translated_and_wide_ranges() -> Result<()> {
    let low = 1_582_063_575_463.570_3_f64;
    for (a, b, c) in [
        (low, low.next_up(), low.next_up().next_up()),
        (-f64::MAX, 0.0, f64::MAX),
    ] {
        let scores = parego_scores(
            &array![[a, 1.0], [b, 0.1], [c, 0.0]],
            &array![0.63, 0.37],
            0.05,
        )?;
        for (score, expected) in scores.iter().zip([0.3885, 0.3326, 0.6615]) {
            assert!((score - expected).abs() < 1e-14);
        }
    }
    Ok(())
}

fn gain(
    means: &Array2<f64>,
    deviations: &Array2<f64>,
    reference: &Array1<f64>,
    count: Option<usize>,
) -> Result<Array1<f64>> {
    expected_gain(
        means,
        deviations,
        &Array2::zeros((0, reference.len())),
        reference,
        count,
        &mut ChaCha8Rng::seed_from_u64(1),
    )
}

/// A rare gain must survive multiplication by a long strip even if the probability underflows.
#[test]
fn long_strips_recover_rare_planar_gains() -> Result<()> {
    let scores = gain(
        &array![[38.0, 0.0], [40.0, 0.0]],
        &array![[1.0, 1e300], [1.0, 1e300]],
        &array![0.0, 0.0],
        None,
    )?;
    // High-precision integration of each normal tail times 1e300 / sqrt(2 pi).
    for (score, expected) in scores
        .iter()
        .zip([3.025080300614363e-18, 3.641682660049285e-52])
    {
        assert!((score / expected - 1.0).abs() < 1e-10);
    }
    let huge = 2.0_f64.powi(1023);
    let scores = gain(
        &array![[-huge, 0.0]],
        &Array2::zeros((1, 2)),
        &array![huge, f64::MIN_POSITIVE],
        None,
    )?;
    assert_eq!(scores[0], 4.0);
    Ok(())
}

/// Underflow of every positive area must not create an arbitrary acquisition tie.
#[test]
fn negligible_gain_preserves_a_representable_competitor() -> Result<()> {
    let scores = gain(
        &array![[0.0, 0.0], [30.0, 30.0]],
        &Array2::ones((2, 2)),
        &Array1::zeros(2),
        None,
    )?;
    assert!((scores[0] - std::f64::consts::TAU.recip()).abs() < 1e-14);
    assert_eq!(scores[1], 0.0);
    assert!(
        gain(
            &array![[30.0, 30.0]],
            &Array2::ones((1, 2)),
            &Array1::zeros(2),
            None,
        )
        .is_err()
    );
    Ok(())
}

/// A distant trial must not erase a small deviation on another row.
#[test]
fn units_are_independent_across_trials() -> Result<()> {
    let distant = 2.0_f64.powi(600);
    let planar = gain(
        &array![[0.0, 0.0], [distant, distant]],
        &array![[1e-200, 1e200], [0.0, 0.0]],
        &Array1::zeros(2),
        None,
    )?;
    assert!((planar[0] - std::f64::consts::TAU.recip()).abs() < 1e-14);
    assert_eq!(planar[1], 0.0);
    let mut means = Array2::zeros((2, 3));
    means.row_mut(1).fill(distant);
    let deviations = array![[1e-200, 1e100, 1e100], [0.0, 0.0, 0.0]];
    let scores = gain(&means, &deviations, &Array1::zeros(3), Some(1024))?;
    let alone = gain(
        &Array2::zeros((1, 3)),
        &array![[1e-200, 1e100, 1e100]],
        &Array1::zeros(3),
        Some(1024),
    )?;
    assert!(alone[0] > 0.0);
    assert_eq!(scores, array![alone[0], 0.0]);
    Ok(())
}

/// An exact shift to the smallest subnormal still loses a positive normal integral.
#[test]
fn translated_planar_deviation_cannot_vanish_silently() {
    let huge = 2.0_f64.powi(1023);
    let result = gain(
        &array![[huge, 0.0]],
        &array![[2.0_f64.powi(-50), 1.0]],
        &array![huge, 0.0],
        None,
    );
    assert!(matches!(
        result,
        Err(designopt_core::DesignOptError::Numerical(_))
    ));
}

/// A positive volume below the numeric range cannot decide a tie among zero scores.
#[test]
fn sampled_gains_distinguish_underflow_from_no_improvement() -> Result<()> {
    let reference = Array1::from_elem(3, 2.0_f64.powi(-400));
    let zero = Array2::zeros((1, 3));
    let result = gain(&zero, &zero, &reference, Some(512));
    assert!(matches!(
        result,
        Err(designopt_core::DesignOptError::Numerical(_))
    ));
    let means = array![[0., 0., 0.], [-1., -1., -1.]];
    let scores = gain(&means, &Array2::zeros((2, 3)), &reference, Some(512))?;
    assert_eq!(scores, array![0., 1.]);
    Ok(())
}

/// Binary scaling must protect intermediate products and a subnormal average.
#[test]
fn sampled_volumes_keep_thin_boxes() -> Result<()> {
    let zeros = Array2::zeros((1, 3));
    for powers in [[-600, -600, 500], [600, 600, -500], [-500, -500, -73]] {
        let mut widths = powers.map(|power| libm::ldexp(1.0, power));
        for _ in 0..3 {
            let scores = gain(
                &zeros,
                &zeros,
                &Array1::from_vec(widths.to_vec()),
                Some(512),
            )?;
            assert_eq!(scores[0], libm::ldexp(1.0, powers.iter().sum()));
            widths.rotate_left(1);
        }
    }
    Ok(())
}

/// Adding a common offset must not erase random variation near the reference.
#[test]
fn sampled_volumes_keep_small_deviations_after_translation() -> Result<()> {
    let translated = |offset| {
        gain(
            &Array2::from_elem((1, 3), offset),
            &Array2::from_elem((1, 3), 0.01),
            &Array1::from_elem(3, offset),
            Some(1024),
        )
    };
    let baseline = translated(0.0)?;
    assert!(baseline[0] > 0.0);
    assert_eq!(translated(1e15)?, baseline);
    Ok(())
}
