//! Protect complete stiffness sensitivity and rejection of rounding-decided joint motion.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_truss::{TrussError, TrussModel, analyze_truss};
use ndarray::{Array2, array};

/// Check exact one-norm evidence beyond the former 32-coordinate cutoff.
/// No inputs or return value. Unit-bar chains have inverse entries `min(i,j)`.
/// Their stiffness norm is four and inverse norm is `n*(n+1)/2`.
/// This regression prevents reporting selected inverse probes as complete sensitivity evidence.
#[test]
fn supported_chains_report_exact_stiffness_condition_at_every_dimension() {
    for bars in [40, 110] {
        let positions = Array2::from_shape_fn((bars + 1, 1), |(row, _)| row as f64);
        let connectivity = Array2::from_shape_fn((bars, 2), |(element, end)| element + end);
        let mut supports = Array2::from_elem((bars + 1, 1), f64::NAN);
        supports[[0, 0]] = 0.0;
        let mut forces = Array2::zeros((bars + 1, 1));
        forces[[bars, 0]] = 1.0;
        let model = TrussModel::new(positions, connectivity, 1.0, 1.0, forces, supports).unwrap();
        let result = analyze_truss(&model, None).unwrap();
        let expected = (2 * bars * (bars + 1)) as f64;
        assert!((result.conditioning_estimate - expected).abs() <= 1e-11 * expected);
    }
}

/// Reject an unresolved free joint even when its zero load gives an exact residual.
/// No inputs or return value. Three nearly parallel bars restrain a three-dimensional joint.
/// Independent supported bars increase system size without improving that joint.
/// This regression prevents a small equilibrium residual from certifying rounding-decided motion.
#[test]
fn locally_singular_joints_are_rejected_even_among_independent_supported_bars() {
    let ends = [
        [0.5773502708090863, 0.5773502781700247, 0.5773502585897662],
        [0.5773502541616682, 0.57735028003906, 0.5773502733681489],
        [0.5773502681712984, 0.5773502593204648, 0.5773502800771139],
    ];
    for independent in [0, 248] {
        let nodes = 4 + 2 * independent;
        let mut positions = Array2::zeros((nodes, 3));
        let mut supports = Array2::zeros((nodes, 3));
        let mut connectivity = Array2::zeros((3 + independent, 2));
        for axis in 0..3 {
            supports[[0, axis]] = f64::NAN;
        }
        for (bar, end) in ends.iter().enumerate() {
            for axis in 0..3 {
                positions[[bar + 1, axis]] = end[axis];
            }
            connectivity[[bar, 0]] = 0;
            connectivity[[bar, 1]] = bar + 1;
        }
        for bar in 0..independent {
            let first = 4 + bar;
            let second = 4 + independent + bar;
            positions[[first, 0]] = bar as f64 + 11.0;
            positions[[second, 0]] = bar as f64 + 11.0;
            positions[[second, 1]] = 1.0;
            supports[[second, 1]] = f64::NAN;
            connectivity[[3 + bar, 0]] = first;
            connectivity[[3 + bar, 1]] = second;
        }
        let model = TrussModel::new(
            positions,
            connectivity,
            1.0,
            1.0,
            Array2::zeros((nodes, 3)),
            supports,
        )
        .unwrap();
        assert!(matches!(
            analyze_truss(&model, None),
            Err(TrussError::DesignRejected(_))
        ));
    }
}

/// Accept a stiffness contrast that diagonal scaling removes, and warn about its large unscaled condition.
/// No inputs or return value. Two bars in series have moduli 1 and 1e-18.
/// The scaled stiffness is well conditioned, and the unscaled condition number exceeds 1e12.
/// This regression prevents rejecting a usable design only because of its unit contrast,
/// and prevents hiding the sensitivity from the caller.
#[test]
fn stiffness_contrast_removed_by_scaling_is_accepted_with_a_warning() {
    let model = TrussModel::new(
        array![[0.0], [1.0], [2.0]],
        array![[0, 1], [1, 2]],
        1.0,
        array![1.0, 1e-18],
        array![[0.0], [0.0], [1.0]],
        array![[0.0], [f64::NAN], [f64::NAN]],
    )
    .unwrap();
    let result = analyze_truss(&model, None).unwrap();
    assert!(result.conditioning_estimate > 1e12);
    assert!(result.conditioning_warning);
    assert!(result.equilibrium_backward_error <= 1e-8);
}
