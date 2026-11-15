//! Protect complete stiffness sensitivity, the lower-bound condition estimate, and rejection of
//! rounding-decided joint motion.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_truss::{
    ConditionMethod, TrussAnalysisOptions, TrussError, TrussModel, analyze_truss,
    analyze_truss_with_options,
};
use ndarray::{Array1, Array2, array};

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

/// Return a braced planar lattice of `columns` by `rows` cells with the left nodes fixed.
/// Moduli vary over three decades, so the inverse stiffness has entries of both signs.
fn braced_lattice(columns: usize, rows: usize) -> TrussModel {
    let node = |column: usize, row: usize| column * (rows + 1) + row;
    let nodes = (columns + 1) * (rows + 1);
    let positions = Array2::from_shape_fn((nodes, 2), |(index, axis)| {
        if axis == 0 {
            (index / (rows + 1)) as f64
        } else {
            (index % (rows + 1)) as f64
        }
    });
    let mut bars = Vec::new();
    for column in 0..=columns {
        for row in 0..=rows {
            if row < rows {
                bars.push([node(column, row), node(column, row + 1)]);
            }
            if column < columns {
                bars.push([node(column, row), node(column + 1, row)]);
                if row < rows {
                    bars.push([node(column, row), node(column + 1, row + 1)]);
                    bars.push([node(column, row + 1), node(column + 1, row)]);
                }
            }
        }
    }
    let connectivity = Array2::from_shape_fn((bars.len(), 2), |(bar, end)| bars[bar][end]);
    let moduli = Array1::from_shape_fn(bars.len(), |bar| 10f64.powi((bar % 4) as i32 - 1));
    let mut supports = Array2::from_elem((nodes, 2), f64::NAN);
    let mut forces = Array2::zeros((nodes, 2));
    for row in 0..=rows {
        supports.row_mut(node(0, row)).fill(0.0);
        forces[[node(columns, row), 1]] = -1.0;
    }
    TrussModel::new(positions, connectivity, 1.0, moduli, forces, supports).unwrap()
}

/// The Hager-Higham estimate is a lower bound of the exact condition, the response stays the same,
/// and the result names the method. The estimate is exact for supported chains, whose inverse has
/// only nonnegative entries.
/// Regression: an estimate above the exact value, a response that depends on the condition method,
/// or a result that does not state which method produced its condition value.
#[test]
fn estimated_conditions_are_lower_bounds_with_the_same_response() {
    let chain = {
        let bars = 110;
        let positions = Array2::from_shape_fn((bars + 1, 1), |(row, _)| row as f64);
        let connectivity = Array2::from_shape_fn((bars, 2), |(element, end)| element + end);
        let mut supports = Array2::from_elem((bars + 1, 1), f64::NAN);
        supports[[0, 0]] = 0.0;
        let mut forces = Array2::zeros((bars + 1, 1));
        forces[[bars, 0]] = 1.0;
        TrussModel::new(positions, connectivity, 1.0, 1.0, forces, supports).unwrap()
    };
    let estimated = TrussAnalysisOptions {
        condition_method: ConditionMethod::HagerHighamEstimate,
        ..Default::default()
    };
    for (model, estimate_is_exact) in [(chain, true), (braced_lattice(12, 4), false)] {
        let exact = analyze_truss(&model, None).unwrap();
        let estimate = analyze_truss_with_options(&model, None, &estimated).unwrap();
        assert_eq!(exact.condition_method, ConditionMethod::Exact);
        assert_eq!(
            estimate.condition_method,
            ConditionMethod::HagerHighamEstimate
        );
        let (exact_value, estimate_value) =
            (exact.conditioning_estimate, estimate.conditioning_estimate);
        assert!(1.0 <= estimate_value && estimate_value <= exact_value * (1.0 + 1e-12));
        if estimate_is_exact {
            assert!((estimate_value - exact_value).abs() <= 1e-11 * exact_value);
        }
        assert_eq!(exact.displacements, estimate.displacements);
        assert_eq!(exact.axial_force, estimate.axial_force);
        assert_eq!(
            exact.equilibrium_backward_error.to_bits(),
            estimate.equilibrium_backward_error.to_bits()
        );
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
