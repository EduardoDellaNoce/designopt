//! Protect complete stiffness sensitivity, the lower-bound condition estimate, and rejection of
//! rounding-decided joint motion.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_truss::{
    ConditionMethod, TrussAnalysisOptions, TrussError, TrussModel, analyze_truss,
    analyze_truss_with_options,
};
use ndarray::{Array1, Array2, array};

/// Supported chains of 40 and 110 bars report the exact one-norm stiffness condition.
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
        // Unit-bar chains have inverse entries `min(i,j)`: stiffness norm four, inverse norm `n*(n+1)/2`.
        let expected = (2 * bars * (bars + 1)) as f64;
        assert!((result.condition_number.unwrap() - expected).abs() <= 1e-11 * expected);
    }
}

/// Return a braced planar lattice of `columns` by `rows` cells with the left nodes fixed.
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
    // Moduli over three decades give the inverse stiffness entries of both signs.
    let moduli = Array1::from_shape_fn(bars.len(), |bar| 10f64.powi((bar % 4) as i32 - 1));
    let mut supports = Array2::from_elem((nodes, 2), f64::NAN);
    let mut forces = Array2::zeros((nodes, 2));
    for row in 0..=rows {
        supports.row_mut(node(0, row)).fill(0.0);
        forces[[node(columns, row), 1]] = -1.0;
    }
    TrussModel::new(positions, connectivity, 1.0, moduli, forces, supports).unwrap()
}

/// The Hager-Higham estimate is a lower bound of the exact condition, names its method, and keeps the response.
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
    // The estimate is exact for supported chains, whose inverse has only nonnegative entries.
    for (model, estimate_is_exact) in [(chain, true), (braced_lattice(12, 4), false)] {
        let exact = analyze_truss(&model, None).unwrap();
        let estimate = analyze_truss_with_options(&model, None, &estimated).unwrap();
        assert_eq!(exact.condition_method, ConditionMethod::Exact);
        assert_eq!(
            estimate.condition_method,
            ConditionMethod::HagerHighamEstimate
        );
        let (exact_value, estimate_value) = (
            exact.condition_number.unwrap(),
            estimate.condition_number.unwrap(),
        );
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

/// An unresolved free joint is rejected even when its zero load gives an exact residual.
#[test]
fn locally_singular_joints_are_rejected_even_among_independent_supported_bars() {
    // Three nearly parallel bars restrain a three-dimensional joint.
    let ends = [
        [0.5773502708090863, 0.5773502781700247, 0.5773502585897662],
        [0.5773502541616682, 0.57735028003906, 0.5773502733681489],
        [0.5773502681712984, 0.5773502593204648, 0.5773502800771139],
    ];
    // Independent supported bars increase the system size without improving that joint.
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

/// A stiffness contrast that diagonal scaling removes is accepted with a conditioning warning.
#[test]
fn stiffness_contrast_removed_by_scaling_is_accepted_with_a_warning() {
    // Two bars in series with moduli 1 and 1e-18: well conditioned after scaling, above 1e12 before.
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
    assert!(result.condition_number.unwrap() > 1e12);
    assert!(result.conditioning_warning);
    assert!(result.equilibrium_backward_error <= 1e-8);
}

/// A condition number that leaves the `f64` range is unavailable, and the verified design is accepted.
#[test]
fn condition_number_outside_the_float_range_is_unavailable() {
    // The scaled rank test passes, but the unscaled condition number is about 1e320.
    let model = TrussModel::new(
        array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        array![[0, 1], [0, 2]],
        1.0,
        array![1e-160, 1e160],
        Array2::zeros((3, 2)),
        array![[f64::NAN, f64::NAN], [0.0, 0.0], [0.0, 0.0]],
    )
    .unwrap();
    for condition_method in [ConditionMethod::Exact, ConditionMethod::HagerHighamEstimate] {
        let options = TrussAnalysisOptions {
            condition_method,
            ..Default::default()
        };
        let result = analyze_truss_with_options(&model, None, &options).unwrap();
        assert_eq!(result.condition_number, None);
        assert!(result.conditioning_warning);
        assert_eq!(result.equilibrium_backward_error, 0.0);
    }
}
