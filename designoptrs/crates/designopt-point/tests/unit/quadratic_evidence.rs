//! Check the shared gap calculation on flat and constrained directions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::super::{checked_quadratic, empty_result};
use super::{ProgramBounds, QuadraticProgram, certificate};
use designopt_core::Result;
use ndarray::array;

/// Large curvature cannot hide descent along the diagonal to the optimum (2, 2).
#[test]
fn flat_descent_keeps_its_full_linear_improvement() -> Result<()> {
    let program = QuadraticProgram::new(
        array![[1., -1.], [-1., 1.]] * 2.0_f64.powi(34),
        array![-1., -1.],
        ProgramBounds::new(array![1., 1.], array![2., 2.])?,
    )?;
    let (q, _) = checked_quadratic(&program.quadratic, 2)?;
    let mut result = empty_result(2, &program.constraints);
    result.point = array![1., 1.];
    let proof = certificate(&program, &q, &result, 1e-10);
    assert!(proof.primal_feasible && !proof.certified);
    assert!(proof.duality_gap.is_some_and(|gap| gap >= 2.));
    assert!(proof.dual_lower_bound.is_some_and(|bound| bound <= -4.));
    Ok(())
}

/// Rescaling an equality preserves the gap from a small error in its multiplier.
#[test]
fn equality_units_preserve_the_gap_on_an_unbounded_box() -> Result<()> {
    let mut program = QuadraticProgram::new(
        array![[1., 0.], [0., 0.]],
        array![0., -7.],
        ProgramBounds::unbounded(2)?,
    )?;
    let (q, _) = checked_quadratic(&program.quadratic, 2)?;
    for scale in [1e-160, 1., 1e7, 1e160] {
        program.constraints.equality_matrix = array![[scale, scale], [0., 0.]];
        program.constraints.equality_rhs = array![0., 0.];
        let mut result = empty_result(2, &program.constraints);
        result.point = array![-3.5, 3.5];
        result.equality_multipliers[0] = (7. - 1e-6) / scale;
        let proof = certificate(&program, &q, &result, 1e-10);
        assert!(proof.certified);
        // The gradient error is 1e-6 times the normalized equality normal.
        assert!((proof.duality_gap.unwrap() - 0.5e-12).abs() < 1e-19);
    }
    Ok(())
}
