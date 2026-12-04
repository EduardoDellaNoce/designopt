//! Protect the Newton step of the native MMA subproblem solver against overflow in its reduced system.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::constrained::*;
use ndarray::array;

/// A huge equality gradient keeps a finite Newton step in the MMA subproblem.
#[test]
fn huge_equality_gradient_keeps_finite_newton_steps() -> Result<()> {
    let problem = MmaSubproblem {
        initial_point: array![0.0],
        positive_coefficients: array![[1.0]],
        negative_coefficients: array![[1.0]],
        constants: array![0.0],
        lower_asymptote: array![-2.0],
        upper_asymptote: array![2.0],
        bounds: DesignBox::new(array![-1.0], array![1.0])?,
        equality_initial_values: array![0.0],
        // The Schur form squares this entry and overflows; the full Newton system
        // of the same step stays finite and solvable.
        equality_gradients: array![[1e200]],
    };
    problem.validate()?;
    let result = mma_subproblem(&problem, &MmaSubproblemOptions::default(), None)?;
    assert!(
        result.iterations.is_some_and(|iterations| iterations > 0),
        "the solver took no Newton step: {}",
        result.message
    );
    assert_ne!(
        result.message, "The reduced Newton system is singular or nonfinite.",
        "the first Newton step failed"
    );
    assert!(result.point.iter().all(|v| v.is_finite()));
    Ok(())
}
