//! Integer restrictions in linear programs and their continuous relaxations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::programming::{
    LinearProgram, ProgramBounds, QuadraticInteriorPointOptions, SimplexOptions, simplex,
    solve_linear_interior_point, solve_linear_interior_point_with_progress,
};
use ndarray::array;

/// Only distinct in-range columns whose intervals contain an integer can be selected.
#[test]
fn integer_indices_select_admissible_intervals() -> Result<()> {
    let bounds = ProgramBounds::new(array![0.2, 0.2, f64::NEG_INFINITY], array![1.8, 0.8, -1.5])?;
    let mut program = LinearProgram::new(array![1., 1., 1.], bounds)?;
    assert!(!program.has_integer_variables());
    program.integer_variables = vec![2, 0];
    program.validate()?;
    assert!(program.has_integer_variables());
    for indices in [vec![0, 0], vec![3], vec![1]] {
        program.integer_variables = indices;
        assert!(matches!(
            program.validate(),
            Err(DesignOptError::InvalidInput(message)) if message.contains("integer")
        ));
    }
    Ok(())
}

/// The fractional optimum of -x on [0, 1.5] requires an explicit continuous relaxation.
#[test]
fn continuous_solvers_reject_integer_restrictions_before_iteration() -> Result<()> {
    let mut model = LinearProgram::new(array![-1.], ProgramBounds::new(array![0.], array![1.5])?)?;
    model.integer_variables = vec![0];
    let simplex_options = SimplexOptions::default();
    let interior = QuadraticInteriorPointOptions::default();
    for result in [
        simplex(&model, &simplex_options),
        solve_linear_interior_point(&model, &interior),
        solve_linear_interior_point_with_progress(&model, &interior, &mut |_| {
            panic!("The solver must reject integrality before reporting progress")
        }),
    ] {
        assert!(matches!(
            result,
            Err(DesignOptError::InvalidInput(message)) if message.contains("integer_variables")
        ));
    }

    let mut relaxation = model.clone();
    relaxation.integer_variables.clear();
    let optimum = simplex(&relaxation, &simplex_options)?;
    assert!(optimum.success);
    assert_eq!(optimum.objective_value, Some(-1.5));
    Ok(())
}
