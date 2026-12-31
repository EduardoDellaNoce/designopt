//! Connect a multidisciplinary formulation to sequential quadratic programming (SQP).
//!
//! The objective, residuals and first derivatives refer to the same trial.
//! They share the formulation cache so that a repeated request at one point
//! does not repeat the discipline analysis.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_core::Result;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, ConstraintTolerances,
    NonlinearConstraints, sequential_quadratic_programming_with_callbacks,
};
use ndarray::ArrayView1;

use crate::{Architecture, Formulation, MdoResult, Problem, SolveOptions};

/// Optimize the design with SQP and check the returned point against the model.
///
/// Supply one initial value per output component in declaration order, in physical units.
/// The architecture decides which components enter the optimizer. Set
/// [`SolveOptions::analytical`] to use model Jacobians for first derivatives.
/// Otherwise Point uses finite differences in the scaled solver coordinates.
///
/// # Errors
///
/// Returns an error for an invalid formulation, solver settings or a model evaluation
/// that prevents a result. Check [`MdoResult`] for the stop reason and physical feasibility.
pub fn solve(
    problem: &Problem,
    architecture: Architecture,
    initial_outputs: ArrayView1<'_, f64>,
    options: &SolveOptions,
) -> Result<MdoResult> {
    let form = Formulation::new(problem, architecture, initial_outputs, options)?;
    let initial = form.initial_point().clone();
    let bounds = form.bounds().clone();
    let (inequalities, equalities) = form.constraint_counts();
    let bound_only = inequalities == 0 && equalities == 0;

    // Point calls these functions sequentially. Release each borrow before returning to Point.
    let form = RefCell::new(form);
    let mut objective =
        |point: ArrayView1<'_, f64>| Ok(form.borrow_mut().trial(point)?.objective_value);
    let mut residuals = |point: ArrayView1<'_, f64>| {
        let mut form = form.borrow_mut();
        let trial = form.trial(point)?;
        ConstraintResiduals::new(trial.inequalities.clone(), trial.all_equalities())
    };
    let mut constraints = if bound_only {
        NonlinearConstraints::bound_only(&mut residuals)
    } else {
        let tolerances =
            ConstraintTolerances::uniform(inequalities, equalities, options.tolerance)?;
        NonlinearConstraints::new(&mut residuals, tolerances)?
    };

    let mut gradient =
        |point: ArrayView1<'_, f64>| Ok(form.borrow_mut().solver_derivatives(point)?.gradient);
    let mut jacobian = |point: ArrayView1<'_, f64>| {
        let derivatives = form.borrow_mut().solver_derivatives(point)?;
        Ok(ConstraintJacobians {
            inequality: derivatives.inequalities,
            equality: derivatives.equalities,
        })
    };
    let mut callbacks = ConstrainedCallbacks::default();
    if options.analytical {
        callbacks.gradient = Some(&mut gradient);
        if !bound_only {
            callbacks.jacobian = Some(&mut jacobian);
        }
    }

    let run = sequential_quadratic_programming_with_callbacks(
        &mut objective,
        initial.view(),
        &bounds,
        &mut constraints,
        &options.sqp,
        &mut callbacks,
        None,
    );
    form.into_inner().finish(run)
}
