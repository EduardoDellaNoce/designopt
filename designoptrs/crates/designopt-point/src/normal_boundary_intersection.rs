//! Find a boundary point along a line in objective space.
//!
//! Normal boundary intersection starts with the objective vectors from minimizing each
//! objective separately. These vectors span the convex hull of individual minima.
//! The column minima of the payoff table estimate the ideal point `F*`. Each column
//! of `Phi` holds one objective vector shifted by `F*`.
//!
//! Simplex weights `beta` select a point `Phi beta` on the shifted hull. The quasi-normal
//! direction `n` is the negative sum of the columns of `Phi`. A positive rescaling of
//! one objective multiplies its entire equation by the same factor. This preserves
//! the intersections in exact arithmetic.
//!
//! Maximize `t` subject to `F(x) - F* = Phi beta + t n` and the original bounds and
//! constraints. Negative steps allow intersections beyond the hull, away from the
//! ideal point. Some lines miss the feasible region. A point off the line can dominate
//! even the furthest feasible point along it. The driver checks dominance only among
//! observed feasible objective vectors.
//!
//! See [Das and Dennis (1998), sections 4.3 and 8](https://doi.org/10.1137/S1052623496307510).
//!
//! ```
//! use designopt_point::normal_boundary_intersection::normal_boundary_intersection_problem;
//! use designopt_point::scalarized_pareto_front::VectorProblem;
//! use designopt_point::PointBounds;
//! use ndarray::{ArrayView1, array};
//!
//! let mut objectives = |x: ArrayView1<'_, f64>| Ok(array![x[0].powi(2), (1. - x[0]).powi(2)]);
//! let bounds = PointBounds::new(array![0.], array![1.])?;
//! let mut problem = VectorProblem::new(&mut objectives, bounds, array![0.5].view());
//! let payoff = array![[0., 1.], [1., 0.]];
//! let scalar = normal_boundary_intersection_problem(payoff.view(), array![0.5, 0.5].view())?;
//! scalar.with_problem(&mut problem, |local| {
//!     let constraints = local.constraints.as_mut().unwrap();
//!     let residuals = constraints.evaluate(array![0.5, 0.25].view())?;
//!     assert_eq!(residuals.equality, array![0., 0.]);
//!     Ok(())
//! })?;
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::scalarized_pareto_front::{Scalarization, ScalarizedProblem};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};

/// Build one normal boundary intersection problem for vector minimization.
///
/// The finite `payoff_table` has shape `(m, m)` for at least two objectives.
/// Row `i` holds all objective values from minimizing objective `i`.
/// Each row has one weight in `beta` between zero and one, inclusive.
/// The weights must sum to one within `1e-12`. The transformation normalizes their sum.
///
/// [`ScalarizedProblem::with_problem`] appends a free coordinate `t`, initially zero,
/// and one nonlinear equality per objective. The scalar objective is `-t`.
/// The front driver retains dominated intersections as local results, flags them
/// with `dominated_by_archive`, and excludes them from its archive.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for invalid table dimensions, entries or
/// weights. Identical payoff rows or overflow in the line give [`DesignOptError::Numerical`].
/// Constraint evaluation checks the number of objectives.
pub fn normal_boundary_intersection_problem(
    payoff_table: ArrayView2<'_, f64>,
    beta: ArrayView1<'_, f64>,
) -> Result<ScalarizedProblem> {
    let m = payoff_table.nrows();
    if m < 2 || payoff_table.ncols() != m || payoff_table.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "payoff_table must be a finite square matrix with at least two rows".into(),
        ));
    }
    if beta.len() != m || beta.iter().any(|w| !(0.0..=1.0).contains(w)) {
        return Err(DesignOptError::InvalidInput(
            "beta must hold one finite weight in [0, 1] per payoff row".into(),
        ));
    }
    let total = beta.sum();
    if (total - 1.0).abs() > 1e-12 {
        return Err(DesignOptError::InvalidInput("beta must sum to one".into()));
    }

    let ideal = payoff_table.fold_axis(Axis(0), f64::INFINITY, |x, y| x.min(*y));
    let phi = (&payoff_table - &ideal).reversed_axes();
    let origin = phi.dot(&(&beta / total));
    let direction = -phi.sum_axis(Axis(1));
    if origin.iter().chain(&direction).any(|x| !x.is_finite()) {
        return Err(DesignOptError::Numerical(
            "The line from payoff_table exceeds f64 range".into(),
        ));
    }
    if direction.iter().all(|&x| x == 0.0) {
        return Err(DesignOptError::Numerical(
            "Identical payoff_table rows give a zero direction".into(),
        ));
    }
    Ok(ScalarizedProblem {
        kind: Scalarization::NormalBoundaryIntersection {
            ideal,
            origin,
            direction,
        },
    })
}

/// Measure the deviations from one point on the line for the given signed step.
pub(crate) fn intersection_residuals(
    objectives: ArrayView1<'_, f64>,
    t: f64,
    ideal: ArrayView1<'_, f64>,
    origin: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
) -> Array1<f64> {
    Array1::from_shape_fn(objectives.len(), |i| {
        (objectives[i] - ideal[i]) - (origin[i] + t * direction[i])
    })
}
