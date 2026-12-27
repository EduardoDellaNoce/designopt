//! The floating-point relaxation proposes a tangent point.
//!
//! Each signed function receives its own quadratic correction. Analytic providers
//! can probe the original functions through the counted contexts of the local
//! solver. These probes bypass the shifts so a large correction cannot hide a
//! small original value by cancellation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::constrained::{
    ConstrainedCallbacks, ConstraintCallback, ConstraintJacobians, ConstraintResiduals,
    ConstraintTolerances, ContextConstraintJacobian, NonlinearConstraints, sqp_multiplier_seeds,
};
use crate::nonlinear_branch_and_bound::solve_relaxation;
use crate::workflow::{PointProblem, PointSolver};
use crate::{EvaluationLedger, LocalRunRecord, Objective, ObjectiveGradient, PointBounds};

pub(super) fn signed_tolerances(source: &ConstraintTolerances) -> ConstraintTolerances {
    ConstraintTolerances {
        inequality: Array1::from_iter(
            source
                .inequality
                .iter()
                .chain(&source.equality)
                .chain(&source.equality)
                .copied(),
        ),
        equality: Array1::zeros(0),
    }
}

/// A signed equality multiplier m weights h as max(m, 0) h + max(-m, 0) (-h).
/// Check the original row counts first. Only the relaxation uses the split seeds.
fn signed_solver(
    solver: &PointSolver,
    source: &ConstraintTolerances,
) -> Result<Option<PointSolver>> {
    let PointSolver::Sqp(options) = solver else {
        return Ok(None);
    };
    if source.equality.is_empty()
        || (options.initial_inequality_multipliers.is_none()
            && options.initial_equality_multipliers.is_none())
    {
        return Ok(None);
    }
    let (inequality, equality) = sqp_multiplier_seeds(options, source)?;
    let mut signed = options.clone();
    signed.initial_inequality_multipliers = Some(Array1::from_iter(
        inequality
            .into_iter()
            .chain(equality.iter().map(|&m| m.max(0.)))
            .chain(equality.iter().map(|&m| (-m).max(0.))),
    ));
    signed.initial_equality_multipliers = None;
    Ok(Some(PointSolver::Sqp(signed)))
}

pub(super) fn signed_residuals(source: &ConstraintResiduals) -> ConstraintResiduals {
    ConstraintResiduals {
        inequality: Array1::from_iter(
            source
                .inequality
                .iter()
                .chain(&source.equality)
                .copied()
                .chain(source.equality.iter().map(|v| -v)),
        ),
        equality: Array1::zeros(0),
    }
}

pub(super) fn signed_jacobians(g: &Array2<f64>, h: &Array2<f64>) -> ConstraintJacobians {
    let (ni, ne) = (g.nrows(), h.nrows());
    ConstraintJacobians {
        inequality: Array2::from_shape_fn((ni + 2 * ne, g.ncols()), |(i, j)| {
            if i < ni {
                g[(i, j)]
            } else if i < ni + ne {
                h[(i - ni, j)]
            } else {
                -h[(i - ni - ne, j)]
            }
        }),
        equality: Array2::zeros((0, g.ncols())),
    }
}

/// Geometry of the full node, including directions too narrow for local stencils.
struct Shift<'a> {
    bounds: &'a PointBounds,
    alpha: &'a Array1<f64>,
    probing: Cell<bool>,
}

impl Shift<'_> {
    fn product(&self, point: ArrayView1<'_, f64>) -> f64 {
        point
            .iter()
            .enumerate()
            .map(|(i, &x)| (x - self.bounds.lower()[i]) * (x - self.bounds.upper()[i]))
            .sum()
    }

    fn objective(&self, point: ArrayView1<'_, f64>, value: f64) -> f64 {
        if self.probing.get() || self.alpha[0] == 0.0 {
            return value;
        }
        value + self.alpha[0] * self.product(point)
    }

    fn constraints(
        &self,
        point: ArrayView1<'_, f64>,
        rows: &ConstraintResiduals,
    ) -> ConstraintResiduals {
        let mut signed = signed_residuals(rows);
        if !self.probing.get() && self.alpha.iter().skip(1).any(|&a| a > 0.0) {
            let product = self.product(point);
            for (v, &a) in signed.inequality.iter_mut().zip(self.alpha.iter().skip(1)) {
                if a > 0.0 {
                    *v += a * product;
                }
            }
        }
        signed
    }

    fn correct_gradient(
        &self,
        point: ArrayView1<'_, f64>,
        mut row: ndarray::ArrayViewMut1<'_, f64>,
        alpha: f64,
    ) {
        if alpha == 0.0 {
            return;
        }
        for (i, (v, &x)) in row.iter_mut().zip(point).enumerate() {
            *v += alpha * ((x - self.bounds.lower()[i]) + (x - self.bounds.upper()[i]));
        }
    }
}

struct RelaxedObjective<'a> {
    source: &'a mut dyn Objective,
    shift: &'a Shift<'a>,
}

impl Objective for RelaxedObjective<'_> {
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        Ok(self.shift.objective(point, self.source.evaluate(point)?))
    }

    fn accepts_row_batches(&self) -> bool {
        self.source.accepts_row_batches()
    }

    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        let mut values = self.source.evaluate_rows(points)?;
        for (value, point) in values.iter_mut().zip(points.rows()) {
            *value = self.shift.objective(point, *value);
        }
        Ok(values)
    }
}

struct RelaxedConstraints<'a, 'c> {
    source: &'a mut NonlinearConstraints<'c>,
    shift: &'a Shift<'a>,
}

impl ConstraintCallback for RelaxedConstraints<'_, '_> {
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
        Ok(self.shift.constraints(point, &self.source.evaluate(point)?))
    }

    fn accepts_row_batches(&self) -> bool {
        self.source.accepts_row_batches()
    }

    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Vec<ConstraintResiduals>> {
        let rows = self.source.evaluate_rows(points)?;
        Ok(rows
            .iter()
            .zip(points.rows())
            .map(|(row, point)| self.shift.constraints(point, row))
            .collect())
    }
}

/// Solve on the probe box. Only nonlinear rows need signed transformations.
pub(super) fn solve_shifted(
    node: &mut PointProblem<'_, '_>,
    probes: &PointBounds,
    alpha: &Array1<f64>,
    solver: &PointSolver,
    callbacks: &mut ConstrainedCallbacks<'_>,
    ledger: &EvaluationLedger,
) -> Result<LocalRunRecord> {
    let shift = Shift {
        bounds: &node.bounds,
        alpha,
        probing: Cell::new(false),
    };
    let mut objective = RelaxedObjective {
        source: node.objective,
        shift: &shift,
    };
    let has_gradient = callbacks.gradient.is_some();
    let mut gradient =
        ObjectiveGradient::new(|counted: &mut dyn Objective, x: ArrayView1<'_, f64>| {
            shift.probing.set(true);
            let value = callbacks
                .gradient
                .as_mut()
                .expect("analytic gradient")
                .evaluate_with_objective(counted, x);
            shift.probing.set(false);
            let mut values = value?;
            shift.correct_gradient(x, values.view_mut(), alpha[0]);
            Ok(values)
        });
    let mut providers = ConstrainedCallbacks::default();
    if has_gradient {
        providers.gradient = Some(&mut gradient);
    }
    if alpha.len() == 1 {
        let mut problem =
            PointProblem::new(&mut objective, probes.clone(), node.initial_design.row(0));
        problem.constraints = node.constraints.as_deref_mut();
        if let Some(jacobian) = callbacks.jacobian.as_mut() {
            providers.jacobian = Some(&mut **jacobian);
        }
        return solve_relaxation(&mut problem, solver, &mut providers, ledger);
    }

    let source = node
        .constraints
        .as_deref_mut()
        .expect("nonlinear shifts require residuals");
    let (ni, ne) = (
        source.tolerances.inequality.len(),
        source.tolerances.equality.len(),
    );
    let limits = signed_tolerances(&source.tolerances);
    let signed = signed_solver(solver, &source.tolerances)?;
    let policy = source.nonfinite_policy;
    let mut rows = RelaxedConstraints {
        source,
        shift: &shift,
    };
    let mut constraints = NonlinearConstraints::new(&mut rows, limits)?;
    constraints.nonfinite_policy = policy;
    let has_jacobian = callbacks.jacobian.is_some();
    let mut jacobian = ContextConstraintJacobian::new(
        |counted: &mut dyn ConstraintCallback, x: ArrayView1<'_, f64>| {
            // During a probe the signed rows hold raw g, h and -h. Restore the
            // original grouping before returning them to the Jacobian provider.
            let mut raw = |point: ArrayView1<'_, f64>| {
                let signed = counted.evaluate(point)?;
                Ok(ConstraintResiduals {
                    inequality: Array1::from_iter(signed.inequality.iter().take(ni).copied()),
                    equality: Array1::from_iter(
                        signed.inequality.iter().skip(ni).take(ne).copied(),
                    ),
                })
            };
            shift.probing.set(true);
            let result = callbacks
                .jacobian
                .as_mut()
                .expect("analytic Jacobian")
                .evaluate_with_constraints(&mut raw, x);
            shift.probing.set(false);
            let derivatives = result?;
            if derivatives.inequality.dim() != (ni, x.len())
                || derivatives.equality.dim() != (ne, x.len())
            {
                return Err(DesignOptError::Evaluation("jacobian must return one row per original residual and one column per variable".into()));
            }
            let mut signed = signed_jacobians(&derivatives.inequality, &derivatives.equality);
            for (i, row) in signed.inequality.outer_iter_mut().enumerate() {
                shift.correct_gradient(x, row, alpha[i + 1]);
            }
            Ok(signed)
        },
    );
    if has_jacobian {
        providers.jacobian = Some(&mut jacobian);
    }
    let mut problem = PointProblem::new(&mut objective, probes.clone(), node.initial_design.row(0));
    problem.constraints = Some(&mut constraints);
    solve_relaxation(
        &mut problem,
        signed.as_ref().unwrap_or(solver),
        &mut providers,
        ledger,
    )
}
