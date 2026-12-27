//! Log barriers, primal-dual equations and first-order evidence for smooth constraints.
//!
//! Slack variables s turn g <= 0 into g + s = 0 with s positive. The barrier
//! subtracts mu times the sum of log distances to finite bounds, including
//! slack bounds. At a stationary point each bound distance times its multiplier
//! equals mu. Under regularity, decreasing mu can approach a first-order
//! stationary point of the original problem.
//!
//! A rounded distance near a bound can spoil its multiplier update.
//! Once feasibility and complementarity pass, the solvers can also test
//! bound multipliers fitted to the current Lagrangian gradient. They check
//! all residuals again before accepting this fit.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{ConstrainedCallbacks, ConstraintResiduals, ModelCalls, ModelDerivatives, ModelPoint};
use crate::PointBounds;
use crate::differentiation::{
    DerivativeControls, HessianControls, HessianDifferences, calculate_solver_hessian,
};
use crate::evaluation::CountedObjective;
use crate::factorization::{BunchKaufmanFactorization, bunch_kaufman};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, SVD};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};

/// Return the symmetric Lagrangian Hessian at a design with the given multipliers.
///
/// Arguments are the design, inequality multipliers and equality multipliers.
/// Rows follow the residual callback order. The matrix must be finite and
/// square with one row per design coordinate, including fixed coordinates.
pub type LagrangianHessian<'a> = dyn FnMut(ArrayView1<'_, f64>, ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> Result<Array2<f64>>
    + 'a;

/// Select a reduction of the logarithmic barrier parameter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MuStrategy {
    /// Use a monotone Fiacco-McCormick reduction.
    #[default]
    Monotone,
    /// Use the complementarity estimate of an affine Mehrotra probe.
    Adaptive,
}

impl MuStrategy {
    /// Both options in declaration order.
    pub const ALL: [Self; 2] = [Self::Monotone, Self::Adaptive];
    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Monotone => "monotone",
            Self::Adaptive => "adaptive",
        }
    }
    /// Parse the shared option name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|strategy| {
            designopt_core::choice_names::choice_name_matches(name, strategy.as_str())
        })
    }
}
designopt_core::assert_choice_names!(MuStrategy);

/// First-order Karush-Kuhn-Tucker (KKT) residuals of the slack formulation.
///
/// The scaled error is the largest of the primal, scaled dual and scaled
/// complementarity residuals. Following Wächter and Biegler (2006), the latter
/// two divisors are the larger of one and the mean absolute multiplier divided
/// by 100. The dual divisor uses all multipliers. Complementarity uses bound
/// multipliers only.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct BarrierKkt {
    /// Largest absolute equality residual including g + s.
    pub primal: f64,
    /// Largest absolute Lagrangian gradient component over free variables and slacks.
    pub dual: f64,
    /// Largest absolute product of bound distance and multiplier.
    pub complementarity: f64,
    /// Scaled error for zero target complementarity.
    pub scaled_error: f64,
    /// Scaled error for the current barrier target.
    pub barrier_error: f64,
}

impl BarrierKkt {
    /// Keep a successful test. Refit only when the dual check alone prevents convergence.
    pub(super) fn verified(
        self,
        tolerance: f64,
        constraint_tolerance: f64,
        complementarity_tolerance: f64,
        refit: impl FnOnce() -> Result<Self>,
    ) -> Option<Self> {
        if self.primal > constraint_tolerance || self.complementarity > complementarity_tolerance {
            return None;
        }
        if self.scaled_error <= tolerance {
            return Some(self);
        }
        let candidate = refit().ok()?;
        candidate
            .meets_tolerances(tolerance, constraint_tolerance, complementarity_tolerance)
            .then_some(candidate)
    }

    pub(super) fn meets_tolerances(
        &self,
        tolerance: f64,
        constraint_tolerance: f64,
        complementarity_tolerance: f64,
    ) -> bool {
        self.scaled_error <= tolerance
            && self.primal <= constraint_tolerance
            && self.complementarity <= complementarity_tolerance
    }
    pub(super) fn fixed(violation: f64) -> Self {
        Self {
            primal: violation,
            dual: 0.,
            complementarity: 0.,
            scaled_error: violation,
            barrier_error: violation,
        }
    }
}

pub(super) fn max_abs(v: &Array1<f64>) -> f64 {
    v.iter().map(|x| x.abs()).fold(0., f64::max)
}

pub(super) fn barrier_kkt(
    residual: &Array1<f64>,
    dual: &Array1<f64>,
    distances: &Array1<f64>,
    y: &Array1<f64>,
    z: &Array1<f64>,
    mu: f64,
) -> Result<BarrierKkt> {
    let products = distances * z;
    if residual
        .iter()
        .chain(dual)
        .chain(&products)
        .chain(y)
        .any(|x| !x.is_finite())
        || distances.iter().chain(z).any(|&v| v < 0.)
    {
        return Err(DesignOptError::Numerical(
            "The KKT residual is unavailable.".into(),
        ));
    }
    let primal = max_abs(residual);
    let stationarity = max_abs(dual);
    let complementarity = max_abs(&products);
    let dual_count = (y.len() + z.len()).max(1) as f64;
    let bound_count = z.len().max(1) as f64;
    let scale_d = y
        .iter()
        .chain(z)
        .map(|v| v.abs() / (100. * dual_count))
        .sum::<f64>()
        .max(1.);
    let scale_c = z
        .iter()
        .map(|v| v.abs() / (100. * bound_count))
        .sum::<f64>()
        .max(1.);
    let error = primal.max(stationarity / scale_d);
    Ok(BarrierKkt {
        primal,
        dual: stationarity,
        complementarity,
        scaled_error: error.max(complementarity / scale_c),
        barrier_error: error.max(max_abs(&(products - mu)) / scale_c),
    })
}

/// Fit nonnegative multipliers to the signed coordinate rows, including slack bounds.
/// A positive slope can balance a lower bound and a negative slope an upper bound.
pub(super) fn refit_bound_kkt(
    residual: &Array1<f64>,
    lagrangian: &Array1<f64>,
    rows: &Array2<f64>,
    distances: &Array1<f64>,
    y: &Array1<f64>,
    mu: f64,
) -> Result<BarrierKkt> {
    let fitted = rows.dot(lagrangian).mapv(|v| v.max(0.));
    let dual = lagrangian - rows.t().dot(&fitted);
    barrier_kkt(residual, &dual, distances, y, &fitted, mu)
}

/// Push off the finite bounds without crossing narrow intervals.
pub(super) fn push_inside(
    point: &Array1<f64>,
    bounds: &PointBounds,
    push: f64,
) -> Result<Array1<f64>> {
    let mut interior = point.clone();
    for (j, x) in interior.iter_mut().enumerate() {
        let (lower, upper) = (bounds.lower()[j], bounds.upper()[j]);
        if lower == upper {
            continue;
        }
        let margin = push * (upper - lower);
        let lo = if lower.is_finite() {
            (lower + margin.min(push * lower.abs().max(1.))).max(lower.next_up())
        } else {
            lower
        };
        let hi = if upper.is_finite() {
            (upper - margin.min(push * upper.abs().max(1.))).min(upper.next_down())
        } else {
            upper
        };
        if lo > hi || lo == f64::INFINITY || hi == f64::NEG_INFINITY {
            return Err(DesignOptError::Numerical(
                "A free coordinate has no representable interior start.".into(),
            ));
        }
        *x = x.clamp(lo, hi);
    }
    Ok(interior)
}

/// Form D and b so D times the primal vector minus b gives all finite bound distances.
pub(super) fn bound_rows(
    bounds: &PointBounds,
    free: &[usize],
    nonnegative: usize,
) -> (Array2<f64>, Array1<f64>) {
    let n = free.len();
    let mut faces = Vec::new();
    for (column, &j) in free.iter().enumerate() {
        if bounds.lower()[j].is_finite() {
            faces.push((column, 1., bounds.lower()[j]));
        }
    }
    faces.extend((n..n + nonnegative).map(|j| (j, 1., 0.)));
    for (column, &j) in free.iter().enumerate() {
        if bounds.upper()[j].is_finite() {
            faces.push((column, -1., -bounds.upper()[j]));
        }
    }
    let mut rows = Array2::zeros((faces.len(), n + nonnegative));
    let mut rhs = Array1::zeros(faces.len());
    for (i, (j, sign, b)) in faces.into_iter().enumerate() {
        rows[(i, j)] = sign;
        rhs[i] = b;
    }
    (rows, rhs)
}

/// Only finite inequalities contribute slacks, bound multipliers and barrier terms.
/// The physical model keeps the original row order, including inactive inequalities.
pub(super) struct SlackRows {
    indices: Vec<usize>,
    physical_count: usize,
}

impl SlackRows {
    pub(super) fn new(values: &ConstraintResiduals) -> Self {
        Self {
            indices: values
                .inequality
                .iter()
                .enumerate()
                .filter_map(|(i, v)| v.is_finite().then_some(i))
                .collect(),
            physical_count: values.inequality.len(),
        }
    }

    pub(super) fn initial_slacks(&self, values: &ConstraintResiduals, push: f64) -> Array1<f64> {
        Array1::from_iter(
            self.indices
                .iter()
                .map(|&i| (-values.inequality[i]).max(push)),
        )
    }

    pub(super) fn residual(
        &self,
        values: &ConstraintResiduals,
        primal: &Array1<f64>,
        n: usize,
    ) -> Result<Array1<f64>> {
        // A newly finite row has no slack in this system. A newly inactive row
        // has no finite residual. Neither can use the current linearization.
        let finite = values
            .inequality
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.is_finite().then_some(i));
        if !self.indices.iter().copied().eq(finite) {
            return Err(DesignOptError::Numerical(
                "The set of finite inequality rows changed during the barrier solve.".into(),
            ));
        }
        let slack_rows = self
            .indices
            .iter()
            .enumerate()
            .map(|(k, &i)| values.inequality[i] + primal[n + k]);
        Ok(Array1::from_iter(
            slack_rows.chain(values.equality.iter().copied()),
        ))
    }

    pub(super) fn jacobian(&self, derivatives: &ModelDerivatives, free: &[usize]) -> Array2<f64> {
        let m = self.indices.len();
        let mut jacobian = Array2::zeros((m + derivatives.equality.nrows(), free.len() + m));
        for (i, mut row) in jacobian.rows_mut().into_iter().enumerate() {
            let source = if i < m {
                row[free.len() + i] = 1.;
                derivatives.inequality.row(self.indices[i])
            } else {
                derivatives.equality.row(i - m)
            };
            for (k, &j) in free.iter().enumerate() {
                row[k] = source[j];
            }
        }
        jacobian
    }

    /// Restore zero multipliers for inactive inequalities ahead of the equality block.
    pub(super) fn expand(&self, y: &Array1<f64>) -> Array1<f64> {
        let (inequality, equality) = y.view().split_at(Axis(0), self.indices.len());
        let mut full = Array1::zeros(self.physical_count + equality.len());
        for (&i, &v) in self.indices.iter().zip(inequality) {
            full[i] = v;
        }
        full.slice_axis_mut(Axis(0), Slice::from(self.physical_count..))
            .assign(&equality);
        full
    }
}

pub(super) fn barrier_fraction(mu: f64) -> f64 {
    (1. - mu).clamp(0.99, 1_f64.next_down())
}

pub(super) fn fraction_to_boundary(
    values: &Array1<f64>,
    change: &Array1<f64>,
    tau: f64,
) -> Result<f64> {
    if change.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "The fraction-to-boundary direction is not finite.".into(),
        ));
    }
    let mut step = 1_f64;
    for (&v, &d) in values.iter().zip(change) {
        if d < 0. {
            step = step.min(-tau * v / d);
        }
    }
    // Only the affine probe (tau = 1) may reach the boundary.
    let reaches = |alpha: f64| {
        values
            .iter()
            .zip(change)
            .any(|(&v, &d)| v + alpha * d <= 0.)
    };
    if tau < 1. && reaches(step) {
        step = step.next_down().max(0.);
        if reaches(step) {
            step *= 0.5;
        }
    }
    Ok(step)
}

pub(super) struct KktFactors {
    pub(super) factors: BunchKaufmanFactorization,
    pub(super) corrections: Vec<(f64, f64)>,
}

/// Require the inertia of independent rows and a positive reduced Hessian.
pub(super) fn factor_kkt(
    curvature: &Array2<f64>,
    jacobian: &Array2<f64>,
    mu: f64,
) -> Result<KktFactors> {
    let (m, n) = jacobian.dim();
    if jacobian.iter().chain(curvature).any(|x| !x.is_finite()) {
        return Err(DesignOptError::Numerical(
            "The Newton matrix is not finite.".into(),
        ));
    }
    // Inertia counts only exact zero pivots. A rank test also detects near-dependence.
    let deficient = if m == 0 {
        false
    } else if m > n {
        true
    } else {
        let matrix = DMatrix::from_fn(m, n, |i, j| jacobian[(i, j)]);
        let svd = SVD::try_new_unordered(matrix, false, false, f64::EPSILON, 10000)
            .ok_or_else(|| DesignOptError::Numerical("Jacobian rank is unavailable.".into()))?;
        let threshold = svd.singular_values.max() * n as f64 * f64::EPSILON;
        if !threshold.is_finite() || svd.singular_values.iter().any(|v| !v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "Jacobian rank is unavailable.".into(),
            ));
        }
        svd.singular_values.iter().any(|&v| v <= threshold)
    };
    let dual_shift = 1e-8 * mu.max(1e-8).powf(0.25);
    let mut delta_c = if deficient { dual_shift } else { 0. };
    let mut delta_w = 0.;
    let mut corrections = Vec::new();
    let mut matrix = Array2::zeros((n + m, n + m));
    for ((i, j), &v) in curvature.indexed_iter() {
        matrix[(i, j)] = v;
    }
    for ((i, j), &v) in jacobian.indexed_iter() {
        matrix[(n + i, j)] = v;
        matrix[(j, n + i)] = v;
    }
    for _ in 0..32 {
        for j in 0..n {
            matrix[(j, j)] = curvature[(j, j)] + delta_w;
        }
        for i in n..n + m {
            matrix[(i, i)] = -delta_c;
        }
        if delta_w > 0. || delta_c > 0. {
            corrections.push((delta_w, delta_c));
        }
        let factors = bunch_kaufman(matrix.view())?;
        if factors.inertia() == (n, m, 0) {
            return Ok(KktFactors {
                factors,
                corrections,
            });
        }
        if delta_c == 0. && m > 0 && factors.inertia().2 > 0 {
            delta_c = dual_shift;
        }
        delta_w = if delta_w > 0. { 10. * delta_w } else { 1e-4 };
    }
    Err(DesignOptError::Numerical(
        "Could not obtain the required Newton matrix inertia.".into(),
    ))
}

pub(super) fn reduce_mu(mu: f64, floor: f64, probe: Option<f64>) -> f64 {
    let target = match probe {
        Some(estimate) => (0.8 * mu).min(estimate),
        None if mu >= 0.04 => 0.2 * mu,
        None => mu.powf(1.5),
    };
    mu.min(floor.max(target))
}

pub(super) fn mehrotra_probe(
    distances: &Array1<f64>,
    z: &Array1<f64>,
    distance_step: &Array1<f64>,
    z_step: &Array1<f64>,
) -> Result<f64> {
    let alpha = fraction_to_boundary(distances, distance_step, 1.)?;
    let beta = fraction_to_boundary(z, z_step, 1.)?;
    let gap = distances.dot(z) / z.len() as f64;
    let affine_gap =
        (distances + &(distance_step * alpha)).dot(&(z + &(z_step * beta))) / z.len() as f64;
    if !gap.is_finite() || !affine_gap.is_finite() {
        return Err(DesignOptError::Numerical(
            "The affine complementarity estimate is unavailable.".into(),
        ));
    }
    let ratio = if gap > 0. {
        (affine_gap / gap).clamp(0., 1.)
    } else {
        0.
    };
    Ok(ratio.powi(3) * gap)
}

/// Differentiate the Lagrangian at fixed multipliers in the original coordinates.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep the model, sweep and restoration choice explicit."
)]
pub(super) fn lagrangian_hessian(
    calls: &mut ModelCalls<'_, '_>,
    value: &ModelPoint,
    bounds: &PointBounds,
    multipliers: &Array1<f64>,
    derivative: DerivativeControls<'_>,
    two_probe: bool,
    callbacks: &mut ConstrainedCallbacks<'_>,
    include_objective: bool,
) -> Result<Option<Array2<f64>>> {
    let (inequality, equality) = multipliers
        .view()
        .split_at(Axis(0), value.residuals.inequality.len());
    let matrix = if let Some(provider) = callbacks.lagrangian_hessian.as_deref_mut() {
        *calls.counts.analytic_hessian.get_or_insert(0) += 1;
        let mut matrix = provider(value.point.view(), inequality, equality)?;
        if !include_objective {
            *calls.counts.analytic_hessian.get_or_insert(0) += 1;
            let objective = provider(
                value.point.view(),
                Array1::zeros(inequality.len()).view(),
                Array1::zeros(equality.len()).view(),
            )?;
            if objective.dim() != matrix.dim() {
                return Err(DesignOptError::Evaluation(
                    "lagrangian_hessian returned inconsistent shapes.".into(),
                ));
            }
            matrix -= &objective;
            calls.counts.hessian += 1;
        }
        let n = value.point.len();
        if matrix.dim() != (n, n) || matrix.iter().any(|v| !v.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "lagrangian_hessian must be finite and square in design space.".into(),
            ));
        }
        let scale = matrix.iter().map(|v| v.abs()).fold(0., f64::max);
        if matrix
            .indexed_iter()
            .any(|((i, j), v)| (v - matrix[(j, i)]).abs() > 1e-8 * scale)
        {
            return Err(DesignOptError::Evaluation(
                "lagrangian_hessian must be symmetric.".into(),
            ));
        }
        0.5 * &matrix + 0.5 * &matrix.t()
    } else {
        let shared = calls.ledger.clone();
        let row_batches = calls.accepts_row_batches();
        let mut differences = |points: ArrayView2<'_, f64>| -> Result<Option<Array1<f64>>> {
            // Subtract at the source before applying potentially large multipliers.
            let mut deltas = if include_objective {
                let Some(values) = calls.objective_batch(points)? else {
                    return Ok(None);
                };
                values - value.objective
            } else {
                Array1::zeros(points.nrows())
            };
            if multipliers.iter().any(|&v| v != 0.) {
                let Some(rows) = calls.constraint_batch(points)? else {
                    return Ok(None);
                };
                for (delta, row) in deltas.iter_mut().zip(rows) {
                    let mut change = row.inequality;
                    for (probe, &base) in change.iter_mut().zip(&value.residuals.inequality) {
                        if base == f64::NEG_INFINITY && *probe == f64::NEG_INFINITY {
                            *probe = 0.;
                        } else if probe.is_finite() && base.is_finite() {
                            *probe -= base;
                        } else {
                            return Ok(None);
                        }
                    }
                    *delta += change.dot(&inequality);
                    *delta += (&row.equality - &value.residuals.equality).dot(&equality);
                }
            }
            Ok(deltas.iter().all(|v| v.is_finite()).then_some(deltas))
        };
        let mut counted =
            CountedObjective::transformed(&mut differences, shared, None, row_batches);
        let controls = HessianControls {
            derivative,
            differences: if two_probe {
                HessianDifferences::ObjectiveTwoProbe
            } else {
                HessianDifferences::ObjectiveFourProbe
            },
        };
        let Some(sweep) = calculate_solver_hessian(
            &mut counted,
            &value.point,
            0.,
            None,
            bounds,
            &controls,
            &mut None,
            &mut None,
        )?
        else {
            return Ok(None);
        };
        sweep.value
    };
    calls.counts.hessian += 1;
    Ok(Some(matrix))
}
