//! Active-set methods for dense linear least squares with bounds.
//!
//! Both methods minimize half the squared norm of the residual `r = A x - b`.
//! Lawson and Hanson's nonnegative least squares (NNLS) holds active coordinates at zero.
//! Stark and Parker's bounded-variable least squares (BVLS) also permits nonzero lower
//! bounds and upper bounds. Equal bounds fix a variable, which never enters a sign test.
//!
//! Start at zero clipped to the box. Fit the free coordinates first. The negative
//! gradient `w = -Aᵀ r` then vanishes on the free set in exact arithmetic. At a lower
//! bound, positive `w` indicates that increasing the coordinate decreases the cost.
//! At an upper bound the signs reverse. Release the variable with the largest violation.
//!
//! A column-pivoted QR factorization splits the free columns into an orthogonal basis
//! and a triangular factor. Incremental condition estimation tests whether each
//! new column is independent. It tracks the smallest and largest singular values
//! of the growing triangular block. The test stops when their ratio falls below
//! machine precision times the larger free matrix dimension.
//! Solve for the shortest free step that minimizes the new
//! residual norm. If the step crosses a bound, move only to the first bound along
//! the segment. Hold all variables that hit a bound and refit the remaining free set.
//!
//! Feasibility and the gradient tests give the Karush-Kuhn-Tucker (KKT) conditions.
//! They suffice for a minimum because the cost and box are convex. The check uses
//! the original coefficients. Scaling changes the meaning of the absolute tolerance.
//! Poor conditioning limits attainable accuracy. Dependent columns can make the
//! minimizer nonunique.
//!
//! ```
//! use designopt_point::linear_least_squares::{
//!     LinearLeastSquaresOptions, bounded_least_squares, nonnegative_least_squares,
//! };
//! use ndarray::array;
//!
//! let a = array![[1., 1.], [1., 0.]];
//! let b = array![5., 4.];
//! let options = LinearLeastSquaresOptions::default();
//! let fit = nonnegative_least_squares(a.view(), b.view(), &options, None)?;
//! assert!(fit.success && (fit.point[1] - 1.).abs() < 1e-12);
//! let bounded = bounded_least_squares(
//!     a.view(), b.view(), array![0., 0.].view(), array![2., f64::INFINITY].view(),
//!     &options, None,
//! )?;
//! assert!(bounded.kkt_satisfied && (bounded.point[1] - 3.).abs() < 1e-12);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{collections::VecDeque, time::Instant};

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector, Matrix2};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::results::retain_record;
use crate::{
    EvaluationCounts, ObservationWitness, OptimizationStatus, PointBounds, QualificationEvidence,
    qualify_result,
};

/// Dense linear residuals with one closed interval per variable.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LinearLeastSquares {
    matrix: Array2<f64>,
    rhs: Array1<f64>,
    bounds: PointBounds,
}

impl LinearLeastSquares {
    /// Own the finite coefficient matrix, target and bounds.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for an empty matrix, nonfinite coefficients,
    /// mismatched row and target counts, or a column count different from the box dimension.
    pub fn new(matrix: Array2<f64>, rhs: Array1<f64>, bounds: PointBounds) -> Result<Self> {
        if matrix.nrows() == 0 || matrix.ncols() != bounds.dimension() {
            return Err(DesignOptError::InvalidInput(
                "matrix must have at least one row and one column per bound.".into(),
            ));
        }
        if rhs.len() != matrix.nrows() {
            return Err(DesignOptError::InvalidInput(
                "rhs must have one value per matrix row.".into(),
            ));
        }
        if matrix.iter().chain(&rhs).any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "matrix and rhs must be finite.".into(),
            ));
        }
        Ok(Self {
            matrix,
            rhs,
            bounds,
        })
    }

    /// Coefficient matrix A with one row per residual and one column per variable.
    pub fn matrix(&self) -> &Array2<f64> {
        &self.matrix
    }

    /// Target vector b with one entry per row.
    pub fn rhs(&self) -> &Array1<f64> {
        &self.rhs
    }

    /// Closed intervals in column order.
    pub fn bounds(&self) -> &PointBounds {
        &self.bounds
    }

    /// Return half the squared residual norm per design row. The cost can overflow.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for nonfinite coordinates or a wrong design width.
    pub fn objective(&self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        if points.ncols() != self.matrix.ncols() || points.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "points must contain finite designs with one coordinate per matrix column.".into(),
            ));
        }
        Ok(points.map_axis(ndarray::Axis(1), |x| {
            cost(&(self.matrix.dot(&x) - &self.rhs))
        }))
    }
}

/// Iteration controls and evidence tolerance for both active-set methods.
#[derive(Clone, Debug)]
pub struct LinearLeastSquaresOptions {
    /// Maximum number of free-set solves. Zero checks the starting point only. Default 1000.
    pub max_iterations: usize,
    /// Finite nonnegative absolute KKT tolerance in gradient units. Default `1e-10`.
    pub tolerance: f64,
    /// Positive iteration spacing. Also keep the first and newest subject to the limit. Default 1.
    pub history_stride: usize,
    /// Maximum retained records. Zero disables history. Default `None` imposes no limit.
    pub history_limit: Option<usize>,
}

impl Default for LinearLeastSquaresOptions {
    fn default() -> Self {
        Self {
            max_iterations: 1000,
            tolerance: 1e-10,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl LinearLeastSquaresOptions {
    /// Check the option domains.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for a negative or nonfinite tolerance or zero stride.
    pub fn validate(&self) -> Result<()> {
        if !self.tolerance.is_finite() || self.tolerance < 0. {
            return Err(DesignOptError::InvalidInput(
                "tolerance must be finite and nonnegative.".into(),
            ));
        }
        if self.history_stride == 0 {
            return Err(DesignOptError::InvalidInput(
                "history_stride must be positive.".into(),
            ));
        }
        Ok(())
    }
}

/// One free-set solve and the feasible step toward its solution.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LinearLeastSquaresIteration {
    /// One-based completed step number.
    pub iteration: usize,
    /// Feasible design after this step.
    pub point: Array1<f64>,
    /// Half the squared residual norm at this design.
    pub objective_value: f64,
    /// Zero-based index of the released variable. Absent for a refit.
    pub entering_variable: Option<usize>,
    /// First new bound contact. Ties use the lowest index. Absent without a contact.
    pub blocking_variable: Option<usize>,
    /// Fraction of the free step taken, from zero to one.
    pub step_fraction: f64,
    /// Largest gradient violation at the new point. See [`LinearLeastSquaresResult::kkt_violation`].
    pub kkt_violation: f64,
    /// Cumulative work through this step.
    pub counts: EvaluationCounts,
    /// Seconds since the solver started.
    pub elapsed_seconds: f64,
}

/// Observe each completed step, even without history. True requests a stop before success tests.
pub type LinearLeastSquaresProgressCallback<'a> =
    dyn FnMut(&LinearLeastSquaresIteration) -> bool + 'a;

/// Fit of the original coefficients with the gradient evidence at the returned point.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LinearLeastSquaresResult {
    /// Coefficients and bounds of this fit.
    pub model: LinearLeastSquares,
    /// Zero clipped to the box.
    pub initial_point: Array1<f64>,
    /// Cost of the initial point.
    pub initial_objective_value: f64,
    /// Last checked design. A failed trial leaves this point unchanged.
    pub point: Array1<f64>,
    /// Half the squared residual norm. It can overflow at the initial point.
    pub objective_value: f64,
    /// Original `A x - b` at the returned design. Initial overflow can give nonfinite values.
    pub final_residuals: Array1<f64>,
    /// Maximum of zero, w at lower bounds, -w at upper bounds and |w| on free variables.
    /// Fixed variables are excluded. Absent for a nonfinite cost or tested gradient.
    pub kkt_violation: Option<f64>,
    /// The point is feasible and passes the KKT tolerance. A callback can still stop the run.
    pub kkt_satisfied: bool,
    /// Status after checking the returned point.
    pub status: OptimizationStatus,
    /// Termination of the active-set loop.
    pub solver_status: OptimizationStatus,
    /// True only for [`OptimizationStatus::Optimal`] with a passing KKT check.
    pub success: bool,
    /// Bound check of the returned design.
    pub feasible: Option<bool>,
    /// Explanation of the stopping evidence.
    pub message: String,
    /// Completed steps before history thinning.
    pub n_iterations: usize,
    /// Gradient checks include the initial point. Subproblems count attempted free-set solves.
    /// Direct matrix operations cost no callback rows.
    pub counts: EvaluationCounts,
    /// Seconds for the complete run, including callbacks.
    pub elapsed_seconds: f64,
    /// Retained steps in order.
    pub history: Vec<LinearLeastSquaresIteration>,
}

/// Fit `A x` to `b` with nonnegative variables by the Lawson-Hanson method.
///
/// The matrix has one row per residual and one column per variable. The target has
/// one entry per row. The [module](crate::linear_least_squares) explains the certificate.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for invalid coefficients or options.
pub fn nonnegative_least_squares(
    matrix: ArrayView2<'_, f64>,
    rhs: ArrayView1<'_, f64>,
    options: &LinearLeastSquaresOptions,
    progress: Option<&mut LinearLeastSquaresProgressCallback<'_>>,
) -> Result<LinearLeastSquaresResult> {
    let n = matrix.ncols();
    let bounds = PointBounds::new(Array1::zeros(n), Array1::from_elem(n, f64::INFINITY))?;
    solve(
        LinearLeastSquares::new(matrix.to_owned(), rhs.to_owned(), bounds)?,
        options,
        progress,
    )
}

/// Fit `A x` to `b` inside a box by the Stark-Parker method.
///
/// Inputs follow [`nonnegative_least_squares`]. Supply one lower and upper endpoint per
/// column. Endpoints allow outward infinities. Equal endpoints fix the coordinate.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for invalid coefficients, bounds or options.
pub fn bounded_least_squares(
    matrix: ArrayView2<'_, f64>,
    rhs: ArrayView1<'_, f64>,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    options: &LinearLeastSquaresOptions,
    progress: Option<&mut LinearLeastSquaresProgressCallback<'_>>,
) -> Result<LinearLeastSquaresResult> {
    let bounds = PointBounds::new(lower.to_owned(), upper.to_owned())?;
    solve(
        LinearLeastSquares::new(matrix.to_owned(), rhs.to_owned(), bounds)?,
        options,
        progress,
    )
}

/// Halve one factor before multiplying so an intermediate square need not overflow.
fn cost(residuals: &Array1<f64>) -> f64 {
    residuals.iter().map(|&r| (0.5 * r) * r).sum()
}

struct Fit {
    residuals: Array1<f64>,
    cost: f64,
    violation: Option<f64>,
    release: Option<(usize, f64)>,
}

/// Use the original coefficients for both the reported objective and the gradient test.
fn check_fit(model: &LinearLeastSquares, point: &Array1<f64>) -> Fit {
    let residuals = model.matrix.dot(point) - &model.rhs;
    let cost = cost(&residuals);
    let w = -model.matrix.t().dot(&residuals);
    let mut violation = 0.0_f64;
    let mut release = None;
    for (j, &value) in point.iter().enumerate() {
        let lower = model.bounds.lower()[j];
        let upper = model.bounds.upper()[j];
        if lower == upper {
            continue;
        }
        if !w[j].is_finite() {
            return Fit {
                residuals,
                cost,
                violation: None,
                release: None,
            };
        }
        let signed = if value == lower {
            w[j]
        } else if value == upper {
            -w[j]
        } else {
            violation = violation.max(w[j].abs());
            continue;
        };
        // A strict comparison leaves the first variable in place on ties.
        if signed > release.map_or(0.0, |(_, largest)| largest) {
            release = Some((j, signed));
        }
        violation = violation.max(signed);
    }
    Fit {
        residuals,
        cost,
        violation: cost.is_finite().then_some(violation),
        release,
    }
}

/// Estimate the rank of the pivoted triangular factor, as in the GELSY least-squares method.
///
/// Extend each approximate left singular vector in the plane of the old vector and
/// the new coordinate. In this plane the growing block reduces to a two-by-two matrix.
/// The first vector tracks the largest singular value and the second tracks the smallest.
fn estimated_rank(r: &DMatrix<f64>, cutoff: f64) -> Option<usize> {
    let mut values = [r[(0, 0)]; 2];
    let mut vectors = [vec![1.0], vec![1.0]];
    for j in 1..r.nrows() {
        let diagonal = r[(j, j)];
        for index in 0..2 {
            let vector = &mut vectors[index];
            let projection = (0..j).map(|i| vector[i] * r[(i, j)]).sum();
            let block = Matrix2::new(values[index], projection, 0.0, diagonal);
            let factor = block.svd(true, false);
            let largest = factor.singular_values[0];
            if !largest.is_finite() || largest <= 0.0 {
                return None;
            }
            // The product of the singular values equals the absolute determinant.
            // This avoids cancellation when the smaller value is close to zero.
            values[index] = if index == 0 {
                largest
            } else {
                values[index] * diagonal / largest
            };
            let left = factor.u?;
            for entry in vector.iter_mut() {
                *entry *= left[(0, index)];
            }
            vector.push(left[(1, index)]);
        }
        if values[1] < cutoff * values[0] {
            return Some(j);
        }
    }
    Some(r.nrows())
}

/// Find the shortest step that minimizes the norm of the new residual on the free columns.
/// A common scale protects the squared column norms in the QR factorization.
fn free_step(
    matrix: &Array2<f64>,
    residuals: &Array1<f64>,
    free: &[usize],
) -> Option<DVector<f64>> {
    let m = matrix.nrows();
    let n = free.len();
    let mut columns = DMatrix::from_fn(m, n, |i, j| matrix[(i, free[j])]);
    let scale = columns.amax();
    if scale == 0.0 {
        return Some(DVector::zeros(n));
    }
    columns /= scale;
    let qr = columns.col_piv_qr();
    let mut target = DVector::from_iterator(m, residuals.iter().map(|&r| -r));
    qr.q_tr_mul(&mut target);
    let r = qr.r();
    if !r.iter().chain(target.iter()).all(|x| x.is_finite()) {
        return None;
    }

    let rank = estimated_rank(&r, f64::EPSILON * m.max(n) as f64)?;
    let rhs = target.rows(0, rank);
    let mut step = if rank == n {
        r.solve_upper_triangular(&rhs)?
    } else {
        // With dependent columns, the shortest solution belongs to the row space.
        // Write the independent rows as R = Tᵀ Zᵀ. Solve Tᵀ y = rhs and return Z y.
        let (z, t) = r.rows(0, rank).transpose().qr().unpack();
        z * t.transpose().solve_lower_triangular(&rhs)?
    };
    qr.p().inv_permute_rows(&mut step);
    step /= scale;
    step.iter().all(|x| x.is_finite()).then_some(step)
}

/// Move along the segment until its first bound contact. Place tied hits exactly on their bounds.
fn bounded_step(
    bounds: &PointBounds,
    point: &Array1<f64>,
    free: &[usize],
    step: &DVector<f64>,
) -> Option<(Array1<f64>, f64, Option<usize>)> {
    let lower = bounds.lower();
    let upper = bounds.upper();
    let mut fraction = 1.0_f64;
    let mut ratios = Vec::with_capacity(free.len());
    for (&j, &delta) in free.iter().zip(step.iter()) {
        let face = if delta < 0.0 { lower[j] } else { upper[j] };
        let ratio = if delta == 0.0 {
            f64::INFINITY
        } else {
            (face - point[j]) / delta
        };
        ratios.push((ratio, face));
        fraction = fraction.min(ratio);
    }
    let mut candidate = point.clone();
    let mut blocker = None;
    for (index, &j) in free.iter().enumerate() {
        let value = point[j] + fraction * step[index];
        if !value.is_finite() {
            return None;
        }
        let (ratio, face) = ratios[index];
        candidate[j] = if ratio == fraction {
            face
        } else {
            value.clamp(lower[j], upper[j])
        };
        if candidate[j] == lower[j] || candidate[j] == upper[j] {
            blocker.get_or_insert(j);
        }
    }
    Some((candidate, fraction, blocker))
}

/// Alternate bound releases and free fits. Only completed, checked steps enter the history.
fn solve(
    model: LinearLeastSquares,
    options: &LinearLeastSquaresOptions,
    mut progress: Option<&mut LinearLeastSquaresProgressCallback<'_>>,
) -> Result<LinearLeastSquaresResult> {
    use OptimizationStatus::*;
    options.validate()?;
    let started = Instant::now();
    let bounds = &model.bounds;
    let initial_point = bounds.clip(Array1::zeros(bounds.dimension()).view())?;
    let mut point = initial_point.clone();
    let mut fit = check_fit(&model, &point);
    let initial_objective_value = fit.cost;
    let mut counts = EvaluationCounts {
        gradient: 1,
        ..Default::default()
    };
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut refit = true;

    let (status, message) = loop {
        let Some(violation) = fit.violation else {
            break (
                NumericalError,
                "The initial cost or gradient is not finite.",
            );
        };
        if violation <= options.tolerance {
            break (Optimal, "The bounds and the KKT gradient tests hold.");
        }
        if n_iterations >= options.max_iterations {
            break (MaxIterations, "The active-set iteration limit was reached.");
        }

        let mut free: Vec<_> = (0..point.len())
            .filter(|&j| bounds.lower()[j] < point[j] && point[j] < bounds.upper()[j])
            .collect();
        let entering_variable = if refit && !free.is_empty() {
            None
        } else {
            let Some((j, _)) = fit
                .release
                .filter(|&(_, signed)| signed > options.tolerance)
            else {
                break (NumericalError, "The free fit failed its gradient test.");
            };
            free.insert(free.partition_point(|&i| i < j), j);
            Some(j)
        };

        counts.subproblems += 1;
        let step = free_step(&model.matrix, &fit.residuals, &free)
            .and_then(|step| bounded_step(bounds, &point, &free, &step));
        let Some((candidate, step_fraction, blocking_variable)) = step else {
            break (NumericalError, "The free-set step failed.");
        };
        let trial = check_fit(&model, &candidate);
        counts.gradient += 1;
        let Some(kkt_violation) = trial.violation else {
            break (NumericalError, "The trial cost or gradient is not finite.");
        };

        let unchanged = candidate == point;
        point = candidate;
        fit = trial;
        refit = blocking_variable.is_some();
        n_iterations += 1;
        if options.history_limit != Some(0) || progress.is_some() {
            let record = LinearLeastSquaresIteration {
                iteration: n_iterations,
                point: point.clone(),
                objective_value: fit.cost,
                entering_variable,
                blocking_variable,
                step_fraction,
                kkt_violation,
                counts,
                elapsed_seconds: started.elapsed().as_secs_f64(),
            };
            let stop = progress.as_mut().is_some_and(|callback| callback(&record));
            retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |step| step.iteration,
            );
            if stop {
                break (Stopped, "The stop callback requested termination.");
            }
        }
        if unchanged && entering_variable.is_some() {
            break (
                NoRepresentableProgress,
                "Releasing the bound did not change the design.",
            );
        }
    };

    let feasible = bounds.contains(point.view());
    let witness = ObservationWitness::new(point, Some(fit.cost), feasible, None)?;
    let kkt_satisfied = feasible && fit.violation.is_some_and(|v| v <= options.tolerance);
    let verdict = qualify_result(
        status,
        kkt_satisfied,
        QualificationEvidence::Known(witness.feasible),
        false,
    );
    Ok(LinearLeastSquaresResult {
        model,
        initial_point,
        initial_objective_value,
        point: witness.point,
        objective_value: fit.cost,
        final_residuals: fit.residuals,
        kkt_violation: fit.violation,
        kkt_satisfied,
        status: verdict.status,
        solver_status: verdict.solver_status,
        success: verdict.success,
        feasible: verdict.feasible,
        message: message.into(),
        n_iterations,
        counts,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: history.into(),
    })
}
