//! Stochastic optimization of a mean loss over a fixed sample set.
//!
//! Each sample defines a differentiable loss. Differentiation commutes with the finite
//! sum, so the mean sample gradient is the gradient of the mean loss. At a fixed design,
//! a uniformly sampled batch gives an unbiased estimate. Its gradient can vanish even
//! when the full gradient is large.
//!
//! Stationarity uses all samples in index order at the initial and final designs.
//! The projected gradient discards components whose descent direction a bound blocks.
//! Projection follows averaging because opposite sample gradients can cancel.
//! Stationarity alone cannot prove a minimum.
//!
//! # Example
//!
//! A single sample has its minimum at the initial design. The mean loss still slopes down.
//!
//! ```
//! use designopt_point::stochastic::StochasticProblem;
//! use ndarray::{Array1, Array2, ArrayView2, array};
//!
//! let targets = [1., 3., 5.];
//! let mut loss = |x: ArrayView2<'_, f64>, i: &[usize]| {
//!     Ok(Array1::from_shape_fn(i.len(), |j| 0.5 * (x[[j, 0]] - targets[i[j]]).powi(2)))
//! };
//! let mut gradient = |x: ArrayView2<'_, f64>, i: &[usize]| {
//!     Ok(Array2::from_shape_fn(x.dim(), |(j, k)| x[[j, k]] - targets[i[j]]))
//! };
//! let problem = StochasticProblem::new(
//!     &mut loss, &mut gradient, 3, array![1.], None, Default::default(),
//! )?;
//! let points = array![[1.], [1.], [1.]];
//! let slopes = (problem.gradient)(points.view(), &[0, 1, 2])?;
//! assert_eq!(slopes[[0, 0]], 0.);
//! assert_eq!(slopes.mean(), Some(-2.));
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::borrow::Cow;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::evaluation::projected_gradient_norm;
use crate::{EvaluationBudget, EvaluationCounts, OptimizationStatus, PointBounds};

/// Return one finite loss for each pair of design row and sample index.
pub type SampleObjective<'a> = dyn FnMut(ArrayView2<'_, f64>, &[usize]) -> Result<Array1<f64>> + 'a;

/// Return one finite gradient per sample, with the same shape as the design rows.
pub type SampleGradient<'a> = dyn FnMut(ArrayView2<'_, f64>, &[usize]) -> Result<Array2<f64>> + 'a;

/// Mean loss and gradient of a finite sample set, with optional design bounds.
///
/// The solver repeats one design in every input row. Row `j` uses sample `sample_indices[j]`.
/// Both callbacks return rows in input order. Each occurrence of a repeated index
/// contributes to the batch mean.
///
/// The stationarity scale is the infinity norm of the initial projected full gradient,
/// with a lower limit of one. The final check uses a fresh full gradient.
pub struct StochasticProblem<'a> {
    /// Sample losses before averaging.
    pub objective: &'a mut SampleObjective<'a>,
    /// Sample gradients before averaging and projection.
    pub gradient: &'a mut SampleGradient<'a>,
    n_samples: usize,
    initial_design: Array1<f64>,
    bounds: PointBounds,
    evaluation_budget: EvaluationBudget,
}

impl<'a> StochasticProblem<'a> {
    /// Check the sample count and starting design without calling either callback.
    ///
    /// `bounds = None` leaves every variable unbounded. The default budget sets no limit.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] if `n_samples` is outside `1..=isize::MAX`,
    /// or if the design is empty, nonfinite, outside the box or of the wrong dimension.
    pub fn new(
        objective: &'a mut SampleObjective<'a>,
        gradient: &'a mut SampleGradient<'a>,
        n_samples: usize,
        initial_design: Array1<f64>,
        bounds: Option<PointBounds>,
        evaluation_budget: EvaluationBudget,
    ) -> Result<Self> {
        if n_samples == 0 || n_samples > isize::MAX as usize {
            return Err(DesignOptError::InvalidInput(
                "n_samples must be positive and fit an array dimension".into(),
            ));
        }
        if initial_design.is_empty() || initial_design.iter().any(|v| !v.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "initial_design must be a nonempty finite design".into(),
            ));
        }
        let bounds = match bounds {
            Some(bounds) => bounds,
            None => PointBounds::unbounded(initial_design.len())?,
        };
        if !bounds.contains(initial_design.view()) {
            return Err(DesignOptError::InvalidInput(
                "initial_design must match and lie inside bounds".into(),
            ));
        }
        Ok(Self {
            objective,
            gradient,
            n_samples,
            initial_design,
            bounds,
            evaluation_budget,
        })
    }

    /// Number of samples. Valid indices are in `0..n_samples`.
    pub fn n_samples(&self) -> usize {
        self.n_samples
    }

    /// Initial design inside the box.
    pub fn initial_design(&self) -> &Array1<f64> {
        &self.initial_design
    }

    /// Closed design box with infinite endpoints on unbounded sides.
    pub fn design_bounds(&self) -> &PointBounds {
        &self.bounds
    }

    /// Cap on `counts.objective + counts.gradient`. Each callback costs one row per sample.
    /// A full objective and a full gradient each cost `n_samples` rows.
    /// A denied batch spends no rows.
    pub fn evaluation_budget(&self) -> EvaluationBudget {
        self.evaluation_budget
    }
}

/// A denied batch stops a run. Invalid inputs and callback errors propagate to the caller.
#[derive(Debug)]
pub(crate) enum BatchError {
    Denied(&'static str),
    Invalid(DesignOptError),
}

impl From<DesignOptError> for BatchError {
    fn from(error: DesignOptError) -> Self {
        Self::Invalid(error)
    }
}

type BatchResult<T> = std::result::Result<T, BatchError>;

pub(crate) struct StochasticEvaluator<'p, 'a> {
    pub(crate) problem: &'p mut StochasticProblem<'a>,
    limit: usize,
    counts: EvaluationCounts,
}

impl<'p, 'a> StochasticEvaluator<'p, 'a> {
    pub(crate) fn new(
        problem: &'p mut StochasticProblem<'a>,
        max_evaluations: Option<usize>,
    ) -> Self {
        let limit = problem
            .evaluation_budget
            .total
            .into_iter()
            .chain(max_evaluations)
            .min()
            .unwrap_or(usize::MAX);
        Self {
            problem,
            limit,
            counts: EvaluationCounts::default(),
        }
    }

    pub(crate) fn counts(&self) -> EvaluationCounts {
        self.counts
    }

    // Check admission before allocating a full index list. A broadcast view repeats the
    // same design without copying its coordinates for every sample.
    fn batch<'b>(
        &self,
        point: &'b Array1<f64>,
        indices: Option<&'b [usize]>,
        denial: &'static str,
    ) -> BatchResult<(ArrayView2<'b, f64>, Cow<'b, [usize]>)> {
        if !self.problem.bounds.contains(point.view()) {
            return Err(DesignOptError::InvalidInput(
                "point must be one finite design vector inside bounds".into(),
            )
            .into());
        }
        let n = self.problem.n_samples;
        if indices.is_some_and(|ids| ids.is_empty() || ids.iter().any(|&i| i >= n)) {
            return Err(DesignOptError::InvalidInput(
                "sample_indices must contain one or more indices in 0..n_samples".into(),
            )
            .into());
        }
        let size = indices.map_or(n, <[usize]>::len);
        if size > self.limit - self.counts.objective - self.counts.gradient {
            return Err(BatchError::Denied(denial));
        }
        let points = point.broadcast((size, point.len())).ok_or_else(|| {
            DesignOptError::InvalidInput("sample rows exceed the array size limit".into())
        })?;
        let samples = match indices {
            Some(ids) => Cow::Borrowed(ids),
            None => {
                let mut ids = Vec::new();
                ids.try_reserve_exact(n).map_err(|_| {
                    DesignOptError::InvalidInput("n_samples exceeds available index storage".into())
                })?;
                ids.extend(0..n);
                Cow::Owned(ids)
            }
        };
        Ok((points, samples))
    }

    pub(crate) fn objective(
        &mut self,
        point: &Array1<f64>,
        indices: Option<&[usize]>,
    ) -> BatchResult<f64> {
        let (points, ids) =
            self.batch(point, indices, "evaluation_budget exceeded for objective.")?;
        self.counts.objective += ids.len();
        self.counts.objective_batches += 1;
        let rows = (self.problem.objective)(points, &ids)?;
        if rows.len() != ids.len() || rows.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "objective must return one finite loss per sample".into(),
            )
            .into());
        }
        Ok(sample_mean(rows.view()))
    }

    fn gradient_rows(
        &mut self,
        point: &Array1<f64>,
        indices: Option<&[usize]>,
    ) -> BatchResult<Array2<f64>> {
        let (points, ids) =
            self.batch(point, indices, "evaluation_budget exceeded for gradient.")?;
        self.counts.gradient += ids.len();
        let rows = (self.problem.gradient)(points, &ids)?;
        if rows.dim() != points.dim() || rows.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "gradient must return finite rows of shape (batch_size, n_variables)".into(),
            )
            .into());
        }
        Ok(rows)
    }

    pub(crate) fn gradient(
        &mut self,
        point: &Array1<f64>,
        indices: Option<&[usize]>,
    ) -> BatchResult<Array1<f64>> {
        let rows = self.gradient_rows(point, indices)?;
        Ok(Array1::from_iter(
            rows.columns().into_iter().map(sample_mean),
        ))
    }

    pub(crate) fn initial_stationarity_scale(&mut self) -> BatchResult<f64> {
        let point = self.problem.initial_design.clone();
        let gradient = self.gradient(&point, None)?;
        Ok(projected_gradient_norm(&point, &gradient, &self.problem.bounds).max(1.0))
    }

    /// Test a fresh full gradient. Resolve close comparisons from the same rows.
    pub(crate) fn qualify(
        &mut self,
        point: &Array1<f64>,
        scale: f64,
        gradient_tolerance: f64,
    ) -> BatchResult<(OptimizationStatus, f64)> {
        let rows = self.gradient_rows(point, None)?;
        let threshold = gradient_tolerance * scale;
        let mut gradient = Array1::zeros(point.len());
        for (i, column) in rows.columns().into_iter().enumerate() {
            let mut mean = sample_mean(column);
            let magnitude = mean.abs();
            let spacing = if magnitude == f64::MAX {
                magnitude - magnitude.next_down()
            } else {
                magnitude.next_up() - magnitude
            };
            // Both the sum and the division can round. Use the exact mean near
            // the cutoff and distinguish true cancellation from underflow.
            if mean == 0.0 || (magnitude - threshold).abs() <= 4.0 * spacing {
                let exact = exact_mean(column);
                mean = exact.to_f64().expect("finite sample mean");
                if mean == 0.0 && !exact.is_zero() {
                    return Ok((OptimizationStatus::NumericalError, f64::INFINITY));
                }
                if mean.abs() == threshold && exact.abs() > rational(threshold) {
                    mean = threshold.next_up().copysign(mean);
                }
            }
            gradient[i] = mean;
        }
        let norm = projected_gradient_norm(point, &gradient, &self.problem.bounds);
        let status = if !norm.is_finite() || !threshold.is_finite() {
            OptimizationStatus::NumericalError
        } else if norm <= threshold {
            OptimizationStatus::Converged
        } else {
            OptimizationStatus::Stalled
        };
        Ok((status, norm))
    }
}

fn rational(value: f64) -> BigRational {
    BigRational::from_float(value).expect("finite sample or threshold")
}

fn exact_mean(values: ArrayView1<'_, f64>) -> BigRational {
    let sum = values
        .iter()
        .copied()
        .filter(|x| *x != 0.0)
        .map(rational)
        .sum::<BigRational>();
    sum / BigRational::from_integer(values.len().into())
}

/// Mean of nonempty finite sample rows. Keep low bits through cancellation.
pub(crate) fn sample_mean(values: ArrayView1<'_, f64>) -> f64 {
    if values.len() == 1 && values[0] != 0.0 {
        return values[0];
    }
    // FastTwoSum separates a rounded sum from its exact error. Keep these
    // errors in increasing magnitude so the next row can recover small terms.
    let mut parts = Vec::<f64>::new();
    for &value in values {
        let mut high = value;
        let mut kept = 0;
        for i in 0..parts.len() {
            let mut low = parts[i];
            if low.abs() > high.abs() {
                std::mem::swap(&mut high, &mut low);
            }
            let sum = high + low;
            if !sum.is_finite() {
                // The mean can fit even when an intermediate sum overflows.
                return exact_mean(values).to_f64().expect("finite sample mean");
            }
            let error = low - (sum - high);
            if error != 0.0 {
                parts[kept] = error;
                kept += 1;
            }
            high = sum;
        }
        parts.truncate(kept);
        if high != 0.0 {
            parts.push(high);
        }
    }

    // Round the expansion once. Smaller terms can break a halfway tie.
    let mut total = parts.pop().unwrap_or(0.0);
    while let Some(part) = parts.pop() {
        let sum = total + part;
        let error = part - (sum - total);
        total = sum;
        if error != 0.0 {
            if parts
                .last()
                .is_some_and(|tail| tail.signum() == error.signum())
            {
                let adjustment = 2.0 * error;
                let next = total + adjustment;
                if next - total == adjustment {
                    total = next;
                }
            }
            break;
        }
    }
    total / values.len() as f64
}

#[cfg(test)]
#[path = "../tests/unit/stochastic_evaluation.rs"]
mod tests;
