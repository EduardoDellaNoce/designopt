//! Minimize a differentiable residual cost with strictly interior Coleman–Li steps.
//!
//! Remove fixed variables. For each free variable, let D hold its distance to the
//! bound in the descent direction. Use unit distance for an infinite bound.
//! With cost gradient g, the first-order conditions for a box are `D g = 0`.
//! At a face the distance vanishes only for a blocked descent direction.
//! A small infinity norm of D g indicates approximate stationarity. It cannot
//! prove a minimum. A narrow interval can hide a large derivative.
//!
//! Write the step as `p = S z` with `S = sqrt(D)`. A ball in z limits motion
//! toward nearby bounds. Differentiating D g adds diagonal curvature C.
//! Each entry is the absolute gradient component for a finite descent bound
//! and zero otherwise. For the [weighted residual and Jacobian](crate::least_squares)
//! the model minimizes `(||r + J S z||² + zᵀ C z) / 2` on the ball.
//! A poor linearization can require many small steps, especially at large residuals.
//!
//! A singular value decomposition of the augmented matrix `[J S; sqrt(C)]`
//! gives the step. For columns with very different lengths, one-sided Jacobi
//! rotations preserve small directions by comparing normalized columns.
//! A positive diagonal shift limits the step length. The subspace
//! option restricts this solve to the scaled gradient and an approximate Newton step.
//! At a bound the method compares three model decreases. It can stop before
//! the face, continue after reversing the components that hit the face, or
//! minimize along the scaled negative gradient. The agreement test subtracts
//! the bound penalty from both the observed and predicted cost decreases.
//!
//! See Coleman and Li (1996), *An Interior Trust Region Approach for Nonlinear
//! Minimization Subject to Bounds*, and Branch, Coleman and Li (1999),
//! *A Subspace, Interior, and Conjugate Gradient Method for Large-Scale
//! Bound-Constrained Minimization Problems*, sections 2 and 4.
//!
//! ```
//! use designopt_point::{PointBounds, trust_region_reflective::trust_region_reflective};
//! use ndarray::{ArrayView1, array};
//!
//! let bounds = PointBounds::new(array![0.0], array![1.0])?;
//! let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0] - 2.0]);
//! let fit = trust_region_reflective(&mut residual, array![0.0].view(),
//!     Some(&bounds), &Default::default(), None, None)?;
//! assert!(fit.success && 0.999999 < fit.point[0] && fit.point[0] < 1.0);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{Result, StencilDerivativeResult};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1};

use crate::differentiation::validate_domain;
use crate::least_squares::{
    Evaluator, Jacobian, LeastSquaresOptions, LeastSquaresResult, Residual, next_radius,
    small_step, validate_radius,
};
use crate::results::retain_record;
use crate::{EvaluationCounts, OptimizationStatus, PointBounds};

/// Select the space for the scaled trust-region solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReflectiveSubproblem {
    /// Use every free variable.
    #[default]
    Exact,
    /// Use the gradient and a conjugate gradient approximation to the Newton step.
    TwoDimensional,
}

impl ReflectiveSubproblem {
    /// All subproblem choices.
    pub const ALL: [Self; 2] = [Self::Exact, Self::TwoDimensional];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::TwoDimensional => "two-dimensional",
        }
    }

    /// Parse a shared option name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|c| designopt_core::choice_names::choice_name_matches(name, c.as_str()))
    }
}
designopt_core::assert_choice_names!(ReflectiveSubproblem);

/// Identify the ray selected by the scaled model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReflectiveStepKind {
    /// The subproblem step stays inside the box.
    Direct,
    /// The step stops just before the first face.
    Shortened,
    /// Components that hit the first face reverse direction there.
    Reflected,
    /// The model decreases most along the scaled negative gradient.
    Cauchy,
}

impl ReflectiveStepKind {
    /// All trial kinds.
    pub const ALL: [Self; 4] = [Self::Direct, Self::Shortened, Self::Reflected, Self::Cauchy];

    /// Return the shared record value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Shortened => "shortened",
            Self::Reflected => "reflected",
            Self::Cauchy => "cauchy",
        }
    }
}
designopt_core::assert_choice_names!(ReflectiveStepKind);

/// Controls for [`trust_region_reflective`].
#[derive(Clone, Debug)]
pub struct TrustRegionReflectiveOptions {
    /// Residual, derivative, budget and history controls. Defaults to [`LeastSquaresOptions`]
    /// with `evaluation_batch_size = Some(1)`.
    pub common: LeastSquaresOptions,
    /// Positive finite initial Euclidean radius in scaled coordinates. Default 1.
    pub initial_radius: f64,
    /// Finite upper limit on the radius, at least `initial_radius`. Default 100.
    pub maximum_radius: f64,
    /// Exclusive acceptance ratio, strictly between zero and 0.25. Default 0.1.
    pub acceptance_threshold: f64,
    /// Default [`ReflectiveSubproblem::Exact`]. Tradeoff: a smaller decomposition saves
    /// memory but can need more trials and give a worse fit within the budget.
    pub subproblem: ReflectiveSubproblem,
}

impl Default for TrustRegionReflectiveOptions {
    fn default() -> Self {
        Self {
            common: LeastSquaresOptions {
                evaluation_batch_size: Some(1),
                ..Default::default()
            },
            initial_radius: 1.0,
            maximum_radius: 100.0,
            acceptance_threshold: 0.1,
            subproblem: ReflectiveSubproblem::Exact,
        }
    }
}

impl TrustRegionReflectiveOptions {
    /// Check the common controls and trust-region limits.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        validate_radius(
            &self.common,
            self.initial_radius,
            self.maximum_radius,
            self.acceptance_threshold,
        )
    }
}

/// One reflective trial and its acceptance evidence.
#[derive(Clone, Debug, serde::Serialize)]
pub struct TrustRegionReflectiveIteration {
    /// One-based trial number.
    pub iteration: usize,
    /// Starting design.
    pub starting_point: Array1<f64>,
    /// Retained design after the trial.
    pub point: Array1<f64>,
    /// True cost at the retained design.
    pub objective_value: f64,
    /// Raw residuals at the starting design.
    pub residuals: Array1<f64>,
    /// Raw Jacobian there, when derivatives are retained.
    pub jacobian: Option<Array2<f64>>,
    /// Starting cost gradient with zeros on fixed variables, when retained.
    pub gradient: Option<Array1<f64>>,
    /// Evaluated displacement, when derivatives are retained.
    pub search_direction: Option<Array1<f64>>,
    /// One on acceptance, zero on rejection.
    pub step_size: f64,
    /// Infinity norm of D g at the starting design.
    pub gradient_norm: f64,
    /// Evaluated trial design.
    pub trial_point: Array1<f64>,
    /// True trial cost.
    pub trial_objective: f64,
    /// Scaled radius before the trial.
    pub trust_radius: f64,
    /// Radius after the agreement test.
    pub next_trust_radius: f64,
    /// Selected trial step.
    pub step_kind: ReflectiveStepKind,
    /// Weighted model decrease including the bound penalty.
    pub predicted_reduction: f64,
    /// True cost decrease before subtracting the bound penalty.
    pub actual_reduction: f64,
    /// Extra model cost `zᵀ C z / 2`.
    pub bound_penalty: f64,
    /// Actual reduction less the penalty, divided by the prediction.
    /// A nonpositive prediction gives negative infinity.
    pub agreement_ratio: f64,
    /// True if the trial became the next design.
    pub step_accepted: bool,
    /// Retained numerical derivative record. Absent for analytic or reused Jacobians.
    pub jacobian_record: Option<StencilDerivativeResult>,
    /// Cumulative work through this trial.
    pub counts: EvaluationCounts,
    /// Seconds since the solver started.
    pub elapsed_seconds: f64,
}

/// Return true to stop after observing a trial, including a rejected trial.
pub type TrustRegionReflectiveProgressCallback<'a> =
    dyn FnMut(&TrustRegionReflectiveIteration) -> bool + 'a;

fn norm(x: &DVector<f64>) -> f64 {
    x.iter().fold(0.0_f64, |n, &v| n.hypot(v))
}

/// The shifted diagonal system shortens the step monotonically as the shift grows.
fn svd_step(singular: &DVector<f64>, rhs: &DVector<f64>, radius: f64) -> Option<DVector<f64>> {
    // Even a small singular value may carry all of the useful gradient.
    let mut coordinates = singular.zip_map(rhs, |s, r| if s > 0.0 { r / s } else { 0.0 });
    let free_length = norm(&coordinates);
    if free_length <= radius {
        return Some(coordinates);
    }
    let force = singular.component_mul(rhs);
    let tolerance = 16.0 * f64::EPSILON * radius;
    if !free_length.is_finite() {
        // The shift itself may underflow. Bracket its square root geometrically
        // across the exponent range, starting at the smallest positive float.
        let mut low = f64::from_bits(1);
        let mut high = norm(&force).sqrt() / radius.sqrt();
        for _ in 0..80 {
            let root = low.sqrt() * high.sqrt();
            coordinates = singular.zip_map(rhs, |s, r| {
                let d = s.hypot(root);
                ((s / d) * r) / d
            });
            let length = norm(&coordinates);
            if (length - radius).abs() <= tolerance {
                return Some(coordinates);
            }
            if length > radius {
                low = root;
            } else {
                high = root;
            }
        }
        return None;
    }

    // The reciprocal length is concave. Newton steps approach the root from
    // below in exact arithmetic. Bisect if rounding takes the shift outside.
    let mut upper = norm(&force) / radius;
    let mut lower = 0.0;
    let mut shift: f64 = 0.0;
    for _ in 0..100 {
        let diagonal = singular.map(|s| s.hypot(shift.sqrt()));
        if shift > 0.0 {
            coordinates = force.zip_map(&diagonal, |f, d| (f / d) / d);
        }
        let length = norm(&coordinates);
        if (length - radius).abs() <= tolerance {
            return Some(coordinates);
        }
        if length > radius {
            lower = shift;
        } else {
            upper = shift;
        }
        let slope = coordinates
            .iter()
            .zip(&diagonal)
            .filter(|&(_, &d)| d > 0.0)
            .fold(0.0_f64, |n, (&c, &d)| n.hypot((c / length) / d));
        shift += ((length - radius) / radius / slope) / slope;
        if !(lower < shift && shift < upper) {
            shift = lower + (upper - lower) / 2.0;
        }
    }
    None
}

struct ScaledModel {
    jacobian: DMatrix<f64>,
    curvature: DVector<f64>,
    gradient: DVector<f64>,
}

struct Factor {
    singular: DVector<f64>,
    rhs: DVector<f64>,
    directions: DMatrix<f64>,
}

fn column_norm(matrix: &DMatrix<f64>, j: usize) -> f64 {
    matrix.column(j).iter().fold(0.0_f64, |n, &x| n.hypot(x))
}

/// One-sided Jacobi decomposition for columns with very different magnitudes.
///
/// Rotate pairs of columns until they are orthogonal. Their lengths are the
/// singular values. Normalized inner products retain the small column even
/// when its squared length relative to the large one would round to zero.
fn jacobi_factor(
    mut matrix: DMatrix<f64>,
    mut directions: DMatrix<f64>,
    mut lengths: DVector<f64>,
    target: &DVector<f64>,
) -> Option<Factor> {
    let cols = matrix.ncols();
    let rows = matrix.nrows() as f64;
    let tolerance = rows * f64::EPSILON;
    // Rounding a subnormal entry costs at most half the smallest spacing.
    // Divide first because half that spacing alone rounds to zero.
    let relative_error = |length: f64| 0.5 * rows.sqrt() * (f64::from_bits(1) / length);
    for _ in 0..50 {
        let mut rotated = false;
        for j in 1..cols {
            for i in 0..j {
                let (a, b) = (lengths[i], lengths[j]);
                if a == 0.0 || b == 0.0 {
                    continue;
                }
                let correlation: f64 = matrix
                    .column(i)
                    .iter()
                    .zip(matrix.column(j).iter())
                    .map(|(&x, &y)| (x / a) * (y / b))
                    .sum();
                // Expanding the dot product gives two column errors and their
                // product. Cap the allowance where the squared correlation can
                // affect a column's squared length by more than one epsilon.
                let (da, db) = (relative_error(a), relative_error(b));
                let quantization = (da + db + da * db).min(f64::EPSILON.sqrt());
                if correlation.abs() <= tolerance + quantization {
                    continue;
                }
                // Divide the two-column Gram matrix by the larger squared length.
                // The smaller root of the rotation equation has |tan| <= 1.
                let scale = a.max(b);
                let cross = correlation * (a.min(b) / scale);
                let half_gap = 0.5 * ((b - a) / scale) * (1.0 + a.min(b) / scale);
                let tangent = cross / (half_gap + half_gap.hypot(cross).copysign(half_gap));
                if !tangent.is_finite() || tangent == 0.0 {
                    return None;
                }
                let cosine = 1.0 / tangent.hypot(1.0);
                let sine = tangent * cosine;
                for block in [&mut matrix, &mut directions] {
                    for row in 0..block.nrows() {
                        let (x, y) = (block[(row, i)], block[(row, j)]);
                        block[(row, i)] = cosine * x - sine * y;
                        block[(row, j)] = sine * x + cosine * y;
                    }
                }
                lengths[i] = column_norm(&matrix, i);
                lengths[j] = column_norm(&matrix, j);
                if !lengths[i].is_finite() || !lengths[j].is_finite() {
                    return None;
                }
                rotated = true;
            }
        }
        if !rotated {
            let mut rhs = DVector::zeros(cols);
            for (j, column) in matrix.column_iter().enumerate() {
                if lengths[j] > 0.0 {
                    rhs[j] = column
                        .iter()
                        .zip(target)
                        .map(|(&x, &r)| (x / lengths[j]) * r)
                        .sum();
                }
            }
            return Some(Factor {
                singular: lengths,
                rhs,
                directions,
            });
        }
    }
    None
}

impl ScaledModel {
    /// Apply the model Hessian without forming the normal matrix.
    fn product(&self, x: &DVector<f64>) -> DVector<f64> {
        self.jacobian.tr_mul(&(&self.jacobian * x)) + self.curvature.component_mul(x)
    }

    /// Span the gradient and a conjugate gradient estimate of the Newton step.
    fn subspace(&self) -> Option<DMatrix<f64>> {
        let n = self.gradient.len();
        let mut step = DVector::<f64>::zeros(n);
        let mut residual = -&self.gradient;
        let mut direction = residual.clone();
        let initial = residual.dot(&residual);
        let mut squared = initial;
        for _ in 0..n.min(20) {
            let product = self.product(&direction);
            let denominator = direction.dot(&product);
            if denominator <= 0.0 {
                break;
            }
            let alpha = squared / denominator;
            step += alpha * &direction;
            residual -= alpha * product;
            let updated = residual.dot(&residual);
            if updated <= 1e-12 * initial {
                break;
            }
            direction = &residual + (updated / squared) * direction;
            squared = updated;
        }
        if step.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let length = norm(&step);
        let (basis, triangular) = DMatrix::from_columns(&[self.gradient.clone(), step])
            .qr()
            .unpack();
        if n == 1 || triangular[(1, 1)].abs() <= f64::EPSILON * length {
            Some(basis.columns(0, 1).into_owned())
        } else {
            Some(basis)
        }
    }

    /// Factor once per linearization. Rejected trials change only the radius.
    fn factor(&self, residuals: &Array1<f64>, method: ReflectiveSubproblem) -> Option<Factor> {
        let (m, n) = self.jacobian.shape();
        if self
            .jacobian
            .iter()
            .chain(&self.gradient)
            .any(|x| !x.is_finite())
        {
            return None;
        }
        let basis = match method {
            ReflectiveSubproblem::Exact => None,
            ReflectiveSubproblem::TwoDimensional => Some(self.subspace()?),
        };
        // Project the diagonal rows directly to avoid storing the full diagonal
        // in a subspace solve.
        let cols = basis.as_ref().map_or(n, |b| b.ncols());
        let mut matrix = DMatrix::zeros(m + n, cols);
        if let Some(b) = &basis {
            matrix.rows_mut(0, m).copy_from(&(&self.jacobian * b));
            for i in 0..n {
                matrix
                    .row_mut(m + i)
                    .copy_from(&(self.curvature[i].sqrt() * b.row(i)));
            }
        } else {
            matrix.rows_mut(0, m).copy_from(&self.jacobian);
            for i in 0..n {
                matrix[(m + i, i)] = self.curvature[i].sqrt();
            }
        }
        if matrix.iter().any(|x| !x.is_finite()) {
            return None;
        }
        // The diagonal rows have target zero.
        let target = DVector::from_iterator(m, residuals.iter().map(|r| -r));
        let lengths = DVector::from_fn(cols, |j, _| column_norm(&matrix, j));
        let largest = lengths.max();
        if !largest.is_finite() {
            return None;
        }
        // Switch decompositions when a squared column norm can disappear in
        // the sum of squares. This selects the algorithm without dropping rank.
        if lengths
            .iter()
            .any(|&v| v > 0.0 && v < f64::EPSILON.sqrt() * largest)
        {
            let directions = basis.unwrap_or_else(|| DMatrix::identity(n, n));
            return jacobi_factor(matrix, directions, lengths, &target);
        }
        let decomposition = matrix.try_svd(true, true, 5.0 * f64::EPSILON, 100 * n)?;
        let singular = decomposition.singular_values;
        let rhs = decomposition.u?.rows(0, m).tr_mul(&target);
        let right = decomposition.v_t?.transpose();
        let directions = match basis {
            Some(b) => b * right,
            None => right,
        };
        if singular
            .iter()
            .chain(&rhs)
            .chain(&directions)
            .all(|x| x.is_finite())
        {
            Some(Factor {
                singular,
                rhs,
                directions,
            })
        } else {
            None
        }
    }

    fn minimize_ray(
        &self,
        base: &DVector<f64>,
        direction: &DVector<f64>,
        limit: f64,
    ) -> DVector<f64> {
        let slope = (&self.gradient + self.product(base)).dot(direction);
        let curvature = direction.dot(&self.product(direction));
        if slope >= 0.0 {
            return base.clone();
        }
        let length = if curvature > 0.0 {
            limit.min(-slope / curvature)
        } else {
            limit
        };
        base + length * direction
    }

    fn change(&self, step: &DVector<f64>) -> f64 {
        (&self.gradient + 0.5 * self.product(step)).dot(step)
    }

    /// Compare the feasible rays when the subproblem step reaches a face.
    fn choose_step(
        &self,
        point: &DVector<f64>,
        bounds: &PointBounds,
        scale: &DVector<f64>,
        step: DVector<f64>,
        radius: f64,
    ) -> (DVector<f64>, ReflectiveStepKind) {
        let fractions = |x: &DVector<f64>, z: &DVector<f64>| {
            DVector::from_fn(x.len(), |i, _| {
                let delta = scale[i] * z[i];
                if delta == 0.0 {
                    f64::INFINITY
                } else {
                    let end = if delta > 0.0 {
                        bounds.upper()[i]
                    } else {
                        bounds.lower()[i]
                    };
                    (end - x[i]) / delta
                }
            })
        };
        let faces = fractions(point, &step);
        let hit = faces.min();
        if hit > 1.0 {
            return (step, ReflectiveStepKind::Direct);
        }
        // Back off the face to leave room for rounding and the next model.
        let fraction = 0.995;
        let mut best = (fraction * hit) * &step;
        let mut kind = ReflectiveStepKind::Shortened;
        let boundary = hit * &step;
        let mut reflected = &step / norm(&step);
        for (z, &face) in reflected.iter_mut().zip(&faces) {
            if face == hit {
                *z = -*z;
            }
        }
        // Positive exit distance from ||boundary + t reflected|| = radius.
        let normalized = &boundary / radius;
        let projection = normalized.dot(&reflected);
        let slack = (1.0 - normalized.dot(&normalized)).max(0.0);
        let sphere = radius * ((projection * projection + slack).sqrt() - projection);
        let mut crossing = point + scale.component_mul(&boundary);
        for (i, x) in crossing.iter_mut().enumerate() {
            *x = x.clamp(bounds.lower()[i], bounds.upper()[i]);
        }
        let face = fractions(&crossing, &reflected).min();
        let candidate = self.minimize_ray(&boundary, &reflected, sphere.min(fraction * face));
        if candidate != boundary && self.change(&candidate) < self.change(&best) {
            best = candidate;
            kind = ReflectiveStepKind::Reflected;
        }
        let descent = -&self.gradient / norm(&self.gradient);
        let face = fractions(point, &descent).min();
        let cauchy = self.minimize_ray(
            &DVector::zeros(step.len()),
            &descent,
            radius.min(fraction * face),
        );
        if self.change(&cauchy) < self.change(&best) {
            return (cauchy, ReflectiveStepKind::Cauchy);
        }
        (best, kind)
    }
}

/// Move free faces one representable value inward. Equal bounds stay fixed.
fn interior(bounds: &PointBounds, free: &[usize]) -> Option<PointBounds> {
    let mut lower = bounds.lower().clone();
    let mut upper = bounds.upper().clone();
    for &i in free {
        if lower[i].is_finite() {
            lower[i] = lower[i].next_up();
        }
        if upper[i].is_finite() {
            upper[i] = upper[i].next_down();
        }
    }
    PointBounds::new(lower, upper).ok()
}

/// Minimize a residual cost with strictly interior reflective steps.
///
/// Supply a finite `initial_point` inside `bounds` (`None` means unbounded).
/// The result reports the adjusted start, retained design, scaled gradient norm
/// when available, work counts and optional history. A free interval with no
/// interior float gives `NumericalError`. One interior float requires an analytic
/// `jacobian`. Numerical probes use the residual budget. `progress` sees every trial.
///
/// # Errors
///
/// Returns an error for invalid inputs, a callback contract violation, an
/// unrepresentable cost or weight, or a stencil that cannot fit the interior.
/// Callback errors pass through.
pub fn trust_region_reflective(
    residual: &mut dyn Residual,
    initial_point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    options: &TrustRegionReflectiveOptions,
    mut jacobian: Option<&mut dyn Jacobian>,
    mut progress: Option<&mut TrustRegionReflectiveProgressCallback<'_>>,
) -> Result<LeastSquaresResult<TrustRegionReflectiveIteration>> {
    use OptimizationStatus::*;
    let started = Instant::now();
    options.validate()?;
    validate_domain(initial_point, bounds)?;
    let common = &options.common;
    let bounds = bounds
        .cloned()
        .map_or_else(|| PointBounds::unbounded(initial_point.len()), Ok)?;
    let free: Vec<usize> = (0..initial_point.len())
        .filter(|&i| bounds.lower()[i] < bounds.upper()[i])
        .collect();
    let mut evaluator = Evaluator::new(residual, common.max_evaluations);
    let mut history = VecDeque::new();
    let Some(interior) = interior(&bounds, &free) else {
        return Ok(LeastSquaresResult::new(initial_point.to_owned()).finish(
            NumericalError,
            "A free variable has no representable interior value.",
            evaluator.counts,
            started,
            history,
        ));
    };
    let mut start = initial_point.to_owned();
    for &i in &free {
        let (lo, hi) = (bounds.lower()[i], bounds.upper()[i]);
        let margin = (1e-10 * start[i].abs().max(1.0)).min(0.5 * (hi - lo));
        if start[i] == lo {
            start[i] += margin;
        } else if start[i] == hi {
            start[i] -= margin;
        }
        start[i] = start[i].clamp(interior.lower()[i], interior.upper()[i]);
    }
    let mut result = LeastSquaresResult::new(start);
    let Some((mut residuals, mut value)) = evaluator.observe(&result.point, common)? else {
        return Ok(result.finish(
            MaxEvaluations,
            "The residual budget denied the initial observation.",
            evaluator.counts,
            started,
            history,
        ));
    };
    result.initial_objective_value = Some(value);
    let diagnostics = common.retain_history || progress.is_some();
    let mut radius = options.initial_radius;
    let mut stagnant = false;
    let mut stationarity_scale = None;
    let n = free.len();
    let restrict = |x: &Array1<f64>| Array1::from_iter(free.iter().map(|&i| x[i]));
    let (status, message) = 'solve: loop {
        if result.n_iterations >= common.max_iterations && !stagnant {
            break (MaxIterations, "Maximum iterations reached.");
        }
        if jacobian.is_none()
            && free
                .iter()
                .any(|&i| interior.lower()[i] == interior.upper()[i])
        {
            break (
                NumericalError,
                "One interior value cannot support a numerical derivative.",
            );
        }
        let Some(mut model) = evaluator.linearize(
            &result.point,
            &residuals,
            &interior,
            &mut jacobian,
            common,
            diagnostics,
        )?
        else {
            break (
                MaxEvaluations,
                "The residual budget interrupted the endpoint Jacobian.",
            );
        };
        let mut jacobian_record = model.jacobian_record.take();
        let (target, matrix) = model.weighted(&residuals);
        let mut gradient = Array1::zeros(result.point.len());
        let mut distance = DVector::from_element(n, 1.0);
        let mut curvature = DVector::zeros(n);
        let mut gradient_norm = 0.0_f64;
        for (j, &i) in free.iter().enumerate() {
            // The gradient sign selects the face that can block descent.
            let g = matrix.column(i).dot(target);
            gradient[i] = g;
            let limit = if g < 0.0 {
                bounds.upper()[i]
            } else {
                bounds.lower()[i]
            };
            if limit.is_finite() {
                distance[j] = (result.point[i] - limit).abs();
                curvature[j] = g.abs();
            }
            let scaled = g.abs() * distance[j];
            if !scaled.is_finite() {
                break 'solve (
                    NumericalError,
                    "The scaled gradient norm is outside the float64 range.",
                );
            }
            gradient_norm = gradient_norm.max(scaled);
        }
        if gradient_norm == 0.0 && gradient.iter().any(|&g| g != 0.0) {
            break (
                NumericalError,
                "The scaled gradient norm is outside the float64 range.",
            );
        }
        result.gradient_norm = Some(gradient_norm);
        let initial_scale = *stationarity_scale.get_or_insert(gradient_norm.max(1.0));
        if gradient_norm == 0.0
            || (common.gradient_tolerance > 0.0
                && gradient_norm / initial_scale <= common.gradient_tolerance)
        {
            break (Converged, "The scaled cost gradient is within tolerance.");
        }
        if stagnant || radius == 0.0 {
            break (
                Stalled,
                "The step stagnated with a nonstationary scaled gradient.",
            );
        }

        let space = PointBounds::new(restrict(bounds.lower()), restrict(bounds.upper()))?;
        let point = DVector::from_iterator(n, free.iter().map(|&i| result.point[i]));
        let scale = distance.map(f64::sqrt);
        let scaled = ScaledModel {
            jacobian: DMatrix::from_fn(target.len(), n, |i, j| matrix[(i, free[j])] * scale[j]),
            curvature,
            gradient: DVector::from_fn(n, |j, _| gradient[free[j]] * scale[j]),
        };
        evaluator.counts.subproblems += 1;
        let Some(factor) = scaled.factor(target, options.subproblem) else {
            break (NumericalError, "The scaled trust-region solve failed.");
        };
        // Rejections keep the entire linearization and its singular vectors.
        loop {
            let Some(coordinates) = svd_step(&factor.singular, &factor.rhs, radius) else {
                break 'solve (NumericalError, "The scaled trust-region solve failed.");
            };
            let (step, kind) = scaled.choose_step(
                &point,
                &space,
                &scale,
                &factor.directions * coordinates,
                radius,
            );
            let mut trial = result.point.clone();
            for (j, &i) in free.iter().enumerate() {
                let x = trial[i] + scale[j] * step[j];
                if !x.is_finite() {
                    break 'solve (NumericalError, "The scaled trust-region solve failed.");
                }
                trial[i] = x.clamp(interior.lower()[i], interior.upper()[i]);
            }
            // Measure the displacement after rounding to the evaluated design.
            let displacement = &trial - &result.point;
            let z = DVector::from_fn(n, |j, _| displacement[free[j]] / scale[j]);
            let length = norm(&z);
            let penalty = 0.5 * scaled.curvature.component_mul(&z).dot(&z);
            let change = matrix.dot(&displacement);
            let predicted = -gradient.dot(&displacement) - 0.5 * change.dot(&change) - penalty;
            if !length.is_finite() || !predicted.is_finite() {
                break 'solve (
                    NumericalError,
                    "The reflective model produced a nonfinite step or prediction.",
                );
            }
            if length == 0.0 {
                break 'solve (Stalled, "The step cannot change the nonstationary design.");
            }
            let Some((trial_residuals, trial_value)) = evaluator.observe(&trial, common)? else {
                break 'solve (
                    MaxEvaluations,
                    "The residual budget denied the reflective trial.",
                );
            };
            let actual = value - trial_value;
            let agreement = if predicted > 0.0 {
                (actual - penalty) / predicted
            } else {
                f64::NEG_INFINITY
            };
            if predicted > 0.0 && !agreement.is_finite() {
                break 'solve (NumericalError, "The reduction ratio overflowed.");
            }
            let accepted = agreement > options.acceptance_threshold;
            let next = next_radius(radius, options.maximum_radius, length, agreement);
            result.n_iterations += 1;
            stagnant = small_step(&displacement, &result.point, common.step_tolerance);
            let mut stopped = false;
            if diagnostics {
                let record = TrustRegionReflectiveIteration {
                    iteration: result.n_iterations,
                    starting_point: result.point.clone(),
                    point: if accepted {
                        trial.clone()
                    } else {
                        result.point.clone()
                    },
                    objective_value: if accepted { trial_value } else { value },
                    residuals: residuals.clone(),
                    jacobian: common.retain_derivatives.then(|| model.jacobian.clone()),
                    gradient: common.retain_derivatives.then(|| gradient.clone()),
                    search_direction: common.retain_derivatives.then_some(displacement),
                    step_size: if accepted { 1.0 } else { 0.0 },
                    gradient_norm,
                    trial_point: trial.clone(),
                    trial_objective: trial_value,
                    trust_radius: radius,
                    next_trust_radius: next,
                    step_kind: kind,
                    predicted_reduction: predicted,
                    actual_reduction: actual,
                    bound_penalty: penalty,
                    agreement_ratio: agreement,
                    step_accepted: accepted,
                    jacobian_record: jacobian_record.take(),
                    counts: evaluator.counts,
                    elapsed_seconds: started.elapsed().as_secs_f64(),
                };
                stopped = progress.as_mut().is_some_and(|callback| callback(&record));
                if common.retain_history {
                    retain_record(
                        &mut history,
                        record,
                        common.history_stride,
                        common.history_limit,
                        |r| r.iteration,
                    );
                }
            }
            radius = next;
            if accepted || stopped {
                if accepted {
                    result.point = trial;
                    result.gradient_norm = None;
                    value = trial_value;
                    residuals = trial_residuals;
                }
                if stopped {
                    break 'solve (Stopped, "Stopped by callback.");
                }
                continue 'solve;
            }
            if stagnant || radius == 0.0 {
                break 'solve (
                    Stalled,
                    "The trust region stagnated at a nonstationary design.",
                );
            }
            if result.n_iterations >= common.max_iterations {
                break 'solve (MaxIterations, "Maximum iterations reached.");
            }
            evaluator.counts.subproblems += 1;
        }
    };
    result.store(residuals, value, common.loss_scale);
    Ok(result.finish(status, message, evaluator.counts, started, history))
}
