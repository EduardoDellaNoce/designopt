//! Minimize half the squared residual norm with native Gauss-Newton or adaptive damping.
//!
//! Residual callbacks evaluate one finite design vector. Jacobian rows contain residual derivatives.
//! Success requires a small residual gradient `Jᵀr`, including at the final accepted point.
//! Singular-value decomposition solves linear residual models without forming normal equations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1};

use crate::{EvaluationCounts, OptimizationStatus};

/// Evaluate a fixed, nonempty finite residual vector at one finite design vector.
///
/// The minimized objective is `0.5 * residualᵀresidual`. Mutable local state is allowed.
pub trait Residual {
    /// Return one finite vector with a fixed positive residual count for `point`.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>;
}

impl<F> Residual for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array1<f64>>,
{
    /// Invoke the mutable residual closure at the supplied finite design vector.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self(point)
    }
}

/// Differentiate a residual vector, using one row per residual and one column per design variable.
pub trait Jacobian {
    /// Return a finite `(residual_count, point.len())` matrix at the supplied finite design.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array2<f64>>;
}

impl<F> Jacobian for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array2<f64>>,
{
    /// Invoke the mutable analytic-Jacobian closure at the supplied finite design vector.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array2<f64>> {
        self(point)
    }
}

/// Configure residual evaluations, derivative accuracy, stopping tests, and diagnostic retention.
#[derive(Clone, Debug)]
pub struct LeastSquaresOptions {
    /// Maximum attempted steps, including rejected trials. Zero evaluates only the initial residual.
    pub max_iterations: usize,
    /// Hard residual-call cap, including numerical Jacobian probes. None means no call cap.
    pub max_evaluations: Option<usize>,
    /// Nonnegative tolerance for `max(abs(Jᵀr))`. This is the only successful stop test.
    pub gradient_tolerance: f64,
    /// Nonnegative relative displacement threshold. A small nonstationary step reports stagnation.
    pub step_tolerance: f64,
    /// Positive relative step for central finite differences when no analytic Jacobian is supplied.
    pub jacobian_step: f64,
    /// Positive relative singular-value threshold for minimum-norm linear residual solves.
    pub rank_tolerance: f64,
    /// Retain selected attempted-step records. Progress observation does not require history.
    pub retain_history: bool,
    /// Positive spacing for retained records. The first and latest attempts are also selected.
    pub history_stride: usize,
    /// Positive optional cap retaining the latest selected records.
    pub history_limit: Option<usize>,
}

impl Default for LeastSquaresOptions {
    /// Return 100 attempted steps, 1e-8 stationarity tolerance, and central numerical derivatives.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: None,
            gradient_tolerance: 1e-8,
            step_tolerance: 1e-12,
            jacobian_step: f64::EPSILON.cbrt(),
            rank_tolerance: 1e-12,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl LeastSquaresOptions {
    /// Validate finite numerical controls, positive rank/derivative steps, and retention dimensions.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("gradient_tolerance", self.gradient_tolerance),
            ("step_tolerance", self.step_tolerance),
        ] {
            if !value.is_finite() || value < 0.0 {
                return invalid(&format!("{name} must be finite and nonnegative"));
            }
        }
        for (name, value) in [
            ("jacobian_step", self.jacobian_step),
            ("rank_tolerance", self.rank_tolerance),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return invalid(&format!("{name} must be finite and positive"));
            }
        }
        if self.rank_tolerance >= 1.0 || self.history_stride == 0 || self.history_limit == Some(0) {
            return invalid(
                "rank_tolerance must be below one; history spacing and an optional cap must be positive",
            );
        }
        Ok(())
    }
}

/// Configure Gauss-Newton directions and Armijo backtracking.
#[derive(Clone, Debug)]
pub struct GaussNewtonOptions {
    /// Common residual, derivative, budget, and diagnostic controls.
    pub common: LeastSquaresOptions,
    /// Maximum backtracking contractions after the initial full trial.
    pub max_backtracks: usize,
    /// Required fraction of first-order predicted decrease, strictly between zero and one.
    pub sufficient_decrease_fraction: f64,
    /// Trial-step contraction, strictly between zero and one.
    pub step_contraction_factor: f64,
}

impl Default for GaussNewtonOptions {
    /// Return common defaults and up to 30 half-step Armijo contractions.
    fn default() -> Self {
        Self {
            common: LeastSquaresOptions::default(),
            max_backtracks: 30,
            sufficient_decrease_fraction: 1e-4,
            step_contraction_factor: 0.5,
        }
    }
}

impl GaussNewtonOptions {
    /// Validate common controls and open-unit-interval Armijo/backtracking fractions.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        for (name, value) in [
            (
                "sufficient_decrease_fraction",
                self.sufficient_decrease_fraction,
            ),
            ("step_contraction_factor", self.step_contraction_factor),
        ] {
            if !value.is_finite() || value <= 0.0 || value >= 1.0 {
                return invalid(&format!("{name} must lie strictly between zero and one"));
            }
        }
        Ok(())
    }
}

/// Configure Levenberg-Marquardt model agreement and adaptive positive damping.
///
/// Damping penalizes step length. Large damping shortens uncertain linearized steps.
#[derive(Clone, Debug)]
pub struct LevenbergMarquardtOptions {
    /// Common residual, derivative, budget, and diagnostic controls.
    pub common: LeastSquaresOptions,
    /// Positive initial coefficient of the squared-step penalty.
    pub initial_damping: f64,
    /// Positive lower damping limit.
    pub minimum_damping: f64,
    /// Finite upper damping limit, at least the initial damping.
    pub maximum_damping: f64,
    /// Multiplier greater than one after poor model agreement.
    pub damping_increase: f64,
    /// Multiplier strictly between zero and one after strong model agreement.
    pub damping_decrease: f64,
    /// Minimum actual/predicted reduction ratio for acceptance, in `[0,0.25)`.
    /// This upper limit keeps every rejected ordinary trial in the damping-increase regime.
    pub acceptance_threshold: f64,
}

impl Default for LevenbergMarquardtOptions {
    /// Return common defaults, damping 1e-3, and fourfold/twofold damping adjustments.
    fn default() -> Self {
        Self {
            common: LeastSquaresOptions::default(),
            initial_damping: 1e-3,
            minimum_damping: 1e-15,
            maximum_damping: 1e15,
            damping_increase: 4.0,
            damping_decrease: 0.5,
            acceptance_threshold: 1e-4,
        }
    }
}

impl LevenbergMarquardtOptions {
    /// Validate common controls, ordered positive damping, and model-agreement fractions.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        if [
            self.initial_damping,
            self.minimum_damping,
            self.maximum_damping,
            self.damping_increase,
            self.damping_decrease,
            self.acceptance_threshold,
        ]
        .iter()
        .any(|v| !v.is_finite())
            || self.minimum_damping <= 0.0
            || self.initial_damping < self.minimum_damping
            || self.maximum_damping < self.initial_damping
            || self.damping_increase <= 1.0
            || self.damping_decrease <= 0.0
            || self.damping_decrease >= 1.0
            || !(0.0..0.25).contains(&self.acceptance_threshold)
        {
            return invalid(
                "damping must be positive and ordered; adjustment and acceptance fractions must satisfy their documented domains",
            );
        }
        Ok(())
    }
}

/// Store one evaluated nonlinear residual trial, including a rejected trial.
#[derive(Clone, Debug)]
pub struct LeastSquaresTrial {
    /// Trial design in original coordinates.
    pub point: Array1<f64>,
    /// Half the squared residual norm at the trial design.
    pub objective_value: f64,
    /// Multiplier applied to the local linearized direction.
    pub step_size: f64,
}

/// Store the linearized model and acceptance evidence of one attempted residual step.
#[derive(Clone, Debug)]
pub struct LeastSquaresIteration {
    /// One-based attempted-step count, including a rejected or budget-interrupted search.
    pub iteration: usize,
    /// Design at which this residual model was built.
    pub starting_point: Array1<f64>,
    /// Retained design after this attempt.
    pub point: Array1<f64>,
    /// Half the squared residual norm at the retained design.
    pub objective_value: f64,
    /// Residual vector at the starting design.
    pub residuals: Array1<f64>,
    /// Residual Jacobian at the starting design.
    pub jacobian: Array2<f64>,
    /// Objective gradient `Jᵀr` at the starting design.
    pub gradient: Array1<f64>,
    /// Direction from the singular-value residual solve.
    pub search_direction: Array1<f64>,
    /// Accepted direction multiplier, or zero when no trial was accepted.
    pub step_size: f64,
    /// True only when actual decrease and the method's acceptance test passed.
    pub step_accepted: bool,
    /// Numerical rank of the undamped residual Jacobian.
    pub jacobian_rank: usize,
    /// Positive damping for Levenberg-Marquardt, absent for Gauss-Newton.
    pub damping: Option<f64>,
    /// Next damping after observing model agreement, when applicable.
    pub next_damping: Option<f64>,
    /// Linear residual-model reduction for the full direction, when finite.
    pub predicted_reduction: Option<f64>,
    /// Actual retained reduction, zero on rejection.
    pub actual_reduction: f64,
    /// Actual/predicted reduction ratio for Levenberg-Marquardt, when defined and finite.
    pub agreement_ratio: Option<f64>,
    /// All evaluated trials for this attempt. Empty if the residual budget prevented evaluation.
    pub trials: Vec<LeastSquaresTrial>,
    /// Residual calls and attempted Jacobian calculations through this attempt.
    pub counts: EvaluationCounts,
    /// Seconds since this solver call began.
    pub elapsed_seconds: f64,
}

/// Observe each attempted step and return true to stop. Mutable local state is allowed.
pub type LeastSquaresProgressCallback<'a> = dyn FnMut(&LeastSquaresIteration) -> bool + 'a;

/// Return a residual-based local solution with numerical evidence and optional history.
///
/// Success certifies only first-order stationarity within `gradient_tolerance`.
/// A stationary residual objective can have nonzero residuals or be a nonminimum stationary point.
#[derive(Clone, Debug)]
pub struct LeastSquaresResult {
    /// Finite retained design in unconstrained coordinates.
    pub point: Array1<f64>,
    /// Last residual vector, absent only if no initial residual call was permitted.
    pub final_residuals: Option<Array1<f64>>,
    /// Half the squared residual norm, absent only before initial evaluation.
    pub objective_value: Option<f64>,
    /// Validated finite initial design.
    pub initial_point: Array1<f64>,
    /// Initial residual objective, absent before initial evaluation.
    pub initial_objective_value: Option<f64>,
    /// Explicit termination reason, independent of diagnostic retention.
    pub status: OptimizationStatus,
    /// True only when a finite endpoint residual gradient meets the configured tolerance.
    pub success: bool,
    /// Explanation of the residual-gradient or failure evidence.
    pub message: String,
    /// Number of attempted steps, including rejected steps and interrupted searches.
    pub n_iterations: usize,
    /// Objective counts are residual calls. Gradient counts are Jacobian attempts.
    /// Subproblem counts include every attempted singular-value residual-model solve.
    pub counts: EvaluationCounts,
    /// Endpoint `max(abs(Jᵀr))`; absent if the endpoint Jacobian could not be calculated.
    pub gradient_norm: Option<f64>,
    /// Numerical rank of the final available endpoint Jacobian.
    pub jacobian_rank: Option<usize>,
    /// Seconds for the complete call, including callbacks.
    pub elapsed_seconds: f64,
    /// Selected attempted-step records. Empty when retention is disabled.
    pub history: Vec<LeastSquaresIteration>,
}

/// Select the local step and acceptance mechanism while sharing residual accounting.
enum Method<'a> {
    GaussNewton(&'a GaussNewtonOptions),
    LevenbergMarquardt(&'a LevenbergMarquardtOptions),
}

/// Count callback work and enforce the fixed residual dimension and hard residual-call cap.
struct Evaluator<'a> {
    residual: &'a mut dyn Residual,
    limit: Option<usize>,
    width: Option<usize>,
    counts: EvaluationCounts,
}

/// Distinguish incomplete numerical differentiation from invalid callback values.
enum Derivative {
    Ready(Array2<f64>),
    Budget,
    Unrepresentable,
}

impl Evaluator<'_> {
    /// Evaluate one finite residual vector, or return None before exceeding the residual-call cap.
    fn residual(&mut self, point: &Array1<f64>) -> Result<Option<Array1<f64>>> {
        if self
            .limit
            .is_some_and(|limit| self.counts.objective >= limit)
        {
            return Ok(None);
        }
        self.counts.objective += 1;
        let residual = self.residual.evaluate(point.view())?;
        if residual.is_empty()
            || self.width.is_some_and(|width| width != residual.len())
            || residual.iter().any(|v| !v.is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "residual must return a fixed nonempty finite vector".into(),
            ));
        }
        self.width = Some(residual.len());
        Ok(Some(residual))
    }

    /// Evaluate an analytic Jacobian or form central differences from two representable probes per coordinate.
    fn jacobian(
        &mut self,
        point: &Array1<f64>,
        analytic: &mut Option<&mut dyn Jacobian>,
        step: f64,
    ) -> Result<Derivative> {
        self.counts.gradient += 1;
        let m = self.width.expect("the initial residual defines its width");
        if let Some(analytic) = analytic.as_deref_mut() {
            let matrix = analytic.evaluate(point.view())?;
            if matrix.dim() != (m, point.len()) || matrix.iter().any(|v| !v.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "Jacobian must be finite with one residual per row and one variable per column"
                        .into(),
                ));
            }
            return Ok(Derivative::Ready(matrix));
        }
        let mut matrix = Array2::zeros((m, point.len()));
        for j in 0..point.len() {
            let h = step * point[j].abs().max(1.0);
            let low = point[j] - h;
            let high = point[j] + h;
            if !low.is_finite()
                || !high.is_finite()
                || low == point[j]
                || high == point[j]
                || !(high - low).is_finite()
            {
                return Ok(Derivative::Unrepresentable);
            }
            let mut trial = point.clone();
            trial[j] = low;
            let Some(left) = self.residual(&trial)? else {
                return Ok(Derivative::Budget);
            };
            trial[j] = high;
            let Some(right) = self.residual(&trial)? else {
                return Ok(Derivative::Budget);
            };
            for i in 0..m {
                matrix[(i, j)] = (right[i] - left[i]) / (high - low);
            }
        }
        if matrix.iter().any(|v: &f64| !v.is_finite()) {
            return Ok(Derivative::Unrepresentable);
        }
        Ok(Derivative::Ready(matrix))
    }
}

/// Minimize `0.5 * ||r(x)||²` with Gauss-Newton directions and Armijo backtracking.
///
/// # Inputs and outputs
/// Supply a mutable finite residual callback, one finite starting vector, and validated options.
/// An optional analytic Jacobian avoids numerical residual probes.
/// The optional progress callback observes each attempt and returns true to stop.
/// Return the retained design, residuals, stationarity evidence, counts, time, and optional history.
/// Invalid inputs or callback values return `Err`. Budget exhaustion returns an ordinary result.
///
/// # Theory and limits
/// Linearize residuals as `r(x+p) ≈ r(x)+Jp` and solve `min ||Jp+r||` by singular values.
/// Rank-deficient and underdetermined Jacobians use the minimum-norm retained-rank direction.
/// Armijo backtracking requires strict actual decrease and sufficient predicted decrease.
/// Success requires small `Jᵀr`; a small step alone reports stagnation.
/// This unconstrained local method does not prove a global minimum or zero residuals.
pub fn gauss_newton(
    residual: &mut dyn Residual,
    initial_point: ArrayView1<'_, f64>,
    options: &GaussNewtonOptions,
    jacobian: Option<&mut dyn Jacobian>,
    progress: Option<&mut LeastSquaresProgressCallback<'_>>,
) -> Result<LeastSquaresResult> {
    options.validate()?;
    solve(
        residual,
        initial_point,
        &options.common,
        Method::GaussNewton(options),
        jacobian,
        progress,
    )
}

/// Minimize `0.5 * ||r(x)||²` with adaptive Levenberg-Marquardt damping.
///
/// # Inputs and outputs
/// Supply the same finite unconstrained residual/Jacobian contract as `gauss_newton`.
/// Return endpoint stationarity evidence, residual-call counts, and optional model-agreement history.
/// Invalid inputs or callback values return `Err`; budgets and arithmetic stops remain explicit results.
///
/// # Theory and limits
/// Solve the augmented least-squares model `[J; sqrt(damping) I]p = [-r; 0]` by singular values.
/// Added identity rows penalize step length without forming the less stable matrix `JᵀJ`.
/// Compare actual and linear-model reduction, accept improvement, and adapt positive damping.
/// Large damping approaches a short gradient step. Small damping approaches Gauss-Newton.
/// Only endpoint `Jᵀr` stationarity permits success, even after the final allowed attempt.
pub fn levenberg_marquardt(
    residual: &mut dyn Residual,
    initial_point: ArrayView1<'_, f64>,
    options: &LevenbergMarquardtOptions,
    jacobian: Option<&mut dyn Jacobian>,
    progress: Option<&mut LeastSquaresProgressCallback<'_>>,
) -> Result<LeastSquaresResult> {
    options.validate()?;
    solve(
        residual,
        initial_point,
        &options.common,
        Method::LevenbergMarquardt(options),
        jacobian,
        progress,
    )
}

/// Return a typed configuration error with a concise explanation.
fn invalid<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}

/// Calculate half a finite squared residual norm with scaled norm accumulation.
fn cost(residual: &Array1<f64>) -> Option<f64> {
    let norm = residual
        .iter()
        .fold(0.0_f64, |norm, &value| norm.hypot(value));
    let value = (norm / std::f64::consts::SQRT_2).powi(2);
    value.is_finite().then_some(value)
}

/// Return a finite infinity norm, or infinity when an arithmetic entry is nonfinite.
fn infinity_norm(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(0.0, |norm, value| {
        if value.is_finite() {
            norm.max(value.abs())
        } else {
            f64::INFINITY
        }
    })
}

/// Solve the direct or augmented residual model and return the undamped numerical Jacobian rank.
fn linear_step(
    jacobian: &Array2<f64>,
    residual: &Array1<f64>,
    damping: Option<f64>,
    tolerance: f64,
) -> Option<(Array1<f64>, usize)> {
    let m = jacobian.nrows();
    let n = jacobian.ncols();
    let matrix_scale = infinity_norm(jacobian.iter().copied());
    let matrix_scale = if matrix_scale > 0.0 {
        matrix_scale
    } else {
        1.0
    };
    let matrix = DMatrix::from_fn(m, n, |i, j| jacobian[(i, j)] / matrix_scale);
    let svd = matrix.clone().svd(true, true);
    let cutoff = tolerance * svd.singular_values.max();
    let rank = svd
        .singular_values
        .iter()
        .filter(|&&value| value > cutoff)
        .count();
    let values = if let Some(damping) = damping {
        let scale = matrix_scale.max(damping.sqrt());
        let augmented = DMatrix::from_fn(m + n, n, |i, j| {
            if i < m {
                jacobian[(i, j)] / scale
            } else if i - m == j {
                damping.sqrt() / scale
            } else {
                0.0
            }
        });
        let rhs = DVector::from_fn(m + n, |i, _| if i < m { -residual[i] / scale } else { 0.0 });
        if rhs.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let factor = augmented.svd(true, true);
        let threshold = tolerance * factor.singular_values.max();
        factor.solve(&rhs, threshold).ok()?
    } else {
        let target = DVector::from_iterator(m, residual.iter().map(|&v| -v / matrix_scale));
        if target.iter().any(|v| !v.is_finite()) {
            return None;
        }
        svd.solve(&target, cutoff).ok()?
    };
    values
        .iter()
        .all(|v| v.is_finite())
        .then(|| (Array1::from_iter(values.iter().copied()), rank))
}

/// Apply common residual accounting while keeping the two acceptance algorithms explicit.
fn solve(
    residual: &mut dyn Residual,
    initial_point: ArrayView1<'_, f64>,
    options: &LeastSquaresOptions,
    method: Method<'_>,
    mut analytic: Option<&mut dyn Jacobian>,
    mut progress: Option<&mut LeastSquaresProgressCallback<'_>>,
) -> Result<LeastSquaresResult> {
    let started = Instant::now();
    if initial_point.is_empty() || initial_point.iter().any(|v| !v.is_finite()) {
        return invalid("initial_point must be a nonempty finite vector");
    }
    let mut evaluator = Evaluator {
        residual,
        limit: options.max_evaluations,
        width: None,
        counts: EvaluationCounts::default(),
    };
    let mut result = LeastSquaresResult {
        point: initial_point.to_owned(),
        final_residuals: None,
        objective_value: None,
        initial_point: initial_point.to_owned(),
        initial_objective_value: None,
        status: OptimizationStatus::MaxIterations,
        success: false,
        message: "The attempted-step budget was exhausted without endpoint stationarity evidence."
            .into(),
        n_iterations: 0,
        counts: EvaluationCounts::default(),
        gradient_norm: None,
        jacobian_rank: None,
        elapsed_seconds: 0.0,
        history: Vec::new(),
    };
    let Some(mut residuals) = evaluator.residual(&result.point)? else {
        result.status = OptimizationStatus::MaxEvaluations;
        result.message = "The residual-call budget prevented initial evaluation.".into();
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };
    let Some(mut value) = cost(&residuals) else {
        result.status = OptimizationStatus::NumericalError;
        result.message = "The initial squared residual norm overflowed.".into();
        result.final_residuals = Some(residuals);
        result.counts = evaluator.counts;
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };
    result.initial_objective_value = Some(value);
    let mut current_jacobian = None;
    let mut damping = match method {
        Method::GaussNewton(_) => None,
        Method::LevenbergMarquardt(controls) => Some(controls.initial_damping),
    };
    let mut stagnant = false;
    if options.max_iterations > 0 {
        loop {
            if current_jacobian.is_none() {
                match evaluator.jacobian(&result.point, &mut analytic, options.jacobian_step)? {
                    Derivative::Ready(matrix) => current_jacobian = Some(matrix),
                    Derivative::Budget => {
                        result.status = OptimizationStatus::MaxEvaluations;
                        result.message="The residual budget interrupted an endpoint Jacobian; stationarity is unavailable.".into();
                        result.gradient_norm = None;
                        result.jacobian_rank = None;
                        break;
                    }
                    Derivative::Unrepresentable => {
                        result.status = OptimizationStatus::NumericalError;
                        result.message="Central Jacobian probes or derivative arithmetic are not representable; rescale the residual model.".into();
                        result.gradient_norm = None;
                        result.jacobian_rank = None;
                        break;
                    }
                }
            }
            let jacobian = current_jacobian
                .as_ref()
                .expect("the current endpoint has a Jacobian");
            let gradient = jacobian.t().dot(&residuals);
            let norm = infinity_norm(gradient.iter().copied());
            result.gradient_norm = norm.is_finite().then_some(norm);
            if !norm.is_finite() {
                result.status = OptimizationStatus::NumericalError;
                result.message = "The residual gradient overflowed.".into();
                break;
            }
            evaluator.counts.subproblems += 1;
            let Some((direction, rank)) =
                linear_step(jacobian, &residuals, damping, options.rank_tolerance)
            else {
                result.status = OptimizationStatus::NumericalError;
                result.message =
                    "The singular-value residual solve did not produce a finite direction.".into();
                break;
            };
            result.jacobian_rank = Some(rank);
            if norm <= options.gradient_tolerance {
                result.status = OptimizationStatus::Converged;
                result.message =
                    "The finite endpoint residual gradient J^T r is within tolerance.".into();
                break;
            }
            if stagnant {
                result.status = OptimizationStatus::Stalled;
                result.message="The step stagnated while the endpoint residual gradient remained nonstationary.".into();
                break;
            }
            if result.n_iterations >= options.max_iterations {
                break;
            }
            let directional = gradient.dot(&direction);
            if !directional.is_finite() || directional >= 0.0 {
                result.status = OptimizationStatus::NoFeasibleStep;
                result.message =
                    "The retained-rank residual model did not provide a finite descent direction."
                        .into();
                break;
            }
            result.n_iterations += 1;
            let starting_point = result.point.clone();
            let starting_value = value;
            let starting_residuals = residuals.clone();
            let mut trials = Vec::new();
            let mut accepted = false;
            let mut step_size = 0.0;
            let mut budget = false;
            let mut numerical = false;
            let mut unrepresentable = false;
            let linear_change = jacobian.dot(&direction);
            let predicted = -directional - 0.5 * linear_change.dot(&linear_change);
            let mut agreement = None;
            let mut next_damping = damping;
            match method {
                Method::GaussNewton(controls) => {
                    let mut scale = 1.0;
                    for backtrack in 0..=controls.max_backtracks {
                        let trial = &result.point + &(&direction * scale);
                        if trial.iter().any(|v| !v.is_finite()) {
                            numerical = true;
                            break;
                        }
                        if trial == result.point {
                            unrepresentable = true;
                            break;
                        }
                        let Some(trial_residuals) = evaluator.residual(&trial)? else {
                            budget = true;
                            break;
                        };
                        let Some(trial_value) = cost(&trial_residuals) else {
                            numerical = true;
                            break;
                        };
                        trials.push(LeastSquaresTrial {
                            point: trial.clone(),
                            objective_value: trial_value,
                            step_size: scale,
                        });
                        if trial_value < value
                            && trial_value
                                <= value
                                    + controls.sufficient_decrease_fraction * scale * directional
                        {
                            result.point = trial;
                            value = trial_value;
                            residuals = trial_residuals;
                            accepted = true;
                            step_size = scale;
                            break;
                        }
                        if backtrack < controls.max_backtracks {
                            scale *= controls.step_contraction_factor;
                        }
                    }
                }
                Method::LevenbergMarquardt(controls) => {
                    let trial = &result.point + &direction;
                    if trial.iter().any(|v| !v.is_finite()) || !predicted.is_finite() {
                        numerical = true;
                    } else if trial == result.point {
                        unrepresentable = true;
                    } else if let Some(trial_residuals) = evaluator.residual(&trial)? {
                        if let Some(trial_value) = cost(&trial_residuals) {
                            trials.push(LeastSquaresTrial {
                                point: trial.clone(),
                                objective_value: trial_value,
                                step_size: 1.0,
                            });
                            let actual = value - trial_value;
                            let ratio = if predicted > 0.0 {
                                actual / predicted
                            } else {
                                f64::NEG_INFINITY
                            };
                            agreement = ratio.is_finite().then_some(ratio);
                            let mu = damping.expect("the damped method has positive damping");
                            if ratio < 0.25 {
                                next_damping = Some(
                                    (mu * controls.damping_increase).min(controls.maximum_damping),
                                );
                            } else if ratio > 0.75 {
                                next_damping = Some(
                                    (mu * controls.damping_decrease).max(controls.minimum_damping),
                                );
                            }
                            if actual > 0.0 && ratio > controls.acceptance_threshold {
                                result.point = trial;
                                value = trial_value;
                                residuals = trial_residuals;
                                accepted = true;
                                step_size = 1.0;
                            }
                        } else {
                            numerical = true;
                        }
                    } else {
                        budget = true;
                    }
                }
            }
            let displacement = (&result.point - &starting_point)
                .iter()
                .fold(0.0_f64, |norm, &v| norm.hypot(v));
            let point_norm = starting_point
                .iter()
                .fold(0.0_f64, |norm, &v| norm.hypot(v));
            let record = LeastSquaresIteration {
                iteration: result.n_iterations,
                starting_point,
                point: result.point.clone(),
                objective_value: value,
                residuals: starting_residuals,
                jacobian: jacobian.clone(),
                gradient,
                search_direction: direction.clone(),
                step_size,
                step_accepted: accepted,
                jacobian_rank: rank,
                damping,
                next_damping,
                predicted_reduction: predicted.is_finite().then_some(predicted),
                actual_reduction: starting_value - value,
                agreement_ratio: agreement,
                trials,
                counts: evaluator.counts,
                elapsed_seconds: started.elapsed().as_secs_f64(),
            };
            let stopped = progress
                .as_deref_mut()
                .is_some_and(|callback| callback(&record));
            retain_history(&mut result.history, record, options);
            if accepted {
                current_jacobian = None;
                result.gradient_norm = None;
                result.jacobian_rank = None;
                stagnant = displacement <= options.step_tolerance * (1.0 + point_norm);
            }
            if budget {
                result.status = OptimizationStatus::MaxEvaluations;
                result.message = "The hard residual-call cap interrupted trial evaluation.".into();
                break;
            }
            if numerical {
                result.status = OptimizationStatus::NumericalError;
                result.message =
                    "The trial design, residual cost, or reduction arithmetic overflowed.".into();
                break;
            }
            if unrepresentable {
                result.status = OptimizationStatus::NoRepresentableProgress;
                result.message =
                    "The proposed residual step cannot change the represented point.".into();
                break;
            }
            if stopped {
                result.status = OptimizationStatus::Stopped;
                result.message = "The progress callback requested termination.".into();
                break;
            }
            match method {
                Method::GaussNewton(_) => {
                    if !accepted {
                        result.status = OptimizationStatus::NoFeasibleStep;
                        result.message =
                            "Armijo backtracking found no strictly decreasing residual trial."
                                .into();
                        break;
                    }
                }
                Method::LevenbergMarquardt(controls) => {
                    if !accepted
                        && next_damping == Some(controls.maximum_damping)
                        && damping == next_damping
                    {
                        result.status = OptimizationStatus::Stalled;
                        result.message =
                            "Maximum damping could not improve a nonstationary residual objective."
                                .into();
                        break;
                    }
                    if !accepted
                        && direction.iter().fold(0.0_f64, |norm, &v| norm.hypot(v))
                            <= options.step_tolerance * (1.0 + point_norm)
                    {
                        result.status = OptimizationStatus::Stalled;
                        result.message="Damping reduced a rejected step below the displacement threshold without stationarity.".into();
                        break;
                    }
                }
            }
            damping = next_damping;
        }
    }
    result.final_residuals = Some(residuals);
    result.objective_value = Some(value);
    result.counts = evaluator.counts;
    result.success = result.status == OptimizationStatus::Converged
        && result
            .gradient_norm
            .is_some_and(|norm| norm <= options.gradient_tolerance);
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Keep first, stride-aligned, and latest records, then apply the optional recent-record cap.
fn retain_history(
    history: &mut Vec<LeastSquaresIteration>,
    record: LeastSquaresIteration,
    options: &LeastSquaresOptions,
) {
    if !options.retain_history {
        return;
    }
    if history
        .last()
        .is_some_and(|last| last.iteration != 1 && last.iteration % options.history_stride != 0)
    {
        history.pop();
    }
    history.push(record);
    if let Some(limit) = options.history_limit
        && history.len() > limit
    {
        history.drain(..history.len() - limit);
    }
}
