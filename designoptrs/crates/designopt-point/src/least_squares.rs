//! Minimize half the squared residual norm with native Gauss-Newton or adaptive damping.
//!
//! Residual callbacks evaluate one finite design vector. Jacobian rows contain residual derivatives.
//! Success requires a small residual gradient `J^Tr`, including at the final accepted point.
//! Singular-value decomposition solves linear residual models without forming normal equations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use crate::differentiation::{
    CoordinateControl, VectorFunction, bounded_step_point, finite_difference_jacobian, is_descent,
    maximum_step, project_direction, projected_gradient, stable_norm, validate_domain,
};
use crate::{EvaluationBudget, EvaluationLedger, PointBounds};
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::{EvaluationCounts, OptimizationStatus};

/// Evaluate a fixed, nonempty finite residual vector at one finite design vector.
///
/// The minimized objective is `0.5 * residual^Tresidual`. Mutable local state is allowed.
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
    /// Maximum completed steps, including rejected trials. Zero evaluates only the initial residual.
    pub max_iterations: usize,
    /// Hard residual-call cap, including numerical Jacobian probes. None means no call cap.
    pub max_evaluations: Option<usize>,
    /// Nonnegative projected-gradient tolerance, scaled by max(1, initial projected norm).
    pub gradient_tolerance: f64,
    /// Nonnegative relative displacement threshold. A small nonstationary step reports stagnation.
    pub step_tolerance: f64,
    /// Positive relative step for bounded three-point differences when no analytic Jacobian is supplied.
    pub jacobian_step: f64,
    /// Relative singular-value threshold in `(0, 1)` for minimum-norm linear residual solves.
    /// `None` uses `max(rows, columns) * EPSILON` of each solved matrix, the usual pseudoinverse rule and
    /// the NumPy `lstsq` rule `rcond=None`. A singular value at or below the threshold times the
    /// largest singular value counts as zero.
    pub rank_tolerance: Option<f64>,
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
            rank_tolerance: None,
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
        if !self.jacobian_step.is_finite() || self.jacobian_step <= 0.0 {
            return invalid("jacobian_step must be finite and positive");
        }
        if self
            .rank_tolerance
            .is_some_and(|value| !value.is_finite() || value <= 0.0 || value >= 1.0)
        {
            return invalid("rank_tolerance must lie strictly between zero and one");
        }
        if self.history_stride == 0 || self.history_limit == Some(0) {
            return invalid("history spacing and an optional cap must be positive");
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
    /// One-based completed iteration, including a completed rejected search.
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
    /// Objective gradient `J^Tr` at the starting design.
    pub gradient: Array1<f64>,
    /// Free-coordinate residual direction, or the projected-gradient fallback.
    pub search_direction: Array1<f64>,
    /// Accepted direction multiplier, or zero when no trial was accepted.
    pub step_size: f64,
    /// True when the method accepted its trial. Gauss-Newton permits Armijo equality.
    pub step_accepted: bool,
    /// A non-descent Gauss-Newton model was replaced by projected-gradient motion.
    pub descent_fallback: bool,
    /// Numerical rank of the undamped residual Jacobian.
    pub jacobian_rank: usize,
    /// Positive damping for Levenberg-Marquardt, absent for Gauss-Newton.
    pub damping: Option<f64>,
    /// Next damping after observing model agreement, when applicable.
    pub next_damping: Option<f64>,
    /// Linear residual-model reduction for the bounded trial displacement, when finite.
    pub predicted_reduction: Option<f64>,
    /// Starting objective minus the final trial objective, including rejected trials.
    pub actual_reduction: f64,
    /// Levenberg-Marquardt agreement ratio. Nonpositive prediction uses negative infinity.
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
    /// Finite retained design inside the optional bounds.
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
    /// Solver termination before any later final qualification.
    pub solver_status: OptimizationStatus,
    /// Feasibility is unavailable until an initial residual observation exists.
    pub feasible: Option<bool>,
    /// True only when a finite endpoint residual gradient meets the configured tolerance.
    pub success: bool,
    /// Explanation of the residual-gradient or failure evidence.
    pub message: String,
    /// Number of completed steps, including rejected steps. Interrupted searches are excluded.
    pub n_iterations: usize,
    /// Objective counts are residual calls. Gradient counts are Jacobian attempts.
    /// Subproblem counts include every attempted singular-value residual-model solve.
    pub counts: EvaluationCounts,
    /// Endpoint projected-gradient infinity norm; absent before a matching Jacobian is available.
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
    ledger: EvaluationLedger,
    width: Option<usize>,
    counts: EvaluationCounts,
}

/// Distinguish an interrupted numerical Jacobian from a completed finite matrix.
enum Derivative {
    Ready(Array2<f64>),
    Budget,
}

impl Evaluator<'_> {
    /// Evaluate one trial as a one-row physical residual batch.
    fn residual(&mut self, point: &Array1<f64>) -> Result<Option<Array1<f64>>> {
        let rows = point.view().insert_axis(ndarray::Axis(0));
        Ok(self
            .residual_batch(rows)?
            .map(|values| values.row(0).to_owned()))
    }

    /// Admit all residual rows, then count each actual callback before invocation.
    /// A denied explicit Jacobian batch invokes no residual callback and adds no row.
    fn residual_batch(&mut self, points: ArrayView2<'_, f64>) -> Result<Option<Array2<f64>>> {
        let Ok(mut reservation) = self.ledger.reserve(points.nrows(), 0) else {
            return Ok(None);
        };
        let mut rows = Vec::with_capacity(points.nrows());
        for point in points.rows() {
            reservation.begin_objective(1)?;
            let work = self.ledger.counts();
            self.counts.objective = work.objective;
            self.counts.objective_batches = work.objective_batches;
            self.counts.constraints = work.constraints;
            self.counts.constraint_batches = work.constraint_batches;
            let residual = self.residual.evaluate(point)?;
            if residual.is_empty()
                || self.width.is_some_and(|width| width != residual.len())
                || residual.iter().any(|value| !value.is_finite())
            {
                return Err(DesignOptError::Evaluation(
                    "residual must return a fixed nonempty finite vector".into(),
                ));
            }
            self.width = Some(residual.len());
            rows.push(residual);
        }
        Ok(Some(Array2::from_shape_fn(
            (points.nrows(), self.width.unwrap_or(0)),
            |(i, j)| rows[i][j],
        )))
    }

    /// Evaluate an analytic Jacobian or bounded nominal differences, reusing the residual at the center.
    ///
    /// Count a Jacobian attempt before its probes, including an attempt interrupted by the row budget.
    fn jacobian(
        &mut self,
        point: &Array1<f64>,
        residuals: &Array1<f64>,
        bounds: &PointBounds,
        analytic: &mut Option<&mut dyn Jacobian>,
        step: f64,
    ) -> Result<Derivative> {
        self.counts.gradient += 1;
        let m = self.width.expect("initial residual width");
        if let Some(callback) = analytic.as_deref_mut() {
            let matrix = callback.evaluate(point.view())?;
            if matrix.dim() != (m, point.len()) || matrix.iter().any(|v| !v.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "Jacobian must be finite with shape residuals by variables".into(),
                ));
            }
            return Ok(Derivative::Ready(matrix));
        }
        let mut function = ResidualProbeBatch { evaluator: self };
        let computed = finite_difference_jacobian(
            &mut function,
            point.view(),
            Some(bounds),
            &CoordinateControl::Scalar(step),
            &CoordinateControl::Scalar(1.0),
            Some(residuals.view()),
        );
        if self.ledger.exhausted() {
            Ok(Derivative::Budget)
        } else {
            computed.map(Derivative::Ready)
        }
    }
}

/// Adapt scalar and complete stencil requests to the residual solver's physical callback boundary.
struct ResidualProbeBatch<'a, 'b> {
    evaluator: &'a mut Evaluator<'b>,
}

impl VectorFunction for ResidualProbeBatch<'_, '_> {
    /// Return one residual response, or report denied physical capacity without fabricating a response.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self.evaluator.residual(&point.to_owned())?.ok_or_else(|| {
            DesignOptError::Evaluation("residual Jacobian probe budget denied".into())
        })
    }

    /// Preflight the complete explicit Jacobian stencil before its first physical residual callback.
    fn evaluate_batch(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.evaluator.residual_batch(points)?.ok_or_else(|| {
            DesignOptError::Evaluation("residual Jacobian batch budget denied".into())
        })
    }
}

/// Minimize `0.5 * ||r(x)||^2` with Gauss-Newton directions and Armijo backtracking.
///
/// # Inputs and outputs
/// Supply a mutable finite residual callback, one finite starting vector, and validated options.
/// An optional analytic Jacobian avoids numerical residual probes.
/// The optional progress callback observes each attempt and returns true to stop.
/// Return the retained design, residuals, stationarity evidence, counts, time, and optional history.
/// Invalid inputs or callback values return `Err`. Budget exhaustion returns an ordinary result.
///
/// # Theory and limits
/// Linearize residuals as `r(x+p) ~ r(x)+Jp` and solve `min ||Jp+r||` by singular values.
/// Rank-deficient and underdetermined Jacobians use the minimum-norm retained-rank direction.
/// Armijo backtracking accepts its sufficient-decrease threshold, including equality.
/// Success requires small `J^Tr`; a small step alone reports stagnation.
/// Optional bounds restrict probes and solve only free-coordinate residual columns. No global minimum is certified.
pub fn gauss_newton(
    residual: &mut dyn Residual,
    initial_point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    options: &GaussNewtonOptions,
    jacobian: Option<&mut dyn Jacobian>,
    progress: Option<&mut LeastSquaresProgressCallback<'_>>,
) -> Result<LeastSquaresResult> {
    options.validate()?;
    solve(
        residual,
        initial_point,
        bounds,
        &options.common,
        Method::GaussNewton(options),
        jacobian,
        progress,
    )
}

/// Minimize `0.5 * ||r(x)||^2` with adaptive Levenberg-Marquardt damping.
///
/// # Inputs and outputs
/// Supply the same finite residual/Jacobian and optional-bound contract as `gauss_newton`.
/// Return endpoint stationarity evidence, residual-call counts, and optional model-agreement history.
/// Invalid inputs or callback values return `Err`; budgets and arithmetic stops remain explicit results.
///
/// # Theory and limits
/// Solve the augmented least-squares model `[J; sqrt(damping) I]p = [-r; 0]` by singular values.
/// Added identity rows penalize step length without forming the less stable matrix `J^TJ`.
/// Compare actual and linear-model reduction, accept improvement, and adapt positive damping.
/// Large damping approaches a short gradient step. Small damping approaches Gauss-Newton.
/// Endpoint projected stationarity requires a permitted verification pass. A small step requests one final verification pass.
pub fn levenberg_marquardt(
    residual: &mut dyn Residual,
    initial_point: ArrayView1<'_, f64>,
    bounds: Option<&PointBounds>,
    options: &LevenbergMarquardtOptions,
    jacobian: Option<&mut dyn Jacobian>,
    progress: Option<&mut LeastSquaresProgressCallback<'_>>,
) -> Result<LeastSquaresResult> {
    options.validate()?;
    solve(
        residual,
        initial_point,
        bounds,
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

/// Return the relative singular-value cutoff: the supplied value, or `max(rows, columns) * EPSILON`.
fn rank_cutoff(rank_tolerance: Option<f64>, rows: usize, columns: usize) -> f64 {
    rank_tolerance.unwrap_or(rows.max(columns) as f64 * f64::EPSILON)
}

/// Solve the direct or augmented residual model and return the undamped numerical Jacobian rank.
fn linear_step(
    jacobian: &Array2<f64>,
    residual: &Array1<f64>,
    damping: Option<f64>,
    rank_tolerance: Option<f64>,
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
    let cutoff = rank_cutoff(rank_tolerance, m, n) * svd.singular_values.max();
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
        let threshold = rank_cutoff(rank_tolerance, m + n, n) * factor.singular_values.max();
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
    bounds: Option<&PointBounds>,
    options: &LeastSquaresOptions,
    method: Method<'_>,
    mut analytic: Option<&mut dyn Jacobian>,
    mut progress: Option<&mut LeastSquaresProgressCallback<'_>>,
) -> Result<LeastSquaresResult> {
    let started = Instant::now();
    let bounds = bounds.map_or_else(
        || PointBounds::unbounded(initial_point.len()),
        |domain| Ok(domain.clone()),
    )?;
    validate_domain(initial_point, Some(&bounds))?;
    let mut evaluator = Evaluator {
        residual,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: options.max_evaluations,
        }),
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
        solver_status: OptimizationStatus::MaxIterations,
        feasible: None,
        success: false,
        message: "Maximum permitted residual steps reached without stationarity verification."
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
        result.solver_status = result.status;
        result.message = "The residual budget denied the initial observation.".into();
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };
    result.feasible = Some(true);
    let Some(mut value) = cost(&residuals) else {
        result.status = OptimizationStatus::NumericalError;
        result.solver_status = result.status;
        result.message = "The initial residual cost overflowed.".into();
        result.final_residuals = Some(residuals);
        result.counts = evaluator.counts;
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };
    result.initial_objective_value = Some(value);
    let mut jacobian_cache: Option<Array2<f64>> = None;
    let mut scale: Option<f64> = None;
    let mut stagnant = false;
    let mut damping = match method {
        Method::GaussNewton(_) => None,
        Method::LevenbergMarquardt(c) => Some(c.initial_damping),
    };
    while result.n_iterations < options.max_iterations || stagnant {
        if jacobian_cache.is_none() {
            match evaluator.jacobian(
                &result.point,
                &residuals,
                &bounds,
                &mut analytic,
                options.jacobian_step,
            )? {
                Derivative::Ready(matrix) => jacobian_cache = Some(matrix),
                Derivative::Budget => {
                    result.status = OptimizationStatus::MaxEvaluations;
                    result.message =
                        "The residual budget interrupted the endpoint Jacobian.".into();
                    break;
                }
            }
        }
        let jacobian = jacobian_cache
            .as_ref()
            .expect("current residual linearization");
        let gradient = jacobian.t().dot(&residuals);
        if gradient.iter().any(|g| !g.is_finite()) {
            result.status = OptimizationStatus::NumericalError;
            result.message = "The residual gradient overflowed.".into();
            break;
        }
        let (projected, blocked) = projected_gradient(&result.point, &gradient, &bounds);
        let norm = infinity_norm(projected.iter().copied());
        result.gradient_norm = Some(norm);
        let threshold = options.gradient_tolerance * *scale.get_or_insert(norm.max(1.0));
        if norm <= threshold {
            result.status = OptimizationStatus::Converged;
            result.message =
                "Projected residual gradient meets the initial-gradient-scaled threshold.".into();
            break;
        }
        if stagnant {
            result.status = OptimizationStatus::Stalled;
            result.message =
                "The step stagnated with a nonstationary projected residual gradient.".into();
            break;
        }
        let free = (0..result.point.len())
            .filter(|&i| !blocked[i] && bounds.lower()[i] < bounds.upper()[i])
            .collect::<Vec<_>>();
        let reduced = Array2::from_shape_fn((jacobian.nrows(), free.len()), |(i, j)| {
            jacobian[(i, free[j])]
        });
        evaluator.counts.subproblems += 1;
        let Some((motion, rank)) =
            linear_step(&reduced, &residuals, damping, options.rank_tolerance)
        else {
            result.status = OptimizationStatus::NumericalError;
            result.message =
                "The singular-value residual solve did not produce a finite direction.".into();
            break;
        };
        let mut direction = Array1::zeros(result.point.len());
        for (j, &i) in free.iter().enumerate() {
            direction[i] = motion[j];
        }
        let mut descent_fallback = false;
        if matches!(method, Method::GaussNewton(_)) {
            project_direction(&mut direction, &result.point, &bounds);
            descent_fallback = !is_descent(&direction, &gradient);
            if descent_fallback {
                direction = -&gradient;
                project_direction(&mut direction, &result.point, &bounds);
            }
        } else {
            project_direction(&mut direction, &result.point, &bounds);
        }
        if direction.iter().any(|v| !v.is_finite()) {
            result.status = OptimizationStatus::NumericalError;
            result.message = "The residual direction is not finite.".into();
            break;
        }
        let directional = gradient.dot(&direction);
        if matches!(method, Method::GaussNewton(_)) && !directional.is_finite() {
            result.status = OptimizationStatus::NumericalError;
            result.message = "The residual directional derivative is not finite.".into();
            break;
        }
        result.jacobian_rank = Some(rank);
        let starting_point = result.point.clone();
        let starting_value = value;
        let starting_residuals = residuals.clone();
        let mut trial_point = starting_point.clone();
        let mut trial_value = starting_value;
        let mut trial_residuals: Option<Array1<f64>> = None;
        let mut trials = Vec::new();
        let mut accepted = false;
        let mut step_size = 0.0;
        let mut budget = false;
        let mut numerical = false;
        let mut predicted = None;
        let mut agreement = None;
        let mut next_damping = damping;
        match method {
            Method::GaussNewton(controls) => {
                // The first record is known center evidence, not another callback invocation.
                trials.push(LeastSquaresTrial {
                    point: starting_point.clone(),
                    objective_value: value,
                    step_size: 0.0,
                });
                if directional < 0.0 {
                    let maximum = maximum_step(&starting_point, &direction, &bounds);
                    let mut step = 1.0_f64.min(maximum);
                    if maximum > 0.0 {
                        for _ in 0..=controls.max_backtracks {
                            trial_point =
                                bounded_line_point(&starting_point, step, &direction, &bounds);
                            let Some(observed) = evaluator.residual(&trial_point)? else {
                                budget = true;
                                break;
                            };
                            let Some(observed_value) = cost(&observed) else {
                                numerical = true;
                                break;
                            };
                            trial_value = observed_value;
                            trial_residuals = Some(observed);
                            trials.push(LeastSquaresTrial {
                                point: trial_point.clone(),
                                objective_value: trial_value,
                                step_size: step,
                            });
                            if trial_value
                                <= value
                                    + controls.sufficient_decrease_fraction * step * directional
                            {
                                accepted = true;
                                step_size = step;
                                break;
                            }
                            step *= controls.step_contraction_factor;
                        }
                    }
                }
                if accepted {
                    let endpoint =
                        bounded_step_point(&starting_point, step_size, &direction, &bounds);
                    if endpoint != trial_point {
                        let Some(observed) = evaluator.residual(&endpoint)? else {
                            result.status = OptimizationStatus::MaxEvaluations;
                            result.message =
                                "The residual budget denied the snapped endpoint.".into();
                            break;
                        };
                        let Some(observed_value) = cost(&observed) else {
                            result.status = OptimizationStatus::NumericalError;
                            result.message = "The snapped endpoint cost overflowed.".into();
                            break;
                        };
                        trial_point = endpoint;
                        trial_value = observed_value;
                        trial_residuals = Some(observed);
                    }
                }
            }
            Method::LevenbergMarquardt(controls) => {
                let fraction = maximum_step(&starting_point, &direction, &bounds).min(1.0);
                trial_point = bounded_step_point(&starting_point, fraction, &direction, &bounds);
                let actual_step = &trial_point - &starting_point;
                let Some(observed) = evaluator.residual(&trial_point)? else {
                    result.status = OptimizationStatus::MaxEvaluations;
                    result.message = "The residual budget denied the damped trial.".into();
                    break;
                };
                let Some(observed_value) = cost(&observed) else {
                    result.status = OptimizationStatus::NumericalError;
                    result.message = "The damped trial cost overflowed.".into();
                    break;
                };
                trial_value = observed_value;
                trial_residuals = Some(observed);
                trials.push(LeastSquaresTrial {
                    point: trial_point.clone(),
                    objective_value: trial_value,
                    step_size: 1.0,
                });
                let change = jacobian.dot(&actual_step);
                let reduction = -gradient.dot(&actual_step) - 0.5 * change.dot(&change);
                predicted = reduction.is_finite().then_some(reduction);
                let ratio = if reduction > 0.0 {
                    (value - trial_value) / reduction
                } else {
                    f64::NEG_INFINITY
                };
                agreement = Some(ratio);
                let mu = damping.expect("positive damping");
                if ratio < 0.25 {
                    next_damping =
                        Some((mu * controls.damping_increase).min(controls.maximum_damping));
                } else if ratio > 0.75 {
                    next_damping =
                        Some((mu * controls.damping_decrease).max(controls.minimum_damping));
                }
                accepted = value - trial_value > 0.0 && ratio > controls.acceptance_threshold;
                if accepted {
                    step_size = 1.0;
                }
            }
        }
        if budget {
            result.status = OptimizationStatus::MaxEvaluations;
            result.message =
                "The residual budget interrupted backtracking before a completed step.".into();
            break;
        }
        if numerical {
            result.status = OptimizationStatus::NumericalError;
            result.message = "The residual trial cost overflowed.".into();
            break;
        }
        let proposal_step = &trial_point - &starting_point;
        let mut endpoint = if accepted {
            trial_point.clone()
        } else {
            starting_point.clone()
        };
        let unchanged = accepted && endpoint == starting_point;
        if accepted && !unchanged {
            result.point = endpoint.clone();
            value = trial_value;
            residuals = trial_residuals.take().expect("accepted observed residual");
            result.gradient_norm = None;
            result.jacobian_rank = None;
        } else {
            endpoint = starting_point.clone();
        }
        let iteration = result.n_iterations + 1;
        let record = LeastSquaresIteration {
            iteration,
            starting_point: starting_point.clone(),
            point: endpoint.clone(),
            objective_value: value,
            residuals: starting_residuals,
            jacobian: jacobian.clone(),
            gradient,
            search_direction: if matches!(method, Method::LevenbergMarquardt(_)) {
                proposal_step.clone()
            } else {
                direction
            },
            step_size,
            step_accepted: accepted,
            descent_fallback,
            jacobian_rank: rank,
            damping,
            next_damping,
            predicted_reduction: predicted,
            actual_reduction: starting_value - trial_value,
            agreement_ratio: agreement,
            trials,
            counts: evaluator.counts,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        };
        if accepted && !unchanged {
            jacobian_cache = None;
        }
        result.n_iterations = iteration;
        let stopped = progress.as_mut().is_some_and(|callback| callback(&record));
        retain_history(&mut result.history, record, options);
        if stopped {
            result.status = OptimizationStatus::Stopped;
            result.message = "Stopped by progress callback.".into();
            break;
        }
        match method {
            Method::GaussNewton(_) => {
                if !accepted {
                    result.status = OptimizationStatus::NoFeasibleStep;
                    result.message = "Armijo search rejected every trial.".into();
                    break;
                }
                if unchanged {
                    result.status = OptimizationStatus::NoRepresentableProgress;
                    result.message =
                        "The accepted residual step cannot change stored coordinates.".into();
                    break;
                }
                stagnant = stable_norm(&(&endpoint - &starting_point))
                    <= options.step_tolerance * (1.0 + stable_norm(&starting_point));
            }
            Method::LevenbergMarquardt(controls) => {
                stagnant = stable_norm(&proposal_step)
                    <= options.step_tolerance * (1.0 + stable_norm(&starting_point));
                if !stagnant && !accepted && damping == Some(controls.maximum_damping) {
                    result.status = OptimizationStatus::NoFeasibleStep;
                    result.message = "Maximum damping admits no acceptable trial.".into();
                    break;
                }
            }
        }
        damping = next_damping;
    }
    result.final_residuals = Some(residuals);
    result.objective_value = Some(value);
    result.counts = evaluator.counts;
    result.solver_status = result.status;
    result.success =
        result.status == OptimizationStatus::Converged && result.feasible == Some(true);
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}

/// Form a clipped line trial without solver endpoint snapping.
///
/// A search records this exact design. The accepted solver endpoint may then snap to a reached face.
fn bounded_line_point(
    point: &Array1<f64>,
    step: f64,
    direction: &Array1<f64>,
    bounds: &PointBounds,
) -> Array1<f64> {
    Array1::from_iter(
        (0..point.len())
            .map(|i| (point[i] + step * direction[i]).clamp(bounds.lower()[i], bounds.upper()[i])),
    )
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
