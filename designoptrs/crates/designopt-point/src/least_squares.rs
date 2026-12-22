//! Minimize residual costs with native Gauss-Newton or adaptive damping.
//!
//! Both methods minimize `F(x) = 0.5 sum_i rho(r_i²)`, optionally inside bounds.
//! The residual vector is `r` and its Jacobian `J` has one row per residual.
//! For loss scale C, `rho(s) = C² L(s / C²)`. [`LeastSquaresLoss`] defines L.
//!
//! Iteratively reweighted least squares multiplies each residual and its Jacobian row
//! by `sqrt(w_i)`, with `w_i = rho'(r_i²)`. This preserves the exact cost gradient
//! `g = J^T (w * r)`. The model omits the Triggs radial curvature correction
//! `2 rho''(r_i²) r_i² J_i^T J_i` for each row. This term is negative semidefinite
//! wherever it exists. Omitting it keeps the model curvature positive semidefinite.
//! Each step uses the linear model `r(x + p) ≈ r + J p` on the free coordinates.
//! Below, `J` and `r` include the row weights, held fixed during each linearization.
//! Both methods test trial points with the selected cost F.
//!
//! - [`gauss_newton`] solves `J_free p = -r` in the least-squares sense, falls back to `-g` when
//!   the step is not a descent direction, and runs an Armijo backtracking search.
//! - [`levenberg_marquardt`] solves the damped model `[J_free; sqrt(mu) I] p = [-r; 0]`, shortens
//!   the step to fit the bounds, and compares the actual reduction with the reduction that the
//!   model predicts for that bounded step. It accepts a strict reduction with sufficient
//!   agreement; poor agreement raises `mu`, and strong agreement lowers it. A rejected trial reuses
//!   the residual, the Jacobian, and its rank.
//!
//! Forming `J^T J` squares the condition number, so the solvers use the singular-value
//! decomposition (SVD) of `J` instead. A relative rank threshold drops singular values that
//! rounding cannot resolve, which gives the minimum-norm step for dependent columns. The damping
//! term penalizes step length, so the method moves between Gauss-Newton steps (small `mu`) and
//! short gradient steps (large `mu`). Success requires a small projected cost gradient
//! at the returned design. A small step alone reports stagnation.
//!
//! Limits: a stationary point can have nonzero residuals or be a saddle point, and no result
//! certifies a global minimum. Cauchy and arctan can give several local minima even for
//! affine residuals.
//!
//! # Example
//!
//! Fit a constant to two zeros and one large observation. Huber loss limits
//! the contribution of the large residual to the gradient.
//!
//! ```
//! use designopt_point::least_squares::{GaussNewtonOptions, LeastSquaresLoss, gauss_newton};
//! use ndarray::{ArrayView1, array};
//!
//! let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0], x[0], x[0] - 8.0]);
//! let mut options = GaussNewtonOptions::default();
//! options.common.loss = LeastSquaresLoss::Huber;
//! let fit = gauss_newton(&mut residual, array![0.0].view(), None, &options, None, None)?;
//! assert!(fit.success);
//! assert!((fit.point[0] - 0.5).abs() < 1e-7);
//! assert_eq!(fit.outlier_count, Some(1));
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use crate::differentiation::{
    CoordinateControl, DerivativeControls, FirstDerivativeStencil, RecordedDerivative,
    VectorFunction, bounded_step_point, is_descent, jacobian_sweep, maximum_step,
    project_direction, projected_gradient, stable_norm, validate_domain,
    validate_evaluation_batch_size, validate_first_derivative_points,
};
use crate::{EvaluationBudget, EvaluationLedger, PointBounds};
use designopt_core::{DesignOptError, Result, StencilDerivativeResult};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::{EvaluationCounts, OptimizationStatus};

/// Evaluate a fixed, nonempty finite residual vector at one finite design vector.
///
/// Return raw residuals without loss weights. Mutable local state is allowed.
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

/// Select the loss function L of the normalized squared residual z.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LeastSquaresLoss {
    /// Ordinary least squares, `L(z) = z`.
    #[default]
    Linear,
    /// `L(z) = z` up to one and `2 sqrt(z) - 1` above one.
    Huber,
    /// `L(z) = 2 (sqrt(1 + z) - 1)`.
    SoftL1,
    /// `L(z) = log(1 + z)`.
    Cauchy,
    /// `L(z) = arctan(z)`.
    Arctan,
}

impl LeastSquaresLoss {
    /// All losses in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Linear,
        Self::Huber,
        Self::SoftL1,
        Self::Cauchy,
        Self::Arctan,
    ];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Huber => "huber",
            Self::SoftL1 => "soft-l1",
            Self::Cauchy => "cauchy",
            Self::Arctan => "arctan",
        }
    }

    /// Parse the shared option name, or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|loss| designopt_core::choice_names::choice_name_matches(name, loss.as_str()))
    }
}
designopt_core::assert_choice_names!(LeastSquaresLoss);

/// Configure residual evaluations, derivative accuracy, stopping tests, and diagnostic retention.
#[derive(Clone, Debug)]
pub struct LeastSquaresOptions {
    /// Cost of each residual. Default: [`LeastSquaresLoss::Linear`].
    pub loss: LeastSquaresLoss,
    /// Positive finite scale in residual units. Default: `1.0`.
    /// It controls downweighting and the inlier count. Linear loss uses it only for counts.
    pub loss_scale: f64,
    /// Maximum completed steps, including rejected trials. Zero evaluates only the initial residual.
    /// Default: `100`.
    pub max_iterations: usize,
    /// Hard residual-call cap, including numerical Jacobian probes. Default: `None` (no cap).
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative gradient tolerance, relative to `max(1, initial norm)`.
    /// The reflective method uses the scaled gradient. The others use the projected gradient.
    /// Default: `1e-8`.
    pub gradient_tolerance: f64,
    /// Finite nonnegative relative displacement threshold. A small nonstationary step reports
    /// stagnation. Default: `1e-12`.
    pub step_tolerance: f64,
    /// Positive finite step of the numerical Jacobian when no analytic Jacobian is supplied.
    /// Default: [`DEFAULT_GRADIENT_STEP`](crate::DEFAULT_GRADIENT_STEP).
    ///
    /// The step is relative, `h_i = jacobian_step * max(|x_i|, typical_x_i)`, or absolute,
    /// `h_i = jacobian_step`, when `use_relative_step_size` is false.
    pub jacobian_step: f64,
    /// Difference formula of the numerical Jacobian. Default: [`FirstDerivativeStencil::Central`].
    ///
    /// `Forward` reuses the known residuals and evaluates one probe per free variable, so an
    /// accepted Levenberg-Marquardt step costs about n+1 residual rows instead of 2n+1.
    /// Its truncation error is O(h). Set `jacobian_step` to
    /// [`DEFAULT_FORWARD_GRADIENT_STEP`](crate::DEFAULT_FORWARD_GRADIENT_STEP) with it.
    /// The less accurate Jacobian can change the path, the counts, and the status.
    pub jacobian_stencil: FirstDerivativeStencil,
    /// General stencil offsets of the numerical Jacobian. Default: `None` (use `jacobian_stencil`).
    ///
    /// At least two distinct finite integers; they require `FirstDerivativeStencil::Central`. The
    /// core plan fits them inside the bounds and replaces the base row with the known residuals.
    /// Tradeoff: more residual rows per Jacobian, and the default step suits the three-point stencil.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Positive scalar or per-variable typical magnitude of the relative steps. Default: `1.0`.
    ///
    /// The step stays scalar. With finite bounds, `use_relative_step_size = true`, and
    /// `typical_x_i >= max(|lower_i|, |upper_i|)`, the physical step is the constant
    /// `jacobian_step * typical_x_i` at every design inside the bounds, one step per coordinate.
    pub typical_x: CoordinateControl,
    /// Scale `jacobian_step` by `max(|x_i|, typical_x_i)` (true), or use it as an absolute step
    /// (false). Default: `true`.
    ///
    /// With false, every coordinate uses the one scalar step. Tradeoff: an absolute step can round
    /// away at large coordinates; the representability check then returns a numerical error.
    pub use_relative_step_size: bool,
    /// Largest number of residual rows in one counted batch of a Jacobian sweep.
    ///
    /// `None` (default) reserves one complete sweep. `Some(k)` reserves and evaluates each
    /// consecutive chunk of at most `k` rows separately. The residual callback still receives one
    /// design per call. `Some(0)` is invalid.
    pub evaluation_batch_size: Option<usize>,
    /// Keep the finite-difference record of each numerical Jacobian in `jacobian_record`.
    /// Default: `false`.
    ///
    /// Tradeoff: a record holds about `2 n` residual rows per Jacobian; counts, iterates, and
    /// statuses do not change.
    pub retain_derivative_records: bool,
    /// Relative singular-value threshold in `(0, 1)` for minimum-norm linear residual solves.
    /// Default: `None`.
    ///
    /// `None` uses `max(rows, columns) * EPSILON` of each solved matrix, the usual pseudoinverse
    /// rule (NumPy `lstsq` with `rcond=None`). A singular value at or below the threshold times the
    /// largest singular value counts as zero. Dogbox and the reflective method require `None`.
    pub rank_tolerance: Option<f64>,
    /// Retain selected attempted-step records. Progress observation does not require history.
    /// Default: `true`.
    pub retain_history: bool,
    /// Keep the residual Jacobian in each attempted-step record. Default: `true`.
    ///
    /// A record copies the `m x n` Jacobian of its starting design. With `m` residuals, `n`
    /// variables, and `k` records, the history then holds `k m n` values. With this switch off,
    /// `LeastSquaresIteration::jacobian` is `None`, and the history holds `O(k (m + n))` values.
    /// Dogbox and reflective records also omit the gradient and direction in this mode.
    /// The solver path, the counts, and the status do not change.
    pub retain_derivatives: bool,
    /// Positive spacing for retained records. The first and latest attempts are also selected.
    /// Default: `1`.
    pub history_stride: usize,
    /// Positive cap retaining the latest selected records. Default: `None` (no cap).
    pub history_limit: Option<usize>,
}

impl Default for LeastSquaresOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            loss: LeastSquaresLoss::Linear,
            loss_scale: 1.0,
            max_iterations: 100,
            max_evaluations: None,
            gradient_tolerance: 1e-8,
            step_tolerance: 1e-12,
            jacobian_step: f64::EPSILON.cbrt(),
            jacobian_stencil: FirstDerivativeStencil::Central,
            jacobian_relative_points: None,
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: None,
            retain_derivative_records: false,
            rank_tolerance: None,
            retain_history: true,
            retain_derivatives: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl LeastSquaresOptions {
    /// Validate finite numerical controls, positive rank/derivative steps, and retention dimensions.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field.
    pub fn validate(&self) -> Result<()> {
        if !self.loss_scale.is_finite() || self.loss_scale <= 0.0 {
            return invalid("loss_scale must be finite and positive.");
        }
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
        self.typical_x.validate("typical_x")?;
        validate_first_derivative_points(
            self.jacobian_relative_points.as_ref(),
            "jacobian_relative_points",
            self.jacobian_stencil,
        )?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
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
    /// Common residual, derivative, budget, and diagnostic controls. Default: the
    /// [`LeastSquaresOptions`] defaults.
    pub common: LeastSquaresOptions,
    /// Maximum backtracking contractions after the initial full trial. Default: `30`.
    pub max_backtracks: usize,
    /// Required fraction of first-order predicted decrease, strictly between zero and one.
    /// Default: `1e-4`.
    pub sufficient_decrease_fraction: f64,
    /// Trial-step contraction, strictly between zero and one. Default: `0.5`.
    pub step_contraction_factor: f64,
}

impl Default for GaussNewtonOptions {
    /// Return the defaults stated on each field.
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
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field.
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
    /// Common residual, derivative, budget, and diagnostic controls. Default: the
    /// [`LeastSquaresOptions`] defaults.
    pub common: LeastSquaresOptions,
    /// Finite initial coefficient of the squared-step penalty, at least `minimum_damping`.
    /// Default: `1e-3`.
    pub initial_damping: f64,
    /// Positive finite lower damping limit. Default: `1e-15`.
    pub minimum_damping: f64,
    /// Finite upper damping limit, at least the initial damping. A rejected, nonstagnant trial at
    /// this damping returns `NoFeasibleStep`. Default: `1e15`.
    pub maximum_damping: f64,
    /// Finite multiplier greater than one after poor model agreement. Default: `4.0`.
    pub damping_increase: f64,
    /// Multiplier strictly between zero and one after strong model agreement. Default: `0.5`.
    pub damping_decrease: f64,
    /// Minimum actual/predicted reduction ratio for acceptance, in `[0, 0.25)`. Default: `1e-4`.
    ///
    /// The upper limit keeps every rejected ordinary trial in the damping-increase regime.
    pub acceptance_threshold: f64,
    /// Form each damped step from one decomposition of the Jacobian. Default: `false`.
    ///
    /// The default solves `[J; sqrt(damping) I]p = [-r; 0]` with a new singular-value
    /// decomposition for each trial. With this switch, one decomposition `J = U S V^T` serves
    /// every trial of the same Jacobian: `p = -V diag(s_i / (s_i^2 + damping)) U^T r`.
    /// A trial then costs `O(m n)` work instead of `O((m + n) n^2)`.
    /// The step then inherits the accuracy of the Jacobian decomposition. For ill-conditioned
    /// Jacobians (condition numbers from about 1e5) the step can differ from the augmented solve
    /// by much more than rounding, so the path, the counts, and the status can change.
    pub closed_form_damped_steps: bool,
}

impl Default for LevenbergMarquardtOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            common: LeastSquaresOptions::default(),
            initial_damping: 1e-3,
            minimum_damping: 1e-15,
            maximum_damping: 1e15,
            damping_increase: 4.0,
            damping_decrease: 0.5,
            acceptance_threshold: 1e-4,
            closed_form_damped_steps: false,
        }
    }
}

impl LevenbergMarquardtOptions {
    /// Validate common controls, ordered positive damping, and model-agreement fractions.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field.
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
#[derive(Clone, Debug, serde::Serialize)]
pub struct LeastSquaresTrial {
    /// Trial design in original coordinates.
    pub point: Array1<f64>,
    /// Selected residual cost at the trial design.
    pub objective_value: f64,
    /// Multiplier applied to the local linearized direction.
    pub step_size: f64,
}

/// Store the linearized model and acceptance evidence of one attempted residual step.
#[derive(Clone, Debug, serde::Serialize)]
pub struct LeastSquaresIteration {
    /// One-based completed iteration, including a completed rejected search.
    pub iteration: usize,
    /// Design at which this residual model was built.
    pub starting_point: Array1<f64>,
    /// Retained design after this attempt.
    pub point: Array1<f64>,
    /// Selected residual cost at the retained design.
    pub objective_value: f64,
    /// Raw residual vector at the starting design.
    pub residuals: Array1<f64>,
    /// Raw residual Jacobian at the starting design. `None` when `retain_derivatives` is false.
    pub jacobian: Option<Array2<f64>>,
    /// Finite-difference record of the Jacobian computed for this attempt, with `retain_derivative_records`.
    ///
    /// None without the switch, for an analytic Jacobian, and for an attempt that reuses the
    /// Jacobian of an unchanged design. Its columns are the residuals.
    pub jacobian_record: Option<StencilDerivativeResult>,
    /// Cost gradient at the starting design, including loss weights.
    pub gradient: Array1<f64>,
    /// Free-coordinate residual direction, or the projected-gradient fallback.
    pub search_direction: Array1<f64>,
    /// Accepted direction multiplier, or zero when no trial was accepted.
    pub step_size: f64,
    /// True when the method accepted its trial. Gauss-Newton permits Armijo equality.
    pub step_accepted: bool,
    /// A non-descent Gauss-Newton model was replaced by projected-gradient motion.
    pub descent_fallback: bool,
    /// Numerical rank of the free columns of the weighted Jacobian before damping.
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
#[derive(Clone, Debug, serde::Serialize)]
pub struct LeastSquaresResult<I = LeastSquaresIteration> {
    /// Finite retained design inside the optional bounds.
    pub point: Array1<f64>,
    /// Last raw residual vector, absent if there was no initial observation.
    pub final_residuals: Option<Array1<f64>>,
    /// Number of final residuals with magnitude at most `loss_scale`. Absent without residuals.
    pub inlier_count: Option<usize>,
    /// Number of final residuals with magnitude above `loss_scale`. Absent without residuals.
    pub outlier_count: Option<usize>,
    /// Selected cost, absent before initial evaluation or if the initial cost overflows.
    pub objective_value: Option<f64>,
    /// Validated finite initial design, after any reflective adjustment into the open box.
    pub initial_point: Array1<f64>,
    /// Initial residual objective, absent before initial evaluation.
    pub initial_objective_value: Option<f64>,
    /// Explicit termination reason, independent of diagnostic retention. A step that is not small
    /// at the iteration limit returns `MaxIterations`, because no later pass checks its new Jacobian.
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
    /// Endpoint stationarity norm. Absent without finite evidence at this exact design.
    pub gradient_norm: Option<f64>,
    /// Numerical rank of the free weighted Jacobian at the endpoint, when decomposed.
    pub jacobian_rank: Option<usize>,
    /// Levenberg-Marquardt damping for the next trial, independent of history retention.
    ///
    /// The value is `initial_damping` when no trial completed, else `next_damping` of the last completed
    /// trial. A progress-callback stop reports `next_damping` of the trial that it observed. A budget
    /// denial or a numerical stop inside a trial keeps the current damping, which is the `next_damping`
    /// of the previous trial. `None` for methods without damping.
    pub final_damping: Option<f64>,
    /// Seconds for the complete call, including callbacks.
    pub elapsed_seconds: f64,
    /// Selected attempted-step records. Empty when retention is disabled.
    pub history: Vec<I>,
}

impl<I> LeastSquaresResult<I> {
    /// Before the first observation, no residual evidence is available.
    pub(crate) fn new(initial_point: Array1<f64>) -> Self {
        Self {
            point: initial_point.clone(),
            final_residuals: None,
            inlier_count: None,
            outlier_count: None,
            objective_value: None,
            initial_point,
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
            final_damping: None,
            elapsed_seconds: 0.0,
            history: Vec::new(),
        }
    }

    /// Preserve the last accepted observation without a second callback.
    pub(crate) fn store(&mut self, residuals: Array1<f64>, value: f64, scale: f64) {
        self.objective_value = Some(value);
        self.feasible = Some(true);
        store_residuals(self, residuals, scale);
    }

    /// Count all work, including the last interrupted trial.
    pub(crate) fn finish(
        mut self,
        status: OptimizationStatus,
        message: &str,
        counts: EvaluationCounts,
        started: Instant,
        history: VecDeque<I>,
    ) -> Self {
        self.status = status;
        self.solver_status = status;
        self.success = status == OptimizationStatus::Converged && self.feasible == Some(true);
        self.message = message.into();
        self.counts = counts;
        self.history = history.into();
        self.elapsed_seconds = started.elapsed().as_secs_f64();
        self
    }
}

/// Select the local step and acceptance mechanism while sharing residual accounting.
enum Method<'a> {
    GaussNewton(&'a GaussNewtonOptions),
    LevenbergMarquardt(&'a LevenbergMarquardtOptions),
}

/// Count callback work and enforce the fixed residual dimension and hard residual-call cap.
pub(crate) struct Evaluator<'a> {
    residual: &'a mut dyn Residual,
    ledger: EvaluationLedger,
    width: Option<usize>,
    pub(crate) counts: EvaluationCounts,
}

/// Distinguish an interrupted numerical Jacobian from a completed finite matrix with its optional record.
enum Derivative {
    Ready(Box<RecordedDerivative<Array2<f64>>>),
    Budget,
}

impl<'a> Evaluator<'a> {
    pub(crate) fn new(residual: &'a mut dyn Residual, total: Option<usize>) -> Self {
        Self {
            residual,
            ledger: EvaluationLedger::new(EvaluationBudget { total }),
            width: None,
            counts: EvaluationCounts::default(),
        }
    }

    /// Trust-region methods reject an unrepresentable cost at the callback boundary.
    pub(crate) fn observe(
        &mut self,
        point: &Array1<f64>,
        options: &LeastSquaresOptions,
    ) -> Result<Option<(Array1<f64>, f64)>> {
        let Some(residuals) = self.residual(point)? else {
            return Ok(None);
        };
        let value = if options.loss == LeastSquaresLoss::Linear {
            0.5 * residuals.dot(&residuals)
        } else {
            cost(&residuals, options).unwrap_or(f64::INFINITY)
        };
        if !value.is_finite() {
            return invalid("residual cost must be finite.");
        }
        Ok(Some((residuals, value)))
    }

    /// Keep a linearization for every trial at the same design. A denied probe returns `None`.
    pub(crate) fn linearize(
        &mut self,
        point: &Array1<f64>,
        residuals: &Array1<f64>,
        bounds: &PointBounds,
        analytic: &mut Option<&mut dyn Jacobian>,
        options: &LeastSquaresOptions,
        diagnostics: bool,
    ) -> Result<Option<Linearization>> {
        let controls = DerivativeControls {
            step: &CoordinateControl::Scalar(options.jacobian_step),
            typical_x: &options.typical_x,
            use_relative_step_size: options.use_relative_step_size,
            relative_points: options.jacobian_relative_points.as_ref(),
            evaluation_batch_size: options.evaluation_batch_size,
            retain_record: diagnostics && options.retain_derivative_records,
        };
        let Derivative::Ready(computed) = self.jacobian(
            point,
            residuals,
            bounds,
            analytic,
            &controls,
            options.jacobian_stencil,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(Linearization {
            weighted: weighted_model(residuals, &computed.value, options)?,
            jacobian: computed.value,
            jacobian_record: computed.record,
        }))
    }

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
        controls: &DerivativeControls<'_>,
        stencil: FirstDerivativeStencil,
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
            return Ok(Derivative::Ready(Box::new(RecordedDerivative {
                value: matrix,
                record: None,
            })));
        }
        let mut function = ResidualProbeBatch { evaluator: self };
        let computed = jacobian_sweep(
            &mut function,
            point.view(),
            Some(bounds),
            controls,
            Some(residuals.view()),
            stencil,
        );
        if self.ledger.exhausted() {
            Ok(Derivative::Budget)
        } else {
            computed.map(|computed| Derivative::Ready(Box::new(computed)))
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

/// Minimize the selected residual cost with Gauss-Newton directions and Armijo backtracking.
///
/// `initial_point` is a finite design inside `bounds` (`None`: unbounded). An analytic `jacobian`
/// avoids numerical residual probes. `progress` observes each attempt and returns true to stop.
/// The result holds the retained design, residuals, stationarity evidence, counts, time, and
/// optional history. Budget exhaustion returns an ordinary result. Rank-deficient and
/// underdetermined Jacobians use the minimum-norm direction of the retained rank. Armijo
/// backtracking accepts its sufficient-decrease threshold, including equality. The
/// [module docs](crate::least_squares) explain the method.
///
/// # Errors
///
/// `InvalidInput` for invalid options, a robust row multiplier that underflows to zero,
/// or an empty, nonfinite or out-of-bounds `initial_point`.
/// `Evaluation` for a residual or Jacobian of the wrong shape or with
/// a nonfinite entry. Errors of the callbacks pass through.
///
/// # Examples
///
/// ```
/// use designopt_point::least_squares::{GaussNewtonOptions, gauss_newton};
/// use ndarray::{Array1, ArrayView1, array};
///
/// // Fit y = a * t to the data (1, 2) and (2, 4); the least-squares slope is 2.
/// let mut residual = |x: ArrayView1<'_, f64>| -> designopt_core::Result<Array1<f64>> {
///     Ok(array![x[0] * 1.0 - 2.0, x[0] * 2.0 - 4.0])
/// };
/// let options = GaussNewtonOptions::default();
/// let result = gauss_newton(&mut residual, array![0.0].view(), None, &options, None, None)?;
/// assert!(result.success);
/// assert!((result.point[0] - 2.0).abs() < 1e-6);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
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

/// Minimize the selected residual cost with adaptive Levenberg-Marquardt damping.
///
/// Inputs, outputs, and errors follow [`gauss_newton`]. The history also records the model
/// agreement and the damping of each trial. Budget and arithmetic stops return ordinary results.
/// Endpoint stationarity needs a permitted verification pass (one Jacobian at the returned
/// design); a small step requests one final verification pass. The
/// [module docs](crate::least_squares) explain the method.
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

/// Evaluate the selected cost on raw residuals. Keep scaled norm accumulation for linear loss.
fn cost(residual: &Array1<f64>, options: &LeastSquaresOptions) -> Option<f64> {
    let value = if options.loss == LeastSquaresLoss::Linear {
        let norm = residual
            .iter()
            .fold(0.0_f64, |norm, &value| norm.hypot(value));
        (norm / std::f64::consts::SQRT_2).powi(2)
    } else {
        residual
            .iter()
            .map(|r| robust_cost(r.abs(), options.loss, options.loss_scale))
            .sum()
    };
    value.is_finite().then_some(value)
}

/// Evaluate half the nonlinear loss without squaring a large residual or normalized ratio.
fn robust_cost(magnitude: f64, loss: LeastSquaresLoss, scale: f64) -> f64 {
    let smaller = magnitude.min(scale);
    let larger = magnitude.max(scale);
    let ratio = smaller / larger;
    let z = ratio * ratio;
    let factor = match loss {
        LeastSquaresLoss::Linear => unreachable!("linear loss uses the scaled residual norm"),
        LeastSquaresLoss::Huber => return smaller * (magnitude - 0.5 * smaller),
        LeastSquaresLoss::SoftL1 => {
            // Rationalize the square root difference to keep small costs near zero.
            return smaller * (magnitude / (1.0_f64.hypot(ratio) + scale / larger));
        }
        LeastSquaresLoss::Cauchy if magnitude > scale => {
            // log(1 + 1/z) = log(1 + z) - log(z). Separate logs only on overflow.
            let mut log_ratio = ((larger - scale) / scale).ln_1p();
            if log_ratio.is_infinite() {
                log_ratio = larger.ln() - scale.ln();
            }
            z.ln_1p() + 2.0 * log_ratio
        }
        LeastSquaresLoss::Arctan if magnitude > scale => std::f64::consts::FRAC_PI_2 - z.atan(),
        // Inside the scale, L(z) / z tends to one as z tends to zero.
        _ if z == 0.0 => 1.0,
        LeastSquaresLoss::Cauchy => z.ln_1p() / z,
        LeastSquaresLoss::Arctan => z.atan() / z,
    };
    smaller * (smaller * (0.5 * factor))
}

/// Weighted residuals and Jacobian for one linearization, reused after a rejected trial.
struct WeightedModel {
    /// Scaled residual vector.
    residuals: Array1<f64>,
    /// Jacobian scaled by the same row multipliers.
    jacobian: Array2<f64>,
}

/// Keep raw derivatives for diagnostics, even when the solver uses weighted rows.
pub(crate) struct Linearization {
    pub(crate) jacobian: Array2<f64>,
    pub(crate) jacobian_record: Option<StencilDerivativeResult>,
    weighted: Option<WeightedModel>,
}

impl Linearization {
    pub(crate) fn weighted<'a>(
        &'a self,
        residuals: &'a Array1<f64>,
    ) -> (&'a Array1<f64>, &'a Array2<f64>) {
        match &self.weighted {
            Some(model) => (&model.residuals, &model.jacobian),
            None => (residuals, &self.jacobian),
        }
    }
}

/// Scale both model arrays by the square root of the loss derivative at each row.
/// Linear loss reuses the raw arrays without allocating a copy.
fn weighted_model(
    residuals: &Array1<f64>,
    jacobian: &Array2<f64>,
    options: &LeastSquaresOptions,
) -> Result<Option<WeightedModel>> {
    if options.loss == LeastSquaresLoss::Linear {
        return Ok(None);
    }
    let scale = options.loss_scale;
    let mut target = residuals.clone();
    let mut matrix = jacobian.clone();
    for (r, mut row) in target.iter_mut().zip(matrix.rows_mut()) {
        let magnitude = r.abs();
        let larger = magnitude.max(scale);
        let ratio = magnitude.min(scale) / larger;
        let root_weight = match options.loss {
            LeastSquaresLoss::Linear => unreachable!("linear loss reuses the raw arrays"),
            LeastSquaresLoss::Huber => scale.sqrt() / larger.sqrt(),
            LeastSquaresLoss::SoftL1 => scale.sqrt() / larger.sqrt() / 1.0_f64.hypot(ratio).sqrt(),
            LeastSquaresLoss::Cauchy => (scale / larger) / 1.0_f64.hypot(ratio),
            LeastSquaresLoss::Arctan => (scale / larger).powi(2) / 1.0_f64.hypot(ratio * ratio),
        };
        if root_weight == 0.0 {
            return invalid("Robust row weights underflowed. Rescale the residual model.");
        }
        *r *= root_weight;
        row *= root_weight;
    }
    Ok(Some(WeightedModel {
        residuals: target,
        jacobian: matrix,
    }))
}

/// Classify the raw residuals at the retained point, including an initial cost overflow.
fn store_residuals<I>(result: &mut LeastSquaresResult<I>, residuals: Array1<f64>, scale: f64) {
    let inliers = residuals.iter().filter(|r| r.abs() <= scale).count();
    result.inlier_count = Some(inliers);
    result.outlier_count = Some(residuals.len() - inliers);
    result.final_residuals = Some(residuals);
}

/// Require a radius that shrinks after every rejected trial.
pub(crate) fn validate_radius(
    common: &LeastSquaresOptions,
    initial_radius: f64,
    maximum_radius: f64,
    acceptance_threshold: f64,
) -> Result<()> {
    common.validate()?;
    if common.rank_tolerance.is_some() {
        return invalid("rank_tolerance must be None for this trust-region method.");
    }
    if !initial_radius.is_finite() || initial_radius <= 0.0 {
        return invalid("initial_radius must be finite and positive.");
    }
    if !maximum_radius.is_finite() || maximum_radius < initial_radius {
        return invalid("maximum_radius must be finite and at least initial_radius.");
    }
    if !(0.0 < acceptance_threshold && acceptance_threshold < 0.25) {
        return invalid("acceptance_threshold must lie strictly between zero and 0.25.");
    }
    Ok(())
}

/// Shrink below a poor trial's length. Expand only near the trust boundary.
pub(crate) fn next_radius(radius: f64, maximum_radius: f64, step_norm: f64, agreement: f64) -> f64 {
    if agreement < 0.25 {
        0.25 * step_norm.min(radius)
    } else if agreement > 0.75 && step_norm >= 0.95 * radius {
        (2.0 * radius).min(maximum_radius)
    } else {
        radius
    }
}

/// A common scale keeps the relative displacement finite even when either norm overflows.
pub(crate) fn small_step(
    displacement: &Array1<f64>,
    current: &Array1<f64>,
    step_tolerance: f64,
) -> bool {
    if step_tolerance == 0.0 {
        return displacement.iter().all(|&d| d == 0.0);
    }
    let scale = infinity_norm(displacement.iter().chain(current).copied()).max(1.0);
    let norm = |v: &Array1<f64>| v.iter().fold(0.0_f64, |n, &x| n.hypot(x / scale));
    norm(displacement) / (1.0 / scale + norm(current)) <= step_tolerance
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

/// Keep one singular-value decomposition of a scaled free-coordinate Jacobian and its rank.
///
/// The decomposition belongs to one Jacobian and one free-coordinate set. A rejected
/// Levenberg-Marquardt trial keeps both, so the next trial reuses this decomposition.
struct JacobianFactor {
    /// Free coordinates whose Jacobian columns were decomposed.
    free: Vec<usize>,
    /// Infinity norm of the free Jacobian, or one for a zero matrix.
    scale: f64,
    /// Decomposition of the free Jacobian divided by `scale`. It has singular vectors only when
    /// a step uses them: the Gauss-Newton solve and the closed-form damped step.
    svd: nalgebra::SVD<f64, nalgebra::Dyn, nalgebra::Dyn>,
    /// Relative rank cutoff times the largest scaled singular value.
    cutoff: f64,
    /// Number of scaled singular values above `cutoff`.
    rank: usize,
}

/// Decompose the free Jacobian columns after dividing by their infinity norm.
///
/// Return the decomposition with its numerical rank. The scaling keeps the singular values near
/// one, so the relative rank cutoff `max(rows, columns) * EPSILON` behaves as for NumPy `lstsq`.
/// `vectors` requests the singular vectors. Without them the decomposition costs less, and its
/// singular values can differ from a decomposition with vectors in the last bit.
fn factor_jacobian(
    jacobian: &Array2<f64>,
    free: Vec<usize>,
    rank_tolerance: Option<f64>,
    vectors: bool,
) -> JacobianFactor {
    let m = jacobian.nrows();
    let n = free.len();
    let scale = infinity_norm(
        free.iter()
            .flat_map(|&j| jacobian.column(j).into_iter().copied()),
    );
    let scale = if scale > 0.0 { scale } else { 1.0 };
    let svd = DMatrix::from_fn(m, n, |i, j| jacobian[(i, free[j])] / scale).svd(vectors, vectors);
    let cutoff = rank_cutoff(rank_tolerance, m, n) * svd.singular_values.max();
    let rank = svd
        .singular_values
        .iter()
        .filter(|&&value| value > cutoff)
        .count();
    JacobianFactor {
        free,
        scale,
        svd,
        cutoff,
        rank,
    }
}

/// Solve the direct or damped residual model on the free coordinates of one decomposition.
///
/// Inputs are the decomposition of the free Jacobian columns, the full Jacobian, the residuals,
/// the optional damping, the optional relative rank cutoff, and the damped-step formula.
/// Without damping, return the minimum-norm solution of `min ||J p + r||` on the retained rank.
/// With damping `mu`, return the solution of the augmented model `[J; sqrt(mu) I] p = [-r; 0]`.
/// Both sides are divided by `max(scale, sqrt(mu))`, so the squares stay in range.
/// The default solves the augmented model with its own SVD. Its relative cutoff is
/// `max(m + n, n) * EPSILON`, or `rank_tolerance`.
/// `closed_form` uses the decomposition of J instead. The normal equations are
/// `(J^T J + mu I) p = -J^T r`. With `J = U S V^T`, the solution is
/// `p = -V diag(s_i / (s_i^2 + mu)) U^T r`, and directions in the null space of J add nothing.
/// The augmented matrix has the singular values `sqrt(s_i^2 + mu)`, so the same relative cutoff
/// applied to them removes the same directions. This form costs `O(m n)` per damping value.
/// Return None when the scaled residual or the step is not finite.
fn linear_step(
    factor: &JacobianFactor,
    jacobian: &Array2<f64>,
    residual: &Array1<f64>,
    damping: Option<f64>,
    rank_tolerance: Option<f64>,
    closed_form: bool,
) -> Option<Array1<f64>> {
    let m = residual.len();
    let n = factor.free.len();
    let free = &factor.free;
    let values = if let Some(damping) = damping {
        let scale = factor.scale.max(damping.sqrt());
        let rhs = DVector::from_iterator(m, residual.iter().map(|&v| -v / scale));
        if rhs.iter().any(|v| !v.is_finite()) {
            return None;
        }
        if closed_form {
            // Singular values of J/scale, and the damping row value sqrt(mu)/scale.
            let ratio = factor.scale / scale;
            let shift = damping.sqrt() / scale;
            let singular = factor.svd.singular_values.map(|value| value * ratio);
            let augmented = singular.map(|value| value.hypot(shift));
            let largest = augmented.iter().copied().fold(shift, f64::max);
            let threshold = rank_cutoff(rank_tolerance, m + n, n) * largest;
            let u = factor.svd.u.as_ref().expect("left singular vectors");
            let v_t = factor.svd.v_t.as_ref().expect("right singular vectors");
            let mut coefficients = u.tr_mul(&rhs);
            for i in 0..coefficients.len() {
                coefficients[i] = if augmented[i] > threshold {
                    coefficients[i] * ((singular[i] / augmented[i]) / augmented[i])
                } else {
                    0.0
                };
            }
            v_t.tr_mul(&coefficients)
        } else {
            let augmented = DMatrix::from_fn(m + n, n, |i, j| {
                if i < m {
                    jacobian[(i, free[j])] / scale
                } else if i - m == j {
                    damping.sqrt() / scale
                } else {
                    0.0
                }
            });
            let rhs = DVector::from_fn(m + n, |i, _| if i < m { rhs[i] } else { 0.0 });
            let factor = augmented.svd(true, true);
            let threshold = rank_cutoff(rank_tolerance, m + n, n) * factor.singular_values.max();
            factor.solve(&rhs, threshold).ok()?
        }
    } else {
        let target = DVector::from_iterator(m, residual.iter().map(|&v| -v / factor.scale));
        if target.iter().any(|v| !v.is_finite()) {
            return None;
        }
        factor.svd.solve(&target, factor.cutoff).ok()?
    };
    values
        .iter()
        .all(|v| v.is_finite())
        .then(|| Array1::from_iter(values.iter().copied()))
}

/// Return the free Gauss-Newton step and rank for a rectangular dogleg.
pub(crate) fn gauss_newton_step(
    jacobian: &Array2<f64>,
    residuals: &Array1<f64>,
    free: Vec<usize>,
) -> Option<(Array1<f64>, usize)> {
    let factor = factor_jacobian(jacobian, free, None, true);
    linear_step(&factor, jacobian, residuals, None, None, false).map(|p| (p, factor.rank))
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
    let mut evaluator = Evaluator::new(residual, options.max_evaluations);
    let mut result = LeastSquaresResult::new(initial_point.to_owned());
    result.final_damping = match method {
        Method::GaussNewton(_) => None,
        Method::LevenbergMarquardt(controls) => Some(controls.initial_damping),
    };
    let Some(mut residuals) = evaluator.residual(&result.point)? else {
        result.status = OptimizationStatus::MaxEvaluations;
        result.solver_status = result.status;
        result.message = "The residual budget denied the initial observation.".into();
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };
    result.feasible = Some(true);
    let Some(mut value) = cost(&residuals, options) else {
        result.status = OptimizationStatus::NumericalError;
        result.solver_status = result.status;
        result.message = "The initial residual cost overflowed.".into();
        store_residuals(&mut result, residuals, options.loss_scale);
        result.counts = evaluator.counts;
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    };
    result.initial_objective_value = Some(value);
    let diagnostics = options.retain_history || progress.is_some();
    let mut history = VecDeque::new();
    let mut jacobian_cache = None;
    // The record of a Jacobian computed in this attempt; a reused Jacobian has none.
    let mut jacobian_record = None;
    let mut factor_cache: Option<JacobianFactor> = None;
    let mut scale: Option<f64> = None;
    let mut stagnant = false;
    let mut damping = match method {
        Method::GaussNewton(_) => None,
        Method::LevenbergMarquardt(c) => Some(c.initial_damping),
    };
    while result.n_iterations < options.max_iterations || stagnant {
        if jacobian_cache.is_none() {
            match evaluator.linearize(
                &result.point,
                &residuals,
                &bounds,
                &mut analytic,
                options,
                diagnostics,
            )? {
                Some(mut model) => {
                    jacobian_record = model.jacobian_record.take();
                    jacobian_cache = Some(model);
                }
                None => {
                    result.status = OptimizationStatus::MaxEvaluations;
                    result.message =
                        "The residual budget interrupted the endpoint Jacobian.".into();
                    break;
                }
            }
        }
        let model = jacobian_cache
            .as_ref()
            .expect("current residual linearization");
        let jacobian = &model.jacobian;
        let (model_residuals, model_jacobian) = model.weighted(&residuals);
        let gradient = model_jacobian.t().dot(model_residuals);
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
        // A rejected trial keeps the Jacobian and the free set, so it reuses their decomposition.
        // Default damped trials need only its singular values, for the rank.
        let closed_form =
            matches!(method, Method::LevenbergMarquardt(c) if c.closed_form_damped_steps);
        let vectors = matches!(method, Method::GaussNewton(_)) || closed_form;
        if factor_cache
            .as_ref()
            .is_none_or(|factor| factor.free != free)
        {
            factor_cache = Some(factor_jacobian(
                model_jacobian,
                free,
                options.rank_tolerance,
                vectors,
            ));
        }
        let factor = factor_cache
            .as_ref()
            .expect("current Jacobian decomposition");
        let free = &factor.free;
        let rank = factor.rank;
        evaluator.counts.subproblems += 1;
        let Some(motion) = linear_step(
            factor,
            model_jacobian,
            model_residuals,
            damping,
            options.rank_tolerance,
            closed_form,
        ) else {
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
        let starting_residuals = diagnostics.then(|| residuals.clone());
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
                            // Snap reached faces now, so an accepted trial is the stored endpoint.
                            trial_point =
                                bounded_step_point(&starting_point, step, &direction, &bounds);
                            let Some(observed) = evaluator.residual(&trial_point)? else {
                                budget = true;
                                break;
                            };
                            let Some(observed_value) = cost(&observed, options) else {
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
                let Some(observed_value) = cost(&observed, options) else {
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
                let change = model_jacobian.dot(&actual_step);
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
        // Build the record only for a consumer. It copies the Jacobian and the residuals.
        let record = starting_residuals.map(|starting_residuals| LeastSquaresIteration {
            iteration,
            starting_point: starting_point.clone(),
            point: endpoint.clone(),
            objective_value: value,
            residuals: starting_residuals,
            jacobian: options.retain_derivatives.then(|| jacobian.clone()),
            jacobian_record: jacobian_record.take(),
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
        });
        if accepted && !unchanged {
            jacobian_cache = None;
            factor_cache = None;
        }
        result.n_iterations = iteration;
        let stopped = record
            .as_ref()
            .is_some_and(|record| progress.as_mut().is_some_and(|callback| callback(record)));
        if let Some(record) = record
            && options.retain_history
        {
            crate::results::retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |r| r.iteration,
            );
        }
        if stopped {
            result.status = OptimizationStatus::Stopped;
            result.message = "Stopped by progress callback.".into();
            // The observed trial completed, so its next damping is the damping of the next trial.
            damping = next_damping;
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
    result.history = Vec::from(history);
    store_residuals(&mut result, residuals, options.loss_scale);
    result.objective_value = Some(value);
    result.final_damping = damping;
    result.counts = evaluator.counts;
    result.solver_status = result.status;
    result.success =
        result.status == OptimizationStatus::Converged && result.feasible == Some(true);
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}
