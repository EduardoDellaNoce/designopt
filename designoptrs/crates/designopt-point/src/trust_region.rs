//! Minimize bounded scalars with trust-region trials on a quadratic model.
//!
//! Behavior: each trial builds the quadratic model `m(p) = f + g^T p + p^T H p / 2` at the retained
//! design, with an analytic, numerical or quasi-Newton Hessian. Fixed and active-bound coordinates
//! whose negative gradient points outward are held. Truncated conjugate gradients approximately
//! minimize `m` inside a Euclidean ball of the current radius; the recurrence stops at nonpositive
//! curvature, at the ball boundary, at its residual target, or after one step per free coordinate.
//! The step is shortened to fit the box and compared with the bounded Cauchy step (the model
//! minimum along the projected negative gradient); the better predicted step is evaluated. The
//! agreement ratio `actual_reduction / predicted_reduction` decides acceptance and the next radius:
//! poor agreement contracts the ball, and good agreement with a step near the boundary expands it
//! ([`trust_region`] states the rule).
//!
//! Theory: the ball limits the step to the region where the quadratic model is trusted, so the
//! method needs no positive-definite Hessian; truncated conjugate gradients exploit negative
//! curvature up to the boundary. The Cauchy step guarantees a fraction of the possible model
//! decrease when clipping spoils either step. A rejected trial keeps the design and
//! its gradient. A matrix-free solve uses products instead of a stored Hessian.
//! Conjugate gradients accumulate `H p` alongside `p`. The first product also gives the Cauchy
//! curvature. Rounding or placing a coordinate on its bound can change the step. The solver
//! then evaluates the product for the actual displacement. Gradient differences stay on
//! free coordinates, so a held coordinate's motion to its bound enters the linear term only.
//!
//! Powell's dogleg path follows the projected negative gradient to its line minimum.
//! It then turns toward the Newton point. A positive-definite free Hessian guarantees
//! model decrease along both segments (Nocedal and Wright, §4.1). The step ends at the
//! first intersection with the ball boundary or the Newton point if it fits. A failed
//! Cholesky factorization restricts the step to the negative-gradient ray. Nonpositive
//! curvature along that ray takes the step to the trust boundary.
//!
//! Moré–Sorensen minimizes the dense model over the ball on the free coordinates.
//! A nonnegative shift λ makes the Hessian H + λI positive semidefinite. The solution
//! of `(H + λI) p = -g` then minimizes the shifted model. If λ vanishes or p reaches
//! the sphere, removing the shift preserves optimality over the ball. No other feasible
//! step can lose a larger quadratic penalty. The certificate concerns the model alone.
//! The solver checks the actual displacement again after enforcing bounds and rounding.
//!
//! The generalized Lanczos trust-region (GLTR) method builds an orthonormal basis for
//! the Krylov subspace spanned by g, H g, H² g, and so on. Each expansion costs one
//! Hessian-vector product. Moré–Sorensen solves the resulting tridiagonal model
//! after each expansion, even beyond the first boundary hit. If H maps the subspace
//! into itself, no new direction remains. This Lanczos breakdown ends the step.
//! A small shifted residual indicates little first-order gain from further expansion.
//! It can still miss a negative curvature direction orthogonal to the subspace.
//!
//! Quasi-Newton models start with the identity. Even a rejected trial supplies a displacement
//! `s` and gradient change `y`. The symmetric rank-one (SR1) update adds
//! `r r^T / (r^T s)` for `r = y - H s`. This satisfies `H_new s = y` and permits negative
//! curvature. A zero residual already satisfies this equation. A residual nearly orthogonal
//! to the step makes the division unreliable. Both cases leave the model unchanged.
//! The Broyden-Fletcher-Goldfarb-Shanno (BFGS) alternative uses Powell damping to keep
//! the model positive definite. See [`damped_bfgs_hessian_update`].
//!
//! [`trust_region_with_constraints`] minimizes the merit of an [`EvaluationOptions`] policy and
//! then qualifies the returned design with its residuals, as
//! [`gradient_method_with_constraints`](crate::gradient_methods::gradient_method_with_constraints)
//! does. Limits: dense Hessians need quadratic storage and, numerically, quadratic objective work
//! in the free-variable count; no result certifies a global minimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod gltr;
mod more_sorensen;

use std::collections::VecDeque;
use std::time::Instant;

use crate::PointBounds;
use designopt_core::{DesignOptError, Result, StencilDerivativeResult};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1};

use crate::constrained::{CoreOutcome, NonlinearConstraints, minimize_merit};
use crate::differentiation::{
    AxialStage, CoordinateControl, DEFAULT_GRADIENT_STEP, DEFAULT_HESSIAN_STEP, DerivativeControls,
    FirstDerivativeStencil, Hessian, HessianControls, HessianDifferences, HessianVectorDifference,
    HessianVectorFunction, RecordedDerivative, bounded_step_point, calculate_axial_stage,
    calculate_gradient, calculate_solver_hessian, complete_axial_hessian,
    damped_bfgs_hessian_update, hessian_vector_product, maximum_step, projected_gradient_norm,
    stable_norm, validate_domain, validate_evaluation_batch_size, validate_first_derivative_points,
    validate_hessian_points,
};
use crate::evaluation::{CountedObjective, CountedScalar};
use crate::{EvaluationCounts, EvaluationOptions, Gradient, Objective, OptimizationStatus};

/// Return the verified displacement for a quadratic interpolation model on a ball.
pub(crate) fn more_sorensen_step(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    radius: f64,
) -> Option<Array1<f64>> {
    more_sorensen::more_sorensen_step(hessian, gradient, radius).map(|solution| solution.step)
}

/// Choose the source of trust-region curvature.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrustRegionHessian {
    /// Use a Hessian or its products from callbacks or finite differences.
    #[default]
    Exact,
    /// Update the model by symmetric rank-one corrections.
    Sr1,
    /// Update the model with Powell-damped BFGS.
    Bfgs,
}

impl TrustRegionHessian {
    /// All model choices in declaration order.
    pub const ALL: [Self; 3] = [Self::Exact, Self::Sr1, Self::Bfgs];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Sr1 => "sr1",
            Self::Bfgs => "bfgs",
        }
    }

    /// Parse the shared option name, or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(TrustRegionHessian);

/// Choose the solver for the trust-region model.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum TrustRegionSubproblem {
    /// Truncate Steihaug conjugate gradients at the boundary or on nonpositive curvature.
    #[default]
    SteihaugCg,
    /// Follow Powell's dogleg path on the free coordinates of a dense model.
    Dogleg,
    /// Solve the dense model on the free coordinates and check ball optimality.
    MoreSorensen,
    /// Solve the model in expanding Lanczos subspaces using Hessian-vector products.
    Gltr,
}

impl TrustRegionSubproblem {
    /// All subproblem choices in declaration order.
    pub const ALL: [Self; 4] = [
        Self::SteihaugCg,
        Self::Dogleg,
        Self::MoreSorensen,
        Self::Gltr,
    ];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SteihaugCg => "steihaug-cg",
            Self::Dogleg => "dogleg",
            Self::MoreSorensen => "more-sorensen",
            Self::Gltr => "gltr",
        }
    }

    /// Parse the shared option name, or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(TrustRegionSubproblem);

/// Configure interval-bounded trust-region models, derivative work, and optional diagnostics.
#[derive(Clone, Debug)]
pub struct TrustRegionOptions {
    /// Maximum completed model trials. Zero evaluates only the starting scalar. Default: `100`.
    pub max_iterations: usize,
    /// Hard objective-call cap, including all derivative probes. Default: `None` (no cap).
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative projected-gradient tolerance, scaled by `max(1, initial norm)`.
    /// Default: `1e-6`.
    pub gradient_tolerance: f64,
    /// Positive finite numerical gradient step: relative, or absolute when
    /// `use_relative_step_size` is false. Default: [`DEFAULT_GRADIENT_STEP`].
    pub gradient_step: CoordinateControl,
    /// Model curvature source. Default: [`TrustRegionHessian::Exact`].
    ///
    /// Tradeoff: quasi-Newton updates avoid Hessian evaluations but use gradients even at
    /// rejected trials. Approximate curvature can change steps and termination. Updates
    /// exclude Hessian callbacks, product schemes and nondefault Hessian stencils.
    pub hessian: TrustRegionHessian,
    /// Positive finite numerical Hessian step: relative, or absolute when
    /// `use_relative_step_size` is false. Default: [`DEFAULT_HESSIAN_STEP`].
    pub hessian_step: CoordinateControl,
    /// Positive coordinate magnitude of relative steps, one value or one per coordinate; it sets
    /// the step scale near zero. Default: `1.0`.
    pub typical_x: CoordinateControl,
    /// Difference formula of the numerical gradient. Default: `Central`.
    ///
    /// `Forward` halves the gradient rows but has O(h) truncation error. Set `gradient_step` to
    /// [`DEFAULT_FORWARD_GRADIENT_STEP`](crate::differentiation::DEFAULT_FORWARD_GRADIENT_STEP)
    /// with it. The less accurate gradient can change the path, the counts, and the status.
    pub gradient_stencil: FirstDerivativeStencil,
    /// General stencil offsets of the numerical gradient, or `None` for `gradient_stencil`.
    /// Default: `None`.
    ///
    /// At least two distinct finite integers; they require `FirstDerivativeStencil::Central`.
    /// With offsets, the gradient and the Hessian are computed separately. Tradeoff: more rows per
    /// gradient, and the default step suits the three-point stencil.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General stencil offsets of the numerical Hessian, or `None` for the nominal stencil.
    /// Default: `None`.
    ///
    /// At least three distinct finite integers; they require `HessianDifferences::ObjectiveFourProbe`.
    /// Tradeoff: about `n^2` times the rows of one offset per Hessian.
    pub hessian_relative_points: Option<Array1<f64>>,
    /// Scale the steps by `max(|x_i|, typical_x_i)` (true), or use them as absolute steps.
    /// Default: `true`.
    ///
    /// It applies to every finite-difference derivative of the run. Tradeoff: an absolute step can
    /// round away at large coordinates; the representability check then returns a numerical error.
    pub use_relative_step_size: bool,
    /// Largest number of rows in one counted objective batch of a derivative sweep.
    ///
    /// `None` reserves one complete sweep. `Some(k)` reserves and evaluates each consecutive chunk
    /// of at most `k` rows separately. `Some(0)` is invalid. Default: `None`.
    pub evaluation_batch_size: Option<usize>,
    /// Keep the finite-difference records of the numerical derivatives in the iteration records.
    ///
    /// Default: `false`. A trial after a rejection reuses the derivatives of the unchanged design,
    /// so its record holds none. Tradeoff: a Hessian record holds about `2 n^2` rows per iteration;
    /// counts, iterates, and statuses do not change.
    pub retain_derivative_records: bool,
    /// Numerical Hessian formula without a Hessian callback. Default: `ObjectiveFourProbe`.
    ///
    /// `ObjectiveTwoProbe` evaluates about half the objective rows per Hessian with larger
    /// rounding noise. `GradientDifferences` differences the gradient callback and requires one.
    /// Both alternatives can change the path, the counts, and the status.
    pub hessian_differences: HessianDifferences,
    /// Difference gradient callbacks along each product direction. Default: `None`.
    ///
    /// A scheme requires a gradient callback and conflicts with a Hessian or product callback.
    /// Tradeoff: one or two gradient probes per product avoid storing the Hessian. Differencing
    /// errors can change the curvature test, iterates, and termination.
    pub hessian_vector_difference: Option<HessianVectorDifference>,
    /// Positive finite initial Euclidean step radius, in design units. Default: `1.0`.
    pub initial_radius: f64,
    /// Positive finite maximum radius, at least the initial radius. Default: `100.0`.
    pub maximum_radius: f64,
    /// Positive finite stopping radius, at most the initial radius. Default: `1e-12`.
    pub minimum_radius: f64,
    /// Accept a trial whose actual/predicted reduction ratio exceeds this finite threshold in
    /// `(0, 0.25)`. Default: `0.1`.
    pub acceptance_threshold: f64,
    /// Model solver. Default: [`TrustRegionSubproblem::SteihaugCg`].
    ///
    /// Dogleg factors the dense model to reach the Newton point directly.
    /// Moré–Sorensen also checks ball optimality and can require a dense eigendecomposition.
    /// Both exclude matrix-free products. They can cost more than truncated conjugate
    /// gradients and change the steps and termination.
    /// GLTR accepts dense models or products. It can improve on the first boundary step
    /// but stores each Lanczos vector and product and factors each reduced model.
    pub subproblem: TrustRegionSubproblem,
    /// Finite relative conjugate-gradient residual target in `(0, 1)`. Default: `0.1`.
    pub cg_tolerance: f64,
    /// Relative GLTR shifted residual tolerance in `(0, 1)`. Default: `1e-6`.
    /// Tradeoff: a larger tolerance can save products but miss useful curvature.
    pub gltr_tolerance: f64,
    /// Retain the model/trial history, independently of progress callbacks. Default: `true`.
    pub retain_history: bool,
    /// Include owned gradients and Hessians in the trial records. Default: `true`.
    pub retain_derivatives: bool,
    /// Positive history spacing; the first and the latest records are also selected.
    /// Default: `1`.
    pub history_stride: usize,
    /// Positive cap on the most recent selected records, or `None` for no cap. Default: `None`.
    pub history_limit: Option<usize>,
}

impl Default for TrustRegionOptions {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: None,
            gradient_tolerance: 1e-6,
            gradient_step: DEFAULT_GRADIENT_STEP.into(),
            hessian: TrustRegionHessian::Exact,
            hessian_step: DEFAULT_HESSIAN_STEP.into(),
            typical_x: 1.0.into(),
            gradient_stencil: FirstDerivativeStencil::Central,
            gradient_relative_points: None,
            hessian_relative_points: None,
            use_relative_step_size: true,
            evaluation_batch_size: None,
            retain_derivative_records: false,
            hessian_differences: HessianDifferences::ObjectiveFourProbe,
            hessian_vector_difference: None,
            initial_radius: 1.0,
            maximum_radius: 100.0,
            minimum_radius: 1e-12,
            acceptance_threshold: 0.1,
            subproblem: TrustRegionSubproblem::SteihaugCg,
            cg_tolerance: 0.1,
            gltr_tolerance: 1e-6,
            retain_history: true,
            retain_derivatives: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl TrustRegionOptions {
    /// Validate ordered finite radii, derivative steps and stencils, residual controls, and history settings.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain that its field states, for unordered radii
    /// (`minimum_radius <= initial_radius <= maximum_radius` must hold), and for stencil offsets
    /// that do not suit their stencil or Hessian formula.
    pub fn validate(&self) -> Result<()> {
        if !(0.0 < self.gltr_tolerance && self.gltr_tolerance < 1.0) {
            return Err(DesignOptError::InvalidInput(
                "gltr_tolerance must lie strictly between zero and one".into(),
            ));
        }
        if matches!(
            self.subproblem,
            TrustRegionSubproblem::Dogleg | TrustRegionSubproblem::MoreSorensen
        ) && self.hessian_vector_difference.is_some()
        {
            return Err(DesignOptError::InvalidInput(format!(
                "subproblem={} conflicts with hessian_vector_difference",
                self.subproblem.as_str()
            )));
        }
        if self.hessian != TrustRegionHessian::Exact
            && (self.hessian_vector_difference.is_some()
                || self.hessian_relative_points.is_some()
                || self.hessian_differences != HessianDifferences::ObjectiveFourProbe)
        {
            return Err(DesignOptError::InvalidInput(
                "hessian_vector_difference, hessian_relative_points and nondefault hessian_differences require hessian=exact".into(),
            ));
        }
        validate_first_derivative_points(
            self.gradient_relative_points.as_ref(),
            "gradient_relative_points",
            self.gradient_stencil,
        )?;
        validate_hessian_points(
            self.hessian_relative_points.as_ref(),
            self.hessian_differences,
        )?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        self.gradient_step.validate("gradient_step")?;
        self.hessian_step.validate("hessian_step")?;
        self.typical_x.validate("typical_x")?;
        for (name, value) in [
            ("initial_radius", self.initial_radius),
            ("maximum_radius", self.maximum_radius),
            ("minimum_radius", self.minimum_radius),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        if self.minimum_radius > self.initial_radius
            || self.initial_radius > self.maximum_radius
            || !self.gradient_tolerance.is_finite()
            || self.gradient_tolerance < 0.0
            || !self.acceptance_threshold.is_finite()
            || self.acceptance_threshold <= 0.0
            || self.acceptance_threshold >= 0.25
            || !self.cg_tolerance.is_finite()
            || self.cg_tolerance <= 0.0
            || self.cg_tolerance >= 1.0
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput("trust-region controls require minimum <= initial <= maximum radius, nonnegative gradient tolerance, acceptance in (0,0.25), residual fraction in (0,1), and positive retention settings".into()));
        }
        Ok(())
    }
}

/// Explain why a truncated conjugate-gradient model solve stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CgStopReason {
    /// The selected solver used no conjugate-gradient iterations.
    NotRun,
    /// The model residual meets its relative target.
    ResidualTolerance,
    /// Nonpositive resolved directional curvature sent the step to the trust boundary.
    NegativeCurvature,
    /// The next positive-curvature step would leave the trust ball.
    TrustBoundary,
    /// The number of free coordinates limited the recurrence.
    DimensionLimit,
}

impl CgStopReason {
    /// Return the stable lowercase truncated-model stopping name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotRun => "not_run",
            Self::ResidualTolerance => "residual_tolerance",
            Self::NegativeCurvature => "negative_curvature",
            Self::TrustBoundary => "trust_boundary",
            Self::DimensionLimit => "dimension_limit",
        }
    }
}

impl serde::Serialize for CgStopReason {
    /// Keep the same diagnostic name in native and external records.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Explain why GLTR stopped expanding the Lanczos subspace.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GltrStopReason {
    /// The selected solver used no Lanczos iterations.
    NotRun,
    /// The number of Lanczos vectors reached the number of free coordinates.
    DimensionLimit,
    /// No independent direction remained to expand the subspace.
    Breakdown,
    /// The shifted residual met its target before breakdown or full dimension.
    ResidualTolerance,
}

impl GltrStopReason {
    /// Return the shared diagnostic name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotRun => "not_run",
            Self::DimensionLimit => "dimension_limit",
            Self::Breakdown => "breakdown",
            Self::ResidualTolerance => "residual_tolerance",
        }
    }
}

/// Store one model proposal separately from the retained design after acceptance or rejection.
#[derive(Clone, Debug, serde::Serialize)]
pub struct TrustRegionIteration {
    /// One-based attempted model trial.
    pub iteration: usize,
    /// Design at which the gradient and Hessian were formed.
    pub starting_point: Array1<f64>,
    /// Retained endpoint after the trial.
    pub point: Array1<f64>,
    /// Scalar at the retained endpoint.
    pub objective_value: f64,
    /// Starting gradient when derivative diagnostics are enabled.
    pub gradient: Option<Array1<f64>>,
    /// Starting symmetric Hessian when derivative diagnostics are enabled. None in matrix-free mode.
    pub hessian: Option<Array2<f64>>,
    /// `None` for exact curvature. True if the trial skipped the model update.
    ///
    /// A zero step, infinite merit or denied gradient prevents the update. SR1 also skips
    /// a zero denominator or `|r^T s| < 1e-8 ||s|| ||r||`. For BFGS see [`damped_bfgs_hessian_update`].
    pub hessian_update_skipped: Option<bool>,
    /// Positive, negative and zero eigenvalue counts of the quasi-Newton model used for the trial.
    /// Only retained derivatives incur the cubic factorization cost. Absent for exact curvature,
    /// omitted derivatives or a factorization outside the floating-point range.
    pub hessian_inertia: Option<(usize, usize, usize)>,
    /// Finite-difference record of the gradient computed for this trial, with `retain_derivative_records`.
    ///
    /// None without the switch, for an analytic gradient, and for a trial that reuses the gradient
    /// of a rejected trial. With the shared Hessian sweep it is a copy of `hessian_record`.
    pub gradient_record: Option<StencilDerivativeResult>,
    /// Finite-difference record of the objective Hessian computed for this trial, with the switch.
    ///
    /// None without the switch, for a Hessian callback, for `GradientDifferences`, and for a
    /// trial that reuses the Hessian of a rejected trial.
    pub hessian_record: Option<StencilDerivativeResult>,
    /// Proposed bounded design, whether accepted or rejected.
    pub trial_point: Array1<f64>,
    /// Trial scalar, unavailable when the budget prevented its call.
    ///
    /// `trust_region_with_constraints` reports `+inf` for a rejected trial (for example a barrier
    /// at or beyond its boundary); its actual reduction is then `-inf` and it has no ratio.
    pub trial_objective_value: Option<f64>,
    /// Actual rounded bounded displacement used by the quadratic prediction.
    pub search_direction: Array1<f64>,
    /// Radius used to construct this proposal.
    pub trust_radius: f64,
    /// Radius selected after its model-agreement test.
    pub next_trust_radius: f64,
    /// Predicted scalar reduction of the actual rounded displacement.
    pub predicted_reduction: f64,
    /// Observed reduction, unavailable when the trial was not evaluated.
    pub actual_reduction: Option<f64>,
    /// Actual/predicted reduction, absent for an unavailable trial or nonpositive prediction.
    ///
    /// Also absent in `trust_region_with_constraints` when the trial or the current merit is `+inf`;
    /// the order of the two merits then decides acceptance.
    pub reduction_ratio: Option<f64>,
    /// True only when model agreement passed the configured threshold.
    pub step_accepted: bool,
    /// Iterations performed by the truncated conjugate-gradient model solve.
    pub cg_iterations: usize,
    /// Conjugate-gradient stopping condition.
    pub cg_stop_reason: CgStopReason,
    /// Number of Lanczos vectors generated. Zero for other methods.
    pub gltr_iterations: usize,
    /// Lanczos stopping condition.
    pub gltr_stop_reason: GltrStopReason,
    /// True if the GLTR step satisfies `||g + H p + λ p|| <= gltr_tolerance * ||g||`
    /// on the free coordinates before box truncation and the Cauchy comparison.
    ///
    /// This test uses the stored products and the reduced shift λ. It cannot certify
    /// optimality over the full ball. None for other methods.
    pub subspace_converged: Option<bool>,
    /// Nonnegative Moré–Sorensen shift before box truncation. None for other methods.
    pub lambda_: Option<f64>,
    /// True if Moré–Sorensen added a null-space component at the singular shift.
    /// None for other methods.
    pub hard_case: Option<bool>,
    /// Moré–Sorensen shift trials for the secular equation. Zero if none were needed.
    pub secular_iterations: usize,
    /// True when the actual step satisfies the Moré–Sorensen conditions on free coordinates.
    ///
    /// A positive shift requires a boundary step. The radius and scaled equation residual
    /// use a relative tolerance of 128 machine epsilons per free coordinate.
    /// Box truncation or motion of a held coordinate invalidates the check. None for other methods.
    pub ball_optimal: Option<bool>,
    /// True when Cholesky factorization failed and dogleg used the Cauchy step.
    pub subproblem_fallback: bool,
    /// True for a subproblem fallback or when the Cauchy step improved the clipped step.
    /// A regular first segment of the dogleg path is neither.
    pub used_cauchy_step: bool,
    /// Stationarity norm at the retained design, absent after an incomplete accepted gradient.
    pub projected_gradient_norm: Option<f64>,
    /// Cumulative invoked objective, derivative, and model-solve work.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since this solver call began.
    pub elapsed_seconds: f64,
}

/// Observe completed trials and return true for a non-successful requested stop.
/// A denied quasi-Newton gradient preserves the trial in history but skips this callback.
pub type TrustRegionProgressCallback<'a> = dyn FnMut(&TrustRegionIteration) -> bool + 'a;

/// Return a bounded local endpoint with stable first-order and model-agreement evidence.
#[derive(Clone, Debug, serde::Serialize)]
pub struct TrustRegionResult {
    /// Finite retained design inside the box.
    pub point: Array1<f64>,
    /// Scalar at the retained design, absent only after a zero-budget initial stop.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting scalar, absent when no initial call was made.
    pub initial_objective_value: Option<f64>,
    /// Termination, independent of history retention.
    ///
    /// `Converged` means that the projected gradient met
    /// `|pg|_inf <= gradient_tolerance * max(1, |pg_0|_inf)`. `NoFeasibleStep` means that the
    /// radius fell below `minimum_radius`, or that only rounding-scale bound motion remained,
    /// before stationarity. `NumericalError` means that the model arithmetic or the
    /// actual-to-predicted reduction ratio left the finite range.
    pub status: OptimizationStatus,
    /// Solver termination before later final qualification.
    pub solver_status: OptimizationStatus,
    /// True only after stable projected stationarity and feasibility were verified.
    ///
    /// `trust_region` verifies the box only. `trust_region_with_constraints` also requires the
    /// residuals of its constraints to meet their tolerances at the returned design.
    pub success: bool,
    /// Feasibility of the retained design, or `None` without evidence.
    ///
    /// `trust_region` reports inclusive box feasibility and checks no general constraint.
    /// `trust_region_with_constraints` reports the box and the residual tolerances.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess (tolerance zero) of the evidence that decided `feasible`, in
    /// residual units, or `None` when `feasible` is `None`.
    ///
    /// `trust_region` returns designs inside the box and checks no constraint, so it reports
    /// `Some(0.0)` whenever `feasible` is `Some(true)`. `trust_region_with_constraints` reports the
    /// violation of the residuals that decided feasibility.
    pub constraint_violation: Option<f64>,
    /// Human-readable termination evidence.
    pub message: String,
    /// Completed evaluated model trials. Budget-denied trial proposals are excluded.
    pub n_iterations: usize,
    /// Invoked objective rows/batches, completed derivatives, and attempted model solves.
    pub counts: EvaluationCounts,
    /// Stationarity norm at the final retained design, when its gradient is available.
    pub projected_gradient_norm: Option<f64>,
    /// Radius after the last model-agreement test.
    pub final_radius: f64,
    /// Total wall-clock seconds, including user callbacks.
    pub elapsed_seconds: f64,
    /// Optional selected trial/model records.
    pub history: Vec<TrustRegionIteration>,
}

/// Minimize one bounded finite scalar with Newton or quasi-Newton trust-region trials.
///
/// Inputs: a mutable objective, one finite design inside `bounds`, the options, optional analytic
/// gradient and Hessian callbacks, and an optional progress callback that observes every
/// completed trial, independently of the retained history. Numerical derivatives keep every probe
/// inside the box. Output: the retained endpoint, first-order evidence, actual work counts, radii,
/// and the optional history. Budgets and limits of the model arithmetic end the run with a status,
/// not an error.
///
/// Radius rule: a trial is accepted when it strictly decreases the scalar and its agreement ratio
/// exceeds `acceptance_threshold`. A ratio below `0.25` (or no ratio) quarters the radius. A ratio
/// above `0.75` with a step of at least `0.9` times the radius doubles it, up to `maximum_radius`.
/// The [module documentation](crate::trust_region) explains the trial model and the limits.
///
/// For dense Newton models with equal gradient and Hessian steps, a central gradient, no offsets and no
/// derivative callbacks, the axial Hessian samples give the gradient. The mixed Hessian samples then run only after the stationarity test fails.
///
/// A `hessian_vector_function(point, vector)` supplies the product of a symmetric Hessian
/// with the vector. The solver does not check symmetry. Without a product callback,
/// [`TrustRegionOptions::hessian_vector_difference`] selects matrix-free gradient differences.
/// Both modes conflict with dogleg, Moré–Sorensen, dense Hessian callbacks and nondefault dense stencils.
/// Quasi-Newton models use neither Hessian callback. They evaluate the trial gradient before
/// calling [`TrustRegionProgressCallback`]. Updates do not count as Hessian evaluations.
///
/// # Errors
///
/// `InvalidInput` for invalid options; an empty start, a start with nonfinite values, or a start
/// outside `bounds` or of another length; and `GradientDifferences` with neither a gradient nor a
/// Hessian callback. `Numerical` when a finite-difference step cannot place distinct finite probes.
/// Callback errors propagate.
#[allow(clippy::too_many_arguments)]
pub fn trust_region(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &TrustRegionOptions,
    gradient_callback: Option<&mut dyn Gradient>,
    hessian_callback: Option<&mut dyn Hessian>,
    hessian_vector_function: Option<&mut HessianVectorFunction<'_>>,
    progress: Option<&mut TrustRegionProgressCallback<'_>>,
) -> Result<TrustRegionResult> {
    let mut calls = CountedObjective::new(objective, options.max_evaluations);
    trust_region_counted(
        &mut calls,
        initial_point,
        bounds,
        options,
        gradient_callback,
        hessian_callback,
        hessian_vector_function,
        progress,
    )
}

/// Minimize the constraint merit of a bounded scalar with truncated-Newton trust-region trials.
///
/// Inputs follow [`trust_region`], plus `constraints` (residuals and tolerances) and `evaluation`,
/// the scalarization and constraint-merit policy of the minimized merit, applied to the residuals
/// of `constraints`. The default policy has no terms, so the merit equals the objective; the
/// residuals are still evaluated and qualify the returned design. A supplied gradient or Hessian
/// must be that of the merit. `options.max_evaluations` caps objective plus constraint rows.
///
/// The result follows [`trust_region`]: `objective_value`, the records, and
/// `initial_objective_value` report the merit; `feasible`, `success`, `status`, and
/// `constraint_violation` come from the final qualification, which follows
/// [`gradient_method_with_constraints`](crate::gradient_methods::gradient_method_with_constraints);
/// `counts` reports the physical objective and constraint rows and batches. A merit minimum
/// outside the constraints reports `Infeasible`, without success.
///
/// A `+inf` trial merit is a rejected trial at any finite merit magnitude: its record holds the
/// trial merit `+inf`, the actual reduction `-inf`, and no ratio, and the radius contracts to a
/// quarter. From a start with the merit `+inf` (outside a barrier interior, with supplied
/// derivatives), a finite trial merit is a decrease and is accepted, and a long step expands the
/// radius, as an infinite ratio does. These infinities do not end the run with `NumericalError`.
///
/// # Errors
///
/// `InvalidInput`, before any model call: an invalid policy, invalid tolerances or no residual,
/// and the input errors of [`trust_region`]. `Evaluation`: a `+inf` merit at a finite-difference
/// probe. Callback errors propagate.
#[allow(clippy::too_many_arguments)]
pub fn trust_region_with_constraints(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &TrustRegionOptions,
    evaluation: &EvaluationOptions,
    gradient_callback: Option<&mut dyn Gradient>,
    hessian_callback: Option<&mut dyn Hessian>,
    hessian_vector_function: Option<&mut HessianVectorFunction<'_>>,
    progress: Option<&mut TrustRegionProgressCallback<'_>>,
) -> Result<TrustRegionResult> {
    let (mut result, qualified) = minimize_merit(
        objective,
        bounds,
        constraints,
        options.max_evaluations,
        evaluation,
        |calls| {
            trust_region_counted(
                calls,
                initial_point,
                bounds,
                options,
                gradient_callback,
                hessian_callback,
                hessian_vector_function,
                progress,
            )
        },
        |result| CoreOutcome {
            point: result.point.clone(),
            evaluated: result.objective_value.is_some(),
            status: result.status,
            success: result.success,
        },
    )?;
    result.status = qualified.status;
    result.solver_status = qualified.solver_status;
    result.success = qualified.success;
    result.feasible = qualified.feasible;
    result.constraint_violation = qualified.constraint_violation;
    qualified.physical_counts(&mut result.counts);
    if let Some(message) = qualified.message {
        result.message = message.into();
    }
    Ok(result)
}

/// Run `trust_region` on an existing physical or transformed counting boundary.
///
/// Inputs and output follow `trust_region`. The caller owns the row limit, so
/// `options.max_evaluations` is unused here.
#[allow(clippy::too_many_arguments)]
fn trust_region_counted(
    calls: &mut CountedObjective<'_>,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &TrustRegionOptions,
    mut gradient_callback: Option<&mut dyn Gradient>,
    mut hessian_callback: Option<&mut dyn Hessian>,
    mut hessian_vector_function: Option<&mut HessianVectorFunction<'_>>,
    mut progress: Option<&mut TrustRegionProgressCallback<'_>>,
) -> Result<TrustRegionResult> {
    let start = Instant::now();
    options.validate()?;
    validate_domain(initial_point, Some(bounds))?;
    let mut current = initial_point.to_owned();
    calls.counts.analytic_gradient = gradient_callback.as_ref().map(|_| 0);
    calls.counts.analytic_hessian = hessian_callback.as_ref().map(|_| 0);
    let quasi_newton = options.hessian != TrustRegionHessian::Exact;
    if quasi_newton && (hessian_callback.is_some() || hessian_vector_function.is_some()) {
        return Err(DesignOptError::InvalidInput(
            "Hessian callbacks and hessian_vector_function require hessian=exact".into(),
        ));
    }
    let matrix_free =
        options.hessian_vector_difference.is_some() || hessian_vector_function.is_some();
    if matches!(
        options.subproblem,
        TrustRegionSubproblem::Dogleg | TrustRegionSubproblem::MoreSorensen
    ) && hessian_vector_function.is_some()
    {
        return Err(DesignOptError::InvalidInput(format!(
            "subproblem={} conflicts with hessian_vector_function",
            options.subproblem.as_str()
        )));
    }
    if options.hessian_vector_difference.is_some()
        && (gradient_callback.is_none() || hessian_vector_function.is_some())
    {
        return Err(DesignOptError::InvalidInput(
            "hessian_vector_difference requires a gradient and no hessian_vector_function".into(),
        ));
    }
    if matrix_free
        && (hessian_callback.is_some()
            || options.hessian_relative_points.is_some()
            || options.hessian_differences != HessianDifferences::ObjectiveFourProbe)
    {
        return Err(DesignOptError::InvalidInput(
            "Matrix-free products conflict with dense Hessian callbacks and stencils".into(),
        ));
    }
    if options.hessian_differences == HessianDifferences::GradientDifferences
        && hessian_callback.is_none()
        && gradient_callback.is_none()
    {
        return Err(DesignOptError::InvalidInput(
            "hessian_differences GradientDifferences requires a gradient callback".into(),
        ));
    }
    // With the central stencil, equal steps, nominal offsets, and no derivative callbacks, the
    // Hessian axial samples also give the gradient. The axial stage runs before the stationarity
    // test; the mixed stage runs after it. General offsets compute the gradient and the Hessian
    // separately.
    let dimension = current.len();
    let shared_stencil = !matrix_free
        && !quasi_newton
        && gradient_callback.is_none()
        && hessian_callback.is_none()
        && options.gradient_stencil == FirstDerivativeStencil::Central
        && options.gradient_relative_points.is_none()
        && options.hessian_relative_points.is_none()
        && matches!(
            (
                options.gradient_step.expand(dimension, "gradient_step"),
                options.hessian_step.expand(dimension, "hessian_step"),
            ),
            (Ok(gradient_step), Ok(hessian_step)) if gradient_step == hessian_step
        );
    let diagnostics = options.retain_history || progress.is_some();
    let gradient_controls = DerivativeControls {
        step: &options.gradient_step,
        typical_x: &options.typical_x,
        use_relative_step_size: options.use_relative_step_size,
        relative_points: options.gradient_relative_points.as_ref(),
        evaluation_batch_size: options.evaluation_batch_size,
        retain_record: diagnostics && options.retain_derivative_records,
    };
    let hessian_controls = HessianControls {
        derivative: DerivativeControls {
            step: &options.hessian_step,
            relative_points: options.hessian_relative_points.as_ref(),
            ..gradient_controls
        },
        differences: options.hessian_differences,
    };
    // The record of the gradient that the next trial record uses.
    let mut gradient_record: Option<StencilDerivativeResult> = None;
    let initial_value = calls.evaluate(current.view())?;
    let mut value = initial_value;
    let mut gradient: Option<Array1<f64>> = None;
    let mut hessian: Option<Array2<f64>> = None;
    let mut axial: Option<AxialStage> = None;
    let mut radius = options.initial_radius;
    let mut norm = None;
    let mut stationarity_scale: Option<f64> = None;
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut status = if value.is_some() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::MaxEvaluations
    };
    let mut message = "Maximum model trials reached without a stationarity certificate.";

    for iteration in 1..=options.max_iterations {
        let Some(current_value) = value else { break };
        if gradient.is_none() {
            gradient = trust_gradient(
                calls,
                &current,
                current_value,
                bounds,
                &gradient_controls,
                &hessian_controls.derivative,
                options.gradient_stencil,
                shared_stencil,
                &mut axial,
                &mut gradient_callback,
            )?
            .map(|computed| {
                gradient_record = computed.record;
                computed.value
            });
        }
        let Some(g) = gradient.as_ref() else {
            if (matrix_free || quasi_newton) && gradient_callback.is_some() {
                calls.counts.gradient += 1;
            }
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        norm = Some(projected_gradient_norm(current.view(), g.view(), bounds)?);
        let threshold = options.gradient_tolerance
            * *stationarity_scale.get_or_insert(norm.expect("gradient norm").max(1.0));
        if norm.is_some_and(|measure| measure <= threshold) {
            status = OptimizationStatus::Converged;
            message = "Stable projected gradient is within gradient_tolerance.";
            break;
        }
        // Only a newly computed Hessian has a record in this trial.
        let mut hessian_record = None;
        if hessian.is_none() && quasi_newton {
            hessian = Some(Array2::eye(dimension));
        }
        if hessian.is_none() && !matrix_free {
            let computed = match axial.take() {
                Some(stage) => complete_axial_hessian(
                    calls,
                    &current,
                    bounds,
                    stage,
                    options.hessian_differences,
                    &hessian_controls.derivative,
                )?,
                None => calculate_solver_hessian(
                    calls,
                    &current,
                    current_value,
                    Some(g),
                    bounds,
                    &hessian_controls,
                    &mut hessian_callback,
                    &mut gradient_callback,
                )?,
            };
            hessian = computed.map(|computed| {
                hessian_record = computed.record;
                computed.value
            });
            if shared_stencil {
                // The gradient came from the axial samples of this sweep, so it shares its evidence.
                gradient_record = hessian_record.clone();
            }
        }
        let h = hessian.as_ref();
        if h.is_none() && !matrix_free {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let free = free_coordinates(&current, g, bounds);
        let mut projected_negative = -g;
        for i in 0..current.len() {
            if !free[i] {
                projected_negative[i] = 0.0;
            }
        }
        if projected_negative.iter().all(|&d| d == 0.0) {
            status = OptimizationStatus::NoFeasibleStep;
            message = "Only rounding-scale bound motion remains before stationarity.";
            break;
        }
        calls.counts.subproblems += 1;
        let mut apply = |vector: &Array1<f64>| -> Result<Option<Array1<f64>>> {
            if let Some(matrix) = h {
                return Ok(Some(matrix.dot(vector)));
            }
            let result = if let Some(difference) = options.hessian_vector_difference {
                let callback = gradient_callback
                    .as_deref_mut()
                    .expect("validated gradient");
                let mut scalar = CountedScalar::new(calls, current.len());
                let mut probes = 0;
                let mut probe = |x: ArrayView1<'_, f64>| {
                    probes += 1;
                    let value = callback.evaluate_with_objective(&mut scalar, x)?;
                    // A callback may catch the budget error. Do not start another probe.
                    if scalar.exhausted() {
                        return Err(DesignOptError::Evaluation(
                            "Gradient probe exceeded the budget".into(),
                        ));
                    }
                    Ok(value)
                };
                let result = hessian_vector_product(
                    current.view(),
                    vector.view(),
                    None,
                    Some(&mut probe),
                    Some(g.view()),
                    Some(bounds),
                    difference,
                );
                let exhausted = scalar.exhausted();
                calls.counts.gradient += probes;
                *calls.counts.analytic_gradient.get_or_insert(0) += probes;
                if exhausted {
                    return Ok(None);
                }
                result?
            } else {
                hessian_vector_product(
                    current.view(),
                    vector.view(),
                    hessian_vector_function.as_deref_mut(),
                    None,
                    None,
                    Some(bounds),
                    HessianVectorDifference::OneSided,
                )?
            };
            if vector.iter().any(|&value| value != 0.0) {
                calls.counts.hessian_vector_products += 1;
            }
            Ok(Some(result))
        };
        let gradient_norm = stable_norm(&projected_negative);
        let mut cauchy_length;
        let mut ball = None;
        let mut gltr_iterations = 0;
        let mut gltr_stop_reason = GltrStopReason::NotRun;
        let mut subspace_converged = None;
        let model = match options.subproblem {
            TrustRegionSubproblem::Dogleg | TrustRegionSubproblem::MoreSorensen => {
                let matrix = h.expect("validated dense model");
                // A unit direction gives the line minimum in units of step length.
                projected_negative /= gradient_norm;
                let curvature = projected_negative.dot(&matrix.dot(&projected_negative));
                if !gradient_norm.is_finite() || !curvature.is_finite() {
                    status = OptimizationStatus::NumericalError;
                    message = "Cauchy line minimization left its supported finite range.";
                    break;
                }
                cauchy_length = if curvature > 0.0 {
                    (gradient_norm / curvature).min(radius)
                } else {
                    radius
                };
                let (step, fallback) = if options.subproblem == TrustRegionSubproblem::MoreSorensen
                {
                    let indices: Vec<_> = (0..free.len()).filter(|&i| free[i]).collect();
                    let n = indices.len();
                    let reduced =
                        Array2::from_shape_fn((n, n), |(i, j)| matrix[(indices[i], indices[j])]);
                    let gradient = Array1::from_iter(indices.iter().map(|&i| g[i]));
                    let Some(solution) =
                        more_sorensen::more_sorensen_step(&reduced, &gradient, radius)
                    else {
                        status = OptimizationStatus::NumericalError;
                        message = "Moré–Sorensen could not verify a finite ball solution.";
                        break;
                    };
                    let mut step = Array1::zeros(g.len());
                    for (&i, &v) in indices.iter().zip(&solution.step) {
                        step[i] = v;
                    }
                    ball = Some((solution, reduced, gradient, indices));
                    (step, false)
                } else {
                    let cauchy = &projected_negative * cauchy_length;
                    let Some(proposal) =
                        dogleg_step(matrix, g, &free, cauchy, cauchy_length, radius)
                    else {
                        status = OptimizationStatus::NumericalError;
                        message = "Dogleg step arithmetic left its supported finite range.";
                        break;
                    };
                    proposal
                };
                ModelStep {
                    step,
                    products: None,
                    cg_iterations: 0,
                    cg_stop_reason: CgStopReason::NotRun,
                    subproblem_fallback: fallback,
                }
            }
            TrustRegionSubproblem::Gltr => {
                let lanczos = match gltr::gltr_step(
                    &projected_negative,
                    &mut apply,
                    &free,
                    radius,
                    options.gltr_tolerance,
                )? {
                    KrylovOutcome::Solved(solution) => solution,
                    KrylovOutcome::Budget => {
                        status = OptimizationStatus::MaxEvaluations;
                        break;
                    }
                    KrylovOutcome::Numerical => {
                        status = OptimizationStatus::NumericalError;
                        message = "GLTR could not verify a finite reduced solution.";
                        break;
                    }
                };
                projected_negative = lanczos.cauchy_direction;
                cauchy_length = lanczos.cauchy_length;
                gltr_iterations = lanczos.iterations;
                gltr_stop_reason = lanczos.stop_reason;
                subspace_converged = Some(lanczos.subspace_converged);
                ModelStep {
                    step: lanczos.step,
                    products: Some(lanczos.products),
                    cg_iterations: 0,
                    cg_stop_reason: CgStopReason::NotRun,
                    subproblem_fallback: false,
                }
            }
            TrustRegionSubproblem::SteihaugCg => {
                let cg = match truncated_cg(
                    g,
                    &mut apply,
                    matrix_free,
                    &free,
                    radius,
                    options.cg_tolerance,
                )? {
                    KrylovOutcome::Solved(cg) => cg,
                    KrylovOutcome::Budget => {
                        status = OptimizationStatus::MaxEvaluations;
                        break;
                    }
                    KrylovOutcome::Numerical => {
                        status = OptimizationStatus::NumericalError;
                        message =
                            "Conjugate-gradient model arithmetic left its supported finite range.";
                        break;
                    }
                };
                // The first CG direction is the projected negative gradient.
                let curvature = match h {
                    Some(matrix) => projected_negative.dot(&matrix.dot(&projected_negative)),
                    None => {
                        projected_negative.dot(&cg.products.as_ref().expect("CG products").first)
                    }
                };
                cauchy_length = radius / gradient_norm;
                if curvature > 0.0 {
                    cauchy_length =
                        cauchy_length.min(projected_negative.dot(&projected_negative) / curvature);
                }
                cg
            }
        };
        let fraction = maximum_step(&current, &model.step, bounds).min(1.0);
        let mut displacement = &model.step * fraction;
        cauchy_length = cauchy_length.min(maximum_step(&current, &projected_negative, bounds));
        let cauchy = &projected_negative * cauchy_length;
        let (mut displacement_product, cauchy_product) = match h {
            Some(matrix) => (matrix.dot(&displacement), matrix.dot(&cauchy)),
            None => {
                let products = model.products.expect("matrix-free step products");
                (products.step * fraction, products.first * cauchy_length)
            }
        };
        let reduction = model_reduction(g, &displacement_product, &displacement);
        let cauchy_reduction = model_reduction(g, &cauchy_product, &cauchy);
        if !reduction.is_finite() || !cauchy_reduction.is_finite() {
            status = OptimizationStatus::NumericalError;
            message = "Quadratic model reduction is not finite.";
            break;
        }
        let used_cauchy = model.subproblem_fallback || cauchy_reduction > reduction;
        if used_cauchy {
            displacement = cauchy;
            displacement_product = cauchy_product;
        }
        let mut trial = bounded_step_point(&current, 1.0, &displacement, bounds);
        for i in 0..current.len() {
            if !free[i] && g[i] > 0.0 && bounds.lower()[i].is_finite() {
                trial[i] = bounds.lower()[i];
            }
            if !free[i] && g[i] < 0.0 && bounds.upper()[i].is_finite() {
                trial[i] = bounds.upper()[i];
            }
        }
        let actual_step = &trial - &current;
        let ball_optimal = ball.as_ref().map(|(solution, matrix, gradient, indices)| {
            fraction == 1.0
                && actual_step
                    .iter()
                    .zip(&free)
                    .all(|(&v, &active)| active || v == 0.0)
                && solution.certifies(
                    &Array1::from_iter(indices.iter().map(|&i| actual_step[i])),
                    matrix,
                    gradient,
                    radius,
                )
        });
        let solution = ball.map(|(solution, ..)| solution);
        if actual_step != displacement {
            let mut direction = actual_step.clone();
            if options.hessian_vector_difference.is_some() {
                project_free(&mut direction, &free);
            }
            let Some(product) = apply(&direction)? else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            displacement_product = product;
            if options.hessian_vector_difference.is_some() {
                project_free(&mut displacement_product, &free);
            }
        }
        displacement = actual_step;
        let predicted = model_reduction(g, &displacement_product, &displacement);
        let Some(scalar) = calls.evaluate(trial.view())? else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        let trial_value = Some(scalar);
        // A merit run (`trust_region_with_constraints`) marks a rejected design with the merit
        // `+inf`, which ranks after every finite merit. When the trial or the current design has
        // that merit, the actual reduction is infinite (or NaN for two rejected designs), so the
        // agreement ratio is `+inf` for a finite trial from a rejected design and `-inf` otherwise.
        // The order of the two merits then decides, at any finite merit magnitude: a trial at
        // `+inf` is rejected and contracts the radius. This infinity is not a numerical failure.
        let rejected_merit = scalar == f64::INFINITY || current_value == f64::INFINITY;
        let actual = trial_value.map(|scalar| current_value - scalar);
        let raw_ratio = actual.and_then(|reduction| {
            if predicted > 0.0 && predicted.is_finite() && reduction.is_finite() {
                Some(reduction / predicted)
            } else {
                None
            }
        });
        let ratio_overflow = raw_ratio.is_some_and(|agreement| !agreement.is_finite());
        let ratio = raw_ratio.filter(|agreement| agreement.is_finite());
        let accepted = if rejected_merit {
            predicted > 0.0 && predicted.is_finite() && scalar < current_value
        } else {
            ratio.is_some_and(|agreement| {
                agreement.is_finite() && agreement > options.acceptance_threshold
            }) && trial_value.is_some_and(|scalar| scalar < current_value)
        };
        let mut next_radius = radius;
        if rejected_merit {
            // The radius rule of an infinite ratio: contract after rejection, expand a long step.
            if !accepted {
                next_radius = radius * 0.25;
            } else if stable_norm(&displacement) >= 0.9 * radius {
                next_radius = (2.0 * radius).min(options.maximum_radius);
            }
        } else if !ratio_overflow {
            if ratio.is_none_or(|agreement| agreement < 0.25) {
                next_radius = radius * 0.25;
            } else if ratio.is_some_and(|agreement| agreement > 0.75)
                && stable_norm(&displacement) >= 0.9 * radius
            {
                next_radius = (2.0 * radius).min(options.maximum_radius);
            }
        }
        let next_point = if accepted {
            trial.clone()
        } else {
            current.clone()
        };
        let next_value = if accepted { scalar } else { current_value };
        if accepted {
            norm = None;
        }
        let mut hessian_inertia = None;
        let mut hessian_update_skipped = None;
        let mut updated_hessian = None;
        let mut trial_gradient = None;
        let mut denied_gradient = false;
        if quasi_newton {
            let model = h.expect("dense quasi-Newton model");
            if diagnostics && options.retain_derivatives {
                // Unavailable inertia must not affect the solver path.
                hessian_inertia = crate::bunch_kaufman(model.view())
                    .ok()
                    .map(|factor| factor.inertia());
            }
            // Even a rejection measures curvature along the actual bounded step.
            hessian_update_skipped = Some(true);
            if scalar.is_finite() && displacement.iter().any(|&v| v != 0.0) {
                trial_gradient = calculate_gradient(
                    calls,
                    &trial,
                    scalar,
                    bounds,
                    &gradient_controls,
                    options.gradient_stencil,
                    &mut gradient_callback,
                )?;
                denied_gradient = trial_gradient.is_none();
                if denied_gradient && gradient_callback.is_some() {
                    calls.counts.gradient += 1;
                }
            }
            if let Some(computed) = &trial_gradient {
                let change = &computed.value - g;
                if change.iter().any(|v| !v.is_finite()) {
                    return Err(DesignOptError::Numerical(
                        "Nonfinite gradient change".into(),
                    ));
                }
                updated_hessian = if options.hessian == TrustRegionHessian::Sr1 {
                    sr1_update(model, &displacement, &change)?
                } else {
                    let (updated, update) =
                        damped_bfgs_hessian_update(model, displacement.view(), change.view())?;
                    (!update.skipped).then_some(updated)
                };
                hessian_update_skipped = Some(updated_hessian.is_none());
                if accepted {
                    norm = Some(projected_gradient_norm(
                        trial.view(),
                        computed.value.view(),
                        bounds,
                    )?);
                }
            }
        }
        n_iterations = iteration;
        let record = TrustRegionIteration {
            iteration,
            starting_point: current.clone(),
            point: next_point.clone(),
            objective_value: next_value,
            gradient: (diagnostics && options.retain_derivatives).then(|| g.clone()),
            hessian: h
                .filter(|_| diagnostics && options.retain_derivatives)
                .cloned(),
            hessian_update_skipped,
            hessian_inertia,
            gradient_record: gradient_record.take(),
            hessian_record,
            trial_point: trial,
            trial_objective_value: trial_value,
            search_direction: displacement,
            trust_radius: radius,
            next_trust_radius: next_radius,
            predicted_reduction: predicted,
            actual_reduction: actual,
            reduction_ratio: ratio,
            step_accepted: accepted,
            cg_iterations: model.cg_iterations,
            cg_stop_reason: model.cg_stop_reason,
            gltr_iterations,
            gltr_stop_reason,
            subspace_converged,
            lambda_: solution.as_ref().map(|s| s.lambda_),
            hard_case: solution.as_ref().map(|s| s.hard_case),
            secular_iterations: solution.as_ref().map_or(0, |s| s.secular_iterations),
            ball_optimal,
            subproblem_fallback: model.subproblem_fallback,
            used_cauchy_step: used_cauchy,
            projected_gradient_norm: norm,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        let requested_stop =
            !denied_gradient && progress.as_mut().is_some_and(|callback| callback(&record));
        if options.retain_history {
            crate::results::retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |r| r.iteration,
            );
        }
        current = next_point;
        value = Some(next_value);
        radius = next_radius;
        if denied_gradient {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if updated_hessian.is_some() {
            hessian = updated_hessian;
        } else if accepted && !quasi_newton {
            hessian = None;
        }
        if requested_stop {
            status = OptimizationStatus::Stopped;
            message = "Stopped by progress callback without a convergence certificate.";
            break;
        }
        if ratio_overflow
            || !predicted.is_finite()
            || (!rejected_merit && actual.is_some_and(|reduction| !reduction.is_finite()))
        {
            status = OptimizationStatus::NumericalError;
            message = "Actual reduction, predicted reduction, or their agreement ratio left the finite supported range.";
            break;
        }

        if accepted && quasi_newton {
            gradient = trial_gradient.map(|computed| {
                gradient_record = computed.record;
                computed.value
            });
        }
        if accepted && !quasi_newton {
            gradient = trust_gradient(
                calls,
                &current,
                next_value,
                bounds,
                &gradient_controls,
                &hessian_controls.derivative,
                options.gradient_stencil,
                shared_stencil,
                &mut axial,
                &mut gradient_callback,
            )?
            .map(|computed| {
                gradient_record = computed.record;
                computed.value
            });
            let Some(new_gradient) = gradient.as_ref() else {
                if matrix_free && gradient_callback.is_some() {
                    calls.counts.gradient += 1;
                }
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            norm = Some(projected_gradient_norm(
                current.view(),
                new_gradient.view(),
                bounds,
            )?);
        }
        if accepted {
            let threshold =
                options.gradient_tolerance * stationarity_scale.expect("initial gradient scale");
            if norm.is_some_and(|measure| measure <= threshold) {
                status = OptimizationStatus::Converged;
                message = "Projected gradient meets the initial-gradient-scaled threshold.";
                break;
            }
        }
        if radius < options.minimum_radius {
            status = OptimizationStatus::NoFeasibleStep;
            message = "Trust radius fell below minimum_radius before stationarity.";
            break;
        }
    }
    if status == OptimizationStatus::MaxEvaluations {
        message = "Objective-call budget exhausted without exceeding its hard cap.";
    }
    let feasible = initial_value.map(|_| true);
    Ok(TrustRegionResult {
        point: current,
        objective_value: value,
        initial_point: initial_point.to_owned(),
        initial_objective_value: initial_value,
        status,
        solver_status: status,
        success: status == OptimizationStatus::Converged && feasible == Some(true),
        feasible,
        message: message.into(),
        n_iterations,
        counts: calls.counts,
        projected_gradient_norm: norm,
        final_radius: radius,
        constraint_violation: feasible.filter(|&inside| inside).map(|_| 0.0),
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: Vec::from(history),
    })
}

/// Return the symmetric rank-one correction to the model, or None for a skipped update.
pub(crate) fn sr1_update(
    model: &Array2<f64>,
    step: &Array1<f64>,
    change: &Array1<f64>,
) -> Result<Option<Array2<f64>>> {
    let mut residual = change - model.dot(step);
    if residual.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical("Nonfinite SR1 residual".into()));
    }
    let scale = residual.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if scale == 0.0 {
        return Ok(None);
    }
    // Scale before squaring to avoid overflow. One power cancels in the denominator.
    residual /= scale;
    let denominator = residual.dot(step);
    if !denominator.is_finite() {
        return Err(DesignOptError::Numerical(
            "Nonfinite SR1 denominator".into(),
        ));
    }
    if denominator == 0.0 || denominator.abs() < 1e-8 * stable_norm(step) * stable_norm(&residual) {
        return Ok(None);
    }
    let factor = scale / denominator;
    let updated = Array2::from_shape_fn(model.dim(), |(i, j)| {
        model[(i, j)] + factor * (residual[i] * residual[j])
    });
    if updated.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Numerical("Nonfinite SR1 Hessian".into()));
    }
    Ok(Some(updated))
}

/// Calculate the gradient at a trust-region design. None indicates a denied objective row.
///
/// Shared mode evaluates the axial Hessian samples with the Hessian controls, keeps them in
/// `axial` for the later mixed stage, and returns their gradient without a record (the Hessian
/// record covers it). Otherwise the analytic callback, the general offsets, or the selected
/// gradient stencil gives the gradient with its optional record, and `axial` stays empty.
#[allow(clippy::too_many_arguments)]
fn trust_gradient(
    calls: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    bounds: &PointBounds,
    gradient_controls: &DerivativeControls<'_>,
    hessian_controls: &DerivativeControls<'_>,
    stencil: FirstDerivativeStencil,
    shared_stencil: bool,
    axial: &mut Option<AxialStage>,
    callback: &mut Option<&mut dyn Gradient>,
) -> Result<Option<RecordedDerivative<Array1<f64>>>> {
    if shared_stencil {
        *axial = calculate_axial_stage(calls, point, value, bounds, hessian_controls)?;
        return Ok(axial.as_ref().map(|stage| RecordedDerivative {
            value: stage.gradient.clone(),
            record: None,
        }));
    }
    calculate_gradient(
        calls,
        point,
        value,
        bounds,
        gradient_controls,
        stencil,
        callback,
    )
}

/// Identify coordinates permitted by active-bound first-order conditions, including fixed coordinates.
fn free_coordinates(
    point: &Array1<f64>,
    gradient: &Array1<f64>,
    bounds: &PointBounds,
) -> Vec<bool> {
    (0..point.len())
        .map(|i| {
            let at_lower = bounds.lower()[i].is_finite()
                && point[i]
                    <= bounds.lower()[i]
                        + 8.0 * f64::EPSILON * point[i].abs().max(bounds.lower()[i].abs());
            let at_upper = bounds.upper()[i].is_finite()
                && point[i]
                    >= bounds.upper()[i]
                        - 8.0 * f64::EPSILON * point[i].abs().max(bounds.upper()[i].abs());
            !(bounds.lower()[i] == bounds.upper()[i]
                || at_lower && gradient[i] > 0.0
                || at_upper && gradient[i] < 0.0)
        })
        .collect()
}

/// Remove the components held by the box-constrained model.
fn project_free(vector: &mut Array1<f64>, free: &[bool]) {
    for (value, &active) in vector.iter_mut().zip(free) {
        if !active {
            *value = 0.0;
        }
    }
}

/// Keep the accumulated step product and the first product for the Cauchy comparison.
struct StepProducts {
    step: Array1<f64>,
    first: Array1<f64>,
}

enum KrylovOutcome<T> {
    Solved(T),
    Budget,
    Numerical,
}

/// Store the proposed step before box truncation, together with the solver diagnostics.
struct ModelStep {
    step: Array1<f64>,
    products: Option<StepProducts>,
    cg_iterations: usize,
    cg_stop_reason: CgStopReason,
    subproblem_fallback: bool,
}

/// Return the dogleg step and Cholesky failure flag, or None for a numerical failure.
fn dogleg_step(
    hessian: &Array2<f64>,
    gradient: &Array1<f64>,
    free: &[bool],
    cauchy: Array1<f64>,
    cauchy_length: f64,
    radius: f64,
) -> Option<(Array1<f64>, bool)> {
    let indices: Vec<_> = (0..free.len()).filter(|&i| free[i]).collect();
    let n = indices.len();
    let reduced = DMatrix::from_fn(n, n, |i, j| hessian[(indices[i], indices[j])]);
    let Some(factor) = reduced.cholesky() else {
        return Some((cauchy, true));
    };
    if cauchy_length >= radius {
        return Some((cauchy, false));
    }

    let rhs = DVector::from_iterator(n, indices.iter().map(|&i| -gradient[i]));
    let solution = factor.solve(&rhs);
    if !solution.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut newton = Array1::zeros(gradient.len());
    for (j, &i) in indices.iter().enumerate() {
        newton[i] = solution[j];
    }
    if stable_norm(&newton) <= radius {
        return Some((newton, false));
    }

    // A tiny radius divided by the Newton step length can round to zero.
    // Intersect the second leg with the unit sphere, then rescale the displacement.
    let direction = &newton - &cauchy;
    let norm = stable_norm(&direction);
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let unit = direction / norm;
    let projection = (&cauchy / radius).dot(&unit).max(0.0);
    let gap = ((radius - cauchy_length) / radius) * (1.0 + cauchy_length / radius);
    let distance = gap / ((projection * projection + gap).sqrt() + projection);
    Some((cauchy + unit * (radius * distance), false))
}

/// Approximately minimize a finite symmetric quadratic inside a trust ball on free coordinates.
fn truncated_cg(
    gradient: &Array1<f64>,
    apply: &mut impl FnMut(&Array1<f64>) -> Result<Option<Array1<f64>>>,
    matrix_free: bool,
    free: &[bool],
    radius: f64,
    tolerance: f64,
) -> Result<KrylovOutcome<ModelStep>> {
    let mut residual = gradient.clone();
    project_free(&mut residual, free);
    let mut squared = residual.dot(&residual);
    if !squared.is_finite() || squared <= 0.0 {
        return Ok(KrylovOutcome::Numerical);
    }
    let target = tolerance * squared.sqrt();
    let mut direction = -&residual;
    let mut step = Array1::zeros(gradient.len());
    let mut products = None;
    let mut reason = CgStopReason::DimensionLimit;
    let mut iterations = 0;
    for iteration in 1..=free.iter().filter(|&&active| active).count() {
        iterations = iteration;
        let Some(mut product) = apply(&direction)? else {
            return Ok(KrylovOutcome::Budget);
        };
        project_free(&mut product, free);
        if matrix_free && iteration == 1 {
            products = Some(StepProducts {
                step: Array1::zeros(step.len()),
                first: product.clone(),
            });
        }
        let curvature = direction.dot(&product);
        let Some(boundary) = boundary_length(&step, &direction, radius) else {
            return Ok(KrylovOutcome::Numerical);
        };
        if !curvature.is_finite() {
            return Ok(KrylovOutcome::Numerical);
        }
        let length = if curvature <= 0.0 {
            boundary
        } else {
            (squared / curvature).min(boundary)
        };
        step += &(&direction * length);
        if let Some(products) = products.as_mut() {
            products.step.scaled_add(length, &product);
        }
        if length == boundary {
            reason = if curvature <= 0.0 {
                CgStopReason::NegativeCurvature
            } else {
                CgStopReason::TrustBoundary
            };
            break;
        }
        residual += &(&product * length);
        let next_squared = residual.dot(&residual);
        if !next_squared.is_finite() {
            return Ok(KrylovOutcome::Numerical);
        }
        if next_squared.sqrt() <= target {
            reason = CgStopReason::ResidualTolerance;
            break;
        }
        direction = -&residual + &(&direction * (next_squared / squared));
        squared = next_squared;
    }
    if step.iter().any(|x| !x.is_finite()) {
        Ok(KrylovOutcome::Numerical)
    } else {
        Ok(KrylovOutcome::Solved(ModelStep {
            step,
            products,
            cg_iterations: iterations,
            cg_stop_reason: reason,
            subproblem_fallback: false,
        }))
    }
}

/// Find the positive ray length reaching the trust sphere using radius-scaled geometry.
fn boundary_length(step: &Array1<f64>, direction: &Array1<f64>, radius: f64) -> Option<f64> {
    let norm = stable_norm(direction);
    if norm == 0.0 || !norm.is_finite() {
        return None;
    }
    let unit = direction / norm;
    let scaled = step / radius;
    let cross = scaled.dot(&unit);
    let gap = (1.0 - scaled.dot(&scaled)).max(0.0);
    let root = (cross * cross + gap).sqrt();
    let distance = if cross > 0.0 {
        gap / (root + cross)
    } else {
        root - cross
    };
    let length = (radius / norm) * distance;
    if length.is_finite() && length >= 0.0 {
        Some(length)
    } else {
        None
    }
}

/// Return predicted scalar decrease of a finite displacement in its quadratic Taylor model.
fn model_reduction(gradient: &Array1<f64>, product: &Array1<f64>, step: &Array1<f64>) -> f64 {
    -gradient.dot(step) - 0.5 * step.dot(product)
}
