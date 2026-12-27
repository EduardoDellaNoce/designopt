//! Minimize bounded scalars with explicit gradient, conjugacy, inverse-curvature, or Newton steps.
//!
//! Each iteration computes a search direction at the current design, runs one line search along
//! it, and keeps the endpoint. The four methods differ only in the direction:
//!
//! - Steepest descent uses `d = -g`.
//! - Conjugate gradients use `d = -pg + beta * previous_direction`, with the Fletcher-Reeves
//!   `beta = |pg_k|^2 / |pg_(k-1)|^2` by default. The first step, a changed set of blocked
//!   coordinates, and a non-descent recurrence restart with `beta = 0`.
//! - Quasi-Newton keeps a dense inverse-Hessian approximation `H`. The Broyden-Fletcher-Goldfarb-Shanno
//!   (BFGS) and Davidon-Fletcher-Powell (DFP) updates fit the latest step `s` and gradient change
//!   `y` by imposing `H_new y = s`. Both project the old matrix and add `s s^T / (y^T s)`.
//!   BFGS projects with `I - s y^T / (y^T s)`. DFP uses `H y` in place of `s` in the projection.
//!   BFGS is the default because DFP can be slow to correct a poor curvature estimate.
//! - Modified Newton solves the Hessian system of the free coordinates after the smallest identity
//!   shift that lets a Cholesky factorization succeed (start `1e-3 - min(diagonal)`, then double).
//!
//! `pg` is the projected gradient: outward components at an exactly active bound are zero. Every
//! direction drops outward motion at such a face. A direction that is not a descent direction
//! falls back to `-pg`. With active coordinates `A` and free coordinates `F`, quasi-Newton uses the
//! Schur complement `H_FF - H_FA * solve(H_AA, H_AF)`, the inverse of the free block of the
//! Hessian, not only `H_FF`. [`gradient_method_with_constraints`] minimizes the merit of an
//! [`EvaluationOptions`] policy and then reads the residuals of the returned design.
//!
//! Steepest descent gives the largest first-order decrease per unit step, but zigzags in narrow
//! valleys. Conjugate directions remove that zigzag on a quadratic. BFGS builds curvature from
//! gradient differences, so it approaches Newton steps without second derivatives; the curvature
//! guard keeps `H` positive definite. The Newton shift makes the local model convex, so its step is
//! a descent step. A small objective change shows stagnation, not stationarity, so `Converged`
//! always needs the stationarity test `|pg|_inf <= gradient_tolerance * max(1, |pg_0|_inf)`.
//!
//! With exact line searches on a strictly convex quadratic without active bounds, all built-in
//! conjugate-gradient formulas agree. Each direction preserves the line minima along earlier
//! directions. In exact arithmetic at most one step per variable is needed. On other objectives,
//! Fletcher-Reeves, Polak-Ribière+ and Hestenes-Stiefel assume strong Wolfe steps. The usual
//! Fletcher-Reeves descent argument requires a curvature fraction below one half. Dai-Yuan
//! assumes standard Wolfe steps. Hager-Zhang pairs its descent formula with an approximate
//! Wolfe search. Other combinations are allowed. A bound can truncate the step.
//!
//! Limits: dense `H` and Hessians need quadratic storage; [`crate::limited_memory_bfgs()`] avoids
//! it. The golden-section search assumes a locally unimodal line. No result certifies a global
//! optimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use crate::PointBounds;
use designopt_core::{DerivativeOrder, DesignOptError, Result, StencilDerivativeResult};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, Axis};

use crate::constrained::{CoreOutcome, NonlinearConstraints, minimize_merit};
use crate::differentiation::{
    AxialStage, CoordinateControl, DEFAULT_GRADIENT_STEP, DEFAULT_HESSIAN_STEP, DerivativeControls,
    FirstDerivativeStencil, Hessian, HessianControls, HessianDifferences, InverseUpdateForm,
    RecordedDerivative, bfgs_inverse_update, bfgs_product_update, bounded_step_point,
    calculate_axial_stage, calculate_gradient, calculate_solver_hessian, complete_axial_hessian,
    dfp_inverse_update, general_objective_derivative, is_descent, maximum_step,
    normalize_direction, project_direction, projected_gradient, stable_norm, validate_domain,
    validate_evaluation_batch_size, validate_first_derivative_points, validate_hessian_points,
};
use crate::evaluation::CountedObjective;
use crate::line_search::{
    LineDomain, LineSearch, LineSearchOptions, ScalarLineSearchResult, custom_search_counted,
    search_counted,
};
use crate::{
    ConvergenceState, EvaluationCounts, EvaluationOptions, Gradient, Objective, OptimizationStatus,
};

/// Configure interval-bounded gradient methods and their progress and stationarity checks.
#[derive(Clone, Debug)]
pub struct LocalOptions {
    /// Maximum completed line searches. Zero evaluates the initial scalar only. Default: `100`.
    pub max_iterations: usize,
    /// Hard objective-row cap, including derivative and line probes. Default: `None` (no cap).
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative absolute objective-change stop tolerance. Default: `1e-6`.
    pub objective_tolerance: f64,
    /// Finite nonnegative relative partner of `objective_tolerance`. Default: `0.0` (absolute rule
    /// only).
    ///
    /// The stop rule passes when `|f_k - f_(k-1)| <= objective_tolerance +
    /// objective_relative_tolerance * max(|f_k|, |f_(k-1)|)` (see
    /// [`objective_change_within_tolerance`]). With `objective_tolerance = 0.0` and a positive value,
    /// a positive rescaling of the objective does not change the decision. A supplied
    /// [`GradientCallbacks::convergence`] callback replaces the rule and does not receive this
    /// value.
    pub objective_relative_tolerance: f64,
    /// Finite nonnegative stationarity tolerance, scaled by `max(1, initial projected norm)`.
    /// Default: `1e-6`.
    pub gradient_tolerance: f64,
    /// Positive finite gradient step: relative, or absolute when `use_relative_step_size` is false.
    /// Default: [`DEFAULT_GRADIENT_STEP`].
    pub gradient_step: CoordinateControl,
    /// Positive coordinate scale of relative steps, used near zero; one scalar or one value per
    /// coordinate. Default: `1.0`.
    pub typical_x: CoordinateControl,
    /// Difference formula of the numerical gradient. Default: [`FirstDerivativeStencil::Central`].
    ///
    /// `Forward` halves the gradient rows but has O(h) truncation error. Set `gradient_step` to
    /// [`crate::DEFAULT_FORWARD_GRADIENT_STEP`] with it. The less accurate gradient can change the
    /// path, the counts, and the status.
    pub gradient_stencil: FirstDerivativeStencil,
    /// General stencil offsets of the numerical gradient. Default: `None` (use `gradient_stencil`).
    ///
    /// At least two distinct finite integers, such as `[-2, -1, 0, 1, 2]`. The core plan
    /// `designopt_core::StencilDifferentiationPlan` fits them inside the bounds and replaces the
    /// base row with the known objective value. Offsets require `FirstDerivativeStencil::Central`.
    /// Tradeoff: more rows per gradient, and the default step suits the three-point stencil, so set
    /// `gradient_step` for the stencil (for example `1e-3` with five points).
    pub gradient_relative_points: Option<Array1<f64>>,
    /// Scale the steps by `max(|x_i|, typical_x_i)` (true), or use them as absolute steps (false).
    /// Default: `true`.
    ///
    /// False uses `h_i = step_i` at every design for every finite-difference derivative of the run,
    /// nominal or general, also the Hessian of [`ModifiedNewtonOptions`]. `typical_x` is then
    /// unused.
    /// Tradeoff: an absolute step can round away at large coordinates; the representability check
    /// then returns a numerical error.
    pub use_relative_step_size: bool,
    /// Largest number of rows in one counted objective batch of a derivative sweep.
    ///
    /// `None` (default) reserves one complete sweep, and an objective that accepts row batches
    /// receives it in one `evaluate_rows` call. `Some(k)` reserves and evaluates each consecutive chunk
    /// of at most `k` rows separately; other objectives still receive one row per `evaluate` call.
    /// `Some(0)` is invalid. Tradeoff: smaller chunks let a run near its row limit spend the rows
    /// that fit, and raise the batch counts.
    pub evaluation_batch_size: Option<usize>,
    /// Keep the finite-difference record of each numerical derivative in the iteration records.
    ///
    /// False (default) keeps `gradient_record` and `hessian_record` None. True fills them for
    /// every record that a progress callback observes or the history keeps, independent of
    /// `retain_derivatives` and of history thinning. Tradeoff: a gradient record holds about `2 n`
    /// rows and a Hessian record about `2 n^2` rows of `n` coordinates per iteration; counts,
    /// iterates, and statuses do not change.
    pub retain_derivative_records: bool,
    /// Normalize only the line-search direction, preserving conjugate recurrence scale.
    /// Default: `false`.
    pub normalize_direction: bool,
    /// Golden-section, Armijo or Wolfe search controls. Default: [`LineSearchOptions::default`] (golden
    /// section).
    pub line_search: LineSearchOptions,
    /// Start golden section or Armijo from the previous decrease. Default: `false`.
    ///
    /// After the first iteration, the first trial becomes 1.01 * 2 (f_k - f_(k-1)) / (g_k^T d_k)
    /// instead of `initial_step`. A golden-section search whose accepted steps are near 1e-4
    /// then needs about 13 fewer bracketing rows per search. Quasi-Newton and Newton directions
    /// keep at most `initial_step`. The sample positions, the path, the counts, and the status
    /// can change, and the gain depends on the problem scaling. Wolfe and custom searches set their own first step.
    pub adaptive_initial_step: bool,
    /// Retain iteration records in the result. Progress callbacks observe records either way.
    /// Default: `true`.
    pub retain_history: bool,
    /// Include gradients, directions, and curvature matrices in observed records. Default: `true`.
    pub retain_derivatives: bool,
    /// Include full line-search records in observed iterations. Default: `true`.
    pub retain_line_search: bool,
    /// Positive selected-history spacing; first and latest records are also selected. Default: `1`.
    pub history_stride: usize,
    /// Positive cap keeping the most recent selected records. Default: `None` (no cap).
    pub history_limit: Option<usize>,
}

impl Default for LocalOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: None,
            objective_tolerance: 1e-6,
            objective_relative_tolerance: 0.0,
            gradient_tolerance: 1e-6,
            gradient_step: DEFAULT_GRADIENT_STEP.into(),
            typical_x: 1.0.into(),
            gradient_stencil: FirstDerivativeStencil::Central,
            gradient_relative_points: None,
            use_relative_step_size: true,
            evaluation_batch_size: None,
            retain_derivative_records: false,
            normalize_direction: false,
            line_search: LineSearchOptions::default(),
            adaptive_initial_step: false,
            retain_history: true,
            retain_derivatives: true,
            retain_line_search: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl LocalOptions {
    /// Validate finite tolerances, derivative steps and stencils, line controls, and positive retention settings.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field, gradient offsets with
    /// fewer than two distinct finite integers or with `FirstDerivativeStencil::Forward`,
    /// `evaluation_batch_size == Some(0)`, or invalid line-search controls.
    pub fn validate(&self) -> Result<()> {
        validate_first_derivative_points(
            self.gradient_relative_points.as_ref(),
            "gradient_relative_points",
            self.gradient_stencil,
        )?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        if !self.objective_tolerance.is_finite()
            || self.objective_tolerance < 0.0
            || !self.gradient_tolerance.is_finite()
            || self.gradient_tolerance < 0.0
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput("local controls require finite nonnegative tolerances and positive history settings".into()));
        }
        if !self.objective_relative_tolerance.is_finite() || self.objective_relative_tolerance < 0.0
        {
            return Err(DesignOptError::InvalidInput(
                "objective_relative_tolerance must be finite and nonnegative".into(),
            ));
        }
        self.gradient_step.validate("gradient_step")?;
        self.typical_x.validate("typical_x")?;
        self.line_search.validate()
    }
}

/// Select the weight formula for the previous search direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ConjugateGradientBeta {
    /// Squared gradient norm ratio.
    #[default]
    FletcherReeves,
    /// Nonnegative Polak-Ribière coefficient.
    PolakRibierePlus,
    /// Hestenes-Stiefel gradient-change formula.
    HestenesStiefel,
    /// Dai-Yuan curvature ratio.
    DaiYuan,
    /// Hager-Zhang descent correction.
    HagerZhang,
}

impl ConjugateGradientBeta {
    /// All choices in declaration order.
    pub const ALL: [Self; 5] = [
        Self::FletcherReeves,
        Self::PolakRibierePlus,
        Self::HestenesStiefel,
        Self::DaiYuan,
        Self::HagerZhang,
    ];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FletcherReeves => "fletcher-reeves",
            Self::PolakRibierePlus => "polak-ribiere-plus",
            Self::HestenesStiefel => "hestenes-stiefel",
            Self::DaiYuan => "dai-yuan",
            Self::HagerZhang => "hager-zhang",
        }
    }

    /// Parse a choice name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(ConjugateGradientBeta);

/// Select an optional restart test for [`conjugate_gradient`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ConjugateGradientRestart {
    /// Apply only the built-in safeguards.
    #[default]
    None,
    /// Restart if `|g_k^T g_(k-1)| >= 0.2 * (g_k^T g_k)` for projected gradients.
    Powell,
}

impl ConjugateGradientRestart {
    /// All choices in declaration order.
    pub const ALL: [Self; 2] = [Self::None, Self::Powell];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Powell => "powell",
        }
    }

    /// Parse a choice name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(ConjugateGradientRestart);

/// Configure the shared controls and the conjugate-gradient recurrence.
#[derive(Clone, Debug, Default)]
pub struct ConjugateGradientOptions {
    /// Controls shared by all four methods. Defaults to [`LocalOptions::default`].
    pub local: LocalOptions,
    /// Coefficient formula. Defaults to [`ConjugateGradientBeta::FletcherReeves`].
    pub beta: ConjugateGradientBeta,
    /// Additional restart test. Defaults to [`ConjugateGradientRestart::None`].
    pub restart: ConjugateGradientRestart,
}

impl ConjugateGradientOptions {
    /// Check the shared controls.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`LocalOptions::validate`].
    pub fn validate(&self) -> Result<()> {
        self.local.validate()
    }
}

/// Select the inverse Hessian update used by [`quasi_newton`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuasiNewtonUpdate {
    /// Broyden-Fletcher-Goldfarb-Shanno.
    #[default]
    Bfgs,
    /// Davidon-Fletcher-Powell.
    Dfp,
}

impl QuasiNewtonUpdate {
    /// All update choices in declaration order.
    pub const ALL: [Self; 2] = [Self::Bfgs, Self::Dfp];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bfgs => "bfgs",
            Self::Dfp => "dfp",
        }
    }

    /// Parse a choice name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(QuasiNewtonUpdate);

/// Configure the shared [`LocalOptions`] and the quasi-Newton inverse Hessian update.
#[derive(Clone, Debug)]
pub struct QuasiNewtonOptions {
    /// Controls shared by the four gradient methods. Default: [`LocalOptions::default`].
    pub local: LocalOptions,
    /// Finite nonnegative relative curvature threshold. Defaults to `1e-12`.
    pub curvature_tolerance: f64,
    /// Update formula. Defaults to [`QuasiNewtonUpdate::Bfgs`].
    pub update: QuasiNewtonUpdate,
    /// Arithmetic of the selected update. The default `None` uses rank-two BFGS and product DFP.
    /// Tradeoff: rank-two arithmetic reduces cubic work to quadratic work. Rounding can change
    /// the matrix and the decision to skip a pair. See [`InverseUpdateForm`].
    pub inverse_update_form: Option<InverseUpdateForm>,
}

impl Default for QuasiNewtonOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            local: LocalOptions::default(),
            curvature_tolerance: 1e-12,
            update: QuasiNewtonUpdate::Bfgs,
            inverse_update_form: None,
        }
    }
}

impl QuasiNewtonOptions {
    /// Validate the shared controls and the curvature guard.
    ///
    /// # Errors
    ///
    /// The errors of [`LocalOptions::validate`], and `InvalidInput` for a negative or nonfinite
    /// `curvature_tolerance`.
    pub fn validate(&self) -> Result<()> {
        self.local.validate()?;
        if !self.curvature_tolerance.is_finite() || self.curvature_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "curvature_tolerance must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }
}

/// Configure modified Newton: the shared [`LocalOptions`] and the numerical Hessian.
///
/// The Hessian fields apply when no Hessian callback is supplied.
#[derive(Clone, Debug)]
pub struct ModifiedNewtonOptions {
    /// Controls shared by the four gradient methods. Default: [`LocalOptions::default`].
    pub local: LocalOptions,
    /// Positive finite Hessian step: relative, or absolute when `local.use_relative_step_size` is
    /// false. Default: [`DEFAULT_HESSIAN_STEP`].
    ///
    /// Without derivative callbacks, with the central `local.gradient_stencil`, steps equal to
    /// `local.gradient_step`, and offsets equal to `local.gradient_relative_points`, the solver
    /// reads its gradient from the Hessian samples. This saves the rows of a gradient sweep.
    pub hessian_step: CoordinateControl,
    /// General stencil offsets of the numerical Hessian. Default: `None` (nominal stencil).
    ///
    /// At least three distinct finite integers. They require
    /// `HessianDifferences::ObjectiveFourProbe`. Tradeoff: about `n^2` times the rows of one offset
    /// per Hessian.
    pub hessian_relative_points: Option<Array1<f64>>,
    /// Numerical Hessian formula. Default: [`HessianDifferences::ObjectiveFourProbe`].
    ///
    /// `ObjectiveTwoProbe` evaluates about half the objective rows per Hessian with larger
    /// rounding noise. `GradientDifferences` differences the gradient callback and requires one.
    /// Both alternatives can change the path, the counts, and the status.
    pub hessian_differences: HessianDifferences,
}

impl Default for ModifiedNewtonOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            local: LocalOptions::default(),
            hessian_step: DEFAULT_HESSIAN_STEP.into(),
            hessian_relative_points: None,
            hessian_differences: HessianDifferences::ObjectiveFourProbe,
        }
    }
}

impl ModifiedNewtonOptions {
    /// Validate the shared controls and the Hessian controls.
    ///
    /// # Errors
    ///
    /// The errors of [`LocalOptions::validate`], and `InvalidInput` for a nonpositive or nonfinite
    /// `hessian_step`, or Hessian offsets with fewer than three distinct finite integers or with
    /// another formula than `ObjectiveFourProbe`.
    pub fn validate(&self) -> Result<()> {
        self.local.validate()?;
        validate_hessian_points(
            self.hessian_relative_points.as_ref(),
            self.hessian_differences,
        )?;
        self.hessian_step.validate("hessian_step")
    }
}

/// Select one gradient method together with its options.
///
/// Each variant holds the options type of its method, so a field of another method cannot be
/// set. [`gradient_method_with_constraints`] takes this value.
#[derive(Clone, Debug)]
pub enum GradientMethodOptions {
    /// Steepest descent with its options.
    SteepestDescent(LocalOptions),
    /// Conjugate gradient with its options.
    ConjugateGradient(ConjugateGradientOptions),
    /// Quasi-Newton with its options.
    QuasiNewton(QuasiNewtonOptions),
    /// Modified Newton with its options.
    ModifiedNewton(ModifiedNewtonOptions),
}

impl GradientMethodOptions {
    /// Return the selected method.
    pub fn method(&self) -> GradientMethod {
        self.settings().method()
    }

    /// Return the controls shared by the four methods.
    pub fn local(&self) -> &LocalOptions {
        self.settings().local()
    }

    /// Return the controls shared by the four methods for a change.
    pub fn local_mut(&mut self) -> &mut LocalOptions {
        match self {
            Self::SteepestDescent(options) => options,
            Self::ConjugateGradient(options) => &mut options.local,
            Self::QuasiNewton(options) => &mut options.local,
            Self::ModifiedNewton(options) => &mut options.local,
        }
    }

    /// Validate the options of the selected method.
    ///
    /// # Errors
    ///
    /// The errors of the `validate` method of the selected options type.
    pub fn validate(&self) -> Result<()> {
        self.settings().validate()
    }

    /// Borrow the options in the form that the shared solver reads.
    fn settings(&self) -> MethodSettings<'_> {
        match self {
            Self::SteepestDescent(options) => MethodSettings::SteepestDescent(options),
            Self::ConjugateGradient(options) => MethodSettings::ConjugateGradient(options),
            Self::QuasiNewton(options) => MethodSettings::QuasiNewton(options),
            Self::ModifiedNewton(options) => MethodSettings::ModifiedNewton(options),
        }
    }
}

/// Borrowed options of one method. The plain method functions pass their options without a copy.
#[derive(Clone, Copy)]
enum MethodSettings<'a> {
    SteepestDescent(&'a LocalOptions),
    ConjugateGradient(&'a ConjugateGradientOptions),
    QuasiNewton(&'a QuasiNewtonOptions),
    ModifiedNewton(&'a ModifiedNewtonOptions),
}

impl<'a> MethodSettings<'a> {
    /// Return the selected method.
    fn method(self) -> GradientMethod {
        match self {
            Self::SteepestDescent(_) => GradientMethod::SteepestDescent,
            Self::ConjugateGradient(_) => GradientMethod::ConjugateGradient,
            Self::QuasiNewton(_) => GradientMethod::QuasiNewton,
            Self::ModifiedNewton(_) => GradientMethod::ModifiedNewton,
        }
    }

    /// Return the controls shared by the four methods.
    fn local(self) -> &'a LocalOptions {
        match self {
            Self::SteepestDescent(options) => options,
            Self::ConjugateGradient(options) => &options.local,
            Self::QuasiNewton(options) => &options.local,
            Self::ModifiedNewton(options) => &options.local,
        }
    }

    /// Validate the options of the selected method.
    fn validate(self) -> Result<()> {
        match self {
            Self::SteepestDescent(options) => options.validate(),
            Self::ConjugateGradient(options) => options.validate(),
            Self::QuasiNewton(options) => options.validate(),
            Self::ModifiedNewton(options) => options.validate(),
        }
    }
}

/// Decide whether two successive objective values differ by at most a combined tolerance.
///
/// Return `Ok(true)` when
/// `|current_value - previous_value| <= absolute_tolerance + relative_tolerance * max(|current_value|, |previous_value|)`.
/// Return `Ok(false)` when either value is NaN or infinite, because such a value gives no evidence of a
/// small change. Two zeros pass for any tolerances. The decision is symmetric in the two values, and
/// equality passes. This is the default objective-change stop rule of the gradient methods and of
/// the constrained methods.
///
/// Inputs:
/// - `previous_value`, `current_value`: two successive objective values, any `f64`.
/// - `absolute_tolerance`: finite nonnegative allowance on the change, in objective units.
/// - `relative_tolerance`: finite nonnegative allowance relative to
///   `max(|current_value|, |previous_value|)`. Zero keeps the absolute rule.
///
/// With `relative_tolerance == 0.0` the function evaluates the plain absolute test
/// `(current_value - previous_value).abs() <= absolute_tolerance`. The difference of two finite
/// values overflows to infinity only when the true change exceeds `f64::MAX`, which also exceeds
/// every finite tolerance, so this test cannot give a false stop. A positive `relative_tolerance`
/// measures the change against the larger magnitude `scale = max(|current_value|,
/// |previous_value|)`. With `absolute_tolerance == 0.0`, the decision then does not change when the
/// objective is multiplied by a positive constant.
///
/// The relative branch divides both sides by `scale`, so it stays finite near the `f64` limit. The
/// change becomes `|current - previous| / scale` when both values have the same sign, and
/// `|current| / scale + |previous| / scale` otherwise. Each term of the second form is at most one,
/// so it cannot overflow. The allowance becomes `absolute_tolerance / scale + relative_tolerance`.
/// The unscaled test would give `inf <= inf`, a false stop, for `previous_value = -f64::MAX`,
/// `current_value = f64::MAX`, and `relative_tolerance = 1.1`. The scaled test gives `2 <= 1.1`, false.
///
/// Limits: a small change shows stagnation, not stationarity. The local methods therefore follow a
/// true decision with a first-order stationarity test, and the constrained methods also require
/// feasibility. Population runs reach this rule through [`crate::population::best_objective_change`]
/// in a `PopulationCallbacks::convergence` closure.
///
/// # Errors
///
/// `InvalidInput` when a tolerance is negative, NaN, or infinite. The tolerances are checked before
/// the values.
///
/// # Examples
///
/// ```
/// use designopt_point::gradient_methods::objective_change_within_tolerance;
///
/// assert!(objective_change_within_tolerance(1.0, 1.0 + 1e-7, 1e-6, 0.0)?);
/// assert!(!objective_change_within_tolerance(1.0e6, 1.0e6 + 1.0, 1e-6, 0.0)?);
/// assert!(objective_change_within_tolerance(1.0e6, 1.0e6 + 1.0, 0.0, 1e-5)?);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn objective_change_within_tolerance(
    previous_value: f64,
    current_value: f64,
    absolute_tolerance: f64,
    relative_tolerance: f64,
) -> Result<bool> {
    for (name, tolerance) in [
        ("absolute_tolerance", absolute_tolerance),
        ("relative_tolerance", relative_tolerance),
    ] {
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must be finite and nonnegative"
            )));
        }
    }
    if !previous_value.is_finite() || !current_value.is_finite() {
        return Ok(false);
    }
    if relative_tolerance == 0.0 {
        return Ok((current_value - previous_value).abs() <= absolute_tolerance);
    }
    let scale = current_value.abs().max(previous_value.abs());
    if scale == 0.0 {
        return Ok(true);
    }
    let change = if (current_value >= 0.0) == (previous_value >= 0.0) {
        (current_value - previous_value).abs() / scale
    } else {
        current_value.abs() / scale + previous_value.abs() / scale
    };
    // A tiny scale can round the allowance to infinity, which passes; the change is at most two.
    let allowance = absolute_tolerance / scale + relative_tolerance;
    Ok(change <= allowance)
}

/// Request a stop from the state of one completed iteration: both designs, both objectives, and the tolerance.
///
/// Returning true requests stationarity verification. It does not itself certify convergence.
/// Gradient methods call it only after a changed endpoint, with `constraints: None` and the tolerance
/// `objective_tolerance`. The constrained methods use the same type.
pub type ConvergenceCallback<'a> = dyn FnMut(&ConvergenceState<'_>) -> bool + 'a;

/// Return a finite coefficient for the current and previous projected gradients and the
/// previous projected direction before normalization. Both previous vectors start at zero.
pub type ConjugacyCoefficientCallback<'a> =
    dyn FnMut(ArrayView1<'_, f64>, ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> Result<f64> + 'a;

/// Observe each attempted local step and return true for an ordinary non-successful stop.
pub type GradientProgressCallback<'a> = dyn FnMut(&GradientIteration) -> bool + 'a;

/// Supply optional mutable derivative, progress-stop, and observation callbacks.
///
/// All callbacks can borrow local state. No thread-safety or static-lifetime bound is imposed.
#[derive(Default)]
pub struct GradientCallbacks<'a> {
    /// Analytic derivative of the complete scalar. None uses bounded numerical differences.
    pub gradient: Option<&'a mut dyn Gradient>,
    /// Replace the objective-change stop rule, followed by stationarity verification.
    /// The rule receives the `ConvergenceState` of each iteration with a changed endpoint. Its `tolerance`
    /// is the absolute `objective_tolerance`; the rule does not receive `objective_relative_tolerance`.
    pub convergence: Option<&'a mut ConvergenceCallback<'a>>,
    /// Observe attempted steps independently of retained history.
    pub progress: Option<&'a mut GradientProgressCallback<'a>>,
}

/// Name the direction calculation performed by a local gradient result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GradientMethod {
    /// Use the projected negative gradient.
    SteepestDescent,
    /// Weight the previous projected direction with a built-in or custom coefficient.
    ConjugateGradient,
    /// Apply a guarded dense inverse-Hessian approximation.
    QuasiNewton,
    /// Solve a checked analytic or numerical Hessian system, with descent fallback.
    ModifiedNewton,
}

impl GradientMethod {
    /// Return the hyphenated method name, such as `quasi-newton`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SteepestDescent => "steepest-descent",
            Self::ConjugateGradient => "conjugate-gradient",
            Self::QuasiNewton => "quasi-newton",
            Self::ModifiedNewton => "modified-newton",
        }
    }
}

impl serde::Serialize for GradientMethod {
    /// Keep the same diagnostic name in native and external records.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Store the starting model, selected line endpoint, safeguards, and actual work for one local step.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GradientIteration {
    /// One-based attempted line search.
    pub iteration: usize,
    /// Design before the attempted step.
    pub starting_point: Array1<f64>,
    /// Retained design after the step.
    pub point: Array1<f64>,
    /// Scalar at the retained design.
    pub objective_value: f64,
    /// Starting gradient when derivative diagnostics are enabled.
    pub gradient: Option<Array1<f64>>,
    /// Final projected, optionally normalized line direction when diagnostics are enabled.
    pub search_direction: Option<Array1<f64>>,
    /// Selected multiplier. Every rejected search records zero actual step.
    pub step_size: f64,
    /// Optional full line-search evidence. Its converged flag states whether the selected step is accepted.
    pub line_search: Option<ScalarLineSearchResult>,
    /// True when the line search accepted its selection, including an unchanged rounded endpoint.
    pub step_accepted: bool,
    /// Bound projection replaced a non-descent direction with projected negative-gradient motion.
    pub descent_fallback: bool,
    /// Conjugate-gradient line search, even without the trace. Native custom searches use
    /// `"custom"`. Other gradient methods leave this field empty.
    pub line_search_name: Option<&'static str>,
    /// Raw formula or callback coefficient, present only for conjugate gradients.
    pub conjugacy_coefficient: Option<f64>,
    /// Weight after the restart tests. Zero on the first step.
    pub effective_coefficient: Option<f64>,
    /// A zero built-in coefficient, changed blocked set, Powell test or descent fallback
    /// discarded the previous direction. False on the first step.
    pub restarted: bool,
    /// Dense inverse Hessian used by quasi-Newton, when derivative diagnostics are enabled.
    pub inverse_hessian: Option<Array2<f64>>,
    /// Hessian used by modified Newton, when derivative diagnostics are enabled.
    pub hessian: Option<Array2<f64>>,
    /// Finite-difference record of the starting gradient, with `retain_derivative_records`.
    ///
    /// None without the switch and for an analytic gradient. When modified Newton reads the
    /// gradient from its Hessian sweep, this is a copy of `hessian_record`.
    pub gradient_record: Option<StencilDerivativeResult>,
    /// Finite-difference record of the modified-Newton objective Hessian, with `retain_derivative_records`.
    ///
    /// None for the other methods, without the switch, for a Hessian callback, and for
    /// `HessianDifferences::GradientDifferences`.
    pub hessian_record: Option<StencilDerivativeResult>,
    /// Secant curvature considered by quasi-Newton after its first step.
    pub curvature: Option<f64>,
    /// Dense secant-update decision, absent when no prior pair exists.
    pub update_applied: Option<bool>,
    /// Identity shift used for the free-coordinate Newton Cholesky factorization.
    pub hessian_shift: Option<f64>,
    /// Stationarity measure at the retained point, absent when it has no calculated gradient.
    pub projected_gradient_norm: Option<f64>,
    /// Cumulative invoked model and derivative work after this attempt.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since this call began.
    pub elapsed_seconds: f64,
}

/// Return a finite box-local endpoint with independent progress and stationarity evidence.
///
/// `Converged` requires the stable projected-gradient test. `Stalled` means a progress rule fired
/// while that test still failed. The plain entry points check the supplied inclusive box only.
/// `gradient_method_with_constraints` also checks the residuals of its constraints, and its
/// `objective_value` is the minimized merit.
#[derive(Clone, Debug, serde::Serialize)]
pub struct GradientOptimizationResult {
    /// Direction method used by this run.
    pub method: GradientMethod,
    /// Finite retained design inside the box.
    pub point: Array1<f64>,
    /// Scalar at the retained point, absent only after a zero-budget initial stop.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting scalar, absent when no initial objective call was possible.
    pub initial_objective_value: Option<f64>,
    /// Ordinary termination reason, independent of diagnostic retention.
    pub status: OptimizationStatus,
    /// Solver termination before later final qualification.
    pub solver_status: OptimizationStatus,
    /// True only after verified projected stationarity and feasibility.
    ///
    /// The plain entry points verify the box only. `gradient_method_with_constraints` also requires
    /// the residuals of its constraints to meet their tolerances at the returned design.
    pub success: bool,
    /// Feasibility of the retained design, or `None` without evidence.
    ///
    /// The plain entry points report inclusive box feasibility. `gradient_method_with_constraints`
    /// reports the box and the residual tolerances, and `None` when the budget denied the evidence.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess (tolerance zero) of the evidence that decided `feasible`, in
    /// residual units, or `None` when `feasible` is `None`.
    ///
    /// The plain entry points return designs inside the box and check no constraint, so they report
    /// `Some(0.0)` whenever `feasible` is `Some(true)`. `gradient_method_with_constraints` reports the
    /// violation of the residuals that decided feasibility. With one shared tolerance `t`, a feasible
    /// design has `constraint_violation <= t`.
    pub constraint_violation: Option<f64>,
    /// Human-readable numerical termination evidence.
    pub message: String,
    /// Completed iterations, including a completed rejected search. Budget-interrupted searches are excluded.
    pub n_iterations: usize,
    /// Invoked objective rows/batches, completed derivatives, and attempted subproblem solves.
    /// `gradient_method_with_constraints` adds the constraint rows and batches.
    pub counts: EvaluationCounts,
    /// Final stationarity norm when a gradient is available at the retained point.
    pub projected_gradient_norm: Option<f64>,
    /// Total wall-clock seconds, including user callback time.
    pub elapsed_seconds: f64,
    /// Optional selected iteration records.
    pub history: Vec<GradientIteration>,
}

/// Minimize one finite bounded scalar with projected steepest-descent directions.
///
/// `initial_point` is a finite design inside `bounds`. The result holds the retained endpoint,
/// the counts, the stationarity evidence, and the optional iteration records. The module docs
/// state the method and its limits.
///
/// # Errors
///
/// - `InvalidInput` when `options` fails [`LocalOptions::validate`], or when `initial_point` is
///   empty, not finite, or outside `bounds`.
/// - `Evaluation` for a gradient callback result of another length or with a nonfinite entry, and
///   for other invalid callback results.
/// - Errors of the objective and the callbacks pass through.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
/// use ndarray::{ArrayView1, array};
///
/// let mut objective =
///     |x: ArrayView1<'_, f64>| -> designopt_core::Result<f64> { Ok((x[0] - 1.0).powi(2)) };
/// let bounds = PointBounds::new(array![-2.0], array![2.0])?;
/// let result = steepest_descent(
///     &mut objective,
///     array![0.0].view(),
///     &bounds,
///     &LocalOptions::default(),
///     GradientCallbacks::default(),
/// )?;
/// assert!(result.success);
/// assert!((result.point[0] - 1.0).abs() < 1e-3);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn steepest_descent(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &LocalOptions,
    callbacks: GradientCallbacks<'_>,
) -> Result<GradientOptimizationResult> {
    local_solve(
        MethodSettings::SteepestDescent(options),
        objective,
        initial_point,
        bounds,
        callbacks,
        None,
        None,
        None,
    )
}

/// Minimize one finite bounded scalar with nonlinear conjugate-gradient directions.
///
/// Inputs, outputs, and errors follow [`steepest_descent`]. The callback follows
/// [`ConjugacyCoefficientCallback`] and replaces the default coefficient. Combining a custom
/// coefficient with a nondefault `beta` returns `InvalidInput` before any evaluation.
pub fn conjugate_gradient(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &ConjugateGradientOptions,
    callbacks: GradientCallbacks<'_>,
    coefficient: Option<&mut ConjugacyCoefficientCallback<'_>>,
) -> Result<GradientOptimizationResult> {
    local_solve(
        MethodSettings::ConjugateGradient(options),
        objective,
        initial_point,
        bounds,
        callbacks,
        None,
        coefficient,
        None,
    )
}

/// Return the Fletcher-Reeves coefficient `||g||^2 / ||p||^2` for projected gradients.
///
/// The ratio of scaled norms avoids overflow when both gradients are large. A zero denominator
/// or nonfinite ratio gives zero. The callback's direction is unused by this formula.
///
/// # Errors
///
/// `InvalidInput` if the gradients differ in length.
pub fn fletcher_reeves_coefficient(
    current_gradient: ArrayView1<'_, f64>,
    previous_gradient: ArrayView1<'_, f64>,
    _previous_direction: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_gradients(current_gradient, previous_gradient)?;
    let numerator = stable_norm(&current_gradient.to_owned());
    let denominator = stable_norm(&previous_gradient.to_owned());
    let beta = (numerator / denominator).powi(2);
    Ok(if beta.is_finite() { beta } else { 0.0 })
}

/// Return the Polak-Ribière+ coefficient `max(0, g^T (g-p) / (p^T p))`.
///
/// Here `g` and `p` are the current and previous projected gradients. The callback's direction
/// is unused. A zero or nonfinite denominator or nonfinite ratio gives zero.
///
/// # Errors
///
/// `InvalidInput` if the gradients differ in length.
pub fn polak_ribiere_plus_coefficient(
    current_gradient: ArrayView1<'_, f64>,
    previous_gradient: ArrayView1<'_, f64>,
    _previous_direction: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_gradients(current_gradient, previous_gradient)?;
    let change = &current_gradient - &previous_gradient;
    Ok(coefficient_ratio(
        current_gradient.dot(&change),
        previous_gradient.dot(&previous_gradient),
    )
    .max(0.0))
}

/// Return the Hestenes-Stiefel coefficient `g^T y / (d^T y)`.
///
/// Here `g` is the current projected gradient, `y` is its change and `d` is the previous
/// unnormalized direction. A zero or nonfinite denominator or nonfinite ratio gives zero.
///
/// # Errors
///
/// `InvalidInput` if the vectors differ in length.
pub fn hestenes_stiefel_coefficient(
    current_gradient: ArrayView1<'_, f64>,
    previous_gradient: ArrayView1<'_, f64>,
    previous_direction: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_gradients(current_gradient, previous_gradient)?;
    validate_direction(current_gradient, previous_direction)?;
    let change = &current_gradient - &previous_gradient;
    let denominator = previous_direction.dot(&change);
    Ok(coefficient_ratio(
        current_gradient.dot(&change),
        denominator,
    ))
}

/// Return the Dai-Yuan coefficient `g^T g / (d^T y)`.
///
/// Here `g` is the current projected gradient, `y` is its change and `d` is the previous
/// unnormalized direction. A zero or nonfinite denominator or nonfinite ratio gives zero.
///
/// # Errors
///
/// `InvalidInput` if the vectors differ in length.
pub fn dai_yuan_coefficient(
    current_gradient: ArrayView1<'_, f64>,
    previous_gradient: ArrayView1<'_, f64>,
    previous_direction: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_gradients(current_gradient, previous_gradient)?;
    validate_direction(current_gradient, previous_direction)?;
    let change = &current_gradient - &previous_gradient;
    let denominator = previous_direction.dot(&change);
    Ok(coefficient_ratio(
        current_gradient.dot(&current_gradient),
        denominator,
    ))
}

/// Return the Hager-Zhang coefficient `(y - 2 d (y^T y)/(d^T y))^T g / (d^T y)`.
///
/// Here `g` is the current projected gradient, `y` is its change and `d` is the previous
/// unnormalized direction. A zero or nonfinite denominator or nonfinite ratio gives zero.
/// This is equation (1.3) of Hager and Zhang (2005), without a lower bound.
///
/// # Errors
///
/// `InvalidInput` if the vectors differ in length.
pub fn hager_zhang_coefficient(
    current_gradient: ArrayView1<'_, f64>,
    previous_gradient: ArrayView1<'_, f64>,
    previous_direction: ArrayView1<'_, f64>,
) -> Result<f64> {
    validate_gradients(current_gradient, previous_gradient)?;
    validate_direction(current_gradient, previous_direction)?;
    let change = &current_gradient - &previous_gradient;
    let denominator = previous_direction.dot(&change);
    if denominator == 0.0 || !denominator.is_finite() {
        return Ok(0.0);
    }
    let factor = 2.0 * (change.dot(&change) / denominator);
    let corrected = change - &previous_direction * factor;
    Ok(coefficient_ratio(
        corrected.dot(&current_gradient),
        denominator,
    ))
}

/// Check lengths before subtracting gradients to avoid broadcasting.
fn validate_gradients(current: ArrayView1<'_, f64>, previous: ArrayView1<'_, f64>) -> Result<()> {
    if current.len() != previous.len() {
        return Err(DesignOptError::InvalidInput(
            "current_gradient and previous_gradient must have the same length".into(),
        ));
    }
    Ok(())
}

/// Check lengths before forming the directional curvature.
fn validate_direction(current: ArrayView1<'_, f64>, direction: ArrayView1<'_, f64>) -> Result<()> {
    if current.len() != direction.len() {
        return Err(DesignOptError::InvalidInput(
            "previous_direction must match current_gradient".into(),
        ));
    }
    Ok(())
}

/// Restart if the previous direction cannot receive a finite weight.
fn coefficient_ratio(numerator: f64, denominator: f64) -> f64 {
    let value = numerator / denominator;
    if value.is_finite() && denominator.is_finite() {
        value
    } else {
        0.0
    }
}

/// Scale both sides of Powell's test to avoid overflow in the dot products.
fn powell_restart(current: &Array1<f64>, previous: &Array1<f64>) -> bool {
    let current_scale = current.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let scale = previous.iter().fold(current_scale, |m, v| m.max(v.abs()));
    let g = current / current_scale;
    g.dot(&(previous / scale)).abs() >= 0.2 * g.dot(&(current / scale))
}

/// Minimize one finite bounded scalar with a guarded dense inverse-curvature approximation.
///
/// Inputs, outputs, and errors follow [`steepest_descent`]. The inverse Hessian starts at the
/// identity. Each secant pair updates it according to [`QuasiNewtonOptions`]. A rejected update
/// keeps the matrix. Use [`crate::limited_memory_bfgs()`] when quadratic storage is costly.
pub fn quasi_newton(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &QuasiNewtonOptions,
    callbacks: GradientCallbacks<'_>,
) -> Result<GradientOptimizationResult> {
    local_solve(
        MethodSettings::QuasiNewton(options),
        objective,
        initial_point,
        bounds,
        callbacks,
        None,
        None,
        None,
    )
}

/// Minimize one finite bounded scalar with checked Newton systems and projected gradient safeguards.
///
/// Inputs, outputs, and errors follow [`steepest_descent`]. `hessian` supplies the symmetric
/// Hessian; without it, [`ModifiedNewtonOptions::hessian_differences`] selects the numerical formula. Newton solves
/// `(H + shift I) d = -g` on the free coordinates. A direction that is not a descent direction falls
/// back to `-pg`.
///
/// # Errors
///
/// The errors of [`steepest_descent`], `InvalidInput` for
/// [`HessianDifferences::GradientDifferences`] when neither a gradient callback nor `hessian` is
/// supplied, and `Numerical` when no finite shift gives a Cholesky factor.
pub fn modified_newton(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &ModifiedNewtonOptions,
    callbacks: GradientCallbacks<'_>,
    hessian: Option<&mut dyn Hessian>,
) -> Result<GradientOptimizationResult> {
    local_solve(
        MethodSettings::ModifiedNewton(options),
        objective,
        initial_point,
        bounds,
        callbacks,
        hessian,
        None,
        None,
    )
}

/// Minimize a finite bounded scalar with steepest descent and a mutable custom line search.
///
/// Inputs, result, and errors follow [`steepest_descent`]; `line_search` replaces
/// `options.line_search`. A false acceptance flag rejects the selected multiplier. The solver
/// reuses only the last actual callback observation at an exactly matching accepted endpoint;
/// otherwise it evaluates the endpoint. Callback probes and endpoint verification share the
/// objective budget.
pub fn steepest_descent_with_line_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &LocalOptions,
    callbacks: GradientCallbacks<'_>,
    line_search: &mut dyn LineSearch,
) -> Result<GradientOptimizationResult> {
    local_solve(
        MethodSettings::SteepestDescent(options),
        objective,
        initial_point,
        bounds,
        callbacks,
        None,
        None,
        Some(line_search),
    )
}

/// Minimize a finite bounded scalar with conjugate gradients and a mutable custom line search.
///
/// Inputs and result follow [`conjugate_gradient`]. The custom search follows
/// [`steepest_descent_with_line_search`].
pub fn conjugate_gradient_with_line_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &ConjugateGradientOptions,
    callbacks: GradientCallbacks<'_>,
    coefficient: Option<&mut ConjugacyCoefficientCallback<'_>>,
    line_search: &mut dyn LineSearch,
) -> Result<GradientOptimizationResult> {
    local_solve(
        MethodSettings::ConjugateGradient(options),
        objective,
        initial_point,
        bounds,
        callbacks,
        None,
        coefficient,
        Some(line_search),
    )
}

/// Minimize a finite bounded scalar with a dense inverse Hessian and a mutable custom line search.
///
/// Inputs and result follow [`quasi_newton`]. The custom search follows
/// [`steepest_descent_with_line_search`]. The curvature guard also applies after a non-improving
/// custom step.
pub fn quasi_newton_with_line_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &QuasiNewtonOptions,
    callbacks: GradientCallbacks<'_>,
    line_search: &mut dyn LineSearch,
) -> Result<GradientOptimizationResult> {
    local_solve(
        MethodSettings::QuasiNewton(options),
        objective,
        initial_point,
        bounds,
        callbacks,
        None,
        None,
        Some(line_search),
    )
}

/// Minimize a finite bounded scalar with checked Newton directions and a mutable custom line search.
///
/// Inputs and result follow [`modified_newton`]. The custom search follows
/// [`steepest_descent_with_line_search`]; gradient and Hessian safeguards remain active.
pub fn modified_newton_with_line_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &ModifiedNewtonOptions,
    callbacks: GradientCallbacks<'_>,
    hessian: Option<&mut dyn Hessian>,
    line_search: &mut dyn LineSearch,
) -> Result<GradientOptimizationResult> {
    local_solve(
        MethodSettings::ModifiedNewton(options),
        objective,
        initial_point,
        bounds,
        callbacks,
        hessian,
        None,
        Some(line_search),
    )
}

/// Supply the method-specific callbacks of [`gradient_method_with_constraints`].
///
/// The default holds no hook, so every method uses its native derivatives and line search.
#[derive(Default)]
pub struct GradientMethodHooks<'a> {
    /// Analytic merit Hessian of modified Newton. Other methods reject it.
    pub hessian: Option<&'a mut dyn Hessian>,
    /// Custom conjugacy coefficient of conjugate gradient. Other methods reject it.
    pub conjugacy_coefficient: Option<&'a mut ConjugacyCoefficientCallback<'a>>,
    /// Custom line search, as in the `_with_line_search` functions. It searches the merit.
    pub line_search: Option<&'a mut dyn LineSearch>,
}

/// Minimize the constraint merit of a bounded scalar with one gradient method and qualify the design.
///
/// # Inputs and outputs
///
/// `options` selects steepest descent, conjugate gradient, quasi-Newton, or modified Newton, with the
/// options of that method. The scalar `objective` is the raw objective. `constraints` supplies the residuals and their
/// tolerances. `evaluation` is the scalarization and constraint-merit policy of the minimized merit,
/// applied to the residuals of `constraints`. The default policy has no terms, so the merit equals
/// the objective; the residuals are still evaluated and qualify the returned design. `callbacks` and
/// `hooks` follow the plain methods. A supplied gradient, Hessian, conjugacy
/// coefficient, or line search works on the merit, not on the raw objective.
///
/// The result has the fields of the plain methods. `objective_value`, `initial_objective_value`,
/// and every iteration record report the merit. `feasible`, `success`, `status`, and
/// `constraint_violation` come from the final qualification. `counts` reports the physical objective
/// and constraint rows and batches, also in the iteration records.
///
/// # Algorithm and limits
///
/// Each merit row costs one objective row and one constraint row; finite-difference probes evaluate
/// the merit, so they call the constraints too. `LocalOptions::max_evaluations` caps the sum of objective
/// and constraint rows, as `ConstrainedOptions::max_evaluations` does. A denied row ends the run
/// with `MaxEvaluations` at the last accepted design. A `+inf` trial merit (a barrier at or beyond
/// its boundary, or a saturated penalty) is valid: it ranks after every finite merit, so the line
/// search rejects the trial at any finite merit magnitude, and its record holds `+inf`. A user
/// gradient or line search that evaluates the solver scalar also receives `+inf` there. The plain
/// [`golden_section_search`](crate::line_search::golden_section_search) and
/// [`backtracking_search`](crate::line_search::backtracking_search) reject nonfinite values, so a
/// custom search that wraps them returns their `Evaluation` error at such a trial.
///
/// Final qualification of the returned design: without a cap, one fresh constraint query decides.
/// Under a cap, the residuals observed together with the merit rows at the returned design decide
/// when they agree; otherwise the fresh query runs and the cap can deny it. The constrained methods
/// of this crate require both the accepted witness and the fresh verdict to be feasible; for a
/// deterministic constraint callback both rules agree. The merit can have its minimum at an
/// infeasible design: a converged run there reports `Infeasible` in `status` and `solver_status`,
/// with `success == false`. A denied final query keeps the design and the nominal `solver_status`,
/// reports `MaxEvaluations` and `feasible == None`. A penalty policy only discourages violation; it
/// does not certify feasibility.
///
/// # Errors
///
/// - `InvalidInput`, before any model call: a `hessian` hook with a method other than
///   `ModifiedNewton`, a `conjugacy_coefficient` hook with a method other than
///   `ConjugateGradient`, an invalid policy ([`EvaluationOptions::validate`]), invalid tolerances
///   or no residual, and the input errors of the plain method.
/// - `Evaluation` for a `+inf` merit at a finite-difference probe.
/// - Callback and merit errors pass through.
#[allow(clippy::too_many_arguments)]
pub fn gradient_method_with_constraints(
    options: &GradientMethodOptions,
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    evaluation: &EvaluationOptions,
    callbacks: GradientCallbacks<'_>,
    hooks: GradientMethodHooks<'_>,
) -> Result<GradientOptimizationResult> {
    let settings = options.settings();
    let method = settings.method();
    if hooks.hessian.is_some() && method != GradientMethod::ModifiedNewton {
        return Err(DesignOptError::InvalidInput(
            "hessian applies only to modified-newton".into(),
        ));
    }
    if hooks.conjugacy_coefficient.is_some() && method != GradientMethod::ConjugateGradient {
        return Err(DesignOptError::InvalidInput(
            "conjugacy_coefficient applies only to conjugate-gradient".into(),
        ));
    }
    let GradientMethodHooks {
        hessian,
        conjugacy_coefficient,
        line_search,
    } = hooks;
    let (mut result, qualified) = minimize_merit(
        objective,
        bounds,
        constraints,
        settings.local().max_evaluations,
        evaluation,
        |calls| {
            local_solve_counted(
                settings,
                calls,
                initial_point,
                bounds,
                callbacks,
                hessian,
                conjugacy_coefficient,
                line_search,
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

/// Execute the shared bounded search on a physical objective with its own hard evaluation cap.
#[allow(clippy::too_many_arguments)]
fn local_solve(
    options: MethodSettings<'_>,
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    callbacks: GradientCallbacks<'_>,
    hessian_callback: Option<&mut dyn Hessian>,
    coefficient_callback: Option<&mut ConjugacyCoefficientCallback<'_>>,
    line_search_callback: Option<&mut dyn LineSearch>,
) -> Result<GradientOptimizationResult> {
    let mut calls = CountedObjective::new(objective, options.local().max_evaluations);
    local_solve_counted(
        options,
        &mut calls,
        initial_point,
        bounds,
        callbacks,
        hessian_callback,
        coefficient_callback,
        line_search_callback,
    )
}

/// Run `quasi_newton` on an existing physical or transformed counting boundary.
///
/// Inputs and output follow `quasi_newton`. The caller owns the row limit, so
/// `options.local.max_evaluations` is unused here. Constrained subproblems use this entry point.
pub(crate) fn quasi_newton_counted(
    calls: &mut CountedObjective<'_>,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &QuasiNewtonOptions,
    callbacks: GradientCallbacks<'_>,
) -> Result<GradientOptimizationResult> {
    local_solve_counted(
        MethodSettings::QuasiNewton(options),
        calls,
        initial_point,
        bounds,
        callbacks,
        None,
        None,
        None,
    )
}

/// Execute the shared bounded search and evidence flow while keeping each direction formula visible.
#[allow(clippy::too_many_arguments)]
fn local_solve_counted(
    settings: MethodSettings<'_>,
    calls: &mut CountedObjective<'_>,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    mut callbacks: GradientCallbacks<'_>,
    mut hessian_callback: Option<&mut dyn Hessian>,
    mut coefficient_callback: Option<&mut ConjugacyCoefficientCallback<'_>>,
    mut line_search_callback: Option<&mut dyn LineSearch>,
) -> Result<GradientOptimizationResult> {
    let start = Instant::now();
    settings.validate()?;
    validate_domain(initial_point, Some(bounds))?;
    let method = settings.method();
    let options = settings.local();
    if let MethodSettings::ConjugateGradient(cg) = settings
        && coefficient_callback.is_some()
        && cg.beta != ConjugateGradientBeta::FletcherReeves
    {
        return Err(DesignOptError::InvalidInput(
            "A custom conjugacy_coefficient conflicts with beta".into(),
        ));
    }
    let line_search_name = (method == GradientMethod::ConjugateGradient).then(|| {
        if line_search_callback.is_some() {
            "custom"
        } else {
            match &options.line_search {
                LineSearchOptions::GoldenSection(_) => "golden_section_search",
                LineSearchOptions::Armijo(_) => "backtracking_search",
                LineSearchOptions::StrongWolfe(_) => "strong_wolfe_search",
                LineSearchOptions::ApproximateWolfe(_) => "approximate_wolfe_search",
            }
        }
    });
    let newton = match settings {
        MethodSettings::ModifiedNewton(newton) => Some(newton),
        _ => None,
    };
    if let Some(newton) = newton
        && newton.hessian_differences == HessianDifferences::GradientDifferences
        && hessian_callback.is_none()
        && callbacks.gradient.is_none()
    {
        return Err(DesignOptError::InvalidInput(
            "hessian_differences GradientDifferences requires a gradient callback".into(),
        ));
    }
    // With the central stencil, equal steps, equal offsets, and no derivative callbacks, the
    // Hessian samples also give the gradient. Nominal stencils run the axial stage before the stationarity test and the mixed
    // stage after it. General offsets evaluate the complete core Hessian plan before the test.
    let shared_stencil = match newton {
        Some(newton) => {
            callbacks.gradient.is_none()
                && hessian_callback.is_none()
                && options.gradient_stencil == FirstDerivativeStencil::Central
                && options.gradient_relative_points == newton.hessian_relative_points
                && options
                    .gradient_step
                    .expand(initial_point.len(), "gradient_step")?
                    == newton
                        .hessian_step
                        .expand(initial_point.len(), "hessian_step")?
        }
        None => false,
    };
    let mut current = initial_point.to_owned();
    calls.counts.analytic_gradient = callbacks.gradient.as_ref().map(|_| 0);
    calls.counts.analytic_hessian = hessian_callback.as_ref().map(|_| 0);
    let initial_value = calls.evaluate(current.view())?;
    let mut value = initial_value;
    let mut norm = None;
    let mut scale: Option<f64> = None;
    let mut previous_point: Option<Array1<f64>> = None;
    let mut previous_gradient: Option<Array1<f64>> = None;
    let mut previous_projected = Array1::zeros(current.len());
    let mut previous_blocked: Option<Vec<bool>> = None;
    let mut previous_direction = Array1::zeros(current.len());
    let mut inverse: Option<Array2<f64>> =
        (method == GradientMethod::QuasiNewton).then(|| Array2::eye(current.len()));
    let mut previous_value: Option<f64> = None;
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut stagnant = false;
    let mut status = if value.is_some() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::MaxEvaluations
    };
    let mut message = "Maximum local iterations reached without a stationarity certificate.";
    let diagnostics = options.retain_history || callbacks.progress.is_some();
    // Records exist only for an observer: a progress callback or the retained history.
    let keep_records = diagnostics && options.retain_derivative_records;
    let gradient_controls = DerivativeControls {
        step: &options.gradient_step,
        typical_x: &options.typical_x,
        use_relative_step_size: options.use_relative_step_size,
        relative_points: options.gradient_relative_points.as_ref(),
        evaluation_batch_size: options.evaluation_batch_size,
        retain_record: keep_records,
    };
    // Only modified Newton estimates a Hessian, so only it has Hessian controls.
    let hessian_controls = newton.map(|newton| HessianControls {
        derivative: DerivativeControls {
            step: &newton.hessian_step,
            relative_points: newton.hessian_relative_points.as_ref(),
            ..gradient_controls
        },
        differences: newton.hessian_differences,
    });
    // The controls of the Hessian sweep that also supplies the gradient, if any.
    let shared_controls = hessian_controls.as_ref().filter(|_| shared_stencil);
    let mut accepted_gradient: Option<RecordedDerivative<Array1<f64>>> = None;
    while n_iterations < options.max_iterations || stagnant {
        let Some(current_value) = value else { break };
        let mut hessian: Option<Array2<f64>> = None;
        let mut axial: Option<AxialStage> = None;
        // A complete general Hessian of the shared sweep, kept for the Newton direction.
        let mut shared_hessian: Option<RecordedDerivative<Array2<f64>>> = None;
        let mut gradient_record = None;
        let mut hessian_record = None;
        let gradient = if let Some(controls) = shared_controls
            && let Some(offsets) = controls.derivative.relative_points
        {
            let Some(result) = general_objective_derivative(
                calls,
                &current,
                current_value,
                bounds,
                &controls.derivative,
                offsets,
                DerivativeOrder::Hessian,
            )?
            else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            calls.counts.gradient += 1;
            calls.counts.hessian += 1;
            let gradient: Array1<f64> = result.jacobian.iter().copied().collect();
            let matrix = result
                .hessian
                .as_ref()
                .expect("a Hessian plan returns second derivatives")
                .index_axis(Axis(0), 0)
                .index_axis(Axis(0), 0)
                .to_owned();
            shared_hessian = Some(RecordedDerivative {
                value: matrix,
                record: keep_records.then_some(result),
            });
            gradient
        } else if let Some(controls) = shared_controls {
            let Some(stage) = calculate_axial_stage(
                calls,
                &current,
                current_value,
                bounds,
                &controls.derivative,
            )?
            else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            let gradient = stage.gradient.clone();
            axial = Some(stage);
            gradient
        } else if let Some(gradient) = accepted_gradient.take() {
            gradient_record = gradient.record;
            gradient.value
        } else {
            let Some(gradient) = calculate_gradient(
                calls,
                &current,
                current_value,
                bounds,
                &gradient_controls,
                options.gradient_stencil,
                &mut callbacks.gradient,
            )?
            else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            gradient_record = gradient.record;
            gradient.value
        };
        let (projected, blocked) = projected_gradient(&current, &gradient, bounds);
        let stationarity = projected.iter().fold(0.0_f64, |m, g| m.max(g.abs()));
        norm = Some(stationarity);
        let threshold = options.gradient_tolerance * *scale.get_or_insert(stationarity.max(1.0));
        if stationarity <= threshold {
            status = OptimizationStatus::Converged;
            message = "Projected gradient is within gradient_tolerance times max(1, initial projected norm).";
            break;
        }
        if stagnant {
            status = OptimizationStatus::Stalled;
            message = "The progress rule met, but the projected gradient still exceeds the scaled threshold.";
            break;
        }
        let iteration = n_iterations + 1;
        let mut coefficient = None;
        let mut effective = None;
        let mut restarted = false;
        let mut curvature = None;
        let mut update = None;
        let mut shift = None;
        let mut direction = match settings {
            MethodSettings::SteepestDescent(_) => -&gradient,
            MethodSettings::ConjugateGradient(cg) => {
                let current_g = projected.view();
                let previous_g = previous_projected.view();
                let previous_d = previous_direction.view();
                let beta = match coefficient_callback.as_mut() {
                    Some(callback) => callback(current_g, previous_g, previous_d)?,
                    None => match cg.beta {
                        ConjugateGradientBeta::FletcherReeves => {
                            fletcher_reeves_coefficient(current_g, previous_g, previous_d)?
                        }
                        ConjugateGradientBeta::PolakRibierePlus => {
                            polak_ribiere_plus_coefficient(current_g, previous_g, previous_d)?
                        }
                        ConjugateGradientBeta::HestenesStiefel => {
                            hestenes_stiefel_coefficient(current_g, previous_g, previous_d)?
                        }
                        ConjugateGradientBeta::DaiYuan => {
                            dai_yuan_coefficient(current_g, previous_g, previous_d)?
                        }
                        ConjugateGradientBeta::HagerZhang => {
                            hager_zhang_coefficient(current_g, previous_g, previous_d)?
                        }
                    },
                };
                if !beta.is_finite() {
                    return Err(DesignOptError::Evaluation(
                        "conjugacy coefficient must be finite".into(),
                    ));
                }
                restarted = previous_blocked.as_ref().is_some_and(|old| {
                    old != &blocked
                        || (coefficient_callback.is_none() && beta == 0.0)
                        || (cg.restart == ConjugateGradientRestart::Powell
                            && powell_restart(&projected, &previous_projected))
                });
                let used = if previous_blocked.is_none() || restarted {
                    0.0
                } else {
                    beta
                };
                coefficient = Some(beta);
                effective = Some(used);
                let mut candidate = -&projected;
                if used != 0.0 {
                    candidate += &(&previous_direction * used);
                }
                candidate
            }
            MethodSettings::QuasiNewton(quasi) => {
                let matrix = inverse.as_mut().expect("quasi-Newton matrix");
                if let (Some(old_point), Some(old_gradient)) = (&previous_point, &previous_gradient)
                {
                    let step = &current - old_point;
                    let change = &gradient - old_gradient;
                    curvature = Some(step.dot(&change));
                    let tolerance = quasi.curvature_tolerance;
                    let (updated, applied) = match (quasi.update, quasi.inverse_update_form) {
                        (QuasiNewtonUpdate::Dfp, form) => dfp_inverse_update(
                            matrix,
                            step.view(),
                            change.view(),
                            tolerance,
                            form.unwrap_or_default(),
                        )?,
                        (QuasiNewtonUpdate::Bfgs, Some(InverseUpdateForm::Product)) => {
                            bfgs_product_update(matrix, &step, &change, tolerance)
                        }
                        (QuasiNewtonUpdate::Bfgs, _) => {
                            bfgs_inverse_update(matrix, step.view(), change.view(), tolerance)?
                        }
                    };
                    *matrix = updated;
                    update = Some(applied);
                }
                let free = (0..current.len())
                    .filter(|&i| !blocked[i] && bounds.lower()[i] < bounds.upper()[i])
                    .collect::<Vec<_>>();
                let active = (0..current.len())
                    .filter(|&i| blocked[i] || bounds.lower()[i] == bounds.upper()[i])
                    .collect::<Vec<_>>();
                if active.is_empty() {
                    // Preserve the direct dense product when every coordinate is free.
                    -matrix.dot(&gradient)
                } else {
                    // The free model uses the Schur complement H_FF - H_FA H_AA^-1 H_AF of the
                    // inverse matrix. Apply it to g_F with vectors instead of forming it:
                    // t = H_AF g_F, solve H_AA z = t, then d_F = -(H_FF g_F - H_FA z).
                    let aa = DMatrix::from_fn(active.len(), active.len(), |i, j| {
                        matrix[(active[i], active[j])]
                    });
                    let coupled = DVector::from_iterator(
                        active.len(),
                        active.iter().map(|&a| {
                            free.iter()
                                .map(|&f| matrix[(a, f)] * gradient[f])
                                .sum::<f64>()
                        }),
                    );
                    let solved = aa.lu().solve(&coupled).ok_or_else(|| {
                        DesignOptError::Numerical("active inverse-Hessian block is singular".into())
                    })?;
                    let mut candidate = Array1::zeros(current.len());
                    for &i in &free {
                        let direct = free
                            .iter()
                            .map(|&j| matrix[(i, j)] * gradient[j])
                            .sum::<f64>();
                        let correction = active
                            .iter()
                            .zip(solved.iter())
                            .map(|(&a, z)| matrix[(i, a)] * z)
                            .sum::<f64>();
                        candidate[i] = -(direct - correction);
                    }
                    candidate
                }
            }
            MethodSettings::ModifiedNewton(_) => {
                let controls = hessian_controls
                    .as_ref()
                    .expect("modified Newton has Hessian controls");
                let computed = match (axial.take(), shared_hessian.take()) {
                    (Some(stage), _) => complete_axial_hessian(
                        calls,
                        &current,
                        bounds,
                        stage,
                        controls.differences,
                        &controls.derivative,
                    )?,
                    (None, Some(shared)) => Some(shared),
                    (None, None) => calculate_solver_hessian(
                        calls,
                        &current,
                        current_value,
                        Some(&gradient),
                        bounds,
                        controls,
                        &mut hessian_callback,
                        &mut callbacks.gradient,
                    )?,
                };
                let Some(computed) = computed else {
                    status = OptimizationStatus::MaxEvaluations;
                    break;
                };
                hessian_record = computed.record;
                if shared_stencil {
                    // The gradient came from the same sweep, so it shares its evidence.
                    gradient_record = hessian_record.clone();
                }
                hessian = Some(computed.value);
                let matrix = hessian.as_ref().expect("Hessian was just stored");
                let free = (0..current.len())
                    .filter(|&i| !blocked[i] && bounds.lower()[i] < bounds.upper()[i])
                    .collect::<Vec<_>>();
                let dense =
                    DMatrix::from_fn(free.len(), free.len(), |i, j| matrix[(free[i], free[j])]);
                let (motion, added) = shifted_newton_direction(dense, &gradient, &free)?;
                shift = Some(added);
                calls.counts.subproblems += 1;
                motion
            }
        };
        if direction.iter().any(|d| !d.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "search direction must contain finite values".into(),
            ));
        }
        project_direction(&mut direction, &current, bounds);
        let descent_fallback = !is_descent(&direction, &gradient);
        if descent_fallback {
            direction = -&gradient;
            project_direction(&mut direction, &current, bounds);
            if method == GradientMethod::ConjugateGradient {
                effective = Some(0.0);
                restarted = previous_blocked.is_some();
            }
        }
        let recurrence_direction = direction.clone();
        if options.normalize_direction {
            normalize_direction(&mut direction);
        }
        let maximum = maximum_step(&current, &direction, bounds);
        let domain = LineDomain {
            start: &current,
            direction: &direction,
            maximum_step: maximum,
            bounds: Some(bounds),
            snap_faces: true,
        };
        let mut differentiate =
            |calls: &mut CountedObjective<'_>, point: &Array1<f64>, value: Option<f64>| {
                calculate_gradient(
                    calls,
                    point,
                    value,
                    bounds,
                    &gradient_controls,
                    options.gradient_stencil,
                    &mut callbacks.gradient,
                )
            };
        let search = match line_search_callback.as_mut() {
            Some(callback) => custom_search_counted(
                calls,
                &domain,
                *callback,
                current_value,
                diagnostics && options.retain_line_search,
                gradient.dot(&direction),
                &mut differentiate,
                &mut accepted_gradient,
            )?,
            None => {
                let configured = match &options.line_search {
                    LineSearchOptions::GoldenSection(search) => search.initial_step,
                    LineSearchOptions::Armijo(search) => search.initial_step,
                    LineSearchOptions::StrongWolfe(search) => search.initial_step,
                    LineSearchOptions::ApproximateWolfe(search) => search.initial_step,
                };
                let adapted = options
                    .adaptive_initial_step
                    .then(|| {
                        adapted_first_trial(
                            method,
                            configured,
                            previous_value,
                            current_value,
                            gradient.dot(&direction),
                        )
                    })
                    .flatten()
                    .map(|trial| {
                        let mut search = options.line_search.clone();
                        match &mut search {
                            LineSearchOptions::GoldenSection(search) => search.initial_step = trial,
                            LineSearchOptions::Armijo(search) => search.initial_step = trial,
                            // Wolfe searches choose their first trial independently.
                            LineSearchOptions::StrongWolfe(_)
                            | LineSearchOptions::ApproximateWolfe(_) => {}
                        }
                        search
                    });
                search_counted(
                    calls,
                    &domain,
                    &gradient,
                    adapted.as_ref().unwrap_or(&options.line_search),
                    current_value,
                    diagnostics && options.retain_line_search,
                    &mut differentiate,
                    &mut accepted_gradient,
                )?
            }
        };
        if search.budget_exhausted {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let accepted = search.converged;
        let step = if accepted { search.step_size } else { 0.0 };
        let endpoint = bounded_step_point(&current, step, &direction, bounds);
        let unchanged = endpoint == current;
        if endpoint != search.point || shared_stencil {
            // A snapped face can differ from a custom trial. A shared Hessian stencil
            // supplies both derivatives on the next pass.
            accepted_gradient = None;
        }
        let next_value = if unchanged {
            current_value
        } else if endpoint == search.point && search.objective_value.is_some() {
            search.objective_value.expect("known endpoint")
        } else {
            let Some(value) = calls.evaluate(endpoint.view())? else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            value
        };
        if !unchanged {
            stagnant = match callbacks.convergence.as_mut() {
                Some(callback) => callback(&ConvergenceState {
                    iteration,
                    point: endpoint.view(),
                    starting_point: current.view(),
                    objective_value: next_value,
                    starting_objective_value: current_value,
                    tolerance: options.objective_tolerance,
                    constraints: None,
                }),
                None => objective_change_within_tolerance(
                    current_value,
                    next_value,
                    options.objective_tolerance,
                    options.objective_relative_tolerance,
                )?,
            };
            norm = None;
        }
        let record = GradientIteration {
            iteration,
            starting_point: current.clone(),
            point: endpoint.clone(),
            objective_value: next_value,
            gradient: (diagnostics && options.retain_derivatives).then(|| gradient.clone()),
            search_direction: (diagnostics && options.retain_derivatives)
                .then(|| direction.clone()),
            step_size: step,
            line_search: (diagnostics && options.retain_line_search).then_some(search),
            step_accepted: accepted,
            descent_fallback,
            line_search_name,
            conjugacy_coefficient: coefficient,
            effective_coefficient: effective,
            restarted,
            inverse_hessian: if diagnostics && options.retain_derivatives {
                inverse.clone()
            } else {
                None
            },
            hessian: if diagnostics && options.retain_derivatives {
                hessian
            } else {
                None
            },
            gradient_record,
            hessian_record,
            curvature,
            update_applied: update,
            hessian_shift: shift,
            projected_gradient_norm: norm,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        n_iterations = iteration;
        let requested_stop = callbacks
            .progress
            .as_mut()
            .is_some_and(|callback| callback(&record));
        if options.retain_history {
            crate::results::retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |r| r.iteration,
            );
        }
        previous_point = Some(current);
        previous_gradient = Some(gradient);
        previous_projected = projected;
        previous_blocked = Some(blocked);
        previous_direction = recurrence_direction;
        previous_value = Some(current_value);
        current = endpoint;
        value = Some(next_value);
        if requested_stop {
            status = OptimizationStatus::Stopped;
            message = "Stopped by progress callback.";
            break;
        }
        if !accepted {
            status = OptimizationStatus::NoFeasibleStep;
            message = "Line search rejected its selected step.";
            break;
        }
        if unchanged {
            status = OptimizationStatus::NoRepresentableProgress;
            message = "The accepted step cannot change stored coordinates.";
            break;
        }
    }
    if status == OptimizationStatus::MaxEvaluations {
        message = "A denied objective row ended the run at its last accepted design.";
    }
    let feasible = initial_value.map(|_| true);
    Ok(GradientOptimizationResult {
        method,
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
        constraint_violation: feasible.filter(|&inside| inside).map(|_| 0.0),
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: Vec::from(history),
    })
}

/// Solve the free-coordinate Newton system after adding the smallest trial identity shift.
///
/// Return the full design direction and accepted shift. Each failed Cholesky trial doubles the shift.
/// The starting shift is zero for positive diagonal entries, otherwise 1e-3 minus the smallest diagonal.
/// A finite shift that gives a finite Cholesky factor makes the reduced quadratic strictly convex.
fn shifted_newton_direction(
    matrix: DMatrix<f64>,
    gradient: &Array1<f64>,
    free: &[usize],
) -> Result<(Array1<f64>, f64)> {
    let mut direction = Array1::zeros(gradient.len());
    if free.is_empty() {
        return Ok((direction, 0.0));
    }
    let minimum = (0..free.len())
        .map(|i| matrix[(i, i)])
        .fold(f64::INFINITY, f64::min);
    let mut shift = if minimum > 0.0 { 0.0 } else { 1e-3 - minimum };
    while shift.is_finite() {
        let mut candidate = matrix.clone();
        for i in 0..free.len() {
            candidate[(i, i)] += shift;
        }
        if let Some(factor) = candidate.cholesky()
            && factor.l().iter().all(|v| v.is_finite())
        {
            let rhs = DVector::from_iterator(free.len(), free.iter().map(|&i| -gradient[i]));
            let solution = factor.solve(&rhs);
            for (j, &i) in free.iter().enumerate() {
                direction[i] = solution[j];
            }
            return Ok((direction, shift));
        }
        shift = (2.0 * shift).max(1e-3);
    }
    Err(DesignOptError::Numerical(
        "no finite identity shift makes the free Hessian positive definite".into(),
    ))
}

/// Return the adapted first line trial, or None to keep the configured first trial.
///
/// The trial is 1.01 * 2 (f_k - f_(k-1)) / (g_k^T d_k). A quadratic model along d with this
/// slope repeats the previous decrease at that step (Nocedal and Wright, equation 3.60).
/// Quasi-Newton and Newton directions are scaled for a unit step, so their trial is at most the
/// configured first trial. A missing previous value or an unusable estimate keeps that trial.
fn adapted_first_trial(
    method: GradientMethod,
    configured: f64,
    previous_value: Option<f64>,
    current_value: f64,
    slope: f64,
) -> Option<f64> {
    let estimate = 1.01 * 2.0 * (current_value - previous_value?) / slope;
    if !estimate.is_finite() || estimate <= 0.0 {
        return None;
    }
    Some(match method {
        GradientMethod::QuasiNewton | GradientMethod::ModifiedNewton => estimate.min(configured),
        GradientMethod::SteepestDescent | GradientMethod::ConjugateGradient => estimate,
    })
}
