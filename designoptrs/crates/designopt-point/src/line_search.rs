//! Select a step by scalar refinement or a descent test.
//!
//! A search minimizes `phi(t) = f(x + t d)` over `0 <= t <= maximum_step`.
//! Brent's method also accepts a negative lower limit.
//!
//! - Golden section ([`golden_section_search`]) expands or contracts trial steps until three
//!   samples bracket a local minimum, shrinks the bracket by golden-ratio comparisons, and then
//!   evaluates one guarded parabola through three samples. It accepts the parabola step only on a
//!   strict decrease.
//! - Brent (1973, chapter 5) assumes a unimodal line on a finite interval. It samples
//!   both endpoints and the start. A parabola through three distinct samples predicts
//!   the next step. A prediction outside the interval or too large for safe progress
//!   gives way to a golden-section step on the longer side. With multiple minima the
//!   search can discard the best region. Interval convergence alone proves no decrease.
//! - Armijo backtracking ([`backtracking_search`]) starts at `initial_step` and multiplies the
//!   step by the contraction factor until `phi(t) <= phi(0) + fraction * t * phi'(0)` holds
//!   (equality accepts).
//!
//! - Wolfe searches assume a differentiable line with negative starting slope. The Wolfe
//!   conditions require Armijo decrease and a slope at least c2 times the starting slope.
//!   The latter prevents very short steps and gives positive secant curvature.
//! - Moré and Thuente (1994, sections 3 and 4) also bound the absolute slope by c2 times
//!   its starting magnitude. They bracket a minimum of the Armijo residual. After a
//!   sufficient decrease with nonnegative slope, they switch to the objective. Safeguarded
//!   cubic and quadratic interpolation refine the interval.
//! - Hager and Zhang (2005, section 4) bracket opposite slopes and try two secant steps.
//!   Rounding can hide Armijo decrease near a minimum. The approximate test permits a
//!   small increase when the slope also lies below (2 c1 - 1) times its starting value.
//!   This upper bound is equivalent to Armijo on a quadratic.
//!
//! A bound can cut off the line before curvature holds. Both Wolfe searches also accept
//! sufficient decrease at the first box boundary. A user step cap alone gives no exception.
//!
//! Golden section needs no derivative and reduces the bracket by a fixed ratio per sample,
//! but it assumes a unimodal line. Armijo needs the directional derivative and accepts any step
//! with a fixed fraction of the predicted linear decrease, so it costs fewer samples. The policy
//! changes the path and can change solution quality. Bounds clip trial points. Brent's search
//! rechecks an earlier improving sample when it selects that sample after refinement.
//! A `+inf` merit from an evaluator search ranks after every finite value, so the
//! trial is rejected. The search result says whether the line search accepted a step; it does not
//! certify stationarity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod brent;
mod wolfe;
use crate::PointBounds;
use crate::differentiation::RecordedDerivative;
use crate::differentiation::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, DerivativeControls, FirstDerivativeStencil,
    bounded_step_point, calculate_gradient, maximum_step as bounded_maximum, validate_domain,
};
pub(crate) use brent::brent_observations;
pub use brent::{BrentOptions, BrentSearchResult, brent_search, brent_search_with_evaluator};
use designopt_core::{DesignOptError, Result};
use nalgebra::Matrix3;
use ndarray::{Array1, ArrayView1, ArrayView2};
pub use wolfe::{
    ApproximateWolfeOptions, StrongWolfeOptions, WolfeAcceptance, WolfeLimits, WolfeOptions,
    approximate_wolfe_search, approximate_wolfe_search_with_evaluator, strong_wolfe_search,
    strong_wolfe_search_with_evaluator,
};

use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::evaluation::{CountedObjective, CountedScalar};
use crate::merit::{ObjectiveEvaluation, ObjectiveEvaluator};
use crate::{LineSearchIteration, Objective};

/// Largest magnitude of a valid finite merit in a constrained method.
///
/// A merit view clips larger magnitudes to this value and stores a rejected design above it.
/// A sample at or above this magnitude is therefore a placeholder, not a measured value.
/// A placeholder has no curvature, so a golden-section search does not fit a parabola through it.
pub(crate) const FINITE_MERIT_LIMIT: f64 = 1e100;

/// Finite placeholder of a rejected merit, above `FINITE_MERIT_LIMIT`.
///
/// The merit view of a constrained method stores a rejected design (a `+inf` or NaN merit) as this
/// value. That view clips every finite merit to `FINITE_MERIT_LIMIT`, so the placeholder ranks after
/// every finite merit, and a search reads it as a placeholder. The `_with_constraints` gradient
/// methods and the evaluator line searches do not clip their merits, so they keep `+inf` instead.
pub(crate) const REJECTED_MERIT: f64 = 1e110;

/// Search the nonsmooth L1 merit of sequential quadratic programming.
///
/// At a kink the one-sided slope exists even when a gradient does not.
pub trait MeritLineSearch {
    /// Return a selected multiplier and optional trace from the supplied bounded step interval.
    fn search(
        &mut self,
        objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
        direction: ArrayView1<'_, f64>,
        maximum_step: f64,
    ) -> Result<crate::LineSearchResult>;
}

impl<F> MeritLineSearch for F
where
    F: FnMut(
        &mut dyn Objective,
        ArrayView1<'_, f64>,
        ArrayView1<'_, f64>,
        f64,
    ) -> Result<crate::LineSearchResult>,
{
    /// Invoke the mutable custom search with borrowed line data and the counted scalar callback.
    fn search(
        &mut self,
        objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
        direction: ArrayView1<'_, f64>,
        maximum_step: f64,
    ) -> Result<crate::LineSearchResult> {
        self(objective, point, direction, maximum_step)
    }
}

/// Counted scalar and gradient probes supplied to a smooth custom line search.
pub trait LineTrials: Objective {
    /// Evaluate the gradient at one finite trial inside the box. Reuse its last scalar when available.
    fn trial_gradient(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>;
    /// Return the known starting scalar.
    fn starting_value(&self) -> f64;
    /// Return the gradient dotted with the supplied direction at the start.
    fn directional_derivative(&self) -> f64;
    /// Return the box that clips the trials.
    fn bounds(&self) -> &PointBounds;
}

/// Select a finite line multiplier with a mutable scalar callback and borrowed line data.
///
/// The search receives counted scalar and gradient probes, the finite start and direction vectors, and
/// the maximum step. It returns a [`LineSearchResult`](crate::LineSearchResult) with a finite
/// multiplier inside `[0, maximum_step]`. A true `converged` flag accepts the selected step; a
/// false flag rejects it. The local solver reuses only the last actual observation at a matching
/// accepted endpoint. Scalar probes share the hard objective budget of the solver. The callback
/// owns its probe domain.
pub trait LineSearch {
    /// Return a selected multiplier and optional trace from the supplied bounded step interval.
    fn search(
        &mut self,
        objective: &mut dyn LineTrials,
        point: ArrayView1<'_, f64>,
        direction: ArrayView1<'_, f64>,
        maximum_step: f64,
    ) -> Result<crate::LineSearchResult>;
}

impl<F> LineSearch for F
where
    F: FnMut(
        &mut dyn LineTrials,
        ArrayView1<'_, f64>,
        ArrayView1<'_, f64>,
        f64,
    ) -> Result<crate::LineSearchResult>,
{
    /// Invoke the mutable custom search with borrowed line data and the counted scalar callback.
    fn search(
        &mut self,
        objective: &mut dyn LineTrials,
        point: ArrayView1<'_, f64>,
        direction: ArrayView1<'_, f64>,
        maximum_step: f64,
    ) -> Result<crate::LineSearchResult> {
        self(objective, point, direction, maximum_step)
    }
}

/// Configure expansion, contraction, golden-section refinement, and guarded interpolation.
#[derive(Clone, Debug, PartialEq)]
pub struct GoldenSectionOptions {
    /// Positive separate iteration limit for bracketing and sectioning. Default: `20`.
    pub max_iterations: usize,
    /// Target width in `(0, 1]` relative to the initial sectioning interval. Default: `0.1`.
    pub sectioning_relative_tolerance: f64,
    /// Positive finite absolute first trial; the relative factor applies only when this trial
    /// exceeds the maximum. Default: `1.0`.
    pub initial_step: f64,
    /// Initial step as a fraction in `(0, 1]` of the admissible maximum. Default: `0.01`.
    pub initial_step_relative_factor: f64,
    /// Finite expansion/contraction factor greater than one used for bracketing. Default: `2.0`.
    pub bracketing_update_factor: f64,
    /// Section a valid bracket from its sampled middle point. Default: `false`.
    ///
    /// The default samples two new symmetric golden points inside the bracket and discards the
    /// middle sample. With this switch, a bracket whose middle value is at most both end values
    /// starts from that middle and samples one golden point per iteration in the larger part.
    /// This saves the first sectioning row. The middle is not at a golden position after
    /// bracketing with factor 2, so the first reductions are smaller and the total can differ.
    /// The sample positions and the selected step change.
    pub reuse_bracket_middle: bool,
    /// Keep optional phase, point, scalar, and interval records. Default: `true`.
    pub retain_history: bool,
}

impl Default for GoldenSectionOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            max_iterations: 20,
            sectioning_relative_tolerance: 0.1,
            initial_step: 1.0,
            initial_step_relative_factor: 0.01,
            bracketing_update_factor: 2.0,
            reuse_bracket_middle: false,
            retain_history: true,
        }
    }
}

impl GoldenSectionOptions {
    /// Validate positive counts, finite widths, and bracketing fractions before model work.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0
            || !self.sectioning_relative_tolerance.is_finite()
            || self.sectioning_relative_tolerance <= 0.0
            || self.sectioning_relative_tolerance > 1.0
            || !self.initial_step.is_finite()
            || self.initial_step <= 0.0
            || !self.initial_step_relative_factor.is_finite()
            || self.initial_step_relative_factor <= 0.0
            || self.initial_step_relative_factor > 1.0
            || !self.bracketing_update_factor.is_finite()
            || self.bracketing_update_factor <= 1.0
        {
            return Err(DesignOptError::InvalidInput("golden-section controls require positive iteration/width limits, initial fraction in (0, 1], and expansion above one".into()));
        }
        Ok(())
    }
}

/// Configure Armijo sufficient decrease along a supplied finite descent direction.
#[derive(Clone, Debug, PartialEq)]
pub struct BacktrackingOptions {
    /// Sufficient-decrease fraction in `(0, 1)` of the linear model decrease. Default: `0.3`.
    pub sufficient_decrease_fraction: f64,
    /// Step contraction multiplier in `(0, 1)`. Default: `0.707`.
    pub step_contraction_factor: f64,
    /// Positive trial limit, excluding the starting scalar. Default: `30`.
    pub max_iterations: usize,
    /// Positive finite absolute first trial, limited by the admissible maximum. Default: `1.0`.
    pub initial_step: f64,
    /// Estimate an omitted directional derivative along the line. Default: `false`.
    ///
    /// The default differences the full gradient with 2n objective rows and projects it on the
    /// direction. With this switch, `backtracking_search` uses phi(t) = f(x + t d) and the
    /// one-sided estimate phi'(0) ~ (4 (phi(h) - phi(0)) - (phi(2h) - phi(0))) / (2h), which costs
    /// two rows. Both estimates have O(h^2) truncation error with different constants, so an
    /// Armijo decision at its margin can change. A segment too short for two distinct probes uses
    /// the full gradient. Solvers that pass the derivative ignore this switch.
    pub line_slope_estimate: bool,
    /// Keep optional evaluated-trial records, including the starting scalar. Default: `true`.
    pub retain_history: bool,
}

impl Default for BacktrackingOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            sufficient_decrease_fraction: 0.3,
            step_contraction_factor: 0.707,
            initial_step: 1.0,
            max_iterations: 30,
            line_slope_estimate: false,
            retain_history: true,
        }
    }
}

impl BacktrackingOptions {
    /// Validate positive trial count and finite fractions strictly between zero and one.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0
            || !self.initial_step.is_finite()
            || self.initial_step <= 0.0
            || !self.sufficient_decrease_fraction.is_finite()
            || self.sufficient_decrease_fraction <= 0.0
            || self.sufficient_decrease_fraction >= 1.0
            || !self.step_contraction_factor.is_finite()
            || self.step_contraction_factor <= 0.0
            || self.step_contraction_factor >= 1.0
        {
            return Err(DesignOptError::InvalidInput(
                "Armijo controls require a positive trial count and finite fractions in (0, 1)"
                    .into(),
            ));
        }
        Ok(())
    }
}

/// Select a local scalar line-search policy. Default: golden section with its default options.
#[derive(Clone, Debug, PartialEq)]
pub enum LineSearchOptions {
    /// Bracket a local minimum, reduce the interval, then try quadratic interpolation.
    GoldenSection(GoldenSectionOptions),
    /// Require a fraction of predicted decrease by shortening a descent step.
    Armijo(BacktrackingOptions),
    /// Seek sufficient decrease and strong curvature on a smooth line.
    StrongWolfe(StrongWolfeOptions),
    /// Use the Hager-Zhang test near a minimum of a smooth line.
    ApproximateWolfe(ApproximateWolfeOptions),
}

impl Default for LineSearchOptions {
    /// Return the default golden-section policy.
    fn default() -> Self {
        Self::GoldenSection(GoldenSectionOptions::default())
    }
}

impl LineSearchOptions {
    /// Validate the selected line-search controls before model work.
    ///
    /// # Errors
    ///
    /// The errors of the `validate` method of the selected options.
    pub fn validate(&self) -> Result<()> {
        match self {
            Self::GoldenSection(options) => options.validate(),
            Self::Armijo(options) => options.validate(),
            Self::StrongWolfe(options) => options.validate(),
            Self::ApproximateWolfe(options) => options.validate(),
        }
    }
}

/// Explain why a particular scalar line sample was evaluated or proposed.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LineSearchPhase {
    /// Record the starting value and any known slope.
    Start,
    /// Sample a nonzero endpoint before Brent refinement.
    Endpoint,
    /// Reduce the longer side when a parabolic step is unavailable or unsafe.
    GoldenSection,
    /// Confirm a previously sampled minimum.
    Selection,
    /// Interpolate between bracket endpoints with safeguarded cubic and quadratic models.
    Interpolation,
    /// Interpolate a zero of the slope.
    Secant,
    /// Extrapolate from the replaced endpoint after the first secant.
    SecondSecant,
    /// Halve a bracket to restore its slope signs or reduce its width.
    Bisection,
    /// Supplied direction or permitted interval has zero length.
    ZeroLength,
    /// Expand or contract initial trial lengths to locate a sampled local bracket.
    Bracketing,
    /// Refine an interval with golden-ratio interior comparisons.
    Sectioning,
    /// Fit a guarded parabola through three retained values.
    QuadraticInterpolation,
    /// Test sufficient decrease against the starting gradient.
    Backtracking,
    /// Projected limited-memory BFGS Armijo sufficient-decrease trial.
    Armijo,
    /// Supplied custom search evidence; its internal mechanism is callback-defined.
    Custom(String),
}

impl LineSearchPhase {
    /// Return the diagnostic phase name. Preserve custom labels with their supplied spelling.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Start => "start",
            Self::Endpoint => "endpoint",
            Self::GoldenSection => "golden_section",
            Self::Selection => "selection",
            Self::Interpolation => "interpolation",
            Self::Secant => "secant",
            Self::SecondSecant => "second_secant",
            Self::Bisection => "bisection",
            Self::ZeroLength => "zero_length",
            Self::Bracketing => "bracketing",
            Self::Sectioning => "sectioning",
            Self::QuadraticInterpolation => "quadratic_interpolation",
            Self::Backtracking => "backtracking",
            Self::Armijo => "armijo",
            Self::Custom(label) => label,
        }
    }
}

impl serde::Serialize for LineSearchPhase {
    /// Keep the same diagnostic name in native and external records.
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

/// Return a selected scalar line step with interval or sufficient-decrease evidence.
///
/// `converged` describes the line search, not stationarity or global optimization.
/// A budget-interrupted internal search returns its best evaluated point with `converged=false`.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ScalarLineSearchResult {
    /// Selected multiplier in the nonnegative admissible interval.
    pub step_size: f64,
    /// Selected finite line point.
    pub point: Array1<f64>,
    /// Selected scalar. A custom endpoint can remain unavailable until solver verification.
    pub objective_value: Option<f64>,
    /// Lowest sampled line scalar. Custom searches retain the known starting scalar here.
    pub best_objective_value: f64,
    /// Multiplier of the lowest evaluated scalar.
    pub best_step_size: f64,
    /// Finite point at the lowest evaluated scalar.
    pub best_point: Array1<f64>,
    /// True when the selected policy's completion test passed.
    pub converged: bool,
    /// True when the enclosing solver's objective budget prevented another sample.
    pub budget_exhausted: bool,
    /// Scalar probes of the search. Standalone calls include probes inside the gradient callback.
    /// Solver counts include derivative probes separately. Endpoint verification is outside the search.
    pub n_evaluations: usize,
    /// Gradient calls of a Wolfe search or a custom search that requested gradients.
    /// A known starting slope saves a call. None for other built-in searches.
    pub n_gradient_evaluations: Option<usize>,
    /// Wolfe controls used to check the decision. None for other searches.
    pub wolfe_options: Option<WolfeOptions>,
    /// Passing Wolfe or box endpoint test. None on rejection or outside the Wolfe family.
    pub acceptance_condition: Option<WolfeAcceptance>,
    /// Multiplier of the last evaluated line sample, or zero when only the start exists.
    /// This value does not depend on history retention, so a stop decision can read it.
    pub last_trial_step: f64,
    /// Accepted evaluated trial, independent of history retention.
    ///
    /// Golden section: the `QuadraticInterpolation` record of the returned step, also when the search
    /// reused the stored value of a sampled step. Backtracking: the accepted trial. With retained
    /// history it equals the last record. `None` when the search rejects its selection, when a
    /// budget ended it, and for a custom search.
    pub accepted_trial: Option<LineSearchIteration>,
    /// Last rejected trial, independent of history retention.
    ///
    /// Golden section: the rejected `QuadraticInterpolation` record; a zero-length line gives the start
    /// record (phase `ZeroLength`, step `0`). Backtracking: the last trial. `None` when the search
    /// accepts, when a budget ended it, when backtracking evaluated no trial (a zero step limit or a
    /// direction that is not a descent direction), and for a custom search. A rejected trial of an
    /// evaluator search holds its merit `+inf`.
    pub last_rejected_trial: Option<LineSearchIteration>,
    /// Decomposition record of the accepted design in a standalone search with an evaluator.
    ///
    /// Its `point` equals the accepted point, and its `objective` is the true finite merit. `None` for
    /// a rejected search and for every search without an evaluator.
    pub accepted_evaluation: Option<ObjectiveEvaluation>,
    /// Optional ordered phase and interval records.
    pub history: Vec<LineSearchIteration>,
}

impl From<ScalarLineSearchResult> for crate::LineSearchResult {
    /// Convert a native search for custom use without dropping missing scalars, phases, or intervals.
    fn from(value: ScalarLineSearchResult) -> Self {
        Self {
            step_size: value.step_size,
            converged: value.converged,
            n_trials: value.n_evaluations,
            iterations: value.history,
            acceptance_condition: value.acceptance_condition,
            wolfe_options: value.wolfe_options,
            n_gradient_evaluations: value.n_gradient_evaluations,
            accepted_trial: value.accepted_trial,
            last_rejected_trial: value.last_rejected_trial,
        }
    }
}

/// Minimize a finite scalar along a nonnegative line with optional interval bounds.
///
/// `starting_point` and `direction` are finite nonempty vectors of the same length, and
/// `maximum_step` lies in `[0, +inf]`. `starting_value` is the known finite scalar at the start,
/// which saves one call. The result holds the selected step, the acceptance flag, the actual
/// callback count, and the optional trace. Acceptance requires a strict decrease at the returned
/// step. The final parabola needs three measured samples; beside a sample of magnitude at least
/// `1e100`, which a constrained merit uses for a rejected or clipped design, the search takes the
/// best sample instead. A final step equal to a sampled step reuses that sample, so the search
/// calls the objective once less.
///
/// # Errors
///
/// - `InvalidInput` for empty or nonfinite vectors, different lengths, a `starting_point`
///   outside `bounds`, a negative or NaN `maximum_step`, a nonfinite `starting_value`, or options
///   that fail [`GoldenSectionOptions::validate`].
/// - `Evaluation` for a nonfinite objective value.
/// - Errors of the objective pass through.
///
/// # Examples
///
/// ```
/// use designopt_point::line_search::{GoldenSectionOptions, golden_section_search};
/// use ndarray::{ArrayView1, array};
///
/// let mut objective =
///     |x: ArrayView1<'_, f64>| -> designopt_core::Result<f64> { Ok((x[0] - 0.3).powi(2)) };
/// let options = GoldenSectionOptions::default();
/// let result = golden_section_search(
///     &mut objective,
///     array![0.0].view(),
///     array![1.0].view(),
///     1.0,
///     None,
///     &options,
///     None,
/// )?;
/// assert!(result.converged);
/// assert!((result.step_size - 0.3).abs() < 0.05);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn golden_section_search(
    objective: &mut dyn Objective,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    options: &GoldenSectionOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    let mut calls = CountedObjective::new(objective, None);
    golden_section_standalone(
        &mut calls,
        starting_point,
        direction,
        maximum_step,
        bounds,
        options,
        starting_value,
    )
}

/// Minimize the merit of an objective evaluator along a line and keep the accepted decomposition record.
///
/// Inputs and outputs follow [`golden_section_search`]; `evaluator` replaces the objective. Each
/// search row is one [`ObjectiveEvaluator::evaluate`] call, so the penalty and barrier policies run
/// for every trial, also at `penalty_constant == 0`, and the callback rows equal those of the plain
/// evaluator.
/// An accepted search sets `accepted_evaluation` to the record of its accepted design, also when the
/// final step reused a stored sample value.
///
/// Infinite merits: a `+inf` trial merit (a barrier at or beyond its boundary, a saturated penalty, or
/// a rejected design) is a valid value. The search keeps it as `+inf`, which ranks after every finite
/// merit, so the decrease test rejects the trial at any finite merit magnitude. The trial records hold
/// `+inf`. The accepted record keeps its true finite merit.
///
/// Memory: the search keeps the record of every one-row evaluation (one per trial) until it returns.
///
/// # Errors
///
/// The errors of [`golden_section_search`] and of the evaluator.
pub fn golden_section_search_with_evaluator(
    evaluator: &mut ObjectiveEvaluator<'_, '_>,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    options: &GoldenSectionOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    search_with_evaluator(evaluator, |calls| {
        golden_section_standalone(
            calls,
            starting_point,
            direction,
            maximum_step,
            bounds,
            options,
            starting_value,
        )
    })
}

/// Validate a standalone golden-section request, evaluate the start when needed, and run the search.
///
/// Inputs follow `golden_section_search`; `calls` is the unlimited counting boundary of the caller.
/// Output: the search result with the start call included in `n_evaluations`.
fn golden_section_standalone(
    calls: &mut CountedObjective<'_>,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    options: &GoldenSectionOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    options.validate()?;
    validate_line(starting_point, direction, maximum_step, starting_value)?;
    validate_domain(starting_point, bounds)?;
    let start = starting_point.to_owned();
    let direction = direction.to_owned();
    let maximum =
        maximum_step.min(bounds.map_or(f64::INFINITY, |b| bounded_maximum(&start, &direction, b)));
    let value = match starting_value {
        Some(value) => value,
        None => calls.evaluate(start.view())?.expect("unlimited objective"),
    };
    let domain = LineDomain {
        start: &start,
        direction: &direction,
        maximum_step: maximum,
        bounds,
        snap_faces: false,
    };
    let mut result = golden_section_counted(calls, &domain, options, value, true, true)?;
    result.n_evaluations += usize::from(starting_value.is_none());
    Ok(result)
}

/// Perform Armijo backtracking with a finite scalar directional derivative.
///
/// Inputs follow [`golden_section_search`]. `directional_derivative` is the gradient dotted with
/// the direction. Without it, the search uses bound-aware finite differences with the known center
/// value: the full gradient by default, or two probes along the line with `line_slope_estimate`.
/// The first trial is `min(initial_step, maximum_step)`. The test accepts threshold equality,
/// including equal stored values. A rejected search returns step zero. An accepted rounded
/// endpoint can equal the start; the solver owns that stop decision.
///
/// # Errors
///
/// The input errors of [`golden_section_search`] (with [`BacktrackingOptions::validate`]), a
/// nonfinite `directional_derivative`, `Numerical` for a nonfinite estimated derivative, and
/// `Evaluation` for a nonfinite objective value. Errors of the objective pass through.
#[allow(clippy::too_many_arguments)]
pub fn backtracking_search(
    objective: &mut dyn Objective,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    directional_derivative: Option<f64>,
    options: &BacktrackingOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    let mut calls = CountedObjective::new(objective, None);
    backtracking_standalone(
        &mut calls,
        starting_point,
        direction,
        maximum_step,
        bounds,
        directional_derivative,
        options,
        starting_value,
    )
}

/// Perform Armijo backtracking on the merit of an objective evaluator and keep the accepted record.
///
/// Inputs and outputs follow [`backtracking_search`]; `evaluator` replaces the objective. Each
/// trial is one [`ObjectiveEvaluator::evaluate`] call, so the penalty and barrier policies run for
/// every trial, also at `penalty_constant == 0`. The finite-difference probes of an omitted
/// directional derivative are evaluator calls too. An accepted search sets `accepted_evaluation` to
/// the record of its accepted design.
///
/// Infinite merits: a `+inf` trial merit stays `+inf` in the records, so the trial fails the Armijo
/// test at any finite merit magnitude and is rejected. A `+inf` merit at a finite-difference probe,
/// including the two line probes of `line_slope_estimate`, is an `Evaluation` error, because the
/// slope is undefined there.
///
/// Memory: the search keeps the record of every one-row evaluation (one per trial) until it returns.
///
/// # Errors
///
/// The errors of [`backtracking_search`] and of the evaluator.
#[allow(clippy::too_many_arguments)]
pub fn backtracking_search_with_evaluator(
    evaluator: &mut ObjectiveEvaluator<'_, '_>,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    directional_derivative: Option<f64>,
    options: &BacktrackingOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    search_with_evaluator(evaluator, |calls| {
        backtracking_standalone(
            calls,
            starting_point,
            direction,
            maximum_step,
            bounds,
            directional_derivative,
            options,
            starting_value,
        )
    })
}

/// Run one standalone search on the merit of an evaluator and attach the accepted record.
///
/// The search runs on an unlimited transformed boundary in the infinite-merit mode of
/// `CountedObjective::with_infinite_trial_merits`. Each closure call evaluates its rows with
/// [`ObjectiveEvaluator::evaluate`]. The records of one-row calls (the trials) are kept. After an
/// accepted search, the latest kept record whose design equals the accepted point, bit for bit,
/// becomes `accepted_evaluation`. Line points are formed by one deterministic rule, so a reused
/// sample value has the record of its earlier call.
fn search_with_evaluator(
    evaluator: &mut ObjectiveEvaluator<'_, '_>,
    search: impl FnOnce(&mut CountedObjective<'_>) -> Result<ScalarLineSearchResult>,
) -> Result<ScalarLineSearchResult> {
    let row_batches = evaluator.accepts_row_batches();
    let mut trials: Vec<ObjectiveEvaluation> = Vec::new();
    let mut result = {
        let mut batch = |points: ArrayView2<'_, f64>| -> Result<Option<Array1<f64>>> {
            let (values, records) = evaluator.evaluate(points)?;
            // A probe batch holds no accepted design, so only one-row calls keep their records.
            if points.nrows() == 1 {
                trials.extend(records);
            }
            Ok(Some(values))
        };
        let mut calls = CountedObjective::transformed(
            &mut batch,
            EvaluationLedger::new(EvaluationBudget::default()),
            None,
            row_batches,
        )
        .with_infinite_trial_merits();
        search(&mut calls)?
    };
    if result.converged {
        result.accepted_evaluation = trials
            .into_iter()
            .rev()
            .find(|record| record.point == result.point);
    }
    Ok(result)
}

/// Validate a standalone backtracking request, prepare its slope, and run the search.
///
/// Inputs follow `backtracking_search`; `calls` is the unlimited counting boundary of the caller.
/// Output: the search result with the start and the slope probes included in `n_evaluations`.
#[allow(clippy::too_many_arguments)]
fn backtracking_standalone(
    calls: &mut CountedObjective<'_>,
    starting_point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: Option<&PointBounds>,
    directional_derivative: Option<f64>,
    options: &BacktrackingOptions,
    starting_value: Option<f64>,
) -> Result<ScalarLineSearchResult> {
    options.validate()?;
    validate_line(starting_point, direction, maximum_step, starting_value)?;
    validate_domain(starting_point, bounds)?;
    if directional_derivative.is_some_and(|d| !d.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "directional_derivative must be finite".into(),
        ));
    }
    let start = starting_point.to_owned();
    let direction = direction.to_owned();
    let maximum =
        maximum_step.min(bounds.map_or(f64::INFINITY, |b| bounded_maximum(&start, &direction, b)));
    let value = match starting_value {
        Some(value) => value,
        None => calls.evaluate(start.view())?.expect("unlimited objective"),
    };
    let domain = LineDomain {
        start: &start,
        direction: &direction,
        maximum_step: maximum,
        bounds,
        snap_faces: false,
    };
    let along_line = match directional_derivative {
        None if options.line_slope_estimate => line_slope(calls, &domain, value)?,
        _ => None,
    };
    let derivative = if let Some(derivative) = directional_derivative.or(along_line) {
        derivative
    } else {
        let derivative_bounds = bounds.map_or_else(
            || PointBounds::unbounded(start.len()),
            |domain| Ok(domain.clone()),
        )?;
        // The directional derivative keeps the nominal central stencil with its relative step.
        calculate_gradient(
            calls,
            &start,
            value,
            &derivative_bounds,
            &DerivativeControls::nominal(
                &CoordinateControl::Scalar(DEFAULT_GRADIENT_STEP),
                &CoordinateControl::Scalar(1.0),
            ),
            FirstDerivativeStencil::Central,
            &mut None,
        )?
        .expect("unlimited derivative boundary")
        .value
        .dot(&direction)
    };
    if !derivative.is_finite() {
        return Err(DesignOptError::Numerical(
            "directional derivative is not finite".into(),
        ));
    }
    let preparation_calls = calls.counts.objective;
    let mut result = backtracking_counted(calls, &domain, derivative, options, value, true)?;
    result.n_evaluations += preparation_calls;
    Ok(result)
}

/// Estimate phi'(0) for phi(t) = f(x + t d) with a one-sided three-point difference.
///
/// The estimate is (4 (phi(h) - phi(0)) - (phi(2h) - phi(0))) / (2h), with O(h^2) truncation
/// error. The step is h = DEFAULT_GRADIENT_STEP * max(1, ||x||_inf) / ||d||_inf, so no
/// coordinate moves more than the gradient step of the largest coordinate. It is shortened to
/// maximum_step / 2, so both probes stay on the admissible segment. A zero direction has slope
/// zero without probes. Return None, so the caller differences the full gradient, when the
/// segment cannot hold two distinct probe designs.
fn line_slope(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    value: f64,
) -> Result<Option<f64>> {
    let largest = domain
        .direction
        .iter()
        .fold(0.0_f64, |largest, d| largest.max(d.abs()));
    if largest == 0.0 {
        return Ok(Some(0.0));
    }
    let size = domain
        .start
        .iter()
        .fold(1.0_f64, |size, x| size.max(x.abs()));
    let step = (DEFAULT_GRADIENT_STEP * size / largest).min(domain.maximum_step / 2.0);
    if !step.is_finite() || step <= 0.0 {
        return Ok(None);
    }
    let near = domain.point(step);
    let far = domain.point(2.0 * step);
    if near == *domain.start || far == near {
        return Ok(None);
    }
    let near_value = calls
        .evaluate_probe(near.view())?
        .expect("unlimited objective");
    let far_value = calls
        .evaluate_probe(far.view())?
        .expect("unlimited objective");
    Ok(Some(
        (4.0 * (near_value - value) - (far_value - value)) / (2.0 * step),
    ))
}

/// Define one finite line ray and optional box clipping for high-level local solvers.
pub(crate) struct LineDomain<'a> {
    pub(crate) start: &'a Array1<f64>,
    pub(crate) direction: &'a Array1<f64>,
    pub(crate) maximum_step: f64,
    pub(crate) bounds: Option<&'a PointBounds>,
    /// Snap reached faces like the solver endpoint. Solvers set it; the public searches do not.
    pub(crate) snap_faces: bool,
}

impl LineDomain<'_> {
    /// Generate one finite line point and remove last-bit bound excursions when bounds are supplied.
    ///
    /// With `snap_faces`, form it exactly as the solver endpoint: `bounded_step_point` clips each
    /// coordinate and snaps a reached face within four rounding units. A selected trial is then the
    /// stored endpoint, so the solver reuses its value without a second call.
    fn point(&self, step: f64) -> Array1<f64> {
        match self.bounds {
            Some(bounds) if self.snap_faces => {
                bounded_step_point(self.start, step, self.direction, bounds)
            }
            _ => self.clipped_point(step),
        }
    }

    /// Generate one clipped line point without face snapping, as a custom search forms it.
    fn clipped_point(&self, step: f64) -> Array1<f64> {
        Array1::from_iter((0..self.start.len()).map(|i| {
            let x = self.start[i] + step * self.direction[i];
            self.bounds
                .map_or(x, |bounds| x.clamp(bounds.lower()[i], bounds.upper()[i]))
        }))
    }
}

/// Use the same gradient and finite-difference controls as the enclosing method.
pub(crate) type TrialDerivative<'a> = dyn FnMut(
        &mut CountedObjective<'_>,
        &Array1<f64>,
        Option<f64>,
    ) -> Result<Option<RecordedDerivative<Array1<f64>>>>
    + 'a;

struct CustomTrials<'a, 'b, 'c> {
    calls: &'a mut CountedObjective<'b>,
    gradient: &'a mut TrialDerivative<'c>,
    scalar_probes: usize,
    last: Option<(Array1<f64>, f64)>,
    last_gradient: Option<RecordedDerivative<Array1<f64>>>,
    bounds: &'a PointBounds,
    value: f64,
    slope: f64,
    exhausted: bool,
}

impl Objective for CustomTrials<'_, '_, '_> {
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        let mut scalar = CountedScalar::new(self.calls, self.bounds.dimension());
        let result = scalar.evaluate(point);
        self.exhausted |= scalar.exhausted();
        let value = result?;
        self.scalar_probes += 1;
        self.last = Some((point.to_owned(), value));
        self.last_gradient = None;
        Ok(value)
    }
}

impl LineTrials for CustomTrials<'_, '_, '_> {
    fn trial_gradient(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        validate_domain(point, Some(self.bounds))?;
        let value = self
            .last
            .as_ref()
            .filter(|(x, _)| x.view() == point)
            .map(|(_, value)| *value);
        let Some(computed) = (self.gradient)(self.calls, &point.to_owned(), value)? else {
            self.exhausted = true;
            return Err(DesignOptError::Evaluation(
                "trial gradient exceeded the callback-row budget".into(),
            ));
        };
        let result = computed.value.clone();
        if value.is_some() {
            self.last_gradient = Some(computed);
        }
        Ok(result)
    }
    fn bounds(&self) -> &PointBounds {
        self.bounds
    }
    fn starting_value(&self) -> f64 {
        self.value
    }
    fn directional_derivative(&self) -> f64 {
        self.slope
    }
}

/// Validate a custom selection and retain only trusted actual endpoint observations.
///
/// Trace records need finite values. On a boundary of a merit run
/// (`CountedObjective::with_infinite_trial_merits`), a record can also hold `+inf`: the solver
/// scalar returns that merit at a rejected design, and the search can record it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn custom_search_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    callback: &mut dyn LineSearch,
    current_value: f64,
    retain: bool,
    slope: f64,
    gradient: &mut TrialDerivative<'_>,
    accepted_gradient: &mut Option<RecordedDerivative<Array1<f64>>>,
) -> Result<ScalarLineSearchResult> {
    let rejected_allowed = calls.allows_infinite_trial_merits();
    let initial_gradients = calls.counts.gradient;
    let mut trials = CustomTrials {
        calls,
        gradient,
        scalar_probes: 0,
        last: Some((domain.start.clone(), current_value)),
        last_gradient: None,
        bounds: domain.bounds.expect("a solver supplies its box"),
        value: current_value,
        slope,
        exhausted: false,
    };
    let selection = callback.search(
        &mut trials,
        domain.start.view(),
        domain.direction.view(),
        domain.maximum_step,
    );
    let CustomTrials {
        scalar_probes,
        last,
        last_gradient,
        exhausted,
        ..
    } = trials;
    let mut result = ScalarLineSearchResult {
        step_size: 0.0,
        point: domain.start.clone(),
        objective_value: Some(current_value),
        best_objective_value: current_value,
        best_step_size: 0.0,
        best_point: domain.start.clone(),
        converged: false,
        budget_exhausted: exhausted,
        n_evaluations: scalar_probes,
        n_gradient_evaluations: None,
        wolfe_options: None,
        acceptance_condition: None,
        last_trial_step: 0.0,
        accepted_trial: None,
        last_rejected_trial: None,
        accepted_evaluation: None,
        history: Vec::new(),
    };
    if exhausted {
        return Ok(result);
    }
    let selection = selection?;
    let scale = if domain.maximum_step.is_finite() {
        domain.maximum_step
    } else {
        selection.step_size.abs()
    };
    let allowance = 32.0 * f64::EPSILON * scale.max(1.0);
    if !selection.step_size.is_finite()
        || selection.step_size < -allowance
        || selection.step_size > domain.maximum_step + allowance
    {
        return Err(DesignOptError::InvalidInput(
            "custom line-search step_size must lie in [0,maximum_step]".into(),
        ));
    }
    for record in &selection.iterations {
        if !record.step_size.is_finite()
            || record.point.len() != domain.start.len()
            || record.point.iter().any(|x| !x.is_finite())
            || record.objective_value.is_some_and(|value| {
                !value.is_finite() && !(rejected_allowed && value == f64::INFINITY)
            })
            || record
                .directional_derivative
                .is_some_and(|s| !s.is_finite())
            || record.working_interval.0.is_nan()
            || record.working_interval.1.is_nan()
            || record.working_interval.0 > record.working_interval.1
        {
            return Err(DesignOptError::InvalidInput(
                "custom search trace requires matching finite points and ordered real intervals"
                    .into(),
            ));
        }
    }
    result.step_size = selection.step_size.clamp(0.0, domain.maximum_step);
    result.point = domain.clipped_point(result.step_size);
    result.converged = selection.converged;
    let gradient_calls = calls.counts.gradient - initial_gradients;
    result.n_gradient_evaluations = (gradient_calls > 0).then_some(gradient_calls);
    if result.converged && result.point != *domain.start {
        result.objective_value = last
            .filter(|(point, _)| point == result.point)
            .map(|(_, value)| value);
        if result.objective_value.is_some() {
            *accepted_gradient = last_gradient;
        }
    } else if result.point != *domain.start {
        result.objective_value = None;
    }
    if retain {
        result.history = selection.iterations;
    }
    Ok(result)
}

/// Retain the best evaluated line point and the latest trial independently of optional phase records.
struct SearchTrace {
    best_step: f64,
    best_value: f64,
    last_step: f64,
    n_evaluations: usize,
    history: Vec<LineSearchIteration>,
    retain: bool,
    /// Latest evaluated or reused trial, kept whatever the retention setting.
    latest: Option<LineSearchIteration>,
}

impl SearchTrace {
    /// Initialize known center evidence without invoking the objective.
    ///
    /// The start is not a trial. A zero-length line selects the start itself and rejects it, so for
    /// phase `ZeroLength` the start record becomes the latest trial.
    fn new(domain: &LineDomain<'_>, value: f64, phase: LineSearchPhase, retain: bool) -> Self {
        let mut trace = Self {
            best_step: 0.0,
            best_value: value,
            last_step: 0.0,
            n_evaluations: 0,
            history: Vec::new(),
            retain,
            latest: None,
        };
        let zero_length = phase == LineSearchPhase::ZeroLength;
        let interval = if zero_length {
            (0.0, 0.0)
        } else {
            (0.0, domain.maximum_step)
        };
        let start = trace.record(domain.point(0.0), 0.0, Some(value), phase, 0, interval);
        if zero_length {
            trace.latest = Some(start);
        }
        trace
    }

    /// Build one sample record and append a copy when diagnostic retention is enabled.
    fn record(
        &mut self,
        point: Array1<f64>,
        step: f64,
        value: Option<f64>,
        phase: LineSearchPhase,
        iteration: usize,
        interval: (f64, f64),
    ) -> LineSearchIteration {
        let record = LineSearchIteration {
            iteration,
            phase,
            step_size: step,
            point,
            objective_value: value,
            directional_derivative: None,
            working_interval: interval,
        };
        if self.retain {
            self.history.push(record.clone());
        }
        record
    }

    /// Record a step whose value an earlier sample of the same step already gave.
    ///
    /// No callback runs and the evaluation count stays. The step becomes the last trial step,
    /// because it is the last step that the search examined.
    #[allow(clippy::too_many_arguments)]
    fn reuse(
        &mut self,
        domain: &LineDomain<'_>,
        step: f64,
        value: f64,
        phase: LineSearchPhase,
        iteration: usize,
        interval: (f64, f64),
    ) {
        self.last_step = step;
        let record = self.record(
            domain.point(step),
            step,
            Some(value),
            phase,
            iteration,
            interval,
        );
        self.latest = Some(record);
    }

    /// Evaluate one line sample, count actual work, and update the best evaluated candidate.
    #[allow(clippy::too_many_arguments)]
    fn sample(
        &mut self,
        calls: &mut CountedObjective<'_>,
        domain: &LineDomain<'_>,
        step: f64,
        phase: LineSearchPhase,
        iteration: usize,
        interval: (f64, f64),
    ) -> Result<Option<f64>> {
        let point = domain.point(step);
        let Some(value) = calls.evaluate(point.view())? else {
            return Ok(None);
        };
        self.n_evaluations += 1;
        self.last_step = step;
        if value < self.best_value {
            self.best_value = value;
            self.best_step = step;
        }
        let record = self.record(point, step, Some(value), phase, iteration, interval);
        self.latest = Some(record);
        Ok(Some(value))
    }

    /// Return a selected or best evaluated point with independent budget and completion flags.
    ///
    /// The latest trial becomes `accepted_trial` of a converged search and `last_rejected_trial`
    /// otherwise. A budget-ended search reports neither.
    fn finish(
        self,
        domain: &LineDomain<'_>,
        selected: Option<(f64, Option<f64>)>,
        converged: bool,
        budget_exhausted: bool,
    ) -> ScalarLineSearchResult {
        let (step, value) = selected.unwrap_or((self.best_step, Some(self.best_value)));
        let (accepted_trial, last_rejected_trial) = match (budget_exhausted, converged) {
            (true, _) => (None, None),
            (false, true) => (self.latest, None),
            (false, false) => (None, self.latest),
        };
        ScalarLineSearchResult {
            step_size: step,
            point: domain.point(step),
            objective_value: value,
            best_objective_value: self.best_value,
            best_step_size: self.best_step,
            best_point: domain.point(self.best_step),
            converged,
            budget_exhausted,
            n_evaluations: self.n_evaluations,
            n_gradient_evaluations: None,
            wolfe_options: None,
            acceptance_condition: None,
            last_trial_step: self.last_step,
            accepted_trial,
            last_rejected_trial,
            accepted_evaluation: None,
            history: self.history,
        }
    }
}

/// Validate finite vectors, a nonnegative possibly infinite limit, and an optional finite center.
fn validate_line(
    start: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum: f64,
    center: Option<f64>,
) -> Result<()> {
    if start.is_empty()
        || start.len() != direction.len()
        || maximum.is_nan()
        || maximum < 0.0
        || center.is_some_and(|value| !value.is_finite())
        || start.iter().chain(direction.iter()).any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "line search requires matching finite vectors and a nonnegative real maximum step"
                .into(),
        ));
    }
    Ok(())
}

/// Apply the selected line-search policy while sharing the enclosing solver's hard objective cap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn search_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    gradient: &Array1<f64>,
    options: &LineSearchOptions,
    value: f64,
    retain: bool,
    trial_gradient: &mut TrialDerivative<'_>,
    accepted_gradient: &mut Option<RecordedDerivative<Array1<f64>>>,
) -> Result<ScalarLineSearchResult> {
    match options {
        LineSearchOptions::GoldenSection(options) => {
            golden_section_counted(calls, domain, options, value, retain, true)
        }
        LineSearchOptions::Armijo(options) => backtracking_counted(
            calls,
            domain,
            gradient.dot(domain.direction),
            options,
            value,
            retain,
        ),
        LineSearchOptions::StrongWolfe(_) | LineSearchOptions::ApproximateWolfe(_) => {
            let controls = match options {
                LineSearchOptions::StrongWolfe(o) => WolfeOptions::Strong(*o),
                LineSearchOptions::ApproximateWolfe(o) => WolfeOptions::Approximate(*o),
                _ => unreachable!(),
            };
            let mut last = None;
            let result = wolfe::run(
                domain,
                controls,
                value,
                gradient.dot(domain.direction),
                retain,
                &mut |point| {
                    let Some(value) = calls.evaluate(point.view())? else {
                        return Ok(None);
                    };
                    let slope = if value.is_finite() {
                        let Some(computed) = trial_gradient(calls, point, Some(value))? else {
                            return Ok(None);
                        };
                        let slope = wolfe::directional_slope(&computed.value, domain.direction)?;
                        last = Some(computed);
                        Some(slope)
                    } else {
                        None
                    };
                    Ok(Some(wolfe::Observation { value, slope }))
                },
            )?;
            if result.converged {
                *accepted_gradient = last;
            }
            Ok(result)
        }
    }
}

/// Bracket, refine, and interpolate a bounded scalar line while retaining best available budget evidence.
///
/// Disable `reuse_selection` when the caller needs the last physical observation to hold
/// the selected endpoint and its constraint residuals.
pub(crate) fn golden_section_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    options: &GoldenSectionOptions,
    value: f64,
    retain: bool,
    reuse_selection: bool,
) -> Result<ScalarLineSearchResult> {
    let maximum = domain.maximum_step;
    let zero_length = maximum == 0.0 || domain.direction.iter().all(|&d| d == 0.0);
    let mut trace = SearchTrace::new(
        domain,
        value,
        if zero_length {
            LineSearchPhase::ZeroLength
        } else {
            LineSearchPhase::Bracketing
        },
        retain && options.retain_history,
    );
    if zero_length {
        return Ok(trace.finish(domain, Some((0.0, Some(value))), false, false));
    }
    let ratio = 2.0 - (1.0 + 5.0_f64.sqrt()) / 2.0;
    let mut left = 0.0;
    let mut right = if options.initial_step <= maximum {
        options.initial_step
    } else {
        options.initial_step_relative_factor * maximum
    };
    let mut f_left = value;
    let Some(mut f_right) = trace.sample(
        calls,
        domain,
        right,
        LineSearchPhase::Bracketing,
        0,
        (left, right),
    )?
    else {
        return Ok(trace.finish(domain, None, false, true));
    };
    let contract = f_left <= f_right;
    let mut middle = if contract { right } else { left };
    let mut f_middle = if contract { f_right } else { f_left };
    for iteration in 1..=options.max_iterations {
        let step;
        if contract {
            right = middle;
            f_right = f_middle;
            step = middle / options.bracketing_update_factor;
            let Some(f) = trace.sample(
                calls,
                domain,
                step,
                LineSearchPhase::Bracketing,
                iteration,
                (left, right),
            )?
            else {
                return Ok(trace.finish(domain, None, false, true));
            };
            middle = step;
            f_middle = f;
        } else {
            if right >= maximum {
                break;
            }
            left = middle;
            f_left = f_middle;
            middle = right;
            f_middle = f_right;
            step = (options.bracketing_update_factor * right).min(maximum);
            let Some(f) = trace.sample(
                calls,
                domain,
                step,
                LineSearchPhase::Bracketing,
                iteration,
                (left, step),
            )?
            else {
                return Ok(trace.finish(domain, None, false, true));
            };
            right = step;
            f_right = f;
        }
        if (f_left >= f_middle && f_middle <= f_right) || (!contract && right >= maximum) {
            break;
        }
    }
    let bracketed = left < middle && middle < right && f_middle <= f_left && f_middle <= f_right;
    if options.reuse_bracket_middle && bracketed {
        // Golden section on the three-point bracket: the sampled middle is the first interior
        // point. Each iteration samples one golden point in the larger part and keeps a bracket
        // whose middle value is at most both end values.
        let tolerance = options.sectioning_relative_tolerance * (right - left);
        for iteration in 1..=options.max_iterations {
            if right - left <= tolerance {
                break;
            }
            let trial = if right - middle > middle - left {
                middle + ratio * (right - middle)
            } else {
                middle - ratio * (middle - left)
            };
            let Some(f) = trace.sample(
                calls,
                domain,
                trial,
                LineSearchPhase::Sectioning,
                iteration,
                (left, right),
            )?
            else {
                return Ok(trace.finish(domain, None, false, true));
            };
            if f < f_middle {
                if trial > middle {
                    left = middle;
                    f_left = f_middle;
                } else {
                    right = middle;
                    f_right = f_middle;
                }
                middle = trial;
                f_middle = f;
            } else if trial > middle {
                right = trial;
                f_right = f;
            } else {
                left = trial;
                f_left = f;
            }
        }
    } else {
        let mut a = left + ratio * (right - left);
        let mut b = right - ratio * (right - left);
        let Some(mut fa) = trace.sample(
            calls,
            domain,
            a,
            LineSearchPhase::Sectioning,
            0,
            (left, right),
        )?
        else {
            return Ok(trace.finish(domain, None, false, true));
        };
        let Some(mut fb) = trace.sample(
            calls,
            domain,
            b,
            LineSearchPhase::Sectioning,
            0,
            (left, right),
        )?
        else {
            return Ok(trace.finish(domain, None, false, true));
        };
        let tolerance = options.sectioning_relative_tolerance * (right - left);
        for iteration in 1..=options.max_iterations {
            if right - left <= tolerance {
                break;
            }
            if fa <= fb {
                right = b;
                f_right = fb;
                b = a;
                fb = fa;
                a = left + ratio * (right - left);
                let Some(f) = trace.sample(
                    calls,
                    domain,
                    a,
                    LineSearchPhase::Sectioning,
                    iteration,
                    (left, right),
                )?
                else {
                    return Ok(trace.finish(domain, None, false, true));
                };
                fa = f;
            } else {
                left = a;
                f_left = fa;
                a = b;
                fa = fb;
                b = right - ratio * (right - left);
                let Some(f) = trace.sample(
                    calls,
                    domain,
                    b,
                    LineSearchPhase::Sectioning,
                    iteration,
                    (left, right),
                )?
                else {
                    return Ok(trace.finish(domain, None, false, true));
                };
                fb = f;
            }
        }
        if fa <= fb {
            right = b;
            f_right = fb;
            middle = a;
            f_middle = fa;
        } else {
            left = a;
            f_left = fa;
            middle = b;
            f_middle = fb;
        }
    }
    let step =
        quadratic_vertex([left, middle, right], [f_left, f_middle, f_right]).clamp(left, right);
    // A placeholder, an unresolved curvature, or a clipped vertex gives a sampled step.
    // Reuse its value only when the caller accepts an earlier observation.
    let known = [(left, f_left), (middle, f_middle), (right, f_right)]
        .into_iter()
        .find(|&(sampled, _)| reuse_selection && sampled == step)
        .map(|(_, stored)| stored);
    let final_value = match known {
        Some(stored) => {
            trace.reuse(
                domain,
                step,
                stored,
                LineSearchPhase::QuadraticInterpolation,
                0,
                (left, right),
            );
            stored
        }
        None => {
            let Some(sampled) = trace.sample(
                calls,
                domain,
                step,
                LineSearchPhase::QuadraticInterpolation,
                0,
                (left, right),
            )?
            else {
                return Ok(trace.finish(domain, Some((0.0, Some(value))), false, true));
            };
            sampled
        }
    };
    let accepted = final_value < value;
    let selected = if accepted {
        (step, Some(final_value))
    } else {
        (0.0, Some(value))
    };
    Ok(trace.finish(domain, Some(selected), accepted, false))
}

/// Fit a scaled three-point parabola, falling back to the best sampled scalar for unresolved curvature.
///
/// A rejected or clipped sample holds a placeholder at or above `FINITE_MERIT_LIMIT`.
/// A placeholder has no curvature, so the search then takes the best sample without a fit.
fn quadratic_vertex(steps: [f64; 3], values: [f64; 3]) -> f64 {
    let best = (0..3)
        .min_by(|&a, &b| values[a].total_cmp(&values[b]))
        .expect("three samples");
    if values.iter().any(|value| value.abs() >= FINITE_MERIT_LIMIT) {
        return steps[best];
    }
    let origin = steps[1];
    let width = (steps[0] - origin).abs().max((steps[2] - origin).abs());
    if width == 0.0 || !width.is_finite() {
        return steps[best];
    }
    let a = (steps[0] - origin) / width;
    let c = (steps[2] - origin) / width;
    if a == 0.0 || c == 0.0 || a == c {
        return steps[best];
    }
    let matrix = Matrix3::new(1.0, a, a * a, 1.0, 0.0, 0.0, 1.0, c, c * c);
    let Some(inverse) = matrix.try_inverse() else {
        return steps[best];
    };
    let norm = |m: &Matrix3<f64>| {
        (0..3)
            .map(|j| (0..3).map(|i| m[(i, j)].abs()).sum::<f64>())
            .fold(0.0_f64, f64::max)
    };
    if norm(&matrix) * norm(&inverse) >= 1e12 {
        return steps[best];
    }
    let left_slope = (values[0] - values[1]) / a;
    let right_slope = (values[2] - values[1]) / c;
    let curvature = (right_slope - left_slope) / (c - a);
    let linear = left_slope - curvature * a;
    let coefficient_scale = values[1].abs().max(linear.abs()).max(curvature.abs());
    if !curvature.is_finite()
        || curvature <= 10.0 * (coefficient_scale.next_up() - coefficient_scale)
    {
        return steps[best];
    }
    let vertex = origin + width * (-linear / (2.0 * curvature));
    if vertex.is_finite() {
        vertex
    } else {
        steps[best]
    }
}

/// Shorten a bounded line until the scalar Armijo sufficient-decrease inequality passes.
fn backtracking_counted(
    calls: &mut CountedObjective<'_>,
    domain: &LineDomain<'_>,
    directional_derivative: f64,
    options: &BacktrackingOptions,
    value: f64,
    retain: bool,
) -> Result<ScalarLineSearchResult> {
    if !directional_derivative.is_finite() {
        return Err(DesignOptError::InvalidInput(
            "directional_derivative must be finite".into(),
        ));
    }
    let mut trace = SearchTrace::new(
        domain,
        value,
        LineSearchPhase::Backtracking,
        retain && options.retain_history,
    );
    if domain.maximum_step == 0.0 || directional_derivative >= 0.0 {
        return Ok(trace.finish(domain, Some((0.0, Some(value))), false, false));
    }
    let mut step = options.initial_step.min(domain.maximum_step);
    for iteration in 1..=options.max_iterations {
        let Some(trial) = trace.sample(
            calls,
            domain,
            step,
            LineSearchPhase::Backtracking,
            iteration,
            (0.0, domain.maximum_step),
        )?
        else {
            return Ok(trace.finish(domain, Some((0.0, Some(value))), false, true));
        };
        if trial <= value + options.sufficient_decrease_fraction * step * directional_derivative {
            return Ok(trace.finish(domain, Some((step, Some(trial))), true, false));
        }
        step *= options.step_contraction_factor;
    }
    Ok(trace.finish(domain, Some((0.0, Some(value))), false, false))
}
